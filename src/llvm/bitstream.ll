; Adaptive Audio-visual Autoencoder (AAA10) — 3-Output Neural-Driven 32-Bit Laplacian Range Coder (Pure LLVM IR)
;
; Architecture-agnostic, freestanding (zero libc — compiles natively & to WASM32 SIMD128).
; ZERO hand-coded probability lookup tables, ZERO classical EWMA gates, ZERO MED predictors:
;   - Every active latent token & channel q[t, c] is entropy-coded using the (mu, sigma, occ_prob)
;     predicted causally by the MLIR Learned Neural Entropy Model @aaa10_entropy_mlp_eval!
;   - Exact carry-safe 32-bit Byte Range Coder (12-bit probability precision) with 1-bit scale/row skip
;   - @aaa_checksum32 (64-bit word FNV-1a integrity hash)

declare void @aaa10_entropy_mlp_eval(ptr, ptr, ptr)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

%RangeEnc = type { ptr, i64, i64, i64, i32, i8, i64 }
%RangeDec = type { ptr, i64, i64, i32, i32 }

; ---------------------------------------------------------------------------
; 1. 32-Bit Carry-Safe Byte Range Encoder Primitives
; ---------------------------------------------------------------------------
define void @rc_enc_init(ptr %rc, ptr %buf, i64 %cap) {
entry:
  %p0 = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 0
  %p1 = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 1
  %p2 = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 2
  %p3 = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 3
  %p4 = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 4
  %p5 = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 5
  %p6 = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 6
  store ptr %buf, ptr %p0, align 8
  store i64 0, ptr %p1, align 8
  store i64 %cap, ptr %p2, align 8
  store i64 0, ptr %p3, align 8
  store i32 -1, ptr %p4, align 4
  store i8 0, ptr %p5, align 1
  store i64 1, ptr %p6, align 8
  ret void
}

define internal void @rc_enc_shift_low(ptr %rc) alwaysinline {
entry:
  %p_buf = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 0
  %p_pos = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 1
  %p_cap = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 2
  %p_low = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 3
  %p_cac = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 5
  %p_csz = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 6

  %low = load i64, ptr %p_low, align 8
  %low_lo = trunc i64 %low to i32
  %low_hi64 = lshr i64 %low, 32
  %low_hi = trunc i64 %low_hi64 to i8

  %c1 = icmp ult i32 %low_lo, -16777216
  %c2 = icmp ne i8 %low_hi, 0
  %do_flush = or i1 %c1, %c2
  br i1 %do_flush, label %flush_init, label %after_flush

flush_init:
  %buf = load ptr, ptr %p_buf, align 8
  %cap = load i64, ptr %p_cap, align 8
  %cac0 = load i8, ptr %p_cac, align 1
  %csz0 = load i64, ptr %p_csz, align 8
  %pos0 = load i64, ptr %p_pos, align 8
  ; Resolve the pending prefix only within remaining output capacity.
  ; A full trial buffer should never walk discarded carry digits.
  %space = icmp slt i64 %pos0, %cap
  %room = sub i64 %cap, %pos0
  %fits = icmp ult i64 %csz0, %room
  %n = select i1 %fits, i64 %csz0, i64 %room
  %has = icmp ne i64 %n, 0
  %writable = and i1 %space, %has
  br i1 %writable, label %write_head, label %flush_done

write_head:
  %out_b = add i8 %cac0, %low_hi
  %dst = getelementptr inbounds i8, ptr %buf, i64 %pos0
  store i8 %out_b, ptr %dst, align 1
  %pos_n = add i64 %pos0, %n
  store i64 %pos_n, ptr %p_pos, align 8
  %many = icmp ugt i64 %n, 1
  br i1 %many, label %write_tail, label %flush_done

write_tail:
  %suffix = getelementptr inbounds i8, ptr %dst, i64 1
  %digit = add i8 %low_hi, -1
  %len = sub i64 %n, 1
  call void @llvm.memset.p0.i64(ptr %suffix, i8 %digit, i64 %len, i1 false)
  br label %flush_done

flush_done:
  store i64 0, ptr %p_csz, align 8
  %top_sh = lshr i32 %low_lo, 24
  %top_b = trunc i32 %top_sh to i8
  store i8 %top_b, ptr %p_cac, align 1
  br label %after_flush

after_flush:
  %csz_cur = load i64, ptr %p_csz, align 8
  %csz_p1 = add i64 %csz_cur, 1
  store i64 %csz_p1, ptr %p_csz, align 8
  %low_sh = shl i32 %low_lo, 8
  %low_new = zext i32 %low_sh to i64
  store i64 %low_new, ptr %p_low, align 8
  ret void
}

; Encode a binary symbol directly from neural-network-predicted probability p0 in [1..4095]
; Repeated rare decisions can leave fewer than 4096 interval units after
; the single normalization byte. Keep the AA12 split for normal widths.
; In the narrow case the product fits in 24 bits. Both children must
; retain at least one unit, hence at least 256 after normalization.
define internal i32 @partition(i32 %rng, i32 %p0) alwaysinline {
  %small = icmp ult i32 %rng, 4096
  br i1 %small, label %narrow, label %normal
normal:
  %units = lshr i32 %rng, 12
  %bound = mul i32 %units, %p0
  ret i32 %bound
narrow:
  %prod = mul i32 %rng, %p0
  %mass = lshr i32 %prod, 12
  %empty = icmp eq i32 %mass, 0
  %split = select i1 %empty, i32 1, i32 %mass
  ret i32 %split
}

define void @rc_enc_bit_neural(ptr %rc, i32 %p0, i32 %bit) alwaysinline {
entry:
  %p_low = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 3
  %p_rng = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 4
  %rng = load i32, ptr %p_rng, align 4
  %bound = call i32 @partition(i32 %rng, i32 %p0)
  %is_z = icmp eq i32 %bit, 0
  br i1 %is_z, label %bit0, label %bit1

bit0:
  br label %renorm

bit1:
  %low = load i64, ptr %p_low, align 8
  %b64 = zext i32 %bound to i64
  %low_n = add i64 %low, %b64
  store i64 %low_n, ptr %p_low, align 8
  %rng1 = sub i32 %rng, %bound
  br label %renorm

renorm:
  %rng_cur = phi i32 [ %bound, %bit0 ], [ %rng1, %bit1 ]
  %need = icmp ult i32 %rng_cur, 16777216
  br i1 %need, label %do_renorm, label %save_rng

do_renorm:
  %rng_sh = shl i32 %rng_cur, 8
  store i32 %rng_sh, ptr %p_rng, align 4
  call void @rc_enc_shift_low(ptr %rc)
  ret void

save_rng:
  store i32 %rng_cur, ptr %p_rng, align 4
  ret void
}

define void @rc_enc_bypass(ptr %rc, i32 %bit) alwaysinline {
entry:
  %p_low = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 3
  %p_rng = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 4
  %rng = load i32, ptr %p_rng, align 4
  %half = lshr i32 %rng, 1
  %is_1 = icmp ne i32 %bit, 0
  br i1 %is_1, label %add_low, label %chk_renorm
add_low:
  %low = load i64, ptr %p_low, align 8
  %h64 = zext i32 %half to i64
  %low_n = add i64 %low, %h64
  store i64 %low_n, ptr %p_low, align 8
  br label %chk_renorm
chk_renorm:
  %need = icmp ult i32 %half, 16777216
  br i1 %need, label %do_renorm, label %save_rng
do_renorm:
  %r_sh = shl i32 %half, 8
  store i32 %r_sh, ptr %p_rng, align 4
  call void @rc_enc_shift_low(ptr %rc)
  ret void
save_rng:
  store i32 %half, ptr %p_rng, align 4
  ret void
}

define void @rc_enc_bypass_bits(ptr %rc, i32 %val, i32 %nbits) alwaysinline {
entry:
  %has = icmp sgt i32 %nbits, 0
  br i1 %has, label %loop, label %done
loop:
  %i = phi i32 [ %nbits, %entry ], [ %im1, %loop ]
  %im1 = sub i32 %i, 1
  %sh = lshr i32 %val, %im1
  %b = and i32 %sh, 1
  call void @rc_enc_bypass(ptr %rc, i32 %b)
  %more = icmp sgt i32 %im1, 0
  br i1 %more, label %loop, label %done
done:
  ret void
}

define void @rc_enc_eg1(ptr %rc, i32 %val) alwaysinline {
entry:
  %v2 = add i32 %val, 2
  br label %cnt_loop
cnt_loop:
  %t = phi i32 [ %v2, %entry ], [ %ts, %cnt_inc ]
  %nb = phi i32 [ 0, %entry ], [ %nb1, %cnt_inc ]
  %gt1 = icmp ugt i32 %t, 1
  br i1 %gt1, label %cnt_inc, label %emit_u
cnt_inc:
  %ts = lshr i32 %t, 1
  %nb1 = add i32 %nb, 1
  br label %cnt_loop
emit_u:
  %u_cnt = sub i32 %nb, 1
  %has_u = icmp sgt i32 %u_cnt, 0
  br i1 %has_u, label %u_loop, label %u_term
u_loop:
  %ui = phi i32 [ 0, %emit_u ], [ %uin, %u_loop ]
  call void @rc_enc_bypass(ptr %rc, i32 1)
  %uin = add i32 %ui, 1
  %umore = icmp slt i32 %uin, %u_cnt
  br i1 %umore, label %u_loop, label %u_term
u_term:
  call void @rc_enc_bypass(ptr %rc, i32 0)
  call void @rc_enc_bypass_bits(ptr %rc, i32 %v2, i32 %nb)
  ret void
}

define i64 @rc_enc_finish(ptr %rc) {
entry:
  call void @rc_enc_shift_low(ptr %rc)
  call void @rc_enc_shift_low(ptr %rc)
  call void @rc_enc_shift_low(ptr %rc)
  call void @rc_enc_shift_low(ptr %rc)
  call void @rc_enc_shift_low(ptr %rc)
  %p_pos = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 1
  %pos = load i64, ptr %p_pos, align 8
  ret i64 %pos
}

; ---------------------------------------------------------------------------
; 2. 32-Bit Byte Range Decoder Primitives
; ---------------------------------------------------------------------------
define internal i32 @rc_dec_next_byte(ptr %rc) alwaysinline {
entry:
  %p_buf = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 0
  %p_pos = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 1
  %p_len = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 2
  %pos = load i64, ptr %p_pos, align 8
  %len = load i64, ptr %p_len, align 8
  %ok = icmp slt i64 %pos, %len
  br i1 %ok, label %rd, label %eof
rd:
  %buf = load ptr, ptr %p_buf, align 8
  %bp = getelementptr inbounds i8, ptr %buf, i64 %pos
  %b8 = load i8, ptr %bp, align 1
  %pos_n = add i64 %pos, 1
  store i64 %pos_n, ptr %p_pos, align 8
  %b32 = zext i8 %b8 to i32
  ret i32 %b32
eof:
  ret i32 0
}

define void @rc_dec_init(ptr %rc, ptr %buf, i64 %len) {
entry:
  %p0 = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 0
  %p1 = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 1
  %p2 = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 2
  %p3 = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 3
  %p4 = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 4
  store ptr %buf, ptr %p0, align 8
  store i64 0, ptr %p1, align 8
  store i64 %len, ptr %p2, align 8
  store i32 -1, ptr %p3, align 4
  %dummy = call i32 @rc_dec_next_byte(ptr %rc)
  %b0 = call i32 @rc_dec_next_byte(ptr %rc)
  %b1 = call i32 @rc_dec_next_byte(ptr %rc)
  %b2 = call i32 @rc_dec_next_byte(ptr %rc)
  %b3 = call i32 @rc_dec_next_byte(ptr %rc)
  %s0 = shl i32 %b0, 24
  %s1 = shl i32 %b1, 16
  %s2 = shl i32 %b2, 8
  %c0 = or i32 %s0, %s1
  %c1 = or i32 %c0, %s2
  %code = or i32 %c1, %b3
  store i32 %code, ptr %p4, align 4
  ret void
}

define i32 @rc_dec_bit_neural(ptr %rc, i32 %p0) alwaysinline {
entry:
  %p_rng  = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 3
  %p_code = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 4
  %rng  = load i32, ptr %p_rng, align 4
  %code = load i32, ptr %p_code, align 4
  %bound = call i32 @partition(i32 %rng, i32 %p0)
  %is_z = icmp ult i32 %code, %bound
  br i1 %is_z, label %bit0, label %bit1

bit0:
  br label %renorm

bit1:
  %code1 = sub i32 %code, %bound
  %rng1  = sub i32 %rng, %bound
  br label %renorm

renorm:
  %rng_c  = phi i32 [ %bound, %bit0 ], [ %rng1, %bit1 ]
  %code_c = phi i32 [ %code, %bit0 ],  [ %code1, %bit1 ]
  %res    = phi i32 [ 0, %bit0 ],      [ 1, %bit1 ]
  %need = icmp ult i32 %rng_c, 16777216
  br i1 %need, label %do_renorm, label %save

do_renorm:
  %rng_sh  = shl i32 %rng_c, 8
  %code_sh = shl i32 %code_c, 8
  %nb = call i32 @rc_dec_next_byte(ptr %rc)
  %code_n = or i32 %code_sh, %nb
  store i32 %rng_sh, ptr %p_rng, align 4
  store i32 %code_n, ptr %p_code, align 4
  ret i32 %res

save:
  store i32 %rng_c, ptr %p_rng, align 4
  store i32 %code_c, ptr %p_code, align 4
  ret i32 %res
}

define i32 @rc_dec_bypass(ptr %rc) alwaysinline {
entry:
  %p_rng  = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 3
  %p_code = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 4
  %rng  = load i32, ptr %p_rng, align 4
  %code = load i32, ptr %p_code, align 4
  %half = lshr i32 %rng, 1
  %is_1 = icmp uge i32 %code, %half
  %code_sub = sub i32 %code, %half
  %code_c = select i1 %is_1, i32 %code_sub, i32 %code
  %res = zext i1 %is_1 to i32
  %need = icmp ult i32 %half, 16777216
  br i1 %need, label %do_renorm, label %save
do_renorm:
  %r_sh = shl i32 %half, 8
  %c_sh = shl i32 %code_c, 8
  %nb = call i32 @rc_dec_next_byte(ptr %rc)
  %c_n = or i32 %c_sh, %nb
  store i32 %r_sh, ptr %p_rng, align 4
  store i32 %c_n, ptr %p_code, align 4
  ret i32 %res
save:
  store i32 %half, ptr %p_rng, align 4
  store i32 %code_c, ptr %p_code, align 4
  ret i32 %res
}

define i32 @rc_dec_bypass_bits(ptr %rc, i32 %nbits) alwaysinline {
entry:
  %has = icmp sgt i32 %nbits, 0
  br i1 %has, label %loop, label %ret0
ret0:
  ret i32 0
loop:
  %i = phi i32 [ 0, %entry ], [ %in, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %acc_n, %loop ]
  %b = call i32 @rc_dec_bypass(ptr %rc)
  %sh = shl i32 %acc, 1
  %acc_n = or i32 %sh, %b
  %in = add i32 %i, 1
  %more = icmp slt i32 %in, %nbits
  br i1 %more, label %loop, label %done
done:
  ret i32 %acc_n
}

define i32 @rc_dec_eg1(ptr %rc) alwaysinline {
entry:
  br label %u_loop
u_loop:
  %nb = phi i32 [ 0, %entry ], [ %nb_p1, %u_inc ]
  %b = call i32 @rc_dec_bypass(ptr %rc)
  %is_1 = icmp ne i32 %b, 0
  %safe = icmp slt i32 %nb, 20
  %cont = and i1 %is_1, %safe
  br i1 %cont, label %u_inc, label %u_done
u_inc:
  %nb_p1 = add i32 %nb, 1
  br label %u_loop
u_done:
  %rem_bits = add i32 %nb, 1
  %rem = call i32 @rc_dec_bypass_bits(ptr %rc, i32 %rem_bits)
  %lead = shl i32 1, %rem_bits
  %v2 = or i32 %lead, %rem
  %val = sub i32 %v2, 2
  ret i32 %val
}

; ---------------------------------------------------------------------------
; 3. Neural-Entropy-Driven Laplacian Latent Encoder & Decoder
;    Drives the 32-bit Range Coder directly from @aaa9_entropy_mlp_eval(ctx8, w) -> (mu, sigma)!
; ---------------------------------------------------------------------------
define internal i32 @neural_sigma_to_p0(float %sig) alwaysinline {
entry:
  ; 2nd-order Pade Laplacian P(q=0) = 1 - 1 / (1 + 0.5/sig + 0.125/sig^2), clamped [16..4094]
  %s_lt = fcmp olt float %sig, 0.004
  %s_safe = select i1 %s_lt, float 0.004, float %sig
  %x   = fdiv float 0.5, %s_safe
  %x2  = fmul float %x, %x
  %hx2 = fmul float %x2, 0.5
  %d0  = fadd float 1.0, %x
  %den = fadd float %d0, %hx2
  %inv = fdiv float 1.0, %den
  %p0f = fsub float 1.0, %inv
  %pf  = fmul float %p0f, 4096.0
  %pi  = fptosi float %pf to i32
  %lo  = icmp slt i32 %pi, 16
  %c1  = select i1 %lo, i32 16, i32 %pi
  %hi  = icmp sgt i32 %c1, 4094
  %c2  = select i1 %hi, i32 4094, i32 %c1
  ret i32 %c2
}

define internal i32 @neural_sigma_to_pstop(float %sig) alwaysinline {
entry:
  ; p_stop = clamp(4096 / (1 + sigma), 64, 4032)
  %den = fadd float 1.0, %sig
  %pf = fdiv float 4096.0, %den
  %pi = fptosi float %pf to i32
  %lo = icmp slt i32 %pi, 64
  %c1 = select i1 %lo, i32 64, i32 %pi
  %hi = icmp sgt i32 %c1, 4032
  %c2 = select i1 %hi, i32 4032, i32 %c1
  ret i32 %c2
}

define internal i32 @round_f32_i32(float %x) alwaysinline {
entry:
  %neg = fcmp olt float %x, 0.0
  %rb  = select i1 %neg, float -0.5, float 0.5
  %xr  = fadd float %x, %rb
  %xi  = fptosi float %xr to i32
  ret i32 %xi
}

define internal i32 @neural_occ_to_p0(float %occ_p) alwaysinline {
entry:
  %z0 = fsub float 1.0, %occ_p
  %pf = fmul float %z0, 4096.0
  %pi = fptosi float %pf to i32
  %lo = icmp slt i32 %pi, 16
  %c1 = select i1 %lo, i32 16, i32 %pi
  %hi = icmp sgt i32 %c1, 4094
  %c2 = select i1 %hi, i32 4094, i32 %c1
  ret i32 %c2
}

define void @aaa10_rc_encode_scale(
    ptr %rc, ptr %q_in, ptr %w, i64 %n_tokens, i64 %lw, i64 %ch, i64 %is_inter) {
entry:
  %tot_elems = mul i64 %n_tokens, %ch
  br label %sc_chk
sc_chk:
  %si = phi i64 [ 0, %entry ], [ %sin, %sc_next ]
  %smore = icmp slt i64 %si, %tot_elems
  br i1 %smore, label %sc_ld, label %sc_allz
sc_ld:
  %sp = getelementptr inbounds i16, ptr %q_in, i64 %si
  %sv = load i16, ptr %sp, align 2
  %snz = icmp ne i16 %sv, 0
  br i1 %snz, label %sc_act, label %sc_next
sc_next:
  %sin = add i64 %si, 1
  br label %sc_chk
sc_allz:
  call void @rc_enc_bypass(ptr %rc, i32 0)
  ret void

sc_act:
  call void @rc_enc_bypass(ptr %rc, i32 1)
  %ctx8 = alloca [8 x float], align 16
  %out3 = alloca [3 x float], align 16
  %inter_f = sitofp i64 %is_inter to float
  %is_c3 = icmp eq i64 %ch, 3
  %is_c2 = icmp eq i64 %ch, 2
  %is_c4 = icmp eq i64 %ch, 4
  %sc0 = select i1 %is_c3, float 0.5, float 0.0
  %sc1 = select i1 %is_c2, float 1.0, float %sc0
  %scale_id = select i1 %is_c4, float -0.5, float %sc1
  %p_c0 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 0
  %p_c1 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 1
  %p_c2 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 2
  %p_c3 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 3
  %p_c4 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 4
  %p_c5 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 5
  %p_c6 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 6
  %p_c7 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 7
  store float %scale_id, ptr %p_c4, align 4
  store float %inter_f,  ptr %p_c7, align 4
  %p_mu  = getelementptr inbounds [3 x float], ptr %out3, i32 0, i32 0
  %p_sig = getelementptr inbounds [3 x float], ptr %out3, i32 0, i32 1
  %p_occ = getelementptr inbounds [3 x float], ptr %out3, i32 0, i32 2
  %use_rows = icmp sgt i64 %lw, 1
  %row_w    = select i1 %use_rows, i64 %lw, i64 %n_tokens
  %n_rows   = udiv i64 %n_tokens, %row_w
  br label %row_loop

row_loop:
  %ry = phi i64 [ 0, %sc_act ], [ %ryn, %row_end ]
  %rmore = icmp slt i64 %ry, %n_rows
  br i1 %rmore, label %row_start, label %done

row_start:
  %t_row0 = mul i64 %ry, %row_w
  %t_row1 = add i64 %t_row0, %row_w
  br i1 %use_rows, label %row_scan_init, label %t_loop_pre

row_scan_init:
  %re0 = mul i64 %t_row0, %ch
  %re1 = mul i64 %t_row1, %ch
  br label %row_scan
row_scan:
  %ri = phi i64 [ %re0, %row_scan_init ], [ %rin, %row_scan_n ]
  %rsm = icmp slt i64 %ri, %re1
  br i1 %rsm, label %row_scan_ld, label %row_allz
row_scan_ld:
  %rp = getelementptr inbounds i16, ptr %q_in, i64 %ri
  %rv = load i16, ptr %rp, align 2
  %rnz = icmp ne i16 %rv, 0
  br i1 %rnz, label %row_act, label %row_scan_n
row_scan_n:
  %rin = add i64 %ri, 1
  br label %row_scan
row_allz:
  call void @rc_enc_bypass(ptr %rc, i32 0)
  br label %row_end
row_act:
  call void @rc_enc_bypass(ptr %rc, i32 1)
  br label %t_loop_pre

t_loop_pre:
  br label %t_loop

t_loop:
  %t = phi i64 [ %t_row0, %t_loop_pre ], [ %tn, %t_end ]
  %tmore = icmp slt i64 %t, %t_row1
  br i1 %tmore, label %tok_check, label %row_end

tok_check:
  %z_off = mul i64 %t, %ch
  %has_l = icmp sgt i64 %t, 0
  %has_t = icmp sge i64 %t, %lw
  br label %nz_lp
nz_lp:
  %ki = phi i64 [ 0, %tok_check ], [ %kin, %nz_lp ]
  %ac = phi i16 [ 0, %tok_check ], [ %acn, %nz_lp ]
  %zi0 = add i64 %z_off, %ki
  %qp0 = getelementptr inbounds i16, ptr %q_in, i64 %zi0
  %qv0 = load i16, ptr %qp0, align 2
  %acn = or i16 %ac, %qv0
  %kin = add i64 %ki, 1
  %nzm = icmp slt i64 %kin, %ch
  br i1 %nzm, label %nz_lp, label %tok_gate

tok_gate:
  br i1 %has_l, label %gl_ld, label %gl_z
gl_ld:
  %tm1g = sub i64 %t, 1
  %log  = mul i64 %tm1g, %ch
  %lpg  = getelementptr inbounds i16, ptr %q_in, i64 %log
  %lvg  = load i16, ptr %lpg, align 2
  %lvg3 = sext i16 %lvg to i32
  %lvgf = sitofp i32 %lvg3 to float
  br label %gt_chk
gl_z:
  br label %gt_chk
gt_chk:
  %qlg = phi float [ %lvgf, %gl_ld ], [ 0.0, %gl_z ]
  br i1 %has_t, label %gt_ld, label %gt_z
gt_ld:
  %ttg  = sub i64 %t, %lw
  %tog  = mul i64 %ttg, %ch
  %tpg  = getelementptr inbounds i16, ptr %q_in, i64 %tog
  %tvg  = load i16, ptr %tpg, align 2
  %tvg3 = sext i16 %tvg to i32
  %tvgf = sitofp i32 %tvg3 to float
  br label %eval_gate
gt_z:
  br label %eval_gate
eval_gate:
  %qtg   = phi float [ %tvgf, %gt_ld ], [ 0.0, %gt_z ]
  %qlgs  = fmul float %qlg, 0.1
  %qtgs  = fmul float %qtg, 0.1
  %gln   = fcmp olt float %qlgs, 0.0
  %ngls  = fsub float 0.0, %qlgs
  %aqlg  = select i1 %gln, float %ngls, float %qlgs
  %gtn   = fcmp olt float %qtgs, 0.0
  %ngts  = fsub float 0.0, %qtgs
  %aqtg  = select i1 %gtn, float %ngts, float %qtgs
  %gl_nz = fcmp one float %qlg, 0.0
  %gt_nz = fcmp one float %qtg, 0.0
  %glnf  = select i1 %gl_nz, float 0.5, float 0.0
  %gtnf  = select i1 %gt_nz, float 0.5, float 0.0
  %gnbr  = fadd float %glnf, %gtnf
  store float %qlgs, ptr %p_c0, align 4
  store float %qtgs, ptr %p_c1, align 4
  store float %aqlg, ptr %p_c2, align 4
  store float %aqtg, ptr %p_c3, align 4
  store float %gnbr, ptr %p_c5, align 4
  store float 0.0,   ptr %p_c6, align 4
  call void @aaa10_entropy_mlp_eval(ptr %ctx8, ptr %w, ptr %out3)
  %occ_p = load float, ptr %p_occ, align 4
  %pt0   = call i32 @neural_occ_to_p0(float %occ_p)
  %tok_nz = icmp ne i16 %acn, 0
  %tok_b  = zext i1 %tok_nz to i32
  call void @rc_enc_bit_neural(ptr %rc, i32 %pt0, i32 %tok_b)
  br i1 %tok_nz, label %c_loop, label %t_end

c_loop:
  %c = phi i64 [ 0, %eval_gate ], [ %cn, %c_next ]
  %cmore = icmp slt i64 %c, %ch
  br i1 %cmore, label %c_body, label %t_end

c_body:
  br i1 %has_l, label %ld_l, label %no_l
ld_l:
  %tm1 = sub i64 %t, 1
  %lo  = mul i64 %tm1, %ch
  %li  = add i64 %lo, %c
  %lp  = getelementptr inbounds i16, ptr %q_in, i64 %li
  %lv16 = load i16, ptr %lp, align 2
  %lv32 = sext i16 %lv16 to i32
  %lvf  = sitofp i32 %lv32 to float
  br label %chk_t
no_l:
  br label %chk_t

chk_t:
  %ql = phi float [ %lvf, %ld_l ], [ 0.0, %no_l ]
  br i1 %has_t, label %ld_t, label %no_t
ld_t:
  %tt = sub i64 %t, %lw
  %to = mul i64 %tt, %ch
  %ti = add i64 %to, %c
  %tp = getelementptr inbounds i16, ptr %q_in, i64 %ti
  %tv16 = load i16, ptr %tp, align 2
  %tv32 = sext i16 %tv16 to i32
  %tvf  = sitofp i32 %tv32 to float
  br label %eval_nn
no_t:
  br label %eval_nn

eval_nn:
  %qt = phi float [ %tvf, %ld_t ], [ 0.0, %no_t ]
  %ql_s = fmul float %ql, 0.1
  %qt_s = fmul float %qt, 0.1
  %ln = fcmp olt float %ql_s, 0.0
  %nl = fsub float 0.0, %ql_s
  %aql = select i1 %ln, float %nl, float %ql_s
  %tnf = fcmp olt float %qt_s, 0.0
  %ntf = fsub float 0.0, %qt_s
  %aqt = select i1 %tnf, float %ntf, float %qt_s
  %ql_nz = fcmp one float %ql, 0.0
  %qt_nz = fcmp one float %qt, 0.0
  %qlnf  = select i1 %ql_nz, float 0.5, float 0.0
  %qtnf  = select i1 %qt_nz, float 0.5, float 0.0
  %cnbr  = fadd float %qlnf, %qtnf
  %cf = sitofp i64 %c to float
  %cnorm = fmul float %cf, 0.125
  store float %ql_s, ptr %p_c0, align 4
  store float %qt_s, ptr %p_c1, align 4
  store float %aql,  ptr %p_c2, align 4
  store float %aqt,  ptr %p_c3, align 4
  store float %cnbr, ptr %p_c5, align 4
  store float %cnorm, ptr %p_c6, align 4

  call void @aaa10_entropy_mlp_eval(ptr %ctx8, ptr %w, ptr %out3)
  %mu  = load float, ptr %p_mu, align 4
  %sig = load float, ptr %p_sig, align 4
  %mu_i = call i32 @round_f32_i32(float %mu)
  %p0   = call i32 @neural_sigma_to_p0(float %sig)
  %pst  = call i32 @neural_sigma_to_pstop(float %sig)

  %zi = add i64 %z_off, %c
  %qp = getelementptr inbounds i16, ptr %q_in, i64 %zi
  %qv16 = load i16, ptr %qp, align 2
  %qv32 = sext i16 %qv16 to i32
  %diff = sub i32 %qv32, %mu_i
  %is_nz = icmp ne i32 %diff, 0
  %nz_b = zext i1 %is_nz to i32
  call void @rc_enc_bit_neural(ptr %rc, i32 %p0, i32 %nz_b)
  br i1 %is_nz, label %enc_nz, label %c_next

enc_nz:
  %is_neg = icmp slt i32 %diff, 0
  %ndiff = sub i32 0, %diff
  %mag = select i1 %is_neg, i32 %ndiff, i32 %diff
  %sbit = zext i1 %is_neg to i32
  call void @rc_enc_bypass(ptr %rc, i32 %sbit)
  %rem0 = sub i32 %mag, 1
  br label %g_loop

g_loop:
  %gi = phi i32 [ 0, %enc_nz ], [ %gin, %g_inc ]
  %gt_g = icmp sgt i32 %rem0, %gi
  %gb = zext i1 %gt_g to i32
  call void @rc_enc_bit_neural(ptr %rc, i32 %pst, i32 %gb)
  br i1 %gt_g, label %g_inc, label %c_next
g_inc:
  %gin = add i32 %gi, 1
  %lt8 = icmp slt i32 %gin, 8
  br i1 %lt8, label %g_loop, label %g_esc
g_esc:
  %erem = sub i32 %rem0, 8
  call void @rc_enc_eg1(ptr %rc, i32 %erem)
  br label %c_next

c_next:
  %cn = add i64 %c, 1
  br label %c_loop

t_end:
  %tn = add i64 %t, 1
  br label %t_loop

row_end:
  %ryn = add i64 %ry, 1
  br label %row_loop

done:
  ret void
}

define void @aaa10_rc_decode_scale(
    ptr %rc, ptr %q_out, ptr %w, i64 %n_tokens, i64 %lw, i64 %ch, i64 %is_inter) {
entry:
  %sc_b = call i32 @rc_dec_bypass(ptr %rc)
  %sc_nz = icmp ne i32 %sc_b, 0
  br i1 %sc_nz, label %sc_act, label %sc_allz

sc_allz:
  %tot_e = mul i64 %n_tokens, %ch
  %tot_b = shl i64 %tot_e, 1
  call void @llvm.memset.p0.i64(ptr %q_out, i8 0, i64 %tot_b, i1 false)
  ret void

sc_act:
  %ctx8 = alloca [8 x float], align 16
  %out3 = alloca [3 x float], align 16
  %inter_f = sitofp i64 %is_inter to float
  %is_c3 = icmp eq i64 %ch, 3
  %is_c2 = icmp eq i64 %ch, 2
  %is_c4 = icmp eq i64 %ch, 4
  %sc0 = select i1 %is_c3, float 0.5, float 0.0
  %sc1 = select i1 %is_c2, float 1.0, float %sc0
  %scale_id = select i1 %is_c4, float -0.5, float %sc1
  %p_c0 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 0
  %p_c1 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 1
  %p_c2 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 2
  %p_c3 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 3
  %p_c4 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 4
  %p_c5 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 5
  %p_c6 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 6
  %p_c7 = getelementptr inbounds [8 x float], ptr %ctx8, i32 0, i32 7
  store float %scale_id, ptr %p_c4, align 4
  store float %inter_f,  ptr %p_c7, align 4
  %p_mu  = getelementptr inbounds [3 x float], ptr %out3, i32 0, i32 0
  %p_sig = getelementptr inbounds [3 x float], ptr %out3, i32 0, i32 1
  %p_occ = getelementptr inbounds [3 x float], ptr %out3, i32 0, i32 2
  %use_rows = icmp sgt i64 %lw, 1
  %row_w    = select i1 %use_rows, i64 %lw, i64 %n_tokens
  %n_rows   = udiv i64 %n_tokens, %row_w
  %row_elems = mul i64 %row_w, %ch
  %row_bytes = shl i64 %row_elems, 1
  br label %row_loop

row_loop:
  %ry = phi i64 [ 0, %sc_act ], [ %ryn, %row_end ]
  %rmore = icmp slt i64 %ry, %n_rows
  br i1 %rmore, label %row_start, label %done

row_start:
  %t_row0 = mul i64 %ry, %row_w
  %t_row1 = add i64 %t_row0, %row_w
  br i1 %use_rows, label %row_chk, label %t_loop_pre

row_chk:
  %rb = call i32 @rc_dec_bypass(ptr %rc)
  %rnz = icmp ne i32 %rb, 0
  br i1 %rnz, label %t_loop_pre, label %row_zero

row_zero:
  %re0 = mul i64 %t_row0, %ch
  %rzp = getelementptr inbounds i16, ptr %q_out, i64 %re0
  call void @llvm.memset.p0.i64(ptr %rzp, i8 0, i64 %row_bytes, i1 false)
  br label %row_end

t_loop_pre:
  br label %t_loop

t_loop:
  %t = phi i64 [ %t_row0, %t_loop_pre ], [ %tn, %t_end ]
  %tmore = icmp slt i64 %t, %t_row1
  br i1 %tmore, label %tok_gate, label %row_end

tok_gate:
  %z_off = mul i64 %t, %ch
  %has_l = icmp sgt i64 %t, 0
  %has_t = icmp sge i64 %t, %lw
  br i1 %has_l, label %gl_ld, label %gl_z
gl_ld:
  %tm1g = sub i64 %t, 1
  %log  = mul i64 %tm1g, %ch
  %lpg  = getelementptr inbounds i16, ptr %q_out, i64 %log
  %lvg  = load i16, ptr %lpg, align 2
  %lvg3 = sext i16 %lvg to i32
  %lvgf = sitofp i32 %lvg3 to float
  br label %gt_chk
gl_z:
  br label %gt_chk
gt_chk:
  %qlg = phi float [ %lvgf, %gl_ld ], [ 0.0, %gl_z ]
  br i1 %has_t, label %gt_ld, label %gt_z
gt_ld:
  %ttg  = sub i64 %t, %lw
  %tog  = mul i64 %ttg, %ch
  %tpg  = getelementptr inbounds i16, ptr %q_out, i64 %tog
  %tvg  = load i16, ptr %tpg, align 2
  %tvg3 = sext i16 %tvg to i32
  %tvgf = sitofp i32 %tvg3 to float
  br label %eval_gate
gt_z:
  br label %eval_gate
eval_gate:
  %qtg   = phi float [ %tvgf, %gt_ld ], [ 0.0, %gt_z ]
  %qlgs  = fmul float %qlg, 0.1
  %qtgs  = fmul float %qtg, 0.1
  %gln   = fcmp olt float %qlgs, 0.0
  %ngls  = fsub float 0.0, %qlgs
  %aqlg  = select i1 %gln, float %ngls, float %qlgs
  %gtn   = fcmp olt float %qtgs, 0.0
  %ngts  = fsub float 0.0, %qtgs
  %aqtg  = select i1 %gtn, float %ngts, float %qtgs
  %gl_nz = fcmp one float %qlg, 0.0
  %gt_nz = fcmp one float %qtg, 0.0
  %glnf  = select i1 %gl_nz, float 0.5, float 0.0
  %gtnf  = select i1 %gt_nz, float 0.5, float 0.0
  %gnbr  = fadd float %glnf, %gtnf
  store float %qlgs, ptr %p_c0, align 4
  store float %qtgs, ptr %p_c1, align 4
  store float %aqlg, ptr %p_c2, align 4
  store float %aqtg, ptr %p_c3, align 4
  store float %gnbr, ptr %p_c5, align 4
  store float 0.0,   ptr %p_c6, align 4
  call void @aaa10_entropy_mlp_eval(ptr %ctx8, ptr %w, ptr %out3)
  %occ_p = load float, ptr %p_occ, align 4
  %pt0   = call i32 @neural_occ_to_p0(float %occ_p)
  %tok_b = call i32 @rc_dec_bit_neural(ptr %rc, i32 %pt0)
  %tok_nz = icmp ne i32 %tok_b, 0
  br i1 %tok_nz, label %c_loop, label %zero_tok

zero_tok:
  %zk = phi i64 [ 0, %eval_gate ], [ %zkn, %zero_tok ]
  %zzi = add i64 %z_off, %zk
  %zzp = getelementptr inbounds i16, ptr %q_out, i64 %zzi
  store i16 0, ptr %zzp, align 2
  %zkn = add i64 %zk, 1
  %zkm = icmp slt i64 %zkn, %ch
  br i1 %zkm, label %zero_tok, label %t_end

c_loop:
  %c = phi i64 [ 0, %eval_gate ], [ %cn, %c_next ]
  %cmore = icmp slt i64 %c, %ch
  br i1 %cmore, label %c_body, label %t_end

c_body:
  br i1 %has_l, label %ld_l, label %no_l
ld_l:
  %tm1 = sub i64 %t, 1
  %lo  = mul i64 %tm1, %ch
  %li  = add i64 %lo, %c
  %lp  = getelementptr inbounds i16, ptr %q_out, i64 %li
  %lv16 = load i16, ptr %lp, align 2
  %lv32 = sext i16 %lv16 to i32
  %lvf  = sitofp i32 %lv32 to float
  br label %chk_t
no_l:
  br label %chk_t

chk_t:
  %ql = phi float [ %lvf, %ld_l ], [ 0.0, %no_l ]
  br i1 %has_t, label %ld_t, label %no_t
ld_t:
  %tt = sub i64 %t, %lw
  %to = mul i64 %tt, %ch
  %ti = add i64 %to, %c
  %tp = getelementptr inbounds i16, ptr %q_out, i64 %ti
  %tv16 = load i16, ptr %tp, align 2
  %tv32 = sext i16 %tv16 to i32
  %tvf  = sitofp i32 %tv32 to float
  br label %eval_nn
no_t:
  br label %eval_nn

eval_nn:
  %qt = phi float [ %tvf, %ld_t ], [ 0.0, %no_t ]
  %ql_s = fmul float %ql, 0.1
  %qt_s = fmul float %qt, 0.1
  %ln = fcmp olt float %ql_s, 0.0
  %nl = fsub float 0.0, %ql_s
  %aql = select i1 %ln, float %nl, float %ql_s
  %tnf = fcmp olt float %qt_s, 0.0
  %ntf = fsub float 0.0, %qt_s
  %aqt = select i1 %tnf, float %ntf, float %qt_s
  %ql_nz = fcmp one float %ql, 0.0
  %qt_nz = fcmp one float %qt, 0.0
  %qlnf  = select i1 %ql_nz, float 0.5, float 0.0
  %qtnf  = select i1 %qt_nz, float 0.5, float 0.0
  %cnbr  = fadd float %qlnf, %qtnf
  %cf = sitofp i64 %c to float
  %cnorm = fmul float %cf, 0.125
  store float %ql_s, ptr %p_c0, align 4
  store float %qt_s, ptr %p_c1, align 4
  store float %aql,  ptr %p_c2, align 4
  store float %aqt,  ptr %p_c3, align 4
  store float %cnbr, ptr %p_c5, align 4
  store float %cnorm, ptr %p_c6, align 4

  call void @aaa10_entropy_mlp_eval(ptr %ctx8, ptr %w, ptr %out3)
  %mu  = load float, ptr %p_mu, align 4
  %sig = load float, ptr %p_sig, align 4
  %mu_i = call i32 @round_f32_i32(float %mu)
  %p0   = call i32 @neural_sigma_to_p0(float %sig)
  %pst  = call i32 @neural_sigma_to_pstop(float %sig)

  %nz_b = call i32 @rc_dec_bit_neural(ptr %rc, i32 %p0)
  %is_nz = icmp ne i32 %nz_b, 0
  br i1 %is_nz, label %dec_nz, label %dec_z

dec_z:
  br label %store_q

dec_nz:
  %sbit = call i32 @rc_dec_bypass(ptr %rc)
  br label %dg_loop

dg_loop:
  %gi = phi i32 [ 0, %dec_nz ], [ %gin, %dg_inc ]
  %gb = call i32 @rc_dec_bit_neural(ptr %rc, i32 %pst)
  %g1 = icmp ne i32 %gb, 0
  br i1 %g1, label %dg_inc, label %dg_done
dg_inc:
  %gin = add i32 %gi, 1
  %lt8 = icmp slt i32 %gin, 8
  br i1 %lt8, label %dg_loop, label %dg_esc
dg_esc:
  %erem = call i32 @rc_dec_eg1(ptr %rc)
  %efin = add i32 %erem, 8
  br label %dg_done
dg_done:
  %rem_f = phi i32 [ %gi, %dg_loop ], [ %efin, %dg_esc ]
  %mag = add i32 %rem_f, 1
  %is_neg = icmp ne i32 %sbit, 0
  %nmag = sub i32 0, %mag
  %diff = select i1 %is_neg, i32 %nmag, i32 %mag
  br label %store_q

store_q:
  %d_fin = phi i32 [ 0, %dec_z ], [ %diff, %dg_done ]
  %val32 = add i32 %mu_i, %d_fin
  %val16 = trunc i32 %val32 to i16
  %zi = add i64 %z_off, %c
  %qp = getelementptr inbounds i16, ptr %q_out, i64 %zi
  store i16 %val16, ptr %qp, align 2
  br label %c_next

c_next:
  %cn = add i64 %c, 1
  br label %c_loop

t_end:
  %tn = add i64 %t, 1
  br label %t_loop

row_end:
  %ryn = add i64 %ry, 1
  br label %row_loop

done:
  ret void
}

; ---------------------------------------------------------------------------
; 4. Fast 64-Bit Word FNV-1a Integrity Checksum
; ---------------------------------------------------------------------------
define i32 @aaa_checksum32(ptr %data, i64 %len) {
entry:
  %n8 = lshr i64 %len, 3
  br label %wloop
wloop:
  %wi = phi i64 [ 0, %entry ], [ %win, %wbody ]
  %h64 = phi i64 [ 14695981039346656037, %entry ], [ %h64_n, %wbody ]
  %wmore = icmp slt i64 %wi, %n8
  br i1 %wmore, label %wbody, label %tinit
wbody:
  %boff = shl i64 %wi, 3
  %wp = getelementptr inbounds i8, ptr %data, i64 %boff
  %wv = load i64, ptr %wp, align 1
  %hx = xor i64 %h64, %wv
  %h64_n = mul i64 %hx, 1099511628211
  %win = add i64 %wi, 1
  br label %wloop
tinit:
  %tstart = shl i64 %n8, 3
  %h_lo = trunc i64 %h64 to i32
  %h_hi64 = lshr i64 %h64, 32
  %h_hi = trunc i64 %h_hi64 to i32
  %h0 = xor i32 %h_lo, %h_hi
  br label %tloop
tloop:
  %i = phi i64 [ %tstart, %tinit ], [ %in, %tbody ]
  %h = phi i32 [ %h0, %tinit ], [ %hn, %tbody ]
  %more = icmp slt i64 %i, %len
  br i1 %more, label %tbody, label %done
tbody:
  %p = getelementptr inbounds i8, ptr %data, i64 %i
  %b = load i8, ptr %p, align 1
  %b32 = zext i8 %b to i32
  %x = xor i32 %h, %b32
  %hn = mul i32 %x, 16777619
  %in = add i64 %i, 1
  br label %tloop
done:
  ret i32 %h
}

; Flag 64 selects causal coding of the six reference activations.
; Each context owns one shared bias and six channel weights.
declare i32 @aaa_ref_predict(ptr, i64, i64)
declare void @aaa_ref_learn(ptr, i64, i64, i32, i32)

define internal i1 @ref_bit(ptr %rc, ptr %state, i64 %ctx, i64 %c, i1 %read, i1 %value) alwaysinline {
entry:
  %row = shl i64 %ctx, 3
  %off = add i64 %row, 1
  %col = add i64 %off, %c
  %p = call i32 @aaa_ref_predict(ptr %state, i64 %row, i64 %col)
  br i1 %read, label %dec, label %enc
enc:
  %v = zext i1 %value to i32
  call void @rc_enc_bit_neural(ptr %rc, i32 %p, i32 %v)
  br label %learn
dec:
  %r = call i32 @rc_dec_bit_neural(ptr %rc, i32 %p)
  br label %learn
learn:
  %bit = phi i32 [ %r, %dec ], [ %v, %enc ]
  call void @aaa_ref_learn(ptr %state, i64 %row, i64 %col, i32 %p, i32 %bit)
  %out = trunc i32 %bit to i1
  ret i1 %out
}

define void @aaa10_reference(ptr %rc, ptr %q, i64 %count, i64 %width, i32 %mode) {
entry:
  %state = alloca [128 x i32], align 16
  call void @llvm.memset.p0.i64(ptr %state, i8 0, i64 512, i1 false)
  %read = icmp ne i32 %mode, 0
  %size = mul i64 %count, 6
  %stride = mul i64 %width, 6
  %empty = icmp eq i64 %size, 0
  br i1 %empty, label %done, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %advance ]
  %c = urem i64 %i, 6
  %addr = getelementptr i16, ptr %q, i64 %i
  br i1 %read, label %near, label %source
source:
  %raw = load i16, ptr %addr, align 2
  %s = sext i16 %raw to i32
  br label %near
near:
  %x = phi i32 [ 0, %loop ], [ %s, %source ]
  %has = icmp uge i64 %i, 6
  br i1 %has, label %prev, label %vertical
prev:
  %pa = getelementptr i16, ptr %addr, i64 -6
  %pr = load i16, ptr %pa, align 2
  %pv = sext i16 %pr to i32
  br label %vertical
vertical:
  %l = phi i32 [ 0, %near ], [ %pv, %prev ]
  %hasup = icmp uge i64 %i, %stride
  br i1 %hasup, label %above, label %predict
above:
  %ti = sub i64 %i, %stride
  %ta = getelementptr i16, ptr %q, i64 %ti
  %tr = load i16, ptr %ta, align 2
  %tv = sext i16 %tr to i32
  br label %predict
predict:
  %u = phi i32 [ 0, %vertical ], [ %tv, %above ]
  %diff = icmp ne i32 %l, %u
  %nz = icmp ne i32 %l, 0
  %un = icmp ne i32 %u, 0
  %a = select i1 %diff, i64 4, i64 0
  %b = select i1 %nz, i64 2, i64 0
  %d = zext i1 %un to i64
  %ab = add i64 %a, %b
  %id = add i64 %ab, %d
  %new = icmp ne i32 %x, %l
  %miss = call i1 @ref_bit(ptr %rc, ptr %state, i64 %id, i64 %c, i1 %read, i1 %new)
  br i1 %miss, label %test_up, label %emit
test_up:
  br i1 %diff, label %up, label %other
up:
  %ctx = add i64 %b, 8
  %changed = icmp ne i32 %x, %u
  %skip = call i1 @ref_bit(ptr %rc, ptr %state, i64 %ctx, i64 %c, i1 %read, i1 %changed)
  br i1 %skip, label %other, label %emit
other:
  %both = and i1 %nz, %un
  br i1 %both, label %check_zero, label %sign
check_zero:
  %active = icmp ne i32 %x, 0
  %nonzero = call i1 @ref_bit(ptr %rc, ptr %state, i64 11, i64 %c, i1 %read, i1 %active)
  br i1 %nonzero, label %sign, label %emit
sign:
  %negative = icmp slt i32 %x, 0
  %neg = call i1 @ref_bit(ptr %rc, ptr %state, i64 12, i64 %c, i1 %read, i1 %negative)
  %inv = sub i32 0, %x
  %mag = select i1 %negative, i32 %inv, i32 %x
  %large = icmp ugt i32 %mag, 1
  %more = call i1 @ref_bit(ptr %rc, ptr %state, i64 13, i64 %c, i1 %read, i1 %large)
  br i1 %more, label %escape, label %unit
escape:
  br i1 %read, label %decode, label %encode
encode:
  %rest = sub i32 %mag, 2
  call void @rc_enc_eg1(ptr %rc, i32 %rest)
  br label %emit
decode:
  %extra = call i32 @rc_dec_eg1(ptr %rc)
  %abs = add i32 %extra, 2
  %minus = sub i32 0, %abs
  %decoded = select i1 %neg, i32 %minus, i32 %abs
  br label %emit
unit:
  %one = select i1 %neg, i32 -1, i32 1
  br label %emit
emit:
  %value = phi i32 [ %l, %predict ], [ %u, %up ], [ 0, %check_zero ], [ %one, %unit ], [ %decoded, %decode ], [ %x, %encode ]
  br i1 %read, label %write, label %advance
write:
  %out = trunc i32 %value to i16
  store i16 %out, ptr %addr, align 2
  br label %advance
advance:
  %next = add i64 %i, 1
  %again = icmp ult i64 %next, %size
  br i1 %again, label %loop, label %done
done:
  ret void
}
