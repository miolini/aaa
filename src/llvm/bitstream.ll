; Adaptive Audio-visual Autoencoder (AAA4) — Context-Adaptive 32-Bit Range Coder (Pure LLVM IR)
;
; Architecture-agnostic, freestanding (zero libc — compiles natively & to WASM32 SIMD128).
; ZERO 8x8 blocks, ZERO 3x3 CNNs:
;   - Exact carry-safe 32-bit Byte Range Coder (12-bit adaptive probabilities, 1-shift renorm proof!)
;   - @aaa_rc_encode_ll / @aaa_rc_decode_ll :
;       2D causal MED predictor + 8-context adaptive Range Coder for coarse LL & continuous STN flow!
;   - @aaa_rc_encode_band_2d / @aaa_rc_decode_band_2d :
;       2D-neighbor (left, top, tl, tr) + Parent-Subband significance & magnitude context Range Coder
;       with embedded 7-bit latent MMSE gain (gain_q7) for coarse/mid full-frame detail subbands!
;   - @aaa_rc_encode_band_fast / @aaa_rc_decode_band_fast :
;       64-bit word zero-skip + single-instruction ctlz log2-bucket Range Coder for fine L0/L1/L2 bands!
;   - @aaa_entropy_encode_audio_ff / @aaa_entropy_decode_audio_ff :
;       Full-frame 7-band channel-planar Range-coded audio (native 44.1/48 kHz, ZERO resampling!)
;   - @aaa_checksum32 (64-bit word FNV-1a integrity hash)

declare i32 @llvm.ctlz.i32(i32, i1)

; RangeEnc: { buf, pos, cap, low (u64), range (u32), cache (u8), cache_size (u64) }
%RangeEnc = type { ptr, i64, i64, i64, i32, i8, i64 }
; RangeDec: { buf, pos, len, range (u32), code (u32) }
%RangeDec = type { ptr, i64, i64, i32, i32 }

; ---------------------------------------------------------------------------
; 1. 32-Bit Carry-Safe Byte Range Encoder Primitives (PROB_BITS=12, PROB_MAX=4096)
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

  %has_carry = icmp ne i8 %low_hi, 0
  %lt_ff = icmp ult i32 %low_lo, -16777216
  %do_flush = or i1 %has_carry, %lt_ff
  br i1 %do_flush, label %flush_init, label %after_flush

flush_init:
  %cac0 = load i8, ptr %p_cac, align 1
  %csz0 = load i64, ptr %p_csz, align 8
  %buf = load ptr, ptr %p_buf, align 8
  %cap = load i64, ptr %p_cap, align 8
  %pos0 = load i64, ptr %p_pos, align 8
  br label %flush_loop

flush_loop:
  %tmp = phi i8 [ %cac0, %flush_init ], [ -1, %flush_next ]
  %csz = phi i64 [ %csz0, %flush_init ], [ %csz_dec, %flush_next ]
  %pos = phi i64 [ %pos0, %flush_init ], [ %pos_n, %flush_next ]
  %out_b = add i8 %tmp, %low_hi
  %ok_p = icmp slt i64 %pos, %cap
  br i1 %ok_p, label %wr_b, label %flush_next

wr_b:
  %dst = getelementptr inbounds i8, ptr %buf, i64 %pos
  store i8 %out_b, ptr %dst, align 1
  %pos_inc = add i64 %pos, 1
  br label %flush_next

flush_next:
  %pos_n = phi i64 [ %pos_inc, %wr_b ], [ %pos, %flush_loop ]
  %csz_dec = sub i64 %csz, 1
  %more = icmp ne i64 %csz_dec, 0
  br i1 %more, label %flush_loop, label %flush_done

flush_done:
  store i64 %pos_n, ptr %p_pos, align 8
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

define void @rc_enc_bit(ptr %rc, ptr %prob_p, i32 %bit) alwaysinline {
entry:
  %p_low = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 3
  %p_rng = getelementptr inbounds %RangeEnc, ptr %rc, i32 0, i32 4
  %rng = load i32, ptr %p_rng, align 4
  %p16 = load i16, ptr %prob_p, align 2
  %p = zext i16 %p16 to i32
  %r_sh = lshr i32 %rng, 12
  %bound = mul i32 %r_sh, %p

  %is_z = icmp eq i32 %bit, 0
  br i1 %is_z, label %bit0, label %bit1

bit0:
  %d0 = sub i32 4096, %p
  %s0 = lshr i32 %d0, 5
  %pn0 = add i32 %p, %s0
  %pn0_16 = trunc i32 %pn0 to i16
  store i16 %pn0_16, ptr %prob_p, align 2
  br label %renorm

bit1:
  %low = load i64, ptr %p_low, align 8
  %b64 = zext i32 %bound to i64
  %low_n = add i64 %low, %b64
  store i64 %low_n, ptr %p_low, align 8
  %rng1 = sub i32 %rng, %bound
  %s1 = lshr i32 %p, 5
  %pn1 = sub i32 %p, %s1
  %pn1_16 = trunc i32 %pn1 to i16
  store i16 %pn1_16, ptr %prob_p, align 2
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
  br i1 %need, label %do_renorm, label %save

do_renorm:
  %r_sh = shl i32 %half, 8
  store i32 %r_sh, ptr %p_rng, align 4
  call void @rc_enc_shift_low(ptr %rc)
  ret void

save:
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

; Exp-Golomb order-1 bypass tail for unsigned val >= 0
define void @rc_enc_eg1(ptr %rc, i32 %val) alwaysinline {
entry:
  %v2 = add i32 %val, 2
  %lz = call i32 @llvm.ctlz.i32(i32 %v2, i1 true)
  %nb = sub i32 30, %lz
  br label %u_loop
u_loop:
  %ui = phi i32 [ 0, %entry ], [ %ui_n, %u_body ]
  %umore = icmp slt i32 %ui, %nb
  br i1 %umore, label %u_body, label %u_end
u_body:
  call void @rc_enc_bypass(ptr %rc, i32 1)
  %ui_n = add i32 %ui, 1
  br label %u_loop
u_end:
  call void @rc_enc_bypass(ptr %rc, i32 0)
  %rem_bits = add i32 %nb, 1
  call void @rc_enc_bypass_bits(ptr %rc, i32 %v2, i32 %rem_bits)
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
; 2. Exact Matching 32-Bit Byte Range Decoder Primitives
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
  %pb = getelementptr inbounds i8, ptr %buf, i64 %pos
  %b8 = load i8, ptr %pb, align 1
  %pos1 = add i64 %pos, 1
  store i64 %pos1, ptr %p_pos, align 8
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
  %b0 = call i32 @rc_dec_next_byte(ptr %rc)
  %b1 = call i32 @rc_dec_next_byte(ptr %rc)
  %b2 = call i32 @rc_dec_next_byte(ptr %rc)
  %b3 = call i32 @rc_dec_next_byte(ptr %rc)
  %b4 = call i32 @rc_dec_next_byte(ptr %rc)
  %c1 = shl i32 %b1, 24
  %c2 = shl i32 %b2, 16
  %c3 = shl i32 %b3, 8
  %o1 = or i32 %c1, %c2
  %o2 = or i32 %c3, %b4
  %code = or i32 %o1, %o2
  store i32 %code, ptr %p4, align 4
  ret void
}

define i32 @rc_dec_bit(ptr %rc, ptr %prob_p) alwaysinline {
entry:
  %p_rng  = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 3
  %p_code = getelementptr inbounds %RangeDec, ptr %rc, i32 0, i32 4
  %rng  = load i32, ptr %p_rng, align 4
  %code = load i32, ptr %p_code, align 4
  %p16  = load i16, ptr %prob_p, align 2
  %p    = zext i16 %p16 to i32
  %r_sh = lshr i32 %rng, 12
  %bound = mul i32 %r_sh, %p

  %is_z = icmp ult i32 %code, %bound
  br i1 %is_z, label %bit0, label %bit1

bit0:
  %d0 = sub i32 4096, %p
  %s0 = lshr i32 %d0, 5
  %pn0 = add i32 %p, %s0
  %pn0_16 = trunc i32 %pn0 to i16
  store i16 %pn0_16, ptr %prob_p, align 2
  br label %renorm

bit1:
  %code1 = sub i32 %code, %bound
  %rng1  = sub i32 %rng, %bound
  %s1 = lshr i32 %p, 5
  %pn1 = sub i32 %p, %s1
  %pn1_16 = trunc i32 %pn1 to i16
  store i16 %pn1_16, ptr %prob_p, align 2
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

; Helper: Initialize N i16 probability slots to 2048 (50%)
define internal void @init_probs(ptr %p, i64 %n) alwaysinline {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %pp = getelementptr inbounds i16, ptr %p, i64 %i
  store i16 2048, ptr %pp, align 2
  %in = add i64 %i, 1
  %more = icmp slt i64 %in, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

; Helper: 2D Median Edge Detector (MED / Paeth-like) causal predictor
define internal i32 @med_predict(i32 %left, i32 %top, i32 %tl) alwaysinline {
entry:
  %lt = icmp slt i32 %left, %top
  %lo = select i1 %lt, i32 %left, i32 %top
  %hi = select i1 %lt, i32 %top, i32 %left
  %ge_hi = icmp sge i32 %tl, %hi
  %le_lo = icmp sle i32 %tl, %lo
  %s = add i32 %left, %top
  %lin = sub i32 %s, %tl
  %p1 = select i1 %le_lo, i32 %hi, i32 %lin
  %p2 = select i1 %ge_hi, i32 %lo, i32 %p1
  ret i32 %p2
}

; Helper: Map gradient magnitude g >= 0 to context bucket 0..7
define internal i64 @grad_ctx8(i32 %g) alwaysinline {
entry:
  %b1 = icmp sge i32 %g, 1
  %b2 = icmp sge i32 %g, 2
  %b3 = icmp sge i32 %g, 4
  %b4 = icmp sge i32 %g, 8
  %b5 = icmp sge i32 %g, 16
  %b6 = icmp sge i32 %g, 32
  %b7 = icmp sge i32 %g, 64
  %c1 = select i1 %b1, i64 1, i64 0
  %c2 = select i1 %b2, i64 2, i64 %c1
  %c3 = select i1 %b3, i64 3, i64 %c2
  %c4 = select i1 %b4, i64 4, i64 %c3
  %c5 = select i1 %b5, i64 5, i64 %c4
  %c6 = select i1 %b6, i64 6, i64 %c5
  %c7 = select i1 %b7, i64 7, i64 %c6
  ret i64 %c7
}

; ---------------------------------------------------------------------------
; 3. Mode 1: 2D MED Causal Prediction + 8-Context Adaptive Range Coder
;    Used for coarse LL subbands (Y, U, V) and continuous STN optical flow (u, v)!
; ---------------------------------------------------------------------------
define void @aaa_rc_encode_ll(ptr %rc, ptr %q_in, i64 %bw, i64 %bh) {
entry:
  %probs = alloca [40 x i16], align 16
  call void @init_probs(ptr %probs, i64 40)
  %err_row = alloca [256 x i16], align 16
  br label %zero_er
zero_er:
  %zi = phi i64 [ 0, %entry ], [ %zin, %zero_er ]
  %zp = getelementptr inbounds i16, ptr %err_row, i64 %zi
  store i16 0, ptr %zp, align 2
  %zin = add i64 %zi, 1
  %zmore = icmp slt i64 %zin, %bw
  br i1 %zmore, label %zero_er, label %y_loop

y_loop:
  %y = phi i64 [ 0, %zero_er ], [ %yn, %y_end ]
  %ymore = icmp slt i64 %y, %bh
  br i1 %ymore, label %x_init, label %done

x_init:
  %row = mul i64 %y, %bw
  %ym1 = sub i64 %y, 1
  %prow = mul i64 %ym1, %bw
  %has_top = icmp sgt i64 %y, 0
  br label %x_loop

x_loop:
  %x = phi i64 [ 0, %x_init ], [ %xn, %x_next ]
  %left_e = phi i32 [ 0, %x_init ], [ %am, %x_next ]
  %xmore = icmp slt i64 %x, %bw
  br i1 %xmore, label %x_body, label %y_end

x_body:
  %idx = add i64 %row, %x
  %qp = getelementptr inbounds i16, ptr %q_in, i64 %idx
  %val16 = load i16, ptr %qp, align 2
  %val = sext i16 %val16 to i32

  %has_left = icmp sgt i64 %x, 0
  %xm1 = sub i64 %x, 1

  br i1 %has_left, label %ld_l, label %no_l
ld_l:
  %il = add i64 %row, %xm1
  %pl = getelementptr inbounds i16, ptr %q_in, i64 %il
  %lv16 = load i16, ptr %pl, align 2
  %lv_s = sext i16 %lv16 to i32
  br label %chk_t
no_l:
  br label %chk_t

chk_t:
  %left = phi i32 [ %lv_s, %ld_l ], [ 0, %no_l ]
  br i1 %has_top, label %ld_t, label %no_t
ld_t:
  %it = add i64 %prow, %x
  %pt = getelementptr inbounds i16, ptr %q_in, i64 %it
  %tv16 = load i16, ptr %pt, align 2
  %tv_s = sext i16 %tv16 to i32
  br i1 %has_left, label %ld_tl, label %no_tl
ld_tl:
  %itl = add i64 %prow, %xm1
  %ptl = getelementptr inbounds i16, ptr %q_in, i64 %itl
  %tlv16 = load i16, ptr %ptl, align 2
  %tlv_s = sext i16 %tlv16 to i32
  %mp = call i32 @med_predict(i32 %left, i32 %tv_s, i32 %tlv_s)
  br label %have_pred
no_tl:
  br label %have_pred
no_t:
  br label %have_pred

have_pred:
  %pred = phi i32 [ %mp, %ld_tl ], [ %tv_s, %no_tl ], [ %left, %no_t ]
  %res = sub i32 %val, %pred

  %ep = getelementptr inbounds i16, ptr %err_row, i64 %x
  %te16 = load i16, ptr %ep, align 2
  %top_e = zext i16 %te16 to i32
  %grad = add i32 %left_e, %top_e
  %ctx = call i64 @grad_ctx8(i32 %grad)
  %cbase = mul i64 %ctx, 5

  %is_nz = icmp ne i32 %res, 0
  %nz_bit = zext i1 %is_nz to i32
  %p_nz = getelementptr inbounds i16, ptr %probs, i64 %cbase
  call void @rc_enc_bit(ptr %rc, ptr %p_nz, i32 %nz_bit)
  br i1 %is_nz, label %enc_nz, label %enc_z

enc_z:
  store i16 0, ptr %ep, align 2
  br label %x_next

enc_nz:
  %is_neg = icmp slt i32 %res, 0
  %nres = sub i32 0, %res
  %mag = select i1 %is_neg, i32 %nres, i32 %res
  %sbit = zext i1 %is_neg to i32
  call void @rc_enc_bypass(ptr %rc, i32 %sbit)

  %gt1 = icmp sgt i32 %mag, 1
  %b_gt1 = zext i1 %gt1 to i32
  %i_gt1 = add i64 %cbase, 1
  %p_gt1 = getelementptr inbounds i16, ptr %probs, i64 %i_gt1
  call void @rc_enc_bit(ptr %rc, ptr %p_gt1, i32 %b_gt1)
  br i1 %gt1, label %chk_gt2, label %save_am

chk_gt2:
  %gt2 = icmp sgt i32 %mag, 2
  %b_gt2 = zext i1 %gt2 to i32
  %i_gt2 = add i64 %cbase, 2
  %p_gt2 = getelementptr inbounds i16, ptr %probs, i64 %i_gt2
  call void @rc_enc_bit(ptr %rc, ptr %p_gt2, i32 %b_gt2)
  br i1 %gt2, label %chk_gt3, label %save_am

chk_gt3:
  %gt3 = icmp sgt i32 %mag, 3
  %b_gt3 = zext i1 %gt3 to i32
  %i_gt3 = add i64 %cbase, 3
  %p_gt3 = getelementptr inbounds i16, ptr %probs, i64 %i_gt3
  call void @rc_enc_bit(ptr %rc, ptr %p_gt3, i32 %b_gt3)
  br i1 %gt3, label %chk_gt4, label %save_am

chk_gt4:
  %gt4 = icmp sgt i32 %mag, 4
  %b_gt4 = zext i1 %gt4 to i32
  %i_gt4 = add i64 %cbase, 4
  %p_gt4 = getelementptr inbounds i16, ptr %probs, i64 %i_gt4
  call void @rc_enc_bit(ptr %rc, ptr %p_gt4, i32 %b_gt4)
  br i1 %gt4, label %enc_tail, label %save_am

enc_tail:
  %rem = sub i32 %mag, 5
  call void @rc_enc_eg1(ptr %rc, i32 %rem)
  br label %save_am

save_am:
  %am_c = icmp sgt i32 %mag, 255
  %am_cl = select i1 %am_c, i32 255, i32 %mag
  %am16 = trunc i32 %am_cl to i16
  store i16 %am16, ptr %ep, align 2
  br label %x_next

x_next:
  %am = phi i32 [ 0, %enc_z ], [ %am_cl, %save_am ]
  %xn = add i64 %x, 1
  br label %x_loop

y_end:
  %yn = add i64 %y, 1
  br label %y_loop

done:
  ret void
}

define void @aaa_rc_decode_ll(ptr %rc, ptr %q_out, i64 %bw, i64 %bh) {
entry:
  %probs = alloca [40 x i16], align 16
  call void @init_probs(ptr %probs, i64 40)
  %err_row = alloca [256 x i16], align 16
  br label %zero_er
zero_er:
  %zi = phi i64 [ 0, %entry ], [ %zin, %zero_er ]
  %zp = getelementptr inbounds i16, ptr %err_row, i64 %zi
  store i16 0, ptr %zp, align 2
  %zin = add i64 %zi, 1
  %zmore = icmp slt i64 %zin, %bw
  br i1 %zmore, label %zero_er, label %y_loop

y_loop:
  %y = phi i64 [ 0, %zero_er ], [ %yn, %y_end ]
  %ymore = icmp slt i64 %y, %bh
  br i1 %ymore, label %x_init, label %done

x_init:
  %row = mul i64 %y, %bw
  %ym1 = sub i64 %y, 1
  %prow = mul i64 %ym1, %bw
  %has_top = icmp sgt i64 %y, 0
  br label %x_loop

x_loop:
  %x = phi i64 [ 0, %x_init ], [ %xn, %x_next ]
  %left_e = phi i32 [ 0, %x_init ], [ %am, %x_next ]
  %xmore = icmp slt i64 %x, %bw
  br i1 %xmore, label %x_body, label %y_end

x_body:
  %has_left = icmp sgt i64 %x, 0
  %xm1 = sub i64 %x, 1

  br i1 %has_left, label %ld_l, label %no_l
ld_l:
  %il = add i64 %row, %xm1
  %pl = getelementptr inbounds i16, ptr %q_out, i64 %il
  %lv16 = load i16, ptr %pl, align 2
  %lv_s = sext i16 %lv16 to i32
  br label %chk_t
no_l:
  br label %chk_t

chk_t:
  %left = phi i32 [ %lv_s, %ld_l ], [ 0, %no_l ]
  br i1 %has_top, label %ld_t, label %no_t
ld_t:
  %it = add i64 %prow, %x
  %pt = getelementptr inbounds i16, ptr %q_out, i64 %it
  %tv16 = load i16, ptr %pt, align 2
  %tv_s = sext i16 %tv16 to i32
  br i1 %has_left, label %ld_tl, label %no_tl
ld_tl:
  %itl = add i64 %prow, %xm1
  %ptl = getelementptr inbounds i16, ptr %q_out, i64 %itl
  %tlv16 = load i16, ptr %ptl, align 2
  %tlv_s = sext i16 %tlv16 to i32
  %mp = call i32 @med_predict(i32 %left, i32 %tv_s, i32 %tlv_s)
  br label %have_pred
no_tl:
  br label %have_pred
no_t:
  br label %have_pred

have_pred:
  %pred = phi i32 [ %mp, %ld_tl ], [ %tv_s, %no_tl ], [ %left, %no_t ]
  %ep = getelementptr inbounds i16, ptr %err_row, i64 %x
  %te16 = load i16, ptr %ep, align 2
  %top_e = zext i16 %te16 to i32
  %grad = add i32 %left_e, %top_e
  %ctx = call i64 @grad_ctx8(i32 %grad)
  %cbase = mul i64 %ctx, 5

  %p_nz = getelementptr inbounds i16, ptr %probs, i64 %cbase
  %nz = call i32 @rc_dec_bit(ptr %rc, ptr %p_nz)
  %is_nz = icmp ne i32 %nz, 0
  br i1 %is_nz, label %dec_nz, label %dec_z

dec_z:
  store i16 0, ptr %ep, align 2
  br label %store_val

dec_nz:
  %sbit = call i32 @rc_dec_bypass(ptr %rc)
  %i_gt1 = add i64 %cbase, 1
  %p_gt1 = getelementptr inbounds i16, ptr %probs, i64 %i_gt1
  %b1 = call i32 @rc_dec_bit(ptr %rc, ptr %p_gt1)
  %g1 = icmp ne i32 %b1, 0
  br i1 %g1, label %d_gt2, label %got_mag

d_gt2:
  %i_gt2 = add i64 %cbase, 2
  %p_gt2 = getelementptr inbounds i16, ptr %probs, i64 %i_gt2
  %b2 = call i32 @rc_dec_bit(ptr %rc, ptr %p_gt2)
  %g2 = icmp ne i32 %b2, 0
  br i1 %g2, label %d_gt3, label %got_mag

d_gt3:
  %i_gt3 = add i64 %cbase, 3
  %p_gt3 = getelementptr inbounds i16, ptr %probs, i64 %i_gt3
  %b3 = call i32 @rc_dec_bit(ptr %rc, ptr %p_gt3)
  %g3 = icmp ne i32 %b3, 0
  br i1 %g3, label %d_gt4, label %got_mag

d_gt4:
  %i_gt4 = add i64 %cbase, 4
  %p_gt4 = getelementptr inbounds i16, ptr %probs, i64 %i_gt4
  %b4 = call i32 @rc_dec_bit(ptr %rc, ptr %p_gt4)
  %g4 = icmp ne i32 %b4, 0
  br i1 %g4, label %d_tail, label %got_mag

d_tail:
  %rem = call i32 @rc_dec_eg1(ptr %rc)
  %mag_t = add i32 %rem, 5
  br label %got_mag

got_mag:
  %mag = phi i32 [ 1, %dec_nz ], [ 2, %d_gt2 ], [ 3, %d_gt3 ], [ 4, %d_gt4 ], [ %mag_t, %d_tail ]
  %is_neg = icmp ne i32 %sbit, 0
  %nmag = sub i32 0, %mag
  %res_nz = select i1 %is_neg, i32 %nmag, i32 %mag
  %am_c = icmp sgt i32 %mag, 255
  %am_cl = select i1 %am_c, i32 255, i32 %mag
  %am16 = trunc i32 %am_cl to i16
  store i16 %am16, ptr %ep, align 2
  br label %store_val

store_val:
  %res = phi i32 [ 0, %dec_z ], [ %res_nz, %got_mag ]
  %am  = phi i32 [ 0, %dec_z ], [ %am_cl, %got_mag ]
  %val = add i32 %pred, %res
  %val16 = trunc i32 %val to i16
  %idx = add i64 %row, %x
  %qp = getelementptr inbounds i16, ptr %q_out, i64 %idx
  store i16 %val16, ptr %qp, align 2
  br label %x_next

x_next:
  %xn = add i64 %x, 1
  br label %x_loop

y_end:
  %yn = add i64 %y, 1
  br label %y_loop

done:
  ret void
}

; ---------------------------------------------------------------------------
; 4. Mode 2: 2D-Neighbor + Parent-Subband Context Adaptive Range Coder
;    Used for ALL coarse & mid full-frame detail subbands (L3..L7 on Y, L2..L6 on UV)!
;    gain_q7 == 0 -> emits 1 skip bit '0'.
;    gain_q7 in [64..191] -> emits '1' + 7-bit (gain_q7-64) + 2D/parent context Range code!
; ---------------------------------------------------------------------------
define void @aaa_rc_encode_band_2d(
    ptr %rc, ptr %q_in, i64 %bw, i64 %bh,
    ptr %z_par, i64 %p_stride, i64 %px0, i64 %py0, i32 %gain_q7) {
entry:
  %act = icmp sgt i32 %gain_q7, 0
  br i1 %act, label %emit_act, label %emit_skip

emit_skip:
  call void @rc_enc_bypass(ptr %rc, i32 0)
  ret void

emit_act:
  call void @rc_enc_bypass(ptr %rc, i32 1)
  %gidx = sub i32 %gain_q7, 64
  call void @rc_enc_bypass_bits(ptr %rc, i32 %gidx, i32 7)

  %psig = alloca [16 x i16], align 16
  %pgt  = alloca [16 x i16], align 16
  %prnz = alloca [2 x i16], align 4
  call void @init_probs(ptr %psig, i64 16)
  call void @init_probs(ptr %pgt, i64 16)
  call void @init_probs(ptr %prnz, i64 2)
  store i16 3712, ptr %psig, align 2
  %psig1 = getelementptr inbounds i16, ptr %psig, i64 1
  store i16 3072, ptr %psig1, align 2
  %psig8 = getelementptr inbounds i16, ptr %psig, i64 8
  store i16 3456, ptr %psig8, align 2
  store i16 3200, ptr %prnz, align 2
  store i16 3072, ptr %pgt, align 2
  %has_par = icmp ne ptr %z_par, null
  %bwm1 = sub i64 %bw, 1
  br label %y_loop

y_loop:
  %y = phi i64 [ 0, %emit_act ], [ %yn, %y_end ]
  %prev_rnz = phi i64 [ 0, %emit_act ], [ %rnz_cur, %y_end ]
  %ymore = icmp slt i64 %y, %bh
  br i1 %ymore, label %row_scan_init, label %done

row_scan_init:
  %row = mul i64 %y, %bw
  br label %rscan_w4

rscan_w4:
  %rx = phi i64 [ 0, %row_scan_init ], [ %rx4, %rscan_w4_n ]
  %rx4 = add i64 %rx, 4
  %rh4 = icmp sle i64 %rx4, %bw
  br i1 %rh4, label %rscan_w4_b, label %rscan_t

rscan_w4_b:
  %ri4 = add i64 %row, %rx
  %rp4 = getelementptr inbounds i16, ptr %q_in, i64 %ri4
  %rw = load i64, ptr %rp4, align 2
  %rwnz = icmp ne i64 %rw, 0
  br i1 %rwnz, label %row_is_nz, label %rscan_w4_n

rscan_w4_n:
  br label %rscan_w4

rscan_t:
  %rt = phi i64 [ %rx, %rscan_w4 ], [ %rt1, %rscan_t_n ]
  %rtm = icmp slt i64 %rt, %bw
  br i1 %rtm, label %rscan_t_b, label %row_is_z

rscan_t_b:
  %rit = add i64 %row, %rt
  %rpt = getelementptr inbounds i16, ptr %q_in, i64 %rit
  %rv16 = load i16, ptr %rpt, align 2
  %rvnz = icmp ne i16 %rv16, 0
  br i1 %rvnz, label %row_is_nz, label %rscan_t_n

rscan_t_n:
  %rt1 = add i64 %rt, 1
  br label %rscan_t

row_is_z:
  %prp_z = getelementptr inbounds i16, ptr %prnz, i64 %prev_rnz
  call void @rc_enc_bit(ptr %rc, ptr %prp_z, i32 0)
  br label %y_end

row_is_nz:
  %prp_n = getelementptr inbounds i16, ptr %prnz, i64 %prev_rnz
  call void @rc_enc_bit(ptr %rc, ptr %prp_n, i32 1)
  br label %x_init

x_init:
  %ym1 = sub i64 %y, 1
  %prow = mul i64 %ym1, %bw
  %has_top0 = icmp sgt i64 %y, 0
  %prev_was_nz = icmp ne i64 %prev_rnz, 0
  %has_top = and i1 %has_top0, %prev_was_nz
  %hy = lshr i64 %y, 1
  %py = add i64 %py0, %hy
  %par_row = mul i64 %py, %p_stride
  br label %x_loop

x_loop:
  %x = phi i64 [ 0, %x_init ], [ %xn, %x_next ]
  %ql = phi i32 [ 0, %x_init ], [ %am_cur, %x_next ]
  %xmore = icmp slt i64 %x, %bw
  br i1 %xmore, label %x_body, label %y_end

x_body:
  ; Parent significance s_par in {0, 1}
  br i1 %has_par, label %ld_par, label %no_par
ld_par:
  %hx = lshr i64 %x, 1
  %px = add i64 %px0, %hx
  %pidx = add i64 %par_row, %px
  %pp = getelementptr inbounds i16, ptr %z_par, i64 %pidx
  %pv16 = load i16, ptr %pp, align 2
  %pnz = icmp ne i16 %pv16, 0
  %sp_v = zext i1 %pnz to i64
  br label %got_par
no_par:
  br label %got_par

got_par:
  %s_par = phi i64 [ %sp_v, %ld_par ], [ 0, %no_par ]

  ; Top, TL, TR neighbor magnitudes/significance
  br i1 %has_top, label %ld_top, label %no_top
ld_top:
  %it = add i64 %prow, %x
  %pt = getelementptr inbounds i16, ptr %q_in, i64 %it
  %tv16 = load i16, ptr %pt, align 2
  %tv32 = sext i16 %tv16 to i32
  %tn = icmp slt i32 %tv32, 0
  %tnv = sub i32 0, %tv32
  %at_v = select i1 %tn, i32 %tnv, i32 %tv32
  %has_l = icmp sgt i64 %x, 0
  br i1 %has_l, label %ld_tl, label %no_tl
ld_tl:
  %xm1 = sub i64 %x, 1
  %itl = add i64 %prow, %xm1
  %ptl = getelementptr inbounds i16, ptr %q_in, i64 %itl
  %tlv16 = load i16, ptr %ptl, align 2
  %tl_nz = icmp ne i16 %tlv16, 0
  br label %chk_tr
no_tl:
  br label %chk_tr
chk_tr:
  %s_tl = phi i1 [ %tl_nz, %ld_tl ], [ false, %no_tl ]
  %has_r = icmp slt i64 %x, %bwm1
  br i1 %has_r, label %ld_tr, label %no_tr
ld_tr:
  %xp1 = add i64 %x, 1
  %itr = add i64 %prow, %xp1
  %ptr_p = getelementptr inbounds i16, ptr %q_in, i64 %itr
  %trv16 = load i16, ptr %ptr_p, align 2
  %tr_nz = icmp ne i16 %trv16, 0
  br label %got_top
no_tr:
  br label %got_top
no_top:
  br label %got_top

got_top:
  %qt = phi i32 [ %at_v, %ld_tr ], [ %at_v, %no_tr ], [ 0, %no_top ]
  %diag_b = phi i1 [ %tr_nz, %ld_tr ], [ false, %no_tr ], [ false, %no_top ]
  %s_tl_f = phi i1 [ %s_tl, %ld_tr ], [ %s_tl, %no_tr ], [ false, %no_top ]
  %diag = or i1 %diag_b, %s_tl_f

  %sl_b = icmp ne i32 %ql, 0
  %st_b = icmp ne i32 %qt, 0
  %sl64 = zext i1 %sl_b to i64
  %st64 = zext i1 %st_b to i64
  %lt_sum = add i64 %sl64, %st64
  %lt_sh = shl i64 %lt_sum, 1
  %dg64 = zext i1 %diag to i64
  %par_sh = shl i64 %s_par, 3
  %c1 = or i64 %par_sh, %lt_sh
  %sctx = or i64 %c1, %dg64

  %idx = add i64 %row, %x
  %qp = getelementptr inbounds i16, ptr %q_in, i64 %idx
  %qv16 = load i16, ptr %qp, align 2
  %qv = sext i16 %qv16 to i32
  %is_nz = icmp ne i32 %qv, 0
  %nz_bit = zext i1 %is_nz to i32
  %ps_p = getelementptr inbounds i16, ptr %psig, i64 %sctx
  call void @rc_enc_bit(ptr %rc, ptr %ps_p, i32 %nz_bit)
  br i1 %is_nz, label %enc_nz, label %x_next

enc_nz:
  %is_neg = icmp slt i32 %qv, 0
  %nqv = sub i32 0, %qv
  %mag = select i1 %is_neg, i32 %nqv, i32 %qv

  %ql2 = icmp sge i32 %ql, 2
  %qt2 = icmp sge i32 %qt, 2
  %m1 = zext i1 %ql2 to i64
  %m2 = zext i1 %qt2 to i64
  %ms = add i64 %m1, %m2
  %mc0 = add i64 %ms, %s_par
  %mc_gt = icmp sgt i64 %mc0, 3
  %mc = select i1 %mc_gt, i64 3, i64 %mc0
  %mbase = shl i64 %mc, 2

  %gt1 = icmp sgt i32 %mag, 1
  %b1 = zext i1 %gt1 to i32
  %pg0 = getelementptr inbounds i16, ptr %pgt, i64 %mbase
  call void @rc_enc_bit(ptr %rc, ptr %pg0, i32 %b1)
  br i1 %gt1, label %e_gt2, label %e_sign

e_gt2:
  %gt2 = icmp sgt i32 %mag, 2
  %b2 = zext i1 %gt2 to i32
  %i1 = add i64 %mbase, 1
  %pg1 = getelementptr inbounds i16, ptr %pgt, i64 %i1
  call void @rc_enc_bit(ptr %rc, ptr %pg1, i32 %b2)
  br i1 %gt2, label %e_gt3, label %e_sign

e_gt3:
  %gt3 = icmp sgt i32 %mag, 3
  %b3 = zext i1 %gt3 to i32
  %i2 = add i64 %mbase, 2
  %pg2 = getelementptr inbounds i16, ptr %pgt, i64 %i2
  call void @rc_enc_bit(ptr %rc, ptr %pg2, i32 %b3)
  br i1 %gt3, label %e_gt4, label %e_sign

e_gt4:
  %gt4 = icmp sgt i32 %mag, 4
  %b4 = zext i1 %gt4 to i32
  %i3 = add i64 %mbase, 3
  %pg3 = getelementptr inbounds i16, ptr %pgt, i64 %i3
  call void @rc_enc_bit(ptr %rc, ptr %pg3, i32 %b4)
  br i1 %gt4, label %e_tail, label %e_sign

e_tail:
  %rem = sub i32 %mag, 5
  call void @rc_enc_eg1(ptr %rc, i32 %rem)
  br label %e_sign

e_sign:
  %sbit = zext i1 %is_neg to i32
  call void @rc_enc_bypass(ptr %rc, i32 %sbit)
  br label %x_next

x_next:
  %am_cur = phi i32 [ 0, %got_top ], [ %mag, %e_sign ]
  %xn = add i64 %x, 1
  br label %x_loop

y_end:
  %rnz_cur = phi i64 [ 0, %row_is_z ], [ 1, %x_loop ]
  %yn = add i64 %y, 1
  br label %y_loop

done:
  ret void
}

define i32 @aaa_rc_decode_band_2d(
    ptr %rc, ptr %q_out, i64 %bw, i64 %bh,
    ptr %z_par, i64 %p_stride, i64 %px0, i64 %py0) {
entry:
  %act_b = call i32 @rc_dec_bypass(ptr %rc)
  %act = icmp ne i32 %act_b, 0
  br i1 %act, label %dec_act, label %ret_skip

ret_skip:
  ret i32 0

dec_act:
  %gidx = call i32 @rc_dec_bypass_bits(ptr %rc, i32 7)
  %gain_q7 = add i32 %gidx, 64

  %psig = alloca [16 x i16], align 16
  %pgt  = alloca [16 x i16], align 16
  %prnz = alloca [2 x i16], align 4
  call void @init_probs(ptr %psig, i64 16)
  call void @init_probs(ptr %pgt, i64 16)
  call void @init_probs(ptr %prnz, i64 2)
  store i16 3712, ptr %psig, align 2
  %psig1 = getelementptr inbounds i16, ptr %psig, i64 1
  store i16 3072, ptr %psig1, align 2
  %psig8 = getelementptr inbounds i16, ptr %psig, i64 8
  store i16 3456, ptr %psig8, align 2
  store i16 3200, ptr %prnz, align 2
  store i16 3072, ptr %pgt, align 2
  %has_par = icmp ne ptr %z_par, null
  %bwm1 = sub i64 %bw, 1
  br label %y_loop

y_loop:
  %y = phi i64 [ 0, %dec_act ], [ %yn, %y_end ]
  %prev_rnz = phi i64 [ 0, %dec_act ], [ %rnz_cur, %y_end ]
  %ymore = icmp slt i64 %y, %bh
  br i1 %ymore, label %dec_rnz, label %done

dec_rnz:
  %row = mul i64 %y, %bw
  %prp = getelementptr inbounds i16, ptr %prnz, i64 %prev_rnz
  %rnz_b = call i32 @rc_dec_bit(ptr %rc, ptr %prp)
  %rnz_is = icmp ne i32 %rnz_b, 0
  br i1 %rnz_is, label %x_init, label %rz_w4

rz_w4:
  %zx = phi i64 [ 0, %dec_rnz ], [ %zx4, %rz_w4_b ]
  %zx4 = add i64 %zx, 4
  %zh4 = icmp sle i64 %zx4, %bw
  br i1 %zh4, label %rz_w4_b, label %rz_t

rz_w4_b:
  %zi4 = add i64 %row, %zx
  %zp4 = getelementptr inbounds i16, ptr %q_out, i64 %zi4
  store i64 0, ptr %zp4, align 2
  br label %rz_w4

rz_t:
  %zt = phi i64 [ %zx, %rz_w4 ], [ %zt1, %rz_t_b ]
  %ztm = icmp slt i64 %zt, %bw
  br i1 %ztm, label %rz_t_b, label %y_end

rz_t_b:
  %zit = add i64 %row, %zt
  %zpt = getelementptr inbounds i16, ptr %q_out, i64 %zit
  store i16 0, ptr %zpt, align 2
  %zt1 = add i64 %zt, 1
  br label %rz_t

x_init:
  %ym1 = sub i64 %y, 1
  %prow = mul i64 %ym1, %bw
  %has_top0 = icmp sgt i64 %y, 0
  %prev_was_nz = icmp ne i64 %prev_rnz, 0
  %has_top = and i1 %has_top0, %prev_was_nz
  %hy = lshr i64 %y, 1
  %py = add i64 %py0, %hy
  %par_row = mul i64 %py, %p_stride
  br label %x_loop

x_loop:
  %x = phi i64 [ 0, %x_init ], [ %xn, %x_next ]
  %ql = phi i32 [ 0, %x_init ], [ %am_cur, %x_next ]
  %xmore = icmp slt i64 %x, %bw
  br i1 %xmore, label %x_body, label %y_end

x_body:
  br i1 %has_par, label %ld_par, label %no_par
ld_par:
  %hx = lshr i64 %x, 1
  %px = add i64 %px0, %hx
  %pidx = add i64 %par_row, %px
  %pp = getelementptr inbounds i16, ptr %z_par, i64 %pidx
  %pv16 = load i16, ptr %pp, align 2
  %pnz = icmp ne i16 %pv16, 0
  %sp_v = zext i1 %pnz to i64
  br label %got_par
no_par:
  br label %got_par

got_par:
  %s_par = phi i64 [ %sp_v, %ld_par ], [ 0, %no_par ]

  br i1 %has_top, label %ld_top, label %no_top
ld_top:
  %it = add i64 %prow, %x
  %pt = getelementptr inbounds i16, ptr %q_out, i64 %it
  %tv16 = load i16, ptr %pt, align 2
  %tv32 = sext i16 %tv16 to i32
  %tn = icmp slt i32 %tv32, 0
  %tnv = sub i32 0, %tv32
  %at_v = select i1 %tn, i32 %tnv, i32 %tv32
  %has_l = icmp sgt i64 %x, 0
  br i1 %has_l, label %ld_tl, label %no_tl
ld_tl:
  %xm1 = sub i64 %x, 1
  %itl = add i64 %prow, %xm1
  %ptl = getelementptr inbounds i16, ptr %q_out, i64 %itl
  %tlv16 = load i16, ptr %ptl, align 2
  %tl_nz = icmp ne i16 %tlv16, 0
  br label %chk_tr
no_tl:
  br label %chk_tr
chk_tr:
  %s_tl = phi i1 [ %tl_nz, %ld_tl ], [ false, %no_tl ]
  %has_r = icmp slt i64 %x, %bwm1
  br i1 %has_r, label %ld_tr, label %no_tr
ld_tr:
  %xp1 = add i64 %x, 1
  %itr = add i64 %prow, %xp1
  %ptr_p = getelementptr inbounds i16, ptr %q_out, i64 %itr
  %trv16 = load i16, ptr %ptr_p, align 2
  %tr_nz = icmp ne i16 %trv16, 0
  br label %got_top
no_tr:
  br label %got_top
no_top:
  br label %got_top

got_top:
  %qt = phi i32 [ %at_v, %ld_tr ], [ %at_v, %no_tr ], [ 0, %no_top ]
  %diag_b = phi i1 [ %tr_nz, %ld_tr ], [ false, %no_tr ], [ false, %no_top ]
  %s_tl_f = phi i1 [ %s_tl, %ld_tr ], [ %s_tl, %no_tr ], [ false, %no_top ]
  %diag = or i1 %diag_b, %s_tl_f

  %sl_b = icmp ne i32 %ql, 0
  %st_b = icmp ne i32 %qt, 0
  %sl64 = zext i1 %sl_b to i64
  %st64 = zext i1 %st_b to i64
  %lt_sum = add i64 %sl64, %st64
  %lt_sh = shl i64 %lt_sum, 1
  %dg64 = zext i1 %diag to i64
  %par_sh = shl i64 %s_par, 3
  %c1 = or i64 %par_sh, %lt_sh
  %sctx = or i64 %c1, %dg64

  %idx = add i64 %row, %x
  %qp = getelementptr inbounds i16, ptr %q_out, i64 %idx
  %ps_p = getelementptr inbounds i16, ptr %psig, i64 %sctx
  %nz = call i32 @rc_dec_bit(ptr %rc, ptr %ps_p)
  %is_nz = icmp ne i32 %nz, 0
  br i1 %is_nz, label %dec_nz, label %dec_z

dec_z:
  store i16 0, ptr %qp, align 2
  br label %x_next

dec_nz:
  %ql2 = icmp sge i32 %ql, 2
  %qt2 = icmp sge i32 %qt, 2
  %m1 = zext i1 %ql2 to i64
  %m2 = zext i1 %qt2 to i64
  %ms = add i64 %m1, %m2
  %mc0 = add i64 %ms, %s_par
  %mc_gt = icmp sgt i64 %mc0, 3
  %mc = select i1 %mc_gt, i64 3, i64 %mc0
  %mbase = shl i64 %mc, 2

  %pg0 = getelementptr inbounds i16, ptr %pgt, i64 %mbase
  %b1 = call i32 @rc_dec_bit(ptr %rc, ptr %pg0)
  %g1 = icmp ne i32 %b1, 0
  br i1 %g1, label %d_gt2, label %got_mag

d_gt2:
  %i1 = add i64 %mbase, 1
  %pg1 = getelementptr inbounds i16, ptr %pgt, i64 %i1
  %b2 = call i32 @rc_dec_bit(ptr %rc, ptr %pg1)
  %g2 = icmp ne i32 %b2, 0
  br i1 %g2, label %d_gt3, label %got_mag

d_gt3:
  %i2 = add i64 %mbase, 2
  %pg2 = getelementptr inbounds i16, ptr %pgt, i64 %i2
  %b3 = call i32 @rc_dec_bit(ptr %rc, ptr %pg2)
  %g3 = icmp ne i32 %b3, 0
  br i1 %g3, label %d_gt4, label %got_mag

d_gt4:
  %i3 = add i64 %mbase, 3
  %pg3 = getelementptr inbounds i16, ptr %pgt, i64 %i3
  %b4 = call i32 @rc_dec_bit(ptr %rc, ptr %pg3)
  %g4 = icmp ne i32 %b4, 0
  br i1 %g4, label %d_tail, label %got_mag

d_tail:
  %rem = call i32 @rc_dec_eg1(ptr %rc)
  %mag_t = add i32 %rem, 5
  br label %got_mag

got_mag:
  %mag = phi i32 [ 1, %dec_nz ], [ 2, %d_gt2 ], [ 3, %d_gt3 ], [ 4, %d_gt4 ], [ %mag_t, %d_tail ]
  %sbit = call i32 @rc_dec_bypass(ptr %rc)
  %is_neg = icmp ne i32 %sbit, 0
  %nmag = sub i32 0, %mag
  %val = select i1 %is_neg, i32 %nmag, i32 %mag
  %val16 = trunc i32 %val to i16
  store i16 %val16, ptr %qp, align 2
  br label %x_next

x_next:
  %am_cur = phi i32 [ 0, %dec_z ], [ %mag, %got_mag ]
  %xn = add i64 %x, 1
  br label %x_loop

y_end:
  %rnz_cur = phi i64 [ 0, %rz_t ], [ 1, %x_loop ]
  %yn = add i64 %y, 1
  br label %y_loop

done:
  ret i32 %gain_q7
}

; ---------------------------------------------------------------------------
; 5. Mode 3: Fast 64-Bit Word-Skip Sparse Range Coder (Fine L0/L1/L2 & Audio!)
;    Codes run_sym via single-instruction ctlz power-of-2 bucket class (0..16)
;    with adaptive Range probabilities + bypass bucket offset!
; ---------------------------------------------------------------------------
define internal void @rc_enc_run_sym(ptr %rc, ptr %prun, i32 %rsym) alwaysinline {
entry:
  %is_z = icmp eq i32 %rsym, 0
  br i1 %is_z, label %cls0, label %calc_cls

cls0:
  call void @rc_enc_bit(ptr %rc, ptr %prun, i32 0)
  ret void

calc_cls:
  %lz = call i32 @llvm.ctlz.i32(i32 %rsym, i1 true)
  %cls = sub i32 32, %lz
  br label %u_loop

u_loop:
  %i = phi i32 [ 0, %calc_cls ], [ %in, %u_loop ]
  %i64 = zext i32 %i to i64
  %pp = getelementptr inbounds i16, ptr %prun, i64 %i64
  call void @rc_enc_bit(ptr %rc, ptr %pp, i32 1)
  %in = add i32 %i, 1
  %more = icmp slt i32 %in, %cls
  br i1 %more, label %u_loop, label %u_term

u_term:
  %c_lt = icmp slt i32 %cls, 16
  br i1 %c_lt, label %put_stop, label %put_rem
put_stop:
  %c64 = zext i32 %cls to i64
  %pt = getelementptr inbounds i16, ptr %prun, i64 %c64
  call void @rc_enc_bit(ptr %rc, ptr %pt, i32 0)
  br label %put_rem

put_rem:
  %nb = sub i32 %cls, 1
  call void @rc_enc_bypass_bits(ptr %rc, i32 %rsym, i32 %nb)
  ret void
}

define internal i32 @rc_dec_run_sym(ptr %rc, ptr %prun) alwaysinline {
entry:
  br label %u_loop
u_loop:
  %cls = phi i32 [ 0, %entry ], [ %cn, %u_inc ]
  %c64 = zext i32 %cls to i64
  %pp = getelementptr inbounds i16, ptr %prun, i64 %c64
  %b = call i32 @rc_dec_bit(ptr %rc, ptr %pp)
  %is_1 = icmp ne i32 %b, 0
  br i1 %is_1, label %u_inc, label %u_done
u_inc:
  %cn = add i32 %cls, 1
  %lt16 = icmp slt i32 %cn, 16
  br i1 %lt16, label %u_loop, label %got16
got16:
  br label %u_done
u_done:
  %cf = phi i32 [ %cls, %u_loop ], [ 16, %got16 ]
  %is_z = icmp eq i32 %cf, 0
  br i1 %is_z, label %ret0, label %read_rem
ret0:
  ret i32 0
read_rem:
  %nb = sub i32 %cf, 1
  %rem = call i32 @rc_dec_bypass_bits(ptr %rc, i32 %nb)
  %lead = shl i32 1, %nb
  %rsym = or i32 %lead, %rem
  ret i32 %rsym
}

define void @aaa_rc_encode_band_fast(
    ptr %rc, ptr %q_in, i64 %len, i32 %gain_q7, i32 %send_gain) {
entry:
  %act = icmp sgt i32 %gain_q7, 0
  br i1 %act, label %emit_act, label %emit_skip

emit_skip:
  call void @rc_enc_bypass(ptr %rc, i32 0)
  ret void

emit_act:
  call void @rc_enc_bypass(ptr %rc, i32 1)
  %sg = icmp ne i32 %send_gain, 0
  br i1 %sg, label %do_sg, label %init_p
do_sg:
  %gidx = sub i32 %gain_q7, 64
  call void @rc_enc_bypass_bits(ptr %rc, i32 %gidx, i32 7)
  br label %init_p

init_p:
  %prun = alloca [32 x i16], align 16
  %pmag = alloca [12 x i16], align 16
  call void @init_probs(ptr %prun, i64 32)
  call void @init_probs(ptr %pmag, i64 12)
  store i16 3328, ptr %pmag, align 2
  %pmag4 = getelementptr inbounds i16, ptr %pmag, i64 4
  store i16 3072, ptr %pmag4, align 2
  br label %sparse_loop

sparse_loop:
  %pos = phi i64 [ 0, %init_p ], [ %pos_next, %m_sign ]
  %in_cl = phi i64 [ 0, %init_p ], [ %in_cl_next, %m_sign ]
  %prev_mag = phi i32 [ 0, %init_p ], [ %mag, %m_sign ]
  %has_more = icmp slt i64 %pos, %len
  br i1 %has_more, label %scan_z, label %done

scan_z:
  %j = phi i64 [ %pos, %sparse_loop ], [ %j_n16, %scan_inc16 ], [ %j_n4, %scan_inc4 ], [ %j_n1, %scan_inc1 ]
  %j16 = add i64 %j, 16
  %has16 = icmp sle i64 %j16, %len
  br i1 %has16, label %scan_w16, label %scan_chk4

scan_w16:
  %qp16_0 = getelementptr inbounds i16, ptr %q_in, i64 %j
  %qp16_1 = getelementptr inbounds i16, ptr %qp16_0, i64 4
  %qp16_2 = getelementptr inbounds i16, ptr %qp16_0, i64 8
  %qp16_3 = getelementptr inbounds i16, ptr %qp16_0, i64 12
  %w16_0 = load i64, ptr %qp16_0, align 2
  %w16_1 = load i64, ptr %qp16_1, align 2
  %w16_2 = load i64, ptr %qp16_2, align 2
  %w16_3 = load i64, ptr %qp16_3, align 2
  %o01 = or i64 %w16_0, %w16_1
  %o23 = or i64 %w16_2, %w16_3
  %oall = or i64 %o01, %o23
  %wz16 = icmp eq i64 %oall, 0
  br i1 %wz16, label %scan_inc16, label %scan_w4

scan_inc16:
  %j_n16 = add i64 %j, 16
  br label %scan_z

scan_chk4:
  %j4 = add i64 %j, 4
  %has4 = icmp sle i64 %j4, %len
  br i1 %has4, label %scan_w4, label %scan_tail

scan_w4:
  %qp4 = getelementptr inbounds i16, ptr %q_in, i64 %j
  %w64 = load i64, ptr %qp4, align 2
  %wz = icmp eq i64 %w64, 0
  br i1 %wz, label %scan_inc4, label %scan_ld

scan_inc4:
  %j_n4 = add i64 %j, 4
  br label %scan_z

scan_tail:
  %je = icmp sge i64 %j, %len
  br i1 %je, label %emit_eob, label %scan_ld

scan_ld:
  %qp = getelementptr inbounds i16, ptr %q_in, i64 %j
  %qv16 = load i16, ptr %qp, align 2
  %iz = icmp eq i16 %qv16, 0
  br i1 %iz, label %scan_inc1, label %found_nz

scan_inc1:
  %j_n1 = add i64 %j, 1
  br label %scan_z

emit_eob:
  %eob_off = shl i64 %in_cl, 4
  %prun_eob = getelementptr inbounds i16, ptr %prun, i64 %eob_off
  call void @rc_enc_run_sym(ptr %rc, ptr %prun_eob, i32 0)
  ret void

found_nz:
  %run64 = sub i64 %j, %pos
  br label %chunk_loop

chunk_loop:
  %rem = phi i64 [ %run64, %found_nz ], [ %rem_n, %emit_chunk ]
  %cl_c = phi i64 [ %in_cl, %found_nz ], [ 0, %emit_chunk ]
  %pm_c = phi i32 [ %prev_mag, %found_nz ], [ 0, %emit_chunk ]
  %is_big = icmp sge i64 %rem, 65000
  br i1 %is_big, label %emit_chunk, label %emit_nz

emit_chunk:
  %ch_off = shl i64 %cl_c, 4
  %prun_ch = getelementptr inbounds i16, ptr %prun, i64 %ch_off
  call void @rc_enc_run_sym(ptr %rc, ptr %prun_ch, i32 65001)
  %rem_n = sub i64 %rem, 65000
  br label %chunk_loop

emit_nz:
  %nz_off = shl i64 %cl_c, 4
  %prun_nz = getelementptr inbounds i16, ptr %prun, i64 %nz_off
  %rem32 = trunc i64 %rem to i32
  %rsym = add i32 %rem32, 1
  call void @rc_enc_run_sym(ptr %rc, ptr %prun_nz, i32 %rsym)

  %qv32 = sext i16 %qv16 to i32
  %is_neg = icmp slt i32 %qv32, 0
  %nqv = sub i32 0, %qv32
  %mag = select i1 %is_neg, i32 %nqv, i32 %qv32

  %rem_z = icmp eq i64 %rem, 0
  %pm_pos = icmp sgt i32 %pm_c, 0
  %adj = and i1 %rem_z, %pm_pos
  %pm_big = icmp sge i32 %pm_c, 2
  %mc_adj = select i1 %pm_big, i64 8, i64 4
  %mctx = select i1 %adj, i64 %mc_adj, i64 0
  %pmag_c = getelementptr inbounds i16, ptr %pmag, i64 %mctx

  %gt1 = icmp sgt i32 %mag, 1
  %b1 = zext i1 %gt1 to i32
  call void @rc_enc_bit(ptr %rc, ptr %pmag_c, i32 %b1)
  br i1 %gt1, label %m_gt2, label %m_sign

m_gt2:
  %gt2 = icmp sgt i32 %mag, 2
  %b2 = zext i1 %gt2 to i32
  %pm1 = getelementptr inbounds i16, ptr %pmag_c, i64 1
  call void @rc_enc_bit(ptr %rc, ptr %pm1, i32 %b2)
  br i1 %gt2, label %m_gt3, label %m_sign

m_gt3:
  %gt3 = icmp sgt i32 %mag, 3
  %b3 = zext i1 %gt3 to i32
  %pm2 = getelementptr inbounds i16, ptr %pmag_c, i64 2
  call void @rc_enc_bit(ptr %rc, ptr %pm2, i32 %b3)
  br i1 %gt3, label %m_gt4, label %m_sign

m_gt4:
  %gt4 = icmp sgt i32 %mag, 4
  %b4 = zext i1 %gt4 to i32
  %pm3 = getelementptr inbounds i16, ptr %pmag_c, i64 3
  call void @rc_enc_bit(ptr %rc, ptr %pm3, i32 %b4)
  br i1 %gt4, label %m_tail, label %m_sign

m_tail:
  %mrem = sub i32 %mag, 5
  call void @rc_enc_eg1(ptr %rc, i32 %mrem)
  br label %m_sign

m_sign:
  %sbit = zext i1 %is_neg to i32
  call void @rc_enc_bypass(ptr %rc, i32 %sbit)
  %next_cl_b = or i1 %rem_z, %gt1
  %in_cl_next = zext i1 %next_cl_b to i64
  %pos_next = add i64 %j, 1
  br label %sparse_loop

done:
  ret void
}

define i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %q_out, i64 %len, i32 %send_gain) {
entry:
  %act_b = call i32 @rc_dec_bypass(ptr %rc)
  %act = icmp ne i32 %act_b, 0
  br i1 %act, label %dec_act, label %ret_skip

ret_skip:
  ret i32 0

dec_act:
  %sg = icmp ne i32 %send_gain, 0
  br i1 %sg, label %rd_g, label %def_g
rd_g:
  %gidx = call i32 @rc_dec_bypass_bits(ptr %rc, i32 7)
  %gq7 = add i32 %gidx, 64
  br label %init_p
def_g:
  br label %init_p

init_p:
  %gain_q7 = phi i32 [ %gq7, %rd_g ], [ 128, %def_g ]
  %prun = alloca [32 x i16], align 16
  %pmag = alloca [12 x i16], align 16
  call void @init_probs(ptr %prun, i64 32)
  call void @init_probs(ptr %pmag, i64 12)
  store i16 3328, ptr %pmag, align 2
  %pmag4 = getelementptr inbounds i16, ptr %pmag, i64 4
  store i16 3072, ptr %pmag4, align 2
  br label %sparse_loop

sparse_loop:
  %pos = phi i64 [ 0, %init_p ], [ %c_end, %do_chunk_done ], [ %pos_after, %store_nz ]
  %in_cl = phi i64 [ 0, %init_p ], [ 0, %do_chunk_done ], [ %in_cl_next, %store_nz ]
  %prev_mag = phi i32 [ 0, %init_p ], [ 0, %do_chunk_done ], [ %mag, %store_nz ]
  %has_more = icmp slt i64 %pos, %len
  br i1 %has_more, label %read_sym, label %ret_act

read_sym:
  %r_off = shl i64 %in_cl, 4
  %prun_c = getelementptr inbounds i16, ptr %prun, i64 %r_off
  %rsym = call i32 @rc_dec_run_sym(ptr %rc, ptr %prun_c)
  %is_eob = icmp eq i32 %rsym, 0
  br i1 %is_eob, label %z_tail_e, label %chk_chunk

z_tail_e:
  br label %z_tail
z_tail:
  %zt = phi i64 [ %pos, %z_tail_e ], [ %ztn, %z_tail_b ]
  %zok = icmp slt i64 %zt, %len
  br i1 %zok, label %z_tail_b, label %ret_act
z_tail_b:
  %ztp = getelementptr inbounds i16, ptr %q_out, i64 %zt
  store i16 0, ptr %ztp, align 2
  %ztn = add i64 %zt, 1
  br label %z_tail

chk_chunk:
  %is_ch = icmp eq i32 %rsym, 65001
  br i1 %is_ch, label %ch_e, label %do_nz

ch_e:
  %ce_r = add i64 %pos, 65000
  %ce_ok = icmp sle i64 %ce_r, %len
  %c_end = select i1 %ce_ok, i64 %ce_r, i64 %len
  br label %ch_loop
ch_loop:
  %ci = phi i64 [ %pos, %ch_e ], [ %cin, %ch_body ]
  %cm = icmp slt i64 %ci, %c_end
  br i1 %cm, label %ch_body, label %do_chunk_done
ch_body:
  %cp = getelementptr inbounds i16, ptr %q_out, i64 %ci
  store i16 0, ptr %cp, align 2
  %cin = add i64 %ci, 1
  br label %ch_loop
do_chunk_done:
  br label %sparse_loop

do_nz:
  %zrun32 = sub i32 %rsym, 1
  %zrun64 = zext i32 %zrun32 to i64
  %nz_pos = add i64 %pos, %zrun64
  %nz_ok = icmp sle i64 %nz_pos, %len
  %z_end = select i1 %nz_ok, i64 %nz_pos, i64 %len
  %has_z = icmp slt i64 %pos, %z_end
  br i1 %has_z, label %fill_z, label %read_mag

fill_z:
  %fi = phi i64 [ %pos, %do_nz ], [ %fin, %fill_z ]
  %fp = getelementptr inbounds i16, ptr %q_out, i64 %fi
  store i16 0, ptr %fp, align 2
  %fin = add i64 %fi, 1
  %fmore = icmp slt i64 %fin, %z_end
  br i1 %fmore, label %fill_z, label %read_mag

read_mag:
  %zrun_z = icmp eq i32 %zrun32, 0
  %pm_pos = icmp sgt i32 %prev_mag, 0
  %adj = and i1 %zrun_z, %pm_pos
  %pm_big = icmp sge i32 %prev_mag, 2
  %mc_adj = select i1 %pm_big, i64 8, i64 4
  %mctx = select i1 %adj, i64 %mc_adj, i64 0
  %pmag_c = getelementptr inbounds i16, ptr %pmag, i64 %mctx

  %b1 = call i32 @rc_dec_bit(ptr %rc, ptr %pmag_c)
  %g1 = icmp ne i32 %b1, 0
  br i1 %g1, label %dm_gt2, label %got_mag

dm_gt2:
  %pm1 = getelementptr inbounds i16, ptr %pmag_c, i64 1
  %b2 = call i32 @rc_dec_bit(ptr %rc, ptr %pm1)
  %g2 = icmp ne i32 %b2, 0
  br i1 %g2, label %dm_gt3, label %got_mag

dm_gt3:
  %pm2 = getelementptr inbounds i16, ptr %pmag_c, i64 2
  %b3 = call i32 @rc_dec_bit(ptr %rc, ptr %pm2)
  %g3 = icmp ne i32 %b3, 0
  br i1 %g3, label %dm_gt4, label %got_mag

dm_gt4:
  %pm3 = getelementptr inbounds i16, ptr %pmag_c, i64 3
  %b4 = call i32 @rc_dec_bit(ptr %rc, ptr %pm3)
  %g4 = icmp ne i32 %b4, 0
  br i1 %g4, label %dm_tail, label %got_mag

dm_tail:
  %mrem = call i32 @rc_dec_eg1(ptr %rc)
  %mag_t = add i32 %mrem, 5
  br label %got_mag

got_mag:
  %mag = phi i32 [ 1, %read_mag ], [ 2, %dm_gt2 ], [ 3, %dm_gt3 ], [ 4, %dm_gt4 ], [ %mag_t, %dm_tail ]
  %sbit = call i32 @rc_dec_bypass(ptr %rc)
  %is_neg = icmp ne i32 %sbit, 0
  %nmag = sub i32 0, %mag
  %val32 = select i1 %is_neg, i32 %nmag, i32 %mag
  %val16 = trunc i32 %val32 to i16
  %in_b = icmp slt i64 %nz_pos, %len
  br i1 %in_b, label %store_nz, label %ret_act

store_nz:
  %np = getelementptr inbounds i16, ptr %q_out, i64 %nz_pos
  store i16 %val16, ptr %np, align 2
  %mg_big = icmp sgt i32 %mag, 1
  %ncl_b = or i1 %zrun_z, %mg_big
  %in_cl_next = zext i1 %ncl_b to i64
  %pos_after = add i64 %nz_pos, 1
  br label %sparse_loop

ret_act:
  ret i32 %gain_q7
}

; ---------------------------------------------------------------------------
; 6. Full-Frame 7-Band Range-Coded Audio Entropy Encoder / Decoder
;    Native 44.1/48 kHz, ZERO resampling, ~35% lower bitrate than Rice!
; ---------------------------------------------------------------------------
define i64 @aaa_entropy_encode_audio_ff(
    ptr %lat_in, ptr %band_flags, i64 %num_frames, i64 %channels,
    ptr %out_buf, i64 %out_cap) {
entry:
  %empty = icmp sle i64 %num_frames, 0
  %no_ch = icmp sle i64 %channels, 0
  %skip = or i1 %empty, %no_ch
  br i1 %skip, label %ret_z, label %start

ret_z:
  ret i64 0

start:
  %rc = alloca %RangeEnc, align 8
  call void @rc_enc_init(ptr %rc, ptr %out_buf, i64 %out_cap)
  %nf_c = icmp sgt i64 %num_frames, 4096
  %nf = select i1 %nf_c, i64 4096, i64 %num_frames
  %np0 = add i64 %nf, 63
  %np1 = udiv i64 %np0, 64
  %np = mul i64 %np1, 64
  %m6 = udiv i64 %np, 64
  br label %ch_loop

ch_loop:
  %ch = phi i64 [ 0, %start ], [ %ch_next, %ch_done ]
  %cmore = icmp slt i64 %ch, %channels
  br i1 %cmore, label %ch_body, label %finish

ch_body:
  %cbase = mul i64 %ch, %np
  %fbase = mul i64 %ch, 8
  %fp0 = getelementptr inbounds i8, ptr %band_flags, i64 %fbase
  %fl0 = load i8, ptr %fp0, align 1
  %fl0_b = icmp ne i8 %fl0, 0
  %g0 = select i1 %fl0_b, i32 128, i32 0
  %qp0 = getelementptr inbounds i16, ptr %lat_in, i64 %cbase
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qp0, i64 %m6, i32 %g0, i32 0)
  br label %band_loop

band_loop:
  %b = phi i64 [ 1, %ch_body ], [ %b_next, %band_loop ]
  %boff = phi i64 [ %m6, %ch_body ], [ %boff_next, %band_loop ]
  %fi = add i64 %fbase, %b
  %fp = getelementptr inbounds i8, ptr %band_flags, i64 %fi
  %fl = load i8, ptr %fp, align 1
  %fl_b = icmp ne i8 %fl, 0
  %gb = select i1 %fl_b, i32 128, i32 0
  %qoff = add i64 %cbase, %boff
  %qp = getelementptr inbounds i16, ptr %lat_in, i64 %qoff
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qp, i64 %boff, i32 %gb, i32 0)
  %boff_next = shl i64 %boff, 1
  %b_next = add i64 %b, 1
  %bmore = icmp slt i64 %b_next, 7
  br i1 %bmore, label %band_loop, label %ch_done

ch_done:
  %ch_next = add i64 %ch, 1
  br label %ch_loop

finish:
  %nbytes = call i64 @rc_enc_finish(ptr %rc)
  ret i64 %nbytes
}

define void @aaa_entropy_decode_audio_ff(
    ptr %in_buf, i64 %in_len, ptr %lat_out, ptr %band_flags,
    i64 %num_frames, i64 %channels) {
entry:
  %empty = icmp sle i64 %num_frames, 0
  %no_ch = icmp sle i64 %channels, 0
  %skip = or i1 %empty, %no_ch
  br i1 %skip, label %done, label %start

start:
  %rc = alloca %RangeDec, align 8
  call void @rc_dec_init(ptr %rc, ptr %in_buf, i64 %in_len)
  %nf_c = icmp sgt i64 %num_frames, 4096
  %nf = select i1 %nf_c, i64 4096, i64 %num_frames
  %np0 = add i64 %nf, 63
  %np1 = udiv i64 %np0, 64
  %np = mul i64 %np1, 64
  %m6 = udiv i64 %np, 64
  br label %ch_loop

ch_loop:
  %ch = phi i64 [ 0, %start ], [ %ch_next, %ch_done ]
  %cmore = icmp slt i64 %ch, %channels
  br i1 %cmore, label %ch_body, label %done

ch_body:
  %cbase = mul i64 %ch, %np
  %fbase = mul i64 %ch, 8
  %qp0 = getelementptr inbounds i16, ptr %lat_out, i64 %cbase
  %g0 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qp0, i64 %m6, i32 0)
  %a0 = icmp ne i32 %g0, 0
  %a0_8 = zext i1 %a0 to i8
  %fp0 = getelementptr inbounds i8, ptr %band_flags, i64 %fbase
  store i8 %a0_8, ptr %fp0, align 1
  br label %band_loop

band_loop:
  %b = phi i64 [ 1, %ch_body ], [ %b_next, %band_loop ]
  %boff = phi i64 [ %m6, %ch_body ], [ %boff_next, %band_loop ]
  %qoff = add i64 %cbase, %boff
  %qp = getelementptr inbounds i16, ptr %lat_out, i64 %qoff
  %gb = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qp, i64 %boff, i32 0)
  %ab = icmp ne i32 %gb, 0
  %ab_8 = zext i1 %ab to i8
  %fi = add i64 %fbase, %b
  %fp = getelementptr inbounds i8, ptr %band_flags, i64 %fi
  store i8 %ab_8, ptr %fp, align 1
  %boff_next = shl i64 %boff, 1
  %b_next = add i64 %b, 1
  %bmore = icmp slt i64 %b_next, 7
  br i1 %bmore, label %band_loop, label %ch_done

ch_done:
  %ch_next = add i64 %ch, 1
  br label %ch_loop

done:
  ret void
}

; ---------------------------------------------------------------------------
; 6b. Compact Dual-Mode Latent Gate Code [0..32] Coding:
;     code == 16:      1 bit (1) -> unity temporal keep (pred = Z_ref)
;     code in [0..15]: 6 bits (0, 0, code[3:0]) -> Cross-Scale Local Motion Gate
;     code in [17..32]: 6 bits (0, 1, (code-17)[3:0]) -> Global Subband Wiener Gate
; ---------------------------------------------------------------------------
define void @rc_enc_alpha(ptr %rc, i32 %code) {
entry:
  %is16 = icmp eq i32 %code, 16
  br i1 %is16, label %put16, label %put_act
put16:
  call void @rc_enc_bypass(ptr %rc, i32 1)
  ret void
put_act:
  call void @rc_enc_bypass(ptr %rc, i32 0)
  %is_glb = icmp sge i32 %code, 17
  %mbit = zext i1 %is_glb to i32
  call void @rc_enc_bypass(ptr %rc, i32 %mbit)
  %g_sub = sub i32 %code, 17
  %a_raw = select i1 %is_glb, i32 %g_sub, i32 %code
  %a4 = and i32 %a_raw, 15
  call void @rc_enc_bypass_bits(ptr %rc, i32 %a4, i32 4)
  ret void
}

define i32 @rc_dec_alpha(ptr %rc) {
entry:
  %b = call i32 @rc_dec_bypass(ptr %rc)
  %is16 = icmp ne i32 %b, 0
  br i1 %is16, label %ret16, label %get_act
ret16:
  ret i32 16
get_act:
  %mbit = call i32 @rc_dec_bypass(ptr %rc)
  %a4 = call i32 @rc_dec_bypass_bits(ptr %rc, i32 4)
  %is_glb = icmp ne i32 %mbit, 0
  %g_code = add i32 %a4, 17
  %out = select i1 %is_glb, i32 %g_code, i32 %a4
  ret i32 %out
}

; ---------------------------------------------------------------------------
; 7. Fast 64-bit Word Packet Checksum
; ---------------------------------------------------------------------------
define i32 @aaa_checksum32(ptr %buf, i64 %len) {
entry:
  %empty = icmp sle i64 %len, 0
  br i1 %empty, label %ret_init, label %check_w

ret_init:
  ret i32 -2128831035

check_w:
  %nwords = lshr i64 %len, 3
  %has_w = icmp sgt i64 %nwords, 0
  br i1 %has_w, label %wloop, label %tail_entry

wloop:
  %wi = phi i64 [ 0, %check_w ], [ %wi_next, %wloop ]
  %wh = phi i64 [ -3750763034362895579, %check_w ], [ %wh_next, %wloop ]
  %wp = getelementptr inbounds i64, ptr %buf, i64 %wi
  %wv = load i64, ptr %wp, align 1
  %wx = xor i64 %wh, %wv
  %wh_next = mul i64 %wx, 1099511628211
  %wi_next = add i64 %wi, 1
  %wmore = icmp slt i64 %wi_next, %nwords
  br i1 %wmore, label %wloop, label %tail_entry

tail_entry:
  %h64 = phi i64 [ -3750763034362895579, %check_w ], [ %wh_next, %wloop ]
  %tstart = shl i64 %nwords, 3
  %has_t = icmp slt i64 %tstart, %len
  br i1 %has_t, label %tloop, label %fold

tloop:
  %ti = phi i64 [ %tstart, %tail_entry ], [ %ti_next, %tloop ]
  %th = phi i64 [ %h64, %tail_entry ], [ %th_next, %tloop ]
  %tp = getelementptr inbounds i8, ptr %buf, i64 %ti
  %tb = load i8, ptr %tp, align 1
  %tb64 = zext i8 %tb to i64
  %tx = xor i64 %th, %tb64
  %th_next = mul i64 %tx, 1099511628211
  %ti_next = add i64 %ti, 1
  %tmore = icmp slt i64 %ti_next, %len
  br i1 %tmore, label %tloop, label %fold

fold:
  %hf = phi i64 [ %h64, %tail_entry ], [ %th_next, %tloop ]
  %hi = lshr i64 %hf, 32
  %fx = xor i64 %hf, %hi
  %out32 = trunc i64 %fx to i32
  ret i32 %out32
}
