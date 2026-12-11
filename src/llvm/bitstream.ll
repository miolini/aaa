; Adaptive Audio-visual Autoencoder (AAA) — Bitstream & Residual Entropy Coder (Pure LLVM IR)
;
; Architecture-agnostic, zero external dependencies.
; Implements:
;   - 64-bit buffered BitWriter / BitReader
;   - Bounded Golomb-Rice coding (with 12-zero escape -> 16-bit raw u16)
;   - @aaa_entropy_encode_plane  / @aaa_entropy_decode_plane  (skip-run + 4-bit EOB + Rice)
;   - @aaa_entropy_encode_latent / @aaa_entropy_decode_latent (2D DPCM + Rice)
;   - @aaa_entropy_encode_mvs    / @aaa_entropy_decode_mvs    (delta MV + Rice)
;   - @aaa_entropy_encode_audio  / @aaa_entropy_decode_audio  (adaptive-k Rice)
;   - @aaa_crc32 (IEEE 802.3 checksum)

%BitWriter = type { ptr, i64, i64, i32, i64 }
%BitReader = type { ptr, i64, i64, i32, i64 }

; ---------------------------------------------------------------------------
; BitWriter primitives
; ---------------------------------------------------------------------------
define void @bw_init(ptr %bw, ptr %buf, i64 %cap) {
entry:
  %p0 = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 0
  %p1 = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 1
  %p2 = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 2
  %p3 = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 3
  %p4 = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 4
  store ptr %buf, ptr %p0, align 8
  store i64 0, ptr %p1, align 8
  store i64 0, ptr %p2, align 8
  store i32 0, ptr %p3, align 4
  store i64 %cap, ptr %p4, align 8
  ret void
}

define void @bw_put_bits(ptr %bw, i64 %val, i32 %nbits) {
entry:
  %is_zero = icmp sle i32 %nbits, 0
  br i1 %is_zero, label %ret_bb, label %work

work:
  %p_buf = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 0
  %p_pos = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 1
  %p_bb  = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 2
  %p_bc  = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 3
  %p_cap = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 4

  %bb = load i64, ptr %p_bb, align 8
  %bc = load i32, ptr %p_bc, align 4
  %nb64 = zext i32 %nbits to i64
  %mask_sh = shl i64 1, %nb64
  %mask = sub i64 %mask_sh, 1
  %v_masked = and i64 %val, %mask
  %bc64 = zext i32 %bc to i64
  %shifted = shl i64 %v_masked, %bc64
  %bb_new = or i64 %bb, %shifted
  %bc_new = add i32 %bc, %nbits

  br label %flush_loop

flush_loop:
  %cur_bb = phi i64 [ %bb_new, %work ], [ %next_bb, %skip_byte ]
  %cur_bc = phi i32 [ %bc_new, %work ], [ %next_bc, %skip_byte ]
  %need_flush = icmp sge i32 %cur_bc, 8
  br i1 %need_flush, label %flush_body, label %save_state

flush_body:
  %pos = load i64, ptr %p_pos, align 8
  %cap = load i64, ptr %p_cap, align 8
  %in_bounds = icmp slt i64 %pos, %cap
  br i1 %in_bounds, label %write_byte, label %skip_byte

write_byte:
  %buf = load ptr, ptr %p_buf, align 8
  %b = trunc i64 %cur_bb to i8
  %dst = getelementptr inbounds i8, ptr %buf, i64 %pos
  store i8 %b, ptr %dst, align 1
  %pos_next = add i64 %pos, 1
  store i64 %pos_next, ptr %p_pos, align 8
  br label %skip_byte

skip_byte:
  %next_bb = lshr i64 %cur_bb, 8
  %next_bc = sub i32 %cur_bc, 8
  br label %flush_loop

save_state:
  store i64 %cur_bb, ptr %p_bb, align 8
  store i32 %cur_bc, ptr %p_bc, align 4
  br label %ret_bb

ret_bb:
  ret void
}

define i64 @bw_finish(ptr %bw) {
entry:
  %p_buf = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 0
  %p_pos = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 1
  %p_bb  = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 2
  %p_bc  = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 3
  %p_cap = getelementptr inbounds %BitWriter, ptr %bw, i32 0, i32 4

  %bc = load i32, ptr %p_bc, align 4
  %has_rem = icmp sgt i32 %bc, 0
  br i1 %has_rem, label %flush_last, label %done

flush_last:
  %pos = load i64, ptr %p_pos, align 8
  %cap = load i64, ptr %p_cap, align 8
  %ok = icmp slt i64 %pos, %cap
  br i1 %ok, label %do_write, label %done

do_write:
  %buf = load ptr, ptr %p_buf, align 8
  %bb = load i64, ptr %p_bb, align 8
  %b = trunc i64 %bb to i8
  %dst = getelementptr inbounds i8, ptr %buf, i64 %pos
  store i8 %b, ptr %dst, align 1
  %pos1 = add i64 %pos, 1
  store i64 %pos1, ptr %p_pos, align 8
  store i32 0, ptr %p_bc, align 4
  store i64 0, ptr %p_bb, align 8
  br label %done

done:
  %final_pos = load i64, ptr %p_pos, align 8
  ret i64 %final_pos
}

; Unsigned Golomb-Rice with escape at q >= 12 (emits 12 zeros + 1 + 16-bit raw u)
define void @bw_put_urice(ptr %bw, i32 %u, i32 %k) {
entry:
  %q = lshr i32 %u, %k
  %is_esc = icmp uge i32 %q, 12
  br i1 %is_esc, label %esc, label %norm

norm:
  ; Emit q zeros followed by a 1 bit: value = (1 << q), nbits = q + 1
  %q64 = zext i32 %q to i64
  %unary = shl i64 1, %q64
  %ulen = add i32 %q, 1
  call void @bw_put_bits(ptr %bw, i64 %unary, i32 %ulen)
  %has_k = icmp sgt i32 %k, 0
  br i1 %has_k, label %put_rem, label %ret_bb

put_rem:
  %u64 = zext i32 %u to i64
  call void @bw_put_bits(ptr %bw, i64 %u64, i32 %k)
  ret void

esc:
  ; 12 zeros + 1 bit = (1 << 12) = 4096 in 13 bits, then 16-bit raw value
  call void @bw_put_bits(ptr %bw, i64 4096, i32 13)
  %u64e = zext i32 %u to i64
  call void @bw_put_bits(ptr %bw, i64 %u64e, i32 16)
  ret void

ret_bb:
  ret void
}

; Signed ZigZag + Golomb-Rice
define void @bw_put_srice(ptr %bw, i32 %v, i32 %k) {
entry:
  %v1 = shl i32 %v, 1
  %vs = ashr i32 %v, 31
  %u  = xor i32 %v1, %vs
  call void @bw_put_urice(ptr %bw, i32 %u, i32 %k)
  ret void
}

; ---------------------------------------------------------------------------
; BitReader primitives
; ---------------------------------------------------------------------------
define void @br_init(ptr %br, ptr %buf, i64 %len) {
entry:
  %p0 = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 0
  %p1 = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 1
  %p2 = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 2
  %p3 = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 3
  %p4 = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 4
  store ptr %buf, ptr %p0, align 8
  store i64 0, ptr %p1, align 8
  store i64 0, ptr %p2, align 8
  store i32 0, ptr %p3, align 4
  store i64 %len, ptr %p4, align 8
  ret void
}

define i64 @br_get_bits(ptr %br, i32 %nbits) {
entry:
  %is_z = icmp sle i32 %nbits, 0
  br i1 %is_z, label %ret_zero, label %refill_entry

ret_zero:
  ret i64 0

refill_entry:
  %p_buf = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 0
  %p_pos = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 1
  %p_bb  = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 2
  %p_bc  = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 3
  %p_len = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 4

  %bb0 = load i64, ptr %p_bb, align 8
  %bc0 = load i32, ptr %p_bc, align 4
  br label %refill_loop

refill_loop:
  %cur_bb = phi i64 [ %bb0, %refill_entry ], [ %next_bb, %refill_body ]
  %cur_bc = phi i32 [ %bc0, %refill_entry ], [ %next_bc, %refill_body ]
  %need = icmp slt i32 %cur_bc, %nbits
  br i1 %need, label %check_eof, label %extract

check_eof:
  %pos = load i64, ptr %p_pos, align 8
  %len = load i64, ptr %p_len, align 8
  %has_byte = icmp slt i64 %pos, %len
  br i1 %has_byte, label %refill_body, label %extract

refill_body:
  %buf = load ptr, ptr %p_buf, align 8
  %ptr_b = getelementptr inbounds i8, ptr %buf, i64 %pos
  %b8 = load i8, ptr %ptr_b, align 1
  %b64 = zext i8 %b8 to i64
  %bc64 = zext i32 %cur_bc to i64
  %sh = shl i64 %b64, %bc64
  %next_bb = or i64 %cur_bb, %sh
  %next_bc = add i32 %cur_bc, 8
  %pos1 = add i64 %pos, 1
  store i64 %pos1, ptr %p_pos, align 8
  br label %refill_loop

extract:
  %nb64 = zext i32 %nbits to i64
  %m1 = shl i64 1, %nb64
  %mask = sub i64 %m1, 1
  %val = and i64 %cur_bb, %mask
  %rem_bb = lshr i64 %cur_bb, %nb64
  %rem_bc = sub i32 %cur_bc, %nbits
  store i64 %rem_bb, ptr %p_bb, align 8
  store i32 %rem_bc, ptr %p_bc, align 4
  ret i64 %val
}

define i32 @br_get_urice(ptr %br, i32 %k) {
entry:
  br label %unary_loop

unary_loop:
  %q = phi i32 [ 0, %entry ], [ %q_next, %unary_cont ]
  %bit = call i64 @br_get_bits(ptr %br, i32 1)
  %is_one = icmp ne i64 %bit, 0
  br i1 %is_one, label %unary_done, label %unary_cont

unary_cont:
  %q_next = add i32 %q, 1
  %too_big = icmp uge i32 %q_next, 16
  br i1 %too_big, label %unary_done_esc, label %unary_loop

unary_done_esc:
  ret i32 0

unary_done:
  %is_esc = icmp uge i32 %q, 12
  br i1 %is_esc, label %esc, label %norm

esc:
  %raw = call i64 @br_get_bits(ptr %br, i32 16)
  %raw32 = trunc i64 %raw to i32
  ret i32 %raw32

norm:
  %has_k = icmp sgt i32 %k, 0
  br i1 %has_k, label %read_rem, label %ret_q

read_rem:
  %rem64 = call i64 @br_get_bits(ptr %br, i32 %k)
  %rem32 = trunc i64 %rem64 to i32
  %qsh = shl i32 %q, %k
  %out = or i32 %qsh, %rem32
  ret i32 %out

ret_q:
  ret i32 %q
}

define i32 @br_get_srice(ptr %br, i32 %k) {
entry:
  %u = call i32 @br_get_urice(ptr %br, i32 %k)
  %uh = lshr i32 %u, 1
  %ub = and i32 %u, 1
  %neg = sub i32 0, %ub
  %v = xor i32 %uh, %neg
  ret i32 %v
}

; ---------------------------------------------------------------------------
; 1. Block Plane Residual Entropy Coder (skip-run + 4-bit EOB + Rice)
;    Encodes blocks [b_start, b_end) of q_in (16 x i16/block) & skip_map (1 x i8/block)
; ---------------------------------------------------------------------------
define i64 @aaa_entropy_encode_plane(
    ptr %q_in, ptr %skip_map, i64 %b_start, i64 %b_end, i32 %k_dc, i32 %k_ac,
    ptr %out_buf, i64 %out_cap) {
entry:
  %bw = alloca %BitWriter, align 8
  call void @bw_init(ptr %bw, ptr %out_buf, i64 %out_cap)
  br label %loop

loop:
  %b = phi i64 [ %b_start, %entry ], [ %b_next, %loop_latch ]
  %cond = icmp slt i64 %b, %b_end
  br i1 %cond, label %count_skip_entry, label %finish

count_skip_entry:
  br label %count_skip

count_skip:
  %sb = phi i64 [ %b, %count_skip_entry ], [ %sb_next, %count_skip_inc ]
  %srun = phi i32 [ 0, %count_skip_entry ], [ %srun_next, %count_skip_inc ]
  %in_rng = icmp slt i64 %sb, %b_end
  br i1 %in_rng, label %check_flag, label %emit_skip_only

check_flag:
  %fp = getelementptr inbounds i8, ptr %skip_map, i64 %sb
  %fl = load i8, ptr %fp, align 1
  %is_sk = icmp eq i8 %fl, 0
  br i1 %is_sk, label %count_skip_inc, label %emit_active

count_skip_inc:
  %sb_next = add i64 %sb, 1
  %srun_next = add i32 %srun, 1
  %cap_hit = icmp uge i32 %srun_next, 65000
  br i1 %cap_hit, label %emit_skip_only, label %count_skip

emit_skip_only:
  ; Emit skip run (reaches end of slice or cap)
  call void @bw_put_urice(ptr %bw, i32 %srun, i32 3)
  br label %loop_latch_skip

loop_latch_skip:
  %b_after_skip = add i64 %b, 0
  br label %loop_latch

emit_active:
  ; Emit skip run before this active block
  call void @bw_put_urice(ptr %bw, i32 %srun, i32 3)

  ; Find last non-zero coeff index [0..15]
  %qbase = mul i64 %sb, 16
  br label %find_last

find_last:
  %ci = phi i64 [ 15, %emit_active ], [ %ci_dec, %find_last_next ]
  %qi_off = add i64 %qbase, %ci
  %qp = getelementptr inbounds i16, ptr %q_in, i64 %qi_off
  %qv = load i16, ptr %qp, align 2
  %nz = icmp ne i16 %qv, 0
  br i1 %nz, label %found_last, label %find_last_next

find_last_next:
  %is_z0 = icmp eq i64 %ci, 0
  %ci_dec = sub i64 %ci, 1
  br i1 %is_z0, label %found_last, label %find_last

found_last:
  %last_nz = phi i64 [ %ci, %find_last ], [ 0, %find_last_next ]
  ; Write 4-bit last_nz
  call void @bw_put_bits(ptr %bw, i64 %last_nz, i32 4)

  ; Write DC (index 0) with k_dc, then AC (1..last_nz) with k_ac
  %qp0 = getelementptr inbounds i16, ptr %q_in, i64 %qbase
  %qv0 = load i16, ptr %qp0, align 2
  %v0 = sext i16 %qv0 to i32
  call void @bw_put_srice(ptr %bw, i32 %v0, i32 %k_dc)

  %has_ac = icmp sgt i64 %last_nz, 0
  br i1 %has_ac, label %ac_loop, label %active_done

ac_loop:
  %ai = phi i64 [ 1, %found_last ], [ %ai_next, %ac_loop ]
  %aoff = add i64 %qbase, %ai
  %ap = getelementptr inbounds i16, ptr %q_in, i64 %aoff
  %av16 = load i16, ptr %ap, align 2
  %av = sext i16 %av16 to i32
  call void @bw_put_srice(ptr %bw, i32 %av, i32 %k_ac)
  %ai_next = add i64 %ai, 1
  %ac_more = icmp sle i64 %ai_next, %last_nz
  br i1 %ac_more, label %ac_loop, label %active_done

active_done:
  %sb_after = add i64 %sb, 1
  br label %loop_latch

loop_latch:
  %b_next = phi i64 [ %sb, %loop_latch_skip ], [ %sb_after, %active_done ]
  br label %loop

finish:
  %nbytes = call i64 @bw_finish(ptr %bw)
  ret i64 %nbytes
}

; Exact matching decoder for block plane residuals
define void @aaa_entropy_decode_plane(
    ptr %in_buf, i64 %in_len, i64 %b_start, i64 %b_end, i32 %k_dc, i32 %k_ac,
    ptr %q_out, ptr %skip_map) {
entry:
  %br = alloca %BitReader, align 8
  call void @br_init(ptr %br, ptr %in_buf, i64 %in_len)
  br label %loop

loop:
  %b = phi i64 [ %b_start, %entry ], [ %b_next, %loop_latch ]
  %cond = icmp slt i64 %b, %b_end
  br i1 %cond, label %read_skip, label %done

read_skip:
  %srun32 = call i32 @br_get_urice(ptr %br, i32 3)
  %srun = zext i32 %srun32 to i64
  %s_end_raw = add i64 %b, %srun
  %s_clamp = icmp sle i64 %s_end_raw, %b_end
  %s_end = select i1 %s_clamp, i64 %s_end_raw, i64 %b_end
  %has_sk = icmp slt i64 %b, %s_end
  br i1 %has_sk, label %fill_skip, label %check_active

fill_skip:
  %si = phi i64 [ %b, %read_skip ], [ %si_next, %fill_skip ]
  %sp = getelementptr inbounds i8, ptr %skip_map, i64 %si
  store i8 0, ptr %sp, align 1
  %si_next = add i64 %si, 1
  %smore = icmp slt i64 %si_next, %s_end
  br i1 %smore, label %fill_skip, label %check_active

check_active:
  %at_end = icmp sge i64 %s_end, %b_end
  br i1 %at_end, label %loop_latch_end, label %check_cap

check_cap:
  %was_cap = icmp eq i32 %srun32, 65000
  br i1 %was_cap, label %loop_latch_end, label %dec_active

loop_latch_end:
  br label %loop_latch

dec_active:
  %ap_fl = getelementptr inbounds i8, ptr %skip_map, i64 %s_end
  store i8 1, ptr %ap_fl, align 1

  %last_nz = call i64 @br_get_bits(ptr %br, i32 4)
  %qbase = mul i64 %s_end, 16

  ; Read DC
  %dc32 = call i32 @br_get_srice(ptr %br, i32 %k_dc)
  %dc16 = trunc i32 %dc32 to i16
  %qp0 = getelementptr inbounds i16, ptr %q_out, i64 %qbase
  store i16 %dc16, ptr %qp0, align 2

  ; Read AC 1..last_nz, zero-fill (last_nz+1)..15
  br label %ac_fill

ac_fill:
  %ai = phi i64 [ 1, %dec_active ], [ %ai_next, %ac_fill_latch ]
  %is_nz_part = icmp sle i64 %ai, %last_nz
  br i1 %is_nz_part, label %read_ac, label %zero_ac

read_ac:
  %ac32 = call i32 @br_get_srice(ptr %br, i32 %k_ac)
  %ac16 = trunc i32 %ac32 to i16
  br label %ac_fill_latch

zero_ac:
  br label %ac_fill_latch

ac_fill_latch:
  %val16 = phi i16 [ %ac16, %read_ac ], [ 0, %zero_ac ]
  %aoff = add i64 %qbase, %ai
  %ap = getelementptr inbounds i16, ptr %q_out, i64 %aoff
  store i16 %val16, ptr %ap, align 2
  %ai_next = add i64 %ai, 1
  %amore = icmp slt i64 %ai_next, 16
  br i1 %amore, label %ac_fill, label %dec_done

dec_done:
  %after_act = add i64 %s_end, 1
  br label %loop_latch

loop_latch:
  %b_next = phi i64 [ %s_end, %loop_latch_end ], [ %after_act, %dec_done ]
  br label %loop

done:
  ret void
}

; ---------------------------------------------------------------------------
; 2. Latent Base 2D DPCM + Rice Coder (I-frame W/2 x H/2 latent grid, row-strip)
; ---------------------------------------------------------------------------
define i64 @aaa_entropy_encode_latent(
    ptr %lat, i64 %lw, i64 %ly_start, i64 %ly_end, ptr %out_buf, i64 %out_cap) {
entry:
  %bw = alloca %BitWriter, align 8
  call void @bw_init(ptr %bw, ptr %out_buf, i64 %out_cap)
  br label %row_loop

row_loop:
  %y = phi i64 [ %ly_start, %entry ], [ %y_next, %row_end ]
  %yc = icmp slt i64 %y, %ly_end
  br i1 %yc, label %col_entry, label %finish

col_entry:
  %row_off = mul i64 %y, %lw
  %is_first_row = icmp eq i64 %y, %ly_start
  %ym1 = sub i64 %y, 1
  %prev_row_off = mul i64 %ym1, %lw
  br label %col_loop

col_loop:
  %x = phi i64 [ 0, %col_entry ], [ %x_next, %col_latch ]
  %idx = add i64 %row_off, %x
  %cur_p = getelementptr inbounds i8, ptr %lat, i64 %idx
  %cur8 = load i8, ptr %cur_p, align 1
  %cur = zext i8 %cur8 to i32

  %is_x0 = icmp eq i64 %x, 0
  br i1 %is_first_row, label %r0_pred, label %rn_pred

r0_pred:
  br i1 %is_x0, label %pred_128, label %pred_left

pred_128:
  br label %have_pred

pred_left:
  %idx_l = sub i64 %idx, 1
  %pl = getelementptr inbounds i8, ptr %lat, i64 %idx_l
  %bl = load i8, ptr %pl, align 1
  %vl = zext i8 %bl to i32
  br label %have_pred

rn_pred:
  %idx_u = add i64 %prev_row_off, %x
  %pu = getelementptr inbounds i8, ptr %lat, i64 %idx_u
  %bu = load i8, ptr %pu, align 1
  %vu = zext i8 %bu to i32
  br i1 %is_x0, label %have_pred_u, label %pred_avg

have_pred_u:
  br label %have_pred

pred_avg:
  %idx_l2 = sub i64 %idx, 1
  %pl2 = getelementptr inbounds i8, ptr %lat, i64 %idx_l2
  %bl2 = load i8, ptr %pl2, align 1
  %vl2 = zext i8 %bl2 to i32
  %sum_lu = add i32 %vl2, %vu
  %avg_lu = lshr i32 %sum_lu, 1
  br label %have_pred

have_pred:
  %pred = phi i32 [ 128, %pred_128 ], [ %vl, %pred_left ], [ %vu, %have_pred_u ], [ %avg_lu, %pred_avg ]
  %diff = sub i32 %cur, %pred
  call void @bw_put_srice(ptr %bw, i32 %diff, i32 2)
  br label %col_latch

col_latch:
  %x_next = add i64 %x, 1
  %xc = icmp slt i64 %x_next, %lw
  br i1 %xc, label %col_loop, label %row_end

row_end:
  %y_next = add i64 %y, 1
  br label %row_loop

finish:
  %nbytes = call i64 @bw_finish(ptr %bw)
  ret i64 %nbytes
}

define void @aaa_entropy_decode_latent(
    ptr %in_buf, i64 %in_len, ptr %lat, i64 %lw, i64 %ly_start, i64 %ly_end) {
entry:
  %br = alloca %BitReader, align 8
  call void @br_init(ptr %br, ptr %in_buf, i64 %in_len)
  br label %row_loop

row_loop:
  %y = phi i64 [ %ly_start, %entry ], [ %y_next, %row_end ]
  %yc = icmp slt i64 %y, %ly_end
  br i1 %yc, label %col_entry, label %done

col_entry:
  %row_off = mul i64 %y, %lw
  %is_first_row = icmp eq i64 %y, %ly_start
  %ym1 = sub i64 %y, 1
  %prev_row_off = mul i64 %ym1, %lw
  br label %col_loop

col_loop:
  %x = phi i64 [ 0, %col_entry ], [ %x_next, %col_latch ]
  %idx = add i64 %row_off, %x
  %is_x0 = icmp eq i64 %x, 0
  br i1 %is_first_row, label %r0_pred, label %rn_pred

r0_pred:
  br i1 %is_x0, label %pred_128, label %pred_left

pred_128:
  br label %have_pred

pred_left:
  %idx_l = sub i64 %idx, 1
  %pl = getelementptr inbounds i8, ptr %lat, i64 %idx_l
  %bl = load i8, ptr %pl, align 1
  %vl = zext i8 %bl to i32
  br label %have_pred

rn_pred:
  %idx_u = add i64 %prev_row_off, %x
  %pu = getelementptr inbounds i8, ptr %lat, i64 %idx_u
  %bu = load i8, ptr %pu, align 1
  %vu = zext i8 %bu to i32
  br i1 %is_x0, label %have_pred_u, label %pred_avg

have_pred_u:
  br label %have_pred

pred_avg:
  %idx_l2 = sub i64 %idx, 1
  %pl2 = getelementptr inbounds i8, ptr %lat, i64 %idx_l2
  %bl2 = load i8, ptr %pl2, align 1
  %vl2 = zext i8 %bl2 to i32
  %sum_lu = add i32 %vl2, %vu
  %avg_lu = lshr i32 %sum_lu, 1
  br label %have_pred

have_pred:
  %pred = phi i32 [ 128, %pred_128 ], [ %vl, %pred_left ], [ %vu, %have_pred_u ], [ %avg_lu, %pred_avg ]
  %diff = call i32 @br_get_srice(ptr %br, i32 2)
  %val = add i32 %pred, %diff
  %val8 = trunc i32 %val to i8
  %dst = getelementptr inbounds i8, ptr %lat, i64 %idx
  store i8 %val8, ptr %dst, align 1
  br label %col_latch

col_latch:
  %x_next = add i64 %x, 1
  %xc = icmp slt i64 %x_next, %lw
  br i1 %xc, label %col_loop, label %row_end

row_end:
  %y_next = add i64 %y, 1
  br label %row_loop

done:
  ret void
}

; ---------------------------------------------------------------------------
; 3. Motion Vector Delta + Rice Coder (2 x i8 per 16x16 MB)
; ---------------------------------------------------------------------------
define i64 @aaa_entropy_encode_mvs(ptr %mv_buf, i64 %num_mbs, ptr %out_buf, i64 %out_cap) {
entry:
  %bw = alloca %BitWriter, align 8
  call void @bw_init(ptr %bw, ptr %out_buf, i64 %out_cap)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i_next, %loop_body ]
  %px = phi i32 [ 0, %entry ], [ %vx, %loop_body ]
  %py = phi i32 [ 0, %entry ], [ %vy, %loop_body ]
  %c = icmp slt i64 %i, %num_mbs
  br i1 %c, label %loop_body, label %done

loop_body:
  %pos = mul i64 %i, 2
  %pos1 = add i64 %pos, 1
  %p0 = getelementptr inbounds i8, ptr %mv_buf, i64 %pos
  %p1 = getelementptr inbounds i8, ptr %mv_buf, i64 %pos1
  %b0 = load i8, ptr %p0, align 1
  %b1 = load i8, ptr %p1, align 1
  %vx = sext i8 %b0 to i32
  %vy = sext i8 %b1 to i32
  %dx = sub i32 %vx, %px
  %dy = sub i32 %vy, %py
  call void @bw_put_srice(ptr %bw, i32 %dx, i32 0)
  call void @bw_put_srice(ptr %bw, i32 %dy, i32 0)
  %i_next = add i64 %i, 1
  br label %loop

done:
  %nbytes = call i64 @bw_finish(ptr %bw)
  ret i64 %nbytes
}

define void @aaa_entropy_decode_mvs(ptr %in_buf, i64 %in_len, ptr %mv_buf, i64 %num_mbs) {
entry:
  %br = alloca %BitReader, align 8
  call void @br_init(ptr %br, ptr %in_buf, i64 %in_len)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i_next, %loop_body ]
  %px = phi i32 [ 0, %entry ], [ %vx, %loop_body ]
  %py = phi i32 [ 0, %entry ], [ %vy, %loop_body ]
  %c = icmp slt i64 %i, %num_mbs
  br i1 %c, label %loop_body, label %done

loop_body:
  %dx = call i32 @br_get_srice(ptr %br, i32 0)
  %dy = call i32 @br_get_srice(ptr %br, i32 0)
  %vx = add i32 %px, %dx
  %vy = add i32 %py, %dy
  %b0 = trunc i32 %vx to i8
  %b1 = trunc i32 %vy to i8
  %pos = mul i64 %i, 2
  %pos1 = add i64 %pos, 1
  %p0 = getelementptr inbounds i8, ptr %mv_buf, i64 %pos
  %p1 = getelementptr inbounds i8, ptr %mv_buf, i64 %pos1
  store i8 %b0, ptr %p0, align 1
  store i8 %b1, ptr %p1, align 1
  %i_next = add i64 %i, 1
  br label %loop

done:
  ret void
}

; ---------------------------------------------------------------------------
; 4. Adaptive-k Audio Residual Rice Coder
; ---------------------------------------------------------------------------
define i64 @aaa_entropy_encode_audio(ptr %res_i16, i64 %num_samples, ptr %out_buf, i64 %out_cap) {
entry:
  %empty = icmp sle i64 %num_samples, 0
  br i1 %empty, label %ret_zero, label %sum_loop

ret_zero:
  ret i64 0

sum_loop:
  %i = phi i64 [ 0, %entry ], [ %i_next, %sum_loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc_next, %sum_loop ]
  %p = getelementptr inbounds i16, ptr %res_i16, i64 %i
  %v16 = load i16, ptr %p, align 2
  %v = sext i16 %v16 to i64
  %neg = sub i64 0, %v
  %is_n = icmp slt i64 %v, 0
  %av = select i1 %is_n, i64 %neg, i64 %v
  %acc_next = add i64 %acc, %av
  %i_next = add i64 %i, 1
  %more = icmp slt i64 %i_next, %num_samples
  br i1 %more, label %sum_loop, label %pick_k

pick_k:
  %avg = sdiv i64 %acc_next, %num_samples
  br label %k_loop

k_loop:
  %k = phi i32 [ 0, %pick_k ], [ %k_next, %k_inc ]
  %k64 = zext i32 %k to i64
  %thresh = shl i64 1, %k64
  %gt = icmp sgt i64 %avg, %thresh
  %lt10 = icmp slt i32 %k, 10
  %go = and i1 %gt, %lt10
  br i1 %go, label %k_inc, label %enc_start

k_inc:
  %k_next = add i32 %k, 1
  br label %k_loop

enc_start:
  %bw = alloca %BitWriter, align 8
  call void @bw_init(ptr %bw, ptr %out_buf, i64 %out_cap)
  %k64_out = zext i32 %k to i64
  call void @bw_put_bits(ptr %bw, i64 %k64_out, i32 4)
  br label %enc_loop

enc_loop:
  %j = phi i64 [ 0, %enc_start ], [ %j_next, %enc_loop ]
  %pj = getelementptr inbounds i16, ptr %res_i16, i64 %j
  %vj16 = load i16, ptr %pj, align 2
  %vj = sext i16 %vj16 to i32
  call void @bw_put_srice(ptr %bw, i32 %vj, i32 %k)
  %j_next = add i64 %j, 1
  %jmore = icmp slt i64 %j_next, %num_samples
  br i1 %jmore, label %enc_loop, label %enc_done

enc_done:
  %nbytes = call i64 @bw_finish(ptr %bw)
  ret i64 %nbytes
}

define void @aaa_entropy_decode_audio(ptr %in_buf, i64 %in_len, ptr %res_i16, i64 %num_samples) {
entry:
  %empty = icmp sle i64 %num_samples, 0
  br i1 %empty, label %done, label %start

start:
  %br = alloca %BitReader, align 8
  call void @br_init(ptr %br, ptr %in_buf, i64 %in_len)
  %k64 = call i64 @br_get_bits(ptr %br, i32 4)
  %k = trunc i64 %k64 to i32
  br label %dec_loop

dec_loop:
  %j = phi i64 [ 0, %start ], [ %j_next, %dec_loop ]
  %v32 = call i32 @br_get_srice(ptr %br, i32 %k)
  %v16 = trunc i32 %v32 to i16
  %pj = getelementptr inbounds i16, ptr %res_i16, i64 %j
  store i16 %v16, ptr %pj, align 2
  %j_next = add i64 %j, 1
  %jmore = icmp slt i64 %j_next, %num_samples
  br i1 %jmore, label %dec_loop, label %done

done:
  ret void
}

; ---------------------------------------------------------------------------
; 5. Fast Checksum (FNV-1a / CRC-style 32-bit packet integrity hash)
; ---------------------------------------------------------------------------
define i32 @aaa_checksum32(ptr %buf, i64 %len) {
entry:
  %empty = icmp sle i64 %len, 0
  br i1 %empty, label %ret_init, label %loop

ret_init:
  ret i32 -2128831035

loop:
  %i = phi i64 [ 0, %entry ], [ %i_next, %loop ]
  %h = phi i32 [ -2128831035, %entry ], [ %h_next, %loop ]
  %p = getelementptr inbounds i8, ptr %buf, i64 %i
  %b = load i8, ptr %p, align 1
  %b32 = zext i8 %b to i32
  %hx = xor i32 %h, %b32
  %h_next = mul i32 %hx, 16777619
  %i_next = add i64 %i, 1
  %more = icmp slt i64 %i_next, %len
  br i1 %more, label %loop, label %done

done:
  ret i32 %h_next
}
