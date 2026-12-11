; Adaptive Audio-visual Autoencoder (AAA3) — Full-Frame Continuous Subband Bitstream Coder (Pure LLVM IR)
;
; Architecture-agnostic, zero external dependencies (compiles natively & to freestanding WASM32 SIMD128).
; ZERO 8x8 blocks, ZERO spatial slices:
;   - 64-bit buffered BitWriter / BitReader (`alwaysinline` + `llvm.cttz.i64`)
;   - @aaa_ff_encode_band_bw / @aaa_ff_decode_band_br :
;       * 1-bit whole-subband active flag (collapses dead fine bands to 1 bit!)
;       * Causal differential adaptive-k Rice mode (`is_diff=1`) for dense intra coarse LL5
;       * Sparse (zero_run, |level|-1, sign) + long-run chunking (65000) + EOB with causal
;         adaptive (k_run, k_mag) Rice coding (`is_diff=0`) for continuous full-frame detail bands
;   - @aaa_entropy_encode_audio_ff / @aaa_entropy_decode_audio_ff :
;       * Full-frame 7-band channel-planar audio latent coder (native 44.1/48 kHz, ZERO resampling!)
;   - @aaa_checksum32 (64-bit word FNV-1a integrity hash)

declare i64 @llvm.cttz.i64(i64, i1)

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

define void @bw_put_bits(ptr %bw, i64 %val, i32 %nbits) alwaysinline {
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

define void @bw_put_urice(ptr %bw, i32 %u, i32 %k) alwaysinline {
entry:
  %q = lshr i32 %u, %k
  %is_esc = icmp uge i32 %q, 12
  br i1 %is_esc, label %esc, label %norm

norm:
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
  call void @bw_put_bits(ptr %bw, i64 4096, i32 13)
  %u64e = zext i32 %u to i64
  call void @bw_put_bits(ptr %bw, i64 %u64e, i32 16)
  ret void

ret_bb:
  ret void
}

define void @bw_put_srice(ptr %bw, i32 %v, i32 %k) alwaysinline {
entry:
  %v1 = shl i32 %v, 1
  %vs = ashr i32 %v, 31
  %u  = xor i32 %v1, %vs
  call void @bw_put_urice(ptr %bw, i32 %u, i32 %k)
  ret void
}

; ---------------------------------------------------------------------------
; BitReader primitives (single-instruction cttz Rice decoding!)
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

define i64 @br_get_bits(ptr %br, i32 %nbits) alwaysinline {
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

define i32 @br_get_urice(ptr %br, i32 %k) alwaysinline {
entry:
  %p_buf = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 0
  %p_pos = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 1
  %p_bb  = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 2
  %p_bc  = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 3
  %p_len = getelementptr inbounds %BitReader, ptr %br, i32 0, i32 4

  %bb0 = load i64, ptr %p_bb, align 8
  %bc0 = load i32, ptr %p_bc, align 4
  %need_ref = icmp slt i32 %bc0, 32
  br i1 %need_ref, label %refill_loop, label %fast_ctz

refill_loop:
  %cbb = phi i64 [ %bb0, %entry ], [ %nbb, %refill_body ]
  %cbc = phi i32 [ %bc0, %entry ], [ %nbc, %refill_body ]
  %want = icmp slt i32 %cbc, 48
  br i1 %want, label %chk_b, label %fast_ctz

chk_b:
  %pos = load i64, ptr %p_pos, align 8
  %len = load i64, ptr %p_len, align 8
  %ok = icmp slt i64 %pos, %len
  br i1 %ok, label %refill_body, label %fast_ctz

refill_body:
  %buf = load ptr, ptr %p_buf, align 8
  %pb = getelementptr inbounds i8, ptr %buf, i64 %pos
  %b8 = load i8, ptr %pb, align 1
  %b64 = zext i8 %b8 to i64
  %bc64 = zext i32 %cbc to i64
  %sh = shl i64 %b64, %bc64
  %nbb = or i64 %cbb, %sh
  %nbc = add i32 %cbc, 8
  %pos1 = add i64 %pos, 1
  store i64 %pos1, ptr %p_pos, align 8
  br label %refill_loop

fast_ctz:
  %bb = phi i64 [ %bb0, %entry ], [ %cbb, %refill_loop ], [ %cbb, %chk_b ]
  %bc = phi i32 [ %bc0, %entry ], [ %cbc, %refill_loop ], [ %cbc, %chk_b ]
  %bb_safe = or i64 %bb, 65536
  %tz64 = call i64 @llvm.cttz.i64(i64 %bb_safe, i1 true)
  %q = trunc i64 %tz64 to i32
  %consume = add i32 %q, 1
  %cons64 = zext i32 %consume to i64
  %bb_after = lshr i64 %bb, %cons64
  %bc_after = sub i32 %bc, %consume

  %is_esc = icmp uge i32 %q, 12
  br i1 %is_esc, label %esc, label %norm

esc:
  %raw = and i64 %bb_after, 65535
  %bb_e = lshr i64 %bb_after, 16
  %bc_e = sub i32 %bc_after, 16
  store i64 %bb_e, ptr %p_bb, align 8
  store i32 %bc_e, ptr %p_bc, align 4
  %raw32 = trunc i64 %raw to i32
  ret i32 %raw32

norm:
  %k64 = zext i32 %k to i64
  %m1 = shl i64 1, %k64
  %mask = sub i64 %m1, 1
  %rem64 = and i64 %bb_after, %mask
  %bb_n = lshr i64 %bb_after, %k64
  %bc_n = sub i32 %bc_after, %k
  store i64 %bb_n, ptr %p_bb, align 8
  store i32 %bc_n, ptr %p_bc, align 4
  %rem32 = trunc i64 %rem64 to i32
  %qsh = shl i32 %q, %k
  %out = or i32 %qsh, %rem32
  ret i32 %out
}

define i32 @br_get_srice(ptr %br, i32 %k) alwaysinline {
entry:
  %u = call i32 @br_get_urice(ptr %br, i32 %k)
  %uh = lshr i32 %u, 1
  %ub = and i32 %u, 1
  %neg = sub i32 0, %ub
  %v = xor i32 %uh, %neg
  ret i32 %v
}

; ---------------------------------------------------------------------------
; 1. Full-Frame Continuous Subband Entropy Encoder
;    is_active = 0 -> emits single '0' bit (entire subband skipped!)
;    is_active = 1 -> emits '1' bit + either:
;      - is_diff != 0: 1D causal differential + adaptive-k signed Rice (intra LL5)
;      - is_diff == 0: sparse (zero_run, |level|-1, sign) + 65000-zero chunk + EOB
; ---------------------------------------------------------------------------
define void @aaa_ff_encode_band_bw(ptr %bw, ptr %q_in, i64 %len, i32 %is_active, i32 %is_diff) {
entry:
  %act_b = icmp ne i32 %is_active, 0
  br i1 %act_b, label %emit_act, label %emit_skip

emit_skip:
  call void @bw_put_bits(ptr %bw, i64 0, i32 1)
  ret void

emit_act:
  call void @bw_put_bits(ptr %bw, i64 1, i32 1)
  %diff_b = icmp ne i32 %is_diff, 0
  br i1 %diff_b, label %diff_loop, label %sparse_loop

; --- Mode A: Dense causal differential coding (intra LL5) ---
diff_loop:
  %di = phi i64 [ 0, %emit_act ], [ %di_next, %diff_body ]
  %prev = phi i32 [ 0, %emit_act ], [ %cur32, %diff_body ]
  %pabs = phi i32 [ 4, %emit_act ], [ %ad, %diff_body ]
  %dmore = icmp slt i64 %di, %len
  br i1 %dmore, label %diff_body, label %ret_done

diff_body:
  %dp = getelementptr inbounds i16, ptr %q_in, i64 %di
  %cur16 = load i16, ptr %dp, align 2
  %cur32 = sext i16 %cur16 to i32
  %delta = sub i32 %cur32, %prev

  %ge24 = icmp sge i32 %pabs, 24
  %ge8  = icmp sge i32 %pabs, 8
  %ge3  = icmp sge i32 %pabs, 3
  %k1 = select i1 %ge3, i32 1, i32 0
  %k2 = select i1 %ge8, i32 2, i32 %k1
  %kd = select i1 %ge24, i32 3, i32 %k2
  call void @bw_put_srice(ptr %bw, i32 %delta, i32 %kd)

  %dneg = icmp slt i32 %delta, 0
  %dm = sub i32 0, %delta
  %ad = select i1 %dneg, i32 %dm, i32 %delta
  %di_next = add i64 %di, 1
  br label %diff_loop

; --- Mode B: Sparse (zero_run, |level|-1, sign) + 65000 chunk + EOB ---
sparse_loop:
  %pos = phi i64 [ 0, %emit_act ], [ %pos_next, %emit_nz ]
  %k_run = phi i32 [ 2, %emit_act ], [ %k_run_next, %emit_nz ]
  %k_mag = phi i32 [ 0, %emit_act ], [ %k_mag_next, %emit_nz ]
  %has_more = icmp slt i64 %pos, %len
  br i1 %has_more, label %scan_z, label %ret_done

scan_z:
  %j = phi i64 [ %pos, %sparse_loop ], [ %j_next4, %scan_z_inc4 ], [ %j_next, %scan_z_inc ]
  %j4 = add i64 %j, 4
  %has4 = icmp sle i64 %j4, %len
  br i1 %has4, label %scan_z_w4, label %scan_z_tail_chk

scan_z_w4:
  %qp4 = getelementptr inbounds i16, ptr %q_in, i64 %j
  %w64 = load i64, ptr %qp4, align 2
  %w_is_z = icmp eq i64 %w64, 0
  br i1 %w_is_z, label %scan_z_inc4, label %scan_z_load

scan_z_inc4:
  %j_next4 = add i64 %j, 4
  br label %scan_z

scan_z_tail_chk:
  %j_end = icmp sge i64 %j, %len
  br i1 %j_end, label %emit_eob, label %scan_z_load

scan_z_load:
  %qp = getelementptr inbounds i16, ptr %q_in, i64 %j
  %qv16 = load i16, ptr %qp, align 2
  %is_z = icmp eq i16 %qv16, 0
  br i1 %is_z, label %scan_z_inc, label %found_nz

scan_z_inc:
  %j_next = add i64 %j, 1
  br label %scan_z

emit_eob:
  call void @bw_put_urice(ptr %bw, i32 0, i32 %k_run)
  ret void

found_nz:
  %run64 = sub i64 %j, %pos
  br label %chunk_loop

chunk_loop:
  %rem = phi i64 [ %run64, %found_nz ], [ %rem_next, %emit_chunk ]
  %kr_c = phi i32 [ %k_run, %found_nz ], [ 4, %emit_chunk ]
  %is_big = icmp sge i64 %rem, 65000
  br i1 %is_big, label %emit_chunk, label %emit_nz

emit_chunk:
  call void @bw_put_urice(ptr %bw, i32 65001, i32 %kr_c)
  %rem_next = sub i64 %rem, 65000
  br label %chunk_loop

emit_nz:
  %rem32 = trunc i64 %rem to i32
  %rsym = add i32 %rem32, 1
  call void @bw_put_urice(ptr %bw, i32 %rsym, i32 %kr_c)

  %qv32 = sext i16 %qv16 to i32
  %is_neg = icmp slt i32 %qv32, 0
  %neg_v = sub i32 0, %qv32
  %mag = select i1 %is_neg, i32 %neg_v, i32 %qv32
  %mag_m1 = sub i32 %mag, 1
  call void @bw_put_urice(ptr %bw, i32 %mag_m1, i32 %k_mag)
  %sbit = zext i1 %is_neg to i64
  call void @bw_put_bits(ptr %bw, i64 %sbit, i32 1)

  ; Causal adaptive k_run from rem32
  %r_ge24 = icmp sge i32 %rem32, 24
  %r_ge8  = icmp sge i32 %rem32, 8
  %r_ge3  = icmp sge i32 %rem32, 3
  %kr1 = select i1 %r_ge3, i32 2, i32 1
  %kr2 = select i1 %r_ge8, i32 3, i32 %kr1
  %k_run_next = select i1 %r_ge24, i32 4, i32 %kr2

  ; Causal adaptive k_mag from mag
  %m_ge16 = icmp sge i32 %mag, 16
  %m_ge6  = icmp sge i32 %mag, 6
  %m_ge2  = icmp sge i32 %mag, 2
  %km1 = select i1 %m_ge2, i32 1, i32 0
  %km2 = select i1 %m_ge6, i32 2, i32 %km1
  %k_mag_next = select i1 %m_ge16, i32 3, i32 %km2

  %pos_next = add i64 %j, 1
  br label %sparse_loop

ret_done:
  ret void
}

; ---------------------------------------------------------------------------
; 2. Exact Matching Full-Frame Continuous Subband Entropy Decoder
;    Returns 1 if band was active (q_out populated), 0 if skipped (q_out untouched).
; ---------------------------------------------------------------------------
define i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_out, i64 %len, i32 %is_diff) {
entry:
  %act_bit = call i64 @br_get_bits(ptr %br, i32 1)
  %is_act = icmp ne i64 %act_bit, 0
  br i1 %is_act, label %dec_act, label %ret_skip

ret_skip:
  ret i32 0

dec_act:
  %diff_b = icmp ne i32 %is_diff, 0
  br i1 %diff_b, label %diff_loop, label %sparse_loop

; --- Mode A: Dense causal differential decode ---
diff_loop:
  %di = phi i64 [ 0, %dec_act ], [ %di_next, %diff_body ]
  %prev = phi i32 [ 0, %dec_act ], [ %cur32, %diff_body ]
  %pabs = phi i32 [ 4, %dec_act ], [ %ad, %diff_body ]
  %dmore = icmp slt i64 %di, %len
  br i1 %dmore, label %diff_body, label %ret_act

diff_body:
  %ge24 = icmp sge i32 %pabs, 24
  %ge8  = icmp sge i32 %pabs, 8
  %ge3  = icmp sge i32 %pabs, 3
  %k1 = select i1 %ge3, i32 1, i32 0
  %k2 = select i1 %ge8, i32 2, i32 %k1
  %kd = select i1 %ge24, i32 3, i32 %k2
  %delta = call i32 @br_get_srice(ptr %br, i32 %kd)
  %cur32 = add i32 %prev, %delta
  %cur16 = trunc i32 %cur32 to i16
  %dp = getelementptr inbounds i16, ptr %q_out, i64 %di
  store i16 %cur16, ptr %dp, align 2

  %dneg = icmp slt i32 %delta, 0
  %dm = sub i32 0, %delta
  %ad = select i1 %dneg, i32 %dm, i32 %delta
  %di_next = add i64 %di, 1
  br label %diff_loop

; --- Mode B: Sparse decode with inline zero-fill ---
sparse_loop:
  %pos = phi i64 [ 0, %dec_act ], [ %pos_chunk, %do_chunk_done ], [ %pos_after_nz, %store_nz ]
  %k_run = phi i32 [ 2, %dec_act ], [ 4, %do_chunk_done ], [ %k_run_next, %store_nz ]
  %k_mag = phi i32 [ 0, %dec_act ], [ %k_mag, %do_chunk_done ], [ %k_mag_next, %store_nz ]
  %has_more = icmp slt i64 %pos, %len
  br i1 %has_more, label %read_sym, label %ret_act

read_sym:
  %rsym = call i32 @br_get_urice(ptr %br, i32 %k_run)
  %is_eob = icmp eq i32 %rsym, 0
  br i1 %is_eob, label %zero_tail_entry, label %chk_chunk

zero_tail_entry:
  br label %zero_tail

zero_tail:
  %zt = phi i64 [ %pos, %zero_tail_entry ], [ %zt_next, %zero_tail_body ]
  %zt_ok = icmp slt i64 %zt, %len
  br i1 %zt_ok, label %zero_tail_body, label %ret_act

zero_tail_body:
  %ztp = getelementptr inbounds i16, ptr %q_out, i64 %zt
  store i16 0, ptr %ztp, align 2
  %zt_next = add i64 %zt, 1
  br label %zero_tail

chk_chunk:
  %is_chunk = icmp eq i32 %rsym, 65001
  br i1 %is_chunk, label %do_chunk_entry, label %do_nz_run

do_chunk_entry:
  %c_end_raw = add i64 %pos, 65000
  %c_ok = icmp sle i64 %c_end_raw, %len
  %c_end = select i1 %c_ok, i64 %c_end_raw, i64 %len
  br label %do_chunk_loop

do_chunk_loop:
  %ci = phi i64 [ %pos, %do_chunk_entry ], [ %ci_next, %do_chunk_body ]
  %cmore = icmp slt i64 %ci, %c_end
  br i1 %cmore, label %do_chunk_body, label %do_chunk_done

do_chunk_body:
  %cp = getelementptr inbounds i16, ptr %q_out, i64 %ci
  store i16 0, ptr %cp, align 2
  %ci_next = add i64 %ci, 1
  br label %do_chunk_loop

do_chunk_done:
  %pos_chunk = phi i64 [ %c_end, %do_chunk_loop ]
  br label %sparse_loop

do_nz_run:
  %zrun32 = sub i32 %rsym, 1
  %zrun64 = zext i32 %zrun32 to i64
  %nz_pos_raw = add i64 %pos, %zrun64
  %nz_ok = icmp sle i64 %nz_pos_raw, %len
  %z_end = select i1 %nz_ok, i64 %nz_pos_raw, i64 %len
  %has_z = icmp slt i64 %pos, %z_end
  br i1 %has_z, label %fill_z, label %read_val

fill_z:
  %fi = phi i64 [ %pos, %do_nz_run ], [ %fi_next, %fill_z ]
  %fp = getelementptr inbounds i16, ptr %q_out, i64 %fi
  store i16 0, ptr %fp, align 2
  %fi_next = add i64 %fi, 1
  %fmore = icmp slt i64 %fi_next, %z_end
  br i1 %fmore, label %fill_z, label %read_val

read_val:
  %mag_m1 = call i32 @br_get_urice(ptr %br, i32 %k_mag)
  %sbit = call i64 @br_get_bits(ptr %br, i32 1)
  %mag = add i32 %mag_m1, 1
  %neg_m = sub i32 0, %mag
  %is_neg = icmp ne i64 %sbit, 0
  %val32 = select i1 %is_neg, i32 %neg_m, i32 %mag
  %val16 = trunc i32 %val32 to i16
  %in_b = icmp slt i64 %nz_pos_raw, %len
  br i1 %in_b, label %store_nz, label %ret_act

store_nz:
  %np = getelementptr inbounds i16, ptr %q_out, i64 %nz_pos_raw
  store i16 %val16, ptr %np, align 2

  %r_ge24 = icmp sge i32 %zrun32, 24
  %r_ge8  = icmp sge i32 %zrun32, 8
  %r_ge3  = icmp sge i32 %zrun32, 3
  %kr1 = select i1 %r_ge3, i32 2, i32 1
  %kr2 = select i1 %r_ge8, i32 3, i32 %kr1
  %k_run_next = select i1 %r_ge24, i32 4, i32 %kr2

  %m_ge16 = icmp sge i32 %mag, 16
  %m_ge6  = icmp sge i32 %mag, 6
  %m_ge2  = icmp sge i32 %mag, 2
  %km1 = select i1 %m_ge2, i32 1, i32 0
  %km2 = select i1 %m_ge6, i32 2, i32 %km1
  %k_mag_next = select i1 %m_ge16, i32 3, i32 %km2

  %pos_after_nz = add i64 %nz_pos_raw, 1
  br label %sparse_loop

ret_act:
  ret i32 1
}

; ---------------------------------------------------------------------------
; 3. Full-Frame 7-Band Audio Entropy Encoder / Decoder
;    Encodes channel-planar lat_in [channels x np] using band_flags[ch*8 + b] (b=0..6).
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
  %bw = alloca %BitWriter, align 8
  call void @bw_init(ptr %bw, ptr %out_buf, i64 %out_cap)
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
  ; Band 0 (A6): offset 0, len m6
  %fp0 = getelementptr inbounds i8, ptr %band_flags, i64 %fbase
  %fl0 = load i8, ptr %fp0, align 1
  %fl0_32 = zext i8 %fl0 to i32
  %qp0 = getelementptr inbounds i16, ptr %lat_in, i64 %cbase
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %qp0, i64 %m6, i32 %fl0_32, i32 0)
  br label %band_loop

band_loop:
  %b = phi i64 [ 1, %ch_body ], [ %b_next, %band_loop ]
  %boff = phi i64 [ %m6, %ch_body ], [ %boff_next, %band_loop ]
  %fi = add i64 %fbase, %b
  %fp = getelementptr inbounds i8, ptr %band_flags, i64 %fi
  %fl = load i8, ptr %fp, align 1
  %fl32 = zext i8 %fl to i32
  %qoff = add i64 %cbase, %boff
  %qp = getelementptr inbounds i16, ptr %lat_in, i64 %qoff
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %qp, i64 %boff, i32 %fl32, i32 0)
  %boff_next = shl i64 %boff, 1
  %b_next = add i64 %b, 1
  %bmore = icmp slt i64 %b_next, 7
  br i1 %bmore, label %band_loop, label %ch_done

ch_done:
  %ch_next = add i64 %ch, 1
  br label %ch_loop

finish:
  %nbytes = call i64 @bw_finish(ptr %bw)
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
  %br = alloca %BitReader, align 8
  call void @br_init(ptr %br, ptr %in_buf, i64 %in_len)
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
  %act0 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %qp0, i64 %m6, i32 0)
  %act0_8 = trunc i32 %act0 to i8
  %fp0 = getelementptr inbounds i8, ptr %band_flags, i64 %fbase
  store i8 %act0_8, ptr %fp0, align 1
  br label %band_loop

band_loop:
  %b = phi i64 [ 1, %ch_body ], [ %b_next, %band_loop ]
  %boff = phi i64 [ %m6, %ch_body ], [ %boff_next, %band_loop ]
  %qoff = add i64 %cbase, %boff
  %qp = getelementptr inbounds i16, ptr %lat_out, i64 %qoff
  %act = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %qp, i64 %boff, i32 0)
  %act8 = trunc i32 %act to i8
  %fi = add i64 %fbase, %b
  %fp = getelementptr inbounds i8, ptr %band_flags, i64 %fi
  store i8 %act8, ptr %fp, align 1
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
; 4. Fast 64-bit Word Packet Checksum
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
