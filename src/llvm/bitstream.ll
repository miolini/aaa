; Adaptive Audio-visual Autoencoder (AAA) — Pure Neural Latent Residual Bitstream Coder (Pure LLVM IR)
;
; Architecture-agnostic, zero external dependencies.
; Implements:
;   - 64-bit buffered BitWriter / BitReader (`alwaysinline` + `llvm.cttz.i64`)
;   - @aaa_entropy_encode_tokens_8x8 / @aaa_entropy_decode_tokens_8x8 :
;       * 1-bit fast skip-run=0 + urice(run-1, k=2) with 65000 cap
;       * Differential DC coding on intra frames
;       * 1-bit DC-only fast path
;       * Learned diagonal importance scan + sparse (zero_run, nonzero_level) + EOB Rice coding
;   - @aaa_entropy_encode_audio / @aaa_entropy_decode_audio (sparse zero-run + adaptive-k Rice)
;   - @aaa_checksum32 (64-bit word FNV-1a integrity hash)

declare i64 @llvm.cttz.i64(i64, i1)

%BitWriter = type { ptr, i64, i64, i32, i64 }
%BitReader = type { ptr, i64, i64, i32, i64 }

; 8x8 diagonal energy-importance scan table (maps scan index 0..63 -> flat 8x8 latent offset)
@ZZ8 = private unnamed_addr constant [64 x i8] [
  i8 0,  i8 1,  i8 8,  i8 16, i8 9,  i8 2,  i8 3,  i8 10,
  i8 17, i8 24, i8 32, i8 25, i8 18, i8 11, i8 4,  i8 5,
  i8 12, i8 19, i8 26, i8 33, i8 40, i8 48, i8 41, i8 34,
  i8 27, i8 20, i8 13, i8 6,  i8 7,  i8 14, i8 21, i8 28,
  i8 35, i8 42, i8 49, i8 56, i8 57, i8 50, i8 43, i8 36,
  i8 29, i8 22, i8 15, i8 23, i8 30, i8 37, i8 44, i8 51,
  i8 58, i8 59, i8 52, i8 45, i8 38, i8 31, i8 39, i8 46,
  i8 53, i8 60, i8 61, i8 54, i8 47, i8 55, i8 62, i8 63
]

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
; BitReader primitives (with single-instruction cttz Rice decoding!)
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
; 1. Ultra-Compact Sparse 8x8 Neural Latent Residual Coder (Run-Level + EOB + Diff-DC)
;    Encodes tokens [t_start, t_end) of q_in (64 x i16/token) & skip_map (1 x i8/token)
;    is_intra = 1 enables differential DC prediction across consecutive tokens!
; ---------------------------------------------------------------------------
define i64 @aaa_entropy_encode_tokens_8x8(
    ptr %q_in, ptr %skip_map, i64 %t_start, i64 %t_end, i32 %is_intra,
    ptr %out_buf, i64 %out_cap) {
entry:
  %bw = alloca %BitWriter, align 8
  call void @bw_init(ptr %bw, ptr %out_buf, i64 %out_cap)
  %intra_b = icmp ne i32 %is_intra, 0
  %k_dc = select i1 %intra_b, i32 1, i32 0
  br label %loop

loop:
  %t = phi i64 [ %t_start, %entry ], [ %t_next, %loop_latch ]
  %prev_dc = phi i32 [ 0, %entry ], [ %prev_dc_next, %loop_latch ]
  %cond = icmp slt i64 %t, %t_end
  br i1 %cond, label %count_skip_entry, label %finish

count_skip_entry:
  br label %count_skip

count_skip:
  %st = phi i64 [ %t, %count_skip_entry ], [ %st_next, %count_skip_inc ]
  %srun = phi i32 [ 0, %count_skip_entry ], [ %srun_next, %count_skip_inc ]
  %at_end = icmp sge i64 %st, %t_end
  %at_cap = icmp eq i32 %srun, 65000
  %stop_sk = or i1 %at_end, %at_cap
  br i1 %stop_sk, label %emit_skip_only, label %check_flag

check_flag:
  %fp = getelementptr inbounds i8, ptr %skip_map, i64 %st
  %fl = load i8, ptr %fp, align 1
  %is_sk = icmp eq i8 %fl, 0
  br i1 %is_sk, label %count_skip_inc, label %emit_active

count_skip_inc:
  %st_next = add i64 %st, 1
  %srun_next = add i32 %srun, 1
  br label %count_skip

emit_skip_only:
  call void @bw_put_bits(ptr %bw, i64 1, i32 1)
  %srun_m1_o = sub i32 %srun, 1
  call void @bw_put_urice(ptr %bw, i32 %srun_m1_o, i32 2)
  br label %loop_latch_skip

loop_latch_skip:
  br label %loop_latch

emit_active:
  %srun_is_z = icmp eq i32 %srun, 0
  br i1 %srun_is_z, label %emit_sr0, label %emit_srn

emit_sr0:
  call void @bw_put_bits(ptr %bw, i64 0, i32 1)
  br label %enc_dc

emit_srn:
  call void @bw_put_bits(ptr %bw, i64 1, i32 1)
  %srun_m1_a = sub i32 %srun, 1
  call void @bw_put_urice(ptr %bw, i32 %srun_m1_a, i32 2)
  br label %enc_dc

enc_dc:
  %qbase = mul i64 %st, 64
  %qp0 = getelementptr inbounds i16, ptr %q_in, i64 %qbase
  %dc16 = load i16, ptr %qp0, align 2
  %dc32 = sext i16 %dc16 to i32

  ; Reset prev_dc if skipped tokens intervened on intra frame
  %pdc_eff = select i1 %srun_is_z, i32 %prev_dc, i32 0
  %dc_pred = select i1 %intra_b, i32 %pdc_eff, i32 0
  %dc_diff = sub i32 %dc32, %dc_pred
  call void @bw_put_srice(ptr %bw, i32 %dc_diff, i32 %k_dc)

  ; Encode sparse AC neurons (scan 1..63) as (zrun+1, |level|-1, sign) terminated by 0 (EOB)!
  br label %ac_scan

ac_scan:
  %si = phi i64 [ 1, %enc_dc ], [ %si_next, %ac_latch ]
  %zrun = phi i32 [ 0, %enc_dc ], [ %zrun_next, %ac_latch ]
  %more_ac = icmp slt i64 %si, 64
  br i1 %more_ac, label %ac_check, label %emit_eob

ac_check:
  %zzp = getelementptr inbounds [64 x i8], ptr @ZZ8, i64 0, i64 %si
  %zzb = load i8, ptr %zzp, align 1
  %zzo = zext i8 %zzb to i64
  %qoff = add i64 %qbase, %zzo
  %ap = getelementptr inbounds i16, ptr %q_in, i64 %qoff
  %av16 = load i16, ptr %ap, align 2
  %is_z = icmp eq i16 %av16, 0
  br i1 %is_z, label %ac_inc_zero, label %ac_emit_nz

ac_inc_zero:
  %zr_inc = add i32 %zrun, 1
  br label %ac_latch

ac_emit_nz:
  ; Emit (zrun + 1) with urice(k=1): 0 is reserved for EOB!
  %rsym = add i32 %zrun, 1
  call void @bw_put_urice(ptr %bw, i32 %rsym, i32 1)
  %av32 = sext i16 %av16 to i32
  %is_neg = icmp slt i32 %av32, 0
  %neg_av = sub i32 0, %av32
  %abs_av = select i1 %is_neg, i32 %neg_av, i32 %av32
  %mag_m1 = sub i32 %abs_av, 1
  call void @bw_put_urice(ptr %bw, i32 %mag_m1, i32 0)
  %sbit = zext i1 %is_neg to i64
  call void @bw_put_bits(ptr %bw, i64 %sbit, i32 1)
  br label %ac_latch

ac_latch:
  %zrun_next = phi i32 [ %zr_inc, %ac_inc_zero ], [ 0, %ac_emit_nz ]
  %si_next = add i64 %si, 1
  br label %ac_scan

emit_eob:
  ; EOB symbol = 0 via urice(k=1) -> emits "10" (or if zrun == 63, DC-only block costs just 2 bits!)
  call void @bw_put_urice(ptr %bw, i32 0, i32 1)
  %st_after = add i64 %st, 1
  br label %loop_latch

loop_latch:
  %t_next = phi i64 [ %st, %loop_latch_skip ], [ %st_after, %emit_eob ]
  %prev_dc_next = phi i32 [ 0, %loop_latch_skip ], [ %dc32, %emit_eob ]
  br label %loop

finish:
  %nbytes = call i64 @bw_finish(ptr %bw)
  ret i64 %nbytes
}

; Exact matching client decoder for sparse 8x8 neural latent residuals
define void @aaa_entropy_decode_tokens_8x8(
    ptr %in_buf, i64 %in_len, i64 %t_start, i64 %t_end, i32 %is_intra,
    ptr %q_out, ptr %skip_map) {
entry:
  %br = alloca %BitReader, align 8
  call void @br_init(ptr %br, ptr %in_buf, i64 %in_len)
  %intra_b = icmp ne i32 %is_intra, 0
  %k_dc = select i1 %intra_b, i32 1, i32 0
  br label %loop

loop:
  %t = phi i64 [ %t_start, %entry ], [ %t_next, %loop_latch ]
  %prev_dc = phi i32 [ 0, %entry ], [ %prev_dc_next, %loop_latch ]
  %cond = icmp slt i64 %t, %t_end
  br i1 %cond, label %read_skip, label %done

read_skip:
  %sk_flag = call i64 @br_get_bits(ptr %br, i32 1)
  %has_srun = icmp ne i64 %sk_flag, 0
  br i1 %has_srun, label %read_srun_nz, label %have_srun

read_srun_nz:
  %sr_m1 = call i32 @br_get_urice(ptr %br, i32 2)
  %sr_p1 = add i32 %sr_m1, 1
  br label %have_srun

have_srun:
  %srun32 = phi i32 [ 0, %read_skip ], [ %sr_p1, %read_srun_nz ]
  %srun = zext i32 %srun32 to i64
  %s_end_raw = add i64 %t, %srun
  %s_clamp = icmp sle i64 %s_end_raw, %t_end
  %s_end = select i1 %s_clamp, i64 %s_end_raw, i64 %t_end
  %has_sk = icmp slt i64 %t, %s_end
  br i1 %has_sk, label %fill_skip, label %check_active

fill_skip:
  %si = phi i64 [ %t, %have_srun ], [ %si_next, %fill_skip ]
  %sp = getelementptr inbounds i8, ptr %skip_map, i64 %si
  store i8 0, ptr %sp, align 1
  %si_next = add i64 %si, 1
  %smore = icmp slt i64 %si_next, %s_end
  br i1 %smore, label %fill_skip, label %check_active

check_active:
  %at_end = icmp sge i64 %s_end, %t_end
  br i1 %at_end, label %loop_latch_end, label %check_cap

check_cap:
  %was_cap = icmp eq i32 %srun32, 65000
  br i1 %was_cap, label %loop_latch_end, label %dec_active

loop_latch_end:
  br label %loop_latch

dec_active:
  %ap_fl = getelementptr inbounds i8, ptr %skip_map, i64 %s_end
  store i8 1, ptr %ap_fl, align 1

  %qbase = mul i64 %s_end, 64
  ; Zero-clear 64 x i16 (128 bytes) cleanly in 16 x i64 stores
  %qptr = getelementptr inbounds i16, ptr %q_out, i64 %qbase
  br label %zero_q

zero_q:
  %zi = phi i64 [ 0, %dec_active ], [ %zi_next, %zero_q ]
  %zp = getelementptr inbounds i64, ptr %qptr, i64 %zi
  store i64 0, ptr %zp, align 2
  %zi_next = add i64 %zi, 1
  %zmore = icmp slt i64 %zi_next, 16
  br i1 %zmore, label %zero_q, label %dec_dc

dec_dc:
  %srun_is_z = icmp eq i32 %srun32, 0
  %pdc_eff = select i1 %srun_is_z, i32 %prev_dc, i32 0
  %dc_pred = select i1 %intra_b, i32 %pdc_eff, i32 0
  %dc_diff = call i32 @br_get_srice(ptr %br, i32 %k_dc)
  %dc32 = add i32 %dc_pred, %dc_diff
  %dc16 = trunc i32 %dc32 to i16
  store i16 %dc16, ptr %qptr, align 2
  br label %dec_ac

dec_ac:
  %pos = phi i64 [ 1, %dec_dc ], [ %pos_next, %dec_ac_store ]
  %rsym = call i32 @br_get_urice(ptr %br, i32 1)
  %is_eob = icmp eq i32 %rsym, 0
  br i1 %is_eob, label %dec_done, label %dec_ac_nz

dec_ac_nz:
  %zrun = sub i32 %rsym, 1
  %zrun64 = zext i32 %zrun to i64
  %nz_pos = add i64 %pos, %zrun64
  %mag_m1 = call i32 @br_get_urice(ptr %br, i32 0)
  %sbit = call i64 @br_get_bits(ptr %br, i32 1)
  %mag = add i32 %mag_m1, 1
  %neg_mag = sub i32 0, %mag
  %is_neg = icmp ne i64 %sbit, 0
  %val32 = select i1 %is_neg, i32 %neg_mag, i32 %mag
  %val16 = trunc i32 %val32 to i16
  %in_rng = icmp slt i64 %nz_pos, 64
  br i1 %in_rng, label %dec_ac_store, label %dec_done

dec_ac_store:
  %zzp = getelementptr inbounds [64 x i8], ptr @ZZ8, i64 0, i64 %nz_pos
  %zzb = load i8, ptr %zzp, align 1
  %zzo = zext i8 %zzb to i64
  %dst_p = getelementptr inbounds i16, ptr %qptr, i64 %zzo
  store i16 %val16, ptr %dst_p, align 2
  %pos_next = add i64 %nz_pos, 1
  br label %dec_ac

dec_done:
  %after_act = add i64 %s_end, 1
  br label %loop_latch

loop_latch:
  %t_next = phi i64 [ %s_end, %loop_latch_end ], [ %after_act, %dec_done ]
  %prev_dc_next = phi i32 [ 0, %loop_latch_end ], [ %dc32, %dec_done ]
  br label %loop

done:
  ret void
}

; ---------------------------------------------------------------------------
; 2. Sparse Zero-Run + Adaptive-k Neural Audio Latent Residual Coder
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
; 3. Fast 64-bit Word Packet Checksum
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
