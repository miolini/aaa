; Adaptive Audio-visual Autoencoder (AAA3) — Freestanding Pure LLVM IR WebAssembly Full-Frame Decoder
;
; Zero libc, zero C/C++/Rust, zero external WASM imports!
; Links directly with pure MLIR full-frame lifting kernels (neural_video_ae.mlir, neural_audio_ae.mlir)
; and pure LLVM IR full-frame band entropy coder (bitstream.ll) into site/aaa_decoder.wasm (wasm32 + SIMD128).
; GPU rendering (WebGPU -> WebGL2 -> WebGL) consumes decoded native-res Y/U/V planes directly from WASM memory.

declare i32 @llvm.wasm.memory.size.i32(i32)
declare i32 @llvm.wasm.memory.grow.i32(i32, i32)

; External pure MLIR full-frame neural decoder kernels
declare void @aaa_ff_init_weights(ptr)
declare void @aaa_ff_inv_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_dequant_subband(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_recon_out_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_neural_temp_predict_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_av_extract_video_ctx_ff(ptr, i64, i64, i64, ptr)
declare void @aaa_ff_audio_init_weights(ptr)
declare void @aaa_ff_audio_decode_joint(ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)

; External LLVM IR bitstream primitives
%BitReader = type { ptr, i64, i64, i32, i64 }
declare void @br_init(ptr, ptr, i64)
declare i32  @aaa_ff_decode_band_br(ptr, ptr, i64, i32)
declare void @aaa_entropy_decode_audio_ff(ptr, i64, ptr, ptr, i64, i64)
declare i32  @aaa_checksum32(ptr, i64)

@__heap_base = external global i8
@wasm_heap_ptr = internal global i32 0

; AAA3 Stream Header (32 bytes) & Frame Header (48 bytes)
%WasmStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }
%WasmFrameHdr = type {
  i32, i32, i8, i8, i16, i16, [3 x i16],
  i32, i32, i16, i16, i32, i32, i32, i32
}

%WasmCtx = type {
  i32,          ; 0: w (native)
  i32,          ; 1: h (native)
  i32,          ; 2: pad_w (mult of 32)
  i32,          ; 3: pad_h (mult of 32)
  i32,          ; 4: uv_w  (pad_w / 2)
  i32,          ; 5: uv_h  (pad_h / 2)
  i32,          ; 6: fps
  i32,          ; 7: sr (native)
  i32,          ; 8: ch (native)
  i32,          ; 9: gop
  ptr,          ; 10: stream_buf
  i32,          ; 11: stream_len
  i32,          ; 12: cursor
  i32,          ; 13: frame_idx
  i32,          ; 14: total_frames
  ptr, ptr, ptr,; 15,16,17: rec_y, rec_u, rec_v
  ptr, ptr, ptr,; 18,19,20: prev_y, prev_u, prev_v
  ptr,          ; 21: pred_y (dilated 3x3 temporal conv buffer)
  ptr, ptr, ptr,; 22,23,24: out_y, out_u, out_v (just-decoded frame pointers for WebGPU/WebGL)
  ptr,          ; 25: z_buf (shared i16 lifting buffer: pad_w * pad_h)
  ptr,          ; 26: q_scr (shared i16 band scratch: (pad_w/2)*(pad_h/2))
  ptr, ptr,     ; 27,28: aud_res, aud_rec (i16)
  [64 x i16],   ; 29: ff_weights (5 levels x 8 Q10 weights)
  [256 x i16],  ; 30: aud_weights
  [16 x i32],   ; 31: ctx_v
  [16 x i32],   ; 32: ctx_a
  [16 x i16],   ; 33: temp_w
  [64 x i8],    ; 34: aud_band_flags
  [6 x i32],    ; 35: grp_offs
  [6 x i32],    ; 36: grp_lens
  i32,          ; 37: last_aud_frames
  i32,          ; 38: last_qp
  i32,          ; 39: last_temp_d
  i32,          ; 40: last_frame_bytes
  i32           ; 41: last_frame_type
}

; ---------------------------------------------------------------------------
; Freestanding Memory Helpers (no libc imports)
; ---------------------------------------------------------------------------
define private void @w_memcpy(ptr %dst, ptr %src, i32 %n) {
entry:
  %z = icmp sle i32 %n, 0
  br i1 %z, label %done, label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i32 %i
  %dp = getelementptr inbounds i8, ptr %dst, i32 %i
  %v = load i8, ptr %sp, align 1
  store i8 %v, ptr %dp, align 1
  %inext = add i32 %i, 1
  %more = icmp slt i32 %inext, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

define private void @w_memset(ptr %dst, i8 %val, i32 %n) {
entry:
  %z = icmp sle i32 %n, 0
  br i1 %z, label %done, label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %dp = getelementptr inbounds i8, ptr %dst, i32 %i
  store i8 %val, ptr %dp, align 1
  %inext = add i32 %i, 1
  %more = icmp slt i32 %inext, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

define void @aaa_wasm_reset_heap() {
entry:
  %hb = ptrtoint ptr @__heap_base to i32
  %hb1 = add i32 %hb, 15
  %hb_al = and i32 %hb1, -16
  store i32 %hb_al, ptr @wasm_heap_ptr, align 4
  ret void
}

define i32 @aaa_wasm_alloc(i32 %bytes) {
entry:
  %cur0 = load i32, ptr @wasm_heap_ptr, align 4
  %is_init = icmp eq i32 %cur0, 0
  br i1 %is_init, label %init_hp, label %have_hp
init_hp:
  %hb = ptrtoint ptr @__heap_base to i32
  %hb1 = add i32 %hb, 15
  %hb_al = and i32 %hb1, -16
  br label %have_hp
have_hp:
  %cur = phi i32 [ %cur0, %entry ], [ %hb_al, %init_hp ]
  %b1 = add i32 %bytes, 15
  %bal = and i32 %b1, -16
  %next = add i32 %cur, %bal
  %pages = call i32 @llvm.wasm.memory.size.i32(i32 0)
  %mem_bytes = shl i32 %pages, 16
  %need_grow = icmp ugt i32 %next, %mem_bytes
  br i1 %need_grow, label %do_grow, label %commit
do_grow:
  %diff = sub i32 %next, %mem_bytes
  %diff_p = add i32 %diff, 65535
  %add_pages = lshr i32 %diff_p, 16
  %prev_p = call i32 @llvm.wasm.memory.grow.i32(i32 0, i32 %add_pages)
  %fail = icmp eq i32 %prev_p, -1
  br i1 %fail, label %oom, label %commit
oom:
  ret i32 0
commit:
  store i32 %next, ptr @wasm_heap_ptr, align 4
  %p = inttoptr i32 %cur to ptr
  call void @w_memset(ptr %p, i8 0, i32 %bal)
  ret i32 %cur
}

define private i32 @w_get_u32(ptr %p) {
entry:
  %v = load i32, ptr %p, align 1
  ret i32 %v
}

; Exact match to codec.ll @aaa_ff_band_qstep
define private i64 @w_band_qstep(i64 %qp, i64 %lvl, i64 %num_lvls, i64 %is_hh, i64 %is_ll) {
entry:
  %ll_b = icmp ne i64 %is_ll, 0
  br i1 %ll_b, label %do_ll, label %do_detail
do_ll:
  %q_ll0 = ashr i64 %qp, 4
  %ll_hi = icmp sgt i64 %q_ll0, 384
  %q_ll = select i1 %ll_hi, i64 384, i64 %q_ll0
  br label %clamp
do_detail:
  %d5 = sub i64 5, %num_lvls
  %eff = add i64 %lvl, %d5
  %is0 = icmp eq i64 %eff, 0
  %is1 = icmp eq i64 %eff, 1
  %is2 = icmp eq i64 %eff, 2
  %is3 = icmp eq i64 %eff, 3
  %b0 = mul i64 %qp, 3
  %q3 = mul i64 %qp, 3
  %b1 = ashr i64 %q3, 1
  %q2 = shl i64 %qp, 1
  %b2 = sdiv i64 %q2, 3
  %b3 = sdiv i64 %qp, 3
  %b4 = sdiv i64 %qp, 6
  %s3 = select i1 %is3, i64 %b3, i64 %b4
  %s2 = select i1 %is2, i64 %b2, i64 %s3
  %s1 = select i1 %is1, i64 %b1, i64 %s2
  %base = select i1 %is0, i64 %b0, i64 %s1
  %hh_b = icmp ne i64 %is_hh, 0
  %b3x = mul i64 %base, 3
  %bhh = ashr i64 %b3x, 1
  %q_det = select i1 %hh_b, i64 %bhh, i64 %base
  br label %clamp
clamp:
  %qr = phi i64 [ %q_ll, %do_ll ], [ %q_det, %do_detail ]
  %lt2 = icmp slt i64 %qr, 2
  %c1 = select i1 %lt2, i64 2, i64 %qr
  %gt16k = icmp sgt i64 %c1, 16384
  %c2 = select i1 %gt16k, i64 16384, i64 %c1
  ret i64 %c2
}

define private void @w_dec_band_range(
    ptr %br, ptr %z, ptr %q_scr, i64 %pw, i64 %ph,
    i64 %num_lvls, i64 %lvl_start, i64 %lvl_end, i64 %inc_ll, i64 %qp, i32 %is_intra) {
entry:
  br label %loop
loop:
  %l = phi i64 [ %lvl_start, %entry ], [ %l_next, %loop_body ]
  %more = icmp slt i64 %l, %lvl_end
  br i1 %more, label %loop_body, label %chk_ll
loop_body:
  %sh = add i64 %l, 1
  %bw_s = lshr i64 %pw, %sh
  %bh_s = lshr i64 %ph, %sh
  %area = mul i64 %bw_s, %bh_s
  %qs = call i64 @w_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 0, i64 0)
  %qs_hh = call i64 @w_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 1, i64 0)

  %act_hl32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_scr, i64 %area, i32 0)
  %act_hl = zext i32 %act_hl32 to i64
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 %bw_s, i64 0, i64 %bw_s, i64 %bh_s, i64 %qs, i64 %act_hl)

  %act_lh32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_scr, i64 %area, i32 0)
  %act_lh = zext i32 %act_lh32 to i64
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 0, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %qs, i64 %act_lh)

  %act_hh32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_scr, i64 %area, i32 0)
  %act_hh = zext i32 %act_hh32 to i64
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 %bw_s, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %qs_hh, i64 %act_hh)

  %l_next = add i64 %l, 1
  br label %loop
chk_ll:
  %do_ll = icmp ne i64 %inc_ll, 0
  br i1 %do_ll, label %dec_ll, label %done
dec_ll:
  %llw = lshr i64 %pw, %num_lvls
  %llh = lshr i64 %ph, %num_lvls
  %ll_area = mul i64 %llw, %llh
  %qs_ll = call i64 @w_band_qstep(i64 %qp, i64 %num_lvls, i64 %num_lvls, i64 0, i64 1)
  %act_ll32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_scr, i64 %ll_area, i32 %is_intra)
  %act_ll = zext i32 %act_ll32 to i64
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 0, i64 0, i64 %llw, i64 %llh, i64 %qs_ll, i64 %act_ll)
  br label %done
done:
  ret void
}

define private void @w_plane_inv(ptr %z, ptr %ff_w, i64 %pw, i64 %ph, i64 %num_lvls) {
entry:
  %l0 = sub i64 %num_lvls, 1
  %cw0 = lshr i64 %pw, %l0
  %ch0 = lshr i64 %ph, %l0
  br label %loop
loop:
  %l = phi i64 [ %l0, %entry ], [ %l_next, %body ]
  %cw = phi i64 [ %cw0, %entry ], [ %nw, %body ]
  %ch = phi i64 [ %ch0, %entry ], [ %nh, %body ]
  %more = icmp sge i64 %l, 0
  br i1 %more, label %body, label %done
body:
  %wb = mul i64 %l, 8
  %i1 = add i64 %wb, 1
  %i2 = add i64 %wb, 2
  %i3 = add i64 %wb, 3
  %i4 = add i64 %wb, 4
  %i5 = add i64 %wb, 5
  %i6 = add i64 %wb, 6
  %i7 = add i64 %wb, 7
  %wp0 = getelementptr inbounds i16, ptr %ff_w, i64 %wb
  %wp1 = getelementptr inbounds i16, ptr %ff_w, i64 %i1
  %wp2 = getelementptr inbounds i16, ptr %ff_w, i64 %i2
  %wp3 = getelementptr inbounds i16, ptr %ff_w, i64 %i3
  %wp4 = getelementptr inbounds i16, ptr %ff_w, i64 %i4
  %wp5 = getelementptr inbounds i16, ptr %ff_w, i64 %i5
  %wp6 = getelementptr inbounds i16, ptr %ff_w, i64 %i6
  %wp7 = getelementptr inbounds i16, ptr %ff_w, i64 %i7
  %p0h16 = load i16, ptr %wp0, align 2
  %p1h16 = load i16, ptr %wp1, align 2
  %u0h16 = load i16, ptr %wp2, align 2
  %u1h16 = load i16, ptr %wp3, align 2
  %p0v16 = load i16, ptr %wp4, align 2
  %p1v16 = load i16, ptr %wp5, align 2
  %u0v16 = load i16, ptr %wp6, align 2
  %u1v16 = load i16, ptr %wp7, align 2
  %p0h = sext i16 %p0h16 to i64
  %p1h = sext i16 %p1h16 to i64
  %u0h = sext i16 %u0h16 to i64
  %u1h = sext i16 %u1h16 to i64
  %p0v = sext i16 %p0v16 to i64
  %p1v = sext i16 %p1v16 to i64
  %u0v = sext i16 %u0v16 to i64
  %u1v = sext i16 %u1v16 to i64

  call void @aaa_ff_inv_v_strip(ptr %z, i64 %pw, i64 %ch, i64 0, i64 %cw, i64 %p0v, i64 %p1v, i64 %u0v, i64 %u1v)
  call void @aaa_ff_inv_h_strip(ptr %z, i64 %pw, i64 %cw, i64 0, i64 %ch, i64 %p0h, i64 %p1h, i64 %u0h, i64 %u1h)

  %nw = shl i64 %cw, 1
  %nh = shl i64 %ch, 1
  %l_next = sub i64 %l, 1
  br label %loop
done:
  ret void
}

; ---------------------------------------------------------------------------
; Export: Initialize Decoder from AAA3 Stream Buffer in WASM Linear Memory
; ---------------------------------------------------------------------------
define i32 @aaa_wasm_init(i32 %stream_ptr_i32, i32 %stream_len) {
entry:
  %ok_len = icmp sge i32 %stream_len, 32
  br i1 %ok_len, label %chk_hdr, label %fail
fail:
  ret i32 0

chk_hdr:
  %sbuf = inttoptr i32 %stream_ptr_i32 to ptr
  %s0 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 0
  %magic = load i32, ptr %s0, align 1
  %ok_m = icmp eq i32 %magic, 859914561 ; "AAA3"
  br i1 %ok_m, label %alloc_ctx, label %fail

alloc_ctx:
  %s1 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 1
  %s2 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 2
  %s3 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 3
  %s4 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 4
  %s5 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 5
  %s6 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 6

  %w   = load i32, ptr %s1, align 1
  %h   = load i32, ptr %s2, align 1
  %fps = load i32, ptr %s3, align 1
  %sr  = load i32, ptr %s4, align 1
  %ch  = load i32, ptr %s5, align 1
  %gop = load i32, ptr %s6, align 1

  %pw0 = add i32 %w, 31
  %pw  = and i32 %pw0, -32
  %ph0 = add i32 %h, 31
  %ph  = and i32 %ph0, -32
  %uvw = lshr i32 %pw, 1
  %uvh = lshr i32 %ph, 1

  %ctx_sz_p = getelementptr %WasmCtx, ptr null, i32 1
  %ctx_sz = ptrtoint ptr %ctx_sz_p to i32
  %ctx_i = call i32 @aaa_wasm_alloc(i32 %ctx_sz)
  %ok_c = icmp ne i32 %ctx_i, 0
  br i1 %ok_c, label %init_fields, label %fail

init_fields:
  %ctx = inttoptr i32 %ctx_i to ptr
  %p0  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 0
  %p1  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 1
  %p2  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 5
  %p6  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 6
  %p7  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 7
  %p8  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 8
  %p9  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 9
  %p10 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 11
  %p12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 14
  store i32 %w, ptr %p0, align 4
  store i32 %h, ptr %p1, align 4
  store i32 %pw, ptr %p2, align 4
  store i32 %ph, ptr %p3, align 4
  store i32 %uvw, ptr %p4, align 4
  store i32 %uvh, ptr %p5, align 4
  store i32 %fps, ptr %p6, align 4
  store i32 %sr, ptr %p7, align 4
  store i32 %ch, ptr %p8, align 4
  store i32 %gop, ptr %p9, align 4
  store ptr %sbuf, ptr %p10, align 4
  store i32 %stream_len, ptr %p11, align 4
  store i32 32, ptr %p12, align 4
  store i32 0, ptr %p13, align 4

  br label %cnt_loop

cnt_loop:
  %coff = phi i32 [ 32, %init_fields ], [ %coff_next, %cnt_step ]
  %nf   = phi i32 [ 0, %init_fields ], [ %nf_next, %cnt_step ]
  %c_end = add i32 %coff, 48
  %has_fh = icmp sle i32 %c_end, %stream_len
  br i1 %has_fh, label %cnt_chk, label %cnt_done

cnt_chk:
  %fhp = getelementptr inbounds i8, ptr %sbuf, i32 %coff
  %fm = load i32, ptr %fhp, align 1
  %ok_fm = icmp eq i32 %fm, 1178681665 ; "AAAF"
  br i1 %ok_fm, label %cnt_step, label %cnt_done

cnt_step:
  %pl_p = getelementptr inbounds %WasmFrameHdr, ptr %fhp, i32 0, i32 14
  %plen = load i32, ptr %pl_p, align 1
  %coff_next = add i32 %c_end, %plen
  %nf_next = add i32 %nf, 1
  %ok_pl = icmp sle i32 %coff_next, %stream_len
  br i1 %ok_pl, label %cnt_loop, label %cnt_done

cnt_done:
  %nf_fin = phi i32 [ %nf, %cnt_loop ], [ %nf, %cnt_chk ], [ %nf, %cnt_step ]
  store i32 %nf_fin, ptr %p14, align 4

  ; Allocate plane buffers + ONE shared z_buf + ONE shared q_scr (minimal WASM RAM!)
  %ysz  = mul i32 %pw, %ph
  %uvsz = mul i32 %uvw, %uvh
  %zb_b = shl i32 %ysz, 1
  %qs_b = lshr i32 %zb_b, 2

  %ry_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %ru_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %rv_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %py_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %pu_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %pv_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %pr_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %zb_i   = call i32 @aaa_wasm_alloc(i32 %zb_b)
  %qs_i   = call i32 @aaa_wasm_alloc(i32 %qs_b)
  %ares_i = call i32 @aaa_wasm_alloc(i32 65536)
  %arec_i = call i32 @aaa_wasm_alloc(i32 65536)

  %ry   = inttoptr i32 %ry_i to ptr
  %ru   = inttoptr i32 %ru_i to ptr
  %rv   = inttoptr i32 %rv_i to ptr
  %py   = inttoptr i32 %py_i to ptr
  %pu   = inttoptr i32 %pu_i to ptr
  %pv   = inttoptr i32 %pv_i to ptr
  %pr   = inttoptr i32 %pr_i to ptr
  %zb   = inttoptr i32 %zb_i to ptr
  %qs   = inttoptr i32 %qs_i to ptr
  %ares = inttoptr i32 %ares_i to ptr
  %arec = inttoptr i32 %arec_i to ptr

  call void @w_memset(ptr %ry, i8 128, i32 %ysz)
  call void @w_memset(ptr %ru, i8 128, i32 %uvsz)
  call void @w_memset(ptr %rv, i8 128, i32 %uvsz)
  call void @w_memset(ptr %py, i8 128, i32 %ysz)
  call void @w_memset(ptr %pu, i8 128, i32 %uvsz)
  call void @w_memset(ptr %pv, i8 128, i32 %uvsz)

  %p15 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 27
  %p28 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 28

  store ptr %ry, ptr %p15, align 4
  store ptr %ru, ptr %p16, align 4
  store ptr %rv, ptr %p17, align 4
  store ptr %py, ptr %p18, align 4
  store ptr %pu, ptr %p19, align 4
  store ptr %pv, ptr %p20, align 4
  store ptr %pr, ptr %p21, align 4
  store ptr %ry, ptr %p22, align 4
  store ptr %ru, ptr %p23, align 4
  store ptr %rv, ptr %p24, align 4
  store ptr %zb, ptr %p25, align 4
  store ptr %qs, ptr %p26, align 4
  store ptr %ares, ptr %p27, align 4
  store ptr %arec, ptr %p28, align 4

  %ff_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 0
  %au_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 0
  call void @aaa_ff_init_weights(ptr %ff_w)
  call void @aaa_ff_audio_init_weights(ptr %au_w)
  ret i32 %ctx_i
}

; ---------------------------------------------------------------------------
; Export: Rewind Stream to Frame 0 for Seamless Looping
; ---------------------------------------------------------------------------
define void @aaa_wasm_rewind(i32 %ctx_i32) {
entry:
  %ctx = inttoptr i32 %ctx_i32 to ptr
  %p12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13
  store i32 32, ptr %p12, align 4
  store i32 0, ptr %p13, align 4
  %ff_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 0
  %au_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 0
  call void @aaa_ff_init_weights(ptr %ff_w)
  call void @aaa_ff_audio_init_weights(ptr %au_w)
  ret void
}

; ---------------------------------------------------------------------------
; Export: Decode Next Full-Frame Joint Audio-Visual Frame (1=ok, 0=EOF, -1=err)
; ---------------------------------------------------------------------------
define i32 @aaa_wasm_decode_next(i32 %ctx_i32) {
entry:
  %ctx = inttoptr i32 %ctx_i32 to ptr
  %p10 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 11
  %p12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13

  %sbuf = load ptr, ptr %p10, align 4
  %slen = load i32, ptr %p11, align 4
  %cur  = load i32, ptr %p12, align 4
  %fidx = load i32, ptr %p13, align 4

  %hdr_end = add i32 %cur, 48
  %has_hdr = icmp sle i32 %hdr_end, %slen
  br i1 %has_hdr, label %check_magic, label %ret_eof

ret_eof:
  ret i32 0
ret_err:
  ret i32 -1

check_magic:
  %hdr = getelementptr inbounds i8, ptr %sbuf, i32 %cur
  %h0  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 0
  %h2  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 2
  %h4  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 4
  %h5  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 5
  %h7  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 7
  %h8  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 8
  %h9  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 9
  %h10 = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 10
  %h11 = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 11
  %h12 = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 12
  %h14 = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 14

  %magic = load i32, ptr %h0, align 1
  %ok_m = icmp eq i32 %magic, 1178681665
  br i1 %ok_m, label %check_pl, label %ret_err

check_pl:
  %tot_pl = load i32, ptr %h14, align 1
  %pl_end = add i32 %hdr_end, %tot_pl
  %ok_end = icmp sle i32 %pl_end, %slen
  br i1 %ok_end, label %verify_ck, label %ret_eof

verify_ck:
  %payload = getelementptr inbounds i8, ptr %sbuf, i32 %hdr_end
  %tot64 = zext i32 %tot_pl to i64
  %exp_ck = load i32, ptr %h12, align 1
  %got_ck = call i32 @aaa_checksum32(ptr %payload, i64 %tot64)
  %ok_ck = icmp eq i32 %exp_ck, %got_ck
  br i1 %ok_ck, label %decode_body, label %ret_err

decode_body:
  %ft8   = load i8, ptr %h2, align 1
  %qy16  = load i16, ptr %h4, align 1
  %quv16 = load i16, ptr %h5, align 1
  %ft32  = zext i8 %ft8 to i32
  %qy32  = zext i16 %qy16 to i32
  %quv32 = zext i16 %quv16 to i32
  %ft64  = zext i32 %ft32 to i64
  %qy64  = zext i32 %qy32 to i64
  %quv64 = zext i32 %quv32 to i64

  %ff_w   = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 0
  %temp_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 33, i32 0
  %is_key = icmp eq i32 %ft32, 0
  br i1 %is_key, label %load_key_w, label %chk_tc

load_key_w:
  call void @w_memcpy(ptr %ff_w, ptr %payload, i32 80)
  br label %build_offs

chk_tc:
  %fl16 = load i16, ptr %h10, align 1
  %fl_sh = lshr i16 %fl16, 1
  %dcode = and i16 %fl_sh, 7
  %has_d = icmp ne i16 %dcode, 0
  br i1 %has_d, label %load_tc_w, label %no_w

load_tc_w:
  %dc1 = icmp eq i16 %dcode, 1
  %dc2 = icmp eq i16 %dcode, 2
  %dc3 = icmp eq i16 %dcode, 3
  %td48 = select i1 %dc3, i32 4, i32 8
  %td248 = select i1 %dc2, i32 2, i32 %td48
  %td_val = select i1 %dc1, i32 1, i32 %td248
  call void @w_memcpy(ptr %temp_w, ptr %payload, i32 20)
  br label %build_offs

no_w:
  br label %build_offs

build_offs:
  %w_off  = phi i32 [ 80, %load_key_w ], [ 20, %load_tc_w ], [ 0, %no_w ]
  %temp_d = phi i32 [ 0, %load_key_w ], [ %td_val, %load_tc_w ], [ 0, %no_w ]
  %data_start = add i32 %w_off, 24
  br label %off_loop

off_loop:
  %gi = phi i32 [ 0, %build_offs ], [ %gi_next, %off_loop ]
  %co = phi i32 [ %data_start, %build_offs ], [ %co_next, %off_loop ]
  %op = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 %gi
  %lp = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 %gi
  store i32 %co, ptr %op, align 4
  %to0 = shl i32 %gi, 2
  %to = add i32 %w_off, %to0
  %tp_p = getelementptr inbounds i8, ptr %payload, i32 %to
  %glen = call i32 @w_get_u32(ptr %tp_p)
  store i32 %glen, ptr %lp, align 4
  %co_next = add i32 %co, %glen
  %gi_next = add i32 %gi, 1
  %gmore = icmp slt i32 %gi_next, 6
  br i1 %gmore, label %off_loop, label %dec_planes

dec_planes:
  %p2  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 5
  %p15 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 21
  %p25 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 26

  %pw   = load i32, ptr %p2, align 4
  %ph   = load i32, ptr %p3, align 4
  %uvw  = load i32, ptr %p4, align 4
  %uvh  = load i32, ptr %p5, align 4
  %ry   = load ptr, ptr %p15, align 4
  %ru   = load ptr, ptr %p16, align 4
  %rv   = load ptr, ptr %p17, align 4
  %py   = load ptr, ptr %p18, align 4
  %pu   = load ptr, ptr %p19, align 4
  %pv   = load ptr, ptr %p20, align 4
  %pr   = load ptr, ptr %p21, align 4
  %zb   = load ptr, ptr %p25, align 4
  %qscr = load ptr, ptr %p26, align 4

  %pw64  = zext i32 %pw to i64
  %ph64  = zext i32 %ph to i64
  %uvw64 = zext i32 %uvw to i64
  %uvh64 = zext i32 %uvh to i64
  %td64  = zext i32 %temp_d to i64
  %is_intra = zext i1 %is_key to i32

  %br = alloca %BitReader, align 8

  ; --- Plane Y: Group 0 (HL1), Group 1 (LH1), Group 2 (HH1), Group 3 (L2..L5 + LL5) ---
  %hb_w = lshr i64 %pw64, 1
  %hb_h = lshr i64 %ph64, 1
  %y_area_q = mul i64 %hb_w, %hb_h
  %qs_hl1 = call i64 @w_band_qstep(i64 %qy64, i64 0, i64 5, i64 0, i64 0)
  %qs_hh1 = call i64 @w_band_qstep(i64 %qy64, i64 0, i64 5, i64 1, i64 0)

  %o0p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 0
  %l0p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 0
  %o0  = load i32, ptr %o0p, align 4
  %l0  = load i32, ptr %l0p, align 4
  %l0_64 = zext i32 %l0 to i64
  %g0p = getelementptr inbounds i8, ptr %payload, i32 %o0
  call void @br_init(ptr %br, ptr %g0p, i64 %l0_64)
  %a0_32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %qscr, i64 %y_area_q, i32 0)
  %a0 = zext i32 %a0_32 to i64
  call void @aaa_ff_dequant_subband(ptr %qscr, ptr %zb, i64 %pw64, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 %qs_hl1, i64 %a0)

  %o1p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 1
  %l1p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 1
  %o1  = load i32, ptr %o1p, align 4
  %l1  = load i32, ptr %l1p, align 4
  %l1_64 = zext i32 %l1 to i64
  %g1p = getelementptr inbounds i8, ptr %payload, i32 %o1
  call void @br_init(ptr %br, ptr %g1p, i64 %l1_64)
  %a1_32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %qscr, i64 %y_area_q, i32 0)
  %a1 = zext i32 %a1_32 to i64
  call void @aaa_ff_dequant_subband(ptr %qscr, ptr %zb, i64 %pw64, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %qs_hl1, i64 %a1)

  %o2p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 2
  %l2p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 2
  %o2  = load i32, ptr %o2p, align 4
  %l2  = load i32, ptr %l2p, align 4
  %l2_64 = zext i32 %l2 to i64
  %g2p = getelementptr inbounds i8, ptr %payload, i32 %o2
  call void @br_init(ptr %br, ptr %g2p, i64 %l2_64)
  %a2_32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %qscr, i64 %y_area_q, i32 0)
  %a2 = zext i32 %a2_32 to i64
  call void @aaa_ff_dequant_subband(ptr %qscr, ptr %zb, i64 %pw64, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %qs_hh1, i64 %a2)

  %o3p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 3
  %l3p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 3
  %o3  = load i32, ptr %o3p, align 4
  %l3  = load i32, ptr %l3p, align 4
  %l3_64 = zext i32 %l3 to i64
  %g3p = getelementptr inbounds i8, ptr %payload, i32 %o3
  call void @br_init(ptr %br, ptr %g3p, i64 %l3_64)
  call void @w_dec_band_range(ptr %br, ptr %zb, ptr %qscr, i64 %pw64, i64 %ph64, i64 5, i64 1, i64 5, i64 1, i64 %qy64, i32 %is_intra)

  ; Extract identical 8-dim visual context e_V from Y LL5 before inverse lifting!
  %ctx_v = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 31, i32 0
  %llw_y = lshr i64 %pw64, 5
  %llh_y = lshr i64 %ph64, 5
  call void @aaa_av_extract_video_ctx_ff(ptr %zb, i64 %pw64, i64 %llw_y, i64 %llh_y, ptr %ctx_v)

  ; Optional dilated 3x3 temporal conv prediction
  %has_tc = icmp sgt i32 %temp_d, 0
  br i1 %has_tc, label %do_tc, label %no_tc
do_tc:
  call void @aaa_neural_temp_predict_strip(ptr %py, ptr %pr, ptr %temp_w, i64 %pw64, i64 %ph64, i64 %td64, i64 0, i64 %ph64)
  br label %y_inv
no_tc:
  br label %y_inv
y_inv:
  %py_eff = phi ptr [ %pr, %do_tc ], [ %py, %no_tc ]
  call void @w_plane_inv(ptr %zb, ptr %ff_w, i64 %pw64, i64 %ph64, i64 5)
  call void @aaa_ff_recon_out_strip(ptr %zb, ptr %py_eff, ptr %ry, i64 %pw64, i64 %ph64, i64 %ft64, i64 0, i64 %ph64)

  ; --- Plane U: Group 4 (reuses shared z_buf!) ---
  %o4p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 4
  %l4p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 4
  %o4  = load i32, ptr %o4p, align 4
  %l4  = load i32, ptr %l4p, align 4
  %l4_64 = zext i32 %l4 to i64
  %g4p = getelementptr inbounds i8, ptr %payload, i32 %o4
  call void @br_init(ptr %br, ptr %g4p, i64 %l4_64)
  call void @w_dec_band_range(ptr %br, ptr %zb, ptr %qscr, i64 %uvw64, i64 %uvh64, i64 4, i64 0, i64 4, i64 1, i64 %quv64, i32 %is_intra)
  call void @w_plane_inv(ptr %zb, ptr %ff_w, i64 %uvw64, i64 %uvh64, i64 4)
  call void @aaa_ff_recon_out_strip(ptr %zb, ptr %pu, ptr %ru, i64 %uvw64, i64 %uvh64, i64 %ft64, i64 0, i64 %uvh64)

  ; --- Plane V: Group 5 (reuses shared z_buf!) ---
  %o5p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 5
  %l5p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 5
  %o5  = load i32, ptr %o5p, align 4
  %l5  = load i32, ptr %l5p, align 4
  %l5_64 = zext i32 %l5 to i64
  %g5p = getelementptr inbounds i8, ptr %payload, i32 %o5
  call void @br_init(ptr %br, ptr %g5p, i64 %l5_64)
  call void @w_dec_band_range(ptr %br, ptr %zb, ptr %qscr, i64 %uvw64, i64 %uvh64, i64 4, i64 0, i64 4, i64 1, i64 %quv64, i32 %is_intra)
  call void @w_plane_inv(ptr %zb, ptr %ff_w, i64 %uvw64, i64 %uvh64, i64 4)
  call void @aaa_ff_recon_out_strip(ptr %zb, ptr %pv, ptr %rv, i64 %uvw64, i64 %uvh64, i64 %ft64, i64 0, i64 %uvh64)

  ; --- Full-Frame Joint Audio ---
  %af32 = load i32, ptr %h8, align 1
  %has_aud = icmp sgt i32 %af32, 0
  br i1 %has_aud, label %do_aud, label %finish

do_aud:
  %p8 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 8
  %ch32 = load i32, ptr %p8, align 4
  %ch64 = zext i32 %ch32 to i64
  %af64 = zext i32 %af32 to i64
  %au_w   = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 0
  %ctx_a  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 32, i32 0
  %aud_fl = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 34, i32 0
  %vb32 = load i32, ptr %h7, align 1
  %ab32 = load i32, ptr %h11, align 1
  %aq16 = load i16, ptr %h9, align 1
  %ab64 = zext i32 %ab32 to i64
  %aq64 = zext i16 %aq16 to i64
  %p27 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 27
  %p28 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 28
  %ares = load ptr, ptr %p27, align 4
  %arec = load ptr, ptr %p28, align 4
  %aud_src = getelementptr inbounds i8, ptr %payload, i32 %vb32
  call void @aaa_entropy_decode_audio_ff(ptr %aud_src, i64 %ab64, ptr %ares, ptr %aud_fl, i64 %af64, i64 %ch64)
  call void @aaa_ff_audio_decode_joint(ptr %ares, ptr %arec, ptr %aud_fl, ptr %au_w, ptr %ctx_v, ptr %ctx_a, i64 %af64, i64 %ch64, i64 %aq64)
  br label %finish

finish:
  ; Expose just-decoded buffers (ry/ru/rv) via out_y/u/v, then swap rec <-> prev!
  %p22 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 24
  store ptr %ry, ptr %p22, align 4
  store ptr %ru, ptr %p23, align 4
  store ptr %rv, ptr %p24, align 4
  store ptr %py, ptr %p15, align 4
  store ptr %pu, ptr %p16, align 4
  store ptr %pv, ptr %p17, align 4
  store ptr %ry, ptr %p18, align 4
  store ptr %ru, ptr %p19, align 4
  store ptr %rv, ptr %p20, align 4

  store i32 %pl_end, ptr %p12, align 4
  %fidx1 = add i32 %fidx, 1
  store i32 %fidx1, ptr %p13, align 4
  %p37 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 37
  %p38 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 38
  %p39 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 39
  %p40 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 40
  %p41 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 41
  %fbytes_tot = add i32 %tot_pl, 48
  store i32 %af32, ptr %p37, align 4
  store i32 %qy32, ptr %p38, align 4
  store i32 %temp_d, ptr %p39, align 4
  store i32 %fbytes_tot, ptr %p40, align 4
  store i32 %ft32, ptr %p41, align 4
  ret i32 1
}

; ---------------------------------------------------------------------------
; Export: Query Decoder Info & Live Neural Telemetry (exact 0..22 field API)
; ---------------------------------------------------------------------------
define i32 @aaa_wasm_get_info(i32 %ctx_i32, i32 %field) {
entry:
  %ctx = inttoptr i32 %ctx_i32 to ptr
  switch i32 %field, label %ret_z [
    i32 0,  label %f0
    i32 1,  label %f1
    i32 2,  label %f2
    i32 3,  label %f3
    i32 4,  label %f4
    i32 5,  label %f5
    i32 6,  label %f6
    i32 7,  label %f7
    i32 8,  label %f8
    i32 9,  label %f9
    i32 10, label %f10
    i32 11, label %f11
    i32 12, label %f12
    i32 13, label %f13
    i32 14, label %f14
    i32 15, label %f15
    i32 16, label %f16
    i32 17, label %f17
    i32 18, label %f18
    i32 19, label %f19
    i32 20, label %f20
    i32 21, label %f21
    i32 22, label %f22
  ]
f0:  %g0  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 0
     %v0  = load i32, ptr %g0, align 4
     ret i32 %v0
f1:  %g1  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 1
     %v1  = load i32, ptr %g1, align 4
     ret i32 %v1
f2:  %g2  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 2
     %v2  = load i32, ptr %g2, align 4
     ret i32 %v2
f3:  %g3  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 3
     %v3  = load i32, ptr %g3, align 4
     ret i32 %v3
f4:  %g4  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 4
     %v4  = load i32, ptr %g4, align 4
     ret i32 %v4
f5:  %g5  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 5
     %v5  = load i32, ptr %g5, align 4
     ret i32 %v5
f6:  %g6  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 6
     %v6  = load i32, ptr %g6, align 4
     ret i32 %v6
f7:  %g7  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 7
     %v7  = load i32, ptr %g7, align 4
     ret i32 %v7
f8:  %g8  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 8
     %v8  = load i32, ptr %g8, align 4
     ret i32 %v8
f9:  %g9  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 22
     %p9  = load ptr, ptr %g9, align 4
     %v9  = ptrtoint ptr %p9 to i32
     ret i32 %v9
f10: %g10 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 23
     %p10 = load ptr, ptr %g10, align 4
     %v10 = ptrtoint ptr %p10 to i32
     ret i32 %v10
f11: %g11 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 24
     %p11 = load ptr, ptr %g11, align 4
     %v11 = ptrtoint ptr %p11 to i32
     ret i32 %v11
f12: %g12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 28
     %p12 = load ptr, ptr %g12, align 4
     %v12 = ptrtoint ptr %p12 to i32
     ret i32 %v12
f13: %g13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 37
     %v13 = load i32, ptr %g13, align 4
     ret i32 %v13
f14: %g14 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 38
     %v14 = load i32, ptr %g14, align 4
     ret i32 %v14
f15: %g15 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 0
     %w15 = load i16, ptr %g15, align 2
     %v15 = sext i16 %w15 to i32
     ret i32 %v15
f16: %g16 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 1
     %w16 = load i16, ptr %g16, align 2
     %v16 = sext i16 %w16 to i32
     ret i32 %v16
f17: %g17 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 128
     %w17 = load i16, ptr %g17, align 2
     %v17 = sext i16 %w17 to i32
     ret i32 %v17
f18: %g18 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 39
     %v18 = load i32, ptr %g18, align 4
     ret i32 %v18
f19: %g19 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 40
     %v19 = load i32, ptr %g19, align 4
     ret i32 %v19
f20: %g20 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13
     %v20 = load i32, ptr %g20, align 4
     ret i32 %v20
f21: %g21 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 14
     %v21 = load i32, ptr %g21, align 4
     ret i32 %v21
f22: %g22 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 41
     %v22 = load i32, ptr %g22, align 4
     ret i32 %v22
ret_z:
  ret i32 0
}
