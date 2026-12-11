; Adaptive Audio-visual Autoencoder (AAA) — Freestanding Pure LLVM IR WebAssembly Decoder
;
; Zero libc, zero C/C++/Rust, zero external WASM imports!
; Links directly with pure MLIR neural kernels (neural_video_ae.mlir, neural_audio_ae.mlir)
; and pure LLVM IR sparse entropy coder (bitstream.ll) into site/aaa_decoder.wasm (wasm32 + SIMD128).
; GPU rendering (WebGPU -> WebGL2 -> WebGL) consumes decoded Y/U/V planes directly from WASM memory.

declare i32 @llvm.wasm.memory.size.i32(i32)
declare i32 @llvm.wasm.memory.grow.i32(i32, i32)

; External pure MLIR & LLVM IR neural decoder kernels
declare void @aaa_neural_ae_init_weights(ptr)
declare void @aaa_neural_temp_predict_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_neural_video_decode_strip(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_av_extract_video_ctx(ptr, ptr, i64, i64, ptr)
declare void @aaa_neural_audio_init_weights(ptr)
declare void @aaa_neural_audio_decode_joint(ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @aaa_entropy_decode_tokens_8x8(ptr, i64, i64, i64, i32, ptr, ptr)
declare void @aaa_entropy_decode_audio(ptr, i64, ptr, i64)
declare i32  @aaa_checksum32(ptr, i64)

@__heap_base = external global i8
@wasm_heap_ptr = internal global i32 0

; AAA2 Stream Header (32 bytes) & Frame Header (48 bytes)
%WasmStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }
%WasmFrameHdr = type {
  i32, i32, i8, i8, i8, i8, [4 x i16],
  i32, i32, i16, i16, i32, i32, i32, i32
}

%WasmCtx = type {
  i32,          ; 0: w
  i32,          ; 1: h
  i32,          ; 2: pad_w
  i32,          ; 3: pad_h
  i32,          ; 4: uv_w
  i32,          ; 5: uv_h
  i32,          ; 6: fps
  i32,          ; 7: sr
  i32,          ; 8: ch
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
  ptr, ptr, ptr,; 25,26,27: q_y, q_u, q_v (i16)
  ptr, ptr, ptr,; 28,29,30: sk_y, sk_u, sk_v (i8)
  ptr, ptr,     ; 31,32: aud_res, aud_rec (i16)
  [256 x i16],  ; 33: ae_weights
  [256 x i16],  ; 34: aud_weights
  [16 x i32],   ; 35: ctx_v
  [16 x i32],   ; 36: ctx_a
  [16 x i16],   ; 37: temp_w
  [16 x i32],   ; 38: slice_offs
  i32,          ; 39: last_aud_frames
  i32,          ; 40: last_qp
  i32,          ; 41: last_temp_d
  i32,          ; 42: last_frame_bytes
  i32           ; 43: last_frame_type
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

; Exact match to codec.ll helpers
define private i32 @w_get_u32(ptr %p) {
entry:
  %v = load i32, ptr %p, align 1
  ret i32 %v
}

define private void @w_sync_dec_weights(ptr %ae_w) {
entry:
  br label %rloop

rloop:
  %r = phi i32 [ 0, %entry ], [ %r_next, %rlatch ]
  %rm = icmp slt i32 %r, 8
  br i1 %rm, label %cloop, label %done

cloop:
  %c = phi i32 [ 0, %rloop ], [ %c_next, %cloop ]
  %r8 = shl i32 %r, 3
  %c8 = shl i32 %c, 3
  %idx = add i32 %r8, %c
  %tidx = add i32 %c8, %r

  %p_ue = getelementptr inbounds i16, ptr %ae_w, i32 %idx
  %iv_e = add i32 %idx, 64
  %p_ve = getelementptr inbounds i16, ptr %ae_w, i32 %iv_e
  %iu_d = add i32 %tidx, 128
  %p_ud = getelementptr inbounds i16, ptr %ae_w, i32 %iu_d
  %iv_d = add i32 %tidx, 192
  %p_vd = getelementptr inbounds i16, ptr %ae_w, i32 %iv_d

  %uv = load i16, ptr %p_ue, align 2
  %vv = load i16, ptr %p_ve, align 2
  store i16 %uv, ptr %p_ud, align 2
  store i16 %vv, ptr %p_vd, align 2

  %c_next = add i32 %c, 1
  %cm = icmp slt i32 %c_next, 8
  br i1 %cm, label %cloop, label %rlatch

rlatch:
  %r_next = add i32 %r, 1
  br label %rloop

done:
  ret void
}

define private void @w_slice_range(i32 %tid, i32 %nt, i32 %total_m, ptr %ms_out, ptr %me_out) {
entry:
  %a0 = mul i32 %tid, %total_m
  %ms = sdiv i32 %a0, %nt
  %t1 = add i32 %tid, 1
  %a1 = mul i32 %t1, %total_m
  %me = sdiv i32 %a1, %nt
  store i32 %ms, ptr %ms_out, align 4
  store i32 %me, ptr %me_out, align 4
  ret void
}

; ---------------------------------------------------------------------------
; Export: Initialize Decoder from AAA2 Stream Buffer in WASM Linear Memory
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
  %ok_m = icmp eq i32 %magic, 843137345 ; "AAA2"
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

  %pw0 = add i32 %w, 15
  %pw  = and i32 %pw0, -16
  %ph0 = add i32 %h, 15
  %ph  = and i32 %ph0, -16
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

  ; Count total frames in stream for gallery timeline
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

  ; Allocate plane, latent, skip, and audio buffers
  %ysz  = mul i32 %pw, %ph
  %uvsz = mul i32 %uvw, %uvh
  %qy_b = shl i32 %ysz, 1
  %qu_b = shl i32 %uvsz, 1
  %nt_y = lshr i32 %ysz, 6
  %nt_u = lshr i32 %uvsz, 6

  %ry_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %ru_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %rv_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %py_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %pu_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %pv_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %pr_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %qy_i   = call i32 @aaa_wasm_alloc(i32 %qy_b)
  %qu_i   = call i32 @aaa_wasm_alloc(i32 %qu_b)
  %qv_i   = call i32 @aaa_wasm_alloc(i32 %qu_b)
  %sky_i  = call i32 @aaa_wasm_alloc(i32 %nt_y)
  %sku_i  = call i32 @aaa_wasm_alloc(i32 %nt_u)
  %skv_i  = call i32 @aaa_wasm_alloc(i32 %nt_u)
  %ares_i = call i32 @aaa_wasm_alloc(i32 65536)
  %arec_i = call i32 @aaa_wasm_alloc(i32 65536)

  %ry   = inttoptr i32 %ry_i to ptr
  %ru   = inttoptr i32 %ru_i to ptr
  %rv   = inttoptr i32 %rv_i to ptr
  %py   = inttoptr i32 %py_i to ptr
  %pu   = inttoptr i32 %pu_i to ptr
  %pv   = inttoptr i32 %pv_i to ptr
  %pr   = inttoptr i32 %pr_i to ptr
  %qy   = inttoptr i32 %qy_i to ptr
  %qu   = inttoptr i32 %qu_i to ptr
  %qv   = inttoptr i32 %qv_i to ptr
  %sky  = inttoptr i32 %sky_i to ptr
  %sku  = inttoptr i32 %sku_i to ptr
  %skv  = inttoptr i32 %skv_i to ptr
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
  %p29 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29
  %p30 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30
  %p31 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 32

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
  store ptr %qy, ptr %p25, align 4
  store ptr %qu, ptr %p26, align 4
  store ptr %qv, ptr %p27, align 4
  store ptr %sky, ptr %p28, align 4
  store ptr %sku, ptr %p29, align 4
  store ptr %skv, ptr %p30, align 4
  store ptr %ares, ptr %p31, align 4
  store ptr %arec, ptr %p32, align 4

  %ae_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 33, i32 0
  %au_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 34, i32 0
  call void @aaa_neural_ae_init_weights(ptr %ae_w)
  call void @aaa_neural_audio_init_weights(ptr %au_w)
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
  %ae_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 33, i32 0
  %au_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 34, i32 0
  call void @aaa_neural_ae_init_weights(ptr %ae_w)
  call void @aaa_neural_audio_init_weights(ptr %au_w)
  ret void
}

; ---------------------------------------------------------------------------
; Export: Decode Next Joint Audio-Visual Frame (returns 1=ok, 0=EOF, -1=err)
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
  %h3  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 3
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
  %ft8  = load i8, ptr %h2, align 1
  %qy8  = load i8, ptr %h3, align 1
  %quv8 = load i8, ptr %h4, align 1
  %ns8  = load i8, ptr %h5, align 1
  %ft32 = zext i8 %ft8 to i32
  %qy32 = zext i8 %qy8 to i32
  %quv32 = zext i8 %quv8 to i32
  %nslices = zext i8 %ns8 to i32
  %ft64 = zext i32 %ft32 to i64
  %qy64 = zext i32 %qy32 to i64
  %quv64 = zext i32 %quv32 to i64

  %ae_w   = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 33, i32 0
  %temp_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 37, i32 0
  %is_key = icmp eq i32 %ft32, 0
  br i1 %is_key, label %load_key_w, label %chk_tc

load_key_w:
  call void @w_memcpy(ptr %ae_w, ptr %payload, i32 256)
  call void @w_sync_dec_weights(ptr %ae_w)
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
  %w_off  = phi i32 [ 256, %load_key_w ], [ 20, %load_tc_w ], [ 0, %no_w ]
  %temp_d = phi i32 [ 0, %load_key_w ], [ %td_val, %load_tc_w ], [ 0, %no_w ]
  %tbl_sz = shl i32 %nslices, 2
  %data_start = add i32 %w_off, %tbl_sz
  br label %off_loop

off_loop:
  %si = phi i32 [ 0, %build_offs ], [ %si_next, %off_loop ]
  %co = phi i32 [ %data_start, %build_offs ], [ %co_next, %off_loop ]
  %op = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 38, i32 %si
  store i32 %co, ptr %op, align 4
  %to0 = shl i32 %si, 2
  %to  = add i32 %w_off, %to0
  %tp_p = getelementptr inbounds i8, ptr %payload, i32 %to
  %sl_len = call i32 @w_get_u32(ptr %tp_p)
  %co_next = add i32 %co, %sl_len
  %si_next = add i32 %si, 1
  %smore = icmp slt i32 %si_next, %nslices
  br i1 %smore, label %off_loop, label %dec_slices_prep

dec_slices_prep:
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
  %p27 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 27
  %p28 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 28
  %p29 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29
  %p30 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30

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
  %qy   = load ptr, ptr %p25, align 4
  %qu   = load ptr, ptr %p26, align 4
  %qv   = load ptr, ptr %p27, align 4
  %sky  = load ptr, ptr %p28, align 4
  %sku  = load ptr, ptr %p29, align 4
  %skv  = load ptr, ptr %p30, align 4

  %pw64  = zext i32 %pw to i64
  %ph64  = zext i32 %ph to i64
  %uvw64 = zext i32 %uvw to i64
  %uvh64 = zext i32 %uvh to i64
  %td64  = zext i32 %temp_d to i64
  %has_tc = icmp sgt i32 %temp_d, 0

  %total_m = lshr i32 %ph, 4
  %tw_y  = lshr i32 %pw, 3
  %tw_uv = lshr i32 %uvw, 3
  %is_intra = zext i1 %is_key to i32
  %ms_p = alloca i32, align 4
  %me_p = alloca i32, align 4
  br label %sl_loop

sl_loop:
  %s = phi i32 [ 0, %dec_slices_prep ], [ %s_next, %sl_done ]
  %sm = icmp slt i32 %s, %nslices
  br i1 %sm, label %sl_body, label %dec_audio

sl_body:
  call void @w_slice_range(i32 %s, i32 %nslices, i32 %total_m, ptr %ms_p, ptr %me_p)
  %ms = load i32, ptr %ms_p, align 4
  %me = load i32, ptr %me_p, align 4
  %ty_s = shl i32 %ms, 1
  %ty_e = shl i32 %me, 1
  %ty_s64 = zext i32 %ty_s to i64
  %ty_e64 = zext i32 %ty_e to i64
  %ms64   = zext i32 %ms to i64
  %me64   = zext i32 %me to i64

  %offp = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 38, i32 %s
  %soff = load i32, ptr %offp, align 4
  %sbuf_sl = getelementptr inbounds i8, ptr %payload, i32 %soff
  %sh0 = getelementptr inbounds i8, ptr %sbuf_sl, i32 0
  %sh1 = getelementptr inbounds i8, ptr %sbuf_sl, i32 4
  %sh2 = getelementptr inbounds i8, ptr %sbuf_sl, i32 8
  %ly = call i32 @w_get_u32(ptr %sh0)
  %lu = call i32 @w_get_u32(ptr %sh1)
  %lv = call i32 @w_get_u32(ptr %sh2)
  %ly64 = zext i32 %ly to i64
  %lu64 = zext i32 %lu to i64
  %lv64 = zext i32 %lv to i64

  %o1 = add i32 12, %ly
  %o2 = add i32 %o1, %lu
  %b0 = getelementptr inbounds i8, ptr %sbuf_sl, i32 12
  %b1 = getelementptr inbounds i8, ptr %sbuf_sl, i32 %o1
  %b2 = getelementptr inbounds i8, ptr %sbuf_sl, i32 %o2

  %yt_s = mul i32 %ty_s, %tw_y
  %yt_e = mul i32 %ty_e, %tw_y
  %ut_s = mul i32 %ms, %tw_uv
  %ut_e = mul i32 %me, %tw_uv
  %yts64 = zext i32 %yt_s to i64
  %yte64 = zext i32 %yt_e to i64
  %uts64 = zext i32 %ut_s to i64
  %ute64 = zext i32 %ut_e to i64

  call void @aaa_entropy_decode_tokens_8x8(ptr %b0, i64 %ly64, i64 %yts64, i64 %yte64, i32 %is_intra, ptr %qy, ptr %sky)
  call void @aaa_entropy_decode_tokens_8x8(ptr %b1, i64 %lu64, i64 %uts64, i64 %ute64, i32 %is_intra, ptr %qu, ptr %sku)
  call void @aaa_entropy_decode_tokens_8x8(ptr %b2, i64 %lv64, i64 %uts64, i64 %ute64, i32 %is_intra, ptr %qv, ptr %skv)

  br i1 %has_tc, label %do_tc, label %no_tc

do_tc:
  %ys_px = shl i64 %ty_s64, 3
  %ye_px = shl i64 %ty_e64, 3
  call void @aaa_neural_temp_predict_strip(ptr %py, ptr %pr, ptr %temp_w, i64 %pw64, i64 %ph64, i64 %td64, i64 %ys_px, i64 %ye_px)
  br label %sl_done

no_tc:
  br label %sl_done

sl_done:
  %py_eff = phi ptr [ %pr, %do_tc ], [ %py, %no_tc ]
  call void @aaa_neural_video_decode_strip(ptr %py_eff, ptr %ry, ptr %ae_w, ptr %qy, ptr %sky, i64 %pw64, i64 %ph64, i64 %qy64, i64 %ft64, i64 %ty_s64, i64 %ty_e64)
  call void @aaa_neural_video_decode_strip(ptr %pu, ptr %ru, ptr %ae_w, ptr %qu, ptr %sku, i64 %uvw64, i64 %uvh64, i64 %quv64, i64 %ft64, i64 %ms64, i64 %me64)
  call void @aaa_neural_video_decode_strip(ptr %pv, ptr %rv, ptr %ae_w, ptr %qv, ptr %skv, i64 %uvw64, i64 %uvh64, i64 %quv64, i64 %ft64, i64 %ms64, i64 %me64)
  %s_next = add i32 %s, 1
  br label %sl_loop

dec_audio:
  %af32 = load i32, ptr %h8, align 1
  %has_aud = icmp sgt i32 %af32, 0
  br i1 %has_aud, label %do_aud, label %finish

do_aud:
  %p8 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 8
  %ch32 = load i32, ptr %p8, align 4
  %ch64 = zext i32 %ch32 to i64
  %af64 = zext i32 %af32 to i64
  %tw_y64 = zext i32 %tw_y to i64
  %th_y32 = lshr i32 %ph, 3
  %th_y64 = zext i32 %th_y32 to i64

  %au_w  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 34, i32 0
  %ctx_v = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 0
  %ctx_a = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 0
  call void @aaa_av_extract_video_ctx(ptr %qy, ptr %sky, i64 %tw_y64, i64 %th_y64, ptr %ctx_v)

  %vb32 = load i32, ptr %h7, align 1
  %ab32 = load i32, ptr %h11, align 1
  %aq16 = load i16, ptr %h9, align 1
  %ab64 = zext i32 %ab32 to i64
  %aq64 = zext i16 %aq16 to i64
  %p31 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 32
  %ares = load ptr, ptr %p31, align 4
  %arec = load ptr, ptr %p32, align 4
  %aud_src = getelementptr inbounds i8, ptr %payload, i32 %vb32
  %nsamp = mul i64 %af64, %ch64
  call void @aaa_entropy_decode_audio(ptr %aud_src, i64 %ab64, ptr %ares, i64 %nsamp)
  call void @aaa_neural_audio_decode_joint(ptr %ares, ptr %arec, ptr %au_w, ptr %ctx_v, ptr %ctx_a, i64 %af64, i64 %ch64, i64 %aq64)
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

  ; Advance cursor & save telemetry
  store i32 %pl_end, ptr %p12, align 4
  %fidx1 = add i32 %fidx, 1
  store i32 %fidx1, ptr %p13, align 4
  %p39 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 39
  %p40 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 40
  %p41 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 41
  %p42 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 43
  %fbytes_tot = add i32 %tot_pl, 48
  store i32 %af32, ptr %p39, align 4
  store i32 %qy32, ptr %p40, align 4
  store i32 %temp_d, ptr %p41, align 4
  store i32 %fbytes_tot, ptr %p42, align 4
  store i32 %ft32, ptr %p43, align 4
  ret i32 1
}

; ---------------------------------------------------------------------------
; Export: Query Decoder Info & Live Neural Telemetry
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
f12: %g12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 32
     %p12 = load ptr, ptr %g12, align 4
     %v12 = ptrtoint ptr %p12 to i32
     ret i32 %v12
f13: %g13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 39
     %v13 = load i32, ptr %g13, align 4
     ret i32 %v13
f14: %g14 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 40
     %v14 = load i32, ptr %g14, align 4
     ret i32 %v14
f15: %g15 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 33, i32 8
     %w15 = load i16, ptr %g15, align 2
     %v15 = sext i16 %w15 to i32
     ret i32 %v15
f16: %g16 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 33, i32 9
     %w16 = load i16, ptr %g16, align 2
     %v16 = sext i16 %w16 to i32
     ret i32 %v16
f17: %g17 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 34, i32 128
     %w17 = load i16, ptr %g17, align 2
     %v17 = sext i16 %w17 to i32
     ret i32 %v17
f18: %g18 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 41
     %v18 = load i32, ptr %g18, align 4
     ret i32 %v18
f19: %g19 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 42
     %v19 = load i32, ptr %g19, align 4
     ret i32 %v19
f20: %g20 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13
     %v20 = load i32, ptr %g20, align 4
     ret i32 %v20
f21: %g21 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 14
     %v21 = load i32, ptr %g21, align 4
     ret i32 %v21
f22: %g22 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 43
     %v22 = load i32, ptr %g22, align 4
     ret i32 %v22
ret_z:
  ret i32 0
}
