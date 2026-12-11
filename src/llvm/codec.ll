; Adaptive Audio-visual Autoencoder (AAA) — Core A/V Codec Engine (Pure LLVM IR)
;
; Architecture-agnostic parallel slice codec orchestrating:
;   - Pure MLIR tiny neural autoencoders (TNRN, online LMS weight adaptation, ME/MC,
;     4x4 orthonormal DCT/IDCT, neural post-enhancer, 1D adaptive neural audio predictor,
;     and multi-agent Nash equilibrium controller)
;   - Pure LLVM IR slice-parallel Golomb-Rice entropy coding & POSIX thread pool
;   - Bit-exact encoder/decoder reference loop with per-client independent post-enhancement

; External MLIR kernels
declare void @aaa_video_downsample_2x2(ptr, ptr, i64, i64, i64, i64)
declare void @aaa_video_tnrn_upsample(ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa_video_tnrn_adapt_weights(ptr, ptr, ptr, i64, i64)
declare void @aaa_video_me_mc_rowstrip(ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa_video_mc_only_rowstrip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_video_neural_enhance(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_video_encode_strip(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_video_decode_strip(ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare i64  @aaa_nash_encoder_step(ptr, ptr, i64)
declare void @aaa_nash_decoder_step(ptr)
declare void @aaa_audio_encode_frame(ptr, ptr, ptr, i64, i64, i64)
declare void @aaa_audio_decode_frame(ptr, ptr, i64, i64, i64)

; External LLVM IR bitstream & threadpool
declare i64  @aaa_entropy_encode_plane(ptr, ptr, i64, i64, i32, i32, ptr, i64)
declare void @aaa_entropy_decode_plane(ptr, i64, i64, i64, i32, i32, ptr, ptr)
declare i64  @aaa_entropy_encode_latent(ptr, i64, i64, i64, ptr, i64)
declare void @aaa_entropy_decode_latent(ptr, i64, ptr, i64, i64, i64)
declare i64  @aaa_entropy_encode_mvs(ptr, i64, ptr, i64)
declare void @aaa_entropy_decode_mvs(ptr, i64, ptr, i64)
declare i64  @aaa_entropy_encode_audio(ptr, i64, ptr, i64)
declare void @aaa_entropy_decode_audio(ptr, i64, ptr, i64)
declare i32  @aaa_checksum32(ptr, i64)

declare ptr    @aaa_tp_create(i64)
declare void   @aaa_tp_run(ptr, ptr, ptr)
declare void   @aaa_tp_destroy(ptr)
declare double @aaa_now_sec()
declare double @aaa_cpu_sec()
declare i64    @aaa_hw_cores()
declare i64    @aaa_default_threads()

; Standard C library I/O & memory
declare ptr  @calloc(i64, i64)
declare ptr  @malloc(i64)
declare void @free(ptr)
declare ptr  @memcpy(ptr, ptr, i64)
declare ptr  @memset(ptr, i32, i64)
declare ptr  @fopen(ptr, ptr)
declare i64  @fread(ptr, i64, i64, ptr)
declare i64  @fwrite(ptr, i64, i64, ptr)
declare i32  @fclose(ptr)
declare i32  @printf(ptr, ...)

; Stream Header (32 bytes)
%AaaStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }

; Frame Header (48 bytes)
%AaaFrameHdr = type {
  i32,        ; 0: magic "AAAF" (0x46414141)
  i32,        ; 1: frame_idx
  i8,         ; 2: frame_type (0=I, 1=P)
  i8,         ; 3: qp_y
  i8,         ; 4: qp_uv
  i8,         ; 5: num_slices
  [4 x i16],  ; 6: adapted tiny autoencoder weights theta_E
  i32,        ; 7: video_bytes
  i32,        ; 8: audio_frames
  i16,        ; 9: audio_qa
  i16,        ; 10: reserved
  i32,        ; 11: audio_bytes
  i32,        ; 12: checksum32
  i32,        ; 13: nash_gap_milli
  i32         ; 14: total_payload_bytes
}

; Codec Session Context
%AaaCtx = type {
  i64,          ; 0: w (original)
  i64,          ; 1: h (original)
  i64,          ; 2: pad_w (mult of 16)
  i64,          ; 3: pad_h (mult of 16)
  i64,          ; 4: uv_w  (pad_w / 2)
  i64,          ; 5: uv_h  (pad_h / 2)
  i64,          ; 6: fps
  i64,          ; 7: sample_rate
  i64,          ; 8: channels
  i64,          ; 9: gop_size
  i64,          ; 10: num_threads
  ptr,          ; 11: ThreadPool*
  ptr, ptr, ptr, ; 12,13,14: src_y, src_u, src_v
  ptr, ptr, ptr, ; 15,16,17: lat_y, lat_u, lat_v
  ptr, ptr, ptr, ; 18,19,20: pred_y, pred_u, pred_v
  ptr, ptr, ptr, ; 21,22,23: rec_y, rec_u, rec_v
  ptr, ptr, ptr, ; 24,25,26: prev_y, prev_u, prev_v
  ptr, ptr, ptr, ; 27,28,29: enh_y, enh_u, enh_v
  ptr, ptr, ptr, ; 30,31,32: q_y, q_u, q_v (i16)
  ptr, ptr, ptr, ; 33,34,35: sk_y, sk_u, sk_v (i8)
  ptr,           ; 36: mv_buf (i8)
  [16 x ptr],    ; 37: slice_bufs
  [16 x i64],    ; 38: slice_lens
  [16 x i64],    ; 39: slice_p1_end
  i64,           ; 40: slice_cap
  i64,           ; 41: cur_frame_type
  i64,           ; 42: cur_qp_y
  i64,           ; 43: cur_qp_uv
  i64,           ; 44: cur_num_slices (from packet header on decode)
  [16 x i16],    ; 45: cur_weights
  ptr,           ; 46: dec_video_payload
  [16 x i64],    ; 47: dec_slice_offs
  [16 x float],  ; 48: nash_enc_state
  [16 x float],  ; 49: nash_dec_state
  i64,           ; 50: dec_tau
  i64,           ; 51: dec_strength
  ptr, ptr, ptr, ; 52,53,54: aud_in, aud_res, aud_rec (i16)
  i64,           ; 55: aud_cap_samples
  ptr,           ; 56: pkt_buf (assembled packet payload buffer)
  i64            ; 57: pkt_cap
}

@.mode_rb = private unnamed_addr constant [3 x i8] c"rb\00"
@.mode_wb = private unnamed_addr constant [3 x i8] c"wb\00"
@.fmt_enc_done = private unnamed_addr constant [114 x i8] c"AAA encode: %lld frames (%lldx%lld @ %lldfps) | %.2f FPS | %.2f Mbps (%.1fx) | CPU load: %.1f%% | Nash gap: %.4f\0A\00"
@.fmt_dec_done = private unnamed_addr constant [84 x i8] c"AAA decode: %lld frames (%lldx%lld) | %.2f FPS | CPU load: %.1f%% | TNRN w=(%d,%d)\0A\00"
@.fmt_bench = private unnamed_addr constant [121 x i8] c"AAA bench (%lldx%lld, %lld frames, %lld thr): ENC %.2f FPS (CPU %.1f%%) | DEC %.2f FPS (CPU %.1f%%) | %.2f Mbps (%.1fx)\0A\00"
@.fmt_err_open = private unnamed_addr constant [32 x i8] c"AAA ERROR: failed to open file\0A\00"
@.fmt_err_hdr  = private unnamed_addr constant [36 x i8] c"AAA ERROR: invalid AAA1 stream hdr\0A\00"

define void @put_u32(ptr %p, i32 %v) {
entry:
  store i32 %v, ptr %p, align 1
  ret void
}

define i32 @get_u32(ptr %p) {
entry:
  %v = load i32, ptr %p, align 1
  ret i32 %v
}

define void @slice_mb_range(i64 %tid, i64 %nt, i64 %total_mby, ptr %out_s, ptr %out_e) {
entry:
  %s0 = mul i64 %tid, %total_mby
  %s  = sdiv i64 %s0, %nt
  %t1 = add i64 %tid, 1
  %e0 = mul i64 %t1, %total_mby
  %e  = sdiv i64 %e0, %nt
  store i64 %s, ptr %out_s, align 8
  store i64 %e, ptr %out_e, align 8
  ret void
}

; ---------------------------------------------------------------------------
; Create & Destroy Context
; ---------------------------------------------------------------------------
define ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads_in) {
entry:
  %sz_p = getelementptr %AaaCtx, ptr null, i32 1
  %sz = ptrtoint ptr %sz_p to i64
  %ctx = call ptr @calloc(i64 1, i64 %sz)

  %w15 = add i64 %w, 15
  %pad_w = and i64 %w15, -16
  %h15 = add i64 %h, 15
  %pad_h = and i64 %h15, -16
  %uv_w = lshr i64 %pad_w, 1
  %uv_h = lshr i64 %pad_h, 1

  %use_def = icmp sle i64 %threads_in, 0
  %def_t = call i64 @aaa_default_threads()
  %nt0 = select i1 %use_def, i64 %def_t, i64 %threads_in
  %gt16 = icmp sgt i64 %nt0, 16
  %nt = select i1 %gt16, i64 16, i64 %nt0

  %p0  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 0
  %p1  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 1
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p6  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 6
  %p7  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 7
  %p8  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 8
  %p9  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 9
  %p10 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11

  store i64 %w, ptr %p0, align 8
  store i64 %h, ptr %p1, align 8
  store i64 %pad_w, ptr %p2, align 8
  store i64 %pad_h, ptr %p3, align 8
  store i64 %uv_w, ptr %p4, align 8
  store i64 %uv_h, ptr %p5, align 8
  store i64 %fps, ptr %p6, align 8
  store i64 %sr, ptr %p7, align 8
  store i64 %ch, ptr %p8, align 8
  store i64 %gop, ptr %p9, align 8
  store i64 %nt, ptr %p10, align 8
  %tp = call ptr @aaa_tp_create(i64 %nt)
  store ptr %tp, ptr %p11, align 8

  %y_sz0 = mul i64 %pad_w, %pad_h
  %y_sz  = add i64 %y_sz0, 128
  %uv_sz0 = mul i64 %uv_w, %uv_h
  %uv_sz  = add i64 %uv_sz0, 128
  %ly_sz = add i64 %uv_sz0, 128
  %luv_sz0 = lshr i64 %uv_sz0, 2
  %luv_sz = add i64 %luv_sz0, 128

  %src_y  = call ptr @calloc(i64 %y_sz, i64 1)
  %src_u  = call ptr @calloc(i64 %uv_sz, i64 1)
  %src_v  = call ptr @calloc(i64 %uv_sz, i64 1)
  %lat_y  = call ptr @calloc(i64 %ly_sz, i64 1)
  %lat_u  = call ptr @calloc(i64 %luv_sz, i64 1)
  %lat_v  = call ptr @calloc(i64 %luv_sz, i64 1)
  %pred_y = call ptr @calloc(i64 %y_sz, i64 1)
  %pred_u = call ptr @calloc(i64 %uv_sz, i64 1)
  %pred_v = call ptr @calloc(i64 %uv_sz, i64 1)
  %rec_y  = call ptr @calloc(i64 %y_sz, i64 1)
  %rec_u  = call ptr @calloc(i64 %uv_sz, i64 1)
  %rec_v  = call ptr @calloc(i64 %uv_sz, i64 1)
  %prev_y = call ptr @calloc(i64 %y_sz, i64 1)
  %prev_u = call ptr @calloc(i64 %uv_sz, i64 1)
  %prev_v = call ptr @calloc(i64 %uv_sz, i64 1)
  %enh_y  = call ptr @calloc(i64 %y_sz, i64 1)
  %enh_u  = call ptr @calloc(i64 %uv_sz, i64 1)
  %enh_v  = call ptr @calloc(i64 %uv_sz, i64 1)

  %q_y = call ptr @calloc(i64 %y_sz, i64 2)
  %q_u = call ptr @calloc(i64 %uv_sz, i64 2)
  %q_v = call ptr @calloc(i64 %uv_sz, i64 2)
  %nb_y = add i64 %y_sz0, 64
  %nb_uv = add i64 %uv_sz0, 64
  %sk_y = call ptr @calloc(i64 %nb_y, i64 1)
  %sk_u = call ptr @calloc(i64 %nb_uv, i64 1)
  %sk_v = call ptr @calloc(i64 %nb_uv, i64 1)
  %mb_cnt = lshr i64 %y_sz0, 8
  %mv_sz = mul i64 %mb_cnt, 2
  %mv_sz2 = add i64 %mv_sz, 128
  %mv_buf = call ptr @calloc(i64 %mv_sz2, i64 1)

  %f12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %f13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %f14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %f15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %f16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %f17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %f18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %f19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %f20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %f21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %f22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %f23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %f24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %f25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %f26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %f27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %f28 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 28
  %f29 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29
  %f30 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 30
  %f31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %f32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %f33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %f34 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 34
  %f35 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35
  %f36 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36

  store ptr %src_y,  ptr %f12, align 8
  store ptr %src_u,  ptr %f13, align 8
  store ptr %src_v,  ptr %f14, align 8
  store ptr %lat_y,  ptr %f15, align 8
  store ptr %lat_u,  ptr %f16, align 8
  store ptr %lat_v,  ptr %f17, align 8
  store ptr %pred_y, ptr %f18, align 8
  store ptr %pred_u, ptr %f19, align 8
  store ptr %pred_v, ptr %f20, align 8
  store ptr %rec_y,  ptr %f21, align 8
  store ptr %rec_u,  ptr %f22, align 8
  store ptr %rec_v,  ptr %f23, align 8
  store ptr %prev_y, ptr %f24, align 8
  store ptr %prev_u, ptr %f25, align 8
  store ptr %prev_v, ptr %f26, align 8
  store ptr %enh_y,  ptr %f27, align 8
  store ptr %enh_u,  ptr %f28, align 8
  store ptr %enh_v,  ptr %f29, align 8
  store ptr %q_y,    ptr %f30, align 8
  store ptr %q_u,    ptr %f31, align 8
  store ptr %q_v,    ptr %f32, align 8
  store ptr %sk_y,   ptr %f33, align 8
  store ptr %sk_u,   ptr %f34, align 8
  store ptr %sk_v,   ptr %f35, align 8
  store ptr %mv_buf, ptr %f36, align 8

  %sl_base = sdiv i64 %y_sz, %nt
  %sl_pad  = add i64 %sl_base, 262144
  %sl_cap  = mul i64 %sl_pad, 3
  %f40 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 40
  store i64 %sl_cap, ptr %f40, align 8

  br label %alloc_slices

alloc_slices:
  %si = phi i64 [ 0, %entry ], [ %si_next, %alloc_slices ]
  %sb = call ptr @malloc(i64 %sl_cap)
  %sbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 %si
  store ptr %sb, ptr %sbp, align 8
  %si_next = add i64 %si, 1
  %smore = icmp slt i64 %si_next, %nt
  br i1 %smore, label %alloc_slices, label %init_rest

init_rest:
  ; Initial tiny autoencoder weights theta_E = [w_grad=56, w_diag=14, w_lap=8, act_clip=48]
  %w0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 0
  %w1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 1
  %w2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 2
  %w3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 3
  store i16 56, ptr %w0, align 2
  store i16 14, ptr %w1, align 2
  store i16 8,  ptr %w2, align 2
  store i16 48, ptr %w3, align 2

  %ns1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48, i64 1
  %ns2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48, i64 2
  store float 1.25, ptr %ns1, align 4
  store float 0.14, ptr %ns2, align 4

  %f50 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 50
  %f51 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51
  store i64 4, ptr %f50, align 8
  store i64 4, ptr %f51, align 8

  %aud_cap = add i64 0, 16384
  %a_in  = call ptr @calloc(i64 %aud_cap, i64 2)
  %a_res = call ptr @calloc(i64 %aud_cap, i64 2)
  %a_rec = call ptr @calloc(i64 %aud_cap, i64 2)
  %f52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52
  %f53 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 53
  %f54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %f55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  store ptr %a_in,  ptr %f52, align 8
  store ptr %a_res, ptr %f53, align 8
  store ptr %a_rec, ptr %f54, align 8
  store i64 %aud_cap, ptr %f55, align 8

  ; Assembled packet buffer (sized >= 3 * y_sz + 512KB)
  %pk0 = mul i64 %y_sz, 3
  %pkt_cap = add i64 %pk0, 524288
  %pkt_buf = call ptr @malloc(i64 %pkt_cap)
  %f56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %f57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  store ptr %pkt_buf, ptr %f56, align 8
  store i64 %pkt_cap, ptr %f57, align 8

  ret ptr %ctx
}

define void @aaa_ctx_destroy(ptr %ctx) {
entry:
  %is_null = icmp eq ptr %ctx, null
  br i1 %is_null, label %ret_bb, label %work

work:
  %p10 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11
  %nt = load i64, ptr %p10, align 8
  %tp = load ptr, ptr %p11, align 8
  call void @aaa_tp_destroy(ptr %tp)

  br label %free_slices

free_slices:
  %si = phi i64 [ 0, %work ], [ %si_next, %free_slices ]
  %sbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 %si
  %sb = load ptr, ptr %sbp, align 8
  call void @free(ptr %sb)
  %si_next = add i64 %si, 1
  %smore = icmp slt i64 %si_next, %nt
  br i1 %smore, label %free_slices, label %free_actual

free_actual:
  %b12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %b13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %b14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %b15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %b16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %b17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %b18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %b19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %b20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %b21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %b22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %b23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %b24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %b25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %b26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %b27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %b28 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 28
  %b29 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29
  %b30 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 30
  %b31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %b32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %b33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %b34 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 34
  %b35 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35
  %b36 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36
  %b52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52
  %b53 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 53
  %b54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %b56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56

  %v12 = load ptr, ptr %b12, align 8
  %v13 = load ptr, ptr %b13, align 8
  %v14 = load ptr, ptr %b14, align 8
  %v15 = load ptr, ptr %b15, align 8
  %v16 = load ptr, ptr %b16, align 8
  %v17 = load ptr, ptr %b17, align 8
  %v18 = load ptr, ptr %b18, align 8
  %v19 = load ptr, ptr %b19, align 8
  %v20 = load ptr, ptr %b20, align 8
  %v21 = load ptr, ptr %b21, align 8
  %v22 = load ptr, ptr %b22, align 8
  %v23 = load ptr, ptr %b23, align 8
  %v24 = load ptr, ptr %b24, align 8
  %v25 = load ptr, ptr %b25, align 8
  %v26 = load ptr, ptr %b26, align 8
  %v27 = load ptr, ptr %b27, align 8
  %v28 = load ptr, ptr %b28, align 8
  %v29 = load ptr, ptr %b29, align 8
  %v30 = load ptr, ptr %b30, align 8
  %v31 = load ptr, ptr %b31, align 8
  %v32 = load ptr, ptr %b32, align 8
  %v33 = load ptr, ptr %b33, align 8
  %v34 = load ptr, ptr %b34, align 8
  %v35 = load ptr, ptr %b35, align 8
  %v36 = load ptr, ptr %b36, align 8
  %v52 = load ptr, ptr %b52, align 8
  %v53 = load ptr, ptr %b53, align 8
  %v54 = load ptr, ptr %b54, align 8
  %v56 = load ptr, ptr %b56, align 8

  call void @free(ptr %v12)
  call void @free(ptr %v13)
  call void @free(ptr %v14)
  call void @free(ptr %v15)
  call void @free(ptr %v16)
  call void @free(ptr %v17)
  call void @free(ptr %v18)
  call void @free(ptr %v19)
  call void @free(ptr %v20)
  call void @free(ptr %v21)
  call void @free(ptr %v22)
  call void @free(ptr %v23)
  call void @free(ptr %v24)
  call void @free(ptr %v25)
  call void @free(ptr %v26)
  call void @free(ptr %v27)
  call void @free(ptr %v28)
  call void @free(ptr %v29)
  call void @free(ptr %v30)
  call void @free(ptr %v31)
  call void @free(ptr %v32)
  call void @free(ptr %v33)
  call void @free(ptr %v34)
  call void @free(ptr %v35)
  call void @free(ptr %v36)
  call void @free(ptr %v52)
  call void @free(ptr %v53)
  call void @free(ptr %v54)
  call void @free(ptr %v56)
  call void @free(ptr %ctx)
  br label %ret_bb

ret_bb:
  ret void
}

; ---------------------------------------------------------------------------
; Plane I/O helpers (with edge-replication padding to mult-of-16)
; ---------------------------------------------------------------------------
define i32 @read_plane_padded(ptr %fp, ptr %dst, i64 %w, i64 %h, i64 %pad_w, i64 %pad_h) {
entry:
  %same_w = icmp eq i64 %w, %pad_w
  br i1 %same_w, label %fast_read, label %row_read_entry

fast_read:
  %bytes = mul i64 %w, %h
  %got = call i64 @fread(ptr %dst, i64 1, i64 %bytes, ptr %fp)
  %ok = icmp eq i64 %got, %bytes
  br i1 %ok, label %pad_rows_check, label %eof

row_read_entry:
  br label %row_read

row_read:
  %y = phi i64 [ 0, %row_read_entry ], [ %y_next, %row_pad_x ]
  %roff = mul i64 %y, %pad_w
  %rptr = getelementptr inbounds i8, ptr %dst, i64 %roff
  %rgot = call i64 @fread(ptr %rptr, i64 1, i64 %w, ptr %fp)
  %rok = icmp eq i64 %rgot, %w
  br i1 %rok, label %row_pad_x, label %eof

row_pad_x:
  %wm1 = sub i64 %w, 1
  %lp = getelementptr inbounds i8, ptr %rptr, i64 %wm1
  %lv = load i8, ptr %lp, align 1
  %lvi = zext i8 %lv to i32
  %rem_x = sub i64 %pad_w, %w
  %rp_end = getelementptr inbounds i8, ptr %rptr, i64 %w
  call ptr @memset(ptr %rp_end, i32 %lvi, i64 %rem_x)
  %y_next = add i64 %y, 1
  %ymore = icmp slt i64 %y_next, %h
  br i1 %ymore, label %row_read, label %pad_rows_check

pad_rows_check:
  %need_pad_y = icmp slt i64 %h, %pad_h
  br i1 %need_pad_y, label %pad_rows_entry, label %success

pad_rows_entry:
  %hm1 = sub i64 %h, 1
  %src_off = mul i64 %hm1, %pad_w
  %src_row = getelementptr inbounds i8, ptr %dst, i64 %src_off
  br label %pad_rows

pad_rows:
  %py = phi i64 [ %h, %pad_rows_entry ], [ %py_next, %pad_rows ]
  %poff = mul i64 %py, %pad_w
  %prow = getelementptr inbounds i8, ptr %dst, i64 %poff
  call ptr @memcpy(ptr %prow, ptr %src_row, i64 %pad_w)
  %py_next = add i64 %py, 1
  %pmore = icmp slt i64 %py_next, %pad_h
  br i1 %pmore, label %pad_rows, label %success

success:
  ret i32 1

eof:
  ret i32 0
}

define void @copy_plane_padded_mem(ptr %src, ptr %dst, i64 %w, i64 %h, i64 %pad_w, i64 %pad_h) {
entry:
  %same_w = icmp eq i64 %w, %pad_w
  br i1 %same_w, label %fast_cp, label %row_cp

fast_cp:
  %bytes = mul i64 %w, %h
  call ptr @memcpy(ptr %dst, ptr %src, i64 %bytes)
  br label %pad_y_chk

row_cp:
  %y = phi i64 [ 0, %entry ], [ %y_next, %row_cp ]
  %soff = mul i64 %y, %w
  %doff = mul i64 %y, %pad_w
  %sp = getelementptr inbounds i8, ptr %src, i64 %soff
  %dp = getelementptr inbounds i8, ptr %dst, i64 %doff
  call ptr @memcpy(ptr %dp, ptr %sp, i64 %w)
  %wm1 = sub i64 %w, 1
  %lp = getelementptr inbounds i8, ptr %dp, i64 %wm1
  %lv = load i8, ptr %lp, align 1
  %lvi = zext i8 %lv to i32
  %rem_x = sub i64 %pad_w, %w
  %dp_end = getelementptr inbounds i8, ptr %dp, i64 %w
  call ptr @memset(ptr %dp_end, i32 %lvi, i64 %rem_x)
  %y_next = add i64 %y, 1
  %ymore = icmp slt i64 %y_next, %h
  br i1 %ymore, label %row_cp, label %pad_y_chk

pad_y_chk:
  %need_y = icmp slt i64 %h, %pad_h
  br i1 %need_y, label %pad_y_entry, label %done

pad_y_entry:
  %hm1 = sub i64 %h, 1
  %last_off = mul i64 %hm1, %pad_w
  %last_row = getelementptr inbounds i8, ptr %dst, i64 %last_off
  br label %pad_y

pad_y:
  %py = phi i64 [ %h, %pad_y_entry ], [ %py_next, %pad_y ]
  %poff = mul i64 %py, %pad_w
  %prow = getelementptr inbounds i8, ptr %dst, i64 %poff
  call ptr @memcpy(ptr %prow, ptr %last_row, i64 %pad_w)
  %py_next = add i64 %py, 1
  %pmore = icmp slt i64 %py_next, %pad_h
  br i1 %pmore, label %pad_y, label %done

done:
  ret void
}

define void @write_plane_cropped(ptr %fp, ptr %src, i64 %w, i64 %h, i64 %pad_w) {
entry:
  %same_w = icmp eq i64 %w, %pad_w
  br i1 %same_w, label %fast_write, label %row_write

fast_write:
  %bytes = mul i64 %w, %h
  call i64 @fwrite(ptr %src, i64 1, i64 %bytes, ptr %fp)
  ret void

row_write:
  %y = phi i64 [ 0, %entry ], [ %y_next, %row_write ]
  %roff = mul i64 %y, %pad_w
  %rptr = getelementptr inbounds i8, ptr %src, i64 %roff
  call i64 @fwrite(ptr %rptr, i64 1, i64 %w, ptr %fp)
  %y_next = add i64 %y, 1
  %ymore = icmp slt i64 %y_next, %h
  br i1 %ymore, label %row_write, label %done

done:
  ret void
}

; Read a full YUV420p frame from FILE* into ctx->src_{y,u,v}
define i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %fp) {
entry:
  %p0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 0
  %p1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 1
  %p2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14

  %w = load i64, ptr %p0, align 8
  %h = load i64, ptr %p1, align 8
  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uvw = load i64, ptr %p4, align 8
  %uvh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8

  %w2 = lshr i64 %w, 1
  %h2 = lshr i64 %h, 1

  %ok1 = call i32 @read_plane_padded(ptr %fp, ptr %sy, i64 %w, i64 %h, i64 %pw, i64 %ph)
  %c1 = icmp eq i32 %ok1, 0
  br i1 %c1, label %eof, label %rd_u

rd_u:
  %ok2 = call i32 @read_plane_padded(ptr %fp, ptr %su, i64 %w2, i64 %h2, i64 %uvw, i64 %uvh)
  %c2 = icmp eq i32 %ok2, 0
  br i1 %c2, label %eof, label %rd_v

rd_v:
  %ok3 = call i32 @read_plane_padded(ptr %fp, ptr %sv, i64 %w2, i64 %h2, i64 %uvw, i64 %uvh)
  ret i32 %ok3

eof:
  ret i32 0
}

; Write decoded frame (enh_{y,u,v} if strength>0 else rec_{y,u,v}) to FILE*
define void @aaa_ctx_write_yuv_file(ptr %ctx, ptr %fp) {
entry:
  %p0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 0
  %p1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 1
  %p2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p4 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %p51 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51

  %w = load i64, ptr %p0, align 8
  %h = load i64, ptr %p1, align 8
  %pw = load i64, ptr %p2, align 8
  %uvw = load i64, ptr %p4, align 8
  %ry = load ptr, ptr %p21, align 8
  %ru = load ptr, ptr %p22, align 8
  %rv = load ptr, ptr %p23, align 8
  %ey = load ptr, ptr %p27, align 8
  %str = load i64, ptr %p51, align 8

  %use_enh = icmp sgt i64 %str, 0
  %out_y = select i1 %use_enh, ptr %ey, ptr %ry

  %w2 = lshr i64 %w, 1
  %h2 = lshr i64 %h, 1

  call void @write_plane_cropped(ptr %fp, ptr %out_y, i64 %w, i64 %h, i64 %pw)
  call void @write_plane_cropped(ptr %fp, ptr %ru, i64 %w2, i64 %h2, i64 %uvw)
  call void @write_plane_cropped(ptr %fp, ptr %rv, i64 %w2, i64 %h2, i64 %uvw)
  ret void
}

; Swap rec <-> prev pointers after completing a frame
define void @aaa_ctx_swap_ref(ptr %ctx) {
entry:
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26

  %ry = load ptr, ptr %p21, align 8
  %ru = load ptr, ptr %p22, align 8
  %rv = load ptr, ptr %p23, align 8
  %py = load ptr, ptr %p24, align 8
  %pu = load ptr, ptr %p25, align 8
  %pv = load ptr, ptr %p26, align 8

  store ptr %py, ptr %p21, align 8
  store ptr %pu, ptr %p22, align 8
  store ptr %pv, ptr %p23, align 8
  store ptr %ry, ptr %p24, align 8
  store ptr %ru, ptr %p25, align 8
  store ptr %rv, ptr %p26, align 8
  ret void
}

; ---------------------------------------------------------------------------
; PARALLEL SLICE WORKERS (I-FRAME & P-FRAME ENCODE/DECODE + ENHANCE)
; ---------------------------------------------------------------------------

; I-Frame Encode Phase 1: 2x2 latent downsample + latent DPCM entropy encode
define private void @w_iframe_enc_p1(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %p40 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 40

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uvw = load i64, ptr %p4, align 8
  %uvh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8
  %ly = load ptr, ptr %p15, align 8
  %lu = load ptr, ptr %p16, align 8
  %lv = load ptr, ptr %p17, align 8
  %cap = load i64, ptr %p40, align 8

  %total_mby = lshr i64 %ph, 4
  %mbs_p = alloca i64, align 8
  %mbe_p = alloca i64, align 8
  call void @slice_mb_range(i64 %tid, i64 %nt, i64 %total_mby, ptr %mbs_p, ptr %mbe_p)
  %mbs = load i64, ptr %mbs_p, align 8
  %mbe = load i64, ptr %mbe_p, align 8

  %ly_s = shl i64 %mbs, 3
  %ly_e = shl i64 %mbe, 3
  %luv_s = shl i64 %mbs, 2
  %luv_e = shl i64 %mbe, 2

  call void @aaa_video_downsample_2x2(ptr %sy, ptr %ly, i64 %pw, i64 %ph, i64 %ly_s, i64 %ly_e)
  call void @aaa_video_downsample_2x2(ptr %su, ptr %lu, i64 %uvw, i64 %uvh, i64 %luv_s, i64 %luv_e)
  call void @aaa_video_downsample_2x2(ptr %sv, ptr %lv, i64 %uvw, i64 %uvh, i64 %luv_s, i64 %luv_e)

  %sbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 %tid
  %sbuf = load ptr, ptr %sbp, align 8
  %lwy = lshr i64 %pw, 1
  %lwuv = lshr i64 %uvw, 1

  ; Reserve 24 bytes header: [len_latY, len_latU, len_latV, len_resY, len_resU, len_resV]
  %off0 = add i64 0, 24
  %dst0 = getelementptr inbounds i8, ptr %sbuf, i64 %off0
  %rem0 = sub i64 %cap, %off0
  %len_ly = call i64 @aaa_entropy_encode_latent(ptr %ly, i64 %lwy, i64 %ly_s, i64 %ly_e, ptr %dst0, i64 %rem0)

  %off1 = add i64 %off0, %len_ly
  %dst1 = getelementptr inbounds i8, ptr %sbuf, i64 %off1
  %rem1 = sub i64 %cap, %off1
  %len_lu = call i64 @aaa_entropy_encode_latent(ptr %lu, i64 %lwuv, i64 %luv_s, i64 %luv_e, ptr %dst1, i64 %rem1)

  %off2 = add i64 %off1, %len_lu
  %dst2 = getelementptr inbounds i8, ptr %sbuf, i64 %off2
  %rem2 = sub i64 %cap, %off2
  %len_lv = call i64 @aaa_entropy_encode_latent(ptr %lv, i64 %lwuv, i64 %luv_s, i64 %luv_e, ptr %dst2, i64 %rem2)

  %off3 = add i64 %off2, %len_lv
  %h0 = getelementptr inbounds i8, ptr %sbuf, i64 0
  %h1 = getelementptr inbounds i8, ptr %sbuf, i64 4
  %h2 = getelementptr inbounds i8, ptr %sbuf, i64 8
  %l0_32 = trunc i64 %len_ly to i32
  %l1_32 = trunc i64 %len_lu to i32
  %l2_32 = trunc i64 %len_lv to i32
  call void @put_u32(ptr %h0, i32 %l0_32)
  call void @put_u32(ptr %h1, i32 %l1_32)
  call void @put_u32(ptr %h2, i32 %l2_32)

  %p1_end_ptr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 39, i64 %tid
  store i64 %off3, ptr %p1_end_ptr, align 8
  ret void
}

; I-Frame Encode Phase 2: TNRN upsample + 4x4 DCT encode_strip + residual entropy encode
define private void @w_iframe_enc_p2(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p30 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 30
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %p34 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 34
  %p35 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35
  %p40 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 40
  %p42 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43
  %wptr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 0

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uvw = load i64, ptr %p4, align 8
  %uvh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8
  %ly = load ptr, ptr %p15, align 8
  %lu = load ptr, ptr %p16, align 8
  %lv = load ptr, ptr %p17, align 8
  %py = load ptr, ptr %p18, align 8
  %pu = load ptr, ptr %p19, align 8
  %pv = load ptr, ptr %p20, align 8
  %ry = load ptr, ptr %p21, align 8
  %ru = load ptr, ptr %p22, align 8
  %rv = load ptr, ptr %p23, align 8
  %qy = load ptr, ptr %p30, align 8
  %qu = load ptr, ptr %p31, align 8
  %qv = load ptr, ptr %p32, align 8
  %sky = load ptr, ptr %p33, align 8
  %sku = load ptr, ptr %p34, align 8
  %skv = load ptr, ptr %p35, align 8
  %cap = load i64, ptr %p40, align 8
  %qp_y = load i64, ptr %p42, align 8
  %qp_uv = load i64, ptr %p43, align 8

  %total_mby = lshr i64 %ph, 4
  %mbs_p = alloca i64, align 8
  %mbe_p = alloca i64, align 8
  call void @slice_mb_range(i64 %tid, i64 %nt, i64 %total_mby, ptr %mbs_p, ptr %mbe_p)
  %mbs = load i64, ptr %mbs_p, align 8
  %mbe = load i64, ptr %mbe_p, align 8

  %ly_s = shl i64 %mbs, 3
  %ly_e = shl i64 %mbe, 3
  %luv_s = shl i64 %mbs, 2
  %luv_e = shl i64 %mbe, 2
  %by_s = shl i64 %mbs, 2
  %by_e = shl i64 %mbe, 2
  %buv_s = shl i64 %mbs, 1
  %buv_e = shl i64 %mbe, 1

  ; TNRN neural spatial reconstruction
  call void @aaa_video_tnrn_upsample(ptr %ly, ptr %py, ptr %wptr, i64 %pw, i64 %ph, i64 %ly_s, i64 %ly_e)
  call void @aaa_video_tnrn_upsample(ptr %lu, ptr %pu, ptr %wptr, i64 %uvw, i64 %uvh, i64 %luv_s, i64 %luv_e)
  call void @aaa_video_tnrn_upsample(ptr %lv, ptr %pv, ptr %wptr, i64 %uvw, i64 %uvh, i64 %luv_s, i64 %luv_e)

  ; 4x4 Orthonormal DCT + Perceptual Quant + Exact Rec
  call void @aaa_video_encode_strip(ptr %sy, ptr %py, ptr %ry, ptr %qy, ptr %sky, i64 %pw, i64 %ph, i64 %qp_y, i64 %by_s, i64 %by_e)
  call void @aaa_video_encode_strip(ptr %su, ptr %pu, ptr %ru, ptr %qu, ptr %sku, i64 %uvw, i64 %uvh, i64 %qp_uv, i64 %buv_s, i64 %buv_e)
  call void @aaa_video_encode_strip(ptr %sv, ptr %pv, ptr %rv, ptr %qv, ptr %skv, i64 %uvw, i64 %uvh, i64 %qp_uv, i64 %buv_s, i64 %buv_e)

  ; Entropy encode residuals into slice buffer right after Phase 1 latents
  %sbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 %tid
  %sbuf = load ptr, ptr %sbp, align 8
  %p1p = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 39, i64 %tid
  %off3 = load i64, ptr %p1p, align 8

  %bwy = lshr i64 %pw, 2
  %bwuv = lshr i64 %uvw, 2
  %yb_s = mul i64 %by_s, %bwy
  %yb_e = mul i64 %by_e, %bwy
  %ub_s = mul i64 %buv_s, %bwuv
  %ub_e = mul i64 %buv_e, %bwuv

  %dst3 = getelementptr inbounds i8, ptr %sbuf, i64 %off3
  %rem3 = sub i64 %cap, %off3
  %len_ry = call i64 @aaa_entropy_encode_plane(ptr %qy, ptr %sky, i64 %yb_s, i64 %yb_e, i32 1, i32 0, ptr %dst3, i64 %rem3)

  %off4 = add i64 %off3, %len_ry
  %dst4 = getelementptr inbounds i8, ptr %sbuf, i64 %off4
  %rem4 = sub i64 %cap, %off4
  %len_ru = call i64 @aaa_entropy_encode_plane(ptr %qu, ptr %sku, i64 %ub_s, i64 %ub_e, i32 1, i32 0, ptr %dst4, i64 %rem4)

  %off5 = add i64 %off4, %len_ru
  %dst5 = getelementptr inbounds i8, ptr %sbuf, i64 %off5
  %rem5 = sub i64 %cap, %off5
  %len_rv = call i64 @aaa_entropy_encode_plane(ptr %qv, ptr %skv, i64 %ub_s, i64 %ub_e, i32 1, i32 0, ptr %dst5, i64 %rem5)

  %tot_len = add i64 %off5, %len_rv
  %h3 = getelementptr inbounds i8, ptr %sbuf, i64 12
  %h4 = getelementptr inbounds i8, ptr %sbuf, i64 16
  %h5 = getelementptr inbounds i8, ptr %sbuf, i64 20
  %l3_32 = trunc i64 %len_ry to i32
  %l4_32 = trunc i64 %len_ru to i32
  %l5_32 = trunc i64 %len_rv to i32
  call void @put_u32(ptr %h3, i32 %l3_32)
  call void @put_u32(ptr %h4, i32 %l4_32)
  call void @put_u32(ptr %h5, i32 %l5_32)

  %slp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 %tid
  store i64 %tot_len, ptr %slp, align 8
  ret void
}

; P-Frame Single-Pass Parallel Encode: ME/MC + 4x4 DCT + MV & Residual Entropy Encode
define private void @w_pframe_enc(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p30 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 30
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %p34 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 34
  %p35 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35
  %p36 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36
  %p40 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 40
  %p42 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uvw = load i64, ptr %p4, align 8
  %uvh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8
  %py = load ptr, ptr %p18, align 8
  %pu = load ptr, ptr %p19, align 8
  %pv = load ptr, ptr %p20, align 8
  %ry = load ptr, ptr %p21, align 8
  %ru = load ptr, ptr %p22, align 8
  %rv = load ptr, ptr %p23, align 8
  %prev_y = load ptr, ptr %p24, align 8
  %prev_u = load ptr, ptr %p25, align 8
  %prev_v = load ptr, ptr %p26, align 8
  %qy = load ptr, ptr %p30, align 8
  %qu = load ptr, ptr %p31, align 8
  %qv = load ptr, ptr %p32, align 8
  %sky = load ptr, ptr %p33, align 8
  %sku = load ptr, ptr %p34, align 8
  %skv = load ptr, ptr %p35, align 8
  %mvb = load ptr, ptr %p36, align 8
  %cap = load i64, ptr %p40, align 8
  %qp_y = load i64, ptr %p42, align 8
  %qp_uv = load i64, ptr %p43, align 8

  %total_mby = lshr i64 %ph, 4
  %mbs_p = alloca i64, align 8
  %mbe_p = alloca i64, align 8
  call void @slice_mb_range(i64 %tid, i64 %nt, i64 %total_mby, ptr %mbs_p, ptr %mbe_p)
  %mbs = load i64, ptr %mbs_p, align 8
  %mbe = load i64, ptr %mbe_p, align 8

  ; Motion estimation on Y -> motion compensation on U/V using scaled MV
  call void @aaa_video_me_mc_rowstrip(ptr %sy, ptr %prev_y, ptr %py, ptr %mvb, i64 %pw, i64 %ph, i64 %mbs, i64 %mbe)
  call void @aaa_video_mc_only_rowstrip(ptr %prev_u, ptr %pu, ptr %mvb, i64 %uvw, i64 %uvh, i64 1, i64 %mbs, i64 %mbe)
  call void @aaa_video_mc_only_rowstrip(ptr %prev_v, ptr %pv, ptr %mvb, i64 %uvw, i64 %uvh, i64 1, i64 %mbs, i64 %mbe)

  %by_s = shl i64 %mbs, 2
  %by_e = shl i64 %mbe, 2
  %buv_s = shl i64 %mbs, 1
  %buv_e = shl i64 %mbe, 1

  call void @aaa_video_encode_strip(ptr %sy, ptr %py, ptr %ry, ptr %qy, ptr %sky, i64 %pw, i64 %ph, i64 %qp_y, i64 %by_s, i64 %by_e)
  call void @aaa_video_encode_strip(ptr %su, ptr %pu, ptr %ru, ptr %qu, ptr %sku, i64 %uvw, i64 %uvh, i64 %qp_uv, i64 %buv_s, i64 %buv_e)
  call void @aaa_video_encode_strip(ptr %sv, ptr %pv, ptr %rv, ptr %qv, ptr %skv, i64 %uvw, i64 %uvh, i64 %qp_uv, i64 %buv_s, i64 %buv_e)

  ; Entropy encode slice MVs + residuals
  %sbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 %tid
  %sbuf = load ptr, ptr %sbp, align 8

  %mbw = lshr i64 %pw, 4
  %mb_start = mul i64 %mbs, %mbw
  %mb_cnt_rows = sub i64 %mbe, %mbs
  %mb_cnt = mul i64 %mb_cnt_rows, %mbw
  %mv_byte_off = shl i64 %mb_start, 1
  %mv_slice_ptr = getelementptr inbounds i8, ptr %mvb, i64 %mv_byte_off

  ; Reserve 16-byte slice header: [len_mv, len_resY, len_resU, len_resV]
  %off0 = add i64 0, 16
  %dst0 = getelementptr inbounds i8, ptr %sbuf, i64 %off0
  %rem0 = sub i64 %cap, %off0
  %len_mv = call i64 @aaa_entropy_encode_mvs(ptr %mv_slice_ptr, i64 %mb_cnt, ptr %dst0, i64 %rem0)

  %bwy = lshr i64 %pw, 2
  %bwuv = lshr i64 %uvw, 2
  %yb_s = mul i64 %by_s, %bwy
  %yb_e = mul i64 %by_e, %bwy
  %ub_s = mul i64 %buv_s, %bwuv
  %ub_e = mul i64 %buv_e, %bwuv

  %off1 = add i64 %off0, %len_mv
  %dst1 = getelementptr inbounds i8, ptr %sbuf, i64 %off1
  %rem1 = sub i64 %cap, %off1
  %len_ry = call i64 @aaa_entropy_encode_plane(ptr %qy, ptr %sky, i64 %yb_s, i64 %yb_e, i32 1, i32 0, ptr %dst1, i64 %rem1)

  %off2 = add i64 %off1, %len_ry
  %dst2 = getelementptr inbounds i8, ptr %sbuf, i64 %off2
  %rem2 = sub i64 %cap, %off2
  %len_ru = call i64 @aaa_entropy_encode_plane(ptr %qu, ptr %sku, i64 %ub_s, i64 %ub_e, i32 1, i32 0, ptr %dst2, i64 %rem2)

  %off3 = add i64 %off2, %len_ru
  %dst3 = getelementptr inbounds i8, ptr %sbuf, i64 %off3
  %rem3 = sub i64 %cap, %off3
  %len_rv = call i64 @aaa_entropy_encode_plane(ptr %qv, ptr %skv, i64 %ub_s, i64 %ub_e, i32 1, i32 0, ptr %dst3, i64 %rem3)

  %tot_len = add i64 %off3, %len_rv
  %h0 = getelementptr inbounds i8, ptr %sbuf, i64 0
  %h1 = getelementptr inbounds i8, ptr %sbuf, i64 4
  %h2 = getelementptr inbounds i8, ptr %sbuf, i64 8
  %h3 = getelementptr inbounds i8, ptr %sbuf, i64 12
  %l0_32 = trunc i64 %len_mv to i32
  %l1_32 = trunc i64 %len_ry to i32
  %l2_32 = trunc i64 %len_ru to i32
  %l3_32 = trunc i64 %len_rv to i32
  call void @put_u32(ptr %h0, i32 %l0_32)
  call void @put_u32(ptr %h1, i32 %l1_32)
  call void @put_u32(ptr %h2, i32 %l2_32)
  call void @put_u32(ptr %h3, i32 %l3_32)

  %slp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 %tid
  store i64 %tot_len, ptr %slp, align 8
  ret void
}

; I-Frame Decode Phase 1: entropy decode latents for all slices belonging to worker tid
define private void @w_iframe_dec_p1(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %p44 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 44
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uvw = load i64, ptr %p4, align 8
  %ly = load ptr, ptr %p15, align 8
  %lu = load ptr, ptr %p16, align 8
  %lv = load ptr, ptr %p17, align 8
  %nslices = load i64, ptr %p44, align 8
  %vbuf = load ptr, ptr %p46, align 8

  %total_mby = lshr i64 %ph, 4
  %lwy = lshr i64 %pw, 1
  %lwuv = lshr i64 %uvw, 1
  %mbs_p = alloca i64, align 8
  %mbe_p = alloca i64, align 8

  br label %sl_loop

sl_loop:
  %s = phi i64 [ %tid, %entry ], [ %s_next, %sl_body ]
  %more = icmp slt i64 %s, %nslices
  br i1 %more, label %sl_body, label %done

sl_body:
  call void @slice_mb_range(i64 %s, i64 %nslices, i64 %total_mby, ptr %mbs_p, ptr %mbe_p)
  %mbs = load i64, ptr %mbs_p, align 8
  %mbe = load i64, ptr %mbe_p, align 8
  %ly_s = shl i64 %mbs, 3
  %ly_e = shl i64 %mbe, 3
  %luv_s = shl i64 %mbs, 2
  %luv_e = shl i64 %mbe, 2

  %offp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47, i64 %s
  %soff = load i64, ptr %offp, align 8
  %sbuf = getelementptr inbounds i8, ptr %vbuf, i64 %soff

  %h0 = getelementptr inbounds i8, ptr %sbuf, i64 0
  %h1 = getelementptr inbounds i8, ptr %sbuf, i64 4
  %h2 = getelementptr inbounds i8, ptr %sbuf, i64 8
  %l0 = call i32 @get_u32(ptr %h0)
  %l1 = call i32 @get_u32(ptr %h1)
  %l2 = call i32 @get_u32(ptr %h2)
  %len_ly = zext i32 %l0 to i64
  %len_lu = zext i32 %l1 to i64
  %len_lv = zext i32 %l2 to i64

  %o0 = add i64 0, 24
  %o1 = add i64 %o0, %len_ly
  %o2 = add i64 %o1, %len_lu
  %b0 = getelementptr inbounds i8, ptr %sbuf, i64 %o0
  %b1 = getelementptr inbounds i8, ptr %sbuf, i64 %o1
  %b2 = getelementptr inbounds i8, ptr %sbuf, i64 %o2

  call void @aaa_entropy_decode_latent(ptr %b0, i64 %len_ly, ptr %ly, i64 %lwy, i64 %ly_s, i64 %ly_e)
  call void @aaa_entropy_decode_latent(ptr %b1, i64 %len_lu, ptr %lu, i64 %lwuv, i64 %luv_s, i64 %luv_e)
  call void @aaa_entropy_decode_latent(ptr %b2, i64 %len_lv, ptr %lv, i64 %lwuv, i64 %luv_s, i64 %luv_e)

  %s_next = add i64 %s, %nt
  br label %sl_loop

done:
  ret void
}

; I-Frame Decode Phase 2: TNRN upsample + residual entropy decode + 4x4 IDCT decode_strip
define private void @w_iframe_dec_p2(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p30 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 30
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %p34 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 34
  %p35 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35
  %p42 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43
  %p44 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 44
  %wptr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 0
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uvw = load i64, ptr %p4, align 8
  %uvh = load i64, ptr %p5, align 8
  %ly = load ptr, ptr %p15, align 8
  %lu = load ptr, ptr %p16, align 8
  %lv = load ptr, ptr %p17, align 8
  %py = load ptr, ptr %p18, align 8
  %pu = load ptr, ptr %p19, align 8
  %pv = load ptr, ptr %p20, align 8
  %ry = load ptr, ptr %p21, align 8
  %ru = load ptr, ptr %p22, align 8
  %rv = load ptr, ptr %p23, align 8
  %qy = load ptr, ptr %p30, align 8
  %qu = load ptr, ptr %p31, align 8
  %qv = load ptr, ptr %p32, align 8
  %sky = load ptr, ptr %p33, align 8
  %sku = load ptr, ptr %p34, align 8
  %skv = load ptr, ptr %p35, align 8
  %qp_y = load i64, ptr %p42, align 8
  %qp_uv = load i64, ptr %p43, align 8
  %nslices = load i64, ptr %p44, align 8
  %vbuf = load ptr, ptr %p46, align 8

  %total_mby = lshr i64 %ph, 4
  %bwy = lshr i64 %pw, 2
  %bwuv = lshr i64 %uvw, 2
  %mbs_p = alloca i64, align 8
  %mbe_p = alloca i64, align 8

  br label %sl_loop

sl_loop:
  %s = phi i64 [ %tid, %entry ], [ %s_next, %sl_body ]
  %more = icmp slt i64 %s, %nslices
  br i1 %more, label %sl_body, label %done

sl_body:
  call void @slice_mb_range(i64 %s, i64 %nslices, i64 %total_mby, ptr %mbs_p, ptr %mbe_p)
  %mbs = load i64, ptr %mbs_p, align 8
  %mbe = load i64, ptr %mbe_p, align 8
  %ly_s = shl i64 %mbs, 3
  %ly_e = shl i64 %mbe, 3
  %luv_s = shl i64 %mbs, 2
  %luv_e = shl i64 %mbe, 2
  %by_s = shl i64 %mbs, 2
  %by_e = shl i64 %mbe, 2
  %buv_s = shl i64 %mbs, 1
  %buv_e = shl i64 %mbe, 1

  call void @aaa_video_tnrn_upsample(ptr %ly, ptr %py, ptr %wptr, i64 %pw, i64 %ph, i64 %ly_s, i64 %ly_e)
  call void @aaa_video_tnrn_upsample(ptr %lu, ptr %pu, ptr %wptr, i64 %uvw, i64 %uvh, i64 %luv_s, i64 %luv_e)
  call void @aaa_video_tnrn_upsample(ptr %lv, ptr %pv, ptr %wptr, i64 %uvw, i64 %uvh, i64 %luv_s, i64 %luv_e)

  %offp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47, i64 %s
  %soff = load i64, ptr %offp, align 8
  %sbuf = getelementptr inbounds i8, ptr %vbuf, i64 %soff

  %h0 = getelementptr inbounds i8, ptr %sbuf, i64 0
  %h1 = getelementptr inbounds i8, ptr %sbuf, i64 4
  %h2 = getelementptr inbounds i8, ptr %sbuf, i64 8
  %h3 = getelementptr inbounds i8, ptr %sbuf, i64 12
  %h4 = getelementptr inbounds i8, ptr %sbuf, i64 16
  %h5 = getelementptr inbounds i8, ptr %sbuf, i64 20
  %l0 = call i32 @get_u32(ptr %h0)
  %l1 = call i32 @get_u32(ptr %h1)
  %l2 = call i32 @get_u32(ptr %h2)
  %l3 = call i32 @get_u32(ptr %h3)
  %l4 = call i32 @get_u32(ptr %h4)
  %l5 = call i32 @get_u32(ptr %h5)
  %len_ly = zext i32 %l0 to i64
  %len_lu = zext i32 %l1 to i64
  %len_lv = zext i32 %l2 to i64
  %len_ry = zext i32 %l3 to i64
  %len_ru = zext i32 %l4 to i64
  %len_rv = zext i32 %l5 to i64

  %o0 = add i64 24, %len_ly
  %o1 = add i64 %o0, %len_lu
  %o3 = add i64 %o1, %len_lv
  %o4 = add i64 %o3, %len_ry
  %o5 = add i64 %o4, %len_ru

  %b3 = getelementptr inbounds i8, ptr %sbuf, i64 %o3
  %b4 = getelementptr inbounds i8, ptr %sbuf, i64 %o4
  %b5 = getelementptr inbounds i8, ptr %sbuf, i64 %o5

  %yb_s = mul i64 %by_s, %bwy
  %yb_e = mul i64 %by_e, %bwy
  %ub_s = mul i64 %buv_s, %bwuv
  %ub_e = mul i64 %buv_e, %bwuv

  call void @aaa_entropy_decode_plane(ptr %b3, i64 %len_ry, i64 %yb_s, i64 %yb_e, i32 1, i32 0, ptr %qy, ptr %sky)
  call void @aaa_entropy_decode_plane(ptr %b4, i64 %len_ru, i64 %ub_s, i64 %ub_e, i32 1, i32 0, ptr %qu, ptr %sku)
  call void @aaa_entropy_decode_plane(ptr %b5, i64 %len_rv, i64 %ub_s, i64 %ub_e, i32 1, i32 0, ptr %qv, ptr %skv)

  call void @aaa_video_decode_strip(ptr %py, ptr %ry, ptr %qy, ptr %sky, i64 %pw, i64 %ph, i64 %qp_y, i64 %by_s, i64 %by_e)
  call void @aaa_video_decode_strip(ptr %pu, ptr %ru, ptr %qu, ptr %sku, i64 %uvw, i64 %uvh, i64 %qp_uv, i64 %buv_s, i64 %buv_e)
  call void @aaa_video_decode_strip(ptr %pv, ptr %rv, ptr %qv, ptr %skv, i64 %uvw, i64 %uvh, i64 %qp_uv, i64 %buv_s, i64 %buv_e)

  %s_next = add i64 %s, %nt
  br label %sl_loop

done:
  ret void
}

; P-Frame Single-Pass Parallel Decode: MV decode + MC + Residual decode + 4x4 IDCT
define private void @w_pframe_dec(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p30 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 30
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %p34 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 34
  %p35 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35
  %p36 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36
  %p42 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43
  %p44 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 44
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uvw = load i64, ptr %p4, align 8
  %uvh = load i64, ptr %p5, align 8
  %py = load ptr, ptr %p18, align 8
  %pu = load ptr, ptr %p19, align 8
  %pv = load ptr, ptr %p20, align 8
  %ry = load ptr, ptr %p21, align 8
  %ru = load ptr, ptr %p22, align 8
  %rv = load ptr, ptr %p23, align 8
  %prev_y = load ptr, ptr %p24, align 8
  %prev_u = load ptr, ptr %p25, align 8
  %prev_v = load ptr, ptr %p26, align 8
  %qy = load ptr, ptr %p30, align 8
  %qu = load ptr, ptr %p31, align 8
  %qv = load ptr, ptr %p32, align 8
  %sky = load ptr, ptr %p33, align 8
  %sku = load ptr, ptr %p34, align 8
  %skv = load ptr, ptr %p35, align 8
  %mvb = load ptr, ptr %p36, align 8
  %qp_y = load i64, ptr %p42, align 8
  %qp_uv = load i64, ptr %p43, align 8
  %nslices = load i64, ptr %p44, align 8
  %vbuf = load ptr, ptr %p46, align 8

  %total_mby = lshr i64 %ph, 4
  %mbw = lshr i64 %pw, 4
  %bwy = lshr i64 %pw, 2
  %bwuv = lshr i64 %uvw, 2
  %mbs_p = alloca i64, align 8
  %mbe_p = alloca i64, align 8

  br label %sl_loop

sl_loop:
  %s = phi i64 [ %tid, %entry ], [ %s_next, %sl_body ]
  %more = icmp slt i64 %s, %nslices
  br i1 %more, label %sl_body, label %done

sl_body:
  call void @slice_mb_range(i64 %s, i64 %nslices, i64 %total_mby, ptr %mbs_p, ptr %mbe_p)
  %mbs = load i64, ptr %mbs_p, align 8
  %mbe = load i64, ptr %mbe_p, align 8
  %by_s = shl i64 %mbs, 2
  %by_e = shl i64 %mbe, 2
  %buv_s = shl i64 %mbs, 1
  %buv_e = shl i64 %mbe, 1

  %offp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47, i64 %s
  %soff = load i64, ptr %offp, align 8
  %sbuf = getelementptr inbounds i8, ptr %vbuf, i64 %soff

  %h0 = getelementptr inbounds i8, ptr %sbuf, i64 0
  %h1 = getelementptr inbounds i8, ptr %sbuf, i64 4
  %h2 = getelementptr inbounds i8, ptr %sbuf, i64 8
  %h3 = getelementptr inbounds i8, ptr %sbuf, i64 12
  %l0 = call i32 @get_u32(ptr %h0)
  %l1 = call i32 @get_u32(ptr %h1)
  %l2 = call i32 @get_u32(ptr %h2)
  %l3 = call i32 @get_u32(ptr %h3)
  %len_mv = zext i32 %l0 to i64
  %len_ry = zext i32 %l1 to i64
  %len_ru = zext i32 %l2 to i64
  %len_rv = zext i32 %l3 to i64

  %o0 = add i64 0, 16
  %o1 = add i64 %o0, %len_mv
  %o2 = add i64 %o1, %len_ry
  %o3 = add i64 %o2, %len_ru

  %b0 = getelementptr inbounds i8, ptr %sbuf, i64 %o0
  %b1 = getelementptr inbounds i8, ptr %sbuf, i64 %o1
  %b2 = getelementptr inbounds i8, ptr %sbuf, i64 %o2
  %b3 = getelementptr inbounds i8, ptr %sbuf, i64 %o3

  %mb_start = mul i64 %mbs, %mbw
  %mb_rows = sub i64 %mbe, %mbs
  %mb_cnt = mul i64 %mb_rows, %mbw
  %mv_off = shl i64 %mb_start, 1
  %mv_ptr = getelementptr inbounds i8, ptr %mvb, i64 %mv_off

  call void @aaa_entropy_decode_mvs(ptr %b0, i64 %len_mv, ptr %mv_ptr, i64 %mb_cnt)

  call void @aaa_video_mc_only_rowstrip(ptr %prev_y, ptr %py, ptr %mvb, i64 %pw, i64 %ph, i64 0, i64 %mbs, i64 %mbe)
  call void @aaa_video_mc_only_rowstrip(ptr %prev_u, ptr %pu, ptr %mvb, i64 %uvw, i64 %uvh, i64 1, i64 %mbs, i64 %mbe)
  call void @aaa_video_mc_only_rowstrip(ptr %prev_v, ptr %pv, ptr %mvb, i64 %uvw, i64 %uvh, i64 1, i64 %mbs, i64 %mbe)

  %yb_s = mul i64 %by_s, %bwy
  %yb_e = mul i64 %by_e, %bwy
  %ub_s = mul i64 %buv_s, %bwuv
  %ub_e = mul i64 %buv_e, %bwuv

  call void @aaa_entropy_decode_plane(ptr %b1, i64 %len_ry, i64 %yb_s, i64 %yb_e, i32 1, i32 0, ptr %qy, ptr %sky)
  call void @aaa_entropy_decode_plane(ptr %b2, i64 %len_ru, i64 %ub_s, i64 %ub_e, i32 1, i32 0, ptr %qu, ptr %sku)
  call void @aaa_entropy_decode_plane(ptr %b3, i64 %len_rv, i64 %ub_s, i64 %ub_e, i32 1, i32 0, ptr %qv, ptr %skv)

  call void @aaa_video_decode_strip(ptr %py, ptr %ry, ptr %qy, ptr %sky, i64 %pw, i64 %ph, i64 %qp_y, i64 %by_s, i64 %by_e)
  call void @aaa_video_decode_strip(ptr %pu, ptr %ru, ptr %qu, ptr %sku, i64 %uvw, i64 %uvh, i64 %qp_uv, i64 %buv_s, i64 %buv_e)
  call void @aaa_video_decode_strip(ptr %pv, ptr %rv, ptr %qv, ptr %skv, i64 %uvw, i64 %uvh, i64 %qp_uv, i64 %buv_s, i64 %buv_e)

  %s_next = add i64 %s, %nt
  br label %sl_loop

done:
  ret void
}

; Client-local self-adapting Tiny Neural Post-Enhancement worker (Y plane)
define private void @w_neural_enhance(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %p50 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 50
  %p51 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %ry = load ptr, ptr %p21, align 8
  %ey = load ptr, ptr %p27, align 8
  %tau = load i64, ptr %p50, align 8
  %str = load i64, ptr %p51, align 8

  %ys0 = mul i64 %tid, %ph
  %ys  = sdiv i64 %ys0, %nt
  %t1  = add i64 %tid, 1
  %ye0 = mul i64 %t1, %ph
  %ye  = sdiv i64 %ye0, %nt

  call void @aaa_video_neural_enhance(ptr %ry, ptr %ey, i64 %pw, i64 %ph, i64 %tau, i64 %str, i64 %ys, i64 %ye)
  ret void
}

; ---------------------------------------------------------------------------
; Encode single frame (src_{y,u,v} + optional audio) into %AaaFrameHdr + ctx->pkt_buf
; Returns total payload bytes (video_bytes + audio_bytes).
; ---------------------------------------------------------------------------
define i64 @aaa_encode_frame(
    ptr %ctx, ptr %hdr_out, i64 %frame_idx, i64 %frame_type, i64 %qp_y,
    i64 %aud_frames, i64 %aud_qa) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p8  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 8
  %p10 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p41 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41
  %p42 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43
  %wptr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 0
  %p52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52
  %p53 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 53
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %ch = load i64, ptr %p8, align 8
  %nt = load i64, ptr %p10, align 8
  %tp = load ptr, ptr %p11, align 8
  %sy = load ptr, ptr %p12, align 8
  %ly = load ptr, ptr %p15, align 8

  ; Chroma QP slightly coarser for VMAF/PSNR optimal rate allocation: qp_uv = max(2, qp_y + 2)
  %qp_uv0 = add i64 %qp_y, 2
  %qp_uv_lt = icmp slt i64 %qp_uv0, 2
  %qp_uv = select i1 %qp_uv_lt, i64 2, i64 %qp_uv0

  store i64 %frame_type, ptr %p41, align 8
  store i64 %qp_y, ptr %p42, align 8
  store i64 %qp_uv, ptr %p43, align 8

  %is_i = icmp eq i64 %frame_type, 0
  br i1 %is_i, label %do_iframe, label %do_pframe

do_iframe:
  ; Phase 1: Parallel 2x2 latent extraction & latent entropy coding
  call void @aaa_tp_run(ptr %tp, ptr @w_iframe_enc_p1, ptr %ctx)
  ; Online closed-form LMS self-adaptation of tiny autoencoder weights theta_E
  call void @aaa_video_tnrn_adapt_weights(ptr %sy, ptr %ly, ptr %wptr, i64 %pw, i64 %ph)
  ; Phase 2: Parallel TNRN neural reconstruction + 4x4 DCT + residual entropy coding
  call void @aaa_tp_run(ptr %tp, ptr @w_iframe_enc_p2, ptr %ctx)
  br label %pack_video

do_pframe:
  call void @aaa_tp_run(ptr %tp, ptr @w_pframe_enc, ptr %ctx)
  br label %pack_video

pack_video:
  %pkt = load ptr, ptr %p56, align 8
  %pcap = load i64, ptr %p57, align 8

  ; Write slice length table [nt x u32]
  %hdr_tbl_sz = shl i64 %nt, 2
  br label %copy_slices

copy_slices:
  %si = phi i64 [ 0, %pack_video ], [ %si_next, %copy_slices ]
  %cur_off = phi i64 [ %hdr_tbl_sz, %pack_video ], [ %next_off, %copy_slices ]
  %slp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 %si
  %slen = load i64, ptr %slp, align 8
  %slen32 = trunc i64 %slen to i32
  %tbl_off = shl i64 %si, 2
  %tbl_ptr = getelementptr inbounds i8, ptr %pkt, i64 %tbl_off
  call void @put_u32(ptr %tbl_ptr, i32 %slen32)

  %sbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 %si
  %sbuf = load ptr, ptr %sbp, align 8
  %dst_sl = getelementptr inbounds i8, ptr %pkt, i64 %cur_off
  call ptr @memcpy(ptr %dst_sl, ptr %sbuf, i64 %slen)
  %next_off = add i64 %cur_off, %slen
  %si_next = add i64 %si, 1
  %smore = icmp slt i64 %si_next, %nt
  br i1 %smore, label %copy_slices, label %encode_audio

encode_audio:
  %video_bytes = add i64 %next_off, 0
  %has_aud = icmp sgt i64 %aud_frames, 0
  br i1 %has_aud, label %do_audio, label %no_audio

do_audio:
  %ain = load ptr, ptr %p52, align 8
  %ares = load ptr, ptr %p53, align 8
  %arec = load ptr, ptr %p54, align 8
  call void @aaa_audio_encode_frame(ptr %ain, ptr %ares, ptr %arec, i64 %aud_frames, i64 %ch, i64 %aud_qa)
  %aud_samps = mul i64 %aud_frames, %ch
  %aud_dst = getelementptr inbounds i8, ptr %pkt, i64 %video_bytes
  %aud_rem = sub i64 %pcap, %video_bytes
  %aud_bytes_val = call i64 @aaa_entropy_encode_audio(ptr %ares, i64 %aud_samps, ptr %aud_dst, i64 %aud_rem)
  br label %fill_hdr

no_audio:
  br label %fill_hdr

fill_hdr:
  %aud_bytes = phi i64 [ %aud_bytes_val, %do_audio ], [ 0, %no_audio ]
  %total_bytes = add i64 %video_bytes, %aud_bytes
  %cksum = call i32 @aaa_checksum32(ptr %pkt, i64 %total_bytes)

  ; Populate 48-byte %AaaFrameHdr
  %h0  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 0
  %h1  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 1
  %h2  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 2
  %h3  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 3
  %h4  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 4
  %h5  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 5
  %h7  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 7
  %h8  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 8
  %h9  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 9
  %h10 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 10
  %h11 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 11
  %h12 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 12
  %h13 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 13
  %h14 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 14

  store i32 1178681665, ptr %h0, align 4  ; "AAAF"
  %fidx32 = trunc i64 %frame_idx to i32
  %ft8    = trunc i64 %frame_type to i8
  %qy8    = trunc i64 %qp_y to i8
  %quv8   = trunc i64 %qp_uv to i8
  %ns8    = trunc i64 %nt to i8
  store i32 %fidx32, ptr %h1, align 4
  store i8 %ft8, ptr %h2, align 1
  store i8 %qy8, ptr %h3, align 1
  store i8 %quv8, ptr %h4, align 1
  store i8 %ns8, ptr %h5, align 1

  ; Copy adapted tiny autoencoder weights theta_E into frame header
  %hw0 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 6, i64 0
  %hw1 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 6, i64 1
  %hw2 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 6, i64 2
  %hw3 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 6, i64 3
  %cw0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 0
  %cw1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 1
  %cw2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 2
  %cw3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 3
  %wv0 = load i16, ptr %cw0, align 2
  %wv1 = load i16, ptr %cw1, align 2
  %wv2 = load i16, ptr %cw2, align 2
  %wv3 = load i16, ptr %cw3, align 2
  store i16 %wv0, ptr %hw0, align 2
  store i16 %wv1, ptr %hw1, align 2
  store i16 %wv2, ptr %hw2, align 2
  store i16 %wv3, ptr %hw3, align 2

  %vb32 = trunc i64 %video_bytes to i32
  %af32 = trunc i64 %aud_frames to i32
  %aq16 = trunc i64 %aud_qa to i16
  %ab32 = trunc i64 %aud_bytes to i32
  %tb32 = trunc i64 %total_bytes to i32
  store i32 %vb32, ptr %h7, align 4
  store i32 %af32, ptr %h8, align 4
  store i16 %aq16, ptr %h9, align 2
  store i16 0, ptr %h10, align 2
  store i32 %ab32, ptr %h11, align 4
  store i32 %cksum, ptr %h12, align 4

  %ng_p = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48, i64 6
  %ng_f = load float, ptr %ng_p, align 4
  %ng_m = fmul float %ng_f, 1000.0
  %ng_i = fptosi float %ng_m to i32
  store i32 %ng_i, ptr %h13, align 4
  store i32 %tb32, ptr %h14, align 4

  ; Swap rec -> prev for next P-frame
  call void @aaa_ctx_swap_ref(ptr %ctx)
  ret i64 %total_bytes
}

; ---------------------------------------------------------------------------
; Decode single frame from %AaaFrameHdr + payload buffer into ctx->rec/enh + ctx->aud_rec
; Runs client-local self-adaptation (@aaa_nash_decoder_step) & neural post-enhancement!
; ---------------------------------------------------------------------------
define i32 @aaa_decode_frame(ptr %ctx, ptr %hdr, ptr %payload, float %cur_dec_load) {
entry:
  %h0  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 0
  %h2  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 2
  %h3  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 3
  %h4  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 4
  %h5  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 5
  %h7  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 7
  %h8  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 8
  %h9  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 9
  %h11 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 11
  %h12 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 12
  %h14 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 14

  %magic = load i32, ptr %h0, align 4
  %ok_m = icmp eq i32 %magic, 1178681665
  br i1 %ok_m, label %verify_ck, label %bad_pkt

verify_ck:
  %tot32 = load i32, ptr %h14, align 4
  %tot64 = zext i32 %tot32 to i64
  %exp_ck = load i32, ptr %h12, align 4
  %got_ck = call i32 @aaa_checksum32(ptr %payload, i64 %tot64)
  %ok_ck = icmp eq i32 %exp_ck, %got_ck
  br i1 %ok_ck, label %setup, label %bad_pkt

bad_pkt:
  ret i32 -1

setup:
  %ft8  = load i8, ptr %h2, align 1
  %qy8  = load i8, ptr %h3, align 1
  %quv8 = load i8, ptr %h4, align 1
  %ns8  = load i8, ptr %h5, align 1
  %ft   = zext i8 %ft8 to i64
  %qp_y = zext i8 %qy8 to i64
  %qp_uv = zext i8 %quv8 to i64
  %nslices = zext i8 %ns8 to i64

  %p41 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41
  %p42 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43
  %p44 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 44
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46
  store i64 %ft, ptr %p41, align 8
  store i64 %qp_y, ptr %p42, align 8
  store i64 %qp_uv, ptr %p43, align 8
  store i64 %nslices, ptr %p44, align 8
  store ptr %payload, ptr %p46, align 8

  ; Load self-adapted autoencoder weights theta_E from frame header
  %hw0 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 6, i64 0
  %hw1 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 6, i64 1
  %hw2 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 6, i64 2
  %hw3 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 6, i64 3
  %cw0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 0
  %cw1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 1
  %cw2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 2
  %cw3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 3
  %wv0 = load i16, ptr %hw0, align 2
  %wv1 = load i16, ptr %hw1, align 2
  %wv2 = load i16, ptr %hw2, align 2
  %wv3 = load i16, ptr %hw3, align 2
  store i16 %wv0, ptr %cw0, align 2
  store i16 %wv1, ptr %cw1, align 2
  store i16 %wv2, ptr %cw2, align 2
  store i16 %wv3, ptr %cw3, align 2

  ; Build slice offset table from leading [nslices x u32] slice lengths
  %tbl_sz = shl i64 %nslices, 2
  br label %off_loop

off_loop:
  %si = phi i64 [ 0, %setup ], [ %si_next, %off_loop ]
  %cur_o = phi i64 [ %tbl_sz, %setup ], [ %next_o, %off_loop ]
  %op = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47, i64 %si
  store i64 %cur_o, ptr %op, align 8
  %to = shl i64 %si, 2
  %tp_len = getelementptr inbounds i8, ptr %payload, i64 %to
  %sl32 = call i32 @get_u32(ptr %tp_len)
  %sl64 = zext i32 %sl32 to i64
  %next_o = add i64 %cur_o, %sl64
  %si_next = add i64 %si, 1
  %smore = icmp slt i64 %si_next, %nslices
  br i1 %smore, label %off_loop, label %dispatch_video

dispatch_video:
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11
  %tp = load ptr, ptr %p11, align 8
  %is_i = icmp eq i64 %ft, 0
  br i1 %is_i, label %dec_iframe, label %dec_pframe

dec_iframe:
  call void @aaa_tp_run(ptr %tp, ptr @w_iframe_dec_p1, ptr %ctx)
  call void @aaa_tp_run(ptr %tp, ptr @w_iframe_dec_p2, ptr %ctx)
  br label %dec_enhance

dec_pframe:
  call void @aaa_tp_run(ptr %tp, ptr @w_pframe_dec, ptr %ctx)
  br label %dec_enhance

dec_enhance:
  ; Client-local Nash self-adaptation of post-reconstruction neural enhancer
  %ds0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49, i64 0
  %ds1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49, i64 1
  %ds2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49, i64 2
  %ds3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49, i64 3
  %ds4 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49, i64 4
  %qpf = sitofp i64 %qp_y to float
  store float %qpf, ptr %ds0, align 4
  store float 0.14, ptr %ds1, align 4
  store float %cur_dec_load, ptr %ds2, align 4
  call void @aaa_nash_decoder_step(ptr %ds0)

  %tau_f = load float, ptr %ds3, align 4
  %str_f = load float, ptr %ds4, align 4
  %tau_i = fptosi float %tau_f to i64
  %str_i = fptosi float %str_f to i64
  %p50 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 50
  %p51 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51
  store i64 %tau_i, ptr %p50, align 8
  store i64 %str_i, ptr %p51, align 8

  %do_enh = icmp sgt i64 %str_i, 0
  br i1 %do_enh, label %run_enh, label %dec_audio

run_enh:
  call void @aaa_tp_run(ptr %tp, ptr @w_neural_enhance, ptr %ctx)
  br label %dec_audio

dec_audio:
  %af32 = load i32, ptr %h8, align 4
  %af = zext i32 %af32 to i64
  %has_aud = icmp sgt i64 %af, 0
  br i1 %has_aud, label %do_dec_aud, label %finish_frame

do_dec_aud:
  %vb32 = load i32, ptr %h7, align 4
  %vb = zext i32 %vb32 to i64
  %ab32 = load i32, ptr %h11, align 4
  %ab = zext i32 %ab32 to i64
  %aq16 = load i16, ptr %h9, align 2
  %aqa = zext i16 %aq16 to i64
  %p8  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 8
  %ch  = load i64, ptr %p8, align 8
  %p53 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 53
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %ares = load ptr, ptr %p53, align 8
  %arec = load ptr, ptr %p54, align 8

  %aud_src = getelementptr inbounds i8, ptr %payload, i64 %vb
  %nsamp = mul i64 %af, %ch
  call void @aaa_entropy_decode_audio(ptr %aud_src, i64 %ab, ptr %ares, i64 %nsamp)
  call void @aaa_audio_decode_frame(ptr %ares, ptr %arec, i64 %af, i64 %ch, i64 %aqa)
  br label %finish_frame

finish_frame:
  ; Note: caller writes ctx->enh_y / ctx->rec_u / ctx->rec_v BEFORE swap_ref!
  ret i32 0
}

; ---------------------------------------------------------------------------
; Offline File Encoder: YUV420p (+ optional PCM16) -> .aaa bitstream
; ---------------------------------------------------------------------------
define i32 @aaa_encode_file(
    ptr %in_yuv_path, ptr %out_aaa_path, i64 %w, i64 %h, i64 %fps,
    i64 %init_qp, i64 %threads, ptr %in_pcm_path, i64 %sr, i64 %ch) {
entry:
  %f_in = call ptr @fopen(ptr %in_yuv_path, ptr @.mode_rb)
  %ok_in = icmp ne ptr %f_in, null
  br i1 %ok_in, label %open_out, label %err_open

open_out:
  %f_out = call ptr @fopen(ptr %out_aaa_path, ptr @.mode_wb)
  %ok_out = icmp ne ptr %f_out, null
  br i1 %ok_out, label %open_pcm_chk, label %err_out

err_open:
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

err_out:
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

open_pcm_chk:
  %has_pcm_path = icmp ne ptr %in_pcm_path, null
  br i1 %has_pcm_path, label %do_open_pcm, label %no_pcm

do_open_pcm:
  %fp_pcm = call ptr @fopen(ptr %in_pcm_path, ptr @.mode_rb)
  br label %start_codec

no_pcm:
  br label %start_codec

start_codec:
  %f_pcm = phi ptr [ %fp_pcm, %do_open_pcm ], [ null, %no_pcm ]
  %gop = mul i64 %fps, 2  ; Keyframe every 2 seconds (e.g. 60 frames at 30fps)
  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads)

  ; Write 32-byte AAA1 stream header
  %shdr = alloca %AaaStreamHdr, align 4
  %s0 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 0
  %s1 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 1
  %s2 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 2
  %s3 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 3
  %s4 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 4
  %s5 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 5
  %s6 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 6
  %s7 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 7
  store i32 826360129, ptr %s0, align 4 ; "AAA1"
  %w32 = trunc i64 %w to i32
  %h32 = trunc i64 %h to i32
  %fps32 = trunc i64 %fps to i32
  %sr32 = trunc i64 %sr to i32
  %ch32 = trunc i64 %ch to i32
  %gop32 = trunc i64 %gop to i32
  store i32 %w32, ptr %s1, align 4
  store i32 %h32, ptr %s2, align 4
  store i32 %fps32, ptr %s3, align 4
  store i32 %sr32, ptr %s4, align 4
  store i32 %ch32, ptr %s5, align 4
  store i32 %gop32, ptr %s6, align 4
  store i32 1, ptr %s7, align 4
  call i64 @fwrite(ptr %shdr, i64 1, i64 32, ptr %f_out)

  ; Init Nash encoder state with initial QP
  %ns0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48, i64 0
  %ns2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48, i64 2
  %ns3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48, i64 3
  %ns5 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48, i64 5
  %ns6 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48, i64 6
  %iqpf = sitofp i64 %init_qp to float
  store float %iqpf, ptr %ns0, align 4
  ; Derive target bpp smoothly from init_qp (keeps offline QP faithful while self-adapting)
  %tbpp = fdiv float 1.2, %iqpf
  store float %tbpp, ptr %ns2, align 4

  %fhdr = alloca %AaaFrameHdr, align 4
  %dummy_fb = alloca [16 x float], align 16
  %p52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %ain = load ptr, ptr %p52, align 8
  %pkt = load ptr, ptr %p56, align 8

  %aud_per_frame = sdiv i64 %sr, %fps
  %pixels_per_frame = mul i64 %w, %h
  %pixels_f = sitofp i64 %pixels_per_frame to float
  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double

  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %frame_loop

frame_loop:
  %fidx = phi i64 [ 0, %start_codec ], [ %fidx_next, %frame_done ]
  %tot_bytes = phi i64 [ 32, %start_codec ], [ %tot_bytes_next, %frame_done ]
  %cur_qp = phi i64 [ %init_qp, %start_codec ], [ %next_qp, %frame_done ]

  %got_yuv = call i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %f_in)
  %has_frame = icmp ne i32 %got_yuv, 0
  br i1 %has_frame, label %read_aud_chk, label %done_all

read_aud_chk:
  %has_af = icmp ne ptr %f_pcm, null
  %want_af = icmp sgt i64 %aud_per_frame, 0
  %do_af = and i1 %has_af, %want_af
  br i1 %do_af, label %read_aud, label %no_aud_frame

read_aud:
  %samps_want = mul i64 %aud_per_frame, %ch
  %bytes_want = shl i64 %samps_want, 1
  %got_ab = call i64 @fread(ptr %ain, i64 1, i64 %bytes_want, ptr %f_pcm)
  %got_samps = lshr i64 %got_ab, 1
  %got_af = sdiv i64 %got_samps, %ch
  br label %do_enc

no_aud_frame:
  br label %do_enc

do_enc:
  %af_this = phi i64 [ %got_af, %read_aud ], [ 0, %no_aud_frame ]
  %mod_gop = srem i64 %fidx, %gop
  %is_key = icmp eq i64 %mod_gop, 0
  %ftype = select i1 %is_key, i64 0, i64 1

  %pbytes = call i64 @aaa_encode_frame(ptr %ctx, ptr %fhdr, i64 %fidx, i64 %ftype, i64 %cur_qp, i64 %af_this, i64 16)
  call i64 @fwrite(ptr %fhdr, i64 1, i64 48, ptr %f_out)
  call i64 @fwrite(ptr %pkt, i64 1, i64 %pbytes, ptr %f_out)

  ; Update Nash self-adaptation state (observing rate & CPU load)
  %bits_f = sitofp i64 %pbytes to float
  %bits8 = fmul float %bits_f, 8.0
  %bpp = fdiv float %bits8, %pixels_f
  store float %bpp, ptr %ns3, align 4
  %tn = call double @aaa_now_sec()
  %cn = call double @aaa_cpu_sec()
  %dw = fsub double %tn, %t0
  %dc = fsub double %cn, %c0
  %dw_s = fadd double %dw, 1.000000e-06
  %ld_d0 = fdiv double %dc, %dw_s
  %ld_d  = fdiv double %ld_d0, %hw_cores_d
  %ld_f  = fptrunc double %ld_d to float
  store float %ld_f, ptr %ns5, align 4

  ; Keep QP gently adaptive on P-frames (bounded within +/-2 of init_qp for offline determinism)
  %nash_qp_raw = call i64 @aaa_nash_encoder_step(ptr %ns0, ptr %dummy_fb, i64 0)
  %min_q = sub i64 %init_qp, 2
  %min_q2 = icmp slt i64 %min_q, 2
  %min_q3 = select i1 %min_q2, i64 2, i64 %min_q
  %max_q = add i64 %init_qp, 2
  %c_lo = icmp slt i64 %nash_qp_raw, %min_q3
  %q_c1 = select i1 %c_lo, i64 %min_q3, i64 %nash_qp_raw
  %c_hi = icmp sgt i64 %q_c1, %max_q
  %next_qp = select i1 %c_hi, i64 %max_q, i64 %q_c1

  br label %frame_done

frame_done:
  %pkt_tot = add i64 %pbytes, 48
  %tot_bytes_next = add i64 %tot_bytes, %pkt_tot
  %fidx_next = add i64 %fidx, 1
  br label %frame_loop

done_all:
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  %wall = fsub double %t1, %t0
  %cpu  = fsub double %c1, %c0
  %wall_s = fadd double %wall, 1.000000e-09
  %nf_d = sitofp i64 %fidx to double
  %fps_meas = fdiv double %nf_d, %wall_s

  %fps_d = sitofp i64 %fps to double
  %dur_s = fdiv double %nf_d, %fps_d
  %dur_safe = fadd double %dur_s, 1.000000e-09
  %tb_d = sitofp i64 %tot_bytes to double
  %bits_tot = fmul double %tb_d, 8.0
  %mbps = fdiv double %bits_tot, %dur_safe
  %mbps_m = fdiv double %mbps, 1.000000e+06

  %raw_per_f0 = mul i64 %pixels_per_frame, 3
  %raw_per_f  = lshr i64 %raw_per_f0, 1
  %raw_tot = mul i64 %raw_per_f, %fidx
  %raw_d = sitofp i64 %raw_tot to double
  %tb_safe = fadd double %tb_d, 1.0
  %ratio = fdiv double %raw_d, %tb_safe

  %ld0 = fdiv double %cpu, %wall_s
  %ld1 = fdiv double %ld0, %hw_cores_d
  %load_pct = fmul double %ld1, 100.0

  %ngf = load float, ptr %ns6, align 4
  %ngd = fpext float %ngf to double

  call i32 (ptr, ...) @printf(ptr @.fmt_enc_done, i64 %fidx, i64 %w, i64 %h, i64 %fps, double %fps_meas, double %mbps_m, double %ratio, double %load_pct, double %ngd)

  call void @aaa_ctx_destroy(ptr %ctx)
  call i32 @fclose(ptr %f_in)
  call i32 @fclose(ptr %f_out)
  %has_fpcm_close = icmp ne ptr %f_pcm, null
  br i1 %has_fpcm_close, label %close_pcm, label %ret_ok

close_pcm:
  call i32 @fclose(ptr %f_pcm)
  br label %ret_ok

ret_ok:
  ret i32 0
}

; ---------------------------------------------------------------------------
; Offline File Decoder: .aaa bitstream -> YUV420p (+ optional PCM16)
; ---------------------------------------------------------------------------
define i32 @aaa_decode_file(ptr %in_aaa_path, ptr %out_yuv_path, i64 %threads, ptr %out_pcm_path) {
entry:
  %f_in = call ptr @fopen(ptr %in_aaa_path, ptr @.mode_rb)
  %ok_in = icmp ne ptr %f_in, null
  br i1 %ok_in, label %read_shdr, label %err_open

err_open:
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

read_shdr:
  %shdr = alloca %AaaStreamHdr, align 4
  %got_h = call i64 @fread(ptr %shdr, i64 1, i64 32, ptr %f_in)
  %ok_h = icmp eq i64 %got_h, 32
  br i1 %ok_h, label %check_magic, label %err_hdr

check_magic:
  %s0 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 0
  %mag = load i32, ptr %s0, align 4
  %ok_m = icmp eq i32 %mag, 826360129
  br i1 %ok_m, label %open_out, label %err_hdr

err_hdr:
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_err_hdr)
  ret i32 1

open_out:
  %f_out = call ptr @fopen(ptr %out_yuv_path, ptr @.mode_wb)
  %ok_out = icmp ne ptr %f_out, null
  br i1 %ok_out, label %open_pcm_chk, label %err_out

err_out:
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

open_pcm_chk:
  %has_pp = icmp ne ptr %out_pcm_path, null
  br i1 %has_pp, label %do_open_pcm, label %no_pcm

do_open_pcm:
  %fp_pcm = call ptr @fopen(ptr %out_pcm_path, ptr @.mode_wb)
  br label %init_dec

no_pcm:
  br label %init_dec

init_dec:
  %f_pcm = phi ptr [ %fp_pcm, %do_open_pcm ], [ null, %no_pcm ]
  %s1 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 1
  %s2 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 2
  %s3 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 3
  %s4 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 4
  %s5 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 5
  %s6 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 6

  %w32 = load i32, ptr %s1, align 4
  %h32 = load i32, ptr %s2, align 4
  %fps32 = load i32, ptr %s3, align 4
  %sr32 = load i32, ptr %s4, align 4
  %ch32 = load i32, ptr %s5, align 4
  %gop32 = load i32, ptr %s6, align 4

  %w = zext i32 %w32 to i64
  %h = zext i32 %h32 to i64
  %fps = zext i32 %fps32 to i64
  %sr = zext i32 %sr32 to i64
  %ch = zext i32 %ch32 to i64
  %gop = zext i32 %gop32 to i64

  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads)
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %arec = load ptr, ptr %p54, align 8
  %pkt = load ptr, ptr %p56, align 8

  %fhdr = alloca %AaaFrameHdr, align 4
  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double
  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %dec_loop

dec_loop:
  %fidx = phi i64 [ 0, %init_dec ], [ %fidx_next, %dec_next ]
  %got_fh = call i64 @fread(ptr %fhdr, i64 1, i64 48, ptr %f_in)
  %ok_fh = icmp eq i64 %got_fh, 48
  br i1 %ok_fh, label %read_payload, label %done_dec

read_payload:
  %h14 = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 14
  %plen32 = load i32, ptr %h14, align 4
  %plen = zext i32 %plen32 to i64
  %got_pl = call i64 @fread(ptr %pkt, i64 1, i64 %plen, ptr %f_in)
  %ok_pl = icmp eq i64 %got_pl, %plen
  br i1 %ok_pl, label %do_dec, label %done_dec

do_dec:
  %tn = call double @aaa_now_sec()
  %cn = call double @aaa_cpu_sec()
  %dw = fsub double %tn, %t0
  %dc = fsub double %cn, %c0
  %dw_s = fadd double %dw, 1.000000e-05
  %ld0 = fdiv double %dc, %dw_s
  %ld1 = fdiv double %ld0, %hw_cores_d
  %ld_f = fptrunc double %ld1 to float

  %rc = call i32 @aaa_decode_frame(ptr %ctx, ptr %fhdr, ptr %pkt, float %ld_f)
  call void @aaa_ctx_write_yuv_file(ptr %ctx, ptr %f_out)

  %h8 = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 8
  %af32 = load i32, ptr %h8, align 4
  %af = zext i32 %af32 to i64
  %has_pcm = icmp ne ptr %f_pcm, null
  %has_af = icmp sgt i64 %af, 0
  %wr_aud = and i1 %has_pcm, %has_af
  br i1 %wr_aud, label %do_wr_aud, label %dec_next

do_wr_aud:
  %nsamp = mul i64 %af, %ch
  %nbytes = shl i64 %nsamp, 1
  call i64 @fwrite(ptr %arec, i64 1, i64 %nbytes, ptr %f_pcm)
  br label %dec_next

dec_next:
  call void @aaa_ctx_swap_ref(ptr %ctx)
  %fidx_next = add i64 %fidx, 1
  br label %dec_loop

done_dec:
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  %wall = fsub double %t1, %t0
  %cpu  = fsub double %c1, %c0
  %wall_s = fadd double %wall, 1.000000e-09
  %nf_d = sitofp i64 %fidx to double
  %fps_meas = fdiv double %nf_d, %wall_s
  %ld_d0 = fdiv double %cpu, %wall_s
  %ld_d1 = fdiv double %ld_d0, %hw_cores_d
  %load_pct = fmul double %ld_d1, 100.0

  %cw0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 0
  %cw1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45, i64 1
  %w0v = load i16, ptr %cw0, align 2
  %w1v = load i16, ptr %cw1, align 2
  %w0i = sext i16 %w0v to i32
  %w1i = sext i16 %w1v to i32

  call i32 (ptr, ...) @printf(ptr @.fmt_dec_done, i64 %fidx, i64 %w, i64 %h, double %fps_meas, double %load_pct, i32 %w0i, i32 %w1i)

  call void @aaa_ctx_destroy(ptr %ctx)
  call i32 @fclose(ptr %f_in)
  call i32 @fclose(ptr %f_out)
  %has_pclose = icmp ne ptr %f_pcm, null
  br i1 %has_pclose, label %close_pcm, label %ret_ok

close_pcm:
  call i32 @fclose(ptr %f_pcm)
  br label %ret_ok

ret_ok:
  ret i32 0
}

; ---------------------------------------------------------------------------
; Pure In-Memory 4K 120FPS Throughput & CPU Load Benchmark (zero disk I/O bias)
; ---------------------------------------------------------------------------
define i32 @aaa_bench_file(ptr %in_yuv_path, i64 %w, i64 %h, i64 %max_frames, i64 %qp, i64 %threads) {
entry:
  %f_in = call ptr @fopen(ptr %in_yuv_path, ptr @.mode_rb)
  %ok_in = icmp ne ptr %f_in, null
  br i1 %ok_in, label %load_frames, label %err_open

err_open:
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

load_frames:
  %pix = mul i64 %w, %h
  %fbytes0 = mul i64 %pix, 3
  %fbytes = lshr i64 %fbytes0, 1
  %tot_raw_alloc = mul i64 %fbytes, %max_frames
  %raw_all = call ptr @malloc(i64 %tot_raw_alloc)
  %got_bytes = call i64 @fread(ptr %raw_all, i64 1, i64 %tot_raw_alloc, ptr %f_in)
  call i32 @fclose(ptr %f_in)
  %nframes = sdiv i64 %got_bytes, %fbytes
  %has_f = icmp sgt i64 %nframes, 0
  br i1 %has_f, label %setup_bench, label %err_empty

err_empty:
  call void @free(ptr %raw_all)
  ret i32 1

setup_bench:
  %ctx_e = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 120, i64 0, i64 0, i64 60, i64 %threads)
  %ctx_d = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 120, i64 0, i64 0, i64 60, i64 %threads)
  %p10 = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 10
  %actual_thr = load i64, ptr %p10, align 8

  ; Pre-allocate array of encoded headers & payloads in RAM so ENC and DEC are timed separately!
  %hdr_sz_p = getelementptr %AaaFrameHdr, ptr null, i32 1
  %hdr_sz = ptrtoint ptr %hdr_sz_p to i64
  %hdrs = call ptr @calloc(i64 %nframes, i64 %hdr_sz)
  %pkts = call ptr @calloc(i64 %nframes, i64 8)

  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 14
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 56

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uvw = load i64, ptr %p4, align 8
  %uvh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8
  %epkt = load ptr, ptr %p56, align 8
  %w2 = lshr i64 %w, 1
  %h2 = lshr i64 %h, 1
  %uv_raw_sz = mul i64 %w2, %h2

  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double

  ; Zero-copy src pointers when w==pad_w && h==pad_h (exact for 4K 3840x2160!)
  %eq_w = icmp eq i64 %w, %pw
  %eq_h = icmp eq i64 %h, %ph
  %can_zc = and i1 %eq_w, %eq_h

  ; Pre-allocated arena for encoded packets (zero malloc inside timed encode loop!)
  %arena_sz = mul i64 %nframes, 1048576
  %arena = call ptr @malloc(i64 %arena_sz)

  ; --- Benchmark ENCODE ---
  %et0 = call double @aaa_now_sec()
  %ec0 = call double @aaa_cpu_sec()
  br label %enc_loop

enc_loop:
  %ei = phi i64 [ 0, %setup_bench ], [ %ei_next, %enc_latch ]
  %enc_bytes = phi i64 [ 0, %setup_bench ], [ %enc_bytes_next, %enc_latch ]
  %arena_off = phi i64 [ 0, %setup_bench ], [ %arena_off_next, %enc_latch ]

  %foff = mul i64 %ei, %fbytes
  %fy_ptr = getelementptr inbounds i8, ptr %raw_all, i64 %foff
  %fu_ptr = getelementptr inbounds i8, ptr %fy_ptr, i64 %pix
  %fv_ptr = getelementptr inbounds i8, ptr %fu_ptr, i64 %uv_raw_sz

  br i1 %can_zc, label %set_zc, label %do_cp

set_zc:
  store ptr %fy_ptr, ptr %p12, align 8
  store ptr %fu_ptr, ptr %p13, align 8
  store ptr %fv_ptr, ptr %p14, align 8
  br label %run_enc_f

do_cp:
  call void @copy_plane_padded_mem(ptr %fy_ptr, ptr %sy, i64 %w, i64 %h, i64 %pw, i64 %ph)
  call void @copy_plane_padded_mem(ptr %fu_ptr, ptr %su, i64 %w2, i64 %h2, i64 %uvw, i64 %uvh)
  call void @copy_plane_padded_mem(ptr %fv_ptr, ptr %sv, i64 %w2, i64 %h2, i64 %uvw, i64 %uvh)
  br label %run_enc_f

run_enc_f:
  %emod = srem i64 %ei, 60
  %eis_i = icmp eq i64 %emod, 0
  %eft = select i1 %eis_i, i64 0, i64 1

  %ehdr = getelementptr inbounds %AaaFrameHdr, ptr %hdrs, i64 %ei
  %eb = call i64 @aaa_encode_frame(ptr %ctx_e, ptr %ehdr, i64 %ei, i64 %eft, i64 %qp, i64 0, i64 16)
  %copy_buf = getelementptr inbounds i8, ptr %arena, i64 %arena_off
  call ptr @memcpy(ptr %copy_buf, ptr %epkt, i64 %eb)
  %pkt_slot = getelementptr inbounds ptr, ptr %pkts, i64 %ei
  store ptr %copy_buf, ptr %pkt_slot, align 8

  %eb48 = add i64 %eb, 48
  %enc_bytes_next = add i64 %enc_bytes, %eb48
  %arena_off_next = add i64 %arena_off, %eb
  br label %enc_latch

enc_latch:
  %ei_next = add i64 %ei, 1
  %emore = icmp slt i64 %ei_next, %nframes
  br i1 %emore, label %enc_loop, label %enc_restore_ptrs

enc_restore_ptrs:
  store ptr %sy, ptr %p12, align 8
  store ptr %su, ptr %p13, align 8
  store ptr %sv, ptr %p14, align 8
  br label %enc_done

enc_done:
  %et1 = call double @aaa_now_sec()
  %ec1 = call double @aaa_cpu_sec()
  %ewall = fsub double %et1, %et0
  %ecpu  = fsub double %ec1, %ec0
  %ewall_s = fadd double %ewall, 1.000000e-09
  %nf_d = sitofp i64 %nframes to double
  %enc_fps = fdiv double %nf_d, %ewall_s
  %eld0 = fdiv double %ecpu, %ewall_s
  %eld1 = fdiv double %eld0, %hw_cores_d
  %enc_load = fmul double %eld1, 100.0

  ; --- Benchmark DECODE ---
  %dt0 = call double @aaa_now_sec()
  %dc0 = call double @aaa_cpu_sec()
  br label %dec_loop

dec_loop:
  %di = phi i64 [ 0, %enc_done ], [ %di_next, %dec_loop ]
  %dhdr = getelementptr inbounds %AaaFrameHdr, ptr %hdrs, i64 %di
  %dpkt_slot = getelementptr inbounds ptr, ptr %pkts, i64 %di
  %dpkt = load ptr, ptr %dpkt_slot, align 8
  call i32 @aaa_decode_frame(ptr %ctx_d, ptr %dhdr, ptr %dpkt, float 0.20)
  call void @aaa_ctx_swap_ref(ptr %ctx_d)
  %di_next = add i64 %di, 1
  %dmore = icmp slt i64 %di_next, %nframes
  br i1 %dmore, label %dec_loop, label %dec_done

dec_done:
  %dt1 = call double @aaa_now_sec()
  %dc1 = call double @aaa_cpu_sec()
  %dwall = fsub double %dt1, %dt0
  %dcpu  = fsub double %dc1, %dc0
  %dwall_s = fadd double %dwall, 1.000000e-09
  %dec_fps = fdiv double %nf_d, %dwall_s
  %dld0 = fdiv double %dcpu, %dwall_s
  %dld1 = fdiv double %dld0, %hw_cores_d
  %dec_load = fmul double %dld1, 100.0

  ; Bitrate at 30fps reference & compression ratio
  %dur30 = fdiv double %nf_d, 30.0
  %eb_d = sitofp i64 %enc_bytes_next to double
  %bits = fmul double %eb_d, 8.0
  %mbps = fdiv double %bits, %dur30
  %mbps_m = fdiv double %mbps, 1.000000e+06
  %raw_tot = mul i64 %fbytes, %nframes
  %raw_d = sitofp i64 %raw_tot to double
  %ratio = fdiv double %raw_d, %eb_d

  call i32 (ptr, ...) @printf(ptr @.fmt_bench, i64 %w, i64 %h, i64 %nframes, i64 %actual_thr, double %enc_fps, double %enc_load, double %dec_fps, double %dec_load, double %mbps_m, double %ratio)

  ; Free arena & buffers
  call void @free(ptr %arena)
  call void @free(ptr %pkts)
  call void @free(ptr %hdrs)
  call void @free(ptr %raw_all)
  call void @aaa_ctx_destroy(ptr %ctx_e)
  call void @aaa_ctx_destroy(ptr %ctx_d)
  ret i32 0
}
