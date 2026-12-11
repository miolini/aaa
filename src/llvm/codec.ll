; Adaptive Audio-visual Autoencoder (AAA9) — True End-to-End Nonlinear Joint A/V Neural Codec
; Pure LLVM IR orchestrating MLIR full-frame neural kernels, GRU recurrence,
; bidirectional Cross-Modal FiLM, Learned Neural Entropy Range Coder, Adam backprop, and thread pool.
;
; ZERO classical wavelets, ZERO lifting, ZERO DCT, ZERO 3x3 CNNs, ZERO block splitting!

declare ptr    @fopen(ptr, ptr)
declare i64    @fread(ptr, i64, i64, ptr)
declare i64    @fwrite(ptr, i64, i64, ptr)
declare i32    @fclose(ptr)
declare i32    @fseek(ptr, i64, i32)
declare i32    @printf(ptr, ...)
declare ptr    @calloc(i64, i64)
declare void   @free(ptr)
declare void   @llvm.memset.p0.i64(ptr, i8, i64, i1)

; Thread pool & telemetry (threadpool.ll)
declare ptr    @aaa_tp_create(i64)
declare void   @aaa_tp_destroy(ptr)
declare void   @aaa_tp_run(ptr, ptr, ptr)
declare double @aaa_now_sec()
declare double @aaa_cpu_sec()
declare i64    @aaa_hw_cores()
declare i64    @aaa_default_threads()

; MLIR AAA9 Full-Frame Joint Neural Autoencoder Kernels (neural_av_ae.mlir)
declare void @aaa9_init_weights(ptr)
declare void @aaa9_video_enc_strip(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa9_audio_enc(ptr, ptr, ptr, i64, i64)
declare void @aaa9_pool_summary(ptr, i64, ptr)
declare void @aaa9_joint_bottleneck_gru_enc(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64, i64)
declare void @aaa9_joint_dec_gru_mlp(ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void @aaa9_video_dec_strip(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa9_audio_dec(ptr, ptr, ptr, i64, i64)

; MLIR AAA9 Backprop, Adam & Nash Controllers (nash_adapt.mlir)
declare float @aaa9_train_step_video(ptr, ptr, ptr, ptr, ptr, i64, i64, float, float, i64)
declare float @aaa9_train_step_audio(ptr, ptr, ptr, i64, i64, float, float)
declare float @aaa9_train_step_entropy(ptr, ptr, ptr, i64, i64, i32)
declare void  @aaa9_adam_step(ptr, ptr, ptr, ptr, float, i64)
declare void  @aaa_nash_decoder_step(ptr)

; Freestanding Neural-Entropy 32-bit Laplacian Range Coder (bitstream.ll)
declare void @rc_enc_init(ptr, ptr, i64)
declare i64  @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa9_rc_encode_latents(ptr, ptr, ptr, i64, i64, i64)
declare void @aaa9_rc_decode_latents(ptr, ptr, ptr, i64, i64, i64)
declare i32  @aaa_checksum32(ptr, i64)

; Stream Header (32 bytes, followed by 16384-byte w[4096] float32 weights)
; magic = 0x39414141 ("AAA9" = 960577857), version = 9
%Aaa9StreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }

; Per-Frame Header (16 bytes)
; { u8 ft, u8 flags, u16 qstep_q12, u16 aud_qstep_q12, u16 aud_frames, u32 checksum32, u32 payload_bytes }
%Aaa9FrameHdr = type { i8, i8, i16, i16, i16, i32, i32 }

; Codec Context
%AaaCtx = type {
  i64, ; 0: width
  i64, ; 1: height
  i64, ; 2: fps
  i64, ; 3: aud_sr
  i64, ; 4: aud_ch
  i64, ; 5: lw (width / 8)
  i64, ; 6: lh (height / 8)
  i64, ; 7: n_vtok (lw * lh)
  i64, ; 8: n_threads
  ptr, ; 9: pool
  ptr, ; 10: y_buf (w*h i8)
  ptr, ; 11: u_buf (w*h/4 i8)
  ptr, ; 12: v_buf (w*h/4 i8)
  ptr, ; 13: fv_buf (n_vtok*16 f32)
  ptr, ; 14: fv_dec (n_vtok*16 f32)
  ptr, ; 15: h_prev (n_vtok*8 f32)
  ptr, ; 16: h_next (n_vtok*8 f32)
  ptr, ; 17: zp_buf (n_vtok*8 f32)
  ptr, ; 18: q_v (n_vtok*8 i32)
  ptr, ; 19: pcm_buf (4096*2 i16)
  ptr, ; 20: fa_buf (512*16 f32)
  ptr, ; 21: fa_dec (512*16 f32)
  ptr, ; 22: ha_prev (512*8 f32)
  ptr, ; 23: ha_next (512*8 f32)
  ptr, ; 24: q_a (512*8 i32)
  ptr, ; 25: w (4096 f32)
  [8 x float],  ; 26: g_v
  [8 x float],  ; 27: g_a
  [16 x float], ; 28: dec_state
  float,        ; 29: cur_qstep
  i32,          ; 30: cur_is_key
  i32           ; 31: last_aud_frames
}

@.m_rb = private unnamed_addr constant [3 x i8] c"rb\00"
@.m_wb = private unnamed_addr constant [3 x i8] c"wb\00"
@.wpath_def = private unnamed_addr constant [23 x i8] c"build/aaa9_weights.bin\00"

@.fmt_enc = private unnamed_addr constant [84 x i8] c"AAA9 encode: %lld frames (%lldx%lld) | %.2f kbps | %.2f FPS | CPU load=%.1f%% | %s\0A\00"
@.fmt_dec = private unnamed_addr constant [72 x i8] c"AAA9 decode: %lld frames (%lldx%lld) | %.2f FPS | CPU load=%.1f%% | %s\0A\00"
@.fmt_bch = private unnamed_addr constant [86 x i8] c"AAA9 bench (%lldx%lld, %lld thr): enc=%.2f FPS dec=%.2f FPS | %.2f kbps | CPU=%.1f%%\0A\00"
@.fmt_trn = private unnamed_addr constant [72 x i8] c"AAA9 train step %lld/%lld: v_loss=%.5f a_loss=%.5f e_nll=%.4f (%.2f s)\0A\00"
@.fmt_trd = private unnamed_addr constant [50 x i8] c"AAA9 train complete: saved 16384-byte weights %s\0A\00"
@.fmt_err = private unnamed_addr constant [34 x i8] c"AAA9 ERROR: file or stream error\0A\00"

; ---------------------------------------------------------------------------
; Parallel Thread Pool Workers
; ---------------------------------------------------------------------------
define private void @worker_vid_enc(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %pw   = load i64, ptr %ctx, align 8
  %p_h  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %ph   = load i64, ptr %p_h, align 8
  %p_lh = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %lh   = load i64, ptr %p_lh, align 8
  %s0   = mul i64 %tid, %lh
  %ly_s = udiv i64 %s0, %nt
  %t1   = add i64 %tid, 1
  %e0   = mul i64 %t1, %lh
  %ly_e = udiv i64 %e0, %nt
  %has  = icmp ult i64 %ly_s, %ly_e
  br i1 %has, label %run, label %done
run:
  %py  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %pfv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %pw2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %y   = load ptr, ptr %py, align 8
  %u   = load ptr, ptr %pu, align 8
  %v   = load ptr, ptr %pv, align 8
  %fv  = load ptr, ptr %pfv, align 8
  %w   = load ptr, ptr %pw2, align 8
  call void @aaa9_video_enc_strip(ptr %y, ptr %u, ptr %v, ptr %w, ptr %fv, i64 %pw, i64 %ph, i64 %ly_s, i64 %ly_e)
  br label %done
done:
  ret void
}

define private void @worker_vid_gru_enc(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p_nv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %nv   = load i64, ptr %p_nv, align 8
  %s0   = mul i64 %tid, %nv
  %ts   = udiv i64 %s0, %nt
  %t1   = add i64 %tid, 1
  %e0   = mul i64 %t1, %nv
  %te   = udiv i64 %e0, %nt
  %has  = icmp ult i64 %ts, %te
  br i1 %has, label %run, label %done
run:
  %pfv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %ga  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 27
  %php = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %phn = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %pzp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %pqv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pw  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pqs = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 29
  %pik = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %fv  = load ptr, ptr %pfv, align 8
  %hp  = load ptr, ptr %php, align 8
  %hn  = load ptr, ptr %phn, align 8
  %zp  = load ptr, ptr %pzp, align 8
  %qv  = load ptr, ptr %pqv, align 8
  %w   = load ptr, ptr %pw, align 8
  %qs  = load float, ptr %pqs, align 4
  %ik  = load i32, ptr %pik, align 4
  %ik64 = zext i32 %ik to i64
  call void @aaa9_joint_bottleneck_gru_enc(ptr %fv, ptr %ga, ptr %hp, ptr %hn, ptr %zp, ptr %qv, ptr %w, i64 %ts, i64 %te, float %qs, i64 %ik64, i64 0)
  br label %done
done:
  ret void
}

define private void @worker_vid_gru_dec(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p_nv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %nv   = load i64, ptr %p_nv, align 8
  %s0   = mul i64 %tid, %nv
  %ts   = udiv i64 %s0, %nt
  %t1   = add i64 %tid, 1
  %e0   = mul i64 %t1, %nv
  %te   = udiv i64 %e0, %nt
  %has  = icmp ult i64 %ts, %te
  br i1 %has, label %run, label %done
run:
  %pqv  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %php  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %phn  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %pfvd = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %pw   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pqs  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 29
  %pik  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %qv   = load ptr, ptr %pqv, align 8
  %hp   = load ptr, ptr %php, align 8
  %hn   = load ptr, ptr %phn, align 8
  %fvd  = load ptr, ptr %pfvd, align 8
  %w    = load ptr, ptr %pw, align 8
  %qs   = load float, ptr %pqs, align 4
  %ik   = load i32, ptr %pik, align 4
  %ik64 = zext i32 %ik to i64
  call void @aaa9_joint_dec_gru_mlp(ptr %qv, ptr %hp, ptr %hn, ptr %fvd, ptr %w, i64 %ts, i64 %te, float %qs, i64 %ik64)
  br label %done
done:
  ret void
}

define private void @worker_vid_dec(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %pw   = load i64, ptr %ctx, align 8
  %p_h  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %ph   = load i64, ptr %p_h, align 8
  %p_lh = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %lh   = load i64, ptr %p_lh, align 8
  %s0   = mul i64 %tid, %lh
  %ly_s = udiv i64 %s0, %nt
  %t1   = add i64 %tid, 1
  %e0   = mul i64 %t1, %lh
  %ly_e = udiv i64 %e0, %nt
  %has  = icmp ult i64 %ly_s, %ly_e
  br i1 %has, label %run, label %done
run:
  %pfvd = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %pw2  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %py   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %fvd  = load ptr, ptr %pfvd, align 8
  %w    = load ptr, ptr %pw2, align 8
  %y    = load ptr, ptr %py, align 8
  %u    = load ptr, ptr %pu, align 8
  %v    = load ptr, ptr %pv, align 8
  call void @aaa9_video_dec_strip(ptr %fvd, ptr %w, ptr %y, ptr %u, ptr %v, i64 %pw, i64 %ph, i64 %ly_s, i64 %ly_e)
  br label %done
done:
  ret void
}

; ---------------------------------------------------------------------------
; Context Lifecycle & Accessors
; ---------------------------------------------------------------------------
define ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %threads, i64 %load_w) {
entry:
  %ctx = call ptr @calloc(i64 1, i64 512)
  store i64 %w, ptr %ctx, align 8
  %p1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  store i64 %h, ptr %p1, align 8
  %p2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 2
  store i64 %fps, ptr %p2, align 8
  %p3 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 3
  store i64 %sr, ptr %p3, align 8
  %p4 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 4
  store i64 %ch, ptr %p4, align 8

  %lw = udiv i64 %w, 8
  %lh = udiv i64 %h, 8
  %nv = mul i64 %lw, %lh
  %p5 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 5
  %p6 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %p7 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  store i64 %lw, ptr %p5, align 8
  store i64 %lh, ptr %p6, align 8
  store i64 %nv, ptr %p7, align 8

  %auto_t = icmp sle i64 %threads, 0
  %def_t  = call i64 @aaa_default_threads()
  %nt     = select i1 %auto_t, i64 %def_t, i64 %threads
  %p8 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 8
  %p9 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  store i64 %nt, ptr %p8, align 8
  %pool = call ptr @aaa_tp_create(i64 %nt)
  store ptr %pool, ptr %p9, align 8

  %ysz = mul i64 %w, %h
  %usz = udiv i64 %ysz, 4
  %yb = call ptr @calloc(i64 %ysz, i64 1)
  %ub = call ptr @calloc(i64 %usz, i64 1)
  %vb = call ptr @calloc(i64 %usz, i64 1)
  %p10 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %p12 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  store ptr %yb, ptr %p10, align 8
  store ptr %ub, ptr %p11, align 8
  store ptr %vb, ptr %p12, align 8

  %nv16 = mul i64 %nv, 16
  %nv8  = mul i64 %nv, 8
  %fv   = call ptr @calloc(i64 %nv16, i64 4)
  %fvd  = call ptr @calloc(i64 %nv16, i64 4)
  %hp   = call ptr @calloc(i64 %nv8, i64 4)
  %hn   = call ptr @calloc(i64 %nv8, i64 4)
  %zp   = call ptr @calloc(i64 %nv8, i64 4)
  %qv   = call ptr @calloc(i64 %nv8, i64 4)
  %p13 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %p15 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  store ptr %fv,  ptr %p13, align 8
  store ptr %fvd, ptr %p14, align 8
  store ptr %hp,  ptr %p15, align 8
  store ptr %hn,  ptr %p16, align 8
  store ptr %zp,  ptr %p17, align 8
  store ptr %qv,  ptr %p18, align 8

  %pcm = call ptr @calloc(i64 8192, i64 2)
  %fa  = call ptr @calloc(i64 8192, i64 4)
  %fad = call ptr @calloc(i64 8192, i64 4)
  %hap = call ptr @calloc(i64 4096, i64 4)
  %han = call ptr @calloc(i64 4096, i64 4)
  %qa  = call ptr @calloc(i64 4096, i64 4)
  %p19 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  store ptr %pcm, ptr %p19, align 8
  store ptr %fa,  ptr %p20, align 8
  store ptr %fad, ptr %p21, align 8
  store ptr %hap, ptr %p22, align 8
  store ptr %han, ptr %p23, align 8
  store ptr %qa,  ptr %p24, align 8

  %wt = call ptr @calloc(i64 4096, i64 4)
  %p25 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  store ptr %wt, ptr %p25, align 8
  call void @aaa9_init_weights(ptr %wt)

  %do_lw = icmp ne i64 %load_w, 0
  br i1 %do_lw, label %try_load_w, label %ret_ctx

try_load_w:
  %fw = call ptr @fopen(ptr @.wpath_def, ptr @.m_rb)
  %has_fw = icmp ne ptr %fw, null
  br i1 %has_fw, label %read_w, label %ret_ctx

read_w:
  %nr = call i64 @fread(ptr %wt, i64 4, i64 4096, ptr %fw)
  %cl = call i32 @fclose(ptr %fw)
  br label %ret_ctx

ret_ctx:
  ret ptr %ctx
}

define void @aaa_ctx_destroy(ptr %ctx) {
entry:
  %is_null = icmp eq ptr %ctx, null
  br i1 %is_null, label %done, label %free_all
free_all:
  %pp9  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  %pp10 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pp11 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pp12 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %pp13 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %pp14 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %pp15 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %pp16 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %pp17 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %pp18 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pp19 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %pp20 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %pp21 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %pp22 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %pp23 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %pp24 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %pp25 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pool = load ptr, ptr %pp9,  align 8
  %p10  = load ptr, ptr %pp10, align 8
  %p11  = load ptr, ptr %pp11, align 8
  %p12  = load ptr, ptr %pp12, align 8
  %p13  = load ptr, ptr %pp13, align 8
  %p14  = load ptr, ptr %pp14, align 8
  %p15  = load ptr, ptr %pp15, align 8
  %p16  = load ptr, ptr %pp16, align 8
  %p17  = load ptr, ptr %pp17, align 8
  %p18  = load ptr, ptr %pp18, align 8
  %p19  = load ptr, ptr %pp19, align 8
  %p20  = load ptr, ptr %pp20, align 8
  %p21  = load ptr, ptr %pp21, align 8
  %p22  = load ptr, ptr %pp22, align 8
  %p23  = load ptr, ptr %pp23, align 8
  %p24  = load ptr, ptr %pp24, align 8
  %p25  = load ptr, ptr %pp25, align 8
  call void @aaa_tp_destroy(ptr %pool)
  call void @free(ptr %p10)
  call void @free(ptr %p11)
  call void @free(ptr %p12)
  call void @free(ptr %p13)
  call void @free(ptr %p14)
  call void @free(ptr %p15)
  call void @free(ptr %p16)
  call void @free(ptr %p17)
  call void @free(ptr %p18)
  call void @free(ptr %p19)
  call void @free(ptr %p20)
  call void @free(ptr %p21)
  call void @free(ptr %p22)
  call void @free(ptr %p23)
  call void @free(ptr %p24)
  call void @free(ptr %p25)
  call void @free(ptr %ctx)
  br label %done
done:
  ret void
}

define ptr @aaa_ctx_get_weights(ptr %ctx) {
entry:
  %pw = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %w  = load ptr, ptr %pw, align 8
  ret ptr %w
}

define ptr @aaa_ctx_get_pcm(ptr %ctx) {
entry:
  %pp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %p  = load ptr, ptr %pp, align 8
  ret ptr %p
}

define ptr @aaa_ctx_get_dec_state(ptr %ctx) {
entry:
  %p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 28
  ret ptr %p
}

define i32 @aaa_ctx_get_last_aud_frames(ptr %ctx) {
entry:
  %pn = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 31
  %n  = load i32, ptr %pn, align 4
  ret i32 %n
}

define i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %fp) {
entry:
  %w   = load i64, ptr %ctx, align 8
  %ph  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %h   = load i64, ptr %ph, align 8
  %ysz = mul i64 %w, %h
  %usz = udiv i64 %ysz, 4
  %py  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %yb  = load ptr, ptr %py, align 8
  %ub  = load ptr, ptr %pu, align 8
  %vb  = load ptr, ptr %pv, align 8
  %ny  = call i64 @fread(ptr %yb, i64 1, i64 %ysz, ptr %fp)
  %ok_y = icmp eq i64 %ny, %ysz
  br i1 %ok_y, label %rd_u, label %eof
rd_u:
  %nu = call i64 @fread(ptr %ub, i64 1, i64 %usz, ptr %fp)
  %nv = call i64 @fread(ptr %vb, i64 1, i64 %usz, ptr %fp)
  %ok_u = icmp eq i64 %nu, %usz
  %ok_v = icmp eq i64 %nv, %usz
  %ok   = and i1 %ok_u, %ok_v
  %res  = zext i1 %ok to i32
  ret i32 %res
eof:
  ret i32 0
}

define void @aaa_ctx_write_yuv_file(ptr %ctx, ptr %fp) {
entry:
  %w   = load i64, ptr %ctx, align 8
  %ph  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %h   = load i64, ptr %ph, align 8
  %ysz = mul i64 %w, %h
  %usz = udiv i64 %ysz, 4
  %py  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %yb  = load ptr, ptr %py, align 8
  %ub  = load ptr, ptr %pu, align 8
  %vb  = load ptr, ptr %pv, align 8
  %wy  = call i64 @fwrite(ptr %yb, i64 1, i64 %ysz, ptr %fp)
  %wu  = call i64 @fwrite(ptr %ub, i64 1, i64 %usz, ptr %fp)
  %wv  = call i64 @fwrite(ptr %vb, i64 1, i64 %usz, ptr %fp)
  ret void
}

define void @aaa_ctx_swap_ref(ptr %ctx) {
entry:
  %php  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %phn  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %hp   = load ptr, ptr %php, align 8
  %hn   = load ptr, ptr %phn, align 8
  store ptr %hn, ptr %php, align 8
  store ptr %hp, ptr %phn, align 8
  %phap = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %phan = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %hap  = load ptr, ptr %phap, align 8
  %han  = load ptr, ptr %phan, align 8
  store ptr %han, ptr %phap, align 8
  store ptr %hap, ptr %phan, align 8
  ret void
}

define float @aaa9_qp_to_qstep(i64 %qp) {
entry:
  %qpf = sitofp i64 %qp to float
  %qs0 = fmul float %qpf, 0.015625
  %lo  = fcmp olt float %qs0, 0.015625
  %qs1 = select i1 %lo, float 0.015625, float %qs0
  %hi  = fcmp ogt float %qs1, 8.0
  %qs  = select i1 %hi, float 8.0, float %qs1
  ret float %qs
}

; ---------------------------------------------------------------------------
; Core AAA9 Joint A/V Frame Encode (returns total frame bytes incl. 16B header)
; ---------------------------------------------------------------------------
define i64 @aaa_encode_frame(ptr %ctx, ptr %out_buf, i64 %out_cap, i64 %is_key64, float %qstep, float %aud_qstep, i64 %aud_frames) {
entry:
  %ppool = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  %plw   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 5
  %pnv   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %pfv   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %pqv   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pw    = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %gv    = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 26
  %ga    = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 27
  %pqs   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 29
  %pik   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %pool  = load ptr, ptr %ppool, align 8
  %lw    = load i64, ptr %plw, align 8
  %nv    = load i64, ptr %pnv, align 8
  %fv    = load ptr, ptr %pfv, align 8
  %qv    = load ptr, ptr %pqv, align 8
  %w     = load ptr, ptr %pw, align 8
  %ik    = trunc i64 %is_key64 to i32

  store float %qstep, ptr %pqs, align 4
  store i32 %ik, ptr %pik, align 4

  ; 1. Parallel Full-Frame Video Analysis Encoder E^V_theta
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_enc, ptr %ctx)
  call void @aaa9_pool_summary(ptr %fv, i64 %nv, ptr %gv)

  ; 2. Full-Frame Native-Rate Audio Analysis Encoder E^A_theta
  %has_aud = icmp sgt i64 %aud_frames, 0
  br i1 %has_aud, label %enc_aud_feat, label %zero_ga

enc_aud_feat:
  %ppcm = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %pfa  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %pch  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 4
  %pcm  = load ptr, ptr %ppcm, align 8
  %fa   = load ptr, ptr %pfa, align 8
  %ch   = load i64, ptr %pch, align 8
  call void @aaa9_audio_enc(ptr %pcm, ptr %w, ptr %fa, i64 %aud_frames, i64 %ch)
  %na_tok = udiv i64 %aud_frames, 8
  call void @aaa9_pool_summary(ptr %fa, i64 %na_tok, ptr %ga)
  br label %run_joint

zero_ga:
  call void @llvm.memset.p0.i64(ptr %ga, i8 0, i64 32, i1 false)
  br label %run_joint

run_joint:
  ; 3. Parallel Bidirectional Cross-Modal FiLM + Shared MLP + Recurrent GRU (Video)
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_gru_enc, ptr %ctx)
  br i1 %has_aud, label %run_aud_gru, label %rc_start

run_aud_gru:
  %pfa2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %phap = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %phan = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %pzp  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %pqa  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %fa2  = load ptr, ptr %pfa2, align 8
  %hap  = load ptr, ptr %phap, align 8
  %han  = load ptr, ptr %phan, align 8
  %zp   = load ptr, ptr %pzp, align 8
  %qa   = load ptr, ptr %pqa, align 8
  %nat2 = udiv i64 %aud_frames, 8
  call void @aaa9_joint_bottleneck_gru_enc(ptr %fa2, ptr %gv, ptr %hap, ptr %han, ptr %zp, ptr %qa, ptr %w, i64 0, i64 %nat2, float %aud_qstep, i64 %is_key64, i64 1)
  br label %rc_start

rc_start:
  ; 4. Neural-Entropy-Driven 32-bit Laplacian Range Coding (P_psi)
  %rc_st   = alloca [64 x i8], align 8
  %pay_ptr = getelementptr i8, ptr %out_buf, i64 16
  %v_data  = getelementptr i8, ptr %pay_ptr, i64 4
  %v_cap   = sub i64 %out_cap, 32
  %is_int  = xor i64 %is_key64, 1
  call void @rc_enc_init(ptr %rc_st, ptr %v_data, i64 %v_cap)
  call void @aaa9_rc_encode_latents(ptr %rc_st, ptr %qv, ptr %w, i64 %nv, i64 %lw, i64 %is_int)
  %v_bytes = call i64 @rc_enc_finish(ptr %rc_st)
  %vb32    = trunc i64 %v_bytes to i32
  store i32 %vb32, ptr %pay_ptr, align 1

  %off_after_v = add i64 4, %v_bytes
  br i1 %has_aud, label %rc_aud, label %finish_hdr

rc_aud:
  %pqa2      = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %qa2       = load ptr, ptr %pqa2, align 8
  %nat3      = udiv i64 %aud_frames, 8
  %a_len_ptr = getelementptr i8, ptr %pay_ptr, i64 %off_after_v
  %a_data    = getelementptr i8, ptr %a_len_ptr, i64 4
  %a_cap     = sub i64 %v_cap, %v_bytes
  call void @rc_enc_init(ptr %rc_st, ptr %a_data, i64 %a_cap)
  call void @aaa9_rc_encode_latents(ptr %rc_st, ptr %qa2, ptr %w, i64 %nat3, i64 1, i64 %is_int)
  %a_bytes   = call i64 @rc_enc_finish(ptr %rc_st)
  %ab32      = trunc i64 %a_bytes to i32
  store i32 %ab32, ptr %a_len_ptr, align 1
  %a_tot     = add i64 4, %a_bytes
  %pay_tot_a = add i64 %off_after_v, %a_tot
  br label %finish_hdr

finish_hdr:
  %pay_bytes = phi i64 [ %off_after_v, %rc_start ], [ %pay_tot_a, %rc_aud ]
  %cksum     = call i32 @aaa_checksum32(ptr %pay_ptr, i64 %pay_bytes)

  %ft8     = select i1 %has_aud, i8 1, i8 0
  %is_k1   = icmp ne i32 %ik, 0
  %ft_b    = select i1 %is_k1, i8 0, i8 1
  %q12f    = fmul float %qstep, 4096.0
  %q12i    = fptosi float %q12f to i32
  %q12c0   = icmp slt i32 %q12i, 1
  %q12c1   = select i1 %q12c0, i32 1, i32 %q12i
  %q12c2   = icmp sgt i32 %q12c1, 65535
  %q12v    = select i1 %q12c2, i32 65535, i32 %q12c1
  %q12_16  = trunc i32 %q12v to i16

  %aq12f   = fmul float %aud_qstep, 4096.0
  %aq12i   = fptosi float %aq12f to i32
  %aq12c0  = icmp slt i32 %aq12i, 1
  %aq12c1  = select i1 %aq12c0, i32 1, i32 %aq12i
  %aq12c2  = icmp sgt i32 %aq12c1, 65535
  %aq12v   = select i1 %aq12c2, i32 65535, i32 %aq12c1
  %aq12_16 = trunc i32 %aq12v to i16

  %af16 = trunc i64 %aud_frames to i16
  %pb32 = trunc i64 %pay_bytes to i32

  %fh1 = getelementptr %Aaa9FrameHdr, ptr %out_buf, i32 0, i32 1
  %fh2 = getelementptr %Aaa9FrameHdr, ptr %out_buf, i32 0, i32 2
  %fh3 = getelementptr %Aaa9FrameHdr, ptr %out_buf, i32 0, i32 3
  %fh4 = getelementptr %Aaa9FrameHdr, ptr %out_buf, i32 0, i32 4
  %fh5 = getelementptr %Aaa9FrameHdr, ptr %out_buf, i32 0, i32 5
  %fh6 = getelementptr %Aaa9FrameHdr, ptr %out_buf, i32 0, i32 6
  store i8  %ft_b,    ptr %out_buf, align 1
  store i8  %ft8,     ptr %fh1, align 1
  store i16 %q12_16,  ptr %fh2, align 1
  store i16 %aq12_16, ptr %fh3, align 1
  store i16 %af16,    ptr %fh4, align 1
  store i32 %cksum,   ptr %fh5, align 1
  store i32 %pb32,    ptr %fh6, align 1

  %tot = add i64 16, %pay_bytes
  ret i64 %tot
}

; ---------------------------------------------------------------------------
; Core AAA9 Joint A/V Frame Decode (returns 0 on ok, -1 on checksum/format error)
; ---------------------------------------------------------------------------
define i32 @aaa_decode_frame(ptr %ctx, ptr %frame_buf, i64 %frame_len, float %cpu_load) {
entry:
  %ok_len = icmp sge i64 %frame_len, 20
  br i1 %ok_len, label %parse_hdr, label %err

parse_hdr:
  %fh2    = getelementptr %Aaa9FrameHdr, ptr %frame_buf, i32 0, i32 2
  %fh3    = getelementptr %Aaa9FrameHdr, ptr %frame_buf, i32 0, i32 3
  %fh4    = getelementptr %Aaa9FrameHdr, ptr %frame_buf, i32 0, i32 4
  %fh5    = getelementptr %Aaa9FrameHdr, ptr %frame_buf, i32 0, i32 5
  %fh6    = getelementptr %Aaa9FrameHdr, ptr %frame_buf, i32 0, i32 6
  %ft_b   = load i8,  ptr %frame_buf, align 1
  %q12    = load i16, ptr %fh2, align 1
  %aq12   = load i16, ptr %fh3, align 1
  %af16   = load i16, ptr %fh4, align 1
  %ck_exp = load i32, ptr %fh5, align 1
  %pb32   = load i32, ptr %fh6, align 1
  %pb64   = zext i32 %pb32 to i64

  %pay_ptr = getelementptr i8, ptr %frame_buf, i64 16
  %ck_got  = call i32 @aaa_checksum32(ptr %pay_ptr, i64 %pb64)
  %ck_ok   = icmp eq i32 %ck_got, %ck_exp
  br i1 %ck_ok, label %decode_body, label %err

decode_body:
  %ppool = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  %plw   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 5
  %pnv   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %pqv   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pw    = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pqs   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 29
  %pik   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %paf   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 31
  %pool  = load ptr, ptr %ppool, align 8
  %lw    = load i64, ptr %plw, align 8
  %nv    = load i64, ptr %pnv, align 8
  %qv    = load ptr, ptr %pqv, align 8
  %w     = load ptr, ptr %pw, align 8

  %is_k   = icmp eq i8 %ft_b, 0
  %ik     = zext i1 %is_k to i32
  %ik64   = zext i1 %is_k to i64
  %is_int = xor i64 %ik64, 1
  %q12_u  = zext i16 %q12 to i32
  %q12_f  = sitofp i32 %q12_u to float
  %qstep  = fmul float %q12_f, 0.000244140625

  %aq12_u = zext i16 %aq12 to i32
  %aq12_f = sitofp i32 %aq12_u to float
  %aqstep = fmul float %aq12_f, 0.000244140625

  %af32 = zext i16 %af16 to i32
  %af64 = zext i16 %af16 to i64
  store float %qstep, ptr %pqs, align 4
  store i32 %ik,   ptr %pik, align 4
  store i32 %af32, ptr %paf, align 4

  ; 1. Neural-Entropy Range Decode video latents
  %rc_st  = alloca [64 x i8], align 8
  %vb32   = load i32, ptr %pay_ptr, align 1
  %vb64   = zext i32 %vb32 to i64
  %v_data = getelementptr i8, ptr %pay_ptr, i64 4
  call void @rc_dec_init(ptr %rc_st, ptr %v_data, i64 %vb64)
  call void @aaa9_rc_decode_latents(ptr %rc_st, ptr %qv, ptr %w, i64 %nv, i64 %lw, i64 %is_int)

  ; 2. Parallel GRU + Shared Decoder MLP + Full-Frame Nonlinear Video Synthesis
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_gru_dec, ptr %ctx)
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_dec, ptr %ctx)

  ; 3. Audio decode
  %has_a = icmp sgt i64 %af64, 0
  br i1 %has_a, label %dec_aud, label %nash_upd

dec_aud:
  %pqa   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %phap  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %phan  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %pfad  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %ppcm  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %pch   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 4
  %qa    = load ptr, ptr %pqa, align 8
  %hap   = load ptr, ptr %phap, align 8
  %han   = load ptr, ptr %phan, align 8
  %fad   = load ptr, ptr %pfad, align 8
  %pcm   = load ptr, ptr %ppcm, align 8
  %ch    = load i64, ptr %pch, align 8
  %nat   = udiv i64 %af64, 8
  %off_a = add i64 4, %vb64
  %a_len_ptr = getelementptr i8, ptr %pay_ptr, i64 %off_a
  %ab32  = load i32, ptr %a_len_ptr, align 1
  %ab64  = zext i32 %ab32 to i64
  %a_data = getelementptr i8, ptr %a_len_ptr, i64 4
  call void @rc_dec_init(ptr %rc_st, ptr %a_data, i64 %ab64)
  call void @aaa9_rc_decode_latents(ptr %rc_st, ptr %qa, ptr %w, i64 %nat, i64 1, i64 %is_int)
  call void @aaa9_joint_dec_gru_mlp(ptr %qa, ptr %hap, ptr %han, ptr %fad, ptr %w, i64 0, i64 %nat, float %aqstep, i64 %ik64)
  call void @aaa9_audio_dec(ptr %fad, ptr %w, ptr %pcm, i64 %af64, i64 %ch)
  br label %nash_upd

nash_upd:
  %ds = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 28
  %qp_approx = fmul float %qstep, 64.0
  store float %qp_approx, ptr %ds, align 4
  %ds2 = getelementptr float, ptr %ds, i64 2
  store float %cpu_load, ptr %ds2, align 4
  call void @aaa_nash_decoder_step(ptr %ds)
  ret i32 0

err:
  ret i32 -1
}

; ---------------------------------------------------------------------------
; File-Level Encode (Fixed QP) & CBR Encode (Rate-Controlled)
; ---------------------------------------------------------------------------
define i32 @aaa_encode_cbr_file(ptr %in_yuv, ptr %out_aaa, i64 %w, i64 %h, i64 %fps, i64 %kbps, i64 %threads, ptr %in_pcm, i64 %sr, i64 %ch, i64 %cbr_mode) {
entry:
  %fin = call ptr @fopen(ptr %in_yuv, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %open_out, label %fail
open_out:
  %fout = call ptr @fopen(ptr %out_aaa, ptr @.m_wb)
  %ok_out = icmp ne ptr %fout, null
  br i1 %ok_out, label %open_pcm, label %fail_in
open_pcm:
  %has_p = icmp ne ptr %in_pcm, null
  br i1 %has_p, label %do_open_p, label %no_p
do_open_p:
  %fpcm = call ptr @fopen(ptr %in_pcm, ptr @.m_rb)
  br label %setup
no_p:
  br label %setup
setup:
  %pcm_fp = phi ptr [ %fpcm, %do_open_p ], [ null, %no_p ]
  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %threads, i64 1)

  %hdr = alloca %Aaa9StreamHdr, align 4
  %h1  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 1
  %h2  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 2
  %h3  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 3
  %h4  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 4
  %h5  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 5
  %h6  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 6
  %h7  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 7
  %w32  = trunc i64 %w to i32
  %h32  = trunc i64 %h to i32
  %f32  = trunc i64 %fps to i32
  %sr32 = trunc i64 %sr to i32
  %ch32 = trunc i64 %ch to i32
  store i32 960577857, ptr %hdr, align 4
  store i32 9,     ptr %h1, align 4
  store i32 %w32,  ptr %h2, align 4
  store i32 %h32,  ptr %h3, align 4
  store i32 %f32,  ptr %h4, align 4
  store i32 %sr32, ptr %h5, align 4
  store i32 %ch32, ptr %h6, align 4
  store i32 0,     ptr %h7, align 4
  %wh = call i64 @fwrite(ptr %hdr, i64 1, i64 32, ptr %fout)
  %wt = call ptr @aaa_ctx_get_weights(ptr %ctx)
  %ww = call i64 @fwrite(ptr %wt, i64 4, i64 4096, ptr %fout)

  %out_cap = add i64 8388608, 0
  %out_buf = call ptr @calloc(i64 %out_cap, i64 1)

  %is_cbr   = icmp ne i64 %cbr_mode, 0
  %fixed_qs = call float @aaa9_qp_to_qstep(i64 %kbps)
  %kbps_d   = sitofp i64 %kbps to double
  %fps_d    = sitofp i64 %fps to double
  %tgt_b_raw = fmul double %kbps_d, 125.0
  %tgt_bpf  = fdiv double %tgt_b_raw, %fps_d
  ; Smart initial qstep scaled by pixels / target_kbps so 100k..10000k all converge from frame 0
  %px_i     = mul i64 %w, %h
  %px_d     = sitofp i64 %px_i to double
  %px_m     = fmul double %px_d, 0.00018 ; ~373 for 1080p, ~1493 for 4K
  %qs_raw_d = fdiv double %px_m, %kbps_d
  %qs_raw_f = fptrunc double %qs_raw_d to float
  %qs_lo    = fcmp olt float %qs_raw_f, 0.04
  %qs_c1    = select i1 %qs_lo, float 0.04, float %qs_raw_f
  %qs_hi    = fcmp ogt float %qs_c1, 4.0
  %cbr_qs0  = select i1 %qs_hi, float 4.0, float %qs_c1
  %init_qs  = select i1 %is_cbr, float %cbr_qs0, float %fixed_qs

  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  %aud_pf = udiv i64 %sr, %fps
  br label %frame_loop

frame_loop:
  %fidx      = phi i64   [ 0, %setup ], [ %fidx_n, %frame_next ]
  %tot_bytes = phi i64   [ 16416, %setup ], [ %tot_b_n, %frame_next ]
  %qstep_cur = phi float [ %init_qs, %setup ], [ %qstep_n, %frame_next ]
  %got_y     = call i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %fin)
  %has_f     = icmp ne i32 %got_y, 0
  br i1 %has_f, label %read_aud, label %loop_done

read_aud:
  %has_pfp = icmp ne ptr %pcm_fp, null
  br i1 %has_pfp, label %do_rd_aud, label %no_aud_f
do_rd_aud:
  %pcm_b  = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %samps  = mul i64 %aud_pf, %ch
  %nrd    = call i64 @fread(ptr %pcm_b, i64 2, i64 %samps, ptr %pcm_fp)
  %af_got = udiv i64 %nrd, %ch
  br label %do_enc_f
no_aud_f:
  br label %do_enc_f

do_enc_f:
  %af_cur = phi i64 [ %af_got, %do_rd_aud ], [ 0, %no_aud_f ]
  %m60    = urem i64 %fidx, 60
  %is_k   = icmp eq i64 %m60, 0
  %ik64   = zext i1 %is_k to i64
  %aq_cur = fmul float %qstep_cur, 0.35
  %fbytes = call i64 @aaa_encode_frame(ptr %ctx, ptr %out_buf, i64 %out_cap, i64 %ik64, float %qstep_cur, float %aq_cur, i64 %af_cur)
  %wf     = call i64 @fwrite(ptr %out_buf, i64 1, i64 %fbytes, ptr %fout)
  call void @aaa_ctx_swap_ref(ptr %ctx)
  br i1 %is_cbr, label %upd_cbr, label %keep_qs

upd_cbr:
  %fb_d  = sitofp i64 %fbytes to double
  %rat0  = fdiv double %fb_d, %tgt_bpf
  %r_lo  = fcmp olt double %rat0, 0.70
  %rat1  = select i1 %r_lo, double 0.70, double %rat0
  %r_hi  = fcmp ogt double %rat1, 1.45
  %rat2  = select i1 %r_hi, double 1.45, double %rat1
  %diff  = fsub double %rat2, 1.0
  %step  = fmul double %diff, 0.35
  %mul_d = fadd double 1.0, %step
  %mul_f = fptrunc double %mul_d to float
  %qn0   = fmul float %qstep_cur, %mul_f
  %ql    = fcmp olt float %qn0, 0.02
  %qn1   = select i1 %ql, float 0.02, float %qn0
  %qh    = fcmp ogt float %qn1, 12.0
  %qn2   = select i1 %qh, float 12.0, float %qn1
  br label %frame_next

keep_qs:
  br label %frame_next

frame_next:
  %qstep_n = phi float [ %qn2, %upd_cbr ], [ %qstep_cur, %keep_qs ]
  %fidx_n  = add i64 %fidx, 1
  %tot_b_n = add i64 %tot_bytes, %fbytes
  br label %frame_loop

loop_done:
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  %sk = call i32 @fseek(ptr %fout, i64 28, i32 0)
  %nf32 = trunc i64 %fidx to i32
  %nf_ptr = alloca i32, align 4
  store i32 %nf32, ptr %nf_ptr, align 4
  %wn = call i64 @fwrite(ptr %nf_ptr, i64 4, i64 1, ptr %fout)

  %dt0   = fsub double %t1, %t0
  %dt_ok = fcmp ogt double %dt0, 1.0e-6
  %dt    = select i1 %dt_ok, double %dt0, double 1.0e-6
  %dc    = fsub double %c1, %c0
  %cores = call i64 @aaa_hw_cores()
  %cf    = sitofp i64 %cores to double
  %den   = fmul double %dt, %cf
  %ld0   = fdiv double %dc, %den
  %ldp   = fmul double %ld0, 100.0
  %nff   = sitofp i64 %fidx to double
  %fps_m = fdiv double %nff, %dt
  %dur   = fdiv double %nff, %fps_d
  %du_ok = fcmp ogt double %dur, 1.0e-6
  %dur_s = select i1 %du_ok, double %dur, double 1.0e-6
  %tbf   = sitofp i64 %tot_bytes to double
  %bits  = fmul double %tbf, 8.0
  %bps   = fdiv double %bits, %dur_s
  %kbps_m = fdiv double %bps, 1000.0
  %pr = call i32 (ptr, ...) @printf(ptr @.fmt_enc, i64 %fidx, i64 %w, i64 %h, double %kbps_m, double %fps_m, double %ldp, ptr %out_aaa)

  call void @free(ptr %out_buf)
  call void @aaa_ctx_destroy(ptr %ctx)
  %c_in = call i32 @fclose(ptr %fin)
  %c_ou = call i32 @fclose(ptr %fout)
  %hp2  = icmp ne ptr %pcm_fp, null
  br i1 %hp2, label %cl_p, label %ret0
cl_p:
  %c_p = call i32 @fclose(ptr %pcm_fp)
  br label %ret0
ret0:
  ret i32 0

fail_in:
  %ci = call i32 @fclose(ptr %fin)
  br label %fail
fail:
  %pe = call i32 (ptr, ...) @printf(ptr @.fmt_err)
  ret i32 1
}

define i32 @aaa_encode_file(ptr %in_yuv, ptr %out_aaa, i64 %w, i64 %h, i64 %fps, i64 %qp, i64 %threads, ptr %in_pcm, i64 %sr, i64 %ch) {
entry:
  %r = call i32 @aaa_encode_cbr_file(ptr %in_yuv, ptr %out_aaa, i64 %w, i64 %h, i64 %fps, i64 %qp, i64 %threads, ptr %in_pcm, i64 %sr, i64 %ch, i64 0)
  ret i32 %r
}

; ---------------------------------------------------------------------------
; File-Level Decode
; ---------------------------------------------------------------------------
define i32 @aaa_decode_file(ptr %in_aaa, ptr %out_yuv, i64 %threads, ptr %out_pcm) {
entry:
  %fin = call ptr @fopen(ptr %in_aaa, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %rd_hdr, label %fail
rd_hdr:
  %hdr = alloca %Aaa9StreamHdr, align 4
  %nh  = call i64 @fread(ptr %hdr, i64 1, i64 32, ptr %fin)
  %h_ok = icmp eq i64 %nh, 32
  br i1 %h_ok, label %chk_magic, label %fail_in
chk_magic:
  %mag = load i32, ptr %hdr, align 4
  %m_ok = icmp eq i32 %mag, 960577857
  br i1 %m_ok, label %open_out, label %fail_in
open_out:
  %h2   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 2
  %h3   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 3
  %h4   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 4
  %h5   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 5
  %h6   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 6
  %w32  = load i32, ptr %h2, align 4
  %h32  = load i32, ptr %h3, align 4
  %f32  = load i32, ptr %h4, align 4
  %sr32 = load i32, ptr %h5, align 4
  %ch32 = load i32, ptr %h6, align 4
  %w64  = zext i32 %w32 to i64
  %h64  = zext i32 %h32 to i64
  %f64  = zext i32 %f32 to i64
  %sr64 = zext i32 %sr32 to i64
  %ch64 = zext i32 %ch32 to i64

  %fout = call ptr @fopen(ptr %out_yuv, ptr @.m_wb)
  %ok_out = icmp ne ptr %fout, null
  br i1 %ok_out, label %open_pcm, label %fail_in
open_pcm:
  %has_op = icmp ne ptr %out_pcm, null
  br i1 %has_op, label %do_op, label %no_op
do_op:
  %fpcm = call ptr @fopen(ptr %out_pcm, ptr @.m_wb)
  br label %setup
no_op:
  br label %setup
setup:
  %pcm_fp = phi ptr [ %fpcm, %do_op ], [ null, %no_op ]
  %ctx  = call ptr @aaa_ctx_create(i64 %w64, i64 %h64, i64 %f64, i64 %sr64, i64 %ch64, i64 %threads, i64 0)
  %wt   = call ptr @aaa_ctx_get_weights(ptr %ctx)
  %rw   = call i64 @fread(ptr %wt, i64 4, i64 4096, ptr %fin)
  %fbuf = call ptr @calloc(i64 8388608, i64 1)

  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %dec_loop

dec_loop:
  %fidx  = phi i64 [ 0, %setup ], [ %fidx_n, %dec_next ]
  %rh    = call i64 @fread(ptr %fbuf, i64 1, i64 16, ptr %fin)
  %got_h = icmp eq i64 %rh, 16
  br i1 %got_h, label %rd_pay, label %dec_done

rd_pay:
  %fh6   = getelementptr %Aaa9FrameHdr, ptr %fbuf, i32 0, i32 6
  %pb32  = load i32, ptr %fh6, align 1
  %pb64  = zext i32 %pb32 to i64
  %pay_p = getelementptr i8, ptr %fbuf, i64 16
  %rp    = call i64 @fread(ptr %pay_p, i64 1, i64 %pb64, ptr %fin)
  %got_p = icmp eq i64 %rp, %pb64
  br i1 %got_p, label %do_dec, label %dec_done

do_dec:
  %flen = add i64 16, %pb64
  %rc   = call i32 @aaa_decode_frame(ptr %ctx, ptr %fbuf, i64 %flen, float 0.2)
  %ok_d = icmp eq i32 %rc, 0
  br i1 %ok_d, label %write_out, label %dec_done

write_out:
  call void @aaa_ctx_write_yuv_file(ptr %ctx, ptr %fout)
  %af32   = call i32 @aaa_ctx_get_last_aud_frames(ptr %ctx)
  %af64   = zext i32 %af32 to i64
  %wr_p   = icmp ne ptr %pcm_fp, null
  %has_af = icmp sgt i64 %af64, 0
  %do_wp  = and i1 %wr_p, %has_af
  br i1 %do_wp, label %write_pcm, label %dec_next

write_pcm:
  %pcm_b = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %ns    = mul i64 %af64, %ch64
  %wp    = call i64 @fwrite(ptr %pcm_b, i64 2, i64 %ns, ptr %pcm_fp)
  br label %dec_next

dec_next:
  call void @aaa_ctx_swap_ref(ptr %ctx)
  %fidx_n = add i64 %fidx, 1
  br label %dec_loop

dec_done:
  %t1    = call double @aaa_now_sec()
  %c1    = call double @aaa_cpu_sec()
  %dt0   = fsub double %t1, %t0
  %dt_ok = fcmp ogt double %dt0, 1.0e-6
  %dt    = select i1 %dt_ok, double %dt0, double 1.0e-6
  %dc    = fsub double %c1, %c0
  %cores = call i64 @aaa_hw_cores()
  %cf    = sitofp i64 %cores to double
  %den   = fmul double %dt, %cf
  %ld0   = fdiv double %dc, %den
  %ldp   = fmul double %ld0, 100.0
  %nff   = sitofp i64 %fidx to double
  %fps_m = fdiv double %nff, %dt
  %pr = call i32 (ptr, ...) @printf(ptr @.fmt_dec, i64 %fidx, i64 %w64, i64 %h64, double %fps_m, double %ldp, ptr %out_yuv)

  call void @free(ptr %fbuf)
  call void @aaa_ctx_destroy(ptr %ctx)
  %c1f = call i32 @fclose(ptr %fin)
  %c2f = call i32 @fclose(ptr %fout)
  %hp2 = icmp ne ptr %pcm_fp, null
  br i1 %hp2, label %clp, label %ret0
clp:
  %c3f = call i32 @fclose(ptr %pcm_fp)
  br label %ret0
ret0:
  ret i32 0

fail_in:
  %ci = call i32 @fclose(ptr %fin)
  br label %fail
fail:
  %pe = call i32 (ptr, ...) @printf(ptr @.fmt_err)
  ret i32 1
}

; ---------------------------------------------------------------------------
; In-Memory Throughput & CPU-Load Benchmark
; ---------------------------------------------------------------------------
define i32 @aaa_bench_file(ptr %in_yuv, i64 %w, i64 %h, i64 %frames, i64 %qp, i64 %threads) {
entry:
  %fin = call ptr @fopen(ptr %in_yuv, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %setup, label %fail
setup:
  %ctx  = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 30, i64 0, i64 0, i64 %threads, i64 1)
  %got  = call i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %fin)
  %cf   = call i32 @fclose(ptr %fin)
  %fbuf = call ptr @calloc(i64 8388608, i64 1)
  %qs   = call float @aaa9_qp_to_qstep(i64 %qp)

  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %enc_lp

enc_lp:
  %ei   = phi i64 [ 0, %setup ], [ %ei_n, %enc_lp ]
  %eb   = phi i64 [ 0, %setup ], [ %eb_n, %enc_lp ]
  %m60  = urem i64 %ei, 60
  %ik   = icmp eq i64 %m60, 0
  %ik64 = zext i1 %ik to i64
  %nb   = call i64 @aaa_encode_frame(ptr %ctx, ptr %fbuf, i64 8388608, i64 %ik64, float %qs, float %qs, i64 0)
  call void @aaa_ctx_swap_ref(ptr %ctx)
  %eb_n = add i64 %eb, %nb
  %ei_n = add i64 %ei, 1
  %ed   = icmp eq i64 %ei_n, %frames
  br i1 %ed, label %mid, label %enc_lp

mid:
  %t1 = call double @aaa_now_sec()
  br label %dec_lp

dec_lp:
  %di   = phi i64 [ 0, %mid ], [ %di_n, %dec_lp ]
  %rc   = call i32 @aaa_decode_frame(ptr %ctx, ptr %fbuf, i64 %nb, float 0.2)
  call void @aaa_ctx_swap_ref(ptr %ctx)
  %di_n = add i64 %di, 1
  %dd   = icmp eq i64 %di_n, %frames
  br i1 %dd, label %done, label %dec_lp

done:
  %t2    = call double @aaa_now_sec()
  %c2    = call double @aaa_cpu_sec()
  %dte0  = fsub double %t1, %t0
  %dte_ok = fcmp ogt double %dte0, 1.0e-6
  %dte   = select i1 %dte_ok, double %dte0, double 1.0e-6
  %dtd0  = fsub double %t2, %t1
  %dtd_ok = fcmp ogt double %dtd0, 1.0e-6
  %dtd   = select i1 %dtd_ok, double %dtd0, double 1.0e-6
  %dtt0  = fsub double %t2, %t0
  %dtt_ok = fcmp ogt double %dtt0, 1.0e-6
  %dtt   = select i1 %dtt_ok, double %dtt0, double 1.0e-6
  %dc    = fsub double %c2, %c0
  %cores = call i64 @aaa_hw_cores()
  %cf_d  = sitofp i64 %cores to double
  %den   = fmul double %dtt, %cf_d
  %ld0   = fdiv double %dc, %den
  %ldp   = fmul double %ld0, 100.0
  %ff    = sitofp i64 %frames to double
  %efps  = fdiv double %ff, %dte
  %dfps  = fdiv double %ff, %dtd
  %ebf   = sitofp i64 %eb_n to double
  %bits  = fmul double %ebf, 8.0
  %dur   = fdiv double %ff, 30.0
  %bps   = fdiv double %bits, %dur
  %kbps  = fdiv double %bps, 1000.0
  %pnt   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 8
  %nt    = load i64, ptr %pnt, align 8
  %pr = call i32 (ptr, ...) @printf(ptr @.fmt_bch, i64 %w, i64 %h, i64 %nt, double %efps, double %dfps, double %kbps, double %ldp)
  call void @free(ptr %fbuf)
  call void @aaa_ctx_destroy(ptr %ctx)
  ret i32 0

fail:
  %pe = call i32 (ptr, ...) @printf(ptr @.fmt_err)
  ret i32 1
}

; ---------------------------------------------------------------------------
; End-to-End Neural Autoencoder Training (Backprop + STE + Adam + Entropy NLL)
; ---------------------------------------------------------------------------
define i32 @aaa_train_file(ptr %in_yuv, i64 %w, i64 %h, i64 %steps, ptr %out_wpath, ptr %in_pcm, i64 %sr, i64 %ch) {
entry:
  %fin = call ptr @fopen(ptr %in_yuv, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %setup, label %fail
setup:
  %ctx  = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 30, i64 %sr, i64 %ch, i64 1, i64 1)
  %wt   = call ptr @aaa_ctx_get_weights(ptr %ctx)
  %grad = call ptr @calloc(i64 4096, i64 4)
  %am   = call ptr @calloc(i64 4096, i64 4)
  %av   = call ptr @calloc(i64 4096, i64 4)
  %has_p = icmp ne ptr %in_pcm, null
  br i1 %has_p, label %open_p, label %no_p
open_p:
  %fp = call ptr @fopen(ptr %in_pcm, ptr @.m_rb)
  br label %t_start
no_p:
  br label %t_start

t_start:
  %pcm_fp = phi ptr [ %fp, %open_p ], [ null, %no_p ]
  %aud_pf = udiv i64 %sr, 30
  %t0  = call double @aaa_now_sec()
  %plw = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 5
  %plh = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %pnv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %py  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %pfv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %php = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %phn = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %pzp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %pqv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %ga  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 27
  %lw  = load i64, ptr %plw, align 8
  %lh  = load i64, ptr %plh, align 8
  %nv  = load i64, ptr %pnv, align 8
  %y_b = load ptr, ptr %py, align 8
  %u_b = load ptr, ptr %pu, align 8
  %v_b = load ptr, ptr %pv, align 8
  %fv  = load ptr, ptr %pfv, align 8
  %hp  = load ptr, ptr %php, align 8
  %hn  = load ptr, ptr %phn, align 8
  %zp  = load ptr, ptr %pzp, align 8
  %qv  = load ptr, ptr %pqv, align 8
  br label %train_lp

train_lp:
  %st  = phi i64 [ 1, %t_start ], [ %st_n, %train_next ]
  %got = call i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %fin)
  %eof = icmp eq i32 %got, 0
  br i1 %eof, label %rewind_y, label %do_step
rewind_y:
  %sy = call i32 @fseek(ptr %fin, i64 0, i32 0)
  %g2 = call i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %fin)
  br label %do_step

do_step:
  %vl = call float @aaa9_train_step_video(ptr %y_b, ptr %u_b, ptr %v_b, ptr %wt, ptr %grad, i64 %w, i64 %h, float 0.15, float 0.001, i64 4)
  call void @aaa9_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.004, i64 %st)

  %hp_ok = icmp ne ptr %pcm_fp, null
  br i1 %hp_ok, label %step_aud, label %no_aud_st
step_aud:
  %pcm_b = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %ns    = mul i64 %aud_pf, %ch
  %nrd   = call i64 @fread(ptr %pcm_b, i64 2, i64 %ns, ptr %pcm_fp)
  %aeof  = icmp eq i64 %nrd, 0
  br i1 %aeof, label %rw_a, label %run_abp
rw_a:
  %sa   = call i32 @fseek(ptr %pcm_fp, i64 0, i32 0)
  %nrd2 = call i64 @fread(ptr %pcm_b, i64 2, i64 %ns, ptr %pcm_fp)
  br label %run_abp
run_abp:
  %al_v = call float @aaa9_train_step_audio(ptr %pcm_b, ptr %wt, ptr %grad, i64 %aud_pf, i64 %ch, float 0.08, float 0.0005)
  call void @aaa9_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.004, i64 %st)
  br label %step_ent
no_aud_st:
  br label %step_ent

step_ent:
  %al_cur = phi float [ %al_v, %run_abp ], [ 0.0, %no_aud_st ]
  %m5   = urem i64 %st, 5
  %do_e = icmp eq i64 %m5, 0
  br i1 %do_e, label %run_ent, label %skip_ent
run_ent:
  call void @aaa9_video_enc_strip(ptr %y_b, ptr %u_b, ptr %v_b, ptr %wt, ptr %fv, i64 %w, i64 %h, i64 0, i64 %lh)
  call void @aaa9_joint_bottleneck_gru_enc(ptr %fv, ptr %ga, ptr %hp, ptr %hn, ptr %zp, ptr %qv, ptr %wt, i64 0, i64 %nv, float 0.15, i64 1, i64 0)
  %en_v = call float @aaa9_train_step_entropy(ptr %qv, ptr %wt, ptr %grad, i64 %nv, i64 %lw, i32 0)
  call void @aaa9_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.01, i64 %st)
  %tn  = call double @aaa_now_sec()
  %dt  = fsub double %tn, %t0
  %vld = fpext float %vl to double
  %ald = fpext float %al_cur to double
  %end = fpext float %en_v to double
  %pr  = call i32 (ptr, ...) @printf(ptr @.fmt_trn, i64 %st, i64 %steps, double %vld, double %ald, double %end, double %dt)
  br label %train_next
skip_ent:
  br label %train_next

train_next:
  %st_n = add i64 %st, 1
  %done = icmp eq i64 %st, %steps
  br i1 %done, label %save_w, label %train_lp

save_w:
  %fw   = call ptr @fopen(ptr %out_wpath, ptr @.m_wb)
  %ok_w = icmp ne ptr %fw, null
  br i1 %ok_w, label %do_save, label %cleanup
do_save:
  %nw = call i64 @fwrite(ptr %wt, i64 4, i64 4096, ptr %fw)
  %cw = call i32 @fclose(ptr %fw)
  %pd = call i32 (ptr, ...) @printf(ptr @.fmt_trd, ptr %out_wpath)
  br label %cleanup

cleanup:
  call void @free(ptr %grad)
  call void @free(ptr %am)
  call void @free(ptr %av)
  call void @aaa_ctx_destroy(ptr %ctx)
  %ci  = call i32 @fclose(ptr %fin)
  %hp2 = icmp ne ptr %pcm_fp, null
  br i1 %hp2, label %clp, label %ret0
clp:
  %cp = call i32 @fclose(ptr %pcm_fp)
  br label %ret0
ret0:
  ret i32 0

fail:
  %pe = call i32 (ptr, ...) @printf(ptr @.fmt_err)
  ret i32 1
}
