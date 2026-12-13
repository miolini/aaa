; Adaptive Audio-visual Autoencoder (AAA12) — Multi-Scale Hierarchical Joint A/V Neural Codec
; Pure LLVM IR orchestrating MLIR 3-scale video + 2-scale audio neural kernels,
; Bidirectional Cross-Modal FiLM, Residual GRU with a learned output projection, 3-output Neural Entropy P_psi, and thread pool.

declare ptr    @fopen(ptr, ptr)
declare i64    @fread(ptr, i64, i64, ptr)
declare i64    @fwrite(ptr, i64, i64, ptr)
declare i32    @ferror(ptr)
declare i32    @fflush(ptr)
declare i32    @fclose(ptr)
declare i32    @fseek(ptr, i64, i32)
declare i32    @printf(ptr, ...)
declare ptr    @calloc(i64, i64)
declare void   @free(ptr)
declare void   @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void   @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

declare ptr    @aaa_tp_create(i64)
declare void   @aaa_tp_destroy(ptr)
declare void   @aaa_tp_run(ptr, ptr, ptr)
declare double @aaa_now_sec()
declare double @aaa_cpu_sec()
declare i64    @aaa_hw_cores()
declare i64    @aaa_default_threads()

; MLIR AAA12 Hierarchical Neural Autoencoder Kernels (neural_av_ae.mlir)
declare void @aaa_cross_commit(ptr, ptr)
declare void @aaa_joint_kan(ptr, ptr, ptr, i64, i64)
declare void @aaa_joint_decode(ptr, ptr, ptr)
declare void @aaa_joint_shift(ptr, ptr, ptr, i64, i64, i64, float)
declare void @aaa_joint_encode(ptr, ptr, ptr, ptr, ptr)
declare void @aaa_synthesis_history(ptr, ptr, i64, i64, float)
declare void @aaa10_video_step(ptr, ptr, ptr, ptr, float)
declare void @aaa10_video_gradient(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, ptr, float)
declare void @aaa10_finish_synthesis(ptr, float)
declare void @aaa10_init_kan(ptr)
declare void @aaa10_init_synthesis(ptr, float)
declare void @aaa10_align_luma(ptr)
declare void @aaa10_fit_plane(ptr, ptr, ptr, i64, i64, i64)
declare void @aaa10_center_latent(ptr, ptr)
declare void @aaa10_condition_predictor(ptr, i64)
declare void @aaa10_init_weights(ptr)
declare void @aaa10_video_enc_strip(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_pool_summary(ptr, i64, i64, ptr)
declare void @aaa10_gru_enc_s2(ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void @aaa10_gru_dec_s2(ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void @aaa10_rec_quant_enc(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, float, i64)
declare void @aaa10_rec_quant_dec(ptr, ptr, ptr, ptr, i64, i64, i64, i64, float, i64)
declare void @aaa10_video_dec_strip(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_audio_enc(ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @aaa10_fit_audio(ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @aaa10_audio_dec(ptr, ptr, ptr, ptr, i64, i64)
declare i32  @aaa10_stn_estimate_flow(ptr, ptr, i64, i64, ptr)
declare void @aaa10_stn_warp_scale(ptr, ptr, i64, i64, i64, float, float)

; MLIR AAA12 Complete Backprop, GRU projection training, FiLM, Entropy NLL & Nash (nash_adapt.mlir)
declare void @aaa10_pool_backward(ptr, ptr, ptr, ptr, i64)
@zero_cross = private constant [8 x float] zeroinitializer
declare float @aaa10_train_step_video(ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, float, float, float, float, i64, ptr)
declare float @aaa10_train_step_audio(ptr, ptr, ptr, ptr, i64, i64, float, float, float, ptr)
declare float @aaa10_train_step_gru_bptt(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare float @aaa10_train_step_entropy(ptr, ptr, ptr, i64, i64, i64, i64)
declare void  @aaa10_adam_step(ptr, ptr, ptr, ptr, float, i64)
declare void  @aaa_nash_decoder_step(ptr)

; Freestanding 3-Output Neural-Entropy Range Coder (bitstream.ll)
declare void @rc_enc_init(ptr, ptr, i64)
declare i64  @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa10_rc_encode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_reference(ptr, ptr, i64, i64, i32)
declare void @aaa10_rc_decode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare i32  @aaa_checksum32(ptr, i64)

; Stream Header (32 bytes, followed by 16384-byte w[4096])
; magic = 0x32314141 ("AA12" = 842088769), version = 12
%Aaa10StreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }
%Aaa10FrameHdr  = type { i8, i8, i16, i16, i16, i32, i32 }

%AaaCtx = type {
  i64, ; 0: width
  i64, ; 1: height
  i64, ; 2: fps
  i64, ; 3: aud_sr
  i64, ; 4: aud_ch
  i64, ; 5: w2 (width/8)
  i64, ; 6: h2 (height/8)
  i64, ; 7: n2 (w2*h2)
  i64, ; 8: n_threads
  ptr, ; 9: pool
  ptr, ; 10: y_buf
  ptr, ; 11: u_buf
  ptr, ; 12: v_buf
  ptr, ; 13: z2_enc (n2*6 f32)
  ptr, ; 14: z1_enc (n2*4*3 f32)
  ptr, ; 15: z0_enc (n2*16*2 f32)
  ptr, ; 16: z2_dec (n2*6 f32)
  ptr, ; 17: h2_prev (n2*6 f32)
  ptr, ; 18: h2_next (n2*6 f32)
  ptr, ; 19: z1_prev (n2*4*3 f32)
  ptr, ; 20: z1_next (n2*4*3 f32)
  ptr, ; 21: z0_prev (n2*16*2 f32)
  ptr, ; 22: z0_next (n2*16*2 f32)
  ptr, ; 23: q2 (n2*6 i16)
  ptr, ; 24: q1 (n2*4*3 i16)
  ptr, ; 25: q0 (n2*16*2 i16)
  ptr, ; 26: pcm_buf (4096*2 i16)
  ptr, ; 27: za2 (512*4 f32)
  ptr, ; 28: za0 (2048*2 f32)
  ptr, ; 29: za2_p (512*4 f32)
  ptr, ; 30: za2_n (512*4 f32)
  ptr, ; 31: za0_p (2048*2 f32)
  ptr, ; 32: za0_n (2048*2 f32)
  ptr, ; 33: qa2 (512*4 i16)
  ptr, ; 34: qa0 (2048*2 i16)
  ptr, ; 35: w (4096 f32)
  [8 x float],  ; 36: g_v
  [8 x float],  ; 37: g_a
  [16 x float], ; 38: dec_state
  float,        ; 39: cur_qstep
  i32,          ; 40: cur_is_key
  i32,          ; 41: last_aud_frames
  [10 x float], ; 42: accepted joint origin
  [910 x float], ; 43: committed shared KAN history and knots
  [910 x float], ; 44: candidate state, replaced on every retry
  i1             ; 45: pending joint update
}

@.m_rb = private unnamed_addr constant [3 x i8] c"rb\00"
@.m_wb = private unnamed_addr constant [3 x i8] c"wb\00"
@.wpath_def = private unnamed_addr constant [24 x i8] c"build/aaa10_weights.bin\00"

@.fmt_enc = private unnamed_addr constant [85 x i8] c"AAA12 encode: %lld frames (%lldx%lld) | %.2f kbps | %.2f FPS | CPU load=%.1f%% | %s\0A\00"
@.fmt_dec = private unnamed_addr constant [73 x i8] c"AAA12 decode: %lld frames (%lldx%lld) | %.2f FPS | CPU load=%.1f%% | %s\0A\00"
@.fmt_bch = private unnamed_addr constant [87 x i8] c"AAA12 bench (%lldx%lld, %lld thr): enc=%.2f FPS dec=%.2f FPS | %.2f kbps | CPU=%.1f%%\0A\00"
@.fmt_trn = private unnamed_addr constant [77 x i8] c"AAA12 train %lld/%lld: v_loss=%.5f a_loss=%.5f gru=%.5f e_nll=%.4f (%.2f s)\0A\00"
@.fmt_trd = private unnamed_addr constant [51 x i8] c"AAA12 train complete: saved 16384-byte weights %s\0A\00"
@.fmt_err = private unnamed_addr constant [35 x i8] c"AAA12 ERROR: file or stream error\0A\00"

; ---------------------------------------------------------------------------
; Parallel Thread Pool Workers
; ---------------------------------------------------------------------------
define private void @worker_vid_enc(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %pw   = load i64, ptr %ctx, align 8
  %p_h  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %ph   = load i64, ptr %p_h, align 8
  %p_h2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %h2   = load i64, ptr %p_h2, align 8
  %s0   = mul i64 %tid, %h2
  %lys  = udiv i64 %s0, %nt
  %t1   = add i64 %tid, 1
  %e0   = mul i64 %t1, %h2
  %lye  = udiv i64 %e0, %nt
  %has  = icmp ult i64 %lys, %lye
  br i1 %has, label %run, label %done
run:
  %py  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %pz2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %pz1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %pz0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %pw2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 35
  %y   = load ptr, ptr %py,  align 8
  %u   = load ptr, ptr %pu,  align 8
  %v   = load ptr, ptr %pv,  align 8
  %z2  = load ptr, ptr %pz2, align 8
  %z1  = load ptr, ptr %pz1, align 8
  %z0  = load ptr, ptr %pz0, align 8
  %w   = load ptr, ptr %pw2, align 8
  call void @aaa10_video_enc_strip(ptr %y, ptr %u, ptr %v, ptr %w, ptr %z2, ptr %z1, ptr %z0, i64 %pw, i64 %ph, i64 %lys, i64 %lye)
  br label %done
done:
  ret void
}

define private void @worker_vid_q_enc(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %pn2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %n2  = load i64, ptr %pn2, align 8
  %s0  = mul i64 %tid, %n2
  %ts  = udiv i64 %s0, %nt
  %t1  = add i64 %tid, 1
  %e0  = mul i64 %t1, %n2
  %te  = udiv i64 %e0, %nt
  %has = icmp ult i64 %ts, %te
  br i1 %has, label %run, label %done
run:
  %pz2  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %pz1  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %pz0  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %php2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %phn2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pz1p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %pz1n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %pz0p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %pz0n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %pq2  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %pq1  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %pq0  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pw   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 35
  %ga   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 37
  %pqs  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 39
  %pik  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 40
  %z2   = load ptr, ptr %pz2,  align 8
  %z1   = load ptr, ptr %pz1,  align 8
  %z0   = load ptr, ptr %pz0,  align 8
  %hp2  = load ptr, ptr %php2, align 8
  %hn2  = load ptr, ptr %phn2, align 8
  %z1p  = load ptr, ptr %pz1p, align 8
  %z1n  = load ptr, ptr %pz1n, align 8
  %z0p  = load ptr, ptr %pz0p, align 8
  %z0n  = load ptr, ptr %pz0n, align 8
  %q2   = load ptr, ptr %pq2,  align 8
  %q1   = load ptr, ptr %pq1,  align 8
  %q0   = load ptr, ptr %pq0,  align 8
  %w    = load ptr, ptr %pw,   align 8
  %qs2  = load float, ptr %pqs, align 4
  %ik32 = load i32, ptr %pik, align 4
  %ik64 = zext i32 %ik32 to i64
  %qs1  = fmul float %qs2, 2.2
  %qs0  = fmul float %qs2, 4.5
  %ts1  = shl i64 %ts, 2
  %te1  = shl i64 %te, 2
  %ts0  = shl i64 %ts, 4
  %te0  = shl i64 %te, 4
  call void @aaa10_gru_enc_s2(ptr %z2, ptr %ga, ptr %hp2, ptr %hn2, ptr %q2, ptr %w, i64 %ts, i64 %te, float %qs2, i64 %ik64)
  call void @aaa10_rec_quant_enc(ptr %z1, ptr %z1p, ptr %z1n, ptr %q1, ptr %w, i64 1492, i64 3, i64 %ts1, i64 %te1, float %qs1, i64 %ik64)
  call void @aaa10_rec_quant_enc(ptr %z0, ptr %z0p, ptr %z0n, ptr %q0, ptr %w, i64 1495, i64 2, i64 %ts0, i64 %te0, float %qs0, i64 %ik64)
  br label %done
done:
  ret void
}

define private void @worker_vid_q_dec(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %pn2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %n2  = load i64, ptr %pn2, align 8
  %s0  = mul i64 %tid, %n2
  %ts  = udiv i64 %s0, %nt
  %t1  = add i64 %tid, 1
  %e0  = mul i64 %t1, %n2
  %te  = udiv i64 %e0, %nt
  %has = icmp ult i64 %ts, %te
  br i1 %has, label %run, label %done
run:
  %pz2d = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %php2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %phn2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pz1p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %pz1n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %pz0p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %pz0n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %pq2  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %pq1  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %pq0  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pw   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 35
  %pqs  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 39
  %pik  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 40
  %z2d  = load ptr, ptr %pz2d, align 8
  %hp2  = load ptr, ptr %php2, align 8
  %hn2  = load ptr, ptr %phn2, align 8
  %z1p  = load ptr, ptr %pz1p, align 8
  %z1n  = load ptr, ptr %pz1n, align 8
  %z0p  = load ptr, ptr %pz0p, align 8
  %z0n  = load ptr, ptr %pz0n, align 8
  %q2   = load ptr, ptr %pq2,  align 8
  %q1   = load ptr, ptr %pq1,  align 8
  %q0   = load ptr, ptr %pq0,  align 8
  %w    = load ptr, ptr %pw,   align 8
  %qs2  = load float, ptr %pqs, align 4
  %ik32 = load i32, ptr %pik, align 4
  %ik64 = zext i32 %ik32 to i64
  %qs1  = fmul float %qs2, 2.2
  %qs0  = fmul float %qs2, 4.5
  %ts1  = shl i64 %ts, 2
  %te1  = shl i64 %te, 2
  %ts0  = shl i64 %ts, 4
  %te0  = shl i64 %te, 4
  call void @aaa10_gru_dec_s2(ptr %q2, ptr %hp2, ptr %hn2, ptr %z2d, ptr %w, i64 %ts, i64 %te, float %qs2, i64 %ik64)
  call void @aaa10_rec_quant_dec(ptr %q1, ptr %z1p, ptr %z1n, ptr %w, i64 1492, i64 3, i64 %ts1, i64 %te1, float %qs1, i64 %ik64)
  call void @aaa10_rec_quant_dec(ptr %q0, ptr %z0p, ptr %z0n, ptr %w, i64 1495, i64 2, i64 %ts0, i64 %te0, float %qs0, i64 %ik64)
  br label %done
done:
  ret void
}

define private void @worker_vid_dec(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %pw   = load i64, ptr %ctx, align 8
  %p_h  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %ph   = load i64, ptr %p_h, align 8
  %p_h2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %h2   = load i64, ptr %p_h2, align 8
  %s0   = mul i64 %tid, %h2
  %lys  = udiv i64 %s0, %nt
  %t1   = add i64 %tid, 1
  %e0   = mul i64 %t1, %h2
  %lye  = udiv i64 %e0, %nt
  %has  = icmp ult i64 %lys, %lye
  br i1 %has, label %run, label %done
run:
  %pz2d = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %pz1n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %pz0n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %pw2  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 35
  %py   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %z2d  = load ptr, ptr %pz2d, align 8
  %z1n  = load ptr, ptr %pz1n, align 8
  %z0n  = load ptr, ptr %pz0n, align 8
  %w    = load ptr, ptr %pw2,  align 8
  %y    = load ptr, ptr %py,   align 8
  %u    = load ptr, ptr %pu,   align 8
  %v    = load ptr, ptr %pv,   align 8
  call void @aaa10_video_dec_strip(ptr %z2d, ptr %z1n, ptr %z0n, ptr %w, ptr %y, ptr %u, ptr %v, i64 %pw, i64 %ph, i64 %lys, i64 %lye)
  br label %done
done:
  ret void
}

; ---------------------------------------------------------------------------
; Context Lifecycle & Accessors
; ---------------------------------------------------------------------------
define ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %threads, i64 %load_w) {
entry:
  %end_ctx = getelementptr %AaaCtx, ptr null, i64 1
  %ctx_bytes = ptrtoint ptr %end_ctx to i64
  %ctx = call ptr @calloc(i64 1, i64 %ctx_bytes)
  store i64 %w, ptr %ctx, align 8
  %p1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %p2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 4
  store i64 %h,   ptr %p1, align 8
  store i64 %fps, ptr %p2, align 8
  store i64 %sr,  ptr %p3, align 8
  store i64 %ch,  ptr %p4, align 8

  %w2 = udiv i64 %w, 8
  %h2 = udiv i64 %h, 8
  %n2 = mul i64 %w2, %h2
  %p5 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 5
  %p6 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %p7 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  store i64 %w2, ptr %p5, align 8
  store i64 %h2, ptr %p6, align 8
  store i64 %n2, ptr %p7, align 8

  %auto_t = icmp sle i64 %threads, 0
  %def_t  = call i64 @aaa_default_threads()
  %nt     = select i1 %auto_t, i64 %def_t, i64 %threads
  %p8 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 8
  %p9 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  store i64 %nt, ptr %p8, align 8
  %pool = call ptr @aaa_tp_create(i64 %nt)
  store ptr %pool, ptr %p9, align 8

  %ysz = mul i64 %w, %h
  %usz = add i64 %ysz, 0
  %yb = call ptr @calloc(i64 %ysz, i64 1)
  %ub = call ptr @calloc(i64 %usz, i64 1)
  %vb = call ptr @calloc(i64 %usz, i64 1)
  %p10 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %p12 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  store ptr %yb, ptr %p10, align 8
  store ptr %ub, ptr %p11, align 8
  store ptr %vb, ptr %p12, align 8

  %n2_6  = mul i64 %n2, 6
  %n1_3  = mul i64 %n2, 12 ; 4*3
  %n0_2  = mul i64 %n2, 32 ; 16*2
  %z2e = call ptr @calloc(i64 %n2_6, i64 4)
  %z1e = call ptr @calloc(i64 %n1_3, i64 4)
  %z0e = call ptr @calloc(i64 %n0_2, i64 4)
  %z2d = call ptr @calloc(i64 %n2_6, i64 4)
  %hp2 = call ptr @calloc(i64 %n2_6, i64 4)
  %hn2 = call ptr @calloc(i64 %n2_6, i64 4)
  %z1p = call ptr @calloc(i64 %n1_3, i64 4)
  %z1n = call ptr @calloc(i64 %n1_3, i64 4)
  %z0p = call ptr @calloc(i64 %n0_2, i64 4)
  %z0n = call ptr @calloc(i64 %n0_2, i64 4)
  %q2  = call ptr @calloc(i64 %n2_6, i64 2)
  %q1  = call ptr @calloc(i64 %n1_3, i64 2)
  %q0  = call ptr @calloc(i64 %n0_2, i64 2)

  %p13 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %p15 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  store ptr %z2e, ptr %p13, align 8
  store ptr %z1e, ptr %p14, align 8
  store ptr %z0e, ptr %p15, align 8
  store ptr %z2d, ptr %p16, align 8
  store ptr %hp2, ptr %p17, align 8
  store ptr %hn2, ptr %p18, align 8
  store ptr %z1p, ptr %p19, align 8
  store ptr %z1n, ptr %p20, align 8
  store ptr %z0p, ptr %p21, align 8
  store ptr %z0n, ptr %p22, align 8
  store ptr %q2,  ptr %p23, align 8
  store ptr %q1,  ptr %p24, align 8
  store ptr %q0,  ptr %p25, align 8

  %pcm  = call ptr @calloc(i64 8192, i64 2)
  %za2  = call ptr @calloc(i64 2048, i64 4)
  %za0  = call ptr @calloc(i64 4096, i64 4)
  %za2p = call ptr @calloc(i64 2048, i64 4)
  %za2n = call ptr @calloc(i64 2048, i64 4)
  %za0p = call ptr @calloc(i64 4096, i64 4)
  %za0n = call ptr @calloc(i64 4096, i64 4)
  %qa2  = call ptr @calloc(i64 2048, i64 2)
  %qa0  = call ptr @calloc(i64 4096, i64 2)
  %p26 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 27
  %p28 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 28
  %p29 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 29
  %p30 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %p31 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 33
  %p34 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 34
  store ptr %pcm,  ptr %p26, align 8
  store ptr %za2,  ptr %p27, align 8
  store ptr %za0,  ptr %p28, align 8
  store ptr %za2p, ptr %p29, align 8
  store ptr %za2n, ptr %p30, align 8
  store ptr %za0p, ptr %p31, align 8
  store ptr %za0n, ptr %p32, align 8
  store ptr %qa2,  ptr %p33, align 8
  store ptr %qa0,  ptr %p34, align 8

  %wt = call ptr @calloc(i64 4096, i64 4)
  %p35 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 35
  store ptr %wt, ptr %p35, align 8
  call void @aaa10_init_weights(ptr %wt)

  %do_lw = icmp ne i64 %load_w, 0
  br i1 %do_lw, label %try_lw, label %ret_ctx
try_lw:
  %fw = call ptr @fopen(ptr @.wpath_def, ptr @.m_rb)
  %hf = icmp ne ptr %fw, null
  br i1 %hf, label %rd_w, label %ret_ctx
rd_w:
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
  %pool = load ptr, ptr %pp9, align 8
  call void @aaa_tp_destroy(ptr %pool)
  br label %f_lp
f_lp:
  %idx = phi i64 [ 10, %free_all ], [ %idxn, %f_lp ]
  %base = ptrtoint ptr %ctx to i64
  %off  = mul i64 %idx, 8
  %addr = add i64 %base, %off
  %pptr = inttoptr i64 %addr to ptr
  %mem  = load ptr, ptr %pptr, align 8
  call void @free(ptr %mem)
  %idxn = add i64 %idx, 1
  %more = icmp sle i64 %idxn, 35
  br i1 %more, label %f_lp, label %f_ctx
f_ctx:
  call void @free(ptr %ctx)
  br label %done
done:
  ret void
}

define ptr @aaa_ctx_get_weights(ptr %ctx) {
entry:
  %pw = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 35
  %w  = load ptr, ptr %pw, align 8
  ret ptr %w
}

define ptr @aaa_ctx_get_pcm(ptr %ctx) {
entry:
  %pp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 26
  %p  = load ptr, ptr %pp, align 8
  ret ptr %p
}

define ptr @aaa_ctx_get_dec_state(ptr %ctx) {
entry:
  %p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 38
  ret ptr %p
}

define i32 @aaa_ctx_get_last_aud_frames(ptr %ctx) {
entry:
  %pn = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 41
  %n  = load i32, ptr %pn, align 4
  ret i32 %n
}

define i32 @aaa_ctx_read_gbr_file(ptr %ctx, ptr %fp) {
  %result = call i32 @read_rgb_status(ptr %ctx, ptr %fp)
  %frame = icmp eq i32 %result, 1
  %present = zext i1 %frame to i32
  ret i32 %present
}

; Preserve the boolean ABI for callers outside file encoding. Only
; the start of a new frame may have a clean end of input.
define internal i32 @read_rgb_status(ptr %ctx, ptr %fp) {
entry:
  %w   = load i64, ptr %ctx, align 8
  %ph  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %h   = load i64, ptr %ph, align 8
  %ysz = mul i64 %w, %h
  %usz = add i64 %ysz, 0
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
  %res  = select i1 %ok, i32 1, i32 -1
  ret i32 %res
eof:
  %at_start = icmp eq i64 %ny, 0
  %io = call i32 @ferror(ptr %fp)
  %clean = icmp eq i32 %io, 0
  %boundary = and i1 %at_start, %clean
  %status = select i1 %boundary, i32 0, i32 -1
  ret i32 %status
}

define void @aaa_ctx_write_gbr_file(ptr %ctx, ptr %fp) {
entry:
  %w   = load i64, ptr %ctx, align 8
  %ph  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %h   = load i64, ptr %ph, align 8
  %ysz = mul i64 %w, %h
  %usz = add i64 %ysz, 0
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

; Key frames start from an empty cross modal predictor on both peers.
define private void @cross_prepare(ptr %ctx, ptr %w, i1 %key, i1 %active) {
  %pending = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 45
  store i1 %active, ptr %pending
  br i1 %key, label %clear, label %done
clear:
  %first = getelementptr float, ptr %w, i64 3600
  call void @llvm.memset.p0.i64(ptr %first, i8 0, i64 960, i1 false)
  br label %done
done:
  ret void
}

define void @aaa_ctx_swap_ref(ptr %ctx) {
entry:
  %old_kan = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 43
  %new_kan = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 44
  %pending = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 45
  %active = load i1, ptr %pending
  br i1 %active, label %learn_cross, label %swap
learn_cross:
  %model = call ptr @aaa_ctx_get_weights(ptr %ctx)
  call void @aaa_cross_commit(ptr %new_kan, ptr %model)
  store i1 false, ptr %pending
  br label %swap
swap:
  call void @llvm.memcpy.p0.p0.i64(ptr %old_kan, ptr %new_kan, i64 3640, i1 false)
  %p17 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %a17 = load ptr, ptr %p17, align 8
  %a18 = load ptr, ptr %p18, align 8
  store ptr %a18, ptr %p17, align 8
  store ptr %a17, ptr %p18, align 8

  %p19 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %a19 = load ptr, ptr %p19, align 8
  %a20 = load ptr, ptr %p20, align 8
  store ptr %a20, ptr %p19, align 8
  store ptr %a19, ptr %p20, align 8

  %p21 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %a21 = load ptr, ptr %p21, align 8
  %a22 = load ptr, ptr %p22, align 8
  store ptr %a22, ptr %p21, align 8
  store ptr %a21, ptr %p22, align 8

  %p29 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 29
  %p30 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %a29 = load ptr, ptr %p29, align 8
  %a30 = load ptr, ptr %p30, align 8
  store ptr %a30, ptr %p29, align 8
  store ptr %a29, ptr %p30, align 8

  %p31 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 32
  %a31 = load ptr, ptr %p31, align 8
  %a32 = load ptr, ptr %p32, align 8
  store ptr %a32, ptr %p31, align 8
  store ptr %a31, ptr %p32, align 8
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
; Core AAA12 Joint 3-Scale Video + 2-Scale Audio Frame Encode
; ---------------------------------------------------------------------------
define i64 @aaa_encode_frame(ptr %ctx, ptr %out_buf, i64 %out_cap, i64 %is_key64, float %requested_q, i64 %valid_frames) {
entry:
  %round = add i64 %valid_frames, 7
  %q12f    = fmul float %requested_q, 4096.0
  %q12i    = fptosi float %q12f to i32
  %q12c0   = icmp slt i32 %q12i, 1
  %q12c1   = select i1 %q12c0, i32 1, i32 %q12i
  %q12c2   = icmp sgt i32 %q12c1, 65535
  %q12v    = select i1 %q12c2, i32 65535, i32 %q12c1
  %q12_16  = trunc i32 %q12v to i16

  ; Use the decoder's exact lattice in the recurrent feedback loop.
  %vq = uitofp i32 %q12v to float
  %qstep = fmul float %vq, 0.000244140625
  ; One transmitted step. Fixed layer normalization matches latent units.
  %aud_qstep = fmul float %qstep, 0.125
  %joint_q = alloca [10 x i16], align 8
  %origin = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 42
  %aud_frames = and i64 %round, -8
  %padding = sub i64 %aud_frames, %valid_frames
  %ppool = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  %pw2   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 5
  %pn2   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %pz2   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %pq2   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %pq1   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %pq0   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pw    = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 35
  %gv    = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 36
  %ga    = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 37
  %pqs   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 39
  %pik   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 40
  %pool  = load ptr, ptr %ppool, align 8
  %w2    = load i64, ptr %pw2,   align 8
  %n2    = load i64, ptr %pn2,   align 8
  %z2    = load ptr, ptr %pz2,   align 8
  %q2    = load ptr, ptr %pq2,   align 8
  %q1    = load ptr, ptr %pq1,   align 8
  %q0    = load ptr, ptr %pq0,   align 8
  %w     = load ptr, ptr %pw,    align 8
  %ik32  = trunc i64 %is_key64 to i32

  store float %qstep, ptr %pqs, align 4
  store i32 %ik32, ptr %pik, align 4

  ; 1. Parallel 3-Scale Video Encoder + global summary g_v[6]
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_enc, ptr %ctx)
  call void @aaa10_pool_summary(ptr %z2, i64 %n2, i64 6, ptr %gv)

  ; 2. 2-Scale Audio Encoder (conditioned on g_v via V->A FiLM) + global summary g_a[4]
  %has_aud = icmp sgt i64 %aud_frames, 0
  %reset_cross = icmp ne i64 %is_key64, 0
  call void @cross_prepare(ptr %ctx, ptr %w, i1 %reset_cross, i1 %has_aud)
  br i1 %has_aud, label %enc_aud, label %zero_ga

enc_aud:
  %ppcm = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 26
  %pza2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 27
  %pza0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 28
  %pch  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 4
  %pcm  = load ptr, ptr %ppcm, align 8
  %za2  = load ptr, ptr %pza2, align 8
  %za0  = load ptr, ptr %pza0, align 8
  %ch   = load i64, ptr %pch,  align 8
  call void @aaa10_audio_enc(ptr %pcm, ptr %gv, ptr %w, ptr %za2, ptr %za0, i64 %valid_frames, i64 %ch)
  %na2  = udiv i64 %aud_frames, 8
  %na0  = udiv i64 %aud_frames, 2
  call void @aaa10_pool_summary(ptr %za2, i64 %na2, i64 4, ptr %ga)
  call void @aaa_joint_encode(ptr %gv, ptr %ga, ptr %w, ptr %joint_q, ptr %origin)
  %prev_kan = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 43
  %next_kan = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 44
  call void @aaa_joint_kan(ptr %joint_q, ptr %prev_kan, ptr %next_kan, i64 %is_key64, i64 0)
  call void @aaa_joint_shift(ptr %za2, ptr %za2, ptr %origin, i64 %na2, i64 4, i64 6, float -1.0)
  call void @aaa_joint_shift(ptr %z2, ptr %z2, ptr %origin, i64 %n2, i64 6, i64 0, float -1.0)
  %pza2p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 29
  %pza2n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %pza0p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 31
  %pza0n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 32
  %pqa2  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 33
  %pqa0  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 34
  %za2p  = load ptr, ptr %pza2p, align 8
  %za2n  = load ptr, ptr %pza2n, align 8
  %za0p  = load ptr, ptr %pza0p, align 8
  %za0n  = load ptr, ptr %pza0n, align 8
  %qa2   = load ptr, ptr %pqa2,  align 8
  %qa0   = load ptr, ptr %pqa0,  align 8
  %aqs0  = fmul float %aud_qstep, 2.0
  call void @aaa10_rec_quant_enc(ptr %za2, ptr %za2p, ptr %za2n, ptr %qa2, ptr %w, i64 1492, i64 4, i64 0, i64 %na2, float %aud_qstep, i64 %is_key64)
  call void @aaa10_rec_quant_enc(ptr %za0, ptr %za0p, ptr %za0n, ptr %qa0, ptr %w, i64 1495, i64 2, i64 0, i64 %na0, float %aqs0, i64 %is_key64)
  br label %run_vq

zero_ga:
  call void @llvm.memset.p0.i64(ptr %ga, i8 0, i64 32, i1 false)
  br label %run_vq

run_vq:
  ; 2b. Continuous Full-Frame Neural STN Latent Flow Estimation & Warping on P-frames
  %fxy_buf = alloca [2 x float], align 8
  %ph2_s   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %h2_s    = load i64, ptr %ph2_s, align 8
  %w1 = shl i64 %w2, 1
  %w0 = shl i64 %w2, 2
  %h1_s = shl i64 %h2_s, 1
  %h0_s = shl i64 %h2_s, 2
  %n1 = shl i64 %n2, 2
  %n0 = shl i64 %n2, 4
  %is_p_f  = icmp eq i64 %is_key64, 0
  br i1 %is_p_f, label %stn_est, label %stn_skip

stn_est:
  %php2_s = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %hp2_s  = load ptr, ptr %php2_s, align 8
  %use_st = call i32 @aaa10_stn_estimate_flow(ptr %z2, ptr %hp2_s, i64 %w2, i64 %h2_s, ptr %fxy_buf)
  %do_st  = icmp ne i32 %use_st, 0
  br i1 %do_st, label %stn_warp, label %stn_skip

stn_warp:
  %pfx_e  = getelementptr [2 x float], ptr %fxy_buf, i32 0, i32 0
  %pfy_e  = getelementptr [2 x float], ptr %fxy_buf, i32 0, i32 1
  %fx_raw = load float, ptr %pfx_e, align 4
  %fy_raw = load float, ptr %pfy_e, align 4
  %fx_s64 = fmul float %fx_raw, 64.0
  %fy_s64 = fmul float %fy_raw, 64.0
  %fx_i32 = fptosi float %fx_s64 to i32
  %fy_i32 = fptosi float %fy_s64 to i32
  %fx_q6  = trunc i32 %fx_i32 to i16
  %fy_q6  = trunc i32 %fy_i32 to i16
  %fx_qi  = sext i16 %fx_q6 to i32
  %fy_qi  = sext i16 %fy_q6 to i32
  %fx_qf  = sitofp i32 %fx_qi to float
  %fy_qf  = sitofp i32 %fy_qi to float
  %fx_q   = fmul float %fx_qf, 0.015625
  %fy_q   = fmul float %fy_qf, 0.015625
  %fx1_q  = fmul float %fx_q, 2.0
  %fy1_q  = fmul float %fy_q, 2.0
  %fx0_q  = fmul float %fx_q, 4.0
  %fy0_q  = fmul float %fy_q, 4.0
  %phn2_s = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pz1p_s = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %pz1n_s = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %pz0p_s = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %pz0n_s = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %hn2_s  = load ptr, ptr %phn2_s, align 8
  %z1p_s  = load ptr, ptr %pz1p_s, align 8
  %z1n_s  = load ptr, ptr %pz1n_s, align 8
  %z0p_s  = load ptr, ptr %pz0p_s, align 8
  %z0n_s  = load ptr, ptr %pz0n_s, align 8
  call void @aaa10_stn_warp_scale(ptr %hp2_s, ptr %hn2_s, i64 %w2, i64 %h2_s, i64 6, float %fx_q, float %fy_q)
  %b2_w   = mul i64 %n2, 24
  call void @llvm.memcpy.p0.p0.i64(ptr %hp2_s, ptr %hn2_s, i64 %b2_w, i1 false)
  call void @aaa10_stn_warp_scale(ptr %z1p_s, ptr %z1n_s, i64 %w1, i64 %h1_s, i64 3, float %fx1_q, float %fy1_q)
  %b1_w   = mul i64 %n1, 12
  call void @llvm.memcpy.p0.p0.i64(ptr %z1p_s, ptr %z1n_s, i64 %b1_w, i1 false)
  call void @aaa10_stn_warp_scale(ptr %z0p_s, ptr %z0n_s, i64 %w0, i64 %h0_s, i64 2, float %fx0_q, float %fy0_q)
  %b0_w   = mul i64 %n0, 8
  call void @llvm.memcpy.p0.p0.i64(ptr %z0p_s, ptr %z0n_s, i64 %b0_w, i1 false)
  br label %stn_done

stn_skip:
  br label %stn_done

stn_done:
  %has_stn = phi i1  [ true, %stn_warp ],   [ false, %stn_skip ]
  %fx_fin  = phi i16 [ %fx_q6, %stn_warp ], [ 0, %stn_skip ]
  %fy_fin  = phi i16 [ %fy_q6, %stn_warp ], [ 0, %stn_skip ]

  ; 3. Parallel A->V FiLM + Residual GRU (S2) + Temporal Recurrence Quantize (S1, S0)
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_q_enc, ptr %ctx)

  ; 4. A single arithmetic state spans the common embedding and all residuals.
  %rc_st   = alloca [64 x i8], align 8
  %pay_ptr = getelementptr i8, ptr %out_buf, i64 16
  br i1 %has_stn, label %wr_stn, label %no_stn_hdr
wr_stn:
  store i16 %fx_fin, ptr %pay_ptr, align 1
  %fy_p = getelementptr i8, ptr %pay_ptr, i64 2
  store i16 %fy_fin, ptr %fy_p, align 1
  br label %enc_rc_v
no_stn_hdr:
  br label %enc_rc_v
enc_rc_v:
  %stn_off = select i1 %has_stn, i64 4, i64 0
  %v_lenp  = getelementptr i8, ptr %pay_ptr, i64 %stn_off
  %v_data  = getelementptr i8, ptr %v_lenp, i64 4
  %v_cap   = sub i64 %out_cap, 36
  %is_int  = xor i64 %is_key64, 1

  call void @rc_enc_init(ptr %rc_st, ptr %v_data, i64 %v_cap)
  br i1 %has_aud, label %joint_code, label %detail_code
joint_code:
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %joint_q, ptr %w, i64 1, i64 1, i64 10, i64 %is_int)
  br label %detail_code
detail_code:
  %ref_mode = icmp ne i64 %is_key64, 0
  br i1 %ref_mode, label %ref_code, label %prior_code
ref_code:
  call void @aaa10_reference(ptr %rc_st, ptr %q2, i64 %n2, i64 %w2, i32 0)
  br label %fine_code
prior_code:
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %q2, ptr %w, i64 %n2, i64 %w2, i64 6, i64 %is_int)
  br label %fine_code
fine_code:
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %q1, ptr %w, i64 %n1, i64 %w1, i64 3, i64 %is_int)
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %q0, ptr %w, i64 %n0, i64 %w0, i64 2, i64 %is_int)
  br i1 %has_aud, label %rc_aud, label %finish_hdr
rc_aud:
  %pqa2_2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 33
  %pqa0_2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 34
  %qa2_2  = load ptr, ptr %pqa2_2, align 8
  %qa0_2  = load ptr, ptr %pqa0_2, align 8
  %na2_2  = udiv i64 %aud_frames, 8
  %na0_2  = udiv i64 %aud_frames, 2
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %qa2_2, ptr %w, i64 %na2_2, i64 1, i64 4, i64 %is_int)
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %qa0_2, ptr %w, i64 %na0_2, i64 1, i64 2, i64 %is_int)
  br label %finish_hdr
finish_hdr:
  %joint_bytes = call i64 @rc_enc_finish(ptr %rc_st)
  %jb32 = trunc i64 %joint_bytes to i32
  store i32 %jb32, ptr %v_lenp, align 1
  %payload_size = add i64 %joint_bytes, 4
  %pay_bytes = add i64 %payload_size, %stn_off
  %cksum = call i32 @aaa_checksum32(ptr %pay_ptr, i64 %pay_bytes)

  %flags_a = select i1 %has_aud, i8 161, i8 0
  %flags_s = select i1 %has_stn, i8 2, i8 0
  %flags_as = or i8 %flags_a, %flags_s
  %pad8 = trunc i64 %padding to i8
  %pad_flags = shl i8 %pad8, 2
  %flags0 = or i8 %flags_as, %pad_flags
  %ref_flags = select i1 %ref_mode, i8 64, i8 0
  %flags = or i8 %flags0, %ref_flags
  %is_k1   = icmp ne i64 %is_key64, 0
  %ft_b    = select i1 %is_k1, i8 0, i8 1

  %af16 = trunc i64 %aud_frames to i16
  %pb32 = trunc i64 %pay_bytes to i32

  %fh1 = getelementptr %Aaa10FrameHdr, ptr %out_buf, i32 0, i32 1
  %fh2 = getelementptr %Aaa10FrameHdr, ptr %out_buf, i32 0, i32 2
  %fh3 = getelementptr %Aaa10FrameHdr, ptr %out_buf, i32 0, i32 3
  %fh4 = getelementptr %Aaa10FrameHdr, ptr %out_buf, i32 0, i32 4
  %fh5 = getelementptr %Aaa10FrameHdr, ptr %out_buf, i32 0, i32 5
  %fh6 = getelementptr %Aaa10FrameHdr, ptr %out_buf, i32 0, i32 6
  store i8  %ft_b,    ptr %out_buf, align 1
  store i8  %flags,   ptr %fh1, align 1
  store i16 %q12_16,  ptr %fh2, align 1
  store i16 0, ptr %fh3, align 1
  store i16 %af16,    ptr %fh4, align 1
  store i32 %cksum,   ptr %fh5, align 1
  store i32 %pb32,    ptr %fh6, align 1

  %tot = add i64 16, %pay_bytes
  ret i64 %tot
}

; ---------------------------------------------------------------------------
; Core AAA12 Joint 3-Scale Video + 2-Scale Audio Frame Decode
; ---------------------------------------------------------------------------
define i32 @aaa_decode_frame(ptr %ctx, ptr %frame_buf, i64 %frame_len, float %cpu_load) {
  %result = call i32 @decode_packet(ptr %ctx, ptr %frame_buf, i64 %frame_len, float %cpu_load, i1 false)
  ret i32 %result
}

define private i32 @decode_packet(ptr %ctx, ptr %frame_buf, i64 %frame_len, float %cpu_load, i1 %latent_only) {
entry:
  %ok_len = icmp sge i64 %frame_len, 20
  br i1 %ok_len, label %parse_hdr, label %err
parse_hdr:
  %fh1_d  = getelementptr %Aaa10FrameHdr, ptr %frame_buf, i32 0, i32 1
  %fh2    = getelementptr %Aaa10FrameHdr, ptr %frame_buf, i32 0, i32 2
  %fh3    = getelementptr %Aaa10FrameHdr, ptr %frame_buf, i32 0, i32 3
  %fh4    = getelementptr %Aaa10FrameHdr, ptr %frame_buf, i32 0, i32 4
  %fh5    = getelementptr %Aaa10FrameHdr, ptr %frame_buf, i32 0, i32 5
  %fh6    = getelementptr %Aaa10FrameHdr, ptr %frame_buf, i32 0, i32 6
  %ft_b   = load i8,  ptr %frame_buf, align 1
  %fl_b   = load i8,  ptr %fh1_d, align 1
  %q12    = load i16, ptr %fh2, align 1
  %aq12   = load i16, ptr %fh3, align 1
  %af16   = load i16, ptr %fh4, align 1
  %ck_exp = load i32, ptr %fh5, align 1
  %pb32   = load i32, ptr %fh6, align 1
  %pb64   = zext i32 %pb32 to i64
  %actual_len = add i64 %pb64, 16
  %length_ok = icmp eq i64 %actual_len, %frame_len
  br i1 %length_ok, label %checksum, label %err
checksum:

  %pay_ptr = getelementptr i8, ptr %frame_buf, i64 16
  %ck_got  = call i32 @aaa_checksum32(ptr %pay_ptr, i64 %pb64)
  %ck_ok   = icmp eq i32 %ck_got, %ck_exp
  %limit_ok = icmp ule i16 %af16, 4096
  %trim_bits = and i8 %fl_b, 28
  %no_trim = icmp eq i8 %trim_bits, 0
  %nonempty = icmp uge i16 %af16, 8
  %trim_ok = or i1 %no_trim, %nonempty
  %count_ok = and i1 %limit_ok, %trim_ok
  %valid_packet = and i1 %ck_ok, %count_ok
  br i1 %valid_packet, label %decode_body, label %err

decode_body:
  %ppool = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  %pw2   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 5
  %pn2   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %pq2   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %pq1   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %pq0   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pw    = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 35
  %pqs   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 39
  %pik   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 40
  %paf   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 41
  %pool  = load ptr, ptr %ppool, align 8
  %w2    = load i64, ptr %pw2,   align 8
  %n2    = load i64, ptr %pn2,   align 8
  %q2    = load ptr, ptr %pq2,   align 8
  %q1    = load ptr, ptr %pq1,   align 8
  %q0    = load ptr, ptr %pq0,   align 8
  %w     = load ptr, ptr %pw,    align 8

  %is_k   = icmp eq i8 %ft_b, 0
  %ik32   = zext i1 %is_k to i32
  %ik64   = zext i1 %is_k to i64
  %is_int = xor i64 %ik64, 1
  %q12_u  = zext i16 %q12 to i32
  %q12_f  = sitofp i32 %q12_u to float
  %qstep  = fmul float %q12_f, 0.000244140625
  %aq12_u = zext i16 %aq12 to i32
  %aq12_f = sitofp i32 %aq12_u to float
  %joint_flag = and i8 %fl_b, 32
  %joint = icmp ne i8 %joint_flag, 0
  call void @cross_prepare(ptr %ctx, ptr %w, i1 %is_k, i1 %joint)
  %joint_q = alloca [10 x i16], align 8
  %origin = alloca [10 x float], align 8
  %legacy_step = fmul float %aq12_f, 0.000244140625
  %shared_step = fmul float %qstep, 0.125
  %aqstep = select i1 %joint, float %shared_step, float %legacy_step
  ; AA12 flags 2..4 count replicated edge samples, excluded from output.
  %coded = zext i16 %af16 to i32
  %padbits = lshr i8 %fl_b, 2
  %pad3 = and i8 %padbits, 7
  %trim = zext i8 %pad3 to i32
  %af32 = sub i32 %coded, %trim
  %af64   = zext i16 %af16 to i64
  store float %qstep, ptr %pqs, align 4
  store i32 %ik32, ptr %pik, align 4
  store i32 %af32, ptr %paf, align 4

  %rc_st  = alloca [64 x i8], align 8
  %w1 = shl i64 %w2, 1
  %w0 = shl i64 %w2, 2
  %n1 = shl i64 %n2, 2
  %n0 = shl i64 %n2, 4
  %fl_s   = and i8 %fl_b, 2
  %has_st = icmp ne i8 %fl_s, 0
  br i1 %has_st, label %dec_stn, label %dec_v_rc

dec_stn:
  %ph2_d  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %h2_d   = load i64, ptr %ph2_d, align 8
  %h1_d   = shl i64 %h2_d, 1
  %h0_d   = shl i64 %h2_d, 2
  %fx_d16 = load i16, ptr %pay_ptr, align 1
  %fy_dp  = getelementptr i8, ptr %pay_ptr, i64 2
  %fy_d16 = load i16, ptr %fy_dp, align 1
  %fx_d32 = sext i16 %fx_d16 to i32
  %fy_d32 = sext i16 %fy_d16 to i32
  %fx_df  = sitofp i32 %fx_d32 to float
  %fy_df  = sitofp i32 %fy_d32 to float
  %fx_dq  = fmul float %fx_df, 0.015625
  %fy_dq  = fmul float %fy_df, 0.015625
  %fx1_dq = fmul float %fx_dq, 2.0
  %fy1_dq = fmul float %fy_dq, 2.0
  %fx0_dq = fmul float %fx_dq, 4.0
  %fy0_dq = fmul float %fy_dq, 4.0
  %php2_d = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %phn2_d = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pz1p_d = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %pz1n_d = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %pz0p_d = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %pz0n_d = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %hp2_d  = load ptr, ptr %php2_d, align 8
  %hn2_d  = load ptr, ptr %phn2_d, align 8
  %z1p_d  = load ptr, ptr %pz1p_d, align 8
  %z1n_d  = load ptr, ptr %pz1n_d, align 8
  %z0p_d  = load ptr, ptr %pz0p_d, align 8
  %z0n_d  = load ptr, ptr %pz0n_d, align 8
  call void @aaa10_stn_warp_scale(ptr %hp2_d, ptr %hn2_d, i64 %w2, i64 %h2_d, i64 6, float %fx_dq, float %fy_dq)
  %b2_dw  = mul i64 %n2, 24
  call void @llvm.memcpy.p0.p0.i64(ptr %hp2_d, ptr %hn2_d, i64 %b2_dw, i1 false)
  call void @aaa10_stn_warp_scale(ptr %z1p_d, ptr %z1n_d, i64 %w1, i64 %h1_d, i64 3, float %fx1_dq, float %fy1_dq)
  %b1_dw  = mul i64 %n1, 12
  call void @llvm.memcpy.p0.p0.i64(ptr %z1p_d, ptr %z1n_d, i64 %b1_dw, i1 false)
  call void @aaa10_stn_warp_scale(ptr %z0p_d, ptr %z0n_d, i64 %w0, i64 %h0_d, i64 2, float %fx0_dq, float %fy0_dq)
  %b0_dw  = mul i64 %n0, 8
  call void @llvm.memcpy.p0.p0.i64(ptr %z0p_d, ptr %z0n_d, i64 %b0_dw, i1 false)
  br label %dec_v_rc

dec_v_rc:
  %d_soff = select i1 %has_st, i64 4, i64 0
  %v_base = getelementptr i8, ptr %pay_ptr, i64 %d_soff
  %prefix = add i64 %d_soff, 4
  %header_ok = icmp uge i64 %pb64, %prefix
  br i1 %header_ok, label %read_size, label %err
read_size:
  %vb32   = load i32, ptr %v_base, align 1
  %vb64   = zext i32 %vb32 to i64
  %v_data = getelementptr i8, ptr %v_base, i64 4

  %room = sub i64 %pb64, %prefix
  %fits = icmp ule i64 %vb64, %room
  %exact = icmp eq i64 %vb64, %room
  %present = icmp ne i64 %af64, 0
  %reserved = icmp eq i16 %aq12, 0
  %aligned_count = and i16 %af16, 7
  %aligned_frames = icmp eq i16 %aligned_count, 0
  %canonical = and i1 %reserved, %aligned_frames
  %valid_size = and i1 %exact, %present
  %combined = and i1 %valid_size, %canonical
  %ok_size = select i1 %joint, i1 %combined, i1 %fits
  br i1 %ok_size, label %open_rc, label %err
open_rc:
  call void @rc_dec_init(ptr %rc_st, ptr %v_data, i64 %vb64)
  br i1 %joint, label %read_joint, label %read_details
read_joint:
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %joint_q, ptr %w, i64 1, i64 1, i64 10, i64 %is_int)
  %temporal = icmp slt i8 %fl_b, 0
  br i1 %temporal, label %restore_kan, label %origin_decode
restore_kan:
  %prev_kan = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 43
  %next_kan = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 44
  call void @aaa_joint_kan(ptr %joint_q, ptr %prev_kan, ptr %next_kan, i64 %ik64, i64 1)
  br label %origin_decode
origin_decode:
  call void @aaa_joint_decode(ptr %joint_q, ptr %w, ptr %origin)
  br label %read_details
read_details:
  %ref_flag = and i8 %fl_b, 64
  %ref_mode = icmp ne i8 %ref_flag, 0
  br i1 %ref_mode, label %ref_code, label %prior_code
ref_code:
  call void @aaa10_reference(ptr %rc_st, ptr %q2, i64 %n2, i64 %w2, i32 1)
  br label %fine_code
prior_code:
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q2, ptr %w, i64 %n2, i64 %w2, i64 6, i64 %is_int)
  br label %fine_code
fine_code:
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q1, ptr %w, i64 %n1, i64 %w1, i64 3, i64 %is_int)
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q0, ptr %w, i64 %n0, i64 %w0, i64 2, i64 %is_int)

  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_q_dec, ptr %ctx)
  br i1 %joint, label %restore_v, label %video_ready
restore_v:
  %decoded_ptr = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %decoded_v = load ptr, ptr %decoded_ptr
  call void @aaa_joint_shift(ptr %decoded_v, ptr %decoded_v, ptr %origin, i64 %n2, i64 6, i64 0, float 1.0)
  br label %video_ready
video_ready:
  br i1 %latent_only, label %audio_check, label %pixels
pixels:
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_dec, ptr %ctx)
  br label %audio_check
audio_check:
  %has_a = icmp sgt i64 %af64, 0
  br i1 %has_a, label %dec_aud, label %nash_upd

dec_aud:
  %ppcm  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 26
  %pza2p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 29
  %pza2n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %pza0p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 31
  %pza0n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 32
  %pqa2  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 33
  %pqa0  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 34
  %pch   = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 4
  %pcm   = load ptr, ptr %ppcm,  align 8
  %za2p  = load ptr, ptr %pza2p, align 8
  %za2n  = load ptr, ptr %pza2n, align 8
  %za0p  = load ptr, ptr %pza0p, align 8
  %za0n  = load ptr, ptr %pza0n, align 8
  %qa2   = load ptr, ptr %pqa2,  align 8
  %qa0   = load ptr, ptr %pqa0,  align 8
  %ch    = load i64, ptr %pch,   align 8
  %na2   = udiv i64 %af64, 8
  %na0   = udiv i64 %af64, 2
  br i1 %joint, label %read_tail, label %legacy_audio
legacy_audio:
  %remaining = sub i64 %room, %vb64
  %has_len = icmp uge i64 %remaining, 4
  br i1 %has_len, label %legacy_len, label %err
legacy_len:
  %off_a = add i64 4, %vb64
  %a_lp  = getelementptr i8, ptr %v_base, i64 %off_a
  %ab32  = load i32, ptr %a_lp, align 1
  %ab64  = zext i32 %ab32 to i64
  %a_dt  = getelementptr i8, ptr %a_lp, i64 4
  %available = sub i64 %remaining, 4
  %audio_ok = icmp ule i64 %ab64, %available
  br i1 %audio_ok, label %legacy_open, label %err
legacy_open:
  call void @rc_dec_init(ptr %rc_st, ptr %a_dt, i64 %ab64)
  br label %read_tail
read_tail:
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %qa2, ptr %w, i64 %na2, i64 1, i64 4, i64 %is_int)
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %qa0, ptr %w, i64 %na0, i64 1, i64 2, i64 %is_int)
  %aqs0  = fmul float %aqstep, 2.0
  call void @aaa10_rec_quant_dec(ptr %qa2, ptr %za2p, ptr %za2n, ptr %w, i64 1492, i64 4, i64 0, i64 %na2, float %aqstep, i64 %ik64)
  call void @aaa10_rec_quant_dec(ptr %qa0, ptr %za0p, ptr %za0n, ptr %w, i64 1495, i64 2, i64 0, i64 %na0, float %aqs0, i64 %ik64)
  ; The old reference is dead until the swap. Keep the next state centered.
  br i1 %joint, label %restore_a, label %audio_ready
restore_a:
  call void @aaa_joint_shift(ptr %za2n, ptr %za2p, ptr %origin, i64 %na2, i64 4, i64 6, float 1.0)
  br label %audio_ready
audio_ready:
  %synthesis_a = select i1 %joint, ptr %za2p, ptr %za2n
  call void @aaa10_audio_dec(ptr %synthesis_a, ptr %za0n, ptr %w, ptr %pcm, i64 %af64, i64 %ch)
  br label %nash_upd

nash_upd:
  %ds = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 38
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
; File-Level Encode & CBR Encode
; ---------------------------------------------------------------------------
declare i64 @ftell(ptr)

; For seekable raw inputs, keep the nominal cadence until remaining PCM
; requires the extra packet capacity. A pipe uses nominal cadence throughout.
define private i64 @input_size(ptr %fp) {
  %seek = call i32 @fseek(ptr %fp, i64 0, i32 2)
  %ok = icmp eq i32 %seek, 0
  br i1 %ok, label %size, label %pipe
size:
  %n = call i64 @ftell(ptr %fp)
  %back = call i32 @fseek(ptr %fp, i64 0, i32 0)
  ret i64 %n
pipe:
  ret i64 0
}

define i64 @aaa_audio_plan(ptr %video, ptr %audio, i64 %w, i64 %h, i64 %ch) {
  %has = icmp ne ptr %audio, null
  br i1 %has, label %validate, label %none
validate:
  %offset = sub i64 %ch, 1
  %valid = icmp ult i64 %offset, 2
  br i1 %valid, label %measure, label %invalid
invalid:
  ret i64 -1
measure:
  %v = call i64 @input_size(ptr %video)
  %a = call i64 @input_size(ptr %audio)
  %px = mul i64 %w, %h
  %three = mul i64 %px, 3
  %bytes = add i64 %three, 0
  %frames = udiv i64 %v, %bytes
  %stride = mul i64 %ch, 2
  %samples = udiv i64 %a, %stride
  %cap = mul i64 %frames, 4096
  %slack = sub i64 %cap, %samples
  %seekable = icmp ne i64 %frames, 0
  %result = select i1 %seekable, i64 %slack, i64 9223372036854775807
  %partial = urem i64 %a, %stride
  %aligned = icmp eq i64 %partial, 0
  %checked = select i1 %aligned, i64 %result, i64 -1
  ret i64 %checked
none:
  ret i64 9223372036854775807
}

define i64 @aaa_read_audio(ptr %fp, ptr %pcm, i64 %ch, i64 %nominal, i64 %slack, i64 %idx) {
  %channels0 = sub i64 %ch, 1
  %channels_ok = icmp ult i64 %channels0, 2
  br i1 %channels_ok, label %read_block, label %bad_channels
bad_channels:
  ret i64 -1
read_block:
  ; Cumulative boundary B(i) = max(i * nominal, i * 4096 - slack).
  %room = sub i64 4096, %nominal
  %used = mul i64 %idx, %room
  %left = sub i64 %slack, %used
  %positive = icmp sgt i64 %left, 0
  %available = select i1 %positive, i64 %left, i64 0
  %fits = icmp ult i64 %available, %room
  %unused = select i1 %fits, i64 %available, i64 %room
  %count = sub i64 4096, %unused
  %stride = mul i64 %ch, 2
  ; fread with an element stride hides a trailing partial sample on pipes.
  %request = mul i64 %count, %stride
  %bytes = call i64 @fread(ptr %pcm, i64 1, i64 %request, ptr %fp)
  %err = call i32 @ferror(ptr %fp)
  %tail = urem i64 %bytes, %stride
  %aligned = icmp eq i64 %tail, 0
  %clean = icmp eq i32 %err, 0
  %ok = and i1 %aligned, %clean
  %samples = udiv i64 %bytes, %stride
  %result = select i1 %ok, i64 %samples, i64 -1
  ret i64 %result
}

; Reject NaN and either infinity by exponent, including signaling NaNs.
; Test all serialized slots, even coefficients inactive in this density band.
define private i1 @finite_model(ptr %weights) {
entry:
  br label %scan
scan:
  %i = phi i64 [ 0, %entry ], [ %next, %advance ]
  %slot = getelementptr i32, ptr %weights, i64 %i
  %bits = load i32, ptr %slot, align 4
  %exponent = and i32 %bits, 2139095040
  %nonfinite = icmp eq i32 %exponent, 2139095040
  br i1 %nonfinite, label %bad, label %advance
advance:
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, 4096
  br i1 %done, label %ok, label %scan
ok:
  ret i1 true
bad:
  ret i1 false
}


define i32 @aaa_encode_cbr_file(ptr %in_gbr, ptr %out_aaa, i64 %w, i64 %h, i64 %fps, i64 %kbps, i64 %threads, ptr %in_pcm, i64 %sr, i64 %ch, i64 %cbr_mode) {
entry:
  %fin = call ptr @fopen(ptr %in_gbr, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %open_out, label %fail
open_out:
  %fout = call ptr @fopen(ptr %out_aaa, ptr @.m_wb)
  %ok_out = icmp ne ptr %fout, null
  br i1 %ok_out, label %open_pcm, label %fail_in
open_pcm:
  %has_p = icmp ne ptr %in_pcm, null
  br i1 %has_p, label %do_op, label %no_p
do_op:
  %fpcm = call ptr @fopen(ptr %in_pcm, ptr @.m_rb)
  br label %setup
no_p:
  br label %setup
setup:
  %pcm_fp = phi ptr [ %fpcm, %do_op ], [ null, %no_p ]
  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %threads, i64 1)

  %hdr = alloca %Aaa10StreamHdr, align 4
  %h1  = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 1
  %h2  = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 2
  %h3  = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 3
  %h4  = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 4
  %h5  = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 5
  %h6  = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 6
  %h7  = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 7
  %w32  = trunc i64 %w to i32
  %h32  = trunc i64 %h to i32
  %f32  = trunc i64 %fps to i32
  %sr32 = trunc i64 %sr to i32
  %ch32 = trunc i64 %ch to i32
  store i32 842088769, ptr %hdr, align 4 ; "AA12"
  store i32 12,    ptr %h1, align 4
  store i32 %w32,  ptr %h2, align 4
  store i32 %h32,  ptr %h3, align 4
  store i32 %f32,  ptr %h4, align 4
  store i32 %sr32, ptr %h5, align 4
  store i32 %ch32, ptr %h6, align 4
  store i32 0,     ptr %h7, align 4
  %wh = call i64 @fwrite(ptr %hdr, i64 1, i64 32, ptr %fout)
  %wt = call ptr @aaa_ctx_get_weights(ptr %ctx)
  %model_finite = call i1 @finite_model(ptr %wt)

  %out_cap = add i64 16777216, 0 ; 16 MB max frame scratch
  %out_buf = call ptr @calloc(i64 %out_cap, i64 1)

  %is_cbr   = icmp ne i64 %cbr_mode, 0
  %seek_result = call i32 @fseek(ptr %fout, i64 0, i32 1)
  %patchable = icmp eq i32 %seek_result, 0
  %head_mean = alloca [648 x float], align 16
  call void @llvm.memset.p0.i64(ptr %head_mean, i8 0, i64 2592, i1 false)
  %fit_state = alloca [12288 x float], align 16
  %fit_m = getelementptr float, ptr %fit_state, i64 4096
  %fit_v = getelementptr float, ptr %fit_state, i64 8192
  call void @llvm.memset.p0.i64(ptr %fit_state, i8 0, i64 49152, i1 false)
  %train_heads = and i1 %is_cbr, %patchable
  %fixed_qs = call float @aaa9_qp_to_qstep(i64 %kbps)
  %kbps_d   = sitofp i64 %kbps to double
  %fps_d    = sitofp i64 %fps to double
  %tgt_b_raw = fmul double %kbps_d, 125.0
  %tgt_bpf  = fdiv double %tgt_b_raw, %fps_d
  ; Budget whole packets, including the weight header and the final
  ; fractional group. A pipe has no known end, so use a rolling horizon.
  %source_size = call i64 @input_size(ptr %fin)
  %px_i     = mul i64 %w, %h
  %three_px = mul i64 %px_i, 3
  %frame_bytes = add i64 %three_px, 0
  %frame_count = udiv i64 %source_size, %frame_bytes
  %known = icmp ne i64 %frame_count, 0
  %horizon = select i1 %known, i64 %frame_count, i64 300
  %horizon_d = uitofp i64 %horizon to double
  %header_cost = fdiv double 16416.0, %horizon_d
  %net = fsub double %tgt_bpf, %header_cost
  %positive = fcmp ogt double %net, 40.0
  %net_bpf = select i1 %positive, double %net, double 40.0
  ; Use the same nominal joint budget for feature alignment and adaptation.
  %coarse_cells = lshr i64 %px_i, 6
  %group_est = fmul double %net_bpf, 150.0
  %coarse_count = mul i64 %coarse_cells, 6
  %dense_bytes = uitofp i64 %coarse_count to double
  %sparse = fcmp olt double %group_est, %dense_bytes
  %feature_density = fdiv double %group_est, %dense_bytes
  %density_f = fptrunc double %feature_density to float
  %px_d     = sitofp i64 %px_i to double
  %px_m     = fmul double %px_d, 0.0005
  %qs_raw_d = fdiv double %px_m, %kbps_d
  %qs_raw_f = fptrunc double %qs_raw_d to float
  %qs_lo    = fcmp olt float %qs_raw_f, 0.04
  %qs_c1    = select i1 %qs_lo, float 0.04, float %qs_raw_f
  %qs_hi    = fcmp ogt float %qs_c1, 12.0
  %cbr_qs0  = select i1 %qs_hi, float 12.0, float %qs_c1
  %init_qs  = select i1 %is_cbr, float %cbr_qs0, float %fixed_qs

  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  %slack = call i64 @aaa_audio_plan(ptr %fin, ptr %pcm_fp, i64 %w, i64 %h, i64 %ch)
  %aud_pf = udiv i64 %sr, %fps
  %missing = icmp eq ptr %pcm_fp, null
  %failed = and i1 %has_p, %missing
  %invalid = icmp slt i64 %slack, 0
  %bad = or i1 %failed, %invalid
  %media_valid = xor i1 %bad, true
  %header_ok = icmp eq i64 %wh, 32
  %input_ready = and i1 %media_valid, %model_finite
  %valid_input = and i1 %input_ready, %header_ok
  br i1 %valid_input, label %prepare, label %input_error
prepare:
  call void @aaa10_condition_predictor(ptr %wt, i64 %cbr_mode)
  %can_analyze = and i1 %known, %train_heads
  %prepared = call i1 @condition_audio(ptr %ctx, ptr %pcm_fp, i64 %ch, i64 %aud_pf, i64 %slack, i64 %frame_count, i1 %can_analyze)
  br i1 %prepared, label %frame_loop, label %input_error
input_error:
  call void @free(ptr %out_buf)
  call void @aaa_ctx_destroy(ptr %ctx)
  %closed = call i32 @fclose(ptr %fout)
  br i1 %missing, label %fail_in, label %close_input
close_input:
  %closed_pcm = call i32 @fclose(ptr %pcm_fp)
  br label %fail_in

frame_loop:
  %fidx      = phi i64   [ 0, %prepare ], [ %fidx_n, %frame_next ]
  %tot_bytes = phi i64   [ 16416, %prepare ], [ %tot_b_n, %frame_next ]
  %prior_interval = phi i64 [ 150, %prepare ], [ %interval, %frame_next ]
  %qstep_cur = phi float [ %init_qs, %prepare ], [ %qstep_n, %frame_next ]
  %got_y     = call i32 @read_rgb_status(ptr %ctx, ptr %fin)
  %has_f     = icmp eq i32 %got_y, 1
  br i1 %has_f, label %read_aud, label %end_input
end_input:
  %nonempty = icmp ugt i64 %fidx, 0
  %at_eof = icmp eq i32 %got_y, 0
  %changed = icmp ne i64 %frame_count, %fidx
  %mismatch = and i1 %known, %changed
  %consistent = xor i1 %mismatch, true
  %clean_end = and i1 %at_eof, %nonempty
  %full_duration = and i1 %clean_end, %consistent
  br i1 %full_duration, label %loop_done, label %input_error

read_aud:
  %has_pfp = icmp ne ptr %pcm_fp, null
  br i1 %has_pfp, label %do_rd_aud, label %no_aud_f
do_rd_aud:
  %pcm_b  = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %af_got = call i64 @aaa_read_audio(ptr %pcm_fp, ptr %pcm_b, i64 %ch, i64 %aud_pf, i64 %slack, i64 %fidx)
  %read_ok = icmp sgt i64 %af_got, 0
  br i1 %read_ok, label %do_enc_f, label %input_error
no_aud_f:
  br label %do_enc_f

do_enc_f:
  %af_cur = phi i64 [ %af_got, %do_rd_aud ], [ 0, %no_aud_f ]
  %first = icmp eq i64 %fidx, 0
  br i1 %first, label %begin_stream, label %frame_packet
begin_stream:
  br i1 %is_cbr, label %center, label %frame_packet
center:
  %poolp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  %pool = load ptr, ptr %poolp
  %latentp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %latent = load ptr, ptr %latentp
  %countp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %ntokens = load i64, ptr %countp
  %summary = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 36
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_enc, ptr %ctx)
  call void @aaa10_pool_summary(ptr %latent, i64 %ntokens, i64 6, ptr %summary)
  call void @aaa10_center_latent(ptr %wt, ptr %summary)
  ; When the whole group has less than a byte per coarse neuron,
  ; concentrate luminance sensitivity in one synthesis direction.
  br i1 %sparse, label %align_luma, label %setup_fit
align_luma:
  call void @aaa10_align_luma(ptr %wt)
  br label %setup_fit
setup_fit:
  br i1 %train_heads, label %init_fit, label %frame_packet
init_fit:
  call void @aaa10_init_kan(ptr %wt)
  call void @aaa10_init_synthesis(ptr %wt, float %density_f)
  ; For four to eight nominal bits per feature, measure one complete
  ; joint reference at unit step before committing the first packet.
  ; With two to four bits, refresh three times per nominal group.
  %two_bits = fcmp oge double %feature_density, 0.25
  %default_interval = select i1 %two_bits, i64 50, i64 150
  %at_least_four = fcmp oge double %feature_density, 0.5
  %regular_interval = select i1 %at_least_four, i64 150, i64 %default_interval
  %test_interval = and i1 %at_least_four, %sparse
  br i1 %test_interval, label %pilot, label %frame_packet
pilot:
  %pilot_bytes = call i64 @aaa_encode_frame(ptr %ctx, ptr %out_buf, i64 %out_cap, i64 1, float 1.0, i64 %af_cur)
  %pilot_cost = uitofp i64 %pilot_bytes to double
  %pilot_limit = fmul double %group_est, 0.25
  %cheap = fcmp ole double %pilot_cost, %pilot_limit
  %period = select i1 %cheap, i64 30, i64 150
  br label %frame_packet
frame_packet:
  %interval = phi i64 [ %prior_interval, %do_enc_f ], [ 150, %begin_stream ], [ 150, %setup_fit ], [ %regular_interval, %init_fit ], [ %period, %pilot ]
  %half_interval = lshr i64 %interval, 1
  %frequent = icmp eq i64 %interval, 30
  %medium = icmp eq i64 %interval, 50
  %position = urem i64 %fidx, %interval
  %boundary = icmp eq i64 %position, 0
  %left = sub i64 %frame_count, %fidx
  %short = icmp ult i64 %left, %half_interval
  %tail = and i1 %short, %known
  %interior = xor i1 %first, true
  %skip_tail = and i1 %tail, %interior
  %skip_key = and i1 %is_cbr, %skip_tail
  %is_k = select i1 %skip_key, i1 false, i1 %boundary
  %ik64 = zext i1 %is_k to i64
  %search = and i1 %is_k, %is_cbr
  br i1 %search, label %plan, label %single
plan:
  ; The key packet resets every reference. Trials overwrite only next
  ; state. Select the finest fitting joint code and commit it once.
  %partial = icmp ult i64 %left, %interval
  %finite = and i1 %known, %partial
  %span = select i1 %finite, i64 %left, i64 %interval
  %span_d = uitofp i64 %span to double
  %group_bytes = fmul double %span_d, %net_bpf
  ; Preserve the reference where few bytes per pixel are available.
  ; At higher densities the recurrent updates carry more detail.
  %density = fdiv double %group_bytes, %px_d
  %pressure = fmul double %density, 12.0
  %smooth = fadd double %pressure, 1.0
  %extra = fdiv double 0.42, %smooth
  %share = fadd double 0.06, %extra
  %coarse_fits = fcmp oge double %density, 0.09375
  %below_pixel = fcmp olt double %density, 1.0
  %mid = and i1 %coarse_fits, %below_pixel
  %normal = select i1 %mid, double 0.24, double %share
  ; With at least two bits per coarse activation, predicted packets
  ; can use a larger share of the group. Keep a stronger reference
  ; when the nominal feature density is lower.
  %enough = fcmp oge double %feature_density, 0.25
  %under_bit = fcmp olt double %feature_density, 0.125
  %thin_share = select i1 %under_bit, double 0.08, double 0.095
  %standard = select i1 %enough, double 0.055, double %thin_share
  %regular_share = select i1 %medium, double 0.24, double %standard
  %sparse_share = select i1 %frequent, double 0.4, double %regular_share
  %fraction = select i1 %sparse, double %sparse_share, double %normal
  %passes = select i1 %mid, i32 9, i32 12
  %allowance = fmul double %group_bytes, %fraction
  br label %probe
probe:
  %lo = phi float [ 0.015625, %plan ], [ %next_lo, %probe ]
  %hi = phi float [ 15.999755859375, %plan ], [ %next_hi, %probe ]
  %iter = phi i32 [ 0, %plan ], [ %iter_n, %probe ]
  %sum_q = fadd float %lo, %hi
  %trial = fmul float %sum_q, 0.5
  %cost = call i64 @aaa_encode_frame(ptr %ctx, ptr %out_buf, i64 %out_cap, i64 1, float %trial, i64 %af_cur)
  %cost_d = uitofp i64 %cost to double
  %fits_key = fcmp ole double %cost_d, %allowance
  %next_lo = select i1 %fits_key, float %lo, float %trial
  %next_hi = select i1 %fits_key, float %trial, float %hi
  %iter_n = add i32 %iter, 1
  %again = icmp ult i32 %iter_n, %passes
  br i1 %again, label %probe, label %single
single:
  %chosen = phi float [ %qstep_cur, %frame_packet ], [ %next_hi, %probe ]
  %initial_bytes = call i64 @aaa_encode_frame(ptr %ctx, ptr %out_buf, i64 %out_cap, i64 %ik64, float %chosen, i64 %af_cur)
  ; A sharp occupancy change can spend dozens of packets at once.
  ; Retry only when no STN warp has modified the reference buffers.
  %flag_ptr = getelementptr i8, ptr %out_buf, i64 1
  %flags0 = load i8, ptr %flag_ptr
  %warp = and i8 %flags0, 2
  %unchanged = icmp eq i8 %warp, 0
  %inter = xor i1 %is_k, true
  %eligible = and i1 %is_cbr, %inter
  %retry_safe = and i1 %eligible, %unchanged
  %burst = fmul double %net_bpf, 12.0
  %actual = uitofp i64 %initial_bytes to double
  %excess = fcmp ogt double %actual, %burst
  ; Permit a useful burst early, but reserve room for subsequent
  ; packet headers and pooled embeddings when the source end is known.
  %stream_total = fmul double %net_bpf, %horizon_d
  %spent0 = sub i64 %tot_bytes, 16416
  %spent_f = uitofp i64 %spent0 to double
  %remaining0 = fsub double %stream_total, %spent_f
  %left_f = uitofp i64 %left to double
  %reserve = fmul double %left_f, 72.0
  %headroom = fsub double %remaining0, %reserve
  %unaffordable = fcmp ogt double %actual, %headroom
  %limited = and i1 %known, %unaffordable
  %spike = and i1 %limited, %excess
  %retry = and i1 %retry_safe, %spike
  br i1 %retry, label %retry_packet, label %accept_packet
retry_packet:
  %prior_q = phi float [ %chosen, %single ], [ %wider, %retry_packet ]
  %scaled_q = fmul float %prior_q, 1.5
  %at_limit = fcmp oge float %scaled_q, 15.999755859375
  %wider = select i1 %at_limit, float 15.999755859375, float %scaled_q
  %retry_bytes = call i64 @aaa_encode_frame(ptr %ctx, ptr %out_buf, i64 %out_cap, i64 0, float %wider, i64 %af_cur)
  %retry_cost = uitofp i64 %retry_bytes to double
  %still_large = fcmp ogt double %retry_cost, %burst
  %over = fcmp ogt double %retry_cost, %headroom
  %still_over = and i1 %still_large, %over
  %continue = select i1 %at_limit, i1 false, i1 %still_over
  br i1 %continue, label %retry_packet, label %accept_packet
accept_packet:
  %feedback_q = phi float [ %qstep_cur, %single ], [ %wider, %retry_packet ]
  %fbytes = phi i64 [ %initial_bytes, %single ], [ %retry_bytes, %retry_packet ]
  ; Training must observe only accepted packets. It cannot change the
  ; latent graph, arithmetic probabilities, or a future rate decision.
  %has_samples = icmp ugt i64 %af_cur, 0
  %learn = and i1 %train_heads, %has_samples
  br i1 %learn, label %audio_fit, label %trained
audio_fit:
  %pcm_target = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %joint_origin = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 42
  %pcoarse = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 30
  %pfine = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 32
  %pscratch = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 27
  %coarse = load ptr, ptr %pcoarse
  %fine = load ptr, ptr %pfine
  %scratch = load ptr, ptr %pscratch
  %ceil = add i64 %af_cur, 7
  %full = and i64 %ceil, -8
  %tokens = lshr i64 %full, 3
  call void @aaa_joint_shift(ptr %coarse, ptr %scratch, ptr %joint_origin, i64 %tokens, i64 4, i64 6, float 1.0)
  call void @aaa10_fit_audio(ptr %scratch, ptr %fine, ptr %wt, ptr %pcm_target, i64 %full, i64 %ch, i64 %af_cur)
  br label %trained
trained:
  br i1 %first, label %prepare_model, label %write_packet
prepare_model:
  br i1 %is_cbr, label %fit, label %write_weights
fit:
  ; Reconstruct the first packet into temporary planes, keeping the
  ; original input for supervision. The fitted biases affect synthesis
  ; only, so the latent references and entropy model stay synchronized.
  %src_y = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %src_u = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %src_v = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %orig_y = load ptr, ptr %src_y
  %orig_u = load ptr, ptr %src_u
  %orig_v = load ptr, ptr %src_v
  %pixels_uv = add i64 %px_i, 0
  %temp_y = call ptr @calloc(i64 %frame_bytes, i64 1)
  %allocated = icmp ne ptr %temp_y, null
  br i1 %allocated, label %fit_decode, label %input_error
fit_decode:
  %temp_u = getelementptr i8, ptr %temp_y, i64 %px_i
  %temp_v = getelementptr i8, ptr %temp_u, i64 %pixels_uv
  store ptr %temp_y, ptr %src_y
  store ptr %temp_u, ptr %src_u
  store ptr %temp_v, ptr %src_v
  %status = call i32 @aaa_decode_frame(ptr %ctx, ptr %out_buf, i64 %fbytes, float 0.0)
  store ptr %orig_y, ptr %src_y
  store ptr %orig_u, ptr %src_u
  store ptr %orig_v, ptr %src_v
  %decoded = icmp eq i32 %status, 0
  br i1 %decoded, label %fit_update, label %fit_failed
fit_failed:
  call void @free(ptr %temp_y)
  br label %input_error
fit_update:
  call void @aaa10_fit_plane(ptr %wt, ptr %orig_y, ptr %temp_y, i64 %px_i, i64 1136, i64 1140)
  call void @aaa10_fit_plane(ptr %wt, ptr %orig_u, ptr %temp_u, i64 %pixels_uv, i64 1140, i64 1141)
  call void @aaa10_fit_plane(ptr %wt, ptr %orig_v, ptr %temp_v, i64 %pixels_uv, i64 1141, i64 1142)
  call void @free(ptr %temp_y)
  br label %write_weights
write_weights:
  %model_ok = call i1 @write_complete_model(ptr %fout, ptr %wt)
  br i1 %model_ok, label %write_packet, label %input_error
write_packet:
  %wf     = call i64 @fwrite(ptr %out_buf, i64 1, i64 %fbytes, ptr %fout)
  %stored = icmp eq i64 %wf, %fbytes
  br i1 %stored, label %commit_frame, label %input_error
commit_frame:
  ; One full frame every fifteen packets. Reconstruct the GRU output
  ; directly from the accepted symbols, without repeating an STN warp.
  %phase = urem i64 %fidx, 15
  %tick = icmp eq i64 %phase, 7
  %adapt = and i1 %tick, %train_heads
  br i1 %adapt, label %video_fit, label %advance
video_fit:
  %thread_slot = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  %threads_v = load ptr, ptr %thread_slot
  call void @aaa_tp_run(ptr %threads_v, ptr @worker_vid_q_dec, ptr %ctx)
  %p2_fit = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %p1_fit = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %p0_fit = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %z2_fit = load ptr, ptr %p2_fit
  %z1_fit = load ptr, ptr %p1_fit
  %z0_fit = load ptr, ptr %p0_fit
  br i1 %has_samples, label %restore_origin, label %supervise
restore_origin:
  %origin_fit = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 42
  %n_fit = lshr i64 %px_i, 6
  call void @aaa_joint_shift(ptr %z2_fit, ptr %z2_fit, ptr %origin_fit, i64 %n_fit, i64 6, i64 0, float 1.0)
  br label %supervise
supervise:
  %py_fit = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu_fit = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv_fit = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %y_fit = load ptr, ptr %py_fit
  %u_fit = load ptr, ptr %pu_fit
  %v_fit = load ptr, ptr %pv_fit
  call void @aaa10_video_gradient(ptr %z2_fit, ptr %z1_fit, ptr %z0_fit, ptr %wt, ptr %y_fit, ptr %u_fit, ptr %v_fit, i64 %w, i64 %h, ptr %fit_state, float %density_f)
  call void @aaa10_video_step(ptr %wt, ptr %fit_state, ptr %fit_m, ptr %fit_v, float %density_f)
  br i1 %has_p, label %remember, label %advance
remember:
  %count_fit = udiv i64 %fidx, 15
  call void @aaa_synthesis_history(ptr %wt, ptr %head_mean, i64 %count_fit, i64 0, float %density_f)
  br label %advance
advance:
  call void @aaa_ctx_swap_ref(ptr %ctx)
  br i1 %is_cbr, label %upd_cbr, label %keep_qs

upd_cbr:
  %fb_d   = sitofp i64 %fbytes to double
  ; Recompute sustainable total packet cost over the remaining group.
  ; Carry past debt across boundaries. The tail uses all remaining frames.
  %fi1 = add i64 %fidx, 1
  %base_frame = sub i64 %fidx, %position
  %boundary_n = add i64 %base_frame, %interval
  %extended = add i64 %boundary_n, %half_interval
  %near_end = icmp ult i64 %frame_count, %extended
  %ending = and i1 %known, %near_end
  %end_frame = select i1 %ending, i64 %frame_count, i64 %boundary_n
  %end_d = uitofp i64 %end_frame to double
  %pool_bytes = fmul double %end_d, %net_bpf
  %spent = sub i64 %tot_bytes, 16416
  %spent_n = add i64 %spent, %fbytes
  %used_d = uitofp i64 %spent_n to double
  %balance = fsub double %pool_bytes, %used_d
  %remaining = sub i64 %end_frame, %fi1
  %last = icmp eq i64 %remaining, 0
  %count = select i1 %last, i64 1, i64 %remaining
  %count_d = uitofp i64 %count to double
  %sustainable = fdiv double %balance, %count_d
  %floor = fmul double %net_bpf, 0.08
  %starved = fcmp olt double %sustainable, %floor
  %target = select i1 %starved, double %floor, double %sustainable
  %rat0 = fdiv double %fb_d, %target
  %r_lo   = fcmp olt double %rat0, 0.60
  %rat1   = select i1 %r_lo, double 0.60, double %rat0
  %r_hi   = fcmp ogt double %rat1, 1.80
  %rat2   = select i1 %r_hi, double 1.80, double %rat1
  %diff   = fsub double %rat2, 1.0
  %step   = fmul double %diff, 0.22
  %mul_d  = fadd double 1.0, %step
  %mul_f  = fptrunc double %mul_d to float
  %qn0    = fmul float %feedback_q, %mul_f
  %ql     = fcmp olt float %qn0, 0.015
  %qn1    = select i1 %ql, float 0.015, float %qn0
  %qh     = fcmp ogt float %qn1, 15.999755859375
  %qn2    = select i1 %qh, float 15.999755859375, float %qn1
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
  ; A stream with no seek support keeps its unknown count. Appending
  ; the count after its last packet would create a bogus packet prefix.
  br i1 %patchable, label %seek_count, label %report
seek_count:
  %sk = call i32 @fseek(ptr %fout, i64 28, i32 0)
  %seek_ok = icmp eq i32 %sk, 0
  br i1 %seek_ok, label %store_count, label %input_error
store_count:
  %nf32 = trunc i64 %fidx to i32
  %nf_ptr = alloca i32, align 4
  store i32 %nf32, ptr %nf_ptr, align 4
  %wn = call i64 @fwrite(ptr %nf_ptr, i64 4, i64 1, ptr %fout)
  ; File encodes already seek to finalize the frame count. Store the
  ; learned synthesis parameters immediately after it in the same header.
  %count_ok = icmp eq i64 %wn, 1
  br i1 %count_ok, label %finish_model, label %input_error
finish_model:
  br i1 %train_heads, label %rewrite_model, label %report
rewrite_model:
  ; Only the finalized RGB head changes. The online weights used to
  ; quantize the joint stream and the PCM decoder stay untouched.
  %any_fit = icmp ugt i64 %fidx, 7
  %joint_fit = and i1 %any_fit, %has_p
  br i1 %joint_fit, label %project, label %calibrate
project:
  call void @aaa_synthesis_history(ptr %wt, ptr %head_mean, i64 0, i64 1, float %density_f)
  br label %calibrate
calibrate:
  call void @aaa10_finish_synthesis(ptr %wt, float %density_f)
  ; Do not serialize the transient knots learned at the end of the stream.
  call void @cross_prepare(ptr %ctx, ptr %wt, i1 true, i1 false)
  %final_ok = call i1 @finite_model(ptr %wt)
  br i1 %final_ok, label %write_final, label %input_error
write_final:
  %complete = call i1 @write_complete_model(ptr %fout, ptr %wt)
  br i1 %complete, label %report, label %input_error
report:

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
  %flush_rc = call i32 @fflush(ptr %fout)
  %write_error = call i32 @ferror(ptr %fout)

  call void @free(ptr %out_buf)
  call void @aaa_ctx_destroy(ptr %ctx)
  %c_in = call i32 @fclose(ptr %fin)
  %c_ou = call i32 @fclose(ptr %fout)
  %drained = or i32 %flush_rc, %write_error
  %finish_rc = or i32 %drained, %c_ou
  %finished = icmp eq i32 %finish_rc, 0
  %hp2  = icmp ne ptr %pcm_fp, null
  br i1 %hp2, label %cl_p, label %ret0
cl_p:
  %c_p = call i32 @fclose(ptr %pcm_fp)
  br label %ret0
ret0:
  br i1 %finished, label %announce, label %fail
announce:
  %pr = call i32 (ptr, ...) @printf(ptr @.fmt_enc, i64 %fidx, i64 %w, i64 %h, double %kbps_m, double %fps_m, double %ldp, ptr %out_aaa)
  ret i32 0

fail_in:
  %ci = call i32 @fclose(ptr %fin)
  br label %fail
fail:
  %pe = call i32 (ptr, ...) @printf(ptr @.fmt_err)
  ret i32 1
}

define i32 @aaa_encode_file(ptr %in_gbr, ptr %out_aaa, i64 %w, i64 %h, i64 %fps, i64 %qp, i64 %threads, ptr %in_pcm, i64 %sr, i64 %ch) {
entry:
  %r = call i32 @aaa_encode_cbr_file(ptr %in_gbr, ptr %out_aaa, i64 %w, i64 %h, i64 %fps, i64 %qp, i64 %threads, ptr %in_pcm, i64 %sr, i64 %ch, i64 0)
  ret i32 %r
}

; ---------------------------------------------------------------------------
; File-Level Decode
; ---------------------------------------------------------------------------
; Two barriers separate source decode, continuous latent sampling and nonlinear
; synthesis. No sampled state feeds back into bitstream prediction.
declare void @aaa_field_grid(ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, float, float, float, float, float)
declare void @aaa_field_fit(ptr, ptr, ptr, ptr, i64, i64, i64)
%Field = type { ptr, ptr, i64, i64, i64, i64, float, float, float, float, float, ptr, ptr, ptr, ptr, ptr, ptr }

define private void @field_grid(i64 %tid, i64 %nt, ptr %job) {
  %slot_ctx = getelementptr %Field, ptr %job, i32 0, i32 0
  %ctx = load ptr, ptr %slot_ctx
  %slot_net = getelementptr %Field, ptr %job, i32 0, i32 1
  %net = load ptr, ptr %slot_net
  %slot_pw = getelementptr %Field, ptr %job, i32 0, i32 4
  %pw = load i64, ptr %slot_pw
  %slot_ph = getelementptr %Field, ptr %job, i32 0, i32 5
  %ph = load i64, ptr %slot_ph
  %slot_sx = getelementptr %Field, ptr %job, i32 0, i32 6
  %sx = load float, ptr %slot_sx
  %slot_sy = getelementptr %Field, ptr %job, i32 0, i32 7
  %sy = load float, ptr %slot_sy
  %slot_t = getelementptr %Field, ptr %job, i32 0, i32 8
  %t = load float, ptr %slot_t
  %slot_fx = getelementptr %Field, ptr %job, i32 0, i32 9
  %fx = load float, ptr %slot_fx
  %slot_fy = getelementptr %Field, ptr %job, i32 0, i32 10
  %fy = load float, ptr %slot_fy
  %slot_d2 = getelementptr %Field, ptr %job, i32 0, i32 11
  %d2 = load ptr, ptr %slot_d2
  %slot_d1 = getelementptr %Field, ptr %job, i32 0, i32 12
  %d1 = load ptr, ptr %slot_d1
  %slot_d0 = getelementptr %Field, ptr %job, i32 0, i32 13
  %d0 = load ptr, ptr %slot_d0
  %lines = lshr i64 %ph, 3
  %next = add i64 %tid, 1
  %lo = mul i64 %lines, %tid
  %hi = mul i64 %lines, %next
  %start = udiv i64 %lo, %nt
  %end = udiv i64 %hi, %nt
  %sw = load i64, ptr %ctx
  %hp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 1
  %sh = load i64, ptr %hp
  %prevp0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %curp0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %prev0 = load ptr, ptr %prevp0
  %cur0 = load ptr, ptr %curp0
  %w0 = lshr i64 %sw, 3
  %h0 = lshr i64 %sh, 3
  %pitch0 = lshr i64 %pw, 3
  %ys0 = shl i64 %start, 0
  %ye0 = shl i64 %end, 0
  %dx0 = fmul float %fx, 1.0
  %dy0 = fmul float %fy, 1.0
  call void @aaa_field_grid(ptr %prev0, ptr %cur0, ptr %d2, ptr %net, i64 %w0, i64 %h0, i64 6, i64 %pitch0, i64 %ys0, i64 %ye0, float %sx, float %sy, float %t, float %dx0, float %dy0)
  %prevp1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %curp1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %prev1 = load ptr, ptr %prevp1
  %cur1 = load ptr, ptr %curp1
  %w1 = lshr i64 %sw, 2
  %h1 = lshr i64 %sh, 2
  %pitch1 = lshr i64 %pw, 2
  %ys1 = shl i64 %start, 1
  %ye1 = shl i64 %end, 1
  %dx1 = fmul float %fx, 2.0
  %dy1 = fmul float %fy, 2.0
  call void @aaa_field_grid(ptr %prev1, ptr %cur1, ptr %d1, ptr %net, i64 %w1, i64 %h1, i64 3, i64 %pitch1, i64 %ys1, i64 %ye1, float %sx, float %sy, float %t, float %dx1, float %dy1)
  %prevp2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %curp2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %prev2 = load ptr, ptr %prevp2
  %cur2 = load ptr, ptr %curp2
  %w2 = lshr i64 %sw, 1
  %h2 = lshr i64 %sh, 1
  %pitch2 = lshr i64 %pw, 1
  %ys2 = shl i64 %start, 2
  %ye2 = shl i64 %end, 2
  %dx2 = fmul float %fx, 4.0
  %dy2 = fmul float %fy, 4.0
  call void @aaa_field_grid(ptr %prev2, ptr %cur2, ptr %d0, ptr %net, i64 %w2, i64 %h2, i64 2, i64 %pitch2, i64 %ys2, i64 %ye2, float %sx, float %sy, float %t, float %dx2, float %dy2)
  ret void
}

define private void @field_synth(i64 %tid, i64 %nt, ptr %job) {
  %slot_ctx = getelementptr %Field, ptr %job, i32 0, i32 0
  %ctx = load ptr, ptr %slot_ctx
  %slot_pw = getelementptr %Field, ptr %job, i32 0, i32 4
  %pw = load i64, ptr %slot_pw
  %slot_ph = getelementptr %Field, ptr %job, i32 0, i32 5
  %ph = load i64, ptr %slot_ph
  %slot_d2 = getelementptr %Field, ptr %job, i32 0, i32 11
  %d2 = load ptr, ptr %slot_d2
  %slot_d1 = getelementptr %Field, ptr %job, i32 0, i32 12
  %d1 = load ptr, ptr %slot_d1
  %slot_d0 = getelementptr %Field, ptr %job, i32 0, i32 13
  %d0 = load ptr, ptr %slot_d0
  %slot_y = getelementptr %Field, ptr %job, i32 0, i32 14
  %y = load ptr, ptr %slot_y
  %slot_u = getelementptr %Field, ptr %job, i32 0, i32 15
  %u = load ptr, ptr %slot_u
  %slot_v = getelementptr %Field, ptr %job, i32 0, i32 16
  %v = load ptr, ptr %slot_v
  %lines = lshr i64 %ph, 3
  %next = add i64 %tid, 1
  %lo = mul i64 %lines, %tid
  %hi = mul i64 %lines, %next
  %start = udiv i64 %lo, %nt
  %end = udiv i64 %hi, %nt
  %weights = call ptr @aaa_ctx_get_weights(ptr %ctx)
  call void @aaa10_video_dec_strip(ptr %d2, ptr %d1, ptr %d0, ptr %weights, ptr %y, ptr %u, ptr %v, i64 %pw, i64 %ph, i64 %start, i64 %end)
  ret void
}

; RGB output dimensions need only be even. The synthesis grid may
; extend past the requested footprint, so write only valid row widths.
define private i1 @field_plane(ptr %fp, ptr %plane, i64 %w, i64 %h, i64 %pitch) {
  %packed = icmp eq i64 %pitch, %w
  %pixels = mul i64 %w, %h
  %bytes = select i1 %packed, i64 %pixels, i64 %w
  %rows = select i1 %packed, i64 1, i64 %h
  br label %write
write:
  %i = phi i64 [ 0, %0 ], [ %n, %advance ]
  %off = mul i64 %pitch, %i
  %src = getelementptr i8, ptr %plane, i64 %off
  %done = call i64 @fwrite(ptr %src, i64 1, i64 %bytes, ptr %fp)
  %ok = icmp eq i64 %done, %bytes
  br i1 %ok, label %advance, label %fail
advance:
  %n = add i64 %i, 1
  %more = icmp ult i64 %n, %rows
  br i1 %more, label %write, label %success
success:
  ret i1 true
fail:
  ret i1 false
}

define i32 @aaa_decode_file(ptr %in_aaa, ptr %out_gbr, i64 %threads, ptr %out_pcm, i64 %width, i64 %height, i64 %fps, i64 %fps_den) {
entry:
  %fin = call ptr @fopen(ptr %in_aaa, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %rd_hdr, label %fail
rd_hdr:
  %hdr = alloca %Aaa10StreamHdr, align 4
  %nh  = call i64 @fread(ptr %hdr, i64 1, i64 32, ptr %fin)
  %h_ok = icmp eq i64 %nh, 32
  br i1 %h_ok, label %chk_magic, label %fail_in
chk_magic:
  %mag = load i32, ptr %hdr, align 4
  %m_ok = icmp eq i32 %mag, 842088769 ; "AA12"
  ; AA12 identifies the family. Require the exact wire revision before
  ; interpreting dimensions or touching either caller supplied output.
  %revision_ptr = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 1
  %revision = load i32, ptr %revision_ptr, align 4
  %revision_ok = icmp eq i32 %revision, 12
  %compatible = and i1 %m_ok, %revision_ok
  br i1 %compatible, label %open_out, label %fail_in
open_out:
  %h2   = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 2
  %h3   = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 3
  %h4   = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 4
  %h5   = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 5
  %h6   = getelementptr %Aaa10StreamHdr, ptr %hdr, i32 0, i32 6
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

  %default_width = icmp eq i64 %width, 0
  %dw = select i1 %default_width, i64 %w64, i64 %width
  %match_width = icmp eq i64 %dw, %w64
  %test_width = sub i64 %dw, 1
  %ok_width = icmp ult i64 %test_width, 8192
  %default_height = icmp eq i64 %height, 0
  %dh = select i1 %default_height, i64 %h64, i64 %height
  %match_height = icmp eq i64 %dh, %h64
  %test_height = sub i64 %dh, 1
  %ok_height = icmp ult i64 %test_height, 8192
  %default_fps = icmp eq i64 %fps, 0
  %rate = select i1 %default_fps, i64 %f64, i64 %fps
  %step_ticks = mul i64 %f64, %fps_den
  %match_fps = icmp eq i64 %rate, %step_ticks
  %test_fps = sub i64 %rate, 1
  %maximum = mul i64 %fps_den, 1000
  %ok_fps = icmp ult i64 %test_fps, %maximum
  %same_size = and i1 %match_width, %match_height
  %same = and i1 %same_size, %match_fps
  %custom = xor i1 %same, true
  %dims = or i64 %dw, %dh
  %bit = and i64 %dims, 1
  %even = icmp eq i64 %bit, 0
  %ok_size = and i1 %ok_width, %ok_height
  %aligned = and i1 %ok_size, %even
  %fps_idx = sub i64 %f64, 1
  %fps_ok = icmp ult i64 %fps_idx, 1000
  %srcw = sub i64 %w64, 1
  %srch = sub i64 %h64, 1
  %w_ok = icmp ult i64 %srcw, 8192
  %h_ok_dim = icmp ult i64 %srch, 8192
  %shape_ok = and i1 %w_ok, %h_ok_dim
  %src_dims = or i64 %w64, %h64
  %remainder = and i64 %src_dims, 7
  %grid_ok = icmp eq i64 %remainder, 0
  %channels_ok = icmp ule i64 %ch64, 2
  %format_ok = and i1 %channels_ok, %grid_ok
  %src_ok = and i1 %shape_ok, %format_ok
  %valid_src = and i1 %fps_ok, %src_ok
  %clock = and i1 %ok_fps, %valid_src
  %valid = and i1 %aligned, %clock
  br i1 %valid, label %read_weights, label %fail_in
read_weights:
  ; Reject invalid models before opening either destination.
  %model = alloca [4096 x float], align 16
  %rw = call i64 @fread(ptr %model, i64 4, i64 4096, ptr %fin)
  %weights_ok = icmp eq i64 %rw, 4096
  br i1 %weights_ok, label %check_weights, label %fail_in
check_weights:
  %finite = call i1 @finite_model(ptr %model)
  br i1 %finite, label %create_out, label %fail_in
create_out:
  %fout = call ptr @fopen(ptr %out_gbr, ptr @.m_wb)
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
  call void @llvm.memcpy.p0.p0.i64(ptr %wt, ptr %model, i64 16384, i1 false)
  %fbuf = call ptr @calloc(i64 16777216, i64 1)

  %job = alloca %Field, align 16
  %net = alloca [36 x float], align 16
  %wplus = add i64 %dw, 7
  %hplus = add i64 %dh, 7
  %pw = and i64 %wplus, -8
  %ph = and i64 %hplus, -8
  %px = mul i64 %pw, %ph
  %tokens = lshr i64 %px, 6
  %source_px = mul i64 %w64, %h64
  %nsrc = lshr i64 %source_px, 6
  %sw2 = lshr i64 %w64, 3
  %sh2 = lshr i64 %h64, 3
  %memsize = mul i64 %tokens, 392
  %history = mul i64 %nsrc, 24
  %sumsize = add i64 %memsize, %history
  %alloc = select i1 %custom, i64 %sumsize, i64 1
  %arena = call ptr @calloc(i64 %alloc, i64 1)
  %d2 = getelementptr i8, ptr %arena, i64 %history
  %b2 = mul i64 %tokens, 24
  %b1 = mul i64 %tokens, 48
  %b0 = mul i64 %tokens, 128
  %d1 = getelementptr i8, ptr %d2, i64 %b2
  %d0 = getelementptr i8, ptr %d1, i64 %b1
  %y = getelementptr i8, ptr %d0, i64 %b0
  %u = getelementptr i8, ptr %y, i64 %px
  %uvsz = add i64 %px, 0
  %v = getelementptr i8, ptr %u, i64 %uvsz
  %swf = uitofp i64 %w64 to float
  %shf = uitofp i64 %h64 to float
  %dwf = uitofp i64 %dw to float
  %dhf = uitofp i64 %dh to float
  %sx = fdiv float %swf, %dwf
  %sy = fdiv float %shf, %dhf
  %df = uitofp i64 %rate to float
  %poolp = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 9
  %pool = load ptr, ptr %poolp
  %slot_ctx = getelementptr %Field, ptr %job, i32 0, i32 0
  store ptr %ctx, ptr %slot_ctx
  %slot_net = getelementptr %Field, ptr %job, i32 0, i32 1
  store ptr %net, ptr %slot_net
  %slot_dw = getelementptr %Field, ptr %job, i32 0, i32 2
  store i64 %dw, ptr %slot_dw
  %slot_dh = getelementptr %Field, ptr %job, i32 0, i32 3
  store i64 %dh, ptr %slot_dh
  %slot_pw = getelementptr %Field, ptr %job, i32 0, i32 4
  store i64 %pw, ptr %slot_pw
  %slot_ph = getelementptr %Field, ptr %job, i32 0, i32 5
  store i64 %ph, ptr %slot_ph
  %slot_sx = getelementptr %Field, ptr %job, i32 0, i32 6
  store float %sx, ptr %slot_sx
  %slot_sy = getelementptr %Field, ptr %job, i32 0, i32 7
  store float %sy, ptr %slot_sy
  %slot_t = getelementptr %Field, ptr %job, i32 0, i32 8
  %slot_fx = getelementptr %Field, ptr %job, i32 0, i32 9
  %slot_fy = getelementptr %Field, ptr %job, i32 0, i32 10
  %slot_d2 = getelementptr %Field, ptr %job, i32 0, i32 11
  store ptr %d2, ptr %slot_d2
  %slot_d1 = getelementptr %Field, ptr %job, i32 0, i32 12
  store ptr %d1, ptr %slot_d1
  %slot_d0 = getelementptr %Field, ptr %job, i32 0, i32 13
  store ptr %d0, ptr %slot_d0
  %slot_y = getelementptr %Field, ptr %job, i32 0, i32 14
  store ptr %y, ptr %slot_y
  %slot_u = getelementptr %Field, ptr %job, i32 0, i32 15
  store ptr %u, ptr %slot_u
  %slot_v = getelementptr %Field, ptr %job, i32 0, i32 16
  store ptr %v, ptr %slot_v
  %prevp0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %curp0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 16
  %prev0 = load ptr, ptr %prevp0
  %bytes0 = mul i64 %nsrc, 24
  %prevp1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %curp1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %prev1 = load ptr, ptr %prevp1
  %bytes1 = mul i64 %nsrc, 48
  %prevp2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %curp2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %prev2 = load ptr, ptr %prevp2
  %bytes2 = mul i64 %nsrc, 128
  %countp = getelementptr i32, ptr %hdr, i64 7
  %count32 = load i32, ptr %countp
  %count = zext i32 %count32 to i64
  %duration = mul i64 %count, %rate
  %storage = icmp ne ptr %arena, null
  %has_count = icmp ne i64 %count, 0
  %count_valid = or i1 %same, %has_count
  %pcm_opened = icmp ne ptr %pcm_fp, null
  %pcm_optional = xor i1 %has_op, true
  %audio_valid = or i1 %pcm_opened, %pcm_optional
  %initialized = icmp ne ptr %fbuf, null
  %buffers = and i1 %storage, %initialized
  %inputs_valid = and i1 %count_valid, %audio_valid
  %ready = and i1 %buffers, %inputs_valid
  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br i1 %ready, label %dec_loop, label %broken

dec_loop:
  %nout = phi i64 [ 0, %setup ], [ %emitted, %dec_next ]
  %fidx  = phi i64 [ 0, %setup ], [ %fidx_n, %dec_next ]
  %rh    = call i64 @fread(ptr %fbuf, i64 1, i64 16, ptr %fin)
  %got_h = icmp eq i64 %rh, 16
  br i1 %got_h, label %rd_pay, label %dec_done

rd_pay:
  %fh6   = getelementptr %Aaa10FrameHdr, ptr %fbuf, i32 0, i32 6
  %pb32  = load i32, ptr %fh6, align 1
  %pb64  = zext i32 %pb32 to i64
  %pay_p = getelementptr i8, ptr %fbuf, i64 16
  %fits = icmp ule i64 %pb64, 16777200
  br i1 %fits, label %read_payload, label %broken
read_payload:
  %rp    = call i64 @fread(ptr %pay_p, i64 1, i64 %pb64, ptr %fin)
  %got_p = icmp eq i64 %rp, %pb64
  br i1 %got_p, label %do_dec, label %broken

do_dec:
  %flen = add i64 16, %pb64
  %rc   = call i32 @decode_packet(ptr %ctx, ptr %fbuf, i64 %flen, float 0.2, i1 %custom)
  %ok_d = icmp eq i32 %rc, 0
  br i1 %ok_d, label %write_out, label %broken

write_out:
  br i1 %custom, label %prepare, label %native
native:
  call void @aaa_ctx_write_gbr_file(ptr %ctx, ptr %fout)
  %native_n = add i64 %nout, 1
  br label %audio
prepare:
  %cur0 = load ptr, ptr %curp0
  %cur1 = load ptr, ptr %curp1
  %cur2 = load ptr, ptr %curp2
  call void @aaa_field_fit(ptr %net, ptr %arena, ptr %prev0, ptr %cur0, i64 %sw2, i64 %sh2, i64 %fidx)
  %flagp = getelementptr i8, ptr %fbuf, i64 1
  %flags = load i8, ptr %flagp
  %motion = and i8 %flags, 2
  %flow = icmp ne i8 %motion, 0
  %px16 = getelementptr i16, ptr %pay_p, i64 0
  %rawx = load i16, ptr %px16, align 1
  %motionx = select i1 %flow, i16 %rawx, i16 0
  %unitsx = sitofp i16 %motionx to float
  %fx = fmul float %unitsx, 0.015625
  store float %fx, ptr %slot_fx
  %py16 = getelementptr i16, ptr %pay_p, i64 1
  %rawy = load i16, ptr %py16, align 1
  %motiony = select i1 %flow, i16 %rawy, i16 0
  %unitsy = sitofp i16 %motiony to float
  %fy = fmul float %unitsy, 0.015625
  store float %fy, ptr %slot_fy
  %now = mul i64 %fidx, %rate
  %fn = add i64 %fidx, 1
  %last = icmp eq i64 %fn, %count
  br label %schedule
schedule:
  %k = phi i64 [ %nout, %prepare ], [ %kn, %advance ]
  %tick = mul i64 %k, %step_ticks
  %due = icmp ule i64 %tick, %now
  %inside = icmp ult i64 %tick, %duration
  %tail = and i1 %last, %inside
  %emit = or i1 %due, %tail
  br i1 %emit, label %render, label %remember
render:
  ; A source frame at n closes ((n-1)/fps,n/fps]. Hold the final
  ; observation until the declared duration. Integer ticks never drift.
  %gap = sub i64 %now, %tick
  %left = select i1 %due, i64 %gap, i64 0
  %fraction = sub i64 %rate, %left
  %numerator = uitofp i64 %fraction to float
  %t = fdiv float %numerator, %df
  store float %t, ptr %slot_t
  %anchor = icmp eq i64 %left, 0
  %exact = and i1 %same_size, %anchor
  br i1 %exact, label %original, label %sample
original:
  call void @aaa_tp_run(ptr %pool, ptr @worker_vid_dec, ptr %ctx)
  call void @aaa_ctx_write_gbr_file(ptr %ctx, ptr %fout)
  br label %advance
sample:
  call void @aaa_tp_run(ptr %pool, ptr @field_grid, ptr %job)
  call void @aaa_tp_run(ptr %pool, ptr @field_synth, ptr %job)
  %wy = call i1 @field_plane(ptr %fout, ptr %y, i64 %dw, i64 %dh, i64 %pw)
  %wu = call i1 @field_plane(ptr %fout, ptr %u, i64 %dw, i64 %dh, i64 %pw)
  %wv = call i1 @field_plane(ptr %fout, ptr %v, i64 %dw, i64 %dh, i64 %pw)
  %wuv = and i1 %wu, %wv
  %written = and i1 %wy, %wuv
  br i1 %written, label %advance, label %broken
advance:
  %kn = add i64 %k, 1
  br label %schedule
remember:
  call void @llvm.memcpy.p0.p0.i64(ptr %arena, ptr %prev0, i64 %history, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %prev0, ptr %cur0, i64 %bytes0, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %prev1, ptr %cur1, i64 %bytes1, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %prev2, ptr %cur2, i64 %bytes2, i1 false)
  br label %audio
audio:
  %emitted = phi i64 [ %native_n, %native ], [ %k, %remember ]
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
  %pcm_ok = icmp eq i64 %wp, %ns
  br i1 %pcm_ok, label %dec_next, label %broken

dec_next:
  call void @aaa_ctx_swap_ref(ptr %ctx)
  %fidx_n = add i64 %fidx, 1
  br label %dec_loop

broken:
  br label %finish
dec_done:
  %clean = icmp eq i64 %rh, 0
  %matches = icmp eq i64 %count, %fidx
  %unknown = icmp eq i64 %count, 0
  %count_ok = or i1 %unknown, %matches
  ; An unpatched count permits streaming input, never an empty recording.
  %err_in = call i32 @ferror(ptr %fin)
  %read_ok = icmp eq i32 %err_in, 0
  %has_packet = icmp ne i64 %fidx, 0
  %end_ok = and i1 %clean, %read_ok
  %length_ok = and i1 %count_ok, %has_packet
  %complete = and i1 %end_ok, %length_ok
  br label %finish
finish:
  %success = phi i1 [ %complete, %dec_done ], [ false, %broken ]
  %total = phi i64 [ %nout, %dec_done ], [ 0, %broken ]
  call void @free(ptr %arena)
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
  %nff   = sitofp i64 %total to double
  %fps_m = fdiv double %nff, %dt
  %pr = call i32 (ptr, ...) @printf(ptr @.fmt_dec, i64 %total, i64 %dw, i64 %dh, double %fps_m, double %ldp, ptr %out_gbr)

  call void @free(ptr %fbuf)
  call void @aaa_ctx_destroy(ptr %ctx)
  %c1f = call i32 @fclose(ptr %fin)
  %err_y = call i32 @ferror(ptr %fout)
  %c2f = call i32 @fclose(ptr %fout)
  br i1 %pcm_opened, label %clp, label %ret0
clp:
  %c3f = call i32 @fclose(ptr %pcm_fp)
  br label %ret0
ret0:
  %pcm_status = phi i32 [ %c3f, %clp ], [ 0, %finish ]
  %close_status = or i32 %c2f, %pcm_status
  %io_status = or i32 %close_status, %err_y
  %closed = icmp eq i32 %io_status, 0
  %result = and i1 %closed, %success
  br i1 %result, label %ok, label %fail
ok:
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
define i32 @aaa_bench_file(ptr %in_gbr, i64 %w, i64 %h, i64 %frames, i64 %qp, i64 %threads) {
entry:
  %fin = call ptr @fopen(ptr %in_gbr, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %setup, label %fail
setup:
  %ctx  = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 30, i64 0, i64 0, i64 %threads, i64 1)
  %got  = call i32 @aaa_ctx_read_gbr_file(ptr %ctx, ptr %fin)
  %cf   = call i32 @fclose(ptr %fin)
  %fbuf = call ptr @calloc(i64 16777216, i64 1)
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
  %nb   = call i64 @aaa_encode_frame(ptr %ctx, ptr %fbuf, i64 16777216, i64 %ik64, float %qs, i64 0)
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
; Complete End-to-End AAA12 Training (Video + Audio + FiLM + GRU projection training + 3-Output P_psi)
; ---------------------------------------------------------------------------
declare i64 @aaa_checkpoint_step(i64)
declare i64 @aaa_checkpoint(i1, i64, i64, i64, i64, i64, i64, i64, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)

define i32 @aaa_train_file(ptr %in_gbr, i64 %w, i64 %h, i64 %steps, ptr %out_wpath, ptr %in_pcm, i64 %sr, i64 %ch) {
entry:
  %fin = call ptr @fopen(ptr %in_gbr, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %setup, label %fail
setup:
  %ctx  = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 30, i64 %sr, i64 %ch, i64 1, i64 1)
  %wt   = call ptr @aaa_ctx_get_weights(ptr %ctx)
  %grad = call ptr @calloc(i64 4096, i64 4)
  %da = alloca [8 x float], align 16
  %dv = alloca [8 x float], align 16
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
  %slack = call i64 @aaa_audio_plan(ptr %fin, ptr %pcm_fp, i64 %w, i64 %h, i64 %ch)
  %missing = icmp eq ptr %pcm_fp, null
  %failed = and i1 %has_p, %missing
  %invalid = icmp slt i64 %slack, 0
  %bad = or i1 %failed, %invalid
  br i1 %bad, label %cleanup, label %ready
ready:
  %aud_pf = udiv i64 %sr, 30
  %t0  = call double @aaa_now_sec()
  %pw2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 5
  %ph2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 6
  %pn2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 7
  %py  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 10
  %pu  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 11
  %pv  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 12
  %pz2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 13
  %pz1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 14
  %pz0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 15
  %php = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 17
  %phn = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 18
  %pz1p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 19
  %pz1n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 20
  %pz0p = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 21
  %pz0n = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 22
  %pq2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 23
  %pq1 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 24
  %pq0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 25
  %pza2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 27
  %pza0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 28
  %gv  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 36
  %ga  = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 37
  %w2  = load i64, ptr %pw2, align 8
  %h2  = load i64, ptr %ph2, align 8
  %n2  = load i64, ptr %pn2, align 8
  %n1  = shl i64 %n2, 2
  %n0  = shl i64 %n2, 4
  %w1  = shl i64 %w2, 1
  %y_b = load ptr, ptr %py,  align 8
  %u_b = load ptr, ptr %pu,  align 8
  %v_b = load ptr, ptr %pv,  align 8
  %z2  = load ptr, ptr %pz2, align 8
  %z1  = load ptr, ptr %pz1, align 8
  %z0  = load ptr, ptr %pz0, align 8
  %hp  = load ptr, ptr %php, align 8
  %hn  = load ptr, ptr %phn, align 8
  %z1p = load ptr, ptr %pz1p, align 8
  %z1n = load ptr, ptr %pz1n, align 8
  %z0p = load ptr, ptr %pz0p, align 8
  %z0n = load ptr, ptr %pz0n, align 8
  %q2  = load ptr, ptr %pq2, align 8
  %q1  = load ptr, ptr %pq1, align 8
  %q0  = load ptr, ptr %pq0, align 8
  %za2 = load ptr, ptr %pza2, align 8
  %za0 = load ptr, ptr %pza0, align 8
  %snapshot = alloca [4 x i64], align 8
  %cursor_p = getelementptr i64, ptr %snapshot, i64 1
  store i64 0, ptr %cursor_p
  %at = call i64 @aaa_checkpoint_step(i64 %steps)
  %previous = call i64 @aaa_checkpoint(i1 false, i64 %w, i64 %h, i64 %sr, i64 %ch, i64 %steps, i64 %n2, i64 %slack, ptr %fin, ptr %pcm_fp, ptr %wt, ptr %am, ptr %av, ptr %hp, ptr %z1p, ptr %z0p, ptr %snapshot)
  %loaded = icmp sge i64 %previous, 0
  %off = icmp eq i64 %at, 0
  %ahead = icmp sgt i64 %at, %previous
  %schedule = or i1 %off, %ahead
  %start_ok = and i1 %loaded, %schedule
  %first_step = add i64 %previous, 1
  %first_cursor = load i64, ptr %cursor_p
  br i1 %start_ok, label %train_lp, label %cleanup

train_lp:
  %st  = phi i64 [ %first_step, %ready ], [ %st_n, %advance_training ]
  %cursor = phi i64 [ %first_cursor, %ready ], [ %next_idx, %advance_training ]
  %got = call i32 @aaa_ctx_read_gbr_file(ptr %ctx, ptr %fin)
  %eof = icmp eq i32 %got, 0
  br i1 %eof, label %rewind_y, label %do_step
rewind_y:
  %has_pcm = icmp ne ptr %pcm_fp, null
  br i1 %has_pcm, label %rewind_pcm, label %restart
rewind_pcm:
  %sa = call i32 @fseek(ptr %pcm_fp, i64 0, i32 0)
  br label %restart
restart:
  %sy = call i32 @fseek(ptr %fin, i64 0, i32 0)
  %g2 = call i32 @aaa_ctx_read_gbr_file(ptr %ctx, ptr %fin)
  %read_ok = icmp ne i32 %g2, 0
  br i1 %read_ok, label %do_step, label %cleanup

do_step:
  %fidx = phi i64 [ %cursor, %train_lp ], [ 0, %restart ]
  %next_idx = add i64 %fidx, 1
  ; 1. 3-Scale Video + A->V FiLM analytical backprop + STE + Adam (1 : 2.2 : 4.5 scale ratio)
  ;    3-stage LR schedule: 0.007 (0..50%) -> 0.003 (50..80%) -> 0.001 (80..100%)
  %st_h1 = udiv i64 %steps, 2
  %st_h2 = mul i64 %steps, 4
  %st_80 = udiv i64 %st_h2, 5
  %in_s2 = icmp ugt i64 %st, %st_h1
  %in_s3 = icmp ugt i64 %st, %st_80
  %lr_a  = select i1 %in_s2, float 0.003, float 0.007
  %lr_v  = select i1 %in_s3, float 0.001, float %lr_a
  %qs2_t = fadd float 0.0, 0.10
  %qs1_t = fadd float 0.0, 0.22
  %qs0_t = fadd float 0.0, 0.45
  ; Match inference order. Reuse this exact snapshot for temporal training.
  call void @aaa10_video_enc_strip(ptr %y_b, ptr %u_b, ptr %v_b, ptr %wt, ptr %z2, ptr %z1, ptr %z0, i64 %w, i64 %h, i64 0, i64 %h2)
  call void @aaa10_pool_summary(ptr %z2, i64 %n2, i64 6, ptr %gv)
  ; 2. 2-Scale Audio + V->A FiLM analytical backprop + STE + Adam
  %hp_ok = icmp ne ptr %pcm_fp, null
  br i1 %hp_ok, label %step_aud, label %no_aud_st
step_aud:
  %pcm_b = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %valid = call i64 @aaa_read_audio(ptr %pcm_fp, ptr %pcm_b, i64 %ch, i64 %aud_pf, i64 %slack, i64 %fidx)
  %pcm_ok = icmp sge i64 %valid, 0
  br i1 %pcm_ok, label %validate_audio, label %cleanup
validate_audio:
  %nonempty = icmp ne i64 %valid, 0
  br i1 %nonempty, label %run_abp, label %no_aud_st
run_abp:
  call void @aaa10_audio_enc(ptr %pcm_b, ptr %gv, ptr %wt, ptr %za2, ptr %za0, i64 %valid, i64 %ch)
  %rounded = add i64 %valid, 7
  %na2_s = udiv i64 %rounded, 8
  call void @aaa10_pool_summary(ptr %za2, i64 %na2_s, i64 4, ptr %ga)
  ; Differentiate V loss through pooled audio, then the combined loss
  ; through pooled video. Replay video instead of storing an activation tape.
  %first = call float @aaa10_train_step_video(ptr %y_b, ptr %u_b, ptr %v_b, ptr %ga, ptr %wt, ptr %grad, i64 %w, i64 %h, float %qs2_t, float %qs1_t, float %qs0_t, float 0.0003, i64 3, ptr @zero_cross)
  call void @aaa10_pool_backward(ptr %wt, ptr %grad, ptr %ga, ptr %da, i64 1)
  %al_v = call float @aaa10_train_step_audio(ptr %pcm_b, ptr %gv, ptr %wt, ptr %grad, i64 %valid, i64 %ch, float 0.05, float 0.10, float 0.0002, ptr %da)
  call void @aaa10_pool_backward(ptr %wt, ptr %grad, ptr %gv, ptr %dv, i64 0)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.006, i64 %st)
  br label %step_bptt
no_aud_st:
  call void @llvm.memset.p0.i64(ptr %dv, i8 0, i64 32, i1 false)
  call void @llvm.memset.p0.i64(ptr %ga, i8 0, i64 32, i1 false)
  br label %step_bptt

step_bptt:
  %al_cur = phi float [ %al_v, %run_abp ], [ 0.0, %no_aud_st ]
  %vl = call float @aaa10_train_step_video(ptr %y_b, ptr %u_b, ptr %v_b, ptr %ga, ptr %wt, ptr %grad, i64 %w, i64 %h, float %qs2_t, float %qs1_t, float %qs0_t, float 0.0003, i64 3, ptr %dv)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float %lr_v, i64 %st)

  ; 3. Snapshot (t-1) on st%5==4, then on st%5==0 run consecutive frame predictor training + P_psi!
  %m5    = urem i64 %st, 5
  %do_sn = icmp eq i64 %m5, 4
  br i1 %do_sn, label %snap_prev, label %chk_bptt

snap_prev:
  %b2s = mul i64 %n2, 24
  %b1s = mul i64 %n1, 12
  %b0s = mul i64 %n0, 8
  call void @llvm.memcpy.p0.p0.i64(ptr %hp,  ptr %z2, i64 %b2s, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %z1p, ptr %z1, i64 %b1s, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %z0p, ptr %z0, i64 %b0s, i1 false)
  br label %skip_ent

chk_bptt:
  %do_e = icmp eq i64 %m5, 0
  br i1 %do_e, label %run_bptt_ent, label %skip_ent

run_bptt_ent:
  ; GRU projection training on (hp -> z2), (z1p -> z1), (z0p -> z0) after first snapshot
  %has_prev = icmp ne i64 %fidx, 0
  br i1 %has_prev, label %do_bptt, label %skip_bptt
do_bptt:
  %gl_v = call float @aaa10_train_step_gru_bptt(ptr %hp, ptr %z2, ptr %z1p, ptr %z1, ptr %z0p, ptr %z0, ptr %wt, ptr %grad, i64 %n2, i64 %n1, i64 %n0)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.005, i64 %st)
  ; Train P_psi on P-frame residuals across S2, S1, and S0 (is_inter = 1) using current multi-rate qstep
  call void @aaa10_gru_enc_s2(ptr %z2, ptr %ga, ptr %hp, ptr %hn, ptr %q2, ptr %wt, i64 0, i64 %n2, float %qs2_t, i64 0)
  call void @aaa10_rec_quant_enc(ptr %z1, ptr %z1p, ptr %z1n, ptr %q1, ptr %wt, i64 1492, i64 3, i64 0, i64 %n1, float %qs1_t, i64 0)
  call void @aaa10_rec_quant_enc(ptr %z0, ptr %z0p, ptr %z0n, ptr %q0, ptr %wt, i64 1495, i64 2, i64 0, i64 %n0, float %qs0_t, i64 0)
  %ep_v2 = call float @aaa10_train_step_entropy(ptr %q2, ptr %wt, ptr %grad, i64 %n2, i64 %w2, i64 6, i64 1)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.004, i64 %st)
  %ep_v1 = call float @aaa10_train_step_entropy(ptr %q1, ptr %wt, ptr %grad, i64 %n1, i64 %w1, i64 3, i64 1)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.004, i64 %st)
  %w0_t  = shl i64 %w2, 2
  %ep_v0 = call float @aaa10_train_step_entropy(ptr %q0, ptr %wt, ptr %grad, i64 %n0, i64 %w0_t, i64 2, i64 1)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.004, i64 %st)
  br label %do_ient
skip_bptt:
  br label %do_ient

do_ient:
  %gl_cur = phi float [ %gl_v, %do_bptt ], [ 0.0, %skip_bptt ]
  ; Train P_psi on I-frame latents across S2, S1, and S0 (is_inter = 0) & save snapshot for next predictor
  call void @aaa10_gru_enc_s2(ptr %z2, ptr %ga, ptr %hp, ptr %hn, ptr %q2, ptr %wt, i64 0, i64 %n2, float %qs2_t, i64 1)
  call void @aaa10_rec_quant_enc(ptr %z1, ptr %z1p, ptr %z1n, ptr %q1, ptr %wt, i64 1492, i64 3, i64 0, i64 %n1, float %qs1_t, i64 1)
  call void @aaa10_rec_quant_enc(ptr %z0, ptr %z0p, ptr %z0n, ptr %q0, ptr %wt, i64 1495, i64 2, i64 0, i64 %n0, float %qs0_t, i64 1)
  %ei_v  = call float @aaa10_train_step_entropy(ptr %q2, ptr %wt, ptr %grad, i64 %n2, i64 %w2, i64 6, i64 0)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.004, i64 %st)
  %ei_v1 = call float @aaa10_train_step_entropy(ptr %q1, ptr %wt, ptr %grad, i64 %n1, i64 %w1, i64 3, i64 0)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.004, i64 %st)
  %w0_i  = shl i64 %w2, 2
  %ei_v0 = call float @aaa10_train_step_entropy(ptr %q0, ptr %wt, ptr %grad, i64 %n0, i64 %w0_i, i64 2, i64 0)
  call void @aaa10_adam_step(ptr %wt, ptr %grad, ptr %am, ptr %av, float 0.004, i64 %st)
  ; Snapshot current z2, z1, z0 into hp, z1p, z0p for next predictor step
  %b2 = mul i64 %n2, 24
  %b1 = mul i64 %n1, 12
  %b0 = mul i64 %n0, 8
  call void @llvm.memcpy.p0.p0.i64(ptr %hp,  ptr %z2, i64 %b2, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %z1p, ptr %z1, i64 %b1, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %z0p, ptr %z0, i64 %b0, i1 false)

  %tn  = call double @aaa_now_sec()
  %dt  = fsub double %tn, %t0
  %vld = fpext float %vl to double
  %ald = fpext float %al_cur to double
  %gld = fpext float %gl_cur to double
  %end = fpext float %ei_v to double
  %pr  = call i32 (ptr, ...) @printf(ptr @.fmt_trn, i64 %st, i64 %steps, double %vld, double %ald, double %gld, double %end, double %dt)
  br label %train_next

skip_ent:
  br label %train_next

train_next:
  %due = icmp eq i64 %at, %st
  br i1 %due, label %write_state, label %advance_training
write_state:
  store i64 %st, ptr %snapshot
  store i64 %next_idx, ptr %cursor_p
  %saved_step = call i64 @aaa_checkpoint(i1 true, i64 %w, i64 %h, i64 %sr, i64 %ch, i64 %steps, i64 %n2, i64 %slack, ptr %fin, ptr %pcm_fp, ptr %wt, ptr %am, ptr %av, ptr %hp, ptr %z1p, ptr %z0p, ptr %snapshot)
  %state_ok = icmp eq i64 %saved_step, %st
  br i1 %state_ok, label %advance_training, label %cleanup
advance_training:
  %st_n = add i64 %st, 1
  %done = icmp eq i64 %st, %steps
  br i1 %done, label %save_w, label %train_lp

save_w:
  %fw   = call ptr @fopen(ptr %out_wpath, ptr @.m_wb)
  %ok_w = icmp ne ptr %fw, null
  br i1 %ok_w, label %do_save, label %cleanup
do_save:
  %count_ok = call i1 @write_complete_model(ptr %fw, ptr %wt)
  %cw = call i32 @fclose(ptr %fw)
  %close_ok = icmp eq i32 %cw, 0
  %saved = and i1 %count_ok, %close_ok
  br i1 %saved, label %report, label %cleanup
report:
  %pd = call i32 (ptr, ...) @printf(ptr @.fmt_trd, ptr %out_wpath)
  br label %cleanup

cleanup:
  %success = phi i1 [ false, %step_aud ], [ false, %t_start ], [ false, %ready ], [ false, %write_state ], [ false, %restart ], [ false, %save_w ], [ false, %do_save ], [ true, %report ]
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
  br i1 %success, label %done_train, label %fail
done_train:
  ret i32 0
fail:
  %pe = call i32 (ptr, ...) @printf(ptr @.fmt_err)
  ret i32 1
}
declare void @aaa10_audio_activity(ptr, i64, ptr)
declare void @aaa10_audio_condition(ptr, ptr)

; Measure the learned response with neutral visual conditioning, before
; the first full frame selects its joint origin. A pipe is never consumed.
define private i1 @condition_audio(ptr %ctx, ptr %fp, i64 %ch, i64 %nominal, i64 %slack, i64 %frames, i1 %enabled) {
entry:
  %has = icmp ne ptr %fp, null
  %run = and i1 %enabled, %has
  br i1 %run, label %seek, label %done
seek:
  %s = call i32 @fseek(ptr %fp, i64 0, i32 0)
  %seekable = icmp eq i32 %s, 0
  br i1 %seekable, label %prepare, label %done
prepare:
  %stats = alloca [5 x double], align 8
  call void @llvm.memset.p0.i64(ptr %stats, i8 0, i64 40, i1 false)
  %pcm = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %w = call ptr @aaa_ctx_get_weights(ptr %ctx)
  %gv = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 36
  %p2 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 27
  %p0 = getelementptr %AaaCtx, ptr %ctx, i32 0, i32 28
  %z2 = load ptr, ptr %p2
  %z0 = load ptr, ptr %p0
  br label %read
read:
  %i = phi i64 [ 0, %prepare ], [ %next, %analyze ]
  %n = call i64 @aaa_read_audio(ptr %fp, ptr %pcm, i64 %ch, i64 %nominal, i64 %slack, i64 %i)
  %error_read = icmp slt i64 %n, 0
  br i1 %error_read, label %error_pcm, label %check_pcm
error_pcm:
  ret i1 false
check_pcm:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %finish, label %analyze
analyze:
  call void @aaa10_audio_enc(ptr %pcm, ptr %gv, ptr %w, ptr %z2, ptr %z0, i64 %n, i64 %ch)
  %round = add i64 %n, 7
  %tokens = lshr i64 %round, 3
  call void @aaa10_audio_activity(ptr %z2, i64 %tokens, ptr %stats)
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, %frames
  br i1 %more, label %read, label %finish
finish:
  %err = call i32 @ferror(ptr %fp)
  %back = call i32 @fseek(ptr %fp, i64 0, i32 0)
  %error = or i32 %err, %back
  %ok = icmp eq i32 %error, 0
  call void @aaa10_audio_condition(ptr %w, ptr %stats)
  ret i1 %ok
done:
  ret i1 true
}

; A full element count alone cannot rule out a sticky I/O error. Do not
; keep encoding after a failed model prefix or finalize a partial rewrite.
define private i1 @write_complete_model(ptr %fp, ptr %model) {
  %written = call i64 @fwrite(ptr %model, i64 4, i64 4096, ptr %fp)
  %whole = icmp eq i64 %written, 4096
  %err = call i32 @ferror(ptr %fp)
  %clear = icmp eq i32 %err, 0
  %ok = and i1 %whole, %clear
  ret i1 %ok
}
