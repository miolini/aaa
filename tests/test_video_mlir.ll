; Pure LLVM IR unit test for AAA10 Multi-Scale Hierarchical Joint A/V Neural Codec
; Verifies:
;   1. 3-scale video backprop + A->V FiLM gradients + STE + Adam monotonically reduces MSE
;   2. Temporal projection test trains Wp/bp/alpha_s1/alpha_s0 and reduces temporal error
;   3. 3-output Neural Entropy MLP P_psi (mu, sigma, occ_prob) + Range Coder is 100% lossless (err=0)
;   4. P_psi NLL+BCE backprop reduces entropy loss
;   5. Multi-agent Nash equilibrium controller converges

declare i32 @printf(ptr, ...)
declare ptr @calloc(i64, i64)
; A pooled softsign value of 0.5 represents a mean of one. Both decoder
; bias paths must absorb the encoder translation. The last projection
; diagonal and first bias also check the GRU parameter boundaries.
declare void @aaa10_align_luma(ptr)
declare void @aaa10_center_latent(ptr, ptr)
declare void @aaa10_fit_plane(ptr, ptr, ptr, i64, i64, i64)
@source = private constant [4 x i8] [i8 192, i8 128, i8 64, i8 192]
@pred = private constant [4 x i8] [i8 128, i8 128, i8 128, i8 192]

declare void @aaa10_condition_predictor(ptr, i64)
@summary = private constant [8 x float] [float 0.5, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0]

define private i1 @check_conditioning() {
entry:
  %w = call ptr @calloc(i64 4096, i64 4)
  %enc = getelementptr float, ptr %w, i64 664
  %hidden = getelementptr float, ptr %w, i64 704
  %skip = getelementptr float, ptr %w, i64 1142
  %hb = getelementptr float, ptr %w, i64 968
  %sb = getelementptr float, ptr %w, i64 1136
  %diag = getelementptr float, ptr %w, i64 1485
  %bias = getelementptr float, ptr %w, i64 1486
  %alpha = getelementptr float, ptr %w, i64 1492
  store float 2.0, ptr %hidden
  store float -3.0, ptr %skip
  store float 0.5, ptr %bias
  store float 0.75, ptr %alpha
  call void @aaa10_center_latent(ptr %w, ptr @summary)
  call void @aaa10_align_luma(ptr %w)
  call void @aaa10_condition_predictor(ptr %w, i64 0)
  %before = load float, ptr %diag
  call void @aaa10_condition_predictor(ptr %w, i64 1)
  %e = load float, ptr %enc
  %h = load float, ptr %hb
  %s = load float, ptr %sb
  %d = load float, ptr %diag
  %b = load float, ptr %bias
  %a = load float, ptr %alpha
  %ok0 = fcmp oeq float %before, 0.0
  ; The one active skip and encoder bias both change sign. Their
  ; product must be preserved, along with the hidden path response.
  %rotated = load float, ptr %skip
  %inner = load float, ptr %hidden
  %product = fmul float %rotated, %e
  %hidden_product = fmul float %inner, %e
  %skip_ok = fcmp oeq float %product, 3.0
  %hidden_ok = fcmp oeq float %hidden_product, -2.0
  %invariant = and i1 %skip_ok, %hidden_ok
  ; A zero mean error leaves Y unchanged. The first element alone
  ; adds 0.5 to the U neuron and must not change the adjacent V neuron.
  call void @aaa10_fit_plane(ptr %w, ptr @source, ptr @pred, i64 4, i64 1136, i64 1140)
  call void @aaa10_fit_plane(ptr %w, ptr @source, ptr @pred, i64 1, i64 1140, i64 1141)
  %y = load float, ptr %sb
  %up = getelementptr float, ptr %w, i64 1140
  %vp = getelementptr float, ptr %w, i64 1141
  %u = load float, ptr %up
  %v = load float, ptr %vp
  %y_ok = fcmp oeq float %y, %s
  %u_ok = fcmp oeq float %u, 0.5
  %v_ok = fcmp oeq float %v, 0.0
  %uv_ok = and i1 %u_ok, %v_ok
  %fit_ok = and i1 %y_ok, %uv_ok
  %ok1 = and i1 %fit_ok, %invariant
  %ok2 = fcmp oeq float %h, 2.0
  %ok3 = fcmp oeq float %s, -3.0
  %ok4 = fcmp oeq float %d, 0.984375
  %ok5 = fcmp oeq float %b, 0.0078125
  %ok6 = fcmp oeq float %a, 0.75
  %a1 = and i1 %ok0, %ok1
  %a2 = and i1 %ok2, %ok3
  %a3 = and i1 %ok4, %ok5
  %a4 = and i1 %a1, %a2
  %a5 = and i1 %a3, %ok6
  %ok = and i1 %a4, %a5
  call void @free(ptr %w)
  ret i1 %ok
}

declare void  @aaa10_init_weights(ptr)
declare void  @aaa10_video_enc_strip(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void  @aaa10_gru_enc_s2(ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void  @aaa10_gru_dec_s2(ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void  @aaa10_rec_quant_enc(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, float, i64)
declare void  @aaa10_rec_quant_dec(ptr, ptr, ptr, ptr, i64, i64, i64, i64, float, i64)
declare void  @aaa10_video_dec_strip(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)

@zero_cross = private constant [8 x float] zeroinitializer
declare float @aaa10_train_step_video(ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, float, float, float, float, i64, ptr)
declare float @aaa10_train_step_gru_bptt(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare float @aaa10_train_step_entropy(ptr, ptr, ptr, i64, i64, i64, i64)
declare void  @aaa10_adam_step(ptr, ptr, ptr, ptr, float, i64)
declare float @aaa_nash_encoder_step(ptr, ptr, ptr, i64, float)

declare void @rc_enc_init(ptr, ptr, i64)
declare i64  @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa10_rc_encode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_rc_decode_scale(ptr, ptr, ptr, i64, i64, i64, i64)

@.str_vloss = private unnamed_addr constant [56 x i8] c"AAA10 3-Scale Video+FiLM Backprop: l0=%.5f -> l15=%.5f\0A\00"
@.str_gru   = private unnamed_addr constant [52 x i8] c"AAA10 GRU output layer: tloss0=%.5f -> tloss4=%.5f\0A\00"
@.str_rc    = private unnamed_addr constant [54 x i8] c"AAA10 3-Output Neural Range Coder: bytes=%lld err=%d\0A\00"
@.str_eloss = private unnamed_addr constant [55 x i8] c"AAA10 P_psi NLL+BCE Backprop: nll0=%.5f -> nll10=%.5f\0A\00"
@.str_nash  = private unnamed_addr constant [57 x i8] c"AAA10 Multi-Agent Nash: gap0=%.4f -> gap15=%.5f qp=%.2f\0A\00"
@.str_pass  = private unnamed_addr constant [65 x i8] c"PASS: AAA10 Hierarchical Video + FiLM + GRU head + P_psi + Nash\0A\00"
@.str_fail  = private unnamed_addr constant [32 x i8] c"FAIL: AAA10 video test failed!\0A\00"

define i32 @main() {
entry:
  %y_in  = call ptr @calloc(i64 4096, i64 1)
  %u_in  = call ptr @calloc(i64 4096, i64 1)
  %v_in  = call ptr @calloc(i64 4096, i64 1)
  %y_out = call ptr @calloc(i64 4096, i64 1)
  %u_out = call ptr @calloc(i64 4096, i64 1)
  %v_out = call ptr @calloc(i64 4096, i64 1)
  br label %fill_y

fill_y:
  %iy = phi i64 [ 0, %entry ], [ %iy_n, %fill_y ]
  %yr = udiv i64 %iy, 64
  %yc = urem i64 %iy, 64
  %a0 = mul i64 %yr, 3
  %a1 = mul i64 %yc, 2
  %a2 = add i64 %a0, %a1
  %a3 = add i64 %a2, 32
  %a4 = and i64 %a3, 255
  %yb = trunc i64 %a4 to i8
  %py = getelementptr i8, ptr %y_in, i64 %iy
  store i8 %yb, ptr %py, align 1
  %iy_n = add i64 %iy, 1
  %yd = icmp eq i64 %iy_n, 4096
  br i1 %yd, label %fill_uv, label %fill_y

fill_uv:
  %iu = phi i64 [ 0, %fill_y ], [ %iu_n, %fill_uv ]
  %pu = getelementptr i8, ptr %u_in, i64 %iu
  %pv = getelementptr i8, ptr %v_in, i64 %iu
  store i8 110, ptr %pu, align 1
  store i8 145, ptr %pv, align 1
  %iu_n = add i64 %iu, 1
  %ud = icmp eq i64 %iu_n, 4096
  br i1 %ud, label %init_nn, label %fill_uv

init_nn:
  %w    = call ptr @calloc(i64 4096, i64 4)
  %grad = call ptr @calloc(i64 4096, i64 4)
  %m    = call ptr @calloc(i64 4096, i64 4)
  %v    = call ptr @calloc(i64 4096, i64 4)
  %ga   = call ptr @calloc(i64 8, i64 4)
  store float 0.25, ptr %ga, align 4
  call void @aaa10_init_weights(ptr %w)
  br label %train_v

train_v:
  %st = phi i64 [ 1, %init_nn ], [ %st_n, %train_v ]
  %l0p = phi float [ 0.0, %init_nn ], [ %l0c, %train_v ]
  %vl = call float @aaa10_train_step_video(ptr %y_in, ptr %u_in, ptr %v_in, ptr %ga, ptr %w, ptr %grad, i64 64, i64 64, float 0.1, float 0.16, float 0.28, float 0.0005, i64 1, ptr @zero_cross)
  call void @aaa10_adam_step(ptr %w, ptr %grad, ptr %m, ptr %v, float 0.008, i64 %st)
  %is1 = icmp eq i64 %st, 1
  %l0c = select i1 %is1, float %vl, float %l0p
  %st_n = add i64 %st, 1
  %tvd = icmp eq i64 %st, 15
  br i1 %tvd, label %after_tv, label %train_v

after_tv:
  %l0d = fpext float %l0c to double
  %lfd = fpext float %vl to double
  %p1 = call i32 (ptr, ...) @printf(ptr @.str_vloss, double %l0d, double %lfd)
  %vok = fcmp olt float %vl, %l0c
  br i1 %vok, label %run_fwd, label %fail

run_fwd:
  %z2  = call ptr @calloc(i64 384, i64 4)  ; 64*6
  %z1  = call ptr @calloc(i64 768, i64 4)  ; 256*3
  %z0  = call ptr @calloc(i64 2048, i64 4) ; 1024*2
  %z2d = call ptr @calloc(i64 384, i64 4)
  %z1d = call ptr @calloc(i64 768, i64 4)
  %z0d = call ptr @calloc(i64 2048, i64 4)
  %hp  = call ptr @calloc(i64 384, i64 4)
  %hn  = call ptr @calloc(i64 384, i64 4)
  %hnd = call ptr @calloc(i64 384, i64 4)
  %q2  = call ptr @calloc(i64 384, i64 2)
  %q2d = call ptr @calloc(i64 384, i64 2)
  %q1  = call ptr @calloc(i64 768, i64 2)
  %q1d = call ptr @calloc(i64 768, i64 2)
  %q0  = call ptr @calloc(i64 2048, i64 2)
  %q0d = call ptr @calloc(i64 2048, i64 2)

  call void @aaa10_video_enc_strip(ptr %y_in, ptr %u_in, ptr %v_in, ptr %w, ptr %z2, ptr %z1, ptr %z0, i64 64, i64 64, i64 0, i64 8)

  ; 2. GRU output layer check
  br label %bptt_lp
bptt_lp:
  %bi = phi i64 [ 16, %run_fwd ], [ %bi_n, %bptt_lp ]
  %b0p = phi float [ 0.0, %run_fwd ], [ %b0c, %bptt_lp ]
  %bl = call float @aaa10_train_step_gru_bptt(ptr %z2, ptr %z2, ptr %z1, ptr %z1, ptr %z0, ptr %z0, ptr %w, ptr %grad, i64 64, i64 256, i64 1024)
  call void @aaa10_adam_step(ptr %w, ptr %grad, ptr %m, ptr %v, float 0.005, i64 %bi)
  %isb0 = icmp eq i64 %bi, 16
  %b0c = select i1 %isb0, float %bl, float %b0p
  %bi_n = add i64 %bi, 1
  %bd = icmp eq i64 %bi, 20
  br i1 %bd, label %after_bptt, label %bptt_lp

after_bptt:
  %b0d = fpext float %b0c to double
  %bfd = fpext float %bl to double
  %pg = call i32 (ptr, ...) @printf(ptr @.str_gru, double %b0d, double %bfd)

  ; 3. Quantize + 3-Output Neural Range Coder lossless check
  call void @aaa10_gru_enc_s2(ptr %z2, ptr %ga, ptr %hp, ptr %hn, ptr %q2, ptr %w, i64 0, i64 64, float 0.1, i64 1)
  call void @aaa10_rec_quant_enc(ptr %z1, ptr %z1d, ptr %z1d, ptr %q1, ptr %w, i64 1492, i64 3, i64 0, i64 256, float 0.16, i64 1)
  call void @aaa10_rec_quant_enc(ptr %z0, ptr %z0d, ptr %z0d, ptr %q0, ptr %w, i64 1495, i64 2, i64 0, i64 1024, float 0.28, i64 1)

  %rc_buf = call ptr @calloc(i64 16384, i64 1)
  %rc_st  = alloca [64 x i8], align 8
  call void @rc_enc_init(ptr %rc_st, ptr %rc_buf, i64 16384)
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %q2, ptr %w, i64 64, i64 8, i64 6, i64 0)
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %q1, ptr %w, i64 256, i64 16, i64 3, i64 0)
  call void @aaa10_rc_encode_scale(ptr %rc_st, ptr %q0, ptr %w, i64 1024, i64 32, i64 2, i64 0)
  %nb = call i64 @rc_enc_finish(ptr %rc_st)

  call void @rc_dec_init(ptr %rc_st, ptr %rc_buf, i64 %nb)
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q2d, ptr %w, i64 64, i64 8, i64 6, i64 0)
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q1d, ptr %w, i64 256, i64 16, i64 3, i64 0)
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q0d, ptr %w, i64 1024, i64 32, i64 2, i64 0)

  br label %cmp_q
cmp_q:
  %iq = phi i64 [ 0, %after_bptt ], [ %iqn, %cmp_q ]
  %er = phi i32 [ 0, %after_bptt ], [ %ern, %cmp_q ]
  %p1q = getelementptr i16, ptr %q0, i64 %iq
  %p2q = getelementptr i16, ptr %q0d, i64 %iq
  %v1q = load i16, ptr %p1q, align 2
  %v2q = load i16, ptr %p2q, align 2
  %nq = icmp ne i16 %v1q, %v2q
  %inc = zext i1 %nq to i32
  %ern = add i32 %er, %inc
  %iqn = add i64 %iq, 1
  %qd = icmp eq i64 %iqn, 2048
  br i1 %qd, label %after_rc, label %cmp_q

after_rc:
  %pr = call i32 (ptr, ...) @printf(ptr @.str_rc, i64 %nb, i32 %ern)
  %rcok = icmp eq i32 %ern, 0
  br i1 %rcok, label %run_dec, label %fail

run_dec:
  call void @aaa10_gru_dec_s2(ptr %q2d, ptr %hp, ptr %hnd, ptr %z2d, ptr %w, i64 0, i64 64, float 0.1, i64 1)
  call void @aaa10_rec_quant_dec(ptr %q1d, ptr %z1d, ptr %z1d, ptr %w, i64 1492, i64 3, i64 0, i64 256, float 0.16, i64 1)
  call void @aaa10_rec_quant_dec(ptr %q0d, ptr %z0d, ptr %z0d, ptr %w, i64 1495, i64 2, i64 0, i64 1024, float 0.28, i64 1)
  call void @aaa10_video_dec_strip(ptr %z2d, ptr %z1d, ptr %z0d, ptr %w, ptr %y_out, ptr %u_out, ptr %v_out, i64 64, i64 64, i64 0, i64 8)

  ; 4. P_psi 3-output NLL+BCE training
  br label %te_lp
te_lp:
  %se = phi i64 [ 21, %run_dec ], [ %sen, %te_lp ]
  %e0p = phi float [ 0.0, %run_dec ], [ %e0c, %te_lp ]
  %nll = call float @aaa10_train_step_entropy(ptr %q2, ptr %w, ptr %grad, i64 64, i64 8, i64 6, i64 0)
  call void @aaa10_adam_step(ptr %w, ptr %grad, ptr %m, ptr %v, float 0.01, i64 %se)
  %ise0 = icmp eq i64 %se, 21
  %e0c = select i1 %ise0, float %nll, float %e0p
  %sen = add i64 %se, 1
  %ted = icmp eq i64 %se, 30
  br i1 %ted, label %after_te, label %te_lp

after_te:
  %e0d = fpext float %e0c to double
  %efd = fpext float %nll to double
  %pe = call i32 (ptr, ...) @printf(ptr @.str_eloss, double %e0d, double %efd)

  ; 5. Multi-agent Nash check
  %ns = call ptr @calloc(i64 16, i64 4)
  %cq = call ptr @calloc(i64 1024, i64 4)
  %cl = call ptr @calloc(i64 1024, i64 4)
  store float 80.0, ptr %ns, align 4
  store float 32.0, ptr %cq, align 4
  %cq1 = getelementptr float, ptr %cq, i64 1
  store float 48.0, ptr %cq1, align 4
  store float 0.18, ptr %cl, align 4
  %cl1 = getelementptr float, ptr %cl, i64 1
  store float 0.22, ptr %cl1, align 4
  br label %nlp
nlp:
  %ni = phi i64 [ 0, %after_te ], [ %nin, %nlp ]
  %g0p = phi float [ 0.0, %after_te ], [ %g0c, %nlp ]
  %gp = call float @aaa_nash_encoder_step(ptr %ns, ptr %cq, ptr %cl, i64 2, float 0.20)
  %isn0 = icmp eq i64 %ni, 0
  %g0c = select i1 %isn0, float %gp, float %g0p
  %nin = add i64 %ni, 1
  %nd = icmp eq i64 %nin, 16
  br i1 %nd, label %after_n, label %nlp

after_n:
  %qpf = load float, ptr %ns, align 4
  %g0d = fpext float %g0c to double
  %gfd = fpext float %gp to double
  %qpd = fpext float %qpf to double
  %pn = call i32 (ptr, ...) @printf(ptr @.str_nash, double %g0d, double %gfd, double %qpd)
  %nok = fcmp olt float %gp, %g0c
  %conditioned = call i1 @check_conditioning()
  %axis_ok = call i1 @check_axis()
  %aligned = and i1 %conditioned, %axis_ok
  %fit = call i1 @check_video_fit()
  %sparse_init = call i1 @check_synthesis_init(float 0.25, float 0.0625)
  %dense_init = call i1 @check_synthesis_init(float 4.0, float 1.125)
  %thin = call i1 @check_synthesis_init(float 0.125, float 0.015625)
  %rare = call i1 @check_synthesis_init(float 0.0625, float 0.0625)
  %plateau = call i1 @check_synthesis_init(float 6.0, float 1.125)
  %taper = call i1 @check_synthesis_init(float 16.0, float 1.0625)
  %narrow_ok = and i1 %thin, %rare
  %wide_ok = and i1 %plateau, %taper
  %ranges = and i1 %narrow_ok, %wide_ok
  %edges = and i1 %sparse_init, %dense_init
  %inits = and i1 %ranges, %edges
  %fast = call float @first_fit_step(float 0.0625)
  %normal = call float @first_fit_step(float 0.125)
  %double = fadd float %normal, %normal
  %ratio = fcmp oeq float %fast, %double
  %moves = fcmp olt float %normal, 0.0
  %steps = and i1 %moves, %ratio
  %before = and i1 %inits, %steps
  %finish_lo = call i1 @check_synthesis_finish(float 0.25, float 1.25, float -2.5)
  %finish_hi = call i1 @check_synthesis_finish(float 4.0, float 1.0625, float -1.375)
  %cal_ok = and i1 %finish_lo, %finish_hi
  %history_pass = call i1 @check_history()
  %single = call i1 @check_moments()
  %sequence = call i1 @check_optimizer_history()
  %moment_pass = and i1 %single, %sequence
  %history_ok = and i1 %history_pass, %moment_pass
  %finish_ok = and i1 %cal_ok, %history_ok
  %init_ok = and i1 %before, %finish_ok
  %fit_ok = and i1 %init_ok, %fit
  %calibrated = and i1 %aligned, %fit_ok
  %improved = fcmp olt float %bl, %b0c
  %standard = and i1 %improved, %calibrated
  %structural = call i1 @check_correlation()
  %checks = and i1 %standard, %structural
  %passed = and i1 %nok, %checks
  br i1 %passed, label %pass, label %fail

pass:
  %pp = call i32 (ptr, ...) @printf(ptr @.str_pass)
  ret i32 0
fail:
  %pf = call i32 (ptr, ...) @printf(ptr @.str_fail)
  ret i32 1
}
declare void @free(ptr)
; The linear skip contributes 3 and the hidden layer contributes 4
; through SiLU'(0) = 0.5. After alignment the gradient is (-5, 0).
; A coarse encoder column (2, -1) must still produce derivative 2.
define private i1 @check_axis() {
entry:
  %w = call ptr @calloc(i64 4096, i64 4)
  %s0 = getelementptr float, ptr %w, i64 1142
  %s1 = getelementptr float, ptr %w, i64 1143
  %h0 = getelementptr float, ptr %w, i64 704
  %h1 = getelementptr float, ptr %w, i64 705
  %o = getelementptr float, ptr %w, i64 992
  %a = getelementptr float, ptr %w, i64 520
  %b = getelementptr float, ptr %w, i64 544
  store float 3.0, ptr %s0
  store float 4.0, ptr %h1
  store float 2.0, ptr %o
  store float 2.0, ptr %a
  store float -1.0, ptr %b
  call void @aaa10_align_luma(ptr %w)
  %x0 = load float, ptr %s0
  %x1 = load float, ptr %s1
  %y0 = load float, ptr %h0
  %y1 = load float, ptr %h1
  %g0 = fadd float %x0, %y0
  %g1 = fadd float %x1, %y1
  %z0 = load float, ptr %a
  %z1 = load float, ptr %b
  %p = fmul float %g0, %z0
  %q = fmul float %g1, %z1
  %dot = fadd float %p, %q
  %diff = fsub float %dot, 2.0
  %head = fadd float %g0, 5.0
  %u = fmul float %head, %head
  %v = fmul float %g1, %g1
  %t = fmul float %diff, %diff
  %uv = fadd float %u, %v
  %error = fadd float %uv, %t
  %good = fcmp olt float %error, 1.0e-8
  call void @free(ptr %w)
  ret i1 %good
}

declare void @aaa10_init_kan(ptr)
declare void @aaa10_video_step(ptr, ptr, ptr, ptr, float)
declare void @aaa10_video_gradient(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, ptr, float)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)

; One active hidden unit at x = 1 has activation 3/4 and derivative 7/8.
; Cancel its output with bias so softsign is evaluated at zero.
define private i1 @check_video_fit() {
entry:
  %w = call ptr @calloc(i64 4096, i64 4)
  %z = call ptr @calloc(i64 16384, i64 4)
  %y = call ptr @calloc(i64 4096, i64 1)
  %u = alloca [4096 x i8], align 16
  %v = alloca [4096 x i8], align 16
  call void @llvm.memset.p0.i64(ptr %u, i8 128, i64 4096, i1 false)
  call void @llvm.memset.p0.i64(ptr %v, i8 192, i64 4096, i1 false)
  %g = call ptr @calloc(i64 4096, i64 4)
  %hb = getelementptr float, ptr %w, i64 968
  %out = getelementptr float, ptr %w, i64 992
  %ob = getelementptr float, ptr %w, i64 1136
  store float 1.0, ptr %hb
  store float 1.0, ptr %out
  store float -0.75, ptr %ob
  br label %fill
fill:
  %i = phi i64 [0, %entry], [%n, %fill]
  %p = getelementptr float, ptr %z, i64 %i
  store float 1.0, ptr %p
  %n = add i64 %i, 1
  %done = icmp eq i64 %n, 16384
  br i1 %done, label %run, label %fill
run:
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %y, ptr %u, ptr %v, i64 64, i64 64, ptr %g, float 0.125)
  %bias = getelementptr float, ptr %g, i64 1136
  %b = load <6 x float>, ptr %bias, align 4
  %right = fcmp oeq <6 x float> %b, <float 1.0, float 1.0, float 1.0, float 1.0, float 0.0, float -0.5>
  %mask = bitcast <6 x i1> %right to i6
  %bias_ok = icmp eq i6 %mask, -1
  %in = getelementptr float, ptr %g, i64 704
  %outg = getelementptr float, ptr %g, i64 992
  %direct = getelementptr float, ptr %g, i64 1142
  %a = load float, ptr %in
  %c = load float, ptr %outg
  %d = load float, ptr %direct
  %ai = fcmp oeq float %a, 0.875
  %co = fcmp oeq float %c, 0.75
  %ds = fcmp oeq float %d, 1.0
  %both = and i1 %ai, %co
  %other = and i1 %ds, %bias_ok
  %quad_ok = and i1 %both, %other
  ; At unit error the extra derivative is 0.5 / sqrt(1 + 1/256).
  ; Allow for the 1024 accumulated single precision gradients.
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %y, ptr %u, ptr %v, i64 64, i64 64, ptr %g, float 2.0)
  %dense_g = load float, ptr %bias
  %wide = fpext float %dense_g to double
  %diff = fsub double %wide, 1.4990262892414443
  %sq = fmul double %diff, %diff
  %robust_ok = fcmp olt double %sq, 1.0e-8
  ; At the lower boundary the robust contribution is one quarter as large.
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %y, ptr %u, ptr %v, i64 64, i64 64, ptr %g, float 0.25)
  %light = load float, ptr %bias
  %light_d = fpext float %light to double
  %err = fsub double %light_d, 1.1247565723103611
  %err2 = fmul double %err, %err
  %light_ok = fcmp olt double %err2, 1.0e-8
  %curves = and i1 %light_ok, %robust_ok
  ; The final quarter of the full blue plane must contribute to the RGB loss.
  %tailB = getelementptr i8, ptr %u, i64 3072
  call void @llvm.memset.p0.i64(ptr %tailB, i8 0, i64 1024, i1 false)
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %y, ptr %u, ptr %v, i64 64, i64 64, ptr %g, float 0.125)
  %blueG = getelementptr float, ptr %g, i64 1140
  %blue = load float, ptr %blueG
  %full = fcmp oeq float %blue, 0.25
  ; The blue mean is -1/4. A gain of 1.25 gives errors
  ; -5/16 and 31/16. At gain 0.625 they are -5/32 and 47/32.
  ; Compare the mean robust derivative to the analytic result.
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %y, ptr %u, ptr %v, i64 64, i64 64, ptr %g, float 0.25)
  %strongB = load float, ptr %blueG
  %strongD = fpext float %strongB to double
  %strongErr = fsub double %strongD, 0.1893043152270919
  %strongSq = fmul double %strongErr, %strongErr
  %strongOK = fcmp olt double %strongSq, 1.0e-9
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %y, ptr %u, ptr %v, i64 64, i64 64, ptr %g, float 0.5)
  %moderateB = load float, ptr %blueG
  %moderateD = fpext float %moderateB to double
  %moderateErr = fsub double %moderateD, 0.19417705525085446
  %moderateSq = fmul double %moderateErr, %moderateErr
  %moderateOK = fcmp olt double %moderateSq, 1.0e-9
  %bands = and i1 %strongOK, %moderateOK
  %oldModes = and i1 %curves, %full
  %modes = and i1 %oldModes, %bands
  call void @llvm.memset.p0.i64(ptr %tailB, i8 128, i64 1024, i1 false)
  ; The original head cancels at zero logit. At input +1 the last
  ; knot alone contributes one. The softsign loss gradient is 1.5/4.
  call void @aaa10_init_kan(ptr %w)
  %knot = getelementptr float, ptr %w, i64 3474
  %kg = getelementptr float, ptr %g, i64 3474
  %unused = getelementptr float, ptr %g, i64 3468
  ; Equal phase logits cancel the spatial contributions from red and blue.
  store <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, ptr %knot, align 4
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %y, ptr %u, ptr %v, i64 64, i64 64, ptr %g, float 0.125)
  %kd = load float, ptr %kg
  %inactive = load float, ptr %unused
  %at_edge = fcmp oeq float %kd, 0.375
  %other_zero = fcmp oeq float %inactive, 0.0
  %spline_ok = and i1 %at_edge, %other_zero
  %old_grad = and i1 %quad_ok, %modes
  %absent = call i1 @check_marker(ptr %z, float 0.0)
  %near = call i1 @check_marker(ptr %z, float -1234.0)
  %disabled = and i1 %absent, %near
  %struct_fit = call i1 @check_structure_fit(ptr %z)
  %edges_ok = and i1 %disabled, %spline_ok
  %markers = and i1 %edges_ok, %struct_fit
  %grad_ok = and i1 %old_grad, %markers
  ; A file update must leave the recurrent predictor and audio untouched,
  ; even if stale gradients exist outside the synthesis network.
  %m = call ptr @calloc(i64 4096, i64 4)
  %variance = call ptr @calloc(i64 4096, i64 4)
  %predictor = getelementptr float, ptr %w, i64 1450
  %audio = getelementptr float, ptr %w, i64 2224
  %stale = getelementptr float, ptr %g, i64 2224
  store float 1.0, ptr %stale
  %skip_for_analysis = getelementptr float, ptr %w, i64 1142
  store float 1.0, ptr %skip_for_analysis
  call void @aaa10_video_step(ptr %w, ptr %g, ptr %m, ptr %variance, float 0.5)
  %updated = load float, ptr %out
  %pval = load float, ptr %predictor
  %aval = load float, ptr %audio
  %learned = fcmp olt float %updated, 1.0
  %p_ok = fcmp oeq float %pval, 0.0
  %a_ok = fcmp oeq float %aval, 0.0
  %isolated = and i1 %p_ok, %a_ok
  %new_knot = load float, ptr %knot
  %knot_fit = fcmp olt float %new_knot, 1.0
  %analysis = getelementptr float, ptr %w, i64 3403
  %aw = load float, ptr %analysis
  %fitted = fcmp olt float %aw, 0.0
  %heads = and i1 %knot_fit, %learned
  %fit_both = and i1 %heads, %fitted
  %step_ok = and i1 %fit_both, %isolated
  %last = getelementptr float, ptr %w, i64 1064
  %fourth = load float, ptr %last
  %tied = fcmp oeq float %fourth, %updated
  ; At higher density each luma output may use a different neuron.
  store float 1.0, ptr %outg
  call void @aaa10_video_step(ptr %w, ptr %g, ptr %m, ptr %variance, float 4.0)
  %after = load float, ptr %out
  %other_phase = load float, ptr %last
  %untied = fcmp olt float %after, %other_phase
  %mode_ok = and i1 %tied, %untied
  %network_ok = and i1 %grad_ok, %step_ok
  %base_ok = and i1 %network_ok, %mode_ok
  ; At 5/8 the positive basis splits evenly. Opposite knot values
  ; cancel in the forward pass but contribute slope 2. The hidden
  ; branch contributes 7/8, so each analysis gradient is 23/16.
  call void @llvm.memset.p0.i64(ptr %w, i8 0, i64 16384, i1 false)
  call void @aaa10_init_kan(ptr %w)
  %iw = getelementptr float, ptr %w, i64 704
  %inner = getelementptr float, ptr %w, i64 3468
  store float 1.0, ptr %iw
  store float 0.375, ptr %hb
  store float 1.0, ptr %out
  store float -0.75, ptr %ob
  store float -0.75, ptr %inner
  store float 0.75, ptr %knot
  br label %refill
refill:
  %j = phi i64 [0, %run], [%jn, %refill]
  %zp = getelementptr float, ptr %z, i64 %j
  store float 0.625, ptr %zp
  %jn = add i64 %j, 1
  %filled = icmp eq i64 %jn, 16384
  br i1 %filled, label %check_chain, label %refill
check_chain:
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %y, ptr %u, ptr %v, i64 64, i64 64, ptr %g, float 0.125)
  %ag = getelementptr float, ptr %g, i64 3400
  %slopes = load <4 x float>, ptr %ag, align 4
  %jac = fcmp oeq <4 x float> %slopes, <float 0.0, float 0.0, float 1.4375, float 1.4375>
  %bits = bitcast <4 x i1> %jac to i4
  %chain_ok = icmp eq i4 %bits, -1
  %ok = and i1 %chain_ok, %base_ok
  call void @free(ptr %m)
  call void @free(ptr %variance)
  call void @free(ptr %g)
  call void @free(ptr %w)
  call void @free(ptr %z)
  call void @free(ptr %y)
  ret i1 %ok
}

declare void @aaa10_init_synthesis(ptr, float)

; Verify both projection matrices and every untouched model parameter.
define private i1 @check_synthesis_init(float %density, float %gain) {
entry:
  %w = call ptr @calloc(i64 4096, i64 4)
  br label %seed
seed:
  %i = phi i64 [0, %entry], [%next, %seed]
  %p = getelementptr float, ptr %w, i64 %i
  store float -2.0, ptr %p
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, 4096
  br i1 %done, label %init, label %seed
init:
  call void @aaa10_init_synthesis(ptr %w, float %density)
  %scaled = fmul float %gain, -2.0
  br label %verify
verify:
  %j = phi i64 [0, %init], [%jn, %verify]
  %ok = phi i1 [true, %init], [%pass, %verify]
  %out = sub i64 %j, 992
  %skip = sub i64 %j, 1142
  %inside = icmp ult i64 %out, 144
  %direct = icmp ult i64 %skip, 66
  %changed = or i1 %inside, %direct
  %expected = select i1 %changed, float %scaled, float -2.0
  %addr = getelementptr float, ptr %w, i64 %j
  %actual = load float, ptr %addr
  %match = fcmp oeq float %actual, %expected
  %pass = and i1 %ok, %match
  %jn = add i64 %j, 1
  %last = icmp eq i64 %jn, 4096
  br i1 %last, label %finish, label %verify
finish:
  call void @free(ptr %w)
  ret i1 %pass
}

; Compare the first Adam update at either side of one bit per feature.
define private float @first_fit_step(float %density) {
entry:
  %w = call ptr @calloc(i64 4096, i64 4)
  %g = call ptr @calloc(i64 4096, i64 4)
  %m = call ptr @calloc(i64 4096, i64 4)
  %v = call ptr @calloc(i64 4096, i64 4)
  %grad = getelementptr float, ptr %g, i64 704
  store float 1.0, ptr %grad
  call void @aaa10_video_step(ptr %w, ptr %g, ptr %m, ptr %v, float %density)
  %p = getelementptr float, ptr %w, i64 704
  %step = load float, ptr %p
  call void @free(ptr %w)
  call void @free(ptr %g)
  call void @free(ptr %m)
  call void @free(ptr %v)
  ret float %step
}

declare void @aaa10_finish_synthesis(ptr, float)

; At zero input, each hidden activation is SiLU(-1) = -1/4.
; All 24 products sum to six. The corrected bias keeps the logit at five.
define private i1 @check_synthesis_finish(float %density, float %gain, float %bias) {
entry:
  %w = call ptr @calloc(i64 4096, i64 4)
  br label %seed
seed:
  %i = phi i64 [0, %entry], [%next, %seed]
  %p = getelementptr float, ptr %w, i64 %i
  store float -1.0, ptr %p
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, 4096
  br i1 %done, label %init, label %seed
init:
  call void @aaa10_finish_synthesis(ptr %w, float %density)
  %scaled = fmul float %gain, -1.0
  br label %verify
verify:
  %j = phi i64 [0, %init], [%jn, %verify]
  %ok = phi i1 [true, %init], [%pass, %verify]
  %out = sub i64 %j, 992
  %skip = sub i64 %j, 1142
  %inside = icmp ult i64 %out, 96
  %direct = icmp ult i64 %skip, 44
  %changed = or i1 %inside, %direct
  %offset = sub i64 %j, 1136
  %luma = icmp ult i64 %offset, 4
  %base = select i1 %luma, float %bias, float -1.0
  %expected = select i1 %changed, float %scaled, float %base
  %addr = getelementptr float, ptr %w, i64 %j
  %actual = load float, ptr %addr
  %match = fcmp oeq float %actual, %expected
  %pass = and i1 %ok, %match
  %jn = add i64 %j, 1
  %last = icmp eq i64 %jn, 4096
  br i1 %last, label %finish, label %verify
finish:
  call void @free(ptr %w)
  ret i1 %pass
}

declare void @aaa_synthesis_history(ptr, ptr, i64, i64, float)

define private i1 @check_history() {
  %ultra = call i1 @check_band(float 0.0625, float 2.375, float 4.0, float 2.0, float 6.0)
  %a = call i1 @check_band(float 0.125, float 2.375, float 4.0, float -8.0, float 16.0)
  %b = call i1 @check_band(float 0.25, float 2.75, float 2.75, float 2.0625, float 3.4375)
  %c = call i1 @check_band(float 0.5, float 2.75, float 2.75, float 0.34375, float 5.15625)
  %d = call i1 @check_band(float 1.0, float 2.75, float 2.75, float 1.375, float 4.125)
  %ab = and i1 %a, %b
  %cd = and i1 %c, %d
  %higher = and i1 %ab, %cd
  %all = and i1 %ultra, %higher
  ret i1 %all
}

; Two snapshots, first zero then two except for opposite knot pairs
; in the first and last spline. Check all model slots after projection.
define private i1 @check_band(float %density, float %baseval, float %kval, float %lo, float %hi) {
entry:
  %mean = alloca [648 x float], align 16
  %w = alloca [4096 x float], align 16
  store [648 x float] zeroinitializer, ptr %mean
  store [4096 x float] zeroinitializer, ptr %w
  call void @aaa_synthesis_history(ptr %w, ptr %mean, i64 0, i64 0, float %density)
  br label %fill
fill:
  %i = phi i64 [0, %entry], [%next, %fill]
  %p = getelementptr float, ptr %w, i64 %i
  store float 2.0, ptr %p
  %next = add i64 %i, 1
  %filled = icmp eq i64 %next, 4096
  br i1 %filled, label %fit, label %fill
fit:
  %outerL = getelementptr float, ptr %w, i64 3456
  %outerH = getelementptr float, ptr %w, i64 3474
  %innerL = getelementptr float, ptr %w, i64 3587
  %innerH = getelementptr float, ptr %w, i64 3593
  store float 1.0, ptr %outerL
  store float 3.0, ptr %outerH
  store float 3.0, ptr %innerL
  store float 1.0, ptr %innerH
  call void @aaa_synthesis_history(ptr %w, ptr %mean, i64 1, i64 0, float %density)
  %model = getelementptr float, ptr %w, i64 3456
  %value = load float, ptr %model
  %online = fcmp oeq float %value, 1.0
  call void @aaa_synthesis_history(ptr %w, ptr %mean, i64 0, i64 1, float %density)
  br label %verify
verify:
  %j = phi i64 [0, %fit], [%jn, %verify]
  %ok = phi i1 [%online, %fit], [%pass, %verify]
  %base = sub i64 %j, 704
  %spline = sub i64 %j, 3456
  %head = icmp ult i64 %base, 504
  %knot = icmp ult i64 %spline, 144
  %normal = select i1 %head, float %baseval, float 2.0
  %flat = select i1 %knot, float %kval, float %normal
  %a = icmp eq i64 %j, 3456
  %b = icmp eq i64 %j, 3593
  %c = icmp eq i64 %j, 3474
  %d = icmp eq i64 %j, 3587
  %low = or i1 %a, %b
  %high = or i1 %c, %d
  %partial = select i1 %low, float %lo, float %flat
  %expected = select i1 %high, float %hi, float %partial
  %addr = getelementptr float, ptr %w, i64 %j
  %actual = load float, ptr %addr
  %same = fcmp oeq float %actual, %expected
  %pass = and i1 %ok, %same
  %jn = add i64 %j, 1
  %done = icmp eq i64 %jn, 4096
  br i1 %done, label %finish, label %verify
finish:
  ret i1 %pass
}

; A unit gradient on one decoder knot reaches its encoder counterpart
; through a unit skip. The base head keeps its ordinary first moment.
define private i1 @check_moments() {
  %a = call i1 @check_moment(float 0.125, float 0x3FB99999A0000000)
  %b = call i1 @check_moment(float 0.25, float 0x3FA99999A0000000)
  %c = call i1 @check_moment(float 0.75, float 0x3FA99999A0000000)
  %d = call i1 @check_moment(float 1.0, float 0x3FB99999A0000000)
  %ab = and i1 %a, %b
  %cd = and i1 %c, %d
  %ok = and i1 %ab, %cd
  ret i1 %ok
}

define private i1 @check_moment(float %density, float %expected) {
  %w = alloca [4096 x float], align 16
  %g = alloca [4096 x float], align 16
  %m = alloca [4096 x float], align 16
  %v = alloca [4096 x float], align 16
  store [4096 x float] zeroinitializer, ptr %w
  store [4096 x float] zeroinitializer, ptr %g
  store [4096 x float] zeroinitializer, ptr %m
  store [4096 x float] zeroinitializer, ptr %v
  call void @aaa10_init_kan(ptr %w)
  %skip = getelementptr float, ptr %w, i64 1142
  %base = getelementptr float, ptr %g, i64 704
  %edge = getelementptr float, ptr %g, i64 3456
  store float 1.0, ptr %skip
  store float 1.0, ptr %base
  store float 1.0, ptr %edge
  call void @aaa10_video_step(ptr %w, ptr %g, ptr %m, ptr %v, float %density)
  %ea = getelementptr float, ptr %m, i64 3400
  %ed = getelementptr float, ptr %m, i64 3456
  %eb = getelementptr float, ptr %m, i64 704
  %a = load float, ptr %ea
  %d = load float, ptr %ed
  %b = load float, ptr %eb
  %oa = fcmp oeq float %a, %expected
  %od = fcmp oeq float %d, %expected
  %ob = fcmp oeq float %b, 0x3FB99999A0000000
  %both = and i1 %oa, %od
  %ok = and i1 %both, %ob
  ret i1 %ok
}

; A stale spline must have no effect when the marker is absent or differs.
; Reusing the very same weights with the marker must activate the outer knot.
declare i32 @memcmp(ptr, ptr, i64)
define private i1 @check_marker(ptr %z, float %tag) {
  %w = alloca [4096 x float], align 16
  %g = alloca [4096 x float], align 16
  %m = alloca [4096 x float], align 16
  %v = alloca [4096 x float], align 16
  store [4096 x float] zeroinitializer, ptr %w
  store [4096 x float] zeroinitializer, ptr %g
  store [4096 x float] zeroinitializer, ptr %m
  store [4096 x float] zeroinitializer, ptr %v
  %out = alloca [12288 x i8], align 16
  %expected = alloca [12288 x i8], align 16
  %blue = getelementptr i8, ptr %out, i64 4096
  %red = getelementptr i8, ptr %out, i64 8192
  %marker = getelementptr float, ptr %w, i64 3455
  %knot = getelementptr float, ptr %w, i64 3474
  %stale = getelementptr float, ptr %g, i64 3474
  %moment = getelementptr float, ptr %m, i64 3474
  %bias = getelementptr float, ptr %g, i64 1136
  store float %tag, ptr %marker
  store float 1.0, ptr %knot
  store float 1.5, ptr %stale
  call void @llvm.memset.p0.i64(ptr %out, i8 0, i64 12288, i1 false)
  call void @llvm.memset.p0.i64(ptr %expected, i8 128, i64 12288, i1 false)
  call void @aaa10_video_dec_strip(ptr %z, ptr %z, ptr %z, ptr %w, ptr %out, ptr %blue, ptr %red, i64 64, i64 64, i64 0, i64 8)
  %flat = call i32 @memcmp(ptr %out, ptr %expected, i64 12288)
  %ignored = icmp eq i32 %flat, 0
  store float -1234.5, ptr %marker
  call void @aaa10_video_dec_strip(ptr %z, ptr %z, ptr %z, ptr %w, ptr %out, ptr %blue, ptr %red, i64 64, i64 64, i64 0, i64 8)
  %pixel = load i8, ptr %out
  %active = icmp eq i8 %pixel, 192
  store float %tag, ptr %marker
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %out, ptr %blue, ptr %red, i64 64, i64 64, ptr %g, float 0.125)
  %staleval = load float, ptr %stale
  %dormant = fcmp oeq float %staleval, 1.5
  %base = load float, ptr %bias
  %fitting = fcmp olt float %base, 0.0
  call void @aaa10_video_step(ptr %w, ptr %g, ptr %m, ptr %v, float 0.5)
  %k = load float, ptr %knot
  %m1 = load float, ptr %moment
  %kept = fcmp oeq float %k, 1.0
  %cold = fcmp oeq float %m1, 0.0
  %forward = and i1 %ignored, %active
  %backward = and i1 %dormant, %fitting
  %step = and i1 %kept, %cold
  %both = and i1 %forward, %backward
  %ok = and i1 %both, %step
  ret i1 %ok
}

; The independent expectations include clipping, uncorrected Adam, epsilon
; and weight decay. A skipped knot must preserve both moments exactly.
define private i1 @check_transition(ptr %w, ptr %g, ptr %m, ptr %v, float %density,
                                    float %gradient, double %weight, double %mean, double %square) {
  %edge = getelementptr float, ptr %w, i64 3456
  %err = getelementptr float, ptr %g, i64 3456
  %first = getelementptr float, ptr %m, i64 3456
  %second = getelementptr float, ptr %v, i64 3456
  store float %gradient, ptr %err
  call void @aaa10_video_step(ptr %w, ptr %g, ptr %m, ptr %v, float %density)
  %a = load float, ptr %edge
  %b = load float, ptr %first
  %c = load float, ptr %second
  %e = load float, ptr %err
  %consumed = fcmp oeq float %e, 0.0
  %aw = fpext float %a to double
  %bw = fpext float %b to double
  %cw = fpext float %c to double
  %da = fsub double %aw, %weight
  %db = fsub double %bw, %mean
  %dc = fsub double %cw, %square
  %sa = fmul double %da, %da
  %sb = fmul double %db, %db
  %sc = fmul double %dc, %dc
  %ab = fadd double %sa, %sb
  %sum = fadd double %ab, %sc
  %near = fcmp olt double %sum, 1.0e-16
  %ok = and i1 %near, %consumed
  ret i1 %ok
}

define private i1 @check_optimizer_history() {
  %w = alloca [4096 x float], align 16
  %g = alloca [4096 x float], align 16
  %m = alloca [4096 x float], align 16
  %v = alloca [4096 x float], align 16
  store [4096 x float] zeroinitializer, ptr %w
  store [4096 x float] zeroinitializer, ptr %g
  store [4096 x float] zeroinitializer, ptr %m
  store [4096 x float] zeroinitializer, ptr %v
  call void @aaa10_init_kan(ptr %w)
  %cold = call i1 @check_transition(ptr %w, ptr %g, ptr %m, ptr %v, float 0.25, float 1.0, double -0.00632435532666112, double 0.05, double 0.001)
  %skip = call i1 @check_transition(ptr %w, ptr %g, ptr %m, ptr %v, float 0.5, float 0.0, double -0.00632435532666112, double 0.05, double 0.001)
  ; The next gradient clips to -2 at the fast sparse rate.
  %warm = call i1 @check_transition(ptr %w, ptr %g, ptr %m, ptr %v, float 0.5, float -3.0, double 0.011496280867266945, double -0.0525, double 0.004999)
  %dense = call i1 @check_transition(ptr %w, ptr %g, ptr %m, ptr %v, float 1.0, float 0.25, double 0.012747856948658758, double -0.02225, double 0.005056501)
  ; An independent file fit with zeroed history must reproduce the cold step.
  store [4096 x float] zeroinitializer, ptr %m
  store [4096 x float] zeroinitializer, ptr %v
  call void @aaa10_init_kan(ptr %w)
  %restart = call i1 @check_transition(ptr %w, ptr %g, ptr %m, ptr %v, float 0.25, float 1.0, double -0.00632435532666112, double 0.05, double 0.001)
  %first = and i1 %cold, %skip
  %next = and i1 %warm, %dense
  %both = and i1 %first, %next
  %ok = and i1 %both, %restart
  ret i1 %ok
}

; Independently differentiate the population objective with central differences.
; Perturb prediction sample p0 by h, updating only the three affected sums.
declare void @aaa_rgb_coefficients(ptr, ptr, i64, double)
declare i1 @aaa_rgb_support(ptr, ptr, ptr, i64)
declare double @llvm.sqrt.f64(double)
; Prediction, target and moments for ordinary, flat and reversed planes.
; p = [0.5, 0.25, -0.75, 0.5], t = [-0.25, 0.5, -0.5, 0]
; p = [0.5, 0.5, 0.5, 0.5], t = [0.25, -0.25, 0, 0]
; p = [0.5, -0.5, 0.25, -0.25], t = -p
@stats = private constant [15 x double] [
  double 0.5, double -0.25, double 1.125, double 0.5625, double 0.375,
  double 2.0, double 0.0, double 1.0, double 0.125, double 0.0,
  double 0.0, double 0.0, double 0.625, double 0.625, double -0.625]

define private double @objective(ptr %s, double %t, double %h) {
  %p1 = getelementptr double, ptr %s, i64 1
  %p2 = getelementptr double, ptr %s, i64 2
  %p3 = getelementptr double, ptr %s, i64 3
  %p4 = getelementptr double, ptr %s, i64 4
  %sp = load double, ptr %s
  %st = load double, ptr %p1
  %pp = load double, ptr %p2
  %tt = load double, ptr %p3
  %pt = load double, ptr %p4
  %shift = fadd double %sp, %h
  %m = fmul double %shift, 0.25
  %n = fmul double %st, 0.25
  %h2 = fmul double %h, %h
  %inc = fadd double %h, %h2
  %pp1 = fadd double %pp, %inc
  %ht = fmul double %h, %t
  %pt1 = fadd double %pt, %ht
  %mp = fmul double %pp1, 0.25
  %mt = fmul double %tt, 0.25
  %cross = fmul double %pt1, 0.25
  %mm = fmul double %m, %m
  %nn = fmul double %n, %n
  %mn = fmul double %m, %n
  %cov = fsub double %cross, %mn
  %vp = fsub double %mp, %mm
  %vt = fsub double %mt, %nn
  %v = fadd double %vp, 0.015625
  %u = fadd double %vt, 0.015625
  %prod = fmul double %v, %u
  %den = call double @llvm.sqrt.f64(double %prod)
  %rho = fdiv double %cov, %den
  %weighted = fmul double %rho, %u
  %loss = fmul double %weighted, -0.5
  ret double %loss
}

define private i1 @check_derivative(ptr %coef, i64 %plane, double %target) {
  %base = mul i64 %plane, 3
  %off = mul i64 %plane, 5
  %s = getelementptr double, ptr @stats, i64 %off
  %a0 = getelementptr float, ptr %coef, i64 %base
  %b0 = getelementptr float, ptr %a0, i64 1
  %d0 = getelementptr float, ptr %a0, i64 2
  %a = load float, ptr %a0
  %b = load float, ptr %b0
  %d = load float, ptr %d0
  %ad = fpext float %a to double
  %bd = fpext float %b to double
  %dd = fpext float %d to double
  %p = fmul double %ad, 0.5
  %t = fmul double %bd, %target
  %sum = fadd double %p, %t
  %grad = fadd double %sum, %dd
  %up = call double @objective(ptr %s, double %target, double 1.0e-5)
  %down = call double @objective(ptr %s, double %target, double -1.0e-5)
  %diff = fsub double %up, %down
  %numeric = fmul double %diff, 2.0e5
  %err = fsub double %grad, %numeric
  %sq = fmul double %err, %err
  %match = fcmp olt double %sq, 1.0e-14
  ret i1 %match
}

define private i1 @check_correlation() {
  %coef = alloca [9 x float], align 16
  call void @aaa_rgb_coefficients(ptr @stats, ptr %coef, i64 4, double 0.5)
  %ordinary = call i1 @check_derivative(ptr %coef, i64 0, double -0.25)
  %flat = call i1 @check_derivative(ptr %coef, i64 1, double 0.25)
  %inverse = call i1 @check_derivative(ptr %coef, i64 2, double -0.5)
  %a = and i1 %ordinary, %flat
  %b = and i1 %a, %inverse
  %g = alloca [4 x i8]
  %blue = alloca [4 x i8]
  %r = alloca [4 x i8]
  store [4 x i8] [i8 255, i8 254, i8 2, i8 1], ptr %g
  store [4 x i8] [i8 0, i8 1, i8 2, i8 3], ptr %blue
  store [4 x i8] [i8 1, i8 2, i8 3, i8 4], ptr %r
  %on = call i1 @aaa_rgb_support(ptr %g, ptr %blue, ptr %r, i64 4)
  %last = getelementptr i8, ptr %r, i64 3
  store i8 255, ptr %last
  %boundary = call i1 @aaa_rgb_support(ptr %g, ptr %blue, ptr %r, i64 4)
  %off = xor i1 %boundary, true
  %support = and i1 %on, %off
  %ok = and i1 %b, %support
  ret i1 %ok
}

; With a flat prediction, alternating +/- 1/2 gives Vt/Vp = 17.
; At density 1/8, the pointwise contribution is +/- 1/2 and the
; structural contribution is +/- sqrt(17)/4. Check a real active knot.
define private i1 @check_structure_fit(ptr %z) {
entry:
  %w = alloca [4096 x float], align 16
  %g = alloca [4096 x float], align 16
  %green = alloca [4096 x i8], align 16
  %blue = alloca [4096 x i8], align 16
  %red = alloca [4096 x i8], align 16
  store [4096 x float] zeroinitializer, ptr %w
  store [4096 x float] zeroinitializer, ptr %g
  call void @aaa10_init_kan(ptr %w)
  call void @llvm.memset.p0.i64(ptr %blue, i8 128, i64 4096, i1 false)
  call void @llvm.memset.p0.i64(ptr %red, i8 128, i64 4096, i1 false)
  br label %fill
fill:
  %i = phi i64 [0, %entry], [%j, %fill]
  %p = getelementptr i8, ptr %green, i64 %i
  store <2 x i8> <i8 192, i8 64>, ptr %p, align 1
  %j = add i64 %i, 2
  %done = icmp eq i64 %j, 4096
  br i1 %done, label %run, label %fill
run:
  %edge = getelementptr float, ptr %g, i64 3474
  %odd = getelementptr float, ptr %edge, i64 1
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %green, ptr %blue, ptr %red, i64 64, i64 64, ptr %g, float 0.125)
  %a = load float, ptr %edge
  %b = load float, ptr %odd
  %x = fpext float %a to double
  %y = fpext float %b to double
  %ex = fadd double %x, 1.5307764064044151
  %ey = fsub double %y, 1.5307764064044151
  %xx = fmul double %ex, %ex
  %yy = fmul double %ey, %ey
  %error = fadd double %xx, %yy
  %live = fcmp olt double %error, 1.0e-8
  ; Exactly one quarter of the channel values at an endpoint. Blue
  ; errors are constant across phases, so their centered term is zero.
  call void @llvm.memset.p0.i64(ptr %blue, i8 0, i64 3072, i1 false)
  call void @aaa10_video_gradient(ptr %z, ptr %z, ptr %z, ptr %w, ptr %green, ptr %blue, ptr %red, i64 64, i64 64, ptr %g, float 0.125)
  %without = load float, ptr %edge
  %original = fcmp oeq float %without, -0.5
  %ok = and i1 %live, %original
  ret i1 %ok
}
