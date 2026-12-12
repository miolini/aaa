; Pure LLVM IR unit test for AAA10 2-Scale Hierarchical Audio Neural Autoencoder + V->A FiLM
declare i32 @printf(ptr, ...)
declare ptr @calloc(i64, i64)

declare void @aaa10_pool_backward(ptr, ptr, ptr, ptr, i64)
declare void  @aaa10_init_weights(ptr)
declare void  @aaa10_audio_enc(ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void  @aaa10_audio_dec(ptr, ptr, ptr, ptr, i64, i64)
@zero_cross = private constant [8 x float] zeroinitializer
declare float @aaa10_train_step_audio(ptr, ptr, ptr, ptr, i64, i64, float, float, float, ptr)
declare void  @aaa10_adam_step(ptr, ptr, ptr, ptr, float, i64)

@.str_aloss = private unnamed_addr constant [56 x i8] c"AAA10 2-Scale Audio+FiLM Backprop: l0=%.5f -> l15=%.5f\0A\00"
@.str_pass  = private unnamed_addr constant [53 x i8] c"PASS: AAA10 2-Scale Audio Neural Autoencoder + FiLM\0A\00"
@.str_fail  = private unnamed_addr constant [32 x i8] c"FAIL: AAA10 audio test failed!\0A\00"

define i32 @main() {
entry:
  %pcm_in  = call ptr @calloc(i64 2048, i64 2)
  %pcm_out = call ptr @calloc(i64 2048, i64 2)
  br label %fill
fill:
  %i = phi i64 [ 0, %entry ], [ %in, %fill ]
  %m64 = urem i64 %i, 64
  %lt = icmp ult i64 %m64, 32
  %up = mul i64 %m64, 1000
  %sb = sub i64 64, %m64
  %dn = mul i64 %sb, 1000
  %tr = select i1 %lt, i64 %up, i64 %dn
  %s0 = sub i64 %tr, 16000
  %sl = trunc i64 %s0 to i16
  %sr0 = sdiv i64 %s0, 2
  %sr = trunc i64 %sr0 to i16
  %i2 = shl i64 %i, 1
  %pl = getelementptr i16, ptr %pcm_in, i64 %i2
  store i16 %sl, ptr %pl, align 2
  %i21 = add i64 %i2, 1
  %pr = getelementptr i16, ptr %pcm_in, i64 %i21
  store i16 %sr, ptr %pr, align 2
  %in = add i64 %i, 1
  %dn0 = icmp eq i64 %in, 1024
  br i1 %dn0, label %init_nn, label %fill

init_nn:
  %w    = call ptr @calloc(i64 4096, i64 4)
  %grad = call ptr @calloc(i64 4096, i64 4)
  %m    = call ptr @calloc(i64 4096, i64 4)
  %v    = call ptr @calloc(i64 4096, i64 4)
  ; Exercise both matrix layouts at nonzero row and column. At summary
  ; -0.5 the softsign derivative is 0.25. Use both gain and offset.
  %summary = alloca [8 x float], align 16
  store [8 x float] zeroinitializer, ptr %summary
  %col = getelementptr float, ptr %summary, i64 3
  store float -0.5, ptr %col
  %dst = alloca [8 x float], align 16
  %out = getelementptr float, ptr %dst, i64 3
  %wg = getelementptr float, ptr %w, i64 2519
  %wb = getelementptr float, ptr %w, i64 2549
  %gg = getelementptr float, ptr %grad, i64 2525
  %gb = getelementptr float, ptr %grad, i64 2555
  store float 2.0, ptr %wg
  store float -1.0, ptr %wb
  store float 3.0, ptr %gg
  store float 4.0, ptr %gb
  call void @aaa10_pool_backward(ptr %w, ptr %grad, ptr %summary, ptr %dst, i64 1)
  %da = load float, ptr %out
  %a_ok = fcmp oeq float %da, 8.0
  %vg = getelementptr float, ptr %w, i64 2581
  %vb = getelementptr float, ptr %w, i64 2609
  %dg = getelementptr float, ptr %grad, i64 2587
  %db = getelementptr float, ptr %grad, i64 2615
  store float 0.5, ptr %vg
  store float 2.0, ptr %vb
  store float 4.0, ptr %dg
  store float -3.0, ptr %db
  call void @aaa10_pool_backward(ptr %w, ptr %grad, ptr %summary, ptr %dst, i64 0)
  %dv = load float, ptr %out
  %v_ok = fcmp oeq float %dv, -96.0
  %both = and i1 %a_ok, %v_ok
  br i1 %both, label %prepare, label %fail
prepare:
  %gv   = call ptr @calloc(i64 8, i64 4)
  store float 0.3, ptr %gv, align 4
  call void @aaa10_init_weights(ptr %w)
  br label %train_a

train_a:
  %st = phi i64 [ 1, %prepare ], [ %stn, %train_a ]
  %l0p = phi float [ 0.0, %prepare ], [ %l0c, %train_a ]
  %al = call float @aaa10_train_step_audio(ptr %pcm_in, ptr %gv, ptr %w, ptr %grad, i64 1024, i64 2, float 0.05, float 0.1, float 0.0002, ptr @zero_cross)
  call void @aaa10_adam_step(ptr %w, ptr %grad, ptr %m, ptr %v, float 0.008, i64 %st)
  %is1 = icmp eq i64 %st, 1
  %l0c = select i1 %is1, float %al, float %l0p
  %stn = add i64 %st, 1
  %tad = icmp eq i64 %st, 15
  br i1 %tad, label %after_ta, label %train_a

after_ta:
  %l0d = fpext float %l0c to double
  %lfd = fpext float %al to double
  %p1 = call i32 (ptr, ...) @printf(ptr @.str_aloss, double %l0d, double %lfd)
  %ok = fcmp olt float %al, %l0c
  br i1 %ok, label %run_fwd, label %fail

run_fwd:
  %za2 = call ptr @calloc(i64 512, i64 4)
  %za0 = call ptr @calloc(i64 1024, i64 4)
  call void @aaa10_audio_enc(ptr %pcm_in, ptr %gv, ptr %w, ptr %za2, ptr %za0, i64 1024, i64 2)
  call void @aaa10_audio_dec(ptr %za2, ptr %za0, ptr %w, ptr %pcm_out, i64 1024, i64 2)
  ; A partial last token must be regenerated from the actual input.
  %last = getelementptr float, ptr %za2, i64 511
  store float 0x7FF8000000000000, ptr %last
  call void @aaa10_audio_enc(ptr %pcm_in, ptr %gv, ptr %w, ptr %za2, ptr %za0, i64 1021, i64 2)
  %tail = load float, ptr %last
  %written = fcmp ord float %tail, %tail
  %trained = call i1 @check_tail_fit()
  %active = call i1 @check_activity()
  %both_fit = and i1 %trained, %active
  %ok_tail = and i1 %written, %both_fit
  br i1 %ok_tail, label %success, label %fail
success:
  %pp = call i32 (ptr, ...) @printf(ptr @.str_pass)
  ret i32 0

fail:
  %pf = call i32 (ptr, ...) @printf(ptr @.str_fail)
  ret i32 1
}

declare void @aaa10_init_kan(ptr)
declare void @aaa10_fit_audio(ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @free(ptr)

; Only one real stereo frame. Nonzero padding must contribute no gradient.
define private i1 @check_tail_fit() {
  %w = call ptr @calloc(i64 4096, i64 4)
  %z = alloca [16 x float], align 16
  store [16 x float] zeroinitializer, ptr %z
  %pcm = alloca [16 x i16], align 16
  store [16 x i16] zeroinitializer, ptr %pcm
  call void @aaa10_init_kan(ptr %w)
  %skip = getelementptr float, ptr %w, i64 2228
  store float 1.0, ptr %skip
  store <4 x i16> <i16 32767, i16 -32767, i16 123, i16 456>, ptr %pcm
  call void @aaa10_fit_audio(ptr %z, ptr %z, ptr %w, ptr %pcm, i64 8, i64 2, i64 1)
  %bias = getelementptr float, ptr %w, i64 2224
  %b = load <4 x float>, ptr %bias, align 4
  %right = fcmp oeq <4 x float> %b, <float 0.25, float 0.0, float -0.25, float 0.0>
  %mask = bitcast <4 x i1> %right to i4
  %correct = icmp eq i4 %mask, -1
  %src = load i16, ptr %pcm
  %preserved = icmp eq i16 %src, 32767
  %old_ok = and i1 %correct, %preserved
  %in = getelementptr float, ptr %w, i64 3426
  %out = getelementptr float, ptr %w, i64 3842
  %a = load float, ptr %in
  %d = load float, ptr %out
  %enc = fcmp ogt float %a, 0.0
  %dec = fcmp ogt float %d, 0.0
  %both = and i1 %enc, %dec
  %ok = and i1 %both, %old_ok
  call void @free(ptr %w)
  ret i1 %ok
}

declare void @aaa10_audio_activity(ptr, i64, ptr)
declare void @aaa10_audio_condition(ptr, ptr)

; A large constant response must lose to a quiet, varying channel.
define private i1 @check_activity() {
  %w = call ptr @calloc(i64 4096, i64 4)
  %stats = alloca [5 x double], align 8
  store [5 x double] zeroinitializer, ptr %stats
  %z = alloca [8 x float], align 16
  store [8 x float] [float 4.0, float 0.0, float 0.125, float 0.0,
                    float 4.0, float 0.0, float -0.125, float 0.0], ptr %z
  %enc = getelementptr float, ptr %w, i64 1840
  %dec = getelementptr float, ptr %w, i64 2050
  %skip = getelementptr float, ptr %w, i64 2230
  store float 1.0, ptr %enc
  store float 2.0, ptr %dec
  store float 3.0, ptr %skip
  call void @aaa10_audio_condition(ptr %w, ptr %stats)
  %quiet = load float, ptr %enc
  %unchanged = fcmp oeq float %quiet, 1.0
  call void @aaa10_audio_activity(ptr %z, i64 2, ptr %stats)
  call void @aaa10_audio_condition(ptr %w, ptr %stats)
  %e = load float, ptr %enc
  %d = load float, ptr %dec
  %s = load float, ptr %skip
  %gain_ok = fcmp oeq float %e, 0x4006666660000000
  %hidden = fmul float %e, %d
  %direct = fmul float %e, %s
  %h_ok = fcmp oeq float %hidden, 2.0
  %diff = fsub float %direct, 3.0
  %sq = fmul float %diff, %diff
  %s_ok = fcmp olt float %sq, 1.0e-12
  %paths = and i1 %h_ok, %s_ok
  %gain = and i1 %unchanged, %gain_ok
  %ok = and i1 %paths, %gain
  call void @free(ptr %w)
  ret i1 %ok
}
