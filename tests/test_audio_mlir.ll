; Pure LLVM IR unit test for AAA10 2-Scale Hierarchical Audio Neural Autoencoder + V->A FiLM
declare i32 @printf(ptr, ...)
declare ptr @calloc(i64, i64)

declare void  @aaa10_init_weights(ptr)
declare void  @aaa10_audio_enc(ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void  @aaa10_audio_dec(ptr, ptr, ptr, ptr, i64, i64)
declare float @aaa10_train_step_audio(ptr, ptr, ptr, ptr, i64, i64, float, float, float)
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
  %gv   = call ptr @calloc(i64 8, i64 4)
  store float 0.3, ptr %gv, align 4
  call void @aaa10_init_weights(ptr %w)
  br label %train_a

train_a:
  %st = phi i64 [ 1, %init_nn ], [ %stn, %train_a ]
  %l0p = phi float [ 0.0, %init_nn ], [ %l0c, %train_a ]
  %al = call float @aaa10_train_step_audio(ptr %pcm_in, ptr %gv, ptr %w, ptr %grad, i64 1024, i64 2, float 0.05, float 0.1, float 0.0002)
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
  %pp = call i32 (ptr, ...) @printf(ptr @.str_pass)
  ret i32 0

fail:
  %pf = call i32 (ptr, ...) @printf(ptr @.str_fail)
  ret i32 1
}
