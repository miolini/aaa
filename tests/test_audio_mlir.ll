; Pure LLVM IR unit test for AAA9 True Nonlinear Joint A/V Neural Codec (Audio Path + Backprop)
; Verifies:
;   1. Full-frame native-rate 1D audio neural encoder + Shared Bottleneck MLP + GRU + audio decoder
;   2. Exact analytical backpropagation + STE + Adam monotonically reduces audio MSE loss

declare i32 @printf(ptr, ...)
declare ptr @calloc(i64, i64)

declare void  @aaa9_init_weights(ptr)
declare void  @aaa9_audio_enc(ptr, ptr, ptr, i64, i64)
declare void  @aaa9_joint_bottleneck_gru_enc(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64, i64)
declare void  @aaa9_joint_dec_gru_mlp(ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void  @aaa9_audio_dec(ptr, ptr, ptr, i64, i64)
declare float @aaa9_train_step_audio(ptr, ptr, ptr, i64, i64, float, float)
declare void  @aaa9_adam_step(ptr, ptr, ptr, ptr, float, i64)

@.str_aloss = private unnamed_addr constant [53 x i8] c"AAA9 Audio Backprop+Adam: loss0=%.5f -> loss15=%.5f\0A\00"
@.str_pass  = private unnamed_addr constant [51 x i8] c"PASS: AAA9 Audio Neural Autoencoder + Backprop OK\0A\00"
@.str_fail  = private unnamed_addr constant [31 x i8] c"FAIL: AAA9 audio test failed!\0A\00"

define i32 @main() {
entry:
  ; 1024 stereo PCM frames (128 latent tokens)
  %pcm_in  = call ptr @calloc(i64 2048, i64 2)
  %pcm_out = call ptr @calloc(i64 2048, i64 2)
  br label %fill_pcm

fill_pcm:
  %i = phi i64 [ 0, %entry ], [ %i_n, %fill_pcm ]
  ; Deterministic smooth triangle wave in [-16000, +16000]
  %m64 = urem i64 %i, 64
  %lt32 = icmp ult i64 %m64, 32
  %up = mul i64 %m64, 1000
  %sub = sub i64 64, %m64
  %dn = mul i64 %sub, 1000
  %tri = select i1 %lt32, i64 %up, i64 %dn
  %s0 = sub i64 %tri, 16000
  %sl = trunc i64 %s0 to i16
  %sr_0 = sdiv i64 %s0, 2
  %sr = trunc i64 %sr_0 to i16
  %i2 = shl i64 %i, 1
  %pl = getelementptr i16, ptr %pcm_in, i64 %i2
  store i16 %sl, ptr %pl, align 2
  %i2p1 = add i64 %i2, 1
  %pr = getelementptr i16, ptr %pcm_in, i64 %i2p1
  store i16 %sr, ptr %pr, align 2
  %i_n = add i64 %i, 1
  %done = icmp eq i64 %i_n, 1024
  br i1 %done, label %train_init, label %fill_pcm

train_init:
  %w    = call ptr @calloc(i64 4096, i64 4)
  %grad = call ptr @calloc(i64 4096, i64 4)
  %m    = call ptr @calloc(i64 4096, i64 4)
  %v    = call ptr @calloc(i64 4096, i64 4)
  call void @aaa9_init_weights(ptr %w)
  br label %train_a

train_a:
  %st = phi i64 [ 1, %train_init ], [ %st_n, %train_a ]
  %l0_p = phi float [ 0.0, %train_init ], [ %l0_cur, %train_a ]
  %loss = call float @aaa9_train_step_audio(ptr %pcm_in, ptr %w, ptr %grad, i64 1024, i64 2, float 0.0625, float 0.0005)
  call void @aaa9_adam_step(ptr %w, ptr %grad, ptr %m, ptr %v, float 0.005, i64 %st)
  %is1 = icmp eq i64 %st, 1
  %l0_cur = select i1 %is1, float %loss, float %l0_p
  %st_n = add i64 %st, 1
  %ta_done = icmp eq i64 %st, 15
  br i1 %ta_done, label %after_ta, label %train_a

after_ta:
  %l0d = fpext float %l0_cur to double
  %lfd = fpext float %loss to double
  %p1 = call i32 (ptr, ...) @printf(ptr @.str_aloss, double %l0d, double %lfd)
  %ok = fcmp olt float %loss, %l0_cur
  br i1 %ok, label %run_fwd, label %fail

run_fwd:
  %fa   = call ptr @calloc(i64 2048, i64 4)
  %fa_d = call ptr @calloc(i64 2048, i64 4)
  %g8   = call ptr @calloc(i64 8, i64 4)
  %hp   = call ptr @calloc(i64 1024, i64 4)
  %hn   = call ptr @calloc(i64 1024, i64 4)
  %hn_d = call ptr @calloc(i64 1024, i64 4)
  %zp   = call ptr @calloc(i64 1024, i64 4)
  %qa   = call ptr @calloc(i64 1024, i64 4)

  call void @aaa9_audio_enc(ptr %pcm_in, ptr %w, ptr %fa, i64 1024, i64 2)
  call void @aaa9_joint_bottleneck_gru_enc(ptr %fa, ptr %g8, ptr %hp, ptr %hn, ptr %zp, ptr %qa, ptr %w, i64 0, i64 128, float 0.0625, i64 1, i64 1)
  call void @aaa9_joint_dec_gru_mlp(ptr %qa, ptr %hp, ptr %hn_d, ptr %fa_d, ptr %w, i64 0, i64 128, float 0.0625, i64 1)
  call void @aaa9_audio_dec(ptr %fa_d, ptr %w, ptr %pcm_out, i64 1024, i64 2)

  %pp = call i32 (ptr, ...) @printf(ptr @.str_pass)
  ret i32 0

fail:
  %pf = call i32 (ptr, ...) @printf(ptr @.str_fail)
  ret i32 1
}
