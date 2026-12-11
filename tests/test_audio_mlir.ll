; Adaptive Audio-visual Autoencoder (AAA3) — Pure LLVM IR Unit Test for Full-Frame Joint Audio AE
; Verifies:
;   1. Full-frame 1600-sample stereo (48 kHz @ 30 fps) processed as ONE continuous 6-level 1D tensor
;   2. Exact encoder/decoder parity including cross-modal LMS W_v2a adaptation (diff_enc_dec == 0!)
;   3. High APSNR (> 50 dB) with perceptual band quantization

declare void @aaa_ff_audio_init_weights(ptr)
declare void @aaa_ff_audio_encode_joint(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @aaa_ff_audio_decode_joint(ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare double @sin(double)
declare double @log10(double)
declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)

@.fmt_res  = private unnamed_addr constant [86 x i8] c"Full-Frame Joint Audio AE test: diff_enc_dec=%lld apsnr=%.2f dB w_v2a[0]=%d aud_e=%d\0A\00"
@.fmt_pass = private unnamed_addr constant [36 x i8] c"AAA3 full-frame audio AE test PASS\0A\00"
@.fmt_fail = private unnamed_addr constant [36 x i8] c"AAA3 full-frame audio AE test FAIL\0A\00"

define i32 @main() {
entry:
  ; 1600 stereo samples (native 48 kHz @ 30 fps frame, ZERO resampling!)
  %in    = call ptr @calloc(i64 3200, i64 2)
  %res   = call ptr @calloc(i64 3200, i64 2)
  %re    = call ptr @calloc(i64 3200, i64 2)
  %rd    = call ptr @calloc(i64 3200, i64 2)
  %flags = call ptr @calloc(i64 64, i64 1)
  %aw_e  = call ptr @calloc(i64 256, i64 2)
  %aw_d  = call ptr @calloc(i64 256, i64 2)
  %ctx_v = call ptr @calloc(i64 16, i64 4)
  %ctx_a = call ptr @calloc(i64 16, i64 4)

  store i32 120, ptr %ctx_v, align 4
  %cv1 = getelementptr inbounds i32, ptr %ctx_v, i64 1
  store i32 45, ptr %cv1, align 4

  br label %gen
gen:
  %n = phi i64 [ 0, %entry ], [ %n_next, %gen ]
  %nf = sitofp i64 %n to double
  %a1 = fmul double %nf, 5.759586531581287e-02
  %a2 = fmul double %nf, 1.727875959474386e-01
  %s1 = call double @sin(double %a1)
  %s2 = call double @sin(double %a2)
  %v1 = fmul double %s1, 1.800000e+04
  %v2 = fmul double %s2, 5.000000e+03
  %vl = fadd double %v1, %v2
  %vr = fsub double %v1, %v2
  %il = fptosi double %vl to i16
  %ir = fptosi double %vr to i16
  %i0 = mul i64 %n, 2
  %i1 = add i64 %i0, 1
  %pl = getelementptr inbounds i16, ptr %in, i64 %i0
  %pr = getelementptr inbounds i16, ptr %in, i64 %i1
  store i16 %il, ptr %pl, align 2
  store i16 %ir, ptr %pr, align 2
  %n_next = add i64 %n, 1
  %gc = icmp slt i64 %n_next, 1600
  br i1 %gc, label %gen, label %run

run:
  call void @aaa_ff_audio_init_weights(ptr %aw_e)
  call void @aaa_ff_audio_init_weights(ptr %aw_d)
  ; 2 consecutive synchronized full-frame passes to verify online cross-modal LMS W_v2a parity!
  call void @aaa_ff_audio_encode_joint(ptr %in, ptr %res, ptr %re, ptr %flags, ptr %aw_e, ptr %ctx_v, ptr %ctx_a, i64 1600, i64 2, i64 16)
  call void @aaa_ff_audio_decode_joint(ptr %res, ptr %rd, ptr %flags, ptr %aw_d, ptr %ctx_v, ptr %ctx_a, i64 1600, i64 2, i64 16)
  call void @aaa_ff_audio_encode_joint(ptr %in, ptr %res, ptr %re, ptr %flags, ptr %aw_e, ptr %ctx_v, ptr %ctx_a, i64 1600, i64 2, i64 16)
  call void @aaa_ff_audio_decode_joint(ptr %res, ptr %rd, ptr %flags, ptr %aw_d, ptr %ctx_v, ptr %ctx_a, i64 1600, i64 2, i64 16)

  br label %chk
chk:
  %i = phi i64 [ 0, %run ], [ %i_next, %chk ]
  %diff = phi i64 [ 0, %run ], [ %diff_n, %chk ]
  %mse  = phi double [ 0.0, %run ], [ %mse_n, %chk ]
  %pi = getelementptr inbounds i16, ptr %in, i64 %i
  %pe = getelementptr inbounds i16, ptr %re, i64 %i
  %pd = getelementptr inbounds i16, ptr %rd, i64 %i
  %b_i = load i16, ptr %pi, align 2
  %b_e = load i16, ptr %pe, align 2
  %b_d = load i16, ptr %pd, align 2
  %vi = sext i16 %b_i to i64
  %ve = sext i16 %b_e to i64
  %vd = sext i16 %b_d to i64

  %dd = sub i64 %ve, %vd
  %dd2 = mul i64 %dd, %dd
  %diff_n = add i64 %diff, %dd2

  %er = sub i64 %vi, %ve
  %ef = sitofp i64 %er to double
  %e2 = fmul double %ef, %ef
  %mse_n = fadd double %mse, %e2

  %i_next = add i64 %i, 1
  %ic = icmp slt i64 %i_next, 3200
  br i1 %ic, label %chk, label %done

done:
  %avg_m = fdiv double %mse_n, 3.200000e+03
  %sm = fadd double %avg_m, 1.000000e-09
  %rat = fdiv double 1.073676289e+09, %sm
  %lg = call double @log10(double %rat)
  %apsnr = fmul double %lg, 1.000000e+01

  %wp128 = getelementptr inbounds i16, ptr %aw_e, i64 128
  %w128 = load i16, ptr %wp128, align 2
  %w128i = sext i16 %w128 to i32
  %ae0 = load i32, ptr %ctx_a, align 4

  call i32 (ptr, ...) @printf(ptr @.fmt_res, i64 %diff_n, double %apsnr, i32 %w128i, i32 %ae0)

  call void @free(ptr %in)
  call void @free(ptr %res)
  call void @free(ptr %re)
  call void @free(ptr %rd)
  call void @free(ptr %flags)
  call void @free(ptr %aw_e)
  call void @free(ptr %aw_d)
  call void @free(ptr %ctx_v)
  call void @free(ptr %ctx_a)

  %ok1 = icmp eq i64 %diff_n, 0
  %ok2 = fcmp ogt double %apsnr, 5.000000e+01
  %ok = and i1 %ok1, %ok2
  br i1 %ok, label %pass, label %fail

pass:
  call i32 (ptr, ...) @printf(ptr @.fmt_pass)
  ret i32 0
fail:
  call i32 (ptr, ...) @printf(ptr @.fmt_fail)
  ret i32 1
}
