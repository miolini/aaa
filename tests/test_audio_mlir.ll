; Adaptive Audio-visual Autoencoder (AAA) — Pure LLVM IR Unit Test for MLIR Audio Neural Kernel
; Architecture-agnostic (no target triple).

declare void @aaa_audio_encode_frame(ptr, ptr, ptr, i64, i64, i64)
declare void @aaa_audio_decode_frame(ptr, ptr, i64, i64, i64)
declare double @sin(double)
declare double @log10(double)
declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)

@.fmt_res  = private unnamed_addr constant [74 x i8] c"Audio MLIR test: diff_enc_dec=%lld max_err=%lld apsnr=%.2f dB avg_q=%lld\0A\00"
@.fmt_pass = private unnamed_addr constant [26 x i8] c"AAA audio MLIR test PASS\0A\00"
@.fmt_fail = private unnamed_addr constant [26 x i8] c"AAA audio MLIR test FAIL\0A\00"

define i32 @main() {
entry:
  ; 4096 stereo frames = 8192 samples (multi-harmonic sine wave)
  %in  = call ptr @calloc(i64 8192, i64 2)
  %res = call ptr @calloc(i64 8192, i64 2)
  %re  = call ptr @calloc(i64 8192, i64 2)
  %rd  = call ptr @calloc(i64 8192, i64 2)

  br label %gen

gen:
  %n = phi i64 [ 0, %entry ], [ %n_next, %gen ]
  %nf = sitofp i64 %n to double
  %a1 = fmul double %nf, 6.283185307179586e-02
  %a2 = fmul double %nf, 1.884955592153876e-01
  %s1 = call double @sin(double %a1)
  %s2 = call double @sin(double %a2)
  %v1 = fmul double %s1, 1.800000e+04
  %v2 = fmul double %s2, 6.000000e+03
  %vl = fadd double %v1, %v2
  %vr = fsub double %v1, %v2
  %il = fptosi double %vl to i16
  %ir = fptosi double %vr to i16

  %idx0 = mul i64 %n, 2
  %idx1 = add i64 %idx0, 1
  %pl = getelementptr inbounds i16, ptr %in, i64 %idx0
  %pr = getelementptr inbounds i16, ptr %in, i64 %idx1
  store i16 %il, ptr %pl, align 2
  store i16 %ir, ptr %pr, align 2

  %n_next = add i64 %n, 1
  %gc = icmp slt i64 %n_next, 4096
  br i1 %gc, label %gen, label %run

run:
  ; Encode & Decode with qa = 16
  call void @aaa_audio_encode_frame(ptr %in, ptr %res, ptr %re, i64 4096, i64 2, i64 16)
  call void @aaa_audio_decode_frame(ptr %res, ptr %rd, i64 4096, i64 2, i64 16)

  br label %chk

chk:
  %i = phi i64 [ 0, %run ], [ %i_next, %chk ]
  %diff_acc = phi i64 [ 0, %run ], [ %diff_next, %chk ]
  %mse_acc  = phi double [ 0.0, %run ], [ %mse_next, %chk ]
  %max_e    = phi i64 [ 0, %run ], [ %max_next, %chk ]
  %qsum     = phi i64 [ 0, %run ], [ %qsum_next, %chk ]

  %pi  = getelementptr inbounds i16, ptr %in,  i64 %i
  %pre = getelementptr inbounds i16, ptr %re,  i64 %i
  %prd = getelementptr inbounds i16, ptr %rd,  i64 %i
  %pq  = getelementptr inbounds i16, ptr %res, i64 %i

  %vi16 = load i16, ptr %pi,  align 2
  %ve16 = load i16, ptr %pre, align 2
  %vd16 = load i16, ptr %prd, align 2
  %vq16 = load i16, ptr %pq,  align 2

  %vi = sext i16 %vi16 to i64
  %ve = sext i16 %ve16 to i64
  %vd = sext i16 %vd16 to i64
  %vq = sext i16 %vq16 to i64

  %dd = sub i64 %ve, %vd
  %dd2 = mul i64 %dd, %dd
  %diff_next = add i64 %diff_acc, %dd2

  %er = sub i64 %vi, %ve
  %er_neg = sub i64 0, %er
  %er_is_neg = icmp slt i64 %er, 0
  %aer = select i1 %er_is_neg, i64 %er_neg, i64 %er
  %gt_max = icmp sgt i64 %aer, %max_e
  %max_next = select i1 %gt_max, i64 %aer, i64 %max_e

  %erf = sitofp i64 %er to double
  %er2f = fmul double %erf, %erf
  %mse_next = fadd double %mse_acc, %er2f

  %vq_neg = sub i64 0, %vq
  %vq_is_neg = icmp slt i64 %vq, 0
  %avq = select i1 %vq_is_neg, i64 %vq_neg, i64 %vq
  %qsum_next = add i64 %qsum, %avq

  %i_next = add i64 %i, 1
  %ic = icmp slt i64 %i_next, 8192
  br i1 %ic, label %chk, label %done

done:
  %mse = fdiv double %mse_next, 8.192000e+03
  %safe_mse = fadd double %mse, 1.000000e-09
  %ratio = fdiv double 1.073676289e+09, %safe_mse
  %lg = call double @log10(double %ratio)
  %apsnr = fmul double %lg, 1.000000e+01
  %avg_q = sdiv i64 %qsum_next, 8192

  call i32 (ptr, ...) @printf(ptr @.fmt_res, i64 %diff_next, i64 %max_next, double %apsnr, i64 %avg_q)

  call void @free(ptr %in)
  call void @free(ptr %res)
  call void @free(ptr %re)
  call void @free(ptr %rd)

  %ok1 = icmp eq i64 %diff_next, 0
  %ok2 = fcmp ogt double %apsnr, 6.000000e+01
  %ok = and i1 %ok1, %ok2
  br i1 %ok, label %pass, label %fail

pass:
  call i32 (ptr, ...) @printf(ptr @.fmt_pass)
  ret i32 0

fail:
  call i32 (ptr, ...) @printf(ptr @.fmt_fail)
  ret i32 1
}
