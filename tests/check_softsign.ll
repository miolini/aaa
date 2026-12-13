 ; Compare actual inference and adaptation kernels with a binary64 oracle.
declare float @tanh_r(float)
declare float @na_tanh_r(float)
declare double @llvm.fabs.f64(double)

define i32 @main() {
entry:
  br label %sample
sample:
  %i = phi i32 [ -65536, %entry ], [ %next, %step ]
  %n = sitofp i32 %i to float
  %x = fmul float %n, 0.00390625
  %v = call float @tanh_r(float %x)
  %a = call float @na_tanh_r(float %x)
  %equal = fcmp oeq float %v, %a
  %f = fpext float %x to double
  %m = call double @llvm.fabs.f64(double %f)
  %d = fadd double %m, 1.0
  %ref = fdiv double %f, %d
  %w = fpext float %v to double
  %delta = fsub double %w, %ref
  %err = call double @llvm.fabs.f64(double %delta)
  %bounded = fcmp ole double %err, 0x3E60000000000000
  %ok = and i1 %equal, %bounded
  br i1 %ok, label %step, label %fail
step:
  %next = add i32 %i, 1
  %done = icmp eq i32 %i, 65536
  br i1 %done, label %pass, label %sample
fail:
  ret i32 1
pass:
  ret i32 0
}
