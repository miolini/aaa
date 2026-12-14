; Only training uses auxiliary losses. Frozen code selection and all
; published comparisons use the same native half squared error.
define internal {double,double} @wave_objective(i64 %mode,double %x,double %target,double %e) {
entry:
  %plain = call double @half_square(double %e)
  switch i64 %mode,label %mse [
    i64 60,label %quiet
    i64 61,label %robust
    i64 63,label %peaks
  ]
quiet:
  %power = fmul double %target,%target
  %r = fmul double %power,1024.0
  %den = fadd double %r,1.0
  %weight = fdiv double 1.0,%den
  %boost = fadd double %weight,1.0
  %q = fmul double %plain,%boost
  %dq = fmul double %e,%boost
  br label %finish
robust:
  %twice = fmul double %plain,512.0
  %u = fadd double %twice,1.0
  %root = call double @llvm.sqrt.f64(double %u)
  %rden = fadd double %root,1.0
  %rsq = fmul double %e,%e
  %rloss = fdiv double %rsq,%rden
  %rg = fdiv double %e,%root
  br label %finish
peaks:
  %four = fmul double %plain,%plain
  %quartic = fmul double %four,2.0
  %penalty = fadd double %plain,%quartic
  %cube = fmul double %e,%plain
  %extra = fmul double %cube,4.0
  %peakGrad = fadd double %e,%extra
  br label %finish
mse:
  br label %finish
finish:
  %loss = phi double [%penalty,%peaks],[%rloss,%robust],[%plain,%mse],[%q,%quiet]
  %grad = phi double [%peakGrad,%peaks],[%rg,%robust],[%e,%mse],[%dq,%quiet]
  %a = insertvalue {double,double} poison,double %loss,0
  %b = insertvalue {double,double} %a,double %grad,1
  ret {double,double} %b
}
