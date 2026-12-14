; Only training uses auxiliary losses. Frozen code selection and all
; published comparisons use the same native half squared error.
define internal {double,double} @wave_objective(i64 %mode,double %x,double %target,double %e) {
entry:
  %plain = call double @half_square(double %e)
  switch i64 %mode,label %mse [
    i64 60,label %quiet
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
mse:
  br label %finish
finish:
  %loss = phi double [%plain,%mse],[%q,%quiet]
  %grad = phi double [%e,%mse],[%dq,%quiet]
  %a = insertvalue {double,double} poison,double %loss,0
  %b = insertvalue {double,double} %a,double %grad,1
  ret {double,double} %b
}
