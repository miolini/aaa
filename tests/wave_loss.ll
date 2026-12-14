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

; One entire native frame at a time, never a short audio window.
@waveSamples = internal global [8192 x double] zeroinitializer
@waveTarget = internal global [8192 x double] zeroinitializer
@waveGrad = internal global [8192 x double] zeroinitializer

define internal double @buffer_loss(i64 %mode,i64 %ch,i64 %len) {
entry:
  %edges = icmp ugt i64 %len,%ch
  br i1 %edges,label %choose,label %empty
choose:
  switch i64 %mode,label %empty [
    i64 64,label %diff
  ]
empty:
  ret double 0.0
diff:
  %v = call double @slope_cost(i64 %ch,i64 %len)
  ret double %v
}

; Half square of same channel first difference error with weight 1/4.
; Return twice loss, matching the per sample accumulator in wave_frame.
define internal double @slope_cost(i64 %ch,i64 %len) {
entry:
  br label %loop
loop:
  %j = phi i64 [%ch,%entry],[%next,%loop]
  %s = phi double [0.0,%entry],[%total,%loop]
  %i = sub i64 %j,%ch
  %a = call double @value(ptr @waveSamples,i64 %i)
  %b = call double @value(ptr @waveSamples,i64 %j)
  %c = call double @value(ptr @waveTarget,i64 %i)
  %d = call double @value(ptr @waveTarget,i64 %j)
  %from = fsub double %a,%c
  %to = fsub double %b,%d
  %e = fsub double %to,%from
  %g = fmul double %e,0.25
  %ng = fneg double %g
  %p = getelementptr double,ptr @waveGrad,i64 %i
  %q = getelementptr double,ptr @waveGrad,i64 %j
  call void @accum(ptr %p,double %ng)
  call void @accum(ptr %q,double %g)
  %cost = fmul double %e,%g
  %total = fadd double %s,%cost
  %next = add i64 %j,1
  %last = icmp eq i64 %next,%len
  br i1 %last,label %done,label %loop
done:
  ret double %total
}
