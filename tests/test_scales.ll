define i32 @main() {
  ; Channel zero is constant. Channel one alternates 0 and 1.
  ; PCM saturates to 1 at normalized amplitude 1/4.
  %a = getelementptr [58 x double],ptr @rows,i64 1,i64 25
  %s = getelementptr [58 x double],ptr @rows,i64 1,i64 2
  %excluded = getelementptr [58 x double],ptr @rows,i64 2,i64 7
  store double 1.0,ptr %a
  store double 0.5,ptr %s
  store double 1.0,ptr %excluded
  call void @scale_steps(i64 2)
  %x = call double @value(ptr @steps,i64 0)
  %y = call double @value(ptr @steps,i64 1)
  %z = call double @value(ptr @steps,i64 3)
  %flat = fcmp oeq double %x,2.0
  %same = fcmp oeq double %y,%z
  %sq = fmul double %y,%y
  %v = fmul double %sq,5.0
  %d = fsub double %v,4.0
  %err = call double @llvm.fabs.f64(double %d)
  %right = fcmp olt double %err,1.0e-12
  %ok = and i1 %same,%flat
  %done = and i1 %ok,%right
  %rc = select i1 %done,i32 0,i32 1
  ret i32 %rc
}
