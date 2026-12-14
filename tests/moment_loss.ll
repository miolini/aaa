; Full plane values are expectations over the entire native RGB tensor.
; Predictions use a centered response per channel, with learned gain
; and shift from the same vector of decoded RGB and PCM observations.
define internal double @objective(i64 %mode,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first) {
entry:
  switch i64 %mode,label %invalid [
    i64 0,label %brightness
  ]
invalid:
  unreachable
brightness:
  %x0 = call double @value(ptr %r,i64 7)
  %target0 = call double @value(ptr %r,i64 8)
  %shift0 = call double @value(ptr %y,i64 0)
  %out0 = fadd double %x0,%shift0
  %err0 = fsub double %out0,%target0
  %dst0 = getelementptr double,ptr %d,i64 0
  %x1 = call double @value(ptr %r,i64 25)
  %target1 = call double @value(ptr %r,i64 26)
  %shift1 = call double @value(ptr %y,i64 1)
  %out1 = fadd double %x1,%shift1
  %err1 = fsub double %out1,%target1
  %dst1 = getelementptr double,ptr %d,i64 1
  %x2 = call double @value(ptr %r,i64 43)
  %target2 = call double @value(ptr %r,i64 44)
  %shift2 = call double @value(ptr %y,i64 2)
  %out2 = fadd double %x2,%shift2
  %err2 = fsub double %out2,%target2
  %dst2 = getelementptr double,ptr %d,i64 2
  %pair = fadd double %err0,%err1
  %sum = fadd double %pair,%err2
  %mean = fdiv double %sum,3.0
  %squared = fmul double %mean,%mean
  %value = fmul double %squared,0.5
  %slope = fdiv double %mean,3.0
  store double %slope,ptr %dst0
  store double %slope,ptr %dst1
  store double %slope,ptr %dst2
  ret double %value
}
