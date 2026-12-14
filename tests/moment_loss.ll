; Full plane values are expectations over the entire native RGB tensor.
; Predictions use a centered response per channel, with learned gain
; and shift from the same vector of decoded RGB and PCM observations.
define internal double @objective(i64 %mode,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first) {
entry:
  switch i64 %mode,label %invalid [
    i64 0,label %brightness
    i64 1,label %variance
    i64 2,label %covariance
  ]
covariance:
  %val2 = call double @channel_loss(ptr @covariance,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val2
variance:
  %val1 = call double @channel_loss(ptr @variance,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val1
invalid:
  call void @exit(i32 2)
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

; p and q start at adjacent planes, g and h at their shifts, a and b
; at the corresponding derivatives. Gains follow shifts by three.
define internal double @channel_loss(ptr %fn,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first) {
entry:
  br label %loop
loop:
  %c = phi i64 [0,%entry],[%cn,%loop]
  %sum = phi double [0.0,%entry],[%sn,%loop]
  %cn = add i64 %c,1
  %last = icmp eq i64 %cn,3
  %neighbor = select i1 %last,i64 0,i64 %cn
  %index = mul i64 %c,18
  %adj = mul i64 %neighbor,18
  %planes = getelementptr double,ptr %r,i64 7
  %p = getelementptr double,ptr %planes,i64 %index
  %q = getelementptr double,ptr %planes,i64 %adj
  %g = getelementptr double,ptr %y,i64 %c
  %h = getelementptr double,ptr %y,i64 %neighbor
  %a = getelementptr double,ptr %d,i64 %c
  %b = getelementptr double,ptr %d,i64 %neighbor
  %v = call double %fn(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %c)
  %sn = fadd double %sum,%v
  br i1 %last,label %done,label %loop
done:
  ret double %sn
}

define internal double @centered(ptr %p,ptr %q,i64 %j,i64 %pair) {
  %x = call double @value(ptr %p,i64 %j)
  %y = call double @value(ptr %q,i64 %j)
  %xy = call double @value(ptr %p,i64 %pair)
  %product = fmul double %x,%y
  %out = fsub double %xy,%product
  ret double %out
}
define internal double @gain(ptr %p) {
  %delta = call double @value(ptr %p,i64 3)
  %g = fadd double 1.0,%delta
  ret double %g
}
define internal double @half_square(double %x) {
  %sq = fmul double %x,%x
  %out = fmul double %sq,0.5
  ret double %out
}

define internal double @variance(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %y = call double @centered(ptr %p,ptr %p,i64 1,i64 3)
  %m = call double @gain(ptr %g)
  %s = fmul double %x,%m
  %correct = fmul double %s,%m
  %diff = fsub double %correct,%y
  %residual = fmul double %diff,4.0
  %scale = fmul double %s,8.0
  %deriv = fmul double %residual,%scale
  %dst = getelementptr double,ptr %a,i64 3
  call void @accum(ptr %dst,double %deriv)
  %v = call double @half_square(double %residual)
  ret double %v
}

define internal double @covariance(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @centered(ptr %p,ptr %q,i64 0,i64 5)
  %y = call double @centered(ptr %p,ptr %q,i64 1,i64 6)
  %m = call double @gain(ptr %g)
  %n = call double @gain(ptr %h)
  %s = fmul double %x,%m
  %t = fmul double %x,%n
  %correct = fmul double %s,%n
  %diff = fsub double %correct,%y
  %residual = fmul double %diff,4.0
  %scale = fmul double %residual,4.0
  %da = fmul double %scale,%t
  %db = fmul double %scale,%s
  %pa = getelementptr double,ptr %a,i64 3
  %pb = getelementptr double,ptr %b,i64 3
  call void @accum(ptr %pa,double %da)
  call void @accum(ptr %pb,double %db)
  %v = call double @half_square(double %residual)
  ret double %v
}
declare void @exit(i32) noreturn
