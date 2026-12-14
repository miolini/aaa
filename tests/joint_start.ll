; Prefix residual statistics for initializing joint decoder offsets.
define internal double @start_residual(i64 %i,i64 %lane) {
  %audio = icmp eq i64 %lane,3
  %offset = mul i64 %lane,18
  %visual = add i64 %offset,7
  %col = select i1 %audio,i64 2,i64 %visual
  %p = getelementptr [58 x double],ptr @rows,i64 %i,i64 %col
  %base = load double,ptr %p
  %goal = call double @value(ptr %p,i64 1)
  %diff = fsub double %goal,%base
  ret double %diff
}

define internal double @calibrate(i64 %c,i64 %n,double %r) {
entry:
  br label %frame
frame:
  %j = phi i64 [0,%entry],[%next,%frame]
  %s = phi double [0.0,%entry],[%sum,%frame]
  %v = call double @start_residual(i64 %j,i64 %c)
  %sum = fadd double %s,%v
  %next = add i64 %j,1
  %last = icmp eq i64 %next,%n
  br i1 %last,label %finish,label %frame
finish:
  %nf = uitofp i64 %n to double
  %mean = fdiv double %sum,%nf
  %lo = call double @llvm.minnum.f64(double %r,double 0.0)
  %hi = call double @llvm.maxnum.f64(double %r,double 0.0)
  %x = call double @llvm.maxnum.f64(double %mean,double %lo)
  %y = call double @llvm.minnum.f64(double %x,double %hi)
  ret double %y
}

define internal void @start_joint(i64 %mode,i64 %n) {
entry:
  %active = icmp eq i64 %mode,82
  br i1 %active,label %lane,label %done
lane:
  %c = phi i64 [0,%entry],[%next,%advance]
  %r = call double @start_residual(i64 0,i64 %c)
  %bias = call double @calibrate(i64 %c,i64 %n,double %r)
  %pcm = icmp eq i64 %c,3
  %out = select i1 %pcm,i64 6,i64 %c
  %idx = mul i64 %out,9
  %first = add i64 %idx,108
  br label %knot
knot:
  %j = phi i64 [0,%lane],[%jn,%knot]
  %slot = add i64 %first,%j
  %p = getelementptr double,ptr @theta,i64 %slot
  call void @accum(ptr %p,double %bias)
  %jn = add i64 %j,1
  %end = icmp eq i64 %jn,9
  br i1 %end,label %advance,label %knot
advance:
  %next = add i64 %c,1
  %last = icmp eq i64 %next,4
  br i1 %last,label %done,label %lane
done:
  ret void
}
