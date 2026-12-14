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

; Warm the diagonal second moment on four disjoint prefix intervals.
@warm = internal global [468 x double] zeroinitializer
define internal void @warm_start(i64 %mode,i64 %n) {
entry:
  %enabled = icmp uge i64 %mode,83
  br i1 %enabled,label %part,label %done
part:
  %j = phi i64 [1,%entry],[%jn,%advance]
  %first = phi i64 [0,%entry],[%last,%advance]
  %top = mul i64 %n,%j
  %last = udiv i64 %top,4
  %loss = call double @evaluate(i64 %first,i64 %last,i1 true)
  %num = sub i64 %last,%first
  %nf = uitofp i64 %num to double
  br label %loop
loop:
  %k = phi i64 [0,%part],[%next,%loop]
  %g = call double @value(ptr @adj,i64 %k)
  %mean = fdiv double %g,%nf
  %square = fmul double %mean,%mean
  %term = fmul double %square,0.25
  %p = getelementptr double,ptr @warm,i64 %k
  call void @accum(ptr %p,double %term)
  %next = add i64 %k,1
  %end = icmp eq i64 %next,468
  br i1 %end,label %advance,label %loop
advance:
  %jn = add i64 %j,1
  %stop = icmp eq i64 %j,4
  br i1 %stop,label %done,label %part
done:
  ret void
}

define internal double @warm_step(i64 %mode,i64 %k,double %g,double %n) {
entry:
  %enabled = icmp uge i64 %mode,83
  br i1 %enabled,label %step,label %skip
skip:
  ret double %g
step:
  %p = getelementptr double,ptr @warm,i64 %k
  %prev = load double,ptr %p
  %mean = fdiv double %g,%n
  %square = fmul double %mean,%mean
  %delta = fsub double %square,%prev
  %stepSize = fmul double %delta,0.125
  %next = fadd double %prev,%stepSize
  store double %next,ptr %p
  %rms = call double @llvm.sqrt.f64(double %next)
  %den = fadd double %rms,0.00390625
  %scale = fdiv double 0.046875,%den
  %proposed = fmul double %g,%scale
  %skipEncoder = icmp uge i64 %k,108
  %early = icmp ult i64 %k,297
  %late = icmp uge i64 %k,387
  %isHead = or i1 %late,%early
  %head = and i1 %skipEncoder,%isHead
  %out = select i1 %head,double %proposed,double %g
  ret double %out
}
