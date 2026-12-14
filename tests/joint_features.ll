; Optional additional analysis edges. Inputs may only use decoded
; observations at or before this frame, without crossing the split.
define internal void @features(i64 %i,i64 %first,ptr %x,ptr %z,ptr %dz,i1 %back) {
entry:
  %mode = load i64,ptr @setting
  %buf = alloca [3 x double],align 16
  %db = alloca [3 x double],align 16
  call void @llvm.memset.p0.i64(ptr %db,i8 0,i64 24,i1 false)
  switch i64 %mode,label %done [
    i64 12,label %dynamic
    i64 11,label %pairs
  ]
dynamic:
  %activity = call double @innovation(i64 %i,i64 %first)
  store double %activity,ptr %buf
  br label %combine
pairs:
  %j = phi i64 [0,%entry],[%next,%pairs]
  %next = add i64 %j,1
  %last = icmp eq i64 %next,3
  %k = select i1 %last,i64 0,i64 %next
  %u = call double @value(ptr %x,i64 %j)
  %v = call double @value(ptr %x,i64 %k)
  %a = fsub double %u,4.0
  %b = fsub double %v,4.0
  %joint = fmul double %a,%b
  %quarter = fmul double %joint,0.25
  %product = fadd double %quarter,4.0
  %dst = getelementptr double,ptr %buf,i64 %j
  store double %product,ptr %dst
  br i1 %last,label %combine,label %pairs
combine:
  %count = phi i64 [3,%pairs],[1,%dynamic]
  call void @layer(i64 297,i64 3,i64 %count,i64 3,ptr %buf,ptr %z,ptr %db,ptr %dz,i1 %back)
  br label %done
done:
  ret void
}

; Aggregate decoded innovation energy using the measured cross product
; at each native pixel. Never read a reference outside the partition.
define internal double @innovation(i64 %i,i64 %first) {
entry:
  %boundary = icmp eq i64 %i,%first
  br i1 %boundary,label %empty,label %pair
empty:
  ret double 0.0
pair:
  %prev = sub i64 %i,1
  br label %channel
channel:
  %c = phi i64 [0,%pair],[%cn,%channel]
  %sum = phi double [0.0,%pair],[%total,%channel]
  %lane = mul i64 %c,18
  %idx = add i64 %lane,9
  %now = getelementptr [58 x double],ptr @rows,i64 %i,i64 %idx
  %then = getelementptr [58 x double],ptr @rows,i64 %prev,i64 %idx
  %a = load double,ptr %now
  %b = load double,ptr %then
  %ab = call double @value(ptr %now,i64 7)
  %s = fadd double %a,%b
  %twice = fmul double %ab,2.0
  %err = fsub double %s,%twice
  %total = fadd double %sum,%err
  %cn = add i64 %c,1
  %done = icmp eq i64 %cn,3
  br i1 %done,label %result,label %channel
result:
  %positive = call double @llvm.maxnum.f64(double %total,double 0.0)
  %scaled = fmul double %positive,8.0
  %den = fadd double %positive,0.0009765625
  %value = fdiv double %scaled,%den
  ret double %value
}

; Learn each gate solely from the other modality. The three color
; gates read normalized RMS. The PCM gate reads mean decoded intensity.
define internal void @gate(i64 %i,ptr %x,ptr %dx,i1 %back) {
entry:
  %mode = load i64,ptr @setting
  %enabled = icmp eq i64 %mode,13
  %row = getelementptr [58 x double],ptr @rows,i64 %i
  %extent = call double @value(ptr %row,i64 1)
  %present = fcmp ogt double %extent,0.0
  %live = and i1 %enabled,%present
  br i1 %live,label %read,label %done
read:
  %g = call double @value(ptr %row,i64 7)
  %b = call double @value(ptr %row,i64 25)
  %r = call double @value(ptr %row,i64 43)
  %a = call double @value(ptr %row,i64 2)
  %gb = fadd double %g,%b
  %rgb = fadd double %gb,%r
  %scaled = fmul double %rgb,8.0
  %brightness = fdiv double %scaled,3.0
  %energy = fmul double %a,32.0
  br label %lane
lane:
  %c = phi i64 [0,%read],[%next,%advance]
  %audio = icmp eq i64 %c,3
  %cond = select i1 %audio,double %brightness,double %energy
  %index = mul i64 %c,18
  %offset = add i64 %index,7
  %key = select i1 %audio,i64 2,i64 %offset
  %raw = call double @value(ptr %row,i64 %key)
  %scale = select i1 %audio,double 32.0,double 8.0
  %value = fmul double %raw,%scale
  %slot = mul i64 %c,9
  %pos = add i64 %slot,297
  %curve = call double @spline(i64 %pos,double %cond,double 0.0,i1 false)
  %abs = call double @llvm.fabs.f64(double %curve)
  %den = fadd double %abs,1.0
  %gain = fdiv double 0.5,%den
  %amount = fmul double %value,%gain
  br i1 %back,label %reverse,label %apply
apply:
  %shift = fmul double %amount,%curve
  %product = fadd double %value,%shift
  %p = getelementptr double,ptr %x,i64 %c
  store double %product,ptr %p
  %mag = call double @llvm.fabs.f64(double %shift)
  call void @accum(ptr @probe,double %mag)
  br label %advance
reverse:
  %d = call double @value(ptr %dx,i64 %c)
  %scaleGrad = fdiv double %amount,%den
  %adjoint = fmul double %scaleGrad,%d
  call double @spline(i64 %pos,double %cond,double %adjoint,i1 true)
  br label %advance
advance:
  %next = add i64 %c,1
  %end = icmp eq i64 %next,4
  br i1 %end,label %done,label %lane
done:
  ret void
}
