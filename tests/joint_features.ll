; Optional additional analysis edges. Inputs may only use decoded
; observations at or before this frame, without crossing the split.
define internal void @features(i64 %i,i64 %first,ptr %x,ptr %z,ptr %dz,i1 %back) {
entry:
  %mode = load i64,ptr @setting
  %buf = alloca [3 x double],align 16
  %db = alloca [3 x double],align 16
  call void @llvm.memset.p0.i64(ptr %db,i8 0,i64 24,i1 false)
  switch i64 %mode,label %done [
    i64 20,label %resetPrior
    i64 15,label %lag
    i64 12,label %dynamic
    i64 11,label %pairs
  ]
dynamic:
  %activity = call double @innovation(i64 %i,i64 %first)
  store double %activity,ptr %buf
  br label %combine
resetPrior:
  %key = getelementptr i64,ptr @reset,i64 %i
  %flag = load i64,ptr %key
  %start = icmp eq i64 %flag,1
  br i1 %start,label %reference,label %done
reference:
  %green = call double @value(ptr %x,i64 0)
  %blue = call double @value(ptr %x,i64 1)
  %red = call double @value(ptr %x,i64 2)
  %gb = fadd double %green,%blue
  %rgb = fadd double %gb,%red
  %avg = fdiv double %rgb,3.0
  store double %avg,ptr %buf
  call void @accum(ptr @probe,double 1.0)
  br label %combine
lag:
  %pcm = getelementptr [58 x double],ptr @rows,i64 %i,i64 1
  %samples = load double,ptr %pcm
  %has = fcmp ogt double %samples,0.0
  br i1 %has,label %delayed,label %done
delayed:
  call void @trace_lag(i64 %i,i64 %first,ptr %buf,i1 %back)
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
  %count = phi i64 [3,%pairs],[1,%reference],[2,%delayed],[1,%dynamic]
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
define internal void @gate(i64 %i,i64 %first,ptr %x,ptr %dx,i1 %back) {
entry:
  %mode = load i64,ptr @setting
  %both = icmp eq i64 %mode,13
  %var = icmp eq i64 %mode,14
  %enabled = or i1 %both,%var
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
  %mean = fdiv double %scaled,3.0
  %risk = call double @uncertainty(i64 %i,i64 %first)
  %brightness = select i1 %var,double %risk,double %mean
  %start = select i1 %var,i64 3,i64 0
  %energy = fmul double %a,32.0
  br label %lane
lane:
  %c = phi i64 [%start,%read],[%next,%advance]
  %audio = icmp eq i64 %c,3
  %cond = select i1 %audio,double %brightness,double %energy
  %index = mul i64 %c,18
  %offset = add i64 %index,7
  %key = select i1 %audio,i64 2,i64 %offset
  %raw = call double @value(ptr %row,i64 %key)
  %scale = select i1 %audio,double 32.0,double 8.0
  %value = fmul double %raw,%scale
  %indexGate = sub i64 %c,%start
  %slot = mul i64 %indexGate,9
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

; Estimate uncertainty by the variance of temporal differences after
; subtracting the change in mean. A uniform brightness change contributes zero.
define internal double @uncertainty(i64 %i,i64 %first) {
entry:
  %boundary = icmp eq i64 %i,%first
  br i1 %boundary,label %start,label %pair
start:
  ret double 0.0
pair:
  %prev = sub i64 %i,1
  br label %loop
loop:
  %c = phi i64 [0,%pair],[%next,%loop]
  %sum = phi double [0.0,%pair],[%total,%loop]
  %stride = mul i64 %c,18
  %key = add i64 %stride,7
  %p = getelementptr [58 x double],ptr @rows,i64 %i,i64 %key
  %q = getelementptr [58 x double],ptr @rows,i64 %prev,i64 %key
  %a = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %b = call double @centered(ptr %q,ptr %q,i64 0,i64 2)
  %cross = call double @centered(ptr %p,ptr %q,i64 0,i64 9)
  %both = fadd double %a,%b
  %twice = fmul double %cross,2.0
  %var = fsub double %both,%twice
  %total = fadd double %sum,%var
  %next = add i64 %c,1
  %end = icmp eq i64 %next,3
  br i1 %end,label %done,label %loop
done:
  %pos = call double @llvm.maxnum.f64(double %total,double 0.0)
  %num = fmul double %pos,8.0
  %den = fadd double %pos,0.0009765625
  %out = fdiv double %num,%den
  ret double %out
}

; Compare current sound with past visual activity and vice versa.
; State is driven by decoded observations only. Cache both directions
; so the reverse pass sees the same history as the forward pass.
@trace_pair = internal global [303 x [2 x double]] zeroinitializer
@lag_pair = internal global [303 x [2 x double]] zeroinitializer
define internal void @trace_lag(i64 %i,i64 %first,ptr %buf,i1 %back) {
entry:
  %p = getelementptr [2 x double],ptr @lag_pair,i64 %i
  br i1 %back,label %read,label %update
update:
  %change = call double @innovation(i64 %i,i64 %first)
  %rms = getelementptr [58 x double],ptr @rows,i64 %i,i64 2
  %raw = load double,ptr %rms
  %amp = fmul double %raw,32.0
  %level = call double @llvm.minnum.f64(double %amp,double 8.0)
  %flag = getelementptr i64,ptr @reset,i64 %i
  %key = load i64,ptr %flag
  %restart = icmp ne i64 %key,0
  %begin = icmp eq i64 %i,%first
  %clear = or i1 %begin,%restart
  %motion = select i1 %clear,double 0.0,double %change
  br i1 %clear,label %seed,label %past
seed:
  br label %combine
past:
  %prev = sub i64 %i,1
  %q = getelementptr [2 x double],ptr @trace_pair,i64 %prev
  %oldv = call double @value(ptr %q,i64 0)
  %olda = call double @value(ptr %q,i64 1)
  br label %combine
combine:
  %v = phi double [0.0,%seed],[%oldv,%past]
  %a = phi double [0.0,%seed],[%olda,%past]
  %x = fmul double %v,%level
  %y = fmul double %a,%motion
  %lead = fmul double %x,0.125
  %lag = fmul double %y,0.125
  %other = getelementptr double,ptr %p,i64 1
  store double %lead,ptr %p
  store double %lag,ptr %other
  %diff = fsub double %lead,%lag
  %mag = call double @llvm.fabs.f64(double %diff)
  call void @accum(ptr @probe,double %mag)
  %here = getelementptr [2 x double],ptr @trace_pair,i64 %i
  %next = getelementptr double,ptr %here,i64 1
  %vm = fmul double %v,0.5
  %am = fmul double %a,0.5
  %vc = fmul double %motion,0.5
  %ac = fmul double %level,0.5
  %vnew = fadd double %vm,%vc
  %anew = fadd double %am,%ac
  store double %vnew,ptr %here
  store double %anew,ptr %next
  br label %read
read:
  call void @llvm.memcpy.p0.p0.i64(ptr %buf,ptr %p,i64 16,i1 false)
  ret void
}

; Feed the last learned common brightness shift through a trainable
; recurrent spline. Its adjoint reaches all preceding states until reset.
define internal void @exposure(i64 %i,i64 %first,i1 %back) {
entry:
  %mode = load i64,ptr @setting
  %enabled = icmp eq i64 %mode,16
  %after = icmp ugt i64 %i,%first
  %key = getelementptr i64,ptr @reset,i64 %i
  %flag = load i64,ptr %key
  %continued = icmp eq i64 %flag,0
  %history = and i1 %continued,%after
  %run = and i1 %history,%enabled
  br i1 %run,label %compute,label %done
compute:
  %prev = sub i64 %i,1
  %p = getelementptr [7 x double],ptr @pred,i64 %prev
  %a = call double @value(ptr %p,i64 0)
  %b = call double @value(ptr %p,i64 1)
  %c = call double @value(ptr %p,i64 2)
  %ab = fadd double %a,%b
  %sum = fadd double %ab,%c
  %scaled = fmul double %sum,8.0
  %x = fadd double %scaled,4.0
  %d = getelementptr [7 x double],ptr @partial,i64 %i
  %u = call double @value(ptr %d,i64 0)
  %v = call double @value(ptr %d,i64 1)
  %w = call double @value(ptr %d,i64 2)
  %uv = fadd double %u,%v
  %dy = fadd double %uv,%w
  %val = call double @spline(i64 297,double %x,double %dy,i1 %back)
  %dx = fmul double %val,8.0
  %step = select i1 %back,double %dx,double %val
  %now = getelementptr [7 x double],ptr @pred,i64 %i
  %old = getelementptr [7 x double],ptr @partial,i64 %prev
  %dst = select i1 %back,ptr %old,ptr %now
  %mag = call double @llvm.fabs.f64(double %step)
  call void @accum(ptr @probe,double %mag)
  br label %loop
loop:
  %j = phi i64 [0,%compute],[%next,%loop]
  %q = getelementptr double,ptr %dst,i64 %j
  call void @accum(ptr %q,double %step)
  %next = add i64 %j,1
  %end = icmp eq i64 %next,3
  br i1 %end,label %done,label %loop
done:
  ret void
}

; Preserve the common brightness term and bound the chromatic residual
; about it. Thus any running average of a pairwise bias difference is
; bounded by 2/64, irrespective of the length of the window.
@colorSlope = internal global [303 x [3 x double]] zeroinitializer
define internal void @neutral_limit(i64 %i,i1 %back) {
entry:
  %mode = load i64,ptr @setting
  %on = icmp eq i64 %mode,17
  br i1 %on,label %mean,label %done
mean:
  %p = getelementptr [7 x double],ptr @pred,i64 %i
  %d = getelementptr [7 x double],ptr @partial,i64 %i
  %a = call double @value(ptr %p,i64 0)
  %b = call double @value(ptr %p,i64 1)
  %c = call double @value(ptr %p,i64 2)
  %pair = fadd double %a,%b
  %sum = fadd double %pair,%c
  %mu = fdiv double %sum,3.0
  br label %loop
loop:
  %j = phi i64 [0,%mean],[%next,%advance]
  %acc = phi double [0.0,%mean],[%total,%advance]
  %slot = getelementptr [3 x double],ptr @colorSlope,i64 %i,i64 %j
  br i1 %back,label %reverse,label %forward
forward:
  %q = getelementptr double,ptr %p,i64 %j
  %v = load double,ptr %q
  %diff = fsub double %v,%mu
  %mag = call double @llvm.fabs.f64(double %diff)
  %s = fmul double %mag,64.0
  %den = fadd double %s,1.0
  %gain = fdiv double 1.0,%den
  %slope = fmul double %gain,%gain
  store double %slope,ptr %slot
  %bounded = fmul double %diff,%gain
  %out = fadd double %mu,%bounded
  store double %out,ptr %q
  %absolute = call double @llvm.fabs.f64(double %bounded)
  %old = load double,ptr @probe
  %high = call double @llvm.maxnum.f64(double %absolute,double %old)
  store double %high,ptr @probe
  br label %advance
reverse:
  %factor = load double,ptr %slot
  %g = getelementptr double,ptr %d,i64 %j
  %dy = load double,ptr %g
  %local = fmul double %factor,%dy
  store double %local,ptr %g
  %rem = fsub double %dy,%local
  %add = fadd double %acc,%rem
  br label %advance
advance:
  %total = phi double [0.0,%forward],[%add,%reverse]
  %next = add i64 %j,1
  %last = icmp eq i64 %next,3
  br i1 %last,label %finish,label %loop
finish:
  br i1 %back,label %share,label %done
share:
  %shared = fdiv double %total,3.0
  %y = getelementptr double,ptr %d,i64 1
  %z = getelementptr double,ptr %d,i64 2
  call void @accum(ptr %d,double %shared)
  call void @accum(ptr %y,double %shared)
  call void @accum(ptr %z,double %shared)
  br label %done
done:
  ret void
}

; Emphasize abrupt source cuts and their next two frames. Source
; products are consumed only during fitting, never at inference.
define internal void @cuts(i64 %limit) {
entry:
  br label %frame
frame:
  %i = phi i64 [0,%entry],[%next,%update]
  %memory = phi double [0.0,%entry],[%moving,%update]
  %tail = phi double [0.0,%entry],[%after,%update]
  %sum = phi double [0.0,%entry],[%total,%update]
  %begin = icmp eq i64 %i,0
  br i1 %begin,label %initial,label %channel
initial:
  br label %update
channel:
  %c = phi i64 [0,%frame],[%cn,%channel]
  %v = phi double [0.0,%frame],[%energy,%channel]
  %stride = mul i64 %c,18
  %index = add i64 %stride,10
  %ptr = getelementptr [58 x double],ptr @rows,i64 %i,i64 %index
  %a = call double @value(ptr %ptr,i64 0)
  %b = call double @value(ptr %ptr,i64 -58)
  %ab = call double @value(ptr %ptr,i64 7)
  %s = fadd double %a,%b
  %twice = fmul double %ab,2.0
  %change = fsub double %s,%twice
  %energy = fadd double %v,%change
  %cn = add i64 %c,1
  %ready = icmp eq i64 %cn,3
  br i1 %ready,label %detect,label %channel
detect:
  %high = fmul double %memory,2.0
  %threshold = call double @llvm.maxnum.f64(double %high,double 0.001953125)
  %jump = fcmp ogt double %energy,%threshold
  %past = fmul double %memory,0.875
  %new = fmul double %energy,0.125
  %avg = fadd double %past,%new
  %early = icmp eq i64 %i,1
  %smooth = select i1 %early,double %energy,double %avg
  %fresh = select i1 %early,i1 false,i1 %jump
  %inc = select i1 %fresh,double 1.0,double %tail
  br label %update
update:
  %extra = phi double [0.0,%initial],[%inc,%detect]
  %moving = phi double [0.0,%initial],[%smooth,%detect]
  %half = fmul double %extra,0.5
  %small = fcmp olt double %half,0.25
  %after = select i1 %small,double 0.0,double %half
  %w = fadd double %extra,1.0
  %out = getelementptr double,ptr @rarity,i64 %i
  store double %w,ptr %out
  %total = fadd double %sum,%w
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%limit
  br i1 %done,label %end,label %frame
end:
  call void @normalize_schedule(i64 %limit,double %total)
  ret void
}

; Reconstruct the mean loss specifically on the emphasized training
; region. Zero denotes that no frame received an increased weight.
define internal double @focused(i64 %limit) {
entry:
  %floor = call double @value(ptr @rarity,i64 0)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %n = phi double [0.0,%entry],[%nn,%loop]
  %s = phi double [0.0,%entry],[%sn,%loop]
  %r = getelementptr [58 x double],ptr @rows,i64 %i
  %y = getelementptr [7 x double],ptr @pred,i64 %i
  %d = getelementptr [7 x double],ptr @partial,i64 %i
  %rgb = call double @objective(i64 12,ptr %r,ptr %y,ptr %d,i64 %i,i64 0)
  %x = call double @value(ptr %r,i64 2)
  %a = call double @value(ptr %r,i64 3)
  %delta = call double @value(ptr %y,i64 6)
  %out = fadd double %x,%delta
  %error = fsub double %out,%a
  %pcm = call double @half_square(double %error)
  %loss = fadd double %rgb,%pcm
  %factor = call double @value(ptr @rarity,i64 %i)
  %extra = fsub double %factor,%floor
  %part = fmul double %loss,%extra
  %sn = fadd double %s,%part
  %nn = fadd double %n,%extra
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%limit
  br i1 %done,label %end,label %loop
end:
  %den = call double @llvm.maxnum.f64(double %nn,double 1.0e-12)
  %avg = fdiv double %sn,%den
  ret double %avg
}

; On constant rate native tracks, the interleaved extent is proportional
; to time. Without PCM, video has a fixed 30 Hz presentation period.
define internal void @duration(i64 %count) {
entry:
  %initial = call double @value(ptr @rows,i64 1)
  %silent = fcmp oeq double %initial,0.0
  br label %frame
frame:
  %i = phi i64 [0,%entry],[%next,%save]
  %sum = phi double [0.0,%entry],[%total,%save]
  %p = getelementptr [58 x double],ptr @rows,i64 %i,i64 1
  %extent = load double,ptr %p
  %missing = fcmp oeq double %extent,0.0
  %same = icmp eq i1 %missing,%silent
  br i1 %same,label %save,label %fail
save:
  %time = select i1 %silent,double 1.0,double %extent
  %dst = getelementptr double,ptr @rarity,i64 %i
  store double %time,ptr %dst
  %total = fadd double %sum,%time
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%count
  br i1 %done,label %normalize,label %frame
normalize:
  call void @normalize_schedule(i64 %count,double %total)
  ret void
fail:
  call void @exit(i32 1)
  unreachable
}

; A single expansion factor preserves relative feature units. Derive
; it from the larger normalized temporal RGB or envelope excursion.
define internal double @stretch(i64 %i,i64 %first) {
  %history = icmp ugt i64 %i,%first
  %flag = getelementptr i64,ptr @reset,i64 %i
  %key = load i64,ptr %flag
  %continued = icmp eq i64 %key,0
  %use = and i1 %history,%continued
  br i1 %use,label %measure,label %plain
plain:
  ret double 1.0
measure:
  %energy = call double @innovation(i64 %i,i64 %first)
  %p = getelementptr [58 x double],ptr @rows,i64 %i,i64 2
  %now = load double,ptr %p
  %prev = call double @value(ptr %p,i64 -58)
  %delta = fsub double %now,%prev
  %abs = call double @llvm.fabs.f64(double %delta)
  %sound = fmul double %abs,64.0
  %peak = call double @llvm.maxnum.f64(double %sound,double %energy)
  %excess = fsub double %peak,7.0
  %active = call double @llvm.maxnum.f64(double %excess,double 0.0)
  %bounded = call double @llvm.minnum.f64(double %active,double 4.0)
  %extra = fmul double %bounded,0.125
  %result = fadd double %extra,1.0
  ret double %result
}
