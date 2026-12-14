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

; Store just the two output ranges used by warm_step. All values
; are nonnegative. Round binary32 to bfloat16, ties to even.
@priorBits = internal global [270 x i16] zeroinitializer
define internal i16 @encode_moment(double %v) {
  %f = fptrunc double %v to float
  %bits = bitcast float %f to i32
  %top = lshr i32 %bits,16
  %odd = and i32 %top,1
  %bias = add i32 %odd,32767
  %rounded = add i32 %bits,%bias
  %word = lshr i32 %rounded,16
  %code = trunc i32 %word to i16
  ret i16 %code
}

define internal void @transfer_prior(i1 %pack) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %joint = icmp ult i64 %i,189
  %off = select i1 %joint,i64 108,i64 198
  %k = add i64 %off,%i
  %p = getelementptr double,ptr @warm,i64 %k
  %q = getelementptr i16,ptr @priorBits,i64 %i
  br i1 %pack,label %save,label %load
save:
  %v = load double,ptr %p
  %word = call i16 @encode_moment(double %v)
  store i16 %word,ptr %q
  br label %advance
load:
  %raw = load i16,ptr %q
  %wide = zext i16 %raw to i32
  %bits = shl i32 %wide,16
  %f = bitcast i32 %bits to float
  %restored = fpext float %f to double
  store double %restored,ptr %p
  br label %advance
advance:
  %next = add i64 %i,1
  %last = icmp eq i64 %next,270
  br i1 %last,label %done,label %loop
done:
  ret void
}
define internal void @reload_prior(i64 %mode) {
  %on = icmp eq i64 %mode,84
  br i1 %on,label %run,label %done
run:
  call void @transfer_prior(i1 true)
  call void @llvm.memset.p0.i64(ptr @warm,i8 0,i64 3744,i1 false)
  call void @transfer_prior(i1 false)
  br label %done
done:
  ret void
}

; Remove one reachable illumination knot, repeat the frozen 27 word
; search over the complete held segment and restore before the next.
@margfmt = private constant [29 x i8] c"knot %lld %.12g %.12g %.12g\0A\00"
define internal void @marginal(i64 %mode,i64 %first,i64 %end,double %baseline,double %visual,double %audio) {
entry:
  %on = icmp eq i64 %mode,85
  br i1 %on,label %loop,label %done
loop:
  %j = phi i64 [0,%entry],[%next,%loop]
  %lane = udiv i64 %j,3
  %delta = urem i64 %j,3
  %off = mul i64 %lane,27
  %a = add i64 %off,390
  %k = add i64 %a,%delta
  %p = getelementptr double,ptr @theta,i64 %k
  %w = load double,ptr %p
  store double 0.0,ptr %p
  %v = call double @evaluate(i64 %first,i64 %end,i1 false)
  %rgb = load double,ptr @visual
  %pcm = load double,ptr @sound
  store double %w,ptr %p
  %dj = fsub double %v,%baseline
  %dr = fsub double %rgb,%visual
  %da = fsub double %pcm,%audio
  %printed = call i32 (ptr,...) @printf(ptr @margfmt,i64 %k,double %dj,double %dr,double %da)
  %next = add i64 %j,1
  %last = icmp eq i64 %next,9
  br i1 %last,label %verify,label %loop
verify:
  %again = call double @evaluate(i64 %first,i64 %end,i1 false)
  %same = fcmp oeq double %again,%baseline
  br i1 %same,label %done,label %fail
fail:
  call void @exit(i32 1)
  unreachable
done:
  ret void
}

; One gain for all present observations. The encoder input is fixed
; data, so normalization requires no learned parameter derivative.
define internal void @sync_inputs(ptr %x,i64 %n,i64 %mode) {
entry:
  %on = icmp eq i64 %mode,86
  br i1 %on,label %read,label %done
read:
  %i = phi i64 [0,%entry],[%next,%read]
  %peak = phi double [5.0,%entry],[%high,%read]
  %v = call double @value(ptr %x,i64 %i)
  %mag = call double @llvm.fabs.f64(double %v)
  %high = call double @llvm.maxnum.f64(double %peak,double %mag)
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%n
  br i1 %end,label %scale,label %read
scale:
  %gain = fdiv double 5.0,%high
  br label %write
write:
  %j = phi i64 [0,%scale],[%jn,%write]
  %p = getelementptr double,ptr %x,i64 %j
  %old = load double,ptr %p
  %new = fmul double %old,%gain
  store double %new,ptr %p
  %jn = add i64 %j,1
  %last = icmp eq i64 %jn,%n
  br i1 %last,label %done,label %write
done:
  ret void
}

; Offset calibration uses only the training prefix. The four ranges
; belong to the fitted model and would need signaling in a stream.
@offsetRanges = internal global [4 x double] zeroinitializer
define internal void @calibrate_ranges(i64 %mode,i64 %n) {
entry:
  %use = icmp eq i64 %mode,87
  br i1 %use,label %lane,label %done
lane:
  %c = phi i64 [0,%entry],[%cn,%store]
  br label %frame
frame:
  %i = phi i64 [0,%lane],[%next,%frame]
  %s = phi double [0.0,%lane],[%sum,%frame]
  %x = call double @start_residual(i64 %i,i64 %c)
  %sq = fmul double %x,%x
  %sum = fadd double %s,%sq
  %next = add i64 %i,1
  %last = icmp eq i64 %next,%n
  br i1 %last,label %store,label %frame
store:
  %nf = uitofp i64 %n to double
  %mean = fdiv double %sum,%nf
  %rms = call double @llvm.sqrt.f64(double %mean)
  %radius = fmul double %rms,32.0
  %r = call double @llvm.maxnum.f64(double %radius,double 0.03125)
  %p = getelementptr double,ptr @offsetRanges,i64 %c
  store double %r,ptr %p
  %cn = add i64 %c,1
  %end = icmp eq i64 %cn,4
  br i1 %end,label %done,label %lane
done:
  ret void
}

define internal void @bounded_offsets(ptr %y,ptr %dy,i64 %n,i1 %back) {
entry:
  %mode = load i64,ptr @waveMode
  %use = icmp eq i64 %mode,87
  %lanes = sub i64 %n,3
  br i1 %use,label %loop,label %done
loop:
  %c = phi i64 [0,%entry],[%next,%advance]
  %pcm = icmp eq i64 %c,3
  %k = select i1 %pcm,i64 6,i64 %c
  %p = getelementptr double,ptr %y,i64 %k
  %v = load double,ptr %p
  %r = call double @value(ptr @offsetRanges,i64 %c)
  %a = call double @llvm.fabs.f64(double %v)
  %rel = fdiv double %a,%r
  br i1 %back,label %grad,label %forward
forward:
  %den = fadd double %rel,1.0
  %out = fdiv double %v,%den
  store double %out,ptr %p
  br label %advance
grad:
  %u = fsub double 1.0,%rel
  %slope = fmul double %u,%u
  %d = getelementptr double,ptr %dy,i64 %k
  %g = load double,ptr %d
  %chain = fmul double %slope,%g
  store double %chain,ptr %d
  br label %advance
advance:
  %next = add i64 %c,1
  %last = icmp eq i64 %next,%lanes
  br i1 %last,label %done,label %loop
done:
  ret void
}

; Prefer lower prefix loss subject to a 1% retention budget on the
; earliest quarter. If the running minimum moves past the incumbent,
; replace it immediately. Only final inference weights are restored.
@kept = internal global [468 x double] zeroinitializer
@bestEarly = internal global double 1.0e+30
@keptEarly = internal global double 1.0e+30
@keptLoss = internal global double 1.0e+30
@keptEpoch = internal global i64 0
@retainFmt = private constant [31 x i8] c"retain %lld %.12g %.12g %.12g\0A\00"

define internal i1 @keep_check(double %best,double %prev,double %loss,double %early,double %cost) {
  %cap = fmul double %best,1.01
  %in = fcmp ole double %early,%cap
  %expired = fcmp ogt double %prev,%cap
  %lower = fcmp olt double %cost,%loss
  %better = or i1 %expired,%lower
  %update = and i1 %in,%better
  ret i1 %update
}

define internal void @retain(i64 %mode,i64 %n,i64 %epoch,i1 %last) {
entry:
  %on = icmp eq i64 %mode,88
  br i1 %on,label %score,label %done
score:
  store i1 true,ptr @reporting
  %end = udiv i64 %n,4
  %early = call double @evaluate(i64 0,i64 %end,i1 false)
  %loss = call double @evaluate(i64 0,i64 %n,i1 false)
  %old = load double,ptr @bestEarly
  %best = call double @llvm.minnum.f64(double %old,double %early)
  store double %best,ptr @bestEarly
  %prev = load double,ptr @keptEarly
  %cost = load double,ptr @keptLoss
  %take = call i1 @keep_check(double %best,double %prev,double %cost,double %early,double %loss)
  br i1 %take,label %save,label %finish
save:
  store double %loss,ptr @keptLoss
  store double %early,ptr @keptEarly
  store i64 %epoch,ptr @keptEpoch
  call void @llvm.memcpy.p0.p0.i64(ptr @kept,ptr @theta,i64 3744,i1 false)
  br label %finish
finish:
  store i1 false,ptr @reporting
  br i1 %last,label %restore,label %done
restore:
  store i1 true,ptr @reporting
  call void @llvm.memcpy.p0.p0.i64(ptr @theta,ptr @kept,i64 3744,i1 false)
  %again = call double @evaluate(i64 0,i64 %end,i1 false)
  %idx = load i64,ptr @keptEpoch
  %saved = load double,ptr @keptEarly
  %ok = fcmp oeq double %saved,%again
  %cap = fmul double %best,1.01
  %safe = fcmp ole double %again,%cap
  %valid = and i1 %ok,%safe
  br i1 %valid,label %log,label %fail
log:
  store i1 false,ptr @reporting
  %printed = call i32 (ptr,...) @printf(ptr @retainFmt,i64 %idx,double %best,double %early,double %again)
  br label %done
fail:
  call void @exit(i32 1)
  unreachable
done:
  ret void
}
