; Exact full plane correction to half MSE for t*x*(1-x), with
; x in native normalized RGB. No transformed colors or pixel sampling.
define internal double @tone_plane(ptr %p,ptr %y,ptr %dy,double %t,ptr %dt,double %weight,i1 %back) {
  %x = call double @value(ptr %p,i64 0)
  %xx = call double @value(ptr %p,i64 2)
  %xy = call double @value(ptr %p,i64 4)
  %xxx = call double @value(ptr %p,i64 7)
  %xxy = call double @value(ptr %p,i64 11)
  %xxxx = call double @value(ptr %p,i64 13)
  %b = load double,ptr %y
  %g = call double @value(ptr %y,i64 3)
  %setting = load i64,ptr @waveMode
  %light = icmp uge i64 %setting,71
  %mid = fsub double %x,%xx
  %xmid = fsub double %xx,%xxx
  %ymid = fsub double %xy,%xxy
  %m = select i1 %light,double %x,double %mid
  %mx = select i1 %light,double %xx,double %xmid
  %my = select i1 %light,double %xy,double %ymid
  %tail = fsub double %xxx,%xxxx
  %middle2 = fsub double %xmid,%tail
  %m2 = select i1 %light,double %xx,double %middle2
  %prod = fmul double %m,%x
  %cov = fsub double %mx,%prod
  %v = fsub double %mx,%my
  %shift = fmul double %b,%m
  %gain = fmul double %g,%cov
  %u = fadd double %shift,%gain
  %cross = fadd double %u,%v
  %curvature = fmul double %t,%m2
  %wt = fmul double %t,%weight
  br i1 %back,label %grad,label %finish
grad:
  %db = fmul double %wt,%m
  %dg = fmul double %wt,%cov
  %slope = fadd double %cross,%curvature
  %gt = fmul double %slope,%weight
  %gp = getelementptr double,ptr %dy,i64 3
  call void @accum(ptr %dy,double %db)
  call void @accum(ptr %gp,double %dg)
  call void @accum(ptr %dt,double %gt)
  br label %finish
finish:
  %half = fmul double %curvature,0.5
  %sum = fadd double %cross,%half
  %cost = fmul double %wt,%sum
  ret double %cost
}

define internal double @tone_response(ptr %r,ptr %z,ptr %y,ptr %dz,ptr %dy,i1 %back) {
entry:
  %mode = load i64,ptr @waveMode
  %shared = icmp eq i64 %mode,69
  %separate = icmp eq i64 %mode,70
  %midtone = or i1 %shared,%separate
  %illumination = icmp uge i64 %mode,71
  %on = or i1 %midtone,%illumination
  %count = select i1 %separate,i64 3,i64 1
  %live = load i1,ptr @quant_live
  %apply = and i1 %on,%live
  br i1 %apply,label %prepare,label %skip
skip:
  ret double 0.0
prepare:
  %curves = alloca [3 x double]
  %gradient = alloca [3 x double]
  call void @llvm.memset.p0.i64(ptr %curves,i8 0,i64 24,i1 false)
  call void @llvm.memset.p0.i64(ptr %gradient,i8 0,i64 24,i1 false)
  call void @layer(i64 387,i64 3,i64 3,i64 %count,ptr %z,ptr %curves,ptr null,ptr null,i1 false)
  br label %loop
loop:
  %c = phi i64 [0,%prepare],[%next,%loop]
  %s = phi double [0.0,%prepare],[%sum,%loop]
  %idx = mul i64 %c,18
  %pos = add i64 %idx,7
  %p = getelementptr double,ptr %r,i64 %pos
  %out = getelementptr double,ptr %y,i64 %c
  %d = getelementptr double,ptr %dy,i64 %c
  %axis = select i1 %separate,i64 %c,i64 0
  %t = call double @value(ptr %curves,i64 %axis)
  %dt = getelementptr double,ptr %gradient,i64 %axis
  %w = call double @value(ptr @noise,i64 %c)
  %change = call double @tone_plane(ptr %p,ptr %out,ptr %d,double %t,ptr %dt,double %w,i1 %back)
  %sum = fadd double %s,%change
  %next = add i64 %c,1
  %last = icmp eq i64 %next,3
  br i1 %last,label %finish,label %loop
finish:
  br i1 %back,label %learn,label %done
learn:
  call void @layer(i64 387,i64 3,i64 3,i64 %count,ptr %z,ptr null,ptr %dz,ptr %gradient,i1 true)
  br label %done
done:
  ret double %sum
}

; Compete for a sum of three units of gain using full frame features.
@featureInput = internal global [303 x [3 x double]] zeroinitializer
define internal void @compete(i64 %i,ptr %z,ptr %dz,i1 %back) {
entry:
  %id = load i64,ptr @waveMode
  %competition = icmp eq i64 %id,72
  %normalize = icmp eq i64 %id,73
  %active = or i1 %competition,%normalize
  br i1 %active,label %prepare,label %exit
prepare:
  %saved = getelementptr [3 x double],ptr @featureInput,i64 %i
  br i1 %back,label %start,label %copy
copy:
  call void @llvm.memcpy.p0.p0.i64(ptr %saved,ptr %z,i64 24,i1 false)
  br label %start
start:
  br label %mass
mass:
  %k = phi i64 [0,%start],[%kn,%mass]
  %s = phi double [1.0,%start],[%den,%mass]
  %total = phi double [0.0,%start],[%dot,%mass]
  %v = call double @value(ptr %saved,i64 %k)
  %d = fsub double %v,4.0
  %sq = fmul double %d,%d
  %den = fadd double %s,%sq
  %scaled = fmul double %sq,3.0
  %adaptive = fadd double %scaled,1.0
  %num = select i1 %normalize,double 1.0,double %adaptive
  %a = fmul double %d,%num
  %src = select i1 %back,ptr %dz,ptr %saved
  %g = call double @value(ptr %src,i64 %k)
  %p = fmul double %a,%g
  %dot = fadd double %total,%p
  %kn = add i64 %k,1
  %stop = icmp eq i64 %kn,3
  br i1 %stop,label %reduce,label %mass
reduce:
  %fraction = fdiv double %dot,%den
  %root = call double @llvm.sqrt.f64(double %den)
  %divisor = select i1 %normalize,double %root,double %den
  %factor = select i1 %normalize,double 1.0,double 2.0
  %twice = fmul double %fraction,%factor
  %dst = select i1 %back,ptr %dz,ptr %z
  br label %loop
loop:
  %j = phi i64 [0,%reduce],[%next,%loop]
  %q = call double @value(ptr %saved,i64 %j)
  %x = fsub double %q,4.0
  %energy = fmul double %x,%x
  %gainFactor = select i1 %back,double 9.0,double 3.0
  %mult = select i1 %normalize,double 0.0,double %gainFactor
  %excess = fmul double %mult,%energy
  %m = fadd double %excess,1.0
  %h = call double @value(ptr %src,i64 %j)
  %input = select i1 %back,double %h,double %x
  %direct = fmul double %m,%input
  %correction = fmul double %twice,%x
  %gradient = fsub double %direct,%correction
  %result = select i1 %back,double %gradient,double %direct
  %normalized = fdiv double %result,%divisor
  %offset = select i1 %back,double 0.0,double 4.0
  %write = fadd double %normalized,%offset
  %addr = getelementptr double,ptr %dst,i64 %j
  store double %write,ptr %addr
  %next = add i64 %j,1
  %last = icmp eq i64 %next,3
  br i1 %last,label %exit,label %loop
exit:
  ret void
}

; Estimate training scale before the quantizer is active. All incoming
; splines are scaled together. Protect the completely flat case.
define internal double @start_gain(i64 %frames) {
entry:
  %n = mul i64 %frames,3
  %nf = uitofp i64 %n to double
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %s = phi double [0.0,%entry],[%sum,%loop]
  %x = call double @value(ptr @latent,i64 %i)
  %delta = fsub double %x,4.0
  %sq = fmul double %delta,%delta
  %sum = fadd double %s,%sq
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %exit,label %loop
exit:
  %mean = fdiv double %sum,%nf
  %rms = call double @llvm.sqrt.f64(double %mean)
  %safe = call double @llvm.maxnum.f64(double %rms,double 0.03125)
  %raw = fdiv double 0.15625,%safe
  %zero = fcmp oeq double %rms,0.0
  %gain = select i1 %zero,double 1.0,double %raw
  ret double %gain
}

define internal void @initialize_analysis(i64 %mode,i64 %split) {
entry:
  %normalize = icmp eq i64 %mode,74
  %centered = icmp eq i64 %mode,75
  %lifted = icmp uge i64 %mode,77
  %origin = or i1 %centered,%lifted
  %enabled = or i1 %normalize,%origin
  br i1 %enabled,label %estimate,label %exit
estimate:
  %unused = call double @evaluate(i64 0,i64 %split,i1 false)
  br i1 %origin,label %center,label %gain
center:
  call void @neutral_origin(i64 %split)
  ret void
gain:
  %scale = call double @start_gain(i64 %split)
  br label %loop
loop:
  %i = phi i64 [0,%gain],[%next,%loop]
  %p = getelementptr double,ptr @theta,i64 %i
  %x = load double,ptr %p
  %adjusted = fmul double %x,%scale
  store double %adjusted,ptr %p
  %next = add i64 %i,1
  %done = icmp eq i64 %next,108
  br i1 %done,label %exit,label %loop
exit:
  ret void
}

; Initial neutral point of each joint coordinate. Subtract the complete
; offset from one always present incoming edge per output, once.
define internal void @neutral_origin(i64 %n) {
entry:
  %nf = uitofp i64 %n to double
  %den = fmul double %nf,4.0
  br label %outer
outer:
  %lane = phi i64 [0,%entry],[%ln,%advance]
  br label %loop
loop:
  %i = phi i64 [0,%outer],[%next,%loop]
  %s = phi double [0.0,%outer],[%sum,%loop]
  %z = getelementptr [3 x double],ptr @latent,i64 %i
  %value = call double @value(ptr %z,i64 %lane)
  %d = fsub double %value,4.0
  %sum = fadd double %s,%d
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%n
  br i1 %end,label %mean,label %loop
mean:
  %offset = fdiv double %sum,%den
  %base = mul i64 %lane,9
  br label %write
write:
  %k = phi i64 [0,%mean],[%kn,%write]
  %idx = add i64 %base,%k
  %p = getelementptr double,ptr @theta,i64 %idx
  %old = load double,ptr %p
  %v = fsub double %old,%offset
  store double %v,ptr %p
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,9
  br i1 %last,label %advance,label %write
advance:
  %ln = add i64 %lane,1
  %done = icmp eq i64 %ln,3
  br i1 %done,label %exit,label %outer
exit:
  ret void
}
