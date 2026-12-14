 ; Offline joint response experiment. Every learned edge owns nine knots.
; A single hidden vector feeds RGB means, contrast and native RMS together.
@theta = internal global [512 x double] zeroinitializer
@adj = internal global [512 x double] zeroinitializer
@setting = internal global i64 0
@width = internal global i64 297
@visual = internal global double 0.0
@sound = internal global double 0.0
@mass = internal global [512 x double] zeroinitializer
@probe = internal global double 0.0
@latent = internal global [303 x [3 x double]] zeroinitializer
@residual = internal global [303 x [3 x double]] zeroinitializer
@entryval = internal global [303 x [4 x double]] zeroinitializer

; Fixed reproducible symmetry break with distinct directions on each edge.
define internal void @seed() {
entry:
  %size = load i64,ptr @width
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %a = mul i64 %i,67
  %b = add i64 %a,17
  %r = urem i64 %b,127
  %k = sub i64 %r,63
  %f = sitofp i64 %k to double
  %encoder = icmp ult i64 %i,108
  %method = load i64,ptr @waveMode
  %fold = icmp eq i64 %method,76
  %normalizer = select i1 %fold,double 128.0,double 512.0
  %s = select i1 %encoder,double %normalizer,double 8192.0
  %seed = fdiv double %f,%s
  %center = icmp eq i64 %size,298
  %last = icmp eq i64 %i,297
  %zero = and i1 %center,%last
  %mode = load i64,ptr @setting
  %restart = icmp eq i64 %mode,20
  %unity = icmp eq i64 %mode,24
  %prior = or i1 %restart,%unity
  %extra = icmp uge i64 %i,297
  %reset = and i1 %prior,%extra
  %clear = or i1 %reset,%zero
  %x = select i1 %clear,double 0.0,double %seed
  %p = getelementptr double,ptr @theta,i64 %i
  store double %x,ptr %p
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%size
  br i1 %done,label %end,label %loop
end:
  ret void
}

; Evaluate a learned univariate spline, or accumulate its exact transpose.
; Saturated supports have zero external derivative.
%JointBasis = type { i64, double, double, double, i1, i1 }
define internal %JointBasis @joint_basis(double %x) {
entry:
  %v = call double @llvm.maxnum.f64(double %x,double 0.0)
  %u = call double @llvm.minnum.f64(double %v,double 8.0)
  %bin = fptoui double %u to i64
  %last = icmp eq i64 %bin,8
  %k = select i1 %last,i64 7,i64 %bin
  %f = uitofp i64 %k to double
  %core = fsub double %u,%f
  %policy = load i64,ptr @setting
  %tails = icmp eq i64 %policy,22
  %distance = fsub double %x,%u
  %absolute = call double @llvm.fabs.f64(double %distance)
  %twice = fmul double %absolute,2.0
  %den = fadd double %twice,1.0
  %over = fdiv double %distance,%den
  %shift = select i1 %tails,double %over,double 0.0
  %r = fadd double %core,%shift
  %l = fsub double 1.0,%r
  %inside = fcmp oeq double %u,%x
  %b0 = insertvalue %JointBasis poison,i64 %k,0
  %b1 = insertvalue %JointBasis %b0,double %l,1
  %b2 = insertvalue %JointBasis %b1,double %r,2
  %b3 = insertvalue %JointBasis %b2,double %den,3
  %b4 = insertvalue %JointBasis %b3,i1 %tails,4
  %b5 = insertvalue %JointBasis %b4,i1 %inside,5
  ret %JointBasis %b5
}

define internal double @spline(i64 %base,double %x,double %dy,i1 %back) {
  %basis = call %JointBasis @joint_basis(double %x)
  %v = call double @use_basis(i64 %base,%JointBasis %basis,double %dy,i1 %back)
  ret double %v
}

define internal double @use_basis(i64 %base,%JointBasis %basis,double %dy,i1 %back) {
  %k = extractvalue %JointBasis %basis,0
  %l = extractvalue %JointBasis %basis,1
  %r = extractvalue %JointBasis %basis,2
  %den = extractvalue %JointBasis %basis,3
  %tails = extractvalue %JointBasis %basis,4
  %inside = extractvalue %JointBasis %basis,5
  %i = add i64 %base,%k
  %j = add i64 %i,1
  %a = call double @value(ptr @theta,i64 %i)
  %b = call double @value(ptr @theta,i64 %j)
  br i1 %back,label %reverse,label %forward
forward:
  %p = fmul double %a,%l
  %q = fmul double %b,%r
  %out = fadd double %p,%q
  ret double %out
reverse:
  %dl = fmul double %dy,%l
  %dr = fmul double %dy,%r
  %pa = getelementptr double,ptr @adj,i64 %i
  %pb = getelementptr double,ptr @adj,i64 %j
  %mi = getelementptr double,ptr @mass,i64 %i
  %mj = getelementptr double,ptr @mass,i64 %j
  call void @accum(ptr %mi,double %l)
  call void @accum(ptr %mj,double %r)
  call void @accum(ptr %pa,double %dl)
  call void @accum(ptr %pb,double %dr)
  %gap = fsub double %b,%a
  %d = fmul double %dy,%gap
  %square = fmul double %den,%den
  %tail = fdiv double %d,%square
  %external = select i1 %tails,double %tail,double 0.0
  %dx = select i1 %inside,double %d,double %external
  ret double %dx
}

; Layout is input major. The row stride stays seven without an audio track.
define internal void @layer(i64 %offset,i64 %stride,i64 %ins,i64 %outs,ptr %x,ptr %y,ptr %dx,ptr %dy,i1 %back) {
entry:
  br label %outer
outer:
  %i = phi i64 [0,%entry],[%in,%advance]
  %v = call double @value(ptr %x,i64 %i)
  %start = mul i64 %i,%stride
  %basis = call %JointBasis @joint_basis(double %v)
  br label %inner
inner:
  %j = phi i64 [0,%outer],[%jn,%next]
  %a = add i64 %start,%j
  %b = mul i64 %a,9
  %k = add i64 %offset,%b
  br i1 %back,label %reverse,label %forward
forward:
  %reduced = load i1,ptr @frozen
  br i1 %reduced,label %fitted,label %normal
fitted:
  %direct = call double @read_frozen(i64 %k,double %v)
  br label %combine
normal:
  %plain = call double @use_basis(i64 %k,%JointBasis %basis,double 0.0,i1 false)
  br label %combine
combine:
  %result = phi double [%direct,%fitted],[%plain,%normal]
  %dst = getelementptr double,ptr %y,i64 %j
  call void @accum(ptr %dst,double %result)
  br label %next
reverse:
  %g = call double @value(ptr %dy,i64 %j)
  %grad = call double @use_basis(i64 %k,%JointBasis %basis,double %g,i1 true)
  %ptr = getelementptr double,ptr %dx,i64 %i
  call void @accum(ptr %ptr,double %grad)
  br label %next
next:
  %jn = add i64 %j,1
  %last = icmp eq i64 %jn,%outs
  br i1 %last,label %advance,label %inner
advance:
  %in = add i64 %i,1
  %stop = icmp eq i64 %in,%ins
  br i1 %stop,label %done,label %outer
done:
  ret void
}

define internal void @flow(i64 %i,i64 %first,i1 %back) {
entry:
  %method = load i64,ptr @waveMode
  %fold = icmp eq i64 %method,76
  %row = getelementptr [58 x double],ptr @rows,i64 %i
  %x = getelementptr [4 x double],ptr @entryval,i64 %i
  %z = getelementptr [3 x double],ptr @latent,i64 %i
  %dz = getelementptr [3 x double],ptr @residual,i64 %i
  %y = getelementptr [7 x double],ptr @pred,i64 %i
  %dy = getelementptr [7 x double],ptr @partial,i64 %i
  %dx = alloca [4 x double],align 16
  %extent = call double @value(ptr %row,i64 1)
  %pcm = fcmp ogt double %extent,0.0
  %inputs = select i1 %pcm,i64 4,i64 3
  %outputs = select i1 %pcm,i64 7,i64 6
  br i1 %back,label %reverse,label %forward
forward:
  %setting = load i64,ptr @setting
  %transient = icmp eq i64 %setting,21
  br i1 %transient,label %expandRange,label %prepare
expandRange:
  %extentFactor = call double @stretch(i64 %i,i64 %first)
  call void @accum(ptr @probe,double %extentFactor)
  br label %prepare
prepare:
  %stretch = phi double [1.0,%forward],[%extentFactor,%expandRange]
  br label %input
input:
  %c = phi i64 [0,%prepare],[%cn,%saveInput]
  %lane = mul i64 %c,18
  %index = add i64 %lane,7
  %audio = icmp eq i64 %c,3
  %key = select i1 %audio,i64 2,i64 %index
  %raw = call double @value(ptr %row,i64 %key)
  %scale = select i1 %audio,double 32.0,double 8.0
  %original = fmul double %raw,%scale
  %halfRange = fsub double %original,4.0
  %smaller = fdiv double %halfRange,%stretch
  %expanded = fadd double %smaller,4.0
  %unshifted = select i1 %transient,double %expanded,double %original
  %mode = load i64,ptr @setting
  %centering = icmp eq i64 %mode,2
  %origin = call double @value(ptr @theta,i64 297)
  %offset = select i1 %centering,double %origin,double 0.0
  %fixed = fsub double %unshifted,%offset
  %preflight = icmp eq i64 %mode,7
  %mid = call double @value(ptr @midpoint,i64 %c)
  %expand = call double @value(ptr @expansion,i64 %c)
  %ac = fsub double %fixed,%mid
  %diff = fmul double %ac,%expand
  %adjusted = fadd double %diff,4.0
  %sized = select i1 %preflight,double %adjusted,double %fixed
  %regrid = icmp eq i64 %mode,10
  %redistributed = call double @redistribute(i64 %c,double %adjusted)
  %nominal = select i1 %regrid,double %redistributed,double %sized
  %free = icmp eq i64 %mode,8
  %prox = icmp eq i64 %mode,9
  %basic = or i1 %free,%prox
  %wide = icmp eq i64 %mode,23
  %ordered = or i1 %basic,%wide
  br i1 %ordered,label %remap,label %saveInput
remap:
  %mapped = call double @relocate(i64 %c,double %nominal,double 0.0,i1 false)
  br label %saveInput
saveInput:
  %norm = phi double [%nominal,%input],[%mapped,%remap]
  %p = getelementptr double,ptr %x,i64 %c
  store double %norm,ptr %p
  %cn = add i64 %c,1
  %end = icmp eq i64 %cn,%inputs
  br i1 %end,label %encode,label %input
encode:
  call void @sync_inputs(ptr %x,i64 %inputs,i64 %method)
  call void @gate(i64 %i,i64 %first,ptr %x,ptr null,i1 false)
  call void @llvm.memset.p0.i64(ptr %z,i8 0,i64 24,i1 false)
  call void @layer(i64 0,i64 3,i64 %inputs,i64 3,ptr %x,ptr %z,ptr null,ptr null,i1 false)
  call void @features(i64 %i,i64 %first,ptr %x,ptr %z,ptr %dz,i1 false)
  br label %center
center:
  %j = phi i64 [0,%encode],[%jn,%center]
  %h = getelementptr double,ptr %z,i64 %j
  %a = load double,ptr %h
  %expandedCode = fmul double %a,4.0
  %scaled = select i1 %fold,double %a,double %expandedCode
  %pre = fadd double %scaled,4.0
  %u = call double @activate(i64 %j,double %pre,i64 %i,i1 false)
  store double %u,ptr %h
  %jn = add i64 %j,1
  %complete = icmp eq i64 %jn,3
  br i1 %complete,label %decode,label %center
decode:
  call void @wire(i64 %i,i64 %first,ptr %z,ptr %dz,i1 false)
  call void @layer(i64 108,i64 7,i64 3,i64 %outputs,ptr %z,ptr %y,ptr null,ptr null,i1 false)
  call void @bounded_offsets(ptr %y,ptr null,i64 %outputs,i1 false)
  ret void
reverse:
  call void @bounded_offsets(ptr %y,ptr %dy,i64 %outputs,i1 true)
  call void @layer(i64 108,i64 7,i64 3,i64 %outputs,ptr %z,ptr %y,ptr %dz,ptr %dy,i1 true)
  call void @wire(i64 %i,i64 %first,ptr %z,ptr %dz,i1 true)
  br label %chain
chain:
  %k = phi i64 [0,%reverse],[%kn,%chain]
  %d = getelementptr double,ptr %dz,i64 %k
  %g = load double,ptr %d
  %slope = call double @activate(i64 %k,double %g,i64 %i,i1 true)
  %expandedGrad = fmul double %slope,4.0
  %val = select i1 %fold,double %slope,double %expandedGrad
  store double %val,ptr %d
  %kn = add i64 %k,1
  %done = icmp eq i64 %kn,3
  br i1 %done,label %analysis,label %chain
analysis:
  call void @features(i64 %i,i64 %first,ptr %x,ptr %z,ptr %dz,i1 true)
  call void @llvm.memset.p0.i64(ptr %dx,i8 0,i64 32,i1 false)
  call void @layer(i64 0,i64 3,i64 %inputs,i64 3,ptr %x,ptr %z,ptr %dx,ptr %dz,i1 true)
  call void @gate(i64 %i,i64 %first,ptr %x,ptr %dx,i1 true)
  %which = load i64,ptr @setting
  %learned = icmp eq i64 %which,2
  %moving = icmp eq i64 %which,8
  %pull = icmp eq i64 %which,9
  %mobileBase = or i1 %moving,%pull
  %close = icmp eq i64 %which,23
  %mobile = or i1 %mobileBase,%close
  br i1 %mobile,label %move,label %stationary
move:
  %axis = phi i64 [0,%analysis],[%more,%move]
  %stride = mul i64 %axis,18
  %pos = add i64 %stride,7
  %sound = icmp eq i64 %axis,3
  %whichInput = select i1 %sound,i64 2,i64 %pos
  %read = call double @value(ptr %row,i64 %whichInput)
  %unit = select i1 %sound,double 32.0,double 8.0
  %rv = fmul double %read,%unit
  %dyi = call double @value(ptr %dx,i64 %axis)
  call double @relocate(i64 %axis,double %rv,double %dyi,i1 true)
  %more = add i64 %axis,1
  %endpoints = icmp eq i64 %more,%inputs
  br i1 %endpoints,label %finish,label %move
stationary:
  br i1 %learned,label %accumulate,label %finish
accumulate:
  %dc = phi i64 [0,%stationary],[%dn,%accumulate]
  %dv = call double @value(ptr %dx,i64 %dc)
  %neg = fneg double %dv
  %gradient = getelementptr double,ptr @adj,i64 297
  call void @accum(ptr %gradient,double %neg)
  %dn = add i64 %dc,1
  %endc = icmp eq i64 %dn,%inputs
  br i1 %endc,label %finish,label %accumulate
finish:
  ret void
}

; The activation is shared by every output of its hidden coordinate.
@preact = internal global [303 x [3 x double]] zeroinitializer
define internal double @activate(i64 %j,double %v,i64 %frame,i1 %back) {
entry:
  %mode = load i64,ptr @setting
  %learn = icmp eq i64 %mode,1
  %rational = icmp eq i64 %mode,24
  br i1 %rational,label %compress,label %other
compress:
  %slot = add i64 %j,297
  %param = call double @value(ptr @theta,i64 %slot)
  %addr = getelementptr [3 x double],ptr @preact,i64 %frame,i64 %j
  br i1 %back,label %bwd,label %fwd
fwd:
  store double %v,ptr %addr
  %compressed = call double @compand(double %v,double %param,double 0.0,i1 false,i64 %slot)
  %distance = fsub double %compressed,%v
  %abs = call double @llvm.fabs.f64(double %distance)
  call void @accum(ptr @probe,double %abs)
  ret double %compressed
bwd:
  %pre = load double,ptr %addr
  %du = call double @compand(double %pre,double %param,double %v,i1 true,i64 %slot)
  ret double %du
other:
  br i1 %learn,label %curve,label %plain
plain:
  ret double %v
curve:
  %p = getelementptr [3 x double],ptr @preact,i64 %frame,i64 %j
  %off = mul i64 %j,9
  %base = add i64 %off,297
  br i1 %back,label %reverse,label %forward
forward:
  store double %v,ptr %p
  %delta = call double @spline(i64 %base,double %v,double 0.0,i1 false)
  %mag = call double @llvm.fabs.f64(double %delta)
  call void @accum(ptr @probe,double %mag)
  %out = fadd double %v,%delta
  ret double %out
reverse:
  %cached = load double,ptr %p
  %chain = call double @spline(i64 %base,double %cached,double %v,i1 true)
  %adjoint = fadd double %chain,%v
  ret double %adjoint
}

; Covariance is local to the active partition. Its VJP has no mean
; correction term because centered observations sum to zero.
define internal double @contrast_pair(i64 %first,i64 %limit,i64 %j,i64 %k,double %n) {
entry:
  br label %means
means:
  %i = phi i64 [%first,%entry],[%in,%means]
  %a = phi double [0.0,%entry],[%an,%means]
  %b = phi double [0.0,%entry],[%bn,%means]
  %row = getelementptr [3 x double],ptr @latent,i64 %i
  %x = call double @value(ptr %row,i64 %j)
  %y = call double @value(ptr %row,i64 %k)
  %an = fadd double %a,%x
  %bn = fadd double %b,%y
  %in = add i64 %i,1
  %done = icmp eq i64 %in,%limit
  br i1 %done,label %center,label %means
center:
  %ma = fdiv double %an,%n
  %mb = fdiv double %bn,%n
  br label %products
products:
  %r = phi i64 [%first,%center],[%rn,%products]
  %sum = phi double [0.0,%center],[%total,%products]
  %p = getelementptr [3 x double],ptr @latent,i64 %r
  %u = call double @value(ptr %p,i64 %j)
  %v = call double @value(ptr %p,i64 %k)
  %du = fsub double %u,%ma
  %dv = fsub double %v,%mb
  %cross = fmul double %du,%dv
  %total = fadd double %sum,%cross
  %rn = add i64 %r,1
  %end = icmp eq i64 %rn,%limit
  br i1 %end,label %scale,label %products
scale:
  %cov = fdiv double %total,%n
  %diagonal = icmp eq i64 %j,%k
  %short = fsub double %cov,0.015625
  %gap = call double @llvm.minnum.f64(double %short,double 0.0)
  %error = select i1 %diagonal,double %gap,double %cov
  %weight = select i1 %diagonal,double 2.0,double 0.25
  %adjoint = fmul double %error,%weight
  %sq = fmul double %error,%error
  %half = fmul double %weight,0.5
  %term = fmul double %sq,%half
  br label %chain
chain:
  %t = phi i64 [%first,%scale],[%tn,%chain]
  %f = getelementptr [3 x double],ptr @latent,i64 %t
  %l = call double @value(ptr %f,i64 %j)
  %h = call double @value(ptr %f,i64 %k)
  %dl = fsub double %h,%mb
  %dh = fsub double %l,%ma
  %gl = fmul double %dl,%adjoint
  %gh = fmul double %dh,%adjoint
  %pl = getelementptr [3 x double],ptr @residual,i64 %t,i64 %j
  %ph = getelementptr [3 x double],ptr @residual,i64 %t,i64 %k
  call void @accum(ptr %pl,double %gl)
  call void @accum(ptr %ph,double %gh)
  %tn = add i64 %t,1
  %last = icmp eq i64 %tn,%limit
  br i1 %last,label %finish,label %chain
finish:
  ret double %term
}

@reporting = internal global i1 false
define internal double @diversity(i64 %first,i64 %limit,double %n) {
  %method = load i64,ptr @setting
  %show = load i1,ptr @reporting
  %control = icmp eq i64 %method,0
  %diagnose = and i1 %control,%show
  %regularize = icmp eq i64 %method,3
  %needed = or i1 %regularize,%diagnose
  %guard = icmp eq i64 %method,4
  br i1 %guard,label %floor,label %offdiag
floor:
  %aa = call double @contrast_pair(i64 %first,i64 %limit,i64 0,i64 0,double %n)
  %bb = call double @contrast_pair(i64 %first,i64 %limit,i64 1,i64 1,double %n)
  %cc = call double @contrast_pair(i64 %first,i64 %limit,i64 2,i64 2,double %n)
  %pair = fadd double %aa,%bb
  %weak = fadd double %pair,%cc
  store double %weak,ptr @probe
  %cost = select i1 %show,double 0.0,double %weak
  ret double %cost
offdiag:
  br i1 %needed,label %observe,label %skip
observe:
  %ab = call double @contrast_pair(i64 %first,i64 %limit,i64 0,i64 1,double %n)
  %bc = call double @contrast_pair(i64 %first,i64 %limit,i64 1,i64 2,double %n)
  %ca = call double @contrast_pair(i64 %first,i64 %limit,i64 2,i64 0,double %n)
  %s = fadd double %ab,%bc
  %loss = fadd double %s,%ca
  store double %loss,ptr @probe
  %penalty = select i1 %show,double 0.0,double %loss
  ret double %penalty
skip:
  ret double 0.0
}

; The interpolation masses on a live edge must sum to the frame count.
define internal i1 @conserved(double %n) {
entry:
  %extent = call double @value(ptr @rows,i64 1)
  %absent = fcmp oeq double %extent,0.0
  br label %edge
edge:
  %i = phi i64 [0,%entry],[%next,%advance]
  %base = mul i64 %i,9
  br label %bin
bin:
  %k = phi i64 [0,%edge],[%kn,%bin]
  %s = phi double [0.0,%edge],[%sum,%bin]
  %off = add i64 %base,%k
  %m = call double @value(ptr @mass,i64 %off)
  %sum = fadd double %s,%m
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,9
  br i1 %last,label %verify,label %bin
verify:
  %a = sub i64 %i,9
  %input = icmp ult i64 %a,3
  %decode = icmp uge i64 %i,12
  %d = sub i64 %i,12
  %j = urem i64 %d,7
  %channel = icmp eq i64 %j,6
  %output = and i1 %decode,%channel
  %audio = or i1 %input,%output
  %zero = and i1 %absent,%audio
  %target = select i1 %zero,double 0.0,double %n
  %diff = fsub double %sum,%target
  %error = call double @llvm.fabs.f64(double %diff)
  %ok = fcmp olt double %error,1.0e-9
  br i1 %ok,label %advance,label %bad
advance:
  %next = add i64 %i,1
  %end = icmp eq i64 %next,33
  br i1 %end,label %valid,label %edge
valid:
  ret i1 true
bad:
  ret i1 false
}

; Score rarity once per complete joint observation, before optimization.
; Local interpolation of inverse counts avoids jumps at knot boundaries.
@max_weight = internal global double 0.0
@rarity = internal global [303 x double] zeroinitializer
define internal void @rare_weights(i64 %count) {
entry:
  %nf = uitofp i64 %count to double
  %prior = fmul double %nf,0.03125
  br label %frame
frame:
  %i = phi i64 [0,%entry],[%next,%save]
  %total = phi double [0.0,%entry],[%sn,%save]
  %row = getelementptr [4 x double],ptr @entryval,i64 %i
  %q = getelementptr [58 x double],ptr @rows,i64 %i,i64 1
  %size = load double,ptr %q
  %audio = fcmp ogt double %size,0.0
  %limit = select i1 %audio,i64 4,i64 3
  br label %lane
lane:
  %j = phi i64 [0,%frame],[%jn,%lane]
  %s = phi double [0.0,%frame],[%weight,%lane]
  %raw = call double @value(ptr %row,i64 %j)
  %x = call double @llvm.minnum.f64(double %raw,double 8.0)
  %bin = fptoui double %x to i64
  %last = icmp eq i64 %bin,8
  %k = select i1 %last,i64 7,i64 %bin
  %kd = uitofp i64 %k to double
  %r = fsub double %x,%kd
  %l = fsub double 1.0,%r
  %base = mul i64 %j,27
  %a = add i64 %base,%k
  %b = add i64 %a,1
  %lo = call double @value(ptr @mass,i64 %a)
  %hi = call double @value(ptr @mass,i64 %b)
  %den1 = fadd double %lo,%prior
  %den2 = fadd double %hi,%prior
  %u = fdiv double %l,%den1
  %v = fdiv double %r,%den2
  %pair = fadd double %u,%v
  %weight = fadd double %s,%pair
  %jn = add i64 %j,1
  %done = icmp eq i64 %jn,%limit
  br i1 %done,label %save,label %lane
save:
  %p = getelementptr double,ptr @rarity,i64 %i
  store double %weight,ptr %p
  %sn = fadd double %total,%weight
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%count
  br i1 %end,label %normalize,label %frame
normalize:
  call void @normalize_schedule(i64 %count,double %sn)
  ret void
}
define internal void @normalize_schedule(i64 %count,double %sn) {
normalize:
  %nf = uitofp i64 %count to double
  %scale = fdiv double %nf,%sn
  br label %apply
apply:
  %t = phi i64 [0,%normalize],[%tn,%apply]
  %check = phi double [0.0,%normalize],[%wtotal,%apply]
  %top = phi double [0.0,%normalize],[%largest,%apply]
  %addr = getelementptr double,ptr @rarity,i64 %t
  %old = load double,ptr %addr
  %ratio = fmul double %old,%scale
  %excess = fsub double %ratio,1.0
  %method = load i64,ptr @setting
  %duration = icmp eq i64 %method,19
  %blend = select i1 %duration,double 1.0,double 0.25
  %d = fmul double %excess,%blend
  %factor = fadd double %d,1.0
  %wtotal = fadd double %check,%factor
  %largest = call double @llvm.maxnum.f64(double %top,double %factor)
  store double %factor,ptr %addr
  %tn = add i64 %t,1
  %stop = icmp eq i64 %tn,%count
  br i1 %stop,label %finish,label %apply
finish:
  %diff = fsub double %wtotal,%nf
  %abs = call double @llvm.fabs.f64(double %diff)
  %ok = fcmp olt double %abs,1.0e-9
  store double %largest,ptr @max_weight
  br i1 %ok,label %valid,label %fail
valid:
  ret void
fail:
  call void @exit(i32 1)
  unreachable
}

define internal double @frame_weight(i64 %i,ptr %d) {
entry:
  %mode = load i64,ptr @setting
  %rareIn = icmp eq i64 %mode,5
  %sched = sub i64 %mode,18
  %cutIn = icmp ule i64 %sched,1
  %rare = or i1 %rareIn,%cutIn
  %show = load i1,ptr @reporting
  %train = xor i1 %show,true
  %use = and i1 %rare,%train
  br i1 %use,label %weight,label %plain
plain:
  ret double 1.0
weight:
  %w = call double @value(ptr @rarity,i64 %i)
  br label %loop
loop:
  %j = phi i64 [0,%weight],[%jn,%loop]
  %p = getelementptr double,ptr %d,i64 %j
  %v = load double,ptr %p
  %scaled = fmul double %v,%w
  store double %scaled,ptr %p
  %jn = add i64 %j,1
  %done = icmp eq i64 %jn,7
  br i1 %done,label %end,label %loop
end:
  ret double %w
}

; Autocorrelation of successive gradients, measured independently
; at each coefficient. Retention vanishes when agreement is negative.
@previous_grad = internal global [512 x double] zeroinitializer
@history = internal global [512 x double] zeroinitializer
@retained = internal global double 0.0
@observed = internal global double 0.0
define internal double @lag(i64 %k,double %g) {
entry:
  %p = getelementptr double,ptr @previous_grad,i64 %k
  %m = getelementptr double,ptr @history,i64 %k
  %prev = load double,ptr %p
  %old = load double,ptr %m
  store double %g,ptr %p
  %u = fmul double %g,%g
  %v = fmul double %prev,%prev
  %both = fadd double %u,%v
  %positive = fcmp ogt double %both,1.0e-24
  br i1 %positive,label %estimate,label %reset
estimate:
  %product = fmul double %g,%prev
  %same = call double @llvm.maxnum.f64(double %product,double 0.0)
  %alpha = fdiv double %same,%both
  %rho = fmul double %alpha,1.5
  %moment = fmul double %rho,%old
  %direction = fadd double %g,%moment
  store double %direction,ptr %m
  call void @accum(ptr @retained,double %rho)
  call void @accum(ptr @observed,double 1.0)
  ret double %direction
reset:
  store double 0.0,ptr %m
  ret double %g
}

; Fit supports from decoded observations in the training prefix only.
; Reserve one span at each end and never amplify a constant signal.
@midpoint = internal global [4 x double] zeroinitializer
@expansion = internal global [4 x double] zeroinitializer
define internal void @preflight(i64 %limit) {
entry:
  br label %lane
lane:
  %c = phi i64 [0,%entry],[%cn,%save]
  %delta = mul i64 %c,18
  %index = add i64 %delta,7
  %pcm = icmp eq i64 %c,3
  %col = select i1 %pcm,i64 2,i64 %index
  %scale = select i1 %pcm,double 32.0,double 8.0
  br label %observe
observe:
  %i = phi i64 [0,%lane],[%next,%observe]
  %lo = phi double [32.0,%lane],[%low,%observe]
  %hi = phi double [0.0,%lane],[%high,%observe]
  %p = getelementptr [58 x double],ptr @rows,i64 %i,i64 %col
  %v = load double,ptr %p
  %x = fmul double %v,%scale
  %low = call double @llvm.minnum.f64(double %x,double %lo)
  %high = call double @llvm.maxnum.f64(double %x,double %hi)
  %next = add i64 %i,1
  %stop = icmp eq i64 %next,%limit
  br i1 %stop,label %save,label %observe
save:
  %gap = fsub double %high,%low
  %range = call double @llvm.maxnum.f64(double %gap,double 8.0)
  %gain = fdiv double 6.0,%range
  %sum = fadd double %low,%high
  %mid = fmul double %sum,0.5
  %a = getelementptr double,ptr @midpoint,i64 %c
  %b = getelementptr double,ptr @expansion,i64 %c
  store double %mid,ptr %a
  store double %gain,ptr %b
  %cn = add i64 %c,1
  %done = icmp eq i64 %cn,4
  br i1 %done,label %end,label %lane
end:
  ret void
}

; Each interior knot moves by less than 3/8 of a span in modes 8 and 9.
; Mode 23 permits a half span with a separately limited reverse slope.
; The raw displacement is shared by all outgoing edges of its input.
define internal double @position(i64 %j,i64 %k,double %grad,i1 %back) {
  %base = uitofp i64 %k to double
  %slot = sub i64 %k,1
  %inside = icmp ult i64 %slot,7
  br i1 %inside,label %interior,label %boundary
boundary:
  ret double %base
interior:
  %row = mul i64 %j,7
  %offset = add i64 %row,297
  %index = add i64 %offset,%slot
  %raw = call double @value(ptr @theta,i64 %index)
  %mag = call double @llvm.fabs.f64(double %raw)
  %den = fadd double %mag,1.0
  %policy = load i64,ptr @setting
  %close = icmp eq i64 %policy,23
  %radius = select i1 %close,double 0.5,double 0.375
  %scale = fdiv double %radius,%den
  %shift = fmul double %raw,%scale
  %x = fadd double %base,%shift
  br i1 %back,label %reverse,label %done
reverse:
  %slope = fdiv double %scale,%den
  %adjoint = fmul double %slope,%grad
  %p = getelementptr double,ptr @adj,i64 %index
  call void @accum(ptr %p,double %adjoint)
  br label %done
done:
  ret double %x
}
define internal double @relocate(i64 %c,double %x,double %dy,i1 %back) {
entry:
  %top = fcmp oge double %x,8.0
  br i1 %top,label %clip,label %loop
clip:
  ret double 8.0
loop:
  %k = phi i64 [0,%entry],[%next,%loop]
  %left = phi double [0.0,%entry],[%right,%loop]
  %next = add i64 %k,1
  %right = call double @position(i64 %c,i64 %next,double 0.0,i1 false)
  %found = fcmp olt double %x,%right
  br i1 %found,label %span,label %loop
span:
  %size = fsub double %right,%left
  %delta = fsub double %x,%left
  %u = fdiv double %delta,%size
  %kd = uitofp i64 %k to double
  %y = fadd double %kd,%u
  br i1 %back,label %reverse,label %forward
forward:
  %shift = fsub double %y,%x
  %abs = call double @llvm.fabs.f64(double %shift)
  call void @accum(ptr @probe,double %abs)
  ret double %y
reverse:
  ; Bound the reverse spacing factor even for nearly coincident knots.
  %safe = call double @llvm.maxnum.f64(double %size,double 0.125)
  %derivative = fdiv double %dy,%safe
  %opposite = fneg double %derivative
  %v = fsub double 1.0,%u
  %da = fmul double %v,%opposite
  %db = fmul double %u,%opposite
  call double @position(i64 %c,i64 %k,double %da,i1 true)
  call double @position(i64 %c,i64 %next,double %db,i1 true)
  ret double %y
}

; Proximal L1 step on raw position offsets. Exactly zero means that
; the original integer breakpoint requires no relocation.
define internal double @proximal(double %x,double %penalty) {
  %abs = call double @llvm.fabs.f64(double %x)
  %shift = fsub double %abs,%penalty
  %nonneg = call double @llvm.maxnum.f64(double %shift,double 0.0)
  %neg = fneg double %nonneg
  %negative = fcmp olt double %x,0.0
  %result = select i1 %negative,double %neg,double %nonneg
  ret double %result
}

; Per input empirical distribution on preflight support. Linear mass
; interpolation between integer boundaries retains continuous coverage.
@bins = internal global [4 x [9 x double]] zeroinitializer
define internal void @occupancy(i64 %count) {
entry:
  %n = uitofp i64 %count to double
  br label %channel
channel:
  %c = phi i64 [0,%entry],[%cn,%advance]
  %stride = mul i64 %c,18
  %rgb = add i64 %stride,7
  %sound = icmp eq i64 %c,3
  %index = select i1 %sound,i64 2,i64 %rgb
  %unit = select i1 %sound,double 32.0,double 8.0
  %mid = call double @value(ptr @midpoint,i64 %c)
  %factor = call double @value(ptr @expansion,i64 %c)
  br label %edge
edge:
  %k = phi i64 [1,%channel],[%kn,%save]
  %limit = uitofp i64 %k to double
  br label %row
row:
  %i = phi i64 [0,%edge],[%in,%row]
  %hits = phi double [0.0,%edge],[%total,%row]
  %rowp = getelementptr [58 x double],ptr @rows,i64 %i,i64 %index
  %v = load double,ptr %rowp
  %x = fmul double %v,%unit
  %d = fsub double %x,%mid
  %z = fmul double %d,%factor
  %y = fadd double %z,4.0
  %delta = fsub double %limit,%y
  %half = fadd double %delta,0.5
  %pos = call double @llvm.maxnum.f64(double %half,double 0.0)
  %weight = call double @llvm.minnum.f64(double %pos,double 1.0)
  %total = fadd double %hits,%weight
  %in = add i64 %i,1
  %end = icmp eq i64 %in,%count
  br i1 %end,label %save,label %row
save:
  %cdf = fdiv double %total,%n
  %target = fmul double %cdf,8.0
  %change = fsub double %target,%limit
  %adjust = fmul double %change,0.03125
  %mapped = fadd double %limit,%adjust
  %ptr = getelementptr [9 x double],ptr @bins,i64 %c,i64 %k
  store double %mapped,ptr %ptr
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,9
  br i1 %last,label %advance,label %edge
advance:
  %cn = add i64 %c,1
  %done = icmp eq i64 %cn,4
  br i1 %done,label %finish,label %channel
finish:
  ret void
}
define internal double @redistribute(i64 %c,double %x) {
  %nonneg = call double @llvm.maxnum.f64(double %x,double 0.0)
  %v = call double @llvm.minnum.f64(double %nonneg,double 8.0)
  %bin = fptoui double %v to i64
  %last = icmp eq i64 %bin,8
  %k = select i1 %last,i64 7,i64 %bin
  %kd = uitofp i64 %k to double
  %r = fsub double %v,%kd
  %l = fsub double 1.0,%r
  %p = getelementptr [9 x double],ptr @bins,i64 %c,i64 %k
  %a = load double,ptr %p
  %b = call double @value(ptr %p,i64 1)
  %lo = fmul double %a,%l
  %hi = fmul double %b,%r
  %out = fadd double %lo,%hi
  ret double %out
}

; Learned monotone rational companders on the hidden coordinates.
; Negating the log gain inverts the mapping over the closed support.
declare double @llvm.exp.f64(double)
define internal double @compand(double %v,double %param,double %dy,i1 %back,i64 %slot) {
  %a = call double @llvm.exp.f64(double %param)
  %lo = call double @llvm.maxnum.f64(double %v,double 0.0)
  %x = call double @llvm.minnum.f64(double %lo,double 8.0)
  %t = fmul double %x,0.125
  %r = fsub double 1.0,%t
  %at = fmul double %a,%t
  %den = fadd double %r,%at
  %num = fmul double %x,%a
  %out = fdiv double %num,%den
  br i1 %back,label %reverse,label %forward
forward:
  ret double %out
reverse:
  %square = fmul double %den,%den
  %slope = fdiv double %a,%square
  %raw = fmul double %slope,%dy
  %factor = fmul double %x,%r
  %dp = fmul double %raw,%factor
  %addr = getelementptr double,ptr @adj,i64 %slot
  call void @accum(ptr %addr,double %dp)
  %inside = fcmp oeq double %v,%x
  %dx = select i1 %inside,double %raw,double 0.0
  ret double %dx
}
