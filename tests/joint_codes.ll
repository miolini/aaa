; Experimental joint residual alphabet. Three signed ternary coordinates
; share a base 3 word, leaving five unused five bit patterns.
@quant_live = internal global i1 false
@cycle = internal global i64 0
@cycles = internal global i64 1
@raw_code = internal global [303 x [3 x double]] zeroinitializer
@words = internal global [303 x i8] zeroinitializer
@code_gradient = internal global [303 x [3 x double]] zeroinitializer
declare double @llvm.roundeven.f64(double)
declare double @llvm.floor.f64(double)

define internal double @straight(double %v,i64 %mode) {
  %mag = call double @llvm.fabs.f64(double %v)
  %inside = fcmp olt double %mag,1.0
  %control = icmp eq i64 %mode,25
  %allow = or i1 %control,%inside
  %slope = select i1 %allow,double 1.0,double 0.0
  ret double %slope
}

define internal void @unpack(i8 %word,ptr %z,double %step) {
entry:
  %valid = icmp ult i8 %word,27
  br i1 %valid,label %decode,label %fail
decode:
  %k = phi i64 [3,%entry],[%prev,%decode]
  %v = phi i8 [%word,%entry],[%rem,%decode]
  %prev = sub i64 %k,1
  %digit = urem i8 %v,3
  %rem = udiv i8 %v,3
  %q = sub i8 %digit,1
  %f = sitofp i8 %q to double
  %delta = fmul double %f,%step
  %x = fadd double %delta,4.0
  %dst = getelementptr double,ptr %z,i64 %prev
  store double %x,ptr %dst
  %last = icmp eq i64 %prev,0
  br i1 %last,label %end,label %decode
end:
  ret void
fail:
  call void @exit(i32 1)
  unreachable
}

define internal void @wire(i64 %i,i64 %first,ptr %z,ptr %dz,i1 %back) {
entry:
  %on = load i1,ptr @quant_live
  br i1 %on,label %setup,label %done
setup:
  %mode = load i64,ptr @setting
  %raw = getelementptr [3 x double],ptr @raw_code,i64 %i
  %jac = getelementptr [3 x double],ptr @code_gradient,i64 %i
  %slot = getelementptr i8,ptr @words,i64 %i
  br i1 %back,label %grid,label %start
grid:
  call void @lift(ptr %z,ptr %dz,i1 true,i1 true)
  call void @grid_vjp(i64 %i,i64 %first,i64 %mode,ptr %dz,ptr %jac)
  br label %reverse
reverse:
  %j = phi i64 [0,%grid],[%jn,%reverse]
  %g = getelementptr double,ptr %dz,i64 %j
  %deltaZ = load double,ptr %g
  %centered = call double @value(ptr %z,i64 %j)
  %dy = call double @sparse_grad(double %centered,double %deltaZ,i64 %mode)
  %scale = call double @value(ptr %jac,i64 %j)
  %gated = fmul double %dy,%scale
  %original = call double @value(ptr %raw,i64 %j)
  %dyNorm = fmul double %gated,0.25
  %grad = call double @trit_curve(double %original,double %dyNorm,i64 %mode,i1 true)
  %backward = fmul double %grad,4.0
  %dx = call double @gain_code(double %original,double %backward,i64 %j,i64 %mode,i1 true)
  %translate = icmp eq i64 %mode,50
  %complement = fsub double %dy,%dx
  %dw = select i1 %translate,double %complement,double 0.0
  %idx = add i64 %j,297
  %dwPtr = getelementptr double,ptr @adj,i64 %idx
  call void @accum(ptr %dwPtr,double %dw)
  store double %dx,ptr %g
  %jn = add i64 %j,1
  %end = icmp eq i64 %jn,3
  br i1 %end,label %featureBack,label %reverse
featureBack:
  call void @lift_analysis(i64 %i,ptr %z,ptr %dz,i1 true)
  call void @compete(i64 %i,ptr %z,ptr %dz,i1 true)
  br label %done
start:
  call void @translate_grid(ptr %z,i64 %mode,i1 false)
  call void @compete(i64 %i,ptr %z,ptr %dz,i1 false)
  call void @lift_analysis(i64 %i,ptr %z,ptr %dz,i1 false)
  call void @shift_grid(i64 %i,i64 %first,i64 %mode,ptr %z,i1 false)
  %explicit = icmp eq i64 %mode,29
  %chosen = call i8 @activity(ptr %z)
  %predict = icmp eq i64 %mode,30
  %forecast = call i8 @predict_step(i64 %i,i64 %first)
  %default = select i1 %predict,i8 %forecast,i8 1
  %index = select i1 %explicit,i8 %chosen,i8 %default
  %step = call double @step_size(i8 %index)
  br label %encode
encode:
  %k = phi i64 [0,%start],[%kn,%encode]
  %digits = phi i8 [0,%start],[%word,%encode]
  %a = call double @value(ptr %z,i64 %k)
  %delta = fsub double %a,4.0
  %nominal = fdiv double %delta,%step
  %v = call double @gain_code(double %nominal,double 0.0,i64 %k,i64 %mode,i1 false)
  %p = getelementptr double,ptr %raw,i64 %k
  store double %v,ptr %p
  %mask = call double @straight(double %v,i64 %mode)
  %blend = call double @relaxation(i64 %mode)
  %slope = fadd double %mask,0.0
  %ptr = getelementptr double,ptr %jac,i64 %k
  store double %slope,ptr %ptr
  %blocked = fsub double 1.0,%slope
  %tracked = icmp ult i64 %mode,31
  %amount = select i1 %tracked,double %blocked,double 0.0
  call void @accum(ptr @probe,double %amount)
  %low = call double @llvm.maxnum.f64(double %v,double -1.0)
  %x = call double @llvm.minnum.f64(double %low,double 1.0)
  %compressed = call double @trit_curve(double %x,double 0.0,i64 %mode,i1 false)
  %rounded = call double @choose(double %compressed,i64 %i,i64 %k,i64 %mode)
  %occupancy = call double @llvm.fabs.f64(double %rounded)
  %count = sub i64 %mode,47
  %tally = icmp ule i64 %count,1
  %events = select i1 %tally,double %occupancy,double 0.0
  call void @accum(ptr @probe,double %events)
  %code = fptosi double %rounded to i8
  %digit = add i8 %code,1
  %prefix = mul i8 %digits,3
  %word = add i8 %prefix,%digit
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,3
  br i1 %last,label %emit,label %encode
emit:
  %field = shl i8 %index,5
  %high = select i1 %explicit,i8 %field,i8 0
  %refined = call i8 @refine(i8 %word,i64 %mode,i64 %i,i64 %first,ptr %z,double %step)
  %byte = or i8 %refined,%high
  store i8 %byte,ptr %slot
  %decoder = call i8 @predict_step(i64 %i,i64 %first)
  %known = select i1 %predict,i8 %decoder,i8 1
  call void @receive(i8 %byte,ptr %z,i8 %known,i64 %mode)
  call void @lift(ptr %z,ptr null,i1 true,i1 false)
  call void @shift_grid(i64 %i,i64 %first,i64 %mode,ptr %z,i1 true)
  call void @translate_grid(ptr %z,i64 %mode,i1 true)
  call void @remember_probability(i64 %i,i64 %first,i64 %mode,i8 %byte)
  call void @save_slow(i64 %i,i64 %first,i64 %mode,ptr %z)
  %relaxed = fcmp ogt double %blend,0.0
  br i1 %relaxed,label %mix,label %done
mix:
  %lane = phi i64 [0,%emit],[%inc,%mix]
  %cell = getelementptr double,ptr %z,i64 %lane
  %hard = load double,ptr %cell
  %r = call double @value(ptr %raw,i64 %lane)
  %lo = call double @llvm.maxnum.f64(double %r,double -1.0)
  %cl = call double @llvm.minnum.f64(double %lo,double 1.0)
  %scaled = fmul double %cl,%step
  %soft = fadd double %scaled,4.0
  %diff = fsub double %soft,%hard
  %adjust = fmul double %diff,%blend
  %result = fadd double %hard,%adjust
  store double %result,ptr %cell
  %inc = add i64 %lane,1
  %stop = icmp eq i64 %inc,3
  br i1 %stop,label %done,label %mix
done:
  ret void
}

; Counter based draw, stable across replay and scheduling.
define internal double @draw(i64 %frame,i64 %lane,i64 %epoch) {
  %a = mul i64 %frame,3
  %b = add i64 %a,%lane
  %c = mul i64 %epoch,1024
  %d = add i64 %c,%b
  %s = add i64 %d,-7046029254386353131
  %t = lshr i64 %s,30
  %u = xor i64 %s,%t
  %v = mul i64 %u,-4658895280553007687
  %w = lshr i64 %v,27
  %x = xor i64 %w,%v
  %y = mul i64 %x,-7723592293110705685
  %z = lshr i64 %y,31
  %r = xor i64 %z,%y
  %top = lshr i64 %r,11
  %f = uitofp i64 %top to double
  %uniform = fdiv double %f,9007199254740992.0
  ret double %uniform
}

define internal double @choose(double %x,i64 %i,i64 %k,i64 %mode) {
  %random = icmp eq i64 %mode,27
  %eval = load i1,ptr @reporting
  %iteration = load i64,ptr @cycle
  %budget = load i64,ptr @cycles
  %twice = shl i64 %iteration,1
  %early = icmp ult i64 %twice,%budget
  %noisy = and i1 %random,%early
  %enabled = select i1 %eval,i1 false,i1 %noisy
  br i1 %enabled,label %stochastic,label %ordinary
ordinary:
  %nearest = call double @llvm.roundeven.f64(double %x)
  %tune = icmp eq i64 %mode,39
  %cut = load double,ptr @radius
  %abs = call double @llvm.fabs.f64(double %x)
  %live = fcmp ogt double %abs,%cut
  %positive = fcmp ogt double %x,0.0
  %signed = select i1 %positive,double 1.0,double -1.0
  %active = select i1 %live,double %signed,double 0.0
  %chosen = select i1 %tune,double %active,double %nearest
  ret double %chosen
stochastic:
  %epoch = load i64,ptr @cycle
  %pair = lshr i64 %epoch,1
  %bit = and i64 %epoch,1
  %odd = icmp ne i64 %bit,0
  %u = call double @draw(i64 %i,i64 %k,i64 %pair)
  %complement = fsub double 0x3FEFFFFFFFFFFFFF,%u
  %draw = select i1 %odd,double %complement,double %u
  %low = call double @llvm.floor.f64(double %x)
  %frac = fsub double %x,%low
  %up = fcmp olt double %draw,%frac
  %bitval = uitofp i1 %up to double
  %q = fadd double %low,%bitval
  ret double %q
}

; Relaxation weight for the unrounded part. A hard pass never uses it.
define internal double @relaxation(i64 %mode) {
  %eval = load i1,ptr @reporting
  %enabled = icmp eq i64 %mode,28
  %use = select i1 %eval,i1 false,i1 %enabled
  %epoch = load i64,ptr @cycle
  %n = load i64,ptr @cycles
  %next = add i64 %epoch,1
  %left = sub i64 %n,%next
  %a = uitofp i64 %left to double
  %b = uitofp i64 %n to double
  %f = fdiv double %a,%b
  %v = select i1 %use,double %f,double 0.0
  ret double %v
}

; Four common supported widths. A single two bit index applies to all
; coordinates and accompanies the joint word in the same byte.
define internal double @step_size(i8 %index) {
  %exponent = zext i8 %index to i32
  %mult = shl i32 1,%exponent
  %f = uitofp i32 %mult to double
  %step = fmul double %f,0.125
  ret double %step
}
define internal i8 @activity(ptr %z) {
entry:
  br label %loop
loop:
  %k = phi i64 [0,%entry],[%next,%loop]
  %max = phi double [0.0,%entry],[%peak,%loop]
  %v = call double @value(ptr %z,i64 %k)
  %delta = fsub double %v,4.0
  %abs = call double @llvm.fabs.f64(double %delta)
  %peak = call double @llvm.maxnum.f64(double %abs,double %max)
  %next = add i64 %k,1
  %last = icmp eq i64 %next,3
  br i1 %last,label %result,label %loop
result:
  %a = fcmp ogt double %peak,0.1875
  %b = fcmp ogt double %peak,0.5
  %c = fcmp ogt double %peak,0.75
  %small = select i1 %a,i8 1,i8 0
  %mid = select i1 %b,i8 2,i8 %small
  %id = select i1 %c,i8 3,i8 %mid
  ret i8 %id
}

define internal void @receive(i8 %byte,ptr %z,i8 %index,i64 %mode) {
  %symbol = and i8 %byte,31
  %side = lshr i8 %byte,5
  %explicit = icmp eq i64 %mode,29
  %scale = select i1 %explicit,i8 %side,i8 %index
  %step = call double @step_size(i8 %scale)
  call void @unpack(i8 %symbol,ptr %z,double %step)
  ret void
}

; No duration, model or source measurements enter the step predictor.
; Count active trits in up to three reconstructed words in this group.
define internal i8 @predict_step(i64 %i,i64 %first) {
entry:
  br label %history
history:
  %j = phi i64 [%i,%entry],[%prev,%read]
  %n = phi i64 [0,%entry],[%next,%read]
  %active = phi i64 [0,%entry],[%sum,%read]
  %use = icmp ugt i64 %j,%first
  %limit = icmp ult i64 %n,3
  %flag = getelementptr i64,ptr @reset,i64 %j
  %key = load i64,ptr %flag
  %carry = icmp eq i64 %key,0
  %valid = and i1 %use,%limit
  %more = and i1 %valid,%carry
  br i1 %more,label %read,label %decide
read:
  %prev = sub i64 %j,1
  %p = getelementptr i8,ptr @words,i64 %prev
  %word = load i8,ptr %p
  %lo = urem i8 %word,3
  %pair = udiv i8 %word,3
  %mid = urem i8 %pair,3
  %hi = udiv i8 %pair,3
  %a = icmp ne i8 %lo,1
  %b = icmp ne i8 %mid,1
  %c = icmp ne i8 %hi,1
  %x = zext i1 %a to i64
  %y = zext i1 %b to i64
  %z = zext i1 %c to i64
  %r = add i64 %x,%y
  %s = add i64 %r,%z
  %sum = add i64 %active,%s
  %next = add i64 %n,1
  br label %history
decide:
  %empty = icmp eq i64 %active,0
  %dense = icmp eq i64 %active,9
  %ready = icmp eq i64 %n,3
  %quiet = and i1 %empty,%ready
  %low = select i1 %quiet,i8 0,i8 1
  %index = select i1 %dense,i8 2,i8 %low
  ret i8 %index
}

@radius = internal global double 0.5
; Search the complete prefix with fixed weights. Try the old threshold
; first, then choose a narrower or wider dead zone only for strict gain.
define internal void @tune_radius(i64 %split,i64 %mode) {
entry:
  %enabled = icmp eq i64 %mode,39
  br i1 %enabled,label %init,label %exit
init:
  %base = call double @evaluate(i64 0,i64 %split,i1 false)
  br label %loop
loop:
  %i = phi i64 [1,%init],[%next,%loop]
  %width = phi double [0.5,%init],[%best,%loop]
  %min = phi double [%base,%init],[%low,%loop]
  %f = uitofp i64 %i to double
  %candidate = fmul double %f,0.0625
  store double %candidate,ptr @radius
  %loss = call double @evaluate(i64 0,i64 %split,i1 false)
  %gain = fcmp olt double %loss,%min
  %best = select i1 %gain,double %candidate,double %width
  %low = select i1 %gain,double %loss,double %min
  %next = add i64 %i,1
  %done = icmp eq i64 %next,16
  br i1 %done,label %save,label %loop
save:
  store double %best,ptr @radius
  br label %exit
exit:
  ret void
}

; Shared odd monotone spline, fixed endpoints and one free ordinate.
; The inverse is exact on all three reconstruction levels.
define internal double @trit_curve(double %x,double %dy,i64 %mode,i1 %back) {
entry:
  %on = icmp eq i64 %mode,46
  br i1 %on,label %run,label %bypass
bypass:
  %v = select i1 %back,double %dy,double %x
  ret double %v
run:
  %a = call double @value(ptr @theta,i64 297)
  %r = call double @llvm.fabs.f64(double %x)
  %abs = call double @llvm.minnum.f64(double %r,double 1.0)
  %tail = fsub double 1.0,%abs
  %hat = call double @llvm.minnum.f64(double %abs,double %tail)
  %neg = fcmp olt double %x,0.0
  %sign = select i1 %neg,double -2.0,double 2.0
  %phi = fmul double %sign,%hat
  br i1 %back,label %gradient,label %forward
forward:
  %delta = fmul double %phi,%a
  %out = fadd double %x,%delta
  ret double %out
gradient:
  %dc = fmul double %dy,%phi
  %param = getelementptr double,ptr @adj,i64 297
  call void @accum(ptr %param,double %dc)
  %left = fcmp olt double %abs,0.5
  %dir = select i1 %left,double 2.0,double -2.0
  %s = fmul double %dir,%a
  %slope = fadd double %s,1.0
  %dx = fmul double %dy,%slope
  ret double %dx
}

; L1 cost of a hard unit trit. Use the clipped straight through rule
; for its training derivative, without including it in reported distortion.
define internal double @sparse_grad(double %centered,double %g,i64 %mode) {
  %on = icmp eq i64 %mode,47
  %up = fcmp ogt double %centered,4.0
  %down = fcmp olt double %centered,4.0
  %a = select i1 %up,double 0.000244140625,double 0.0
  %b = select i1 %down,double -0.000244140625,double %a
  %adjust = select i1 %on,double %b,double 0.0
  %result = fadd double %g,%adjust
  ret double %result
}

; Independent gains of joint coordinates. Axes are never assigned
; to modalities. Gain is positive and optimized in log space.
define internal double @gain_code(double %x,double %dy,i64 %lane,i64 %mode,i1 %back) {
entry:
  %active = icmp eq i64 %mode,49
  br i1 %active,label %get,label %bypass
bypass:
  %pass = select i1 %back,double %dy,double %x
  ret double %pass
get:
  %k = add i64 %lane,297
  %a = call double @value(ptr @theta,i64 %k)
  %gain = call double @llvm.exp.f64(double %a)
  br i1 %back,label %adjoint,label %forward
forward:
  %scaled = fmul double %x,%gain
  ret double %scaled
adjoint:
  ; x is already normalized and scaled, dy is in reconstruction units.
  %scaledGrad = fmul double %x,%dy
  %dw = fmul double %scaledGrad,0.25
  %p = getelementptr double,ptr @adj,i64 %k
  call void @accum(ptr %p,double %dw)
  %dx = fmul double %dy,%gain
  ret double %dx
}

define internal void @translate_grid(ptr %z,i64 %mode,i1 %decode) {
entry:
  %enabled = icmp eq i64 %mode,50
  br i1 %enabled,label %loop,label %end
loop:
  %k = phi i64 [0,%entry],[%next,%loop]
  %j = add i64 %k,297
  %bias = call double @value(ptr @theta,i64 %j)
  %neg = fneg double %bias
  %amount = select i1 %decode,double %bias,double %neg
  %p = getelementptr double,ptr %z,i64 %k
  call void @accum(ptr %p,double %amount)
  %next = add i64 %k,1
  %done = icmp eq i64 %next,3
  br i1 %done,label %end,label %loop
end:
  ret void
}
