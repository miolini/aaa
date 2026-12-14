; Causal KAN categorical distribution. One spline per prior coordinate
; and possible next word. Discrete inputs always land on a knot.
@prior_net = internal global [243 x double] zeroinitializer
@prob = internal global [27 x double] zeroinitializer
@symbols = internal global [27 x double] zeroinitializer
@prefix_net = internal global [243 x double] zeroinitializer
@slow_net = internal global [243 x double] zeroinitializer
@slow_prob = internal global [27 x double] zeroinitializer
@alpha = internal global double 0.5
@prior_word = internal global i8 13
declare double @llvm.log2.f64(double)

define internal ptr @active_knot(ptr %net,i64 %word,i64 %lane,i8 %state) {
  %hi = udiv i8 %state,9
  %pair = udiv i8 %state,3
  %mid = urem i8 %pair,3
  %lo = urem i8 %state,3
  %a = icmp eq i64 %lane,0
  %b = icmp eq i64 %lane,1
  %lower = select i1 %b,i8 %mid,i8 %lo
  %digit = select i1 %a,i8 %hi,i8 %lower
  %bin = zext i8 %digit to i64
  %start = mul i64 %word,9
  %off = mul i64 %lane,3
  %first = add i64 %start,%off
  %idx = add i64 %first,%bin
  %p = getelementptr double,ptr %net,i64 %idx
  ret ptr %p
}

define internal void @distribution(ptr %net,ptr %out,i8 %state) {
entry:
  br label %loop
loop:
  %k = phi i64 [0,%entry],[%next,%loop]
  %s = phi double [0.0,%entry],[%total,%loop]
  %x = call ptr @active_knot(ptr %net,i64 %k,i64 0,i8 %state)
  %y = call ptr @active_knot(ptr %net,i64 %k,i64 1,i8 %state)
  %z = call ptr @active_knot(ptr %net,i64 %k,i64 2,i8 %state)
  %a = load double,ptr %x
  %b = load double,ptr %y
  %c = load double,ptr %z
  %ab = fadd double %a,%b
  %logit = fadd double %ab,%c
  %mass = call double @llvm.exp.f64(double %logit)
  %p = getelementptr double,ptr %out,i64 %k
  store double %mass,ptr %p
  %total = fadd double %s,%mass
  %next = add i64 %k,1
  %last = icmp eq i64 %next,27
  br i1 %last,label %norm,label %loop
norm:
  %j = phi i64 [0,%loop],[%jn,%norm]
  %q = getelementptr double,ptr %out,i64 %j
  %v = load double,ptr %q
  %ratio = fdiv double %v,%total
  store double %ratio,ptr %q
  %jn = add i64 %j,1
  %done = icmp eq i64 %jn,27
  br i1 %done,label %finish,label %norm
finish:
  ret void
}

define internal void @adapt_price(ptr %net,ptr %out,i8 %state,i8 %word,double %eta) {
entry:
  %code = zext i8 %word to i64
  br label %loop
loop:
  %k = phi i64 [0,%entry],[%next,%loop]
  %match = icmp eq i64 %code,%k
  %truth = uitofp i1 %match to double
  %probability = call double @value(ptr %out,i64 %k)
  %diff = fsub double %truth,%probability
  %step = fmul double %eta,%diff
  %x = call ptr @active_knot(ptr %net,i64 %k,i64 0,i8 %state)
  %y = call ptr @active_knot(ptr %net,i64 %k,i64 1,i8 %state)
  %z = call ptr @active_knot(ptr %net,i64 %k,i64 2,i8 %state)
  call void @accum(ptr %x,double %step)
  call void @accum(ptr %y,double %step)
  call void @accum(ptr %z,double %step)
  %next = add i64 %k,1
  %last = icmp eq i64 %next,27
  br i1 %last,label %end,label %loop
end:
  ret void
}

define internal void @prepare_price(i64 %i,i64 %first) {
  %flag = getelementptr i64,ptr @reset,i64 %i
  %key = load i64,ptr %flag
  %reset = icmp ne i64 %key,0
  %start = icmp eq i64 %i,%first
  %clear = or i1 %reset,%start
  br i1 %clear,label %init,label %forecast
init:
  %id = load i64,ptr @setting
  %warm = icmp eq i64 %id,38
  %held = icmp ne i64 %first,0
  %apply = and i1 %warm,%held
  br i1 %apply,label %copy,label %zero
copy:
  call void @llvm.memcpy.p0.p0.i64(ptr @prior_net,ptr @prefix_net,i64 1944,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @slow_net,ptr @prefix_net,i64 1944,i1 false)
  br label %reset_state
zero:
  call void @llvm.memset.p0.i64(ptr @prior_net,i8 0,i64 1944,i1 false)
  call void @llvm.memset.p0.i64(ptr @slow_net,i8 0,i64 1944,i1 false)
  br label %reset_state
reset_state:
  store double 0.5,ptr @alpha
  store i8 13,ptr @prior_word
  br label %forecast
forecast:
  %prior = load i8,ptr @prior_word
  call void @distribution(ptr @prior_net,ptr @prob,i8 %prior)
  %mode = load i64,ptr @setting
  %mix = icmp uge i64 %mode,36
  %weight = load double,ptr @alpha
  br i1 %mix,label %other,label %ready
other:
  call void @distribution(ptr @slow_net,ptr @slow_prob,i8 %prior)
  br label %ready
ready:
  br label %cost
cost:
  %k = phi i64 [0,%ready],[%next,%cost]
  %fast = call double @value(ptr @prob,i64 %k)
  %slow = call double @value(ptr @slow_prob,i64 %k)
  %merged = call double @mixture(double %fast,double %slow,double %weight)
  %mass = select i1 %mix,double %merged,double %fast
  %log = call double @llvm.log2.f64(double %mass)
  %bits = fneg double %log
  %p = getelementptr double,ptr @symbols,i64 %k
  store double %bits,ptr %p
  %next = add i64 %k,1
  %end = icmp eq i64 %next,27
  br i1 %end,label %done,label %cost
done:
  ret void
}
define internal double @priced(i8 %word,ptr %target,i64 %n,double %step,i64 %mode) {
  %dist = call double @word_error(i8 %word,ptr %target,i64 %n,double %step)
  %on = icmp eq i64 %mode,35
  %k = zext i8 %word to i64
  %bits = call double @value(ptr @symbols,i64 %k)
  %term = fmul double %bits,0.000003814697265625
  %cost = select i1 %on,double %term,double 0.0
  %loss = fadd double %dist,%cost
  ret double %loss
}

define internal void @commit_price(i8 %word) {
  %k = zext i8 %word to i64
  %bits = call double @value(ptr @symbols,i64 %k)
  call void @accum(ptr @probe,double %bits)
  %state = load i8,ptr @prior_word
  %mode = load i64,ptr @setting
  %mix = icmp uge i64 %mode,36
  br i1 %mix,label %update,label %learn
update:
  %fast = call double @value(ptr @prob,i64 %k)
  %slow = call double @value(ptr @slow_prob,i64 %k)
  %a = load double,ptr @alpha
  %den = call double @mixture(double %fast,double %slow,double %a)
  %num = fmul double %fast,%a
  %posterior = fdiv double %num,%den
  ; Small switching prior allows recovery when the winning timescale changes.
  %retain = fmul double %posterior,0.95
  %next = fadd double %retain,0.025
  %adaptive = icmp uge i64 %mode,37
  %use = select i1 %adaptive,double %next,double 0.5
  store double %use,ptr @alpha
  call void @adapt_price(ptr @slow_net,ptr @slow_prob,i8 %state,i8 %word,double 0.15)
  br label %learn
learn:
  %eta = select i1 %mix,double 0.75,double 0.5
  call void @adapt_price(ptr @prior_net,ptr @prob,i8 %state,i8 %word,double %eta)
  store i8 %word,ptr @prior_word
  ret void
}

define internal double @mixture(double %p,double %q,double %a) {
  %b = fsub double 1.0,%a
  %l = fmul double %a,%p
  %r = fmul double %b,%q
  %out = fadd double %l,%r
  ret double %out
}

; Train the initialization from frozen prefix decisions. Do not let a
; held decision modify this table, even on a key boundary.
define internal void @fit_prior(i64 %split) {
entry:
  %p = alloca [27 x double]
  call void @llvm.memset.p0.i64(ptr @prefix_net,i8 0,i64 1944,i1 false)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %last = phi i8 [13,%entry],[%word,%loop]
  %flag = getelementptr i64,ptr @reset,i64 %i
  %key = load i64,ptr %flag
  %fresh = icmp ne i64 %key,0
  %prev = select i1 %fresh,i8 13,i8 %last
  %addr = getelementptr i8,ptr @words,i64 %i
  %word = load i8,ptr %addr
  call void @distribution(ptr @prefix_net,ptr %p,i8 %prev)
  call void @adapt_price(ptr @prefix_net,ptr %p,i8 %prev,i8 %word,double 0.125)
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%split
  br i1 %end,label %done,label %loop
done:
  ret void
}
