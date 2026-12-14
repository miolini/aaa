define i32 @main() {
entry:
  %z = alloca [3 x double]
  %d = alloca [3 x double]
  store i1 true,ptr @quant_live
  store i64 26,ptr @setting
  br label %loop
loop:
  %k = phi i8 [0,%entry],[%next,%advance]
  call void @unpack(i8 %k,ptr %z,double 0.25)
  call void @wire(i64 0,i64 0,ptr %z,ptr %d,i1 false)
  %read = load i8,ptr @words
  %ok = icmp eq i8 %read,%k
  br i1 %ok,label %advance,label %fail
advance:
  %next = add i8 %k,1
  %end = icmp eq i8 %next,27
  br i1 %end,label %check,label %loop
check:
  %a = call double @straight(double -1.0,i64 26)
  %b = call double @straight(double 1.01,i64 26)
  %c = call double @straight(double 0.99,i64 26)
  %u = fcmp oeq double %a,0.0
  %v = fcmp oeq double %b,0.0
  %w = fcmp oeq double %c,1.0
  %both = and i1 %u,%v
  %clip = and i1 %both,%w
  %randomok = call i1 @sample_rounding()
  %random = and i1 %clip,%randomok
  store i64 64,ptr @cycles
  store i64 31,ptr @cycle
  %hard = call double @relaxation(i64 28)
  store i1 false,ptr @reporting
  %middle = call double @relaxation(i64 28)
  store i64 63,ptr @cycle
  %last = call double @relaxation(i64 28)
  %sumsoft = fadd double %last,%hard
  %zero = fcmp oeq double %sumsoft,0.0
  %half = fcmp oeq double %middle,0.5
  %softok = and i1 %zero,%half
  %soft = and i1 %random,%softok
  store i64 29,ptr @setting
  %far = getelementptr double,ptr %z,i64 2
  store double 5.0,ptr %far
  call void @wire(i64 0,i64 0,ptr %z,ptr %d,i1 false)
  %byte = load i8,ptr @words
  %field = lshr i8 %byte,5
  %three = icmp eq i8 %field,3
  store double 0.0,ptr %far
  call void @receive(i8 %byte,ptr %z,i8 0,i64 29)
  %x = load double,ptr %far
  %exact = fcmp oeq double %x,5.0
  %scaleok = and i1 %three,%exact
  %scale = and i1 %soft,%scaleok
  %hist = getelementptr i8,ptr @words,i64 3
  %key = getelementptr i64,ptr @reset,i64 3
  call void @llvm.memset.p0.i64(ptr @words,i8 26,i64 3,i1 false)
  %dense = call i8 @predict_step(i64 3,i64 0)
  call void @llvm.memset.p0.i64(ptr @words,i8 13,i64 3,i1 false)
  %quiet = call i8 @predict_step(i64 3,i64 0)
  %split = call i8 @predict_step(i64 3,i64 2)
  store i64 1,ptr %key
  %fresh = call i8 @predict_step(i64 3,i64 0)
  %high = icmp eq i8 %dense,2
  %low = icmp eq i8 %quiet,0
  %part = icmp eq i8 %split,1
  %reset = icmp eq i8 %fresh,1
  %p1 = and i1 %high,%low
  %p2 = and i1 %part,%reset
  %predictok = and i1 %p1,%p2
  %predict = and i1 %scale,%predictok
  %pairok = call i1 @neighborhoods()
  %pair = and i1 %predict,%pairok
  call void @prepare_price(i64 0,i64 0)
  %uniform = call double @value(ptr @prob,i64 13)
  call void @commit_price(i8 13)
  call void @prepare_price(i64 1,i64 0)
  %updated = call double @value(ptr @prob,i64 13)
  call void @prepare_price(i64 1,i64 1)
  %restart = call double @value(ptr @prob,i64 13)
  %learn = fcmp ogt double %updated,%uniform
  %restored = fcmp oeq double %restart,%uniform
  %priceok = and i1 %learn,%restored
  %price = and i1 %pair,%priceok
  store i64 37,ptr @setting
  call void @prepare_price(i64 0,i64 0)
  call void @commit_price(i8 13)
  %equal = load double,ptr @alpha
  call void @prepare_price(i64 1,i64 0)
  call void @commit_price(i8 13)
  %popular = load double,ptr @alpha
  call void @prepare_price(i64 1,i64 0)
  call void @commit_price(i8 0)
  %unusual = load double,ptr @alpha
  %same = fcmp oeq double %equal,0.5
  %rise = fcmp ogt double %popular,0.5
  %fall = fcmp olt double %unusual,%popular
  %bothchange = and i1 %rise,%fall
  %blendpriceok = and i1 %bothchange,%same
  %blendprice = and i1 %price,%blendpriceok
  store i64 38,ptr @setting
  store i8 13,ptr @words
  call void @fit_prior(i64 1)
  call void @prepare_price(i64 1,i64 1)
  %seeded = call double @value(ptr @prob,i64 13)
  call void @commit_price(i8 0)
  call void @prepare_price(i64 1,i64 1)
  %reloaded = call double @value(ptr @prob,i64 13)
  %higher = fcmp ogt double %seeded,%uniform
  %stable = fcmp oeq double %seeded,%reloaded
  %warmok = and i1 %higher,%stable
  %warm = and i1 %blendprice,%warmok
  store double 0.375,ptr @radius
  %at = call double @choose(double 0.375,i64 0,i64 0,i64 39)
  %outside = call double @choose(double -0.38,i64 0,i64 0,i64 39)
  %inside = fcmp oeq double %at,0.0
  %neg = fcmp oeq double %outside,-1.0
  %zoneok = and i1 %inside,%neg
  %zone = and i1 %warm,%zoneok
  store i64 40,ptr @setting
  call void @unpack(i8 13,ptr @latent,double 0.25)
  %knot = getelementptr double,ptr @theta,i64 301
  store double 0.0625,ptr %knot
  call void @unpack(i8 13,ptr %z,double 0.25)
  store double 5.0,ptr %z
  call void @wire(i64 1,i64 0,ptr %z,ptr %d,i1 false)
  %shifted = load double,ptr %z
  call void @llvm.memset.p0.i64(ptr %d,i8 0,i64 24,i1 false)
  store double 1.0,ptr %d
  call void @wire(i64 1,i64 0,ptr %z,ptr %d,i1 true)
  %der = call double @value(ptr @adj,i64 301)
  %fw = fcmp oeq double %shifted,4.3125
  %bw = fcmp oeq double %der,1.0
  %m1 = and i1 %fw,%bw
  %isolated = call i1 @has_grid(i64 1,i64 1,i64 40)
  %stopped = call i1 @has_grid(i64 3,i64 0,i64 40)
  %leak = or i1 %isolated,%stopped
  %clean = xor i1 %leak,true
  %memoryok = and i1 %m1,%clean
  %memory = and i1 %zone,%memoryok
  call void @llvm.memset.p0.i64(ptr @code_gradient,i8 0,i64 24,i1 false)
  %nextKnot = getelementptr double,ptr @theta,i64 302
  store double 0.5625,ptr %nextKnot
  %one = getelementptr [3 x double],ptr @latent,i64 1
  call void @unpack(i8 13,ptr %one,double 0.25)
  call void @llvm.memset.p0.i64(ptr %d,i8 0,i64 24,i1 false)
  store double 1.0,ptr %d
  call void @grid_vjp(i64 2,i64 0,i64 41,ptr %d,ptr @code_gradient)
  call void @llvm.memset.p0.i64(ptr %d,i8 0,i64 24,i1 false)
  call void @grid_vjp(i64 1,i64 0,i64 41,ptr %d,ptr @code_gradient)
  %in1 = load double,ptr %d
  %in0 = load double,ptr @future
  %oneFrame = fcmp oeq double %in1,0.5
  %twoFrames = fcmp oeq double %in0,0.0
  %unrollok = and i1 %oneFrame,%twoFrames
  %unroll = and i1 %memory,%unrollok
  call void @unpack(i8 13,ptr %z,double 0.25)
  call void @save_slow(i64 0,i64 0,i64 42,ptr %z)
  store double 4.25,ptr %z
  call void @save_slow(i64 1,i64 0,i64 42,ptr %z)
  %track = call double @value(ptr @slow_state,i64 3)
  call void @save_slow(i64 1,i64 1,i64 42,ptr %z)
  %noTrack = call double @value(ptr @slow_state,i64 3)
  %running = fcmp oeq double %track,4.03125
  %trackReset = fcmp oeq double %noTrack,4.25
  %tracksok = and i1 %running,%trackReset
  %tracks = and i1 %unroll,%tracksok
  %doubleSpan = call double @time_gain(double 6400.0,double 3200.0)
  %silentSpan = call double @time_gain(double 0.0,double 0.0)
  %elapsed = fcmp oeq double %doubleSpan,0.234375
  %fixedSpan = fcmp oeq double %silentSpan,0.125
  %clockgainok = and i1 %elapsed,%fixedSpan
  %clockgain = and i1 %tracks,%clockgainok
  store i64 44,ptr @setting
  call void @remember_probability(i64 0,i64 0,i64 44,i8 13)
  call void @remember_probability(i64 1,i64 0,i64 44,i8 13)
  %tr1 = call double @trust(i64 0,i64 44)
  %tr2 = call double @trust(i64 1,i64 44)
  call void @remember_probability(i64 1,i64 1,i64 44,i8 13)
  %tr3 = call double @trust(i64 1,i64 44)
  %responds = fcmp ogt double %tr2,%tr1
  %isolate = fcmp oeq double %tr1,%tr3
  %trustTestok = and i1 %responds,%isolate
  %trustTest = and i1 %clockgain,%trustTestok
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  call void @llvm.memset.p0.i64(ptr %d,i8 0,i64 24,i1 false)
  store double 1.0,ptr %d
  call void @control_grid(i64 45,ptr @latent,ptr %d,i1 true)
  %s1 = load double,ptr %d
  %s2 = call double @value(ptr @adj,i64 382)
  %passThru = fcmp oeq double %s1,1.0
  %gradient = fcmp oeq double %s2,0.125
  %gatesok = and i1 %passThru,%gradient
  %gates = and i1 %trustTest,%gatesok
  store double 0.125,ptr getelementptr (double,ptr @theta,i64 297)
  store double 0.0,ptr getelementptr (double,ptr @adj,i64 297)
  %oddCurve = call double @trit_curve(double -0.25,double 0.0,i64 46,i1 false)
  %fullCurve = call double @trit_curve(double 1.0,double 0.0,i64 46,i1 false)
  %gCurve = call double @trit_curve(double -0.25,double 1.0,i64 46,i1 true)
  %paramCurve = call double @value(ptr @adj,i64 297)
  %f0 = fcmp oeq double %oddCurve,-0.3125
  %f1 = fcmp oeq double %fullCurve,1.0
  %f2 = fcmp oeq double %gCurve,1.25
  %f3 = fcmp oeq double %paramCurve,-0.5
  %fp = and i1 %f0,%f1
  %bp = and i1 %f2,%f3
  %curveok = and i1 %fp,%bp
  %curve = and i1 %gates,%curveok
  %ga = call double @sparse_grad(double 4.0,double 0.0,i64 47)
  %gb = call double @sparse_grad(double 3.75,double 0.0,i64 47)
  %gc = call double @sparse_grad(double 4.25,double 0.0,i64 47)
  %gm = fcmp oeq double %ga,0.0
  %gn = fcmp olt double %gb,0.0
  %gp = fcmp ogt double %gc,0.0
  %gs = and i1 %gn,%gp
  %sparseok = and i1 %gm,%gs
  %sparse = and i1 %curve,%sparseok
  store double 0.0,ptr getelementptr (double,ptr @theta,i64 299)
  store double 0.0,ptr getelementptr (double,ptr @adj,i64 299)
  %scaledCode = call double @gain_code(double 0.75,double 0.0,i64 2,i64 49,i1 false)
  %scaledDx = call double @gain_code(double %scaledCode,double 2.0,i64 2,i64 49,i1 true)
  %scaledDw = call double @value(ptr @adj,i64 299)
  %slopeOk = fcmp oeq double %scaledDx,2.0
  %gainOk = fcmp oeq double %scaledDw,0.375
  %gainsok = and i1 %slopeOk,%gainOk
  %gains = and i1 %sparse,%gainsok
  call void @unpack(i8 13,ptr %z,double 0.25)
  call void @translate_grid(ptr %z,i64 50,i1 false)
  %off0 = load double,ptr %z
  call void @translate_grid(ptr %z,i64 50,i1 true)
  %off1 = load double,ptr %z
  %subtracted = fcmp oeq double %off0,3.875
  %returned = fcmp oeq double %off1,4.0
  %offsetsok = and i1 %subtracted,%returned
  %offsets = and i1 %gains,%offsetsok
  store double 0.25,ptr @theta
  store i64 -1,ptr @edges
  %blank = call double @read_frozen(i64 0,double 0.0)
  store i64 0,ptr @edges
  %unblank = call double @read_frozen(i64 0,double 0.0)
  %inactive = fcmp oeq double %blank,0.0
  %enabledEdge = fcmp oeq double %unblank,0.25
  %prunedok = and i1 %inactive,%enabledEdge
  %pruned = and i1 %offsets,%prunedok
  store i64 0,ptr getelementptr (i64,ptr @edges,i64 1)
  %aliasEdge = call double @read_frozen(i64 9,double 0.0)
  %mappedok = fcmp oeq double %aliasEdge,%unblank
  %mapped = and i1 %pruned,%mappedok
  store double 1.0,ptr getelementptr (double,ptr @theta,i64 112)
  call void @distill_grid()
  %leftGrid = call double @distilled(i64 12,double 3.75)
  %midGrid = call double @distilled(i64 12,double 4.0)
  %rightGrid = call double @distilled(i64 12,double 4.25)
  %gl = fcmp oeq double %leftGrid,0.75
  %gm2 = fcmp oeq double %midGrid,1.0
  %gr = fcmp oeq double %rightGrid,0.75
  %outerMatch = and i1 %gl,%gr
  %distillok = and i1 %outerMatch,%gm2
  %distill = and i1 %mapped,%distillok
  call void @allocate_knots(i64 54)
  %fixedMid = call double @read_compact(i64 0,i64 1)
  call void @allocate_knots(i64 55)
  %liveMid = call double @read_compact(i64 0,i64 1)
  %dropped = fcmp oeq double %fixedMid,0.75
  %preserved = fcmp oeq double %liveMid,1.0
  %allocateok = and i1 %dropped,%preserved
  %allocate = and i1 %distill,%allocateok
  %status = select i1 %allocate,i32 0,i32 1
  ret i32 %status
fail:
  ret i32 1
}

define internal i1 @sample_rounding() {
entry:
  store i64 1048576,ptr @cycles
  store i1 false,ptr @reporting
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %sum = phi double [0.0,%entry],[%total,%loop]
  store i64 %i,ptr @cycle
  %q = call double @choose(double -0.25,i64 2,i64 1,i64 27)
  %total = fadd double %sum,%q
  %next = add i64 %i,1
  %done = icmp eq i64 %next,65536
  br i1 %done,label %verify,label %loop
verify:
  %error = fadd double %total,16384.0
  %abs = call double @llvm.fabs.f64(double %error)
  %sample = fcmp olt double %abs,512.0
  store i1 true,ptr @reporting
  %test = call double @choose(double -0.25,i64 2,i64 1,i64 27)
  %exact = fcmp oeq double %test,0.0
  %ok = and i1 %sample,%exact
  ret i1 %ok
}

define internal i1 @neighborhoods() {
entry:
  br label %outer
outer:
  %a = phi i8 [0,%entry],[%an,%advance]
  br label %inner
inner:
  %b = phi i8 [0,%outer],[%bn,%inner]
  %count = phi i8 [0,%outer],[%n,%inner]
  %allowed = call i1 @neighbor(i8 %a,i8 %b)
  %hit = zext i1 %allowed to i8
  %n = add i8 %count,%hit
  %bn = add i8 %b,1
  %end = icmp eq i8 %bn,27
  br i1 %end,label %verify,label %inner
verify:
  %valid = icmp eq i8 %n,19
  br i1 %valid,label %advance,label %fail
advance:
  %an = add i8 %a,1
  %done = icmp eq i8 %an,27
  br i1 %done,label %pass,label %outer
pass:
  ret i1 true
fail:
  ret i1 false
}
