; Use the same partition and observations as the single layer reference.
; Joint loss is half the squared PCM envelope error plus weighted RGB loss.
define internal double @evaluate(i64 %first,i64 %limit,i1 %back) {
entry:
  call void @llvm.memset.p0.i64(ptr @mass,i8 0,i64 4096,i1 false)
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  call void @llvm.memset.p0.i64(ptr @residual,i8 0,i64 7272,i1 false)
  call void @llvm.memset.p0.i64(ptr @partial,i8 0,i64 16968,i1 false)
  call void @llvm.memset.p0.i64(ptr @pred,i8 0,i64 16968,i1 false)
  call void @llvm.memset.p0.i64(ptr @future,i8 0,i64 7272,i1 false)
  store double 0.0,ptr @probe
  store double 0.0,ptr @waveError
  store double 0.0,ptr @metricSum
  %count = sub i64 %limit,%first
  %n = uitofp i64 %count to double
  br label %infer
infer:
  %i = phi i64 [%first,%entry],[%next,%infer]
  %vsum = phi double [0.0,%entry],[%vnext,%infer]
  %asum = phi double [0.0,%entry],[%anext,%infer]
  %r = getelementptr [58 x double],ptr @rows,i64 %i
  %y = getelementptr [7 x double],ptr @pred,i64 %i
  %d = getelementptr [7 x double],ptr @partial,i64 %i
  call void @flow(i64 %i,i64 %first,i1 false)
  call void @exposure(i64 %i,i64 %first,i1 false)
  call void @neutral_limit(i64 %i,i1 false)
  %v = call double @objective(i64 12,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  %a = call double @value(ptr %r,i64 2)
  %target = call double @value(ptr %r,i64 3)
  %delta = call double @value(ptr %y,i64 6)
  %corrected = fadd double %a,%delta
  %error = fsub double %corrected,%target
  %da = getelementptr double,ptr %d,i64 6
  store double %error,ptr %da
  %cost = call double @half_square(double %error)
  %factor = call double @frame_weight(i64 %i,ptr %d)
  %wave = call double @wave_frame(i64 %i,i1 %back)
  %jointAudio = fadd double %cost,%wave
  %aw = fmul double %jointAudio,%factor
  %zptr = getelementptr [3 x double],ptr @latent,i64 %i
  %dptr = getelementptr [3 x double],ptr @residual,i64 %i
  %tone = call double @tone_response(ptr %r,ptr %zptr,ptr %y,ptr %dptr,ptr %d,i1 %back)
  %correctedLoss = fadd double %v,%tone
  %vw = fmul double %correctedLoss,%factor
  %anext = fadd double %asum,%aw
  %vnext = fadd double %vsum,%vw
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%limit
  br i1 %done,label %reduce,label %infer
reduce:
  %video = fdiv double %vnext,%n
  %audio = fdiv double %anext,%n
  store double %video,ptr @visual
  store double %audio,ptr @sound
  %dataLoss = fadd double %video,%audio
  %penalty = call double @diversity(i64 %first,i64 %limit,double %n)
  %loss = fadd double %dataLoss,%penalty
  br i1 %back,label %reverse,label %end
reverse:
  %b = phi i64 [%limit,%reduce],[%prev,%reverse]
  %prev = sub i64 %b,1
  call void @neutral_limit(i64 %prev,i1 true)
  call void @exposure(i64 %prev,i64 %first,i1 true)
  call void @flow(i64 %prev,i64 %first,i1 true)
  %last = icmp eq i64 %prev,%first
  br i1 %last,label %end,label %reverse
end:
  ret double %loss
}

define internal i1 @check(i64 %limit) {
entry:
  %copy = alloca [512 x double],align 16
  %base = call double @evaluate(i64 0,i64 %limit,i1 true)
  call void @llvm.memcpy.p0.p0.i64(ptr %copy,ptr @adj,i64 4096,i1 false)
  %nf = uitofp i64 %limit to double
  %size = load i64,ptr @width
  br label %loop
loop:
  %k = phi i64 [0,%entry],[%next,%advance]
  %mask = phi i64 [0,%entry],[%seen,%advance]
  %p = getelementptr double,ptr @theta,i64 %k
  %x = load double,ptr %p
  %up = fadd double %x,0x3E60000000000000
  %down = fsub double %x,0x3E60000000000000
  store double %up,ptr %p
  %a = call double @evaluate(i64 0,i64 %limit,i1 false)
  store double %down,ptr %p
  %b = call double @evaluate(i64 0,i64 %limit,i1 false)
  store double %x,ptr %p
  %diff = fsub double %a,%b
  %fd = fmul double %diff,16777216.0
  %raw = call double @value(ptr %copy,i64 %k)
  %analytic = fdiv double %raw,%nf
  %gap = fsub double %fd,%analytic
  %err = call double @llvm.fabs.f64(double %gap)
  %ok = fcmp olt double %err,1.0e-8
  br i1 %ok,label %advance,label %fail
advance:
  %abs = call double @llvm.fabs.f64(double %analytic)
  %active = fcmp ogt double %abs,1.0e-12
  %enc = icmp ult i64 %k,108
  %pcm = icmp uge i64 %k,81
  %incoming = select i1 %pcm,i64 2,i64 1
  %shift = sub i64 %k,108
  %lane = urem i64 %shift,63
  %out = icmp uge i64 %lane,54
  %readout = select i1 %out,i64 8,i64 4
  %block = select i1 %enc,i64 %incoming,i64 %readout
  %id = select i1 %active,i64 %block,i64 0
  %extra = icmp uge i64 %k,297
  %used = and i1 %extra,%active
  %bit = select i1 %used,i64 16,i64 0
  %group = select i1 %extra,i64 %bit,i64 %id
  %seen = or i64 %mask,%group
  %next = add i64 %k,1
  %done = icmp eq i64 %next,%size
  br i1 %done,label %end,label %loop
end:
  %extent = call double @value(ptr @rows,i64 1)
  %has = fcmp ogt double %extent,0.0
  %required = select i1 %has,i64 15,i64 5
  %larger = icmp ugt i64 %size,297
  %setting = load i64,ptr @setting
  %which = sub i64 %setting,13
  %cross = icmp ule i64 %which,2
  %empty = xor i1 %has,true
  %bypass = and i1 %cross,%empty
  %require = select i1 %bypass,i1 false,i1 %larger
  %additional = select i1 %require,i64 16,i64 0
  %all = or i64 %required,%additional
  %valid = icmp eq i64 %seen,%all
  ret i1 %valid
fail:
  ret i1 false
}

@fitfmt = private constant [65 x i8] c"%lld %lld %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g\0A\00"
define i32 @main() {
entry:

  %mp = alloca i64
  %np = alloca i64
  %ep = alloca i64
  %header = call i32 (ptr,...) @scanf(ptr @args,ptr %mp,ptr %np,ptr %ep)
  %present = icmp eq i32 %header,3
  br i1 %present,label %config,label %fail
config:
  %requested = load i64,ptr %mp
  %pcmFit = icmp uge i64 %requested,56
  %mode = select i1 %pcmFit,i64 34,i64 %requested
  %frames = load i64,ptr %np
  %epochs = load i64,ptr %ep
  %known = icmp ule i64 %requested,88
  %nm = sub i64 %frames,6
  %em = sub i64 %epochs,1
  %sizeok = icmp ule i64 %nm,297
  %iter = icmp ult i64 %em,2000
  %valid = and i1 %sizeok,%iter
  %ok = and i1 %valid,%known
  br i1 %ok,label %read,label %fail
read:
  %row = phi i64 [0,%config],[%next,%check]
  %data = getelementptr [58 x double],ptr @rows,i64 %row
  %loaded = call i1 @readrow(ptr %data,i64 %row)
  br i1 %loaded,label %check,label %fail
check:
  %next = add i64 %row,1
  %done = icmp eq i64 %next,%frames
  br i1 %done,label %end,label %read
end:
  %c = call i32 @getchar()
  %newline = icmp eq i32 %c,10
  %last = call i32 @getchar()
  %eof = icmp eq i32 %last,-1
  %complete = and i1 %newline,%eof
  br i1 %complete,label %source,label %fail
source:
  br i1 %pcmFit,label %waveform,label %initial
waveform:
  call void @choose_stat()
  %found = call i1 @load_wave(i64 %frames,i64 %requested)
  br i1 %found,label %initial,label %fail
initial:
  store i64 %mode,ptr @setting
  %hold = udiv i64 %frames,3
  %split = sub i64 %frames,%hold
  call void @fit_noise(i64 %split)
  call void @calibrate_ranges(i64 %requested,i64 %split)
  call void @preflight(i64 %split)
  call void @occupancy(i64 %split)
  %act = icmp eq i64 %mode,1
  %dim = select i1 %act,i64 324,i64 297
  %activated2 = icmp eq i64 %mode,2
  %dim2 = select i1 %activated2,i64 298,i64 %dim
  %activated8 = icmp eq i64 %mode,8
  %dim8 = select i1 %activated8,i64 325,i64 %dim2
  %activated9 = icmp eq i64 %mode,9
  %dim9 = select i1 %activated9,i64 325,i64 %dim8
  %activated11 = icmp eq i64 %mode,11
  %dim11 = select i1 %activated11,i64 378,i64 %dim9
  %activated12 = icmp eq i64 %mode,12
  %dim12 = select i1 %activated12,i64 324,i64 %dim11
  %activated13 = icmp eq i64 %mode,13
  %dim13 = select i1 %activated13,i64 333,i64 %dim12
  %activated14 = icmp eq i64 %mode,14
  %dim14 = select i1 %activated14,i64 306,i64 %dim13
  %activated15 = icmp eq i64 %mode,15
  %dim15 = select i1 %activated15,i64 351,i64 %dim14
  %activated16 = icmp eq i64 %mode,16
  %dim16 = select i1 %activated16,i64 306,i64 %dim15
  %activated20 = icmp eq i64 %mode,20
  %dim20 = select i1 %activated20,i64 324,i64 %dim16
  %activated23 = icmp eq i64 %mode,23
  %dim23 = select i1 %activated23,i64 325,i64 %dim20
  %activated24 = icmp eq i64 %mode,24
  %dim24 = select i1 %activated24,i64 300,i64 %dim23
  store i64 %dim24,ptr @width
  call void @seed()
  %basicSize = load i64,ptr @width
  %prime = icmp eq i64 %mode,5
  %cut = icmp eq i64 %mode,18
  %timed = icmp eq i64 %mode,19
  %emphasis = or i1 %cut,%prime
  %schedule = or i1 %timed,%emphasis
  br i1 %timed,label %timing,label %untimed
timing:
  call void @duration(i64 %split)
  br label %validate
untimed:
  br i1 %cut,label %detect,label %other
detect:
  call void @cuts(i64 %split)
  br label %validate
other:
  br i1 %prime,label %prepare,label %validate
prepare:
  store i1 true,ptr @reporting
  %init = call double @evaluate(i64 0,i64 %split,i1 true)
  call void @rare_weights(i64 %split)
  store i1 false,ptr @reporting
  br label %validate
validate:
  %checked = call i1 @check(i64 6)
  br i1 %checked,label %fit,label %fail
fit:
  call void @initialize_analysis(i64 %requested,i64 %split)
  call void @seed_wave(i64 %requested)
  call void @start_joint(i64 %requested,i64 %split)
  %gridId = sub i64 %mode,40
  %history = icmp ule i64 %gridId,5
  %dual = call i1 @two_tracks(i64 %mode)
  %controlled = call i1 @gated_grid(i64 %mode)
  %expanded = or i1 %dual,%controlled
  %gridWidth = select i1 %expanded,i64 459,i64 378
  %curve = icmp eq i64 %mode,46
  %gain = icmp eq i64 %mode,49
  %translate = icmp eq i64 %mode,50
  %axes = or i1 %gain,%translate
  %compact = select i1 %axes,i64 300,i64 %basicSize
  %ordinary = select i1 %curve,i64 298,i64 %compact
  %baseSize = select i1 %history,i64 %gridWidth,i64 %ordinary
  %toneFit = icmp uge i64 %requested,69
  %oldWidth = select i1 %toneFit,i64 468,i64 387
  %liftIndex = sub i64 %requested,77
  %lifted = icmp ule i64 %liftIndex,4
  %multi = icmp eq i64 %requested,79
  %depth = select i1 %multi,i64 504,i64 486
  %waveWidth = select i1 %lifted,i64 %depth,i64 %oldWidth
  %size = select i1 %pcmFit,i64 %waveWidth,i64 %baseSize
  store i64 %size,ptr @width
  %quantize = icmp uge i64 %mode,25
  store i1 %quantize,ptr @quant_live
  store i64 %epochs,ptr @cycles
  store i1 true,ptr @reporting
  %nf = uitofp i64 %split to double
  %rate = fdiv double 0.25,%nf
  store i1 false,ptr @reporting
  call void @warm_start(i64 %requested,i64 %split)
  call void @reload_prior(i64 %requested)
  store i1 true,ptr @reporting
  %start = call double @evaluate(i64 0,i64 %split,i1 false)
  %test = call double @evaluate(i64 %split,i64 %frames,i1 false)
  %rgb0 = load double,ptr @visual
  %pcm0 = load double,ptr @sound
  store i1 false,ptr @reporting
  call void @retain(i64 %requested,i64 %split,i64 0,i1 false)
  br label %epoch
epoch:
  %e = phi i64 [0,%fit],[%en,%advance]
  store i64 %e,ptr @cycle
  %cost = call double @evaluate(i64 0,i64 %split,i1 true)
  %balancedFit = icmp eq i64 %mode,5
  %preserved = call i1 @conserved(double %nf)
  %massOk = select i1 %balancedFit,i1 %preserved,i1 true
  br i1 %massOk,label %step,label %fail
step:
  %k = phi i64 [0,%epoch],[%kn,%write]
  %p = getelementptr double,ptr @theta,i64 %k
  %w = load double,ptr %p
  %g = call double @value(ptr @adj,i64 %k)
  %shared = icmp eq i64 %mode,2
  %scalar = icmp eq i64 %k,297
  %adjust = and i1 %shared,%scalar
  %fast = fmul double %rate,16.0
  %lr = select i1 %adjust,double %fast,double %rate
  %free = icmp eq i64 %mode,8
  %penalize = icmp eq i64 %mode,9
  %guarded = icmp eq i64 %mode,23
  %initialGeometry = or i1 %free,%penalize
  %geometry = or i1 %guarded,%initialGeometry
  %movable = icmp uge i64 %k,297
  %knot = and i1 %geometry,%movable
  %moves = fmul double %lr,128.0
  %knotRate = select i1 %knot,double %moves,double %lr
  %gateMode = sub i64 %mode,13
  %gated = icmp ule i64 %gateMode,1
  %extraParam = and i1 %gated,%movable
  %ref = icmp eq i64 %mode,20
  %resetEdge = and i1 %ref,%movable
  %boost = or i1 %extraParam,%resetEdge
  %normalRate = select i1 %boost,double %fast,double %knotRate
  %gridParam = and i1 %history,%movable
  %mult = select i1 %dual,double 16.0,double 32.0
  %gridRate = fmul double %rate,%mult
  %speed = select i1 %gridParam,double %gridRate,double %normalRate
  %retuned = or i1 %curve,%gain
  %curveParam = and i1 %retuned,%movable
  %curveRate = fmul double %rate,512.0
  %shifting = and i1 %translate,%movable
  %shiftRate = fmul double %rate,64.0
  %axisRate = select i1 %shifting,double %shiftRate,double %speed
  %eta = select i1 %curveParam,double %curveRate,double %axisRate
  %adaptive = icmp eq i64 %mode,6
  br i1 %adaptive,label %lag,label %plain
lag:
  %velocity = call double @lag(i64 %k,double %g)
  br label %plain
plain:
  %dir = phi double [%g,%step],[%velocity,%lag]
  %individual = icmp eq i64 %requested,70
  %toneParam = icmp uge i64 %k,387
  %compensate = and i1 %individual,%toneParam
  %boosted = fmul double %eta,3.0
  %actualRate = select i1 %compensate,double %boosted,double %eta
  %folded = icmp eq i64 %requested,76
  %encoderParam = icmp ult i64 %k,108
  %rescale = and i1 %folded,%encoderParam
  %adjustRate = select i1 %rescale,double %fast,double %actualRate
  %liftParam = icmp uge i64 %k,468
  %large = fmul double %eta,128.0
  %learning = select i1 %liftParam,double %large,double %adjustRate
  %preconditioned = call double @warm_step(i64 %requested,i64 %k,double %dir,double %nf)
  %s = fmul double %preconditioned,%learning
  %unconstrained = fsub double %w,%s
  %pull = and i1 %penalize,%movable
  %shrunk = call double @proximal(double %unconstrained,double 0.000244140625)
  %trial = select i1 %pull,double %shrunk,double %unconstrained
  %lo = call double @llvm.maxnum.f64(double %trial,double -0.4375)
  %hi = call double @llvm.minnum.f64(double %lo,double 0.4375)
  %rawProposal = select i1 %curveParam,double %hi,double %trial
  %proposal = call double @project_lift(i64 %requested,i64 %k,double %rawProposal)
  %abs = call double @llvm.fabs.f64(double %proposal)
  %safe = fcmp olt double %abs,16.0
  br i1 %safe,label %write,label %fail
write:
  store double %proposal,ptr %p
  %kn = add i64 %k,1
  %endk = icmp eq i64 %kn,%size
  br i1 %endk,label %advance,label %step
advance:
  %en = add i64 %e,1
  %finished = icmp eq i64 %en,%epochs
  call void @retain(i64 %requested,i64 %split,i64 %en,i1 %finished)
  br i1 %finished,label %report,label %epoch
report:
  store i1 true,ptr @reporting
  call void @simplify(i64 %mode,i64 %split)
  call void @tune_radius(i64 %split,i64 %mode)
  %train = call double @evaluate(i64 0,i64 %split,i1 false)
  %initprior = icmp eq i64 %mode,38
  br i1 %initprior,label %prior,label %fitted
prior:
  call void @fit_prior(i64 %split)
  br label %fitted
fitted:
  br i1 %cut,label %measureCuts,label %validation
measureCuts:
  %amount = call double @focused(i64 %split)
  br label %validation
validation:
  %focus = phi double [0.0,%fitted],[%amount,%measureCuts]
  %held = call double @evaluate(i64 %split,i64 %frames,i1 false)
  %rgb1 = load double,ptr @visual
  %pcm1 = load double,ptr @sound
  %extra = load double,ptr @probe
  %origin = call double @value(ptr @theta,i64 297)
  %share = icmp eq i64 %mode,2
  %sharedAxis = or i1 %share,%curve
  %center = or i1 %sharedAxis,%axes
  %out1 = select i1 %center,double %origin,double %extra
  %peak = load double,ptr @max_weight
  %targeted = select i1 %cut,double %focus,double %peak
  %out2 = select i1 %schedule,double %targeted,double %out1
  %lagged = icmp eq i64 %mode,6
  %memory = load double,ptr @retained
  %visits = load double,ptr @observed
  %safeN = call double @llvm.maxnum.f64(double %visits,double 1.0)
  %fraction = fdiv double %memory,%safeN
  %out3 = select i1 %lagged,double %fraction,double %out2
  %tune = icmp eq i64 %mode,39
  %radius = load double,ptr @radius
  %previousMeasure = select i1 %tune,double %radius,double %out3
  %countRemoved = load double,ptr @reduced
  %simplified = load i1,ptr @frozen
  %standard = select i1 %simplified,double %countRemoved,double %previousMeasure
  %waveSum = load double,ptr @waveError
  %nh = uitofp i64 %hold to double
  %audit = load i64,ptr @metricId
  %wanted = icmp ne i64 %audit,0
  %metricSum = load double,ptr @metricSum
  %component = select i1 %wanted,double %metricSum,double %waveSum
  %waveMse = fdiv double %component,%nh
  %measure = select i1 %pcmFit,double %waveMse,double %standard
  call void @export_model(i64 %requested,i64 %frames)
  call void @wave_trace(i64 %requested)
  call void @marginal(i64 %requested,i64 %split,i64 %frames,double %held,double %rgb1,double %pcm1)
  %printed = call i32 (ptr,...) @printf(ptr @fitfmt,i64 %split,i64 %hold,double %start,double %train,double %test,double %held,double %rgb0,double %rgb1,double %pcm0,double %pcm1,double %measure)
  ret i32 0
fail:
  ret i32 1
}
