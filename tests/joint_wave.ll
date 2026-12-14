; Full native interleaved S16LE buffers and a shared three trit conditioning
; vector. No independent audio code. Validate all boundaries before fitting.
@referenceWave = internal global [960000 x i16] zeroinitializer
@decodedWave = internal global [960000 x i16] zeroinitializer
@begins = internal global [304 x i64] zeroinitializer
@channels = internal global i64 0
@waveMode = internal global i64 0
@waveError = internal global double 0.0
@refName = private constant [9 x i8] c"WAVE_REF\00"
@decName = private constant [9 x i8] c"WAVE_DEC\00"
@chName = private constant [8 x i8] c"WAVE_CH\00"
@rbWave = private constant [3 x i8] c"rb\00"
declare ptr @getenv(ptr)
declare ptr @fopen(ptr,ptr)
declare i64 @fread(ptr,i64,i64,ptr)
declare i32 @fgetc(ptr)
declare i32 @fclose(ptr)
declare i32 @ferror(ptr)

define internal i1 @read_wave(ptr %name,ptr %samples,i64 %n) {
  %path = call ptr @getenv(ptr %name)
  %set = icmp ne ptr %path,null
  br i1 %set,label %open,label %bad
open:
  %f = call ptr @fopen(ptr %path,ptr @rbWave)
  %opened = icmp ne ptr %f,null
  br i1 %opened,label %read,label %bad
read:
  %bytes = shl i64 %n,1
  %got = call i64 @fread(ptr %samples,i64 1,i64 %bytes,ptr %f)
  %next = call i32 @fgetc(ptr %f)
  %io = call i32 @ferror(ptr %f)
  %rc = call i32 @fclose(ptr %f)
  %err = or i32 %rc,%io
  %clean = icmp eq i32 %err,0
  %size = icmp eq i64 %got,%bytes
  %eof = icmp eq i32 %next,-1
  %exact = and i1 %size,%eof
  %ok = and i1 %clean,%exact
  ret i1 %ok
bad:
  ret i1 false
}

define internal i1 @load_wave(i64 %n,i64 %setting) {
entry:
  %env = call ptr @getenv(ptr @chName)
  %set = icmp ne ptr %env,null
  br i1 %set,label %parse,label %bad
parse:
  %v = load i8,ptr %env
  %digit = sub i8 %v,48
  %valid = icmp ule i8 %digit,2
  br i1 %valid,label %config,label %bad
config:
  %rest = getelementptr i8,ptr %env,i64 1
  %stop = load i8,ptr %rest
  %single = icmp eq i8 %stop,0
  %ch = zext i8 %digit to i64
  %off = icmp eq i64 %ch,0
  %div = select i1 %off,i64 1,i64 %ch
  store i64 %ch,ptr @channels
  store i64 %setting,ptr @waveMode
  br i1 %single,label %loop,label %bad
loop:
  %i = phi i64 [0,%config],[%next,%save]
  %start = phi i64 [0,%config],[%end,%save]
  %r = getelementptr [58 x double],ptr @rows,i64 %i
  %extent = call double @value(ptr %r,i64 1)
  %count = fptoui double %extent to i64
  %back = uitofp i64 %count to double
  %exact = fcmp oeq double %extent,%back
  %none = icmp eq i64 %count,0
  %same = icmp eq i1 %none,%off
  %rem = urem i64 %count,%div
  %aligned = icmp eq i64 %rem,0
  %end = add i64 %start,%count
  %safe = icmp ule i64 %end,960000
  %a = and i1 %safe,%same
  %b = and i1 %aligned,%exact
  %ok = and i1 %a,%b
  br i1 %ok,label %save,label %bad
save:
  %next = add i64 %i,1
  %ptr = getelementptr i64,ptr @begins,i64 %next
  store i64 %end,ptr %ptr
  %last = icmp eq i64 %next,%n
  br i1 %last,label %finish,label %loop
finish:
  br i1 %off,label %silent,label %audio
silent:
  ret i1 true
audio:
  %x = call i1 @read_wave(ptr @decName,ptr @decodedWave,i64 %end)
  %y = call i1 @read_wave(ptr @refName,ptr @referenceWave,i64 %end)
  %files = and i1 %x,%y
  br i1 %files,label %verify,label %bad
verify:
  %dx = call i1 @aligned_wave(ptr @decodedWave,i64 %n,i64 2)
  %dy = call i1 @aligned_wave(ptr @referenceWave,i64 %n,i64 3)
  %both = and i1 %dx,%dy
  %swap = icmp eq i64 %setting,59
  %pair = icmp eq i64 %ch,2
  %run = and i1 %swap,%pair
  %validPair = and i1 %run,%both
  br i1 %validPair,label %exchange,label %finishLoad
exchange:
  call void @swap_wave(ptr @decodedWave,i64 %end)
  call void @swap_wave(ptr @referenceWave,i64 %end)
  br label %finishLoad
finishLoad:
  %actual = select i1 %swap,i64 58,i64 %setting
  store i64 %actual,ptr @waveMode
  ret i1 %both
bad:
  ret i1 false
}

; Read by byte so native sample order is independent of host endianness.
define internal double @pcm_value(ptr %src,i64 %idx) alwaysinline {
  %p = getelementptr i16,ptr %src,i64 %idx
  %q = getelementptr i8,ptr %p,i64 1
  %a = load i8,ptr %p
  %b = load i8,ptr %q
  %lo = zext i8 %a to i16
  %v = zext i8 %b to i16
  %hi = shl i16 %v,8
  %word = or i16 %hi,%lo
  %signed = sitofp i16 %word to double
  %amp = fmul double %signed,0.000030517578125
  ret double %amp
}

; A shared KAN maps the quantized latent to gain modulation. A separate
; spline per measured channel learns a nonlinear residual in signed PCM.
define internal double @wave_frame(i64 %i,i1 %back) {
entry:
  %mode = load i64,ptr @waveMode
  %ch = load i64,ptr @channels
  %active = icmp ne i64 %ch,0
  %live = load i1,ptr @quant_live
  %run = and i1 %live,%active
  br i1 %run,label %prepare,label %empty
empty:
  ret double 0.0
prepare:
  %a = getelementptr i64,ptr @begins,i64 %i
  %b = getelementptr i64,ptr %a,i64 1
  %start = load i64,ptr %a
  %end = load i64,ptr %b
  %len = sub i64 %end,%start
  %nf = uitofp i64 %len to double
  %inv = fdiv double 1.0,%nf
  %row = getelementptr [58 x double],ptr @rows,i64 %i
  %rms = call double @value(ptr %row,i64 3)
  %power = fmul double %rms,%rms
  %relative = fmul double %power,256.0
  %reg = fadd double %relative,1.0
  %ratio = fdiv double 2.0,%reg
  %normalize = icmp eq i64 %mode,62
  %frozen = load i1,ptr @reporting
  %apply = select i1 %frozen,i1 false,i1 %normalize
  %w = select i1 %apply,double %ratio,double 1.0
  %mult = fmul double %inv,%w
  %z = getelementptr [3 x double],ptr @latent,i64 %i
  %dz = getelementptr [3 x double],ptr @residual,i64 %i
  %y = alloca [2 x double]
  %dy = alloca [2 x double]
  call void @llvm.memset.p0.i64(ptr %y,i8 0,i64 16,i1 false)
  call void @llvm.memset.p0.i64(ptr %dy,i8 0,i64 16,i1 false)
  call void @layer(i64 297,i64 2,i64 3,i64 %ch,ptr %z,ptr %y,ptr null,ptr null,i1 false)
  %mask = sub i64 %ch,1
  %fit = icmp uge i64 %mode,57
  %train = and i1 %fit,%back
  %eval = load i1,ptr @reporting
  %which = select i1 %eval,i64 57,i64 %mode
  br label %loop
loop:
  %j = phi i64 [%start,%prepare],[%next,%metric]
  %total = phi double [0.0,%prepare],[%sum,%metric]
  %lane = and i64 %j,%mask
  %x = call double @pcm_value(ptr @decodedWave,i64 %j)
  %target = call double @pcm_value(ptr @referenceWave,i64 %j)
  %gain = call double @value(ptr %y,i64 %lane)
  %code = fmul double %x,8.0
  %u = fadd double %code,4.0
  %off = mul i64 %lane,9
  %base = add i64 %off,351
  %left = call double @spline(i64 %base,double %u,double 0.0,i1 false)
  %mirror = fsub double 4.0,%code
  %right = call double @spline(i64 %base,double %mirror,double 0.0,i1 false)
  %span = fsub double %left,%right
  %res = fmul double %span,0.5
  %scale = fmul double %x,4.0
  %mod = fmul double %gain,%scale
  %coupled = call double @cross_sample(i64 %mode,i64 %ch,i64 %j,i64 %lane,double 0.0,i1 false)
  %correction = fadd double %coupled,%res
  %shift = fadd double %correction,%mod
  %predict = fadd double %x,%shift
  %error = fsub double %predict,%target
  %baseError = fsub double %error,%mod
  %cache = load i1,ptr @caching
  br i1 %cache,label %collect,label %metric
collect:
  %square = fmul double %scale,%scale
  %cross = fmul double %scale,%baseError
  %u1 = getelementptr double,ptr @energyWave,i64 %lane
  %u2 = getelementptr double,ptr @crossWave,i64 %lane
  call void @accum(ptr %u1,double %square)
  call void @accum(ptr %u2,double %cross)
  br label %metric
metric:
  %hash = getelementptr i64,ptr @hashWave,i64 %lane
  %old = load i64,ptr %hash
  %bits = bitcast double %predict to i64
  %mix = xor i64 %bits,%old
  %updated = mul i64 %mix,1099511628211
  store i64 %updated,ptr %hash
  %objective = call {double,double} @wave_objective(i64 %which,double %predict,double %target,double %error)
  %cost = extractvalue {double,double} %objective,0
  %sq = fmul double %cost,2.0
  %sum = fadd double %total,%sq
  %slope = extractvalue {double,double} %objective,1
  %rel = sub i64 %j,%start
  %sp = getelementptr double,ptr @waveSamples,i64 %rel
  %tp = getelementptr double,ptr @waveTarget,i64 %rel
  %gp = getelementptr double,ptr @waveGrad,i64 %rel
  store double %predict,ptr %sp
  store double %target,ptr %tp
  store double %slope,ptr %gp
  %next = add i64 %j,1
  %last = icmp eq i64 %next,%end
  br i1 %last,label %finish,label %loop
finish:
  %aux = call double @buffer_loss(i64 %which,i64 %ch,i64 %len)
  %costSum = fadd double %sum,%aux
  br i1 %train,label %reverse,label %report
reverse:
  %k = phi i64 [0,%finish],[%kn,%reverse]
  %idx = add i64 %start,%k
  %channel = and i64 %idx,%mask
  %sample = call double @pcm_value(ptr @decodedWave,i64 %idx)
  %amp = fmul double %sample,8.0
  %pos = fadd double 4.0,%amp
  %neg = fsub double 4.0,%amp
  %stride = mul i64 %channel,9
  %id = add i64 %stride,351
  %grad = call double @value(ptr @waveGrad,i64 %k)
  %d = fmul double %grad,%mult
  %half = fmul double %d,0.5
  %other = fneg double %half
  %dc = call double @spline(i64 %id,double %pos,double %half,i1 true)
  %dm = call double @spline(i64 %id,double %neg,double %other,i1 true)
  %crossAdj = call double @cross_sample(i64 %mode,i64 %ch,i64 %idx,i64 %channel,double %d,i1 true)
  %dx = fmul double %sample,4.0
  %dg = fmul double %d,%dx
  %p = getelementptr double,ptr %dy,i64 %channel
  call void @accum(ptr %p,double %dg)
  %kn = add i64 %k,1
  %complete = icmp eq i64 %kn,%len
  br i1 %complete,label %learn,label %reverse
learn:
  call void @layer(i64 297,i64 2,i64 3,i64 %ch,ptr %z,ptr null,ptr %dz,ptr %dy,i1 true)
  br label %report
report:
  %mse = fmul double %costSum,%mult
  store double %inv,ptr @normWave
  %omit = load i1,ptr @caching
  br i1 %omit,label %empty,label %save
save:
  call void @read_stat(i64 %ch,i64 %len,double %inv)
  call void @accum(ptr @waveError,double %mse)
  %loss = fmul double %mse,0.5
  ret double %loss
}

@caching = internal global i1 false
@energyWave = internal global [2 x double] zeroinitializer
@crossWave = internal global [2 x double] zeroinitializer
@normWave = internal global double 0.0

define internal void @cache_wave(i64 %i) {
  %setting = load i64,ptr @waveMode
  %wave = icmp uge i64 %setting,56
  br i1 %wave,label %prepare,label %end
prepare:
  call void @llvm.memset.p0.i64(ptr @energyWave,i8 0,i64 16,i1 false)
  call void @llvm.memset.p0.i64(ptr @crossWave,i8 0,i64 16,i1 false)
  store i1 true,ptr @caching
  %ignored = call double @wave_frame(i64 %i,i1 false)
  store i1 false,ptr @caching
  br label %end
end:
  ret void
}

; Exact change of waveform half MSE relative to zero modulation.
define internal double @wave_price(ptr %z) {
  %n = load i64,ptr @channels
  %active = icmp ne i64 %n,0
  br i1 %active,label %score,label %none
none:
  ret double 0.0
score:
  %y = alloca [2 x double]
  call void @llvm.memset.p0.i64(ptr %y,i8 0,i64 16,i1 false)
  call void @layer(i64 297,i64 2,i64 3,i64 %n,ptr %z,ptr %y,ptr null,ptr null,i1 false)
  br label %loop
loop:
  %i = phi i64 [0,%score],[%next,%loop]
  %acc = phi double [0.0,%score],[%sum,%loop]
  %g = call double @value(ptr %y,i64 %i)
  %s = call double @value(ptr @energyWave,i64 %i)
  %c = call double @value(ptr @crossWave,i64 %i)
  %half = fmul double %g,0.5
  %a = fmul double %s,%half
  %b = fadd double %c,%a
  %delta = fmul double %b,%g
  %sum = fadd double %acc,%delta
  %next = add i64 %i,1
  %last = icmp eq i64 %next,%n
  br i1 %last,label %end,label %loop
end:
  %scale = load double,ptr @normWave
  %v = fmul double %sum,%scale
  ret double %v
}

; Initialize the joint candidates with both attenuating and amplifying
; gain responses. The same weights are then trained on both channels.
define internal void @seed_wave(i64 %mode) {
entry:
  %enabled = icmp uge i64 %mode,57
  br i1 %enabled,label %loop,label %done
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %lane = udiv i64 %i,18
  %small = icmp eq i64 %lane,2
  %big = icmp eq i64 %lane,0
  %low = select i1 %small,double 0.0625,double 0.125
  %gain = select i1 %big,double 0.25,double %low
  %k = urem i64 %i,9
  %j = sub i64 %k,4
  %x = sitofp i64 %j to double
  %val = fmul double %gain,%x
  %id = add i64 %i,297
  %p = getelementptr double,ptr @theta,i64 %id
  store double %val,ptr %p
  %next = add i64 %i,1
  %last = icmp eq i64 %next,54
  br i1 %last,label %done,label %loop
done:
  ret void
}

define internal double @cross_sample(i64 %mode,i64 %ch,i64 %j,i64 %lane,double %d,i1 %back) {
  %stereo = icmp eq i64 %ch,2
  %interactive = icmp eq i64 %mode,58
  %active = and i1 %stereo,%interactive
  br i1 %active,label %eval,label %skip
skip:
  ret double 0.0
eval:
  %other = xor i64 %j,1
  %x = call double @pcm_value(ptr @decodedWave,i64 %other)
  %sx = fmul double %x,16.0
  %plus = fadd double 4.0,%sx
  %minus = fsub double 4.0,%sx
  %off = mul i64 %lane,9
  %id = add i64 %off,369
  %g = fmul double %d,0.5
  %ng = fneg double %g
  %a = call double @spline(i64 %id,double %plus,double %g,i1 %back)
  %b = call double @spline(i64 %id,double %minus,double %ng,i1 %back)
  %delta = fsub double %a,%b
  %v = fmul double %delta,0.5
  ret double %v
}

; Test only. Exchange native channel order before fitting, keeping all
; sample times, encoder features and frame boundaries unchanged.
define internal void @swap_wave(ptr %base,i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %p = getelementptr i16,ptr %base,i64 %i
  %q = getelementptr i16,ptr %p,i64 1
  %a = load i16,ptr %p
  %b = load i16,ptr %q
  store i16 %b,ptr %p
  store i16 %a,ptr %q
  %next = add i64 %i,2
  %last = icmp eq i64 %next,%n
  br i1 %last,label %end,label %loop
end:
  ret void
}

; For equivariance validation hash every predicted double by channel.
@hashWave = internal global [2 x i64] zeroinitializer
@traceName = private constant [11 x i8] c"TRACE_WAVE\00"
@traceFmt = private constant [11 x i8] c"%llu %llu\0A\00"
define internal void @wave_trace(i64 %mode) {
  %flag = call ptr @getenv(ptr @traceName)
  %enabled = icmp ne ptr %flag,null
  br i1 %enabled,label %dump,label %done
dump:
  %reverse = icmp eq i64 %mode,59
  %ch = load i64,ptr @channels
  %pair = icmp eq i64 %ch,2
  %swap = and i1 %reverse,%pair
  %a = load i64,ptr @hashWave
  %b = load i64,ptr getelementptr (i64,ptr @hashWave,i64 1)
  %l = select i1 %swap,i64 %b,i64 %a
  %r = select i1 %swap,i64 %a,i64 %b
  %printed = call i32 (ptr,...) @printf(ptr @traceFmt,i64 %l,i64 %r)
  br label %done
done:
  ret void
}

; Reject wrong captures even when byte count and channel count match.
; Compare per frame over all samples before any diagnostic permutation.
define internal i1 @aligned_wave(ptr %base,i64 %n,i64 %field) {
entry:
  br label %frame
frame:
  %i = phi i64 [0,%entry],[%next,%advance]
  %ptr = getelementptr i64,ptr @begins,i64 %i
  %ep = getelementptr i64,ptr %ptr,i64 1
  %start = load i64,ptr %ptr
  %end = load i64,ptr %ep
  br label %sample
sample:
  %pos = phi i64 [%start,%frame],[%more,%sample]
  %sum = phi double [0.0,%frame],[%s,%sample]
  %x = call double @pcm_value(ptr %base,i64 %pos)
  %xx = fmul double %x,%x
  %s = fadd double %sum,%xx
  %more = add i64 %pos,1
  %last = icmp eq i64 %more,%end
  br i1 %last,label %check,label %sample
check:
  %len = sub i64 %end,%start
  %nf = uitofp i64 %len to double
  %power = fdiv double %s,%nf
  %rms = call double @llvm.sqrt.f64(double %power)
  %row = getelementptr [58 x double],ptr @rows,i64 %i
  %label = call double @value(ptr %row,i64 %field)
  %diff = fsub double %rms,%label
  %err = call double @llvm.fabs.f64(double %diff)
  %ok = fcmp olt double %err,1.0e-12
  br i1 %ok,label %advance,label %bad
advance:
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %pass,label %frame
bad:
  ret i1 false
pass:
  ret i1 true
}
