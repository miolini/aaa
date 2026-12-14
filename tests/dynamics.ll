; Causal coding study. The two endpoints never share learned state.
%History = type { [10 x i16], [10 x i16], [10 x [20 x [9 x double]]], [17 x double], [10 x [17 x double]], [10 x double], double, [17 x double], [10 x double], i64 }
@variant = internal constant i32 0
@sender = internal global %History zeroinitializer
@receiver = internal global %History zeroinitializer
@checkpoint = internal global [4096 x float] zeroinitializer, align 16
@binary = private constant [3 x i8] c"rb\00"
@fileenv = private constant [12 x i8] c"AAA_WEIGHTS\00"
@report = private constant [31 x i8] c"%lld %lld %lld %lld %lld %lld\0A\00"
declare ptr @fopen(ptr,ptr)
declare i32 @fclose(ptr)
declare i32 @fgetc(ptr)
declare i32 @dprintf(i32,ptr,...)
declare void @rc_enc_init(ptr,ptr,i64)
declare void @rc_dec_init(ptr,ptr,i64)
declare i64 @rc_enc_finish(ptr)
declare void @aaa10_rc_encode_scale(ptr,ptr,ptr,i64,i64,i64,i64)
declare void @aaa10_rc_decode_scale(ptr,ptr,ptr,i64,i64,i64,i64)
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
declare double @llvm.round.f64(double)
declare double @llvm.fabs.f64(double)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)

define private i1 @load_weights() {
  %name = call ptr @getenv(ptr @fileenv)
  %set = icmp ne ptr %name,null
  br i1 %set,label %open,label %bad
open:
  %fp = call ptr @fopen(ptr %name,ptr @binary)
  %exists = icmp ne ptr %fp,null
  br i1 %exists,label %read,label %bad
read:
  %n = call i64 @fread(ptr @checkpoint,i64 1,i64 16384,ptr %fp)
  %next = call i32 @fgetc(ptr %fp)
  %end = call i32 @feof(ptr %fp)
  %rc = call i32 @fclose(ptr %fp)
  %full = icmp eq i64 %n,16384
  %closed = icmp eq i32 %rc,0
  %exact = icmp ne i32 %end,0
  %a = and i1 %closed,%exact
  %ok = and i1 %full,%a
  ret i1 %ok
bad:
  ret i1 false
}

; Bin the signed difference of the last two transmitted values.
; The center is fixed at zero so a static lane supplies no trend.
define private double @velocity(ptr %state,double %diff,double %step) {
  %shift = fadd double %diff,8.0
  %low = call double @llvm.maxnum.f64(double %shift,double 0.0)
  %pos = call double @llvm.minnum.f64(double %low,double 16.0)
  %idx = fptoui double %pos to i64
  %slot = getelementptr %History,ptr %state,i32 0,i32 3,i64 %idx
  %v = load double,ptr %slot
  %center = icmp eq i64 %idx,8
  %gain = fmul double %step,16.0
  %proposal = fadd double %v,%gain
  %next = select i1 %center,double 0.0,double %proposal
  store double %next,ptr %slot
  ret double %v
}

; One signed spline per input and output pair. The second pass
; applies the gradient after the predicted integer has been used.
define private double @estimate(ptr %state,i64 %lane,double %step,i16 %prefix) {
entry:
  %last = getelementptr i16,ptr %state,i64 %lane
  %v = load i16,ptr %last
  %recent = sitofp i16 %v to double
  %second = getelementptr i16,ptr %last,i64 10
  %lag = load i16,ptr %second
  %l2 = sitofp i16 %lag to double
  %diff = fsub double %l2,%recent
  %bias = fmul double %diff,0.25
  %mode = load i32,ptr @variant
  %offsets = icmp uge i32 %mode,4
  %mu = getelementptr %History,ptr %state,i32 0,i32 5,i64 %lane
  %level = load double,ptr %mu
  %deviation = fsub double %level,%recent
  %shifted = fmul double %deviation,0.25
  %gated = icmp uge i32 %mode,5
  %gate = getelementptr %History,ptr %state,i32 0,i32 6
  %confidence = load double,ptr %gate
  %scaled = fadd double %confidence,1.0
  %weighted = fmul double %scaled,%shifted
  %shifted0 = select i1 %gated,double %weighted,double %shifted
  %adjust = select i1 %offsets,double %shifted0,double 0.0
  %plain = fadd double %recent,%bias
  %skip = fadd double %plain,%adjust
  %trend = icmp uge i32 %mode,1
  br i1 %trend,label %adapt,label %begin
adapt:
  %effect = call double @velocity(ptr %state,double %diff,double %step)
  br label %begin
begin:
  %delta = phi double [0.0,%entry],[%effect,%adapt]
  %drift = fadd double %skip,%delta
  %autoregressive = icmp uge i32 %mode,2
  %known = icmp ne i64 %lane,0
  %condition = and i1 %autoregressive,%known
  br i1 %condition,label %conditional,label %ready
conditional:
  ; Only preceding residuals are available at both endpoints.
  %symbol = sext i16 %prefix to i64
  %shift = add i64 %symbol,8
  %below = icmp slt i64 %shift,0
  %clipped = select i1 %below,i64 0,i64 %shift
  %above = icmp sgt i64 %clipped,16
  %node = select i1 %above,i64 16,i64 %clipped
  %p = getelementptr %History,ptr %state,i32 0,i32 4,i64 %lane,i64 %node
  %conditionalMean = load double,ptr %p
  %move = fmul double %step,16.0
  %trained = fadd double %conditionalMean,%move
  store double %trained,ptr %p
  br label %ready
ready:
  %correction = phi double [0.0,%begin],[%conditionalMean,%conditional]
  %origin = fadd double %drift,%correction
  br label %loop
loop:
  %i = phi i64 [0,%ready],[%next,%loop]
  %sum = phi double [%origin,%ready],[%acc,%loop]
  %at = getelementptr i16,ptr %state,i64 %i
  %raw = load i16,ptr %at
  %x = sitofp i16 %raw to double
  %u = fmul double %x,0.0625
  %center = fadd double %u,4.0
  %lo = call double @llvm.maxnum.f64(double %center,double 0.0)
  %z = call double @llvm.minnum.f64(double %lo,double 8.0)
  %index = fptoui double %z to i64
  %end = icmp eq i64 %index,8
  %k = select i1 %end,i64 7,i64 %index
  %kf = uitofp i64 %k to double
  %r = fsub double %z,%kf
  %l = fsub double 1.0,%r
  %a = getelementptr %History,ptr %state,i32 0,i32 2,i64 %lane,i64 %i,i64 %k
  %b = getelementptr double,ptr %a,i64 1
  %y0 = load double,ptr %a
  %y1 = load double,ptr %b
  %left = fmul double %y0,%l
  %right = fmul double %y1,%r
  %edge = fadd double %left,%right
  %acc = fadd double %sum,%edge
  %d0 = fmul double %step,%l
  %d1 = fmul double %step,%r
  %n0 = fadd double %y0,%d0
  %n1 = fadd double %y1,%d1
  store double %n0,ptr %a
  store double %n1,ptr %b
  %next = add i64 %i,1
  %more = icmp ult i64 %next,20
  br i1 %more,label %loop,label %done
done:
  ret double %acc
}

; Keep the delayed spline basis, level and trainable knots on the
; decoder's f32 storage grid. Arithmetic between storage points is f64.
define private double @level_store(double %x) {
  %mode = load i32,ptr @variant
  %narrow = icmp uge i32 %mode,11
  %v = fptrunc double %x to float
  %back = fpext float %v to double
  %r = select i1 %narrow,double %back,double %x
  ret double %r
}

define private double @project_slope(double %x,double %y,double %z) {
  %lower = call double @llvm.maxnum.f64(double %x,double %z)
  %upper = call double @llvm.minnum.f64(double %x,double %z)
  ; Leave room for rounding at the storage boundary.
  %mode = load i32,ptr @variant
  %f32 = icmp uge i32 %mode,11
  %margin = select i1 %f32,double 0.24999237060546875,double 0.25
  %a = fsub double %lower,%margin
  %b = fadd double %upper,%margin
  %l = call double @llvm.maxnum.f64(double %a,double %y)
  %r = call double @llvm.minnum.f64(double %b,double %l)
  ret double %r
}

; A shared piecewise linear KAN edge from the decoded innovation to
; the next recurrent level. Train the preceding basis on delayed error.
define private double @transition(ptr %state,double %x,double %step) {
  %shift = fadd double %x,8.0
  %lo = call double @llvm.maxnum.f64(double %shift,double 0.0)
  %z = call double @llvm.minnum.f64(double %lo,double 16.0)
  %index = fptoui double %z to i64
  %end = icmp eq i64 %index,16
  %k = select i1 %end,i64 15,i64 %index
  %kf = uitofp i64 %k to double
  %r = fsub double %z,%kf
  %l = fsub double 1.0,%r
  %a = getelementptr %History,ptr %state,i32 0,i32 7,i64 %k
  %b = getelementptr double,ptr %a,i64 1
  %y0 = load double,ptr %a
  %y1 = load double,ptr %b
  %left = fmul double %y0,%l
  %right = fmul double %y1,%r
  %edge = fadd double %left,%right
  %d0 = fmul double %step,%l
  %d1 = fmul double %step,%r
  %n0 = fadd double %y0,%d0
  %n1 = fadd double %y1,%d1
  ; Enforce slope limits by projecting each changed knot into the
  ; intersection allowed by its neighbours. Endpoints have one neighbour.
  %mode = load i32,ptr @variant
  %project = icmp uge i32 %mode,10
  %first = icmp eq i64 %k,0
  %last = icmp eq i64 %k,15
  %left0 = getelementptr double,ptr %a,i64 -1
  %right0 = getelementptr double,ptr %b,i64 1
  %leftp = select i1 %first,ptr %b,ptr %left0
  %rightp = select i1 %last,ptr %a,ptr %right0
  %lv = load double,ptr %leftp
  %rv = load double,ptr %rightp
  %b0 = call double @project_slope(double %lv,double %n0,double %y1)
  %nearest = select i1 %last,double %b0,double %rv
  %b1 = call double @project_slope(double %b0,double %n1,double %nearest)
  %p0 = select i1 %project,double %b0,double %n0
  %p1 = select i1 %project,double %b1,double %n1
  %q0 = call double @level_store(double %p0)
  %q1 = call double @level_store(double %p1)
  store double %q0,ptr %a
  store double %q1,ptr %b
  ret double %edge
}

define private void @transform(ptr %state,ptr %q,i1 %reset,i1 %decode) {
entry:
  %now = alloca [10 x i16]
  %older = getelementptr i16,ptr %state,i64 10
  br i1 %reset,label %start,label %loop
start:
  call void @llvm.memset.p0.i64(ptr %state,i8 0,i64 16248,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %older,ptr %q,i64 20,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %state,ptr %q,i64 20,i1 false)
  %anchor = load <10 x i16>,ptr %q,align 2
  %initial = sitofp <10 x i16> %anchor to <10 x double>
  %means = getelementptr %History,ptr %state,i32 0,i32 5
  store <10 x double> %initial,ptr %means,align 8
  ret void
loop:
  %previous = phi i16 [0,%entry],[%residual,%fixed]
  %j = phi i64 [0,%entry],[%next,%fixed]
  %p = getelementptr i16,ptr %q,i64 %j
  %input = load i16,ptr %p,align 2
  %pred = call double @estimate(ptr %state,i64 %j,double 0.0,i16 %previous)
  %round = call double @llvm.round.f64(double %pred)
  %wide = fptosi double %round to i64
  %guess = trunc i64 %wide to i16
  %restored = add i16 %input,%guess
  %wire = sub i16 %input,%guess
  %residual = select i1 %decode,i16 %input,i16 %wire
  %truth = select i1 %decode,i16 %restored,i16 %input
  %output = select i1 %decode,i16 %restored,i16 %wire
  store i16 %output,ptr %p,align 2
  %np = getelementptr i16,ptr %now,i64 %j
  store i16 %truth,ptr %np
  %target = sitofp i16 %truth to double
  %error = fsub double %target,%pred
  %lo = call double @llvm.maxnum.f64(double %error,double -8.0)
  %g = call double @llvm.minnum.f64(double %lo,double 8.0)
  ; Reduce the effect of large surprises on the shared slopes.
  %mode = load i32,ptr @variant
  %robust = icmp uge i32 %mode,3
  %size = call double @llvm.fabs.f64(double %error)
  %relative = fmul double %size,0.25
  %norm = fadd double 0.5,%relative
  %bounded = fdiv double %error,%norm
  %gradient = select i1 %robust,double %bounded,double %g
  %step = fmul double %gradient,0.00390625
  call double @estimate(ptr %state,i64 %j,double %step,i16 %previous)
  %mp = getelementptr %History,ptr %state,i32 0,i32 5,i64 %j
  %last = load double,ptr %mp
  %difference = fsub double %target,%last
  %halfmove = fmul double %difference,0.5
  %cell = icmp uge i32 %mode,9
  br i1 %cell,label %recurrent,label %fixed
recurrent:
  %history = getelementptr %History,ptr %state,i32 0,i32 8,i64 %j
  %old = load double,ptr %history
  %prior = getelementptr %History,ptr %state,i32 0,i32 9
  %valid = load i64,ptr %prior
  %ready = icmp ne i64 %valid,0
  %magnitude = call double @llvm.fabs.f64(double %difference)
  %rho = fadd double %magnitude,1.0
  %direction = fdiv double %difference,%rho
  %rate = fmul double %direction,0.0625
  %eta = select i1 %ready,double %rate,double 0.0
  call double @transition(ptr %state,double %old,double %eta)
  %basis = call double @level_store(double %difference)
  store double %basis,ptr %history
  %edge = call double @transition(ptr %state,double %basis,double 0.0)
  %adapt = fadd double %halfmove,%edge
  br label %fixed
fixed:
  %move = phi double [%halfmove,%loop],[%adapt,%recurrent]
  %updated = fadd double %last,%move
  %level = call double @level_store(double %updated)
  store double %level,ptr %mp
  ; Predictive advantage over the recent decoded value, normalized to
  ; a bounded confidence. Update only after restoration of the symbol.
  %lp = getelementptr i16,ptr %state,i64 %j
  %lv = load i16,ptr %lp
  %recent = sitofp i16 %lv to double
  %d = fsub double %target,%recent
  %short = call double @llvm.fabs.f64(double %d)
  %long = call double @llvm.fabs.f64(double %difference)
  %loss = fadd double %short,%long
  %safe = fadd double %loss,0.125
  %adv = fsub double %short,%long
  %ratio = fdiv double %adv,%safe
  %gate = getelementptr %History,ptr %state,i32 0,i32 6
  %conf = load double,ptr %gate
  %change = fsub double %ratio,%conf
  %decay = fmul double %change,0.5
  %adapted = fadd double %conf,%decay
  %stored = call double @level_store(double %adapted)
  store double %stored,ptr %gate
  %next = add i64 %j,1
  %more = icmp ult i64 %next,10
  br i1 %more,label %loop,label %done
done:
  %flag = getelementptr %History,ptr %state,i32 0,i32 9
  store i64 1,ptr %flag
  call void @llvm.memcpy.p0.p0.i64(ptr %older,ptr %state,i64 20,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %state,ptr %now,i64 20,i1 false)
  ret void
}

; Round trip a complete vector through the native neural range coder
; with an independent flush. A negative count indicates a failed decode.
define private i64 @roundtrip_bytes(ptr %q,i64 %inter,i1 %candidate) {
entry:
  %mode = load i32,ptr @variant
  %study = icmp uge i32 %mode,6
  %use = and i1 %candidate,%study
  %key = icmp eq i64 %inter,0
  %reset = and i1 %use,%key
  br i1 %reset,label %clear,label %start
clear:
  call void @llvm.memset.p0.i64(ptr @scale_out,i8 0,i64 4080,i1 false)
  call void @llvm.memset.p0.i64(ptr @scale_in,i8 0,i64 4080,i1 false)
  br label %start
start:
  %active = xor i1 %key,true
  %adapt = and i1 %use,%active
  %enc = select i1 %adapt,ptr @scale_out,ptr null
  %dec = select i1 %adapt,ptr @scale_in,ptr null
  store ptr %enc,ptr @active_scale
  %stream = alloca [1024 x i8],align 16
  %rc = alloca [128 x i8],align 16
  %dc = alloca [128 x i8],align 16
  %back = alloca [10 x i16],align 16
  call void @rc_enc_init(ptr %rc,ptr %stream,i64 1024)
  call void @aaa10_rc_encode_scale(ptr %rc,ptr %q,ptr @checkpoint,i64 1,i64 1,i64 10,i64 %inter)
  %n = call i64 @rc_enc_finish(ptr %rc)
  %positive = icmp sge i64 %n,5
  %fits = icmp ule i64 %n,1024
  %ok = and i1 %positive,%fits
  br i1 %ok,label %check,label %bad
check:
  store ptr %dec,ptr @active_scale
  call void @rc_dec_init(ptr %dc,ptr %stream,i64 %n)
  call void @aaa10_rc_decode_scale(ptr %dc,ptr %back,ptr @checkpoint,i64 1,i64 1,i64 10,i64 %inter)
  store ptr null,ptr @active_scale
  br i1 %adapt,label %learn,label %compare
learn:
  call void @observe_scales(ptr @scale_out,ptr %q)
  call void @observe_scales(ptr @scale_in,ptr %back)
  %models = call i32 @memcmp(ptr @scale_out,ptr @scale_in,i64 4080)
  %identical = icmp eq i32 %models,0
  br i1 %identical,label %compare,label %bad
compare:
  %cmp = call i32 @memcmp(ptr %q,ptr %back,i64 20)
  %same = icmp eq i32 %cmp,0
  call void @llvm.memcpy.p0.p0.i64(ptr %q,ptr %back,i64 20,i1 false)
  %out = select i1 %same,i64 %n,i64 -1
  ret i64 %out
bad:
  ret i64 -1
}

define private i64 @magnitude(ptr %vec) {
  %v = load <10 x i16>,ptr %vec,align 2
  %full = sext <10 x i16> %v to <10 x i64>
  %minus = sub <10 x i64> zeroinitializer,%full
  %negative = icmp slt <10 x i64> %full,zeroinitializer
  %abs = select <10 x i1> %negative,<10 x i64> %minus,<10 x i64> %full
  %sum = call i64 @llvm.vector.reduce.add.v10i64(<10 x i64> %abs)
  ret i64 %sum
}
declare i64 @llvm.vector.reduce.add.v10i64(<10 x i64>)

; Check every unit segment, including the two endpoint segments.
define private i1 @contractive(ptr %state) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%ok]
  %a = getelementptr %History,ptr %state,i32 0,i32 7,i64 %i
  %b = getelementptr double,ptr %a,i64 1
  %x = load double,ptr %a
  %y = load double,ptr %b
  %slope = fsub double %y,%x
  %size = call double @llvm.fabs.f64(double %slope)
  %bounded = fcmp ole double %size,0.250000000001
  br i1 %bounded,label %ok,label %bad
ok:
  %next = add i64 %i,1
  %end = icmp eq i64 %next,16
  br i1 %end,label %done,label %loop
done:
  ret i1 true
bad:
  ret i1 false
}
define private i1 @stress_edge() {
entry:
  %mode = load i32,ptr @variant
  %enabled = icmp uge i32 %mode,10
  br i1 %enabled,label %begin,label %pass
begin:
  %tmp = alloca %History
  store %History zeroinitializer,ptr %tmp
  %p = getelementptr %History,ptr %tmp,i32 0,i32 7,i64 0
  store double 1.0,ptr %p
  %unsafe = call i1 @contractive(ptr %tmp)
  store double 0.0,ptr %p
  br i1 %unsafe,label %fail,label %stress
stress:
  %k = phi i64 [0,%begin],[%next,%advance]
  %kf = uitofp i64 %k to double
  %x = fsub double %kf,9.0
  %bit = trunc i64 %k to i1
  %step = select i1 %bit,double -100.0,double 100.0
  call double @transition(ptr %tmp,double %x,double %step)
  %ok = call i1 @contractive(ptr %tmp)
  br i1 %ok,label %advance,label %fail
advance:
  %next = add i64 %k,1
  %done = icmp eq i64 %next,19
  br i1 %done,label %pass,label %stress
pass:
  ret i1 true
fail:
  ret i1 false
}

; Copy stored values through a decoder sized register and reject
; dependence on excess precision, including the confidence feedback.
define private i1 @check_storage(ptr %state) {
entry:
  %mode = load i32,ptr @variant
  %skip = icmp ult i32 %mode,11
  %begin = getelementptr %History,ptr %state,i32 0,i32 5
  br i1 %skip,label %pass,label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%ok]
  %p = getelementptr double,ptr %begin,i64 %i
  %x = load double,ptr %p
  %v = fptrunc double %x to float
  %wide = fpext float %v to double
  %same = fcmp oeq double %wide,%x
  br i1 %same,label %ok,label %fail
ok:
  %next = add i64 %i,1
  %end = icmp eq i64 %next,38
  br i1 %end,label %pass,label %loop
pass:
  ret i1 true
fail:
  ret i1 false
}
define private i1 @study(ptr %q,i64 %key,i64 %frame) {
entry:
  %first = icmp eq i64 %frame,0
  br i1 %first,label %init,label %run
init:
  %loaded = call i1 @load_weights()
  %tested = call i1 @test_floor()
  %verified = call i1 @stress_edge()
  %valid = and i1 %verified,%tested
  %ready = and i1 %loaded,%valid
  br i1 %ready,label %run,label %bad
run:
  %base = alloca [10 x i16],align 16
  %test = alloca [10 x i16],align 16
  %reset = icmp ne i64 %key,0
  %inter = xor i64 %key,1
  call void @llvm.memcpy.p0.p0.i64(ptr %base,ptr %q,i64 20,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %test,ptr %q,i64 20,i1 false)
  call void @aaa_joint_kan(ptr %base,ptr @prior,ptr @dest,i64 %key,i64 0)
  call void @transform(ptr @sender,ptr %test,i1 %reset,i1 false)
  %x = call i64 @magnitude(ptr %base)
  %y = call i64 @magnitude(ptr %test)
  %a = call i64 @roundtrip_bytes(ptr %base,i64 %inter,i1 false)
  %b = call i64 @roundtrip_bytes(ptr %test,i64 %inter,i1 true)
  %pair = or i64 %a,%b
  %both = icmp sgt i64 %pair,0
  br i1 %both,label %verify,label %bad
verify:
  call void @transform(ptr @receiver,ptr %test,i1 %reset,i1 true)
  %codes = call i32 @memcmp(ptr %test,ptr %q,i64 20)
  %states = call i32 @memcmp(ptr @sender,ptr @receiver,i64 16248)
  %diff = or i32 %codes,%states
  %intact = icmp eq i32 %diff,0
  %widths = call i1 @check_widths(i64 %frame)
  %runmode = load i32,ptr @variant
  %off = icmp ult i32 %runmode,10
  %bounded = call i1 @contractive(ptr @receiver)
  %safe = or i1 %off,%bounded
  %match = and i1 %intact,%widths
  %grid = call i1 @check_storage(ptr @receiver)
  %confirmed = and i1 %safe,%match
  %ok = and i1 %grid,%confirmed
  br i1 %ok,label %emit,label %bad
emit:
  %n = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @report,i64 %frame,i64 %key,i64 %a,i64 %b,i64 %x,i64 %y)
  %sent = icmp sgt i32 %n,0
  ret i1 %sent
bad:
  ret i1 false
}
