; Training laboratory only. One joint vector per native packet.
; Four decoded observables feed seven outputs via 28 learned linear splines.
; Fields 0..3 are ordinal, PCM extent, reconstructed and source RMS.
; Each of the three 18-field records then holds one whole color plane.
@rows = internal global [303 x [58 x double]] zeroinitializer
@weights = internal global [252 x double] zeroinitializer
@grad = internal global [252 x double] zeroinitializer
@saved = internal global [303 x [4 x double]] zeroinitializer
@reset = internal global [303 x i64] zeroinitializer
@anchor = internal global i64 0
@active = internal global [303 x i1] zeroinitializer
@pred = internal global [303 x [7 x double]] zeroinitializer
@partial = internal global [303 x [7 x double]] zeroinitializer
@resetfmt = private constant [5 x i8] c"%lld\00"
@args = private constant [15 x i8] c"%lld %lld %lld\00"
@scalar = private constant [4 x i8] c"%lf\00"
@summary = private constant [35 x i8] c"%lld %lld %.12g %.12g %.12g %.12g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare i32 @getchar()
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
declare double @llvm.sqrt.f64(double)
declare double @llvm.fabs.f64(double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.maxnum.f64(double,double)

define internal double @value(ptr %row,i64 %idx) alwaysinline {
  %p = getelementptr double,ptr %row,i64 %idx
  %v = load double,ptr %p
  ret double %v
}

; Divide by area and the correct power of the native channel range.
@orders = internal constant [15 x double] [double 255.0, double 255.0, double 65025.0, double 65025.0, double 65025.0, double 65025.0, double 65025.0, double 16581375.0, double 16581375.0, double 65025.0, double 65025.0, double 16581375.0, double 16581375.0, double 4228250625.0, double 4228250625.0]
define internal i1 @readrow(ptr %row,i64 %ord) {
entry:
  br label %field
field:
  %k = phi i64 [0,%entry],[%step,%valid]
  %hit = icmp eq i64 %k,4
  br i1 %hit,label %keyread,label %real
keyread:
  %flag = getelementptr i64,ptr @reset,i64 %ord
  %flagged = call i32 (ptr,...) @scanf(ptr @resetfmt,ptr %flag)
  %gotflag = icmp eq i32 %flagged,1
  %key = load i64,ptr %flag
  %binary = icmp ule i64 %key,1
  %checked = and i1 %gotflag,%binary
  br i1 %checked,label %real,label %error
real:
  %ptr = getelementptr double,ptr %row,i64 %k
  %n = call i32 (ptr,...) @scanf(ptr @scalar,ptr %ptr)
  %got = icmp eq i32 %n,1
  br i1 %got,label %check,label %error
check:
  %x = load double,ptr %ptr
  %positive = fcmp oge double %x,0.0
  %bounded = fcmp ole double %x,1.0e+19
  %safe = and i1 %positive,%bounded
  br i1 %safe,label %valid,label %error
valid:
  %step = add i64 %k,1
  %done = icmp eq i64 %step,58
  br i1 %done,label %audio,label %field
audio:
  %ordinal = uitofp i64 %ord to double
  %id = call double @value(ptr %row,i64 0)
  %sync = fcmp oeq double %id,%ordinal
  %samples = call double @value(ptr %row,i64 1)
  %fits = fcmp ole double %samples,8192.0
  %rx = call double @value(ptr %row,i64 2)
  %ry = call double @value(ptr %row,i64 3)
  %rxok = fcmp ole double %rx,1.0
  %ryok = fcmp ole double %ry,1.0
  %inrange = and i1 %rxok,%ryok
  %sound = and i1 %inrange,%fits
  %ready = and i1 %sync,%sound
  %pixels = call double @value(ptr %row,i64 6)
  br i1 %ready,label %plane,label %error
plane:
  %c = phi i64 [0,%audio],[%cn,%advance]
  %delta = mul i64 %c,18
  %start = add i64 %delta,4
  %p = getelementptr double,ptr %row,i64 %start
  %index = call double @value(ptr %p,i64 0)
  %channel = call double @value(ptr %p,i64 1)
  %area = call double @value(ptr %p,i64 2)
  %cd = uitofp i64 %c to double
  %seq = fcmp oeq double %index,%ordinal
  %lane = fcmp oeq double %channel,%cd
  %match = fcmp oeq double %area,%pixels
  %nonempty = fcmp ogt double %area,0.0
  %shape = and i1 %match,%nonempty
  %ordered = and i1 %seq,%lane
  %ok = and i1 %ordered,%shape
  br i1 %ok,label %normalize,label %error
normalize:
  %j = phi i64 [0,%plane],[%jn,%store]
  %offset = add i64 %j,3
  %cell = getelementptr double,ptr %p,i64 %offset
  %raw = load double,ptr %cell
  %unit = call double @value(ptr @orders,i64 %j)
  %scale = fmul double %area,%unit
  %norm = fdiv double %raw,%scale
  %possible = fcmp ole double %norm,1.0
  br i1 %possible,label %store,label %error
store:
  store double %norm,ptr %cell
  %jn = add i64 %j,1
  %last = icmp eq i64 %jn,15
  br i1 %last,label %advance,label %normalize
advance:
  %cn = add i64 %c,1
  %end = icmp eq i64 %cn,3
  br i1 %end,label %success,label %plane
success:
  ret i1 true
error:
  ret i1 false
}

define internal void @accum(ptr %p,double %x) alwaysinline {
  %v = load double,ptr %p
  %r = fadd double %v,%x
  store double %r,ptr %p
  ret void
}

define internal void @kan(ptr %row,ptr %out,ptr %deriv,i1 %back,i64 %ordinal) {
entry:
  %mask = getelementptr i1,ptr @active,i64 %ordinal
  br i1 %back,label %restore,label %record
restore:
  %previous = load i1,ptr %mask
  br label %setup
record:
  %extent = call double @value(ptr %row,i64 1)
  %enabled = fcmp ogt double %extent,0.0
  store i1 %enabled,ptr %mask
  br label %setup
setup:
  %has = phi i1 [%enabled,%record],[%previous,%restore]
  %inputs = select i1 %has,i64 4,i64 3
  %outputs = select i1 %has,i64 7,i64 6
  br label %input
input:
  %i = phi i64 [0,%setup],[%in,%advance]
  %support = getelementptr [4 x double],ptr @saved,i64 %ordinal,i64 %i
  br i1 %back,label %reuse,label %compute
reuse:
  %cached = load double,ptr %support
  br label %evaluate
compute:
  %base = mul i64 %i,18
  %rgb = add i64 %base,7
  %pcm = icmp eq i64 %i,3
  %index = select i1 %pcm,i64 2,i64 %rgb
  %v = call double @value(ptr %row,i64 %index)
  %gain = select i1 %pcm,double 32.0,double 8.0
  %x0 = fmul double %v,%gain
  %clamped = call double @llvm.minnum.f64(double %x0,double 8.0)
  store double %clamped,ptr %support
  br label %evaluate
evaluate:
  %x = phi double [%cached,%reuse],[%clamped,%compute]
  %k0 = fptoui double %x to i64
  %atEnd = icmp eq i64 %k0,8
  %k = select i1 %atEnd,i64 7,i64 %k0
  %kd = uitofp i64 %k to double
  %right = fsub double %x,%kd
  %left = fsub double 1.0,%right
  %group = mul i64 %i,63
  %first = add i64 %group,%k
  br label %output
output:
  %j = phi i64 [0,%evaluate],[%jn,%step]
  %off = mul i64 %j,9
  %opt = load i64,ptr @option
  %smooth = icmp eq i64 %opt,1
  br i1 %smooth,label %curve,label %linear
curve:
  %start = add i64 %group,%off
  %o = getelementptr double,ptr %out,i64 %j
  %p = getelementptr double,ptr %deriv,i64 %j
  call void @quadratic(i64 %start,double %x,ptr %o,ptr %p,i1 %back)
  br label %step
linear:
  %lo = add i64 %first,%off
  %hi = add i64 %lo,1
  br i1 %back,label %vjp,label %forward
forward:
  %l = call double @value(ptr @weights,i64 %lo)
  %h = call double @value(ptr @weights,i64 %hi)
  %a = fmul double %left,%l
  %b = fmul double %right,%h
  %edge = fadd double %a,%b
  %dst = getelementptr double,ptr %out,i64 %j
  call void @accum(ptr %dst,double %edge)
  br label %step
vjp:
  %dy = call double @value(ptr %deriv,i64 %j)
  %da = fmul double %left,%dy
  %db = fmul double %right,%dy
  %pa = getelementptr double,ptr @grad,i64 %lo
  %pb = getelementptr double,ptr @grad,i64 %hi
  %wa = getelementptr double,ptr @hits,i64 %lo
  %wb = getelementptr double,ptr @hits,i64 %hi
  call void @accum(ptr %wa,double %left)
  call void @accum(ptr %wb,double %right)
  call void @accum(ptr %pa,double %da)
  call void @accum(ptr %pb,double %db)
  br label %step
step:
  %jn = add i64 %j,1
  %last = icmp eq i64 %jn,%outputs
  br i1 %last,label %advance,label %output
advance:
  %in = add i64 %i,1
  %done = icmp eq i64 %in,%inputs
  br i1 %done,label %finish,label %input
finish:
  ret void
}

; Exclude the previous frame at the split. No sample outside the
; selected partition may contribute to the gradient or its normalization.
define internal double @pass(i64 %first,i64 %limit,i64 %mode,i1 %train) {
entry:
  call void @llvm.memset.p0.i64(ptr @hits,i8 0,i64 2016,i1 false)
  call void @llvm.memset.p0.i64(ptr @grad,i8 0,i64 2016,i1 false)
  call void @llvm.memset.p0.i64(ptr @partial,i8 0,i64 16968,i1 false)
  call void @llvm.memset.p0.i64(ptr @pred,i8 0,i64 16968,i1 false)
  br label %infer
infer:
  %i = phi i64 [%first,%entry],[%next,%infer]
  %ref = phi i64 [%first,%entry],[%nextref,%infer]
  %sum = phi double [0.0,%entry],[%sum1,%infer]
  %flag = getelementptr i64,ptr @reset,i64 %i
  %key = load i64,ptr %flag
  %fresh = icmp eq i64 %key,1
  %nextref = select i1 %fresh,i64 %i,i64 %ref
  store i64 %ref,ptr @anchor
  %r = getelementptr [58 x double],ptr @rows,i64 %i
  %y = getelementptr [7 x double],ptr @pred,i64 %i
  %d = getelementptr [7 x double],ptr @partial,i64 %i
  call void @kan(ptr %r,ptr %y,ptr %d,i1 false,i64 %i)
  %loss = call double @objective(i64 %mode,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  %sum1 = fadd double %sum,%loss
  %a = call double @value(ptr %r,i64 2)
  %target = call double @value(ptr %r,i64 3)
  %delta = call double @value(ptr %y,i64 6)
  %corrected = fadd double %a,%delta
  %error = fsub double %corrected,%target
  %da = getelementptr double,ptr %d,i64 6
  store double %error,ptr %da
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%limit
  br i1 %done,label %reduce,label %infer
reduce:
  %count = sub i64 %limit,%first
  %n = uitofp i64 %count to double
  %avg = fdiv double %sum1,%n
  br i1 %train,label %back,label %finish
back:
  %b = phi i64 [%first,%reduce],[%inc,%back]
  %input = getelementptr [58 x double],ptr @rows,i64 %b
  %output = getelementptr [7 x double],ptr @pred,i64 %b
  %deriv = getelementptr [7 x double],ptr @partial,i64 %b
  call void @kan(ptr %input,ptr %output,ptr %deriv,i1 true,i64 %b)
  %inc = add i64 %b,1
  %last = icmp eq i64 %inc,%limit
  br i1 %last,label %finish,label %back
finish:
  %policy = load i64,ptr @option
  %regularize = icmp eq i64 %policy,2
  br i1 %regularize,label %smooth,label %plain
smooth:
  %reg = call double @roughness(double %n)
  %penalized = fadd double %avg,%reg
  ret double %penalized
plain:
  ret double %avg
}

define internal i1 @transaction(i64 %variant,double %rate) {
entry:
  %normalize = icmp uge i64 %variant,3
  %backup = alloca [252 x double],align 16
  %prior = alloca [252 x double],align 16
  call void @llvm.memcpy.p0.p0.i64(ptr %backup,ptr @weights,i64 2016,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %prior,ptr @velocity,i64 2016,i1 false)
  br label %step
step:
  %k = phi i64 [0,%entry],[%kn,%write]
  %wp = getelementptr double,ptr @weights,i64 %k
  %w = load double,ptr %wp
  %dw = call double @value(ptr @grad,i64 %k)
  %channel = udiv i64 %k,63
  %scale = call double @value(ptr @steps,i64 %channel)
  %adapted = fmul double %rate,%scale
  %lr = select i1 %normalize,double %adapted,double %rate
  %new = call double @proposal(i64 %variant,i64 %k,double %w,double %dw,double %lr)
  %abs = call double @llvm.fabs.f64(double %new)
  %finite = fcmp olt double %abs,16.0
  br i1 %finite,label %write,label %rollback
write:
  store double %new,ptr %wp
  %kn = add i64 %k,1
  %endk = icmp eq i64 %kn,252
  br i1 %endk,label %accepted,label %step
accepted:
  ret i1 true
rollback:
  call void @llvm.memcpy.p0.p0.i64(ptr @weights,ptr %backup,i64 2016,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @velocity,ptr %prior,i64 2016,i1 false)
  ret i1 false
}
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)

 ; An epoch owns exactly one gradient and observation ledger. Retry
; the same evidence at smaller scales without another learning pass.
define internal i64 @retry_fit(i64 %variant,double %rate) {
entry:
  br label %try
try:
  %attempt = phi i64 [1,%entry],[%next,%retry]
  %lr = phi double [%rate,%entry],[%half,%retry]
  %ok = call i1 @transaction(i64 %variant,double %lr)
  br i1 %ok,label %success,label %retry
retry:
  %half = fmul double %lr,0.5
  %next = add i64 %attempt,1
  %stop = icmp eq i64 %attempt,4
  br i1 %stop,label %exhausted,label %try
success:
  ret i64 %attempt
exhausted:
  ret i64 0
}

define i32 @main() {
entry:
  call void @options()
  %mp = alloca i64
  %np = alloca i64
  %ep = alloca i64
  %header = call i32 (ptr,...) @scanf(ptr @args,ptr %mp,ptr %np,ptr %ep)
  %present = icmp eq i32 %header,3
  br i1 %present,label %config,label %fail
config:
  %mode = load i64,ptr %mp
  %frames = load i64,ptr %np
  %epochs = load i64,ptr %ep
  %known = icmp ule i64 %mode,14
  %nm = sub i64 %frames,6
  %em = sub i64 %epochs,1
  %size = icmp ule i64 %nm,297
  %iter = icmp ult i64 %em,2000
  %valid = and i1 %size,%iter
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
  br i1 %complete,label %initial,label %fail
initial:
  %hold = udiv i64 %frames,3
  %split = sub i64 %frames,%hold
  call void @fit_noise(i64 %split)
  %sizef = uitofp i64 %split to double
  call void @scale_steps(i64 %split)
  %variant = load i64,ptr @option
  %rate = fdiv double 0.125,%sizef
  %start = call double @pass(i64 0,i64 %split,i64 %mode,i1 false)
  %test = call double @pass(i64 %split,i64 %frames,i64 %mode,i1 false)
  br label %epoch
epoch:
  %e = phi i64 [0,%initial],[%en,%advance]
  %cost = call double @pass(i64 0,i64 %split,i64 %mode,i1 true)
  %tries = call i64 @retry_fit(i64 %variant,double %rate)
  %taken = icmp ne i64 %tries,0
  br i1 %taken,label %advance,label %fail
advance:
  %en = add i64 %e,1
  %finished = icmp eq i64 %en,%epochs
  br i1 %finished,label %report,label %epoch
report:
  ; Exclude the optimizer penalty from comparisons of actual data loss.
  %method = load i64,ptr @option
  %regularized = icmp eq i64 %method,2
  %plain = select i1 %regularized,i64 0,i64 %method
  store i64 %plain,ptr @option
  %train = call double @pass(i64 0,i64 %split,i64 %mode,i1 false)
  %held = call double @pass(i64 %split,i64 %frames,i64 %mode,i1 false)
  %printed = call i32 (ptr,...) @printf(ptr @summary,i64 %split,i64 %hold,double %start,double %train,double %test,double %held)
  ret i32 0
fail:
  ret i32 1
}
