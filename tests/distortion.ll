; Batch fit a common error model from the ten joint coordinates and their inverse errors. A zero
; training weight excludes the row from every gradient and mean.
@table = internal global [4096 x [22 x double]] zeroinitializer
@knots = internal global [200 x double] zeroinitializer
@grad = internal global [200 x double] zeroinitializer
@header = private constant [8 x i8] c"%lf %lf\00"
@scalar = private constant [4 x i8] c"%lf\00"
@trace = private constant [21 x i8] c"%lld %.9g %.9g %.9g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.fabs.f64(double)

@linear_mass = internal global i1 false
declare double @llvm.sqrt.f64(double)
@hessian = private global [200 x double] zeroinitializer
@curveline = private constant [12 x i8] c"%lld %.17g\0A\00"

; For half squared error a linear spline coefficient has curvature
; equal to the weighted mean square of its interpolation basis.
define private void @observe(i64 %index,double %basis,double %mass) {
  %addr = getelementptr double,ptr @hessian,i64 %index
  %old = load double,ptr %addr
  %square = fmul double %basis,%basis
  %linear = load i1,ptr @linear_mass
  %obs = select i1 %linear,double %basis,double %square
  %amount = fmul double %mass,%obs
  %next = fadd double %old,%amount
  store double %next,ptr %addr
  ret void
}

@compensation = private global [200 x double] zeroinitializer
; Keep the rounding residue for each of the two sparse deposits.
define private void @residue(i64 %slot,double %a,double %b,double %rounded) {
  %abs1 = call double @llvm.fabs.f64(double %a)
  %abs2 = call double @llvm.fabs.f64(double %b)
  %order = fcmp oge double %abs1,%abs2
  %big = select i1 %order,double %a,double %b
  %small = select i1 %order,double %b,double %a
  %diff = fsub double %big,%rounded
  %tail = fadd double %diff,%small
  %p = getelementptr double,ptr @compensation,i64 %slot
  %old = load double,ptr %p
  %new = fadd double %old,%tail
  store double %new,ptr %p
  ret void
}

define private double @edges(ptr %row,double %err) {
  %y = call double @evaluate(ptr %row,double %err,double 0.0,i1 false)
  ret double %y
}

; Per example gradient energy, independent of interpolation counts.
@energy = internal global [200 x double] zeroinitializer
@measure_energy = internal global i1 false
define private void @accumulate_energy(i64 %slot,double %contribution) {
  %p = getelementptr double,ptr @energy,i64 %slot
  %old = load double,ptr %p
  %sq = fmul double %contribution,%contribution
  %sum = fadd double %old,%sq
  store double %sum,ptr %p
  ret void
}

define private double @evaluate(ptr %row,double %err,double %mass,i1 %comp) {
entry:
  br label %loop
loop:
  %j = phi i64 [0,%entry],[%next,%deposit]
  %prev = phi double [0.0,%entry],[%sum,%deposit]
  %p = getelementptr double,ptr %row,i64 %j
  %v = load double,ptr %p
  %abs = call double @llvm.fabs.f64(double %v)
  %den = fadd double %abs,0.015625
  %u = fdiv double %abs,%den
  %x = fmul double %u,8.0
  %k = fptoui double %x to i64
  %base = mul i64 %j,10
  %idx = add i64 %base,%k
  %start = uitofp i64 %k to double
  %r = fsub double %x,%start
  %l = fsub double 1.0,%r
  %right = add i64 %idx,1
  call void @observe(i64 %idx,double %l,double %mass)
  call void @observe(i64 %right,double %r,double %mass)
  %a = getelementptr double,ptr @knots,i64 %idx
  %b = getelementptr double,ptr %a,i64 1
  %lo = load double,ptr %a
  %hi = load double,ptr %b
  %w0 = fmul double %lo,%l
  %w1 = fmul double %hi,%r
  %edge = fadd double %w0,%w1
  %sum = fadd double %prev,%edge
  %g0 = getelementptr double,ptr @grad,i64 %idx
  %g1 = getelementptr double,ptr %g0,i64 1
  %old0 = load double,ptr %g0
  %old1 = load double,ptr %g1
  %d0 = fmul double %l,%err
  %d1 = fmul double %r,%err
  %new0 = fadd double %old0,%d0
  %new1 = fadd double %old1,%d1
  %enabled = load i1,ptr @measure_energy
  br i1 %enabled,label %collect,label %checkcomp
collect:
  call void @accumulate_energy(i64 %idx,double %d0)
  call void @accumulate_energy(i64 %right,double %d1)
  br label %checkcomp
checkcomp:
  br i1 %comp,label %correct,label %deposit
correct:
  call void @residue(i64 %idx,double %old0,double %d0,double %new0)
  call void @residue(i64 %right,double %old1,double %d1,double %new1)
  br label %deposit
deposit:
  store double %new0,ptr %g0
  store double %new1,ptr %g1
  %next = add i64 %j,1
  %more = icmp ult i64 %next,20
  br i1 %more,label %loop,label %done
done:
  ret double %sum
}

@best_knots = private global [200 x double] zeroinitializer
@lossflag = private constant [7 x i8] c"--loss\00"
@lossline = private constant [17 x i8] c"%lld %.17g %.9g\0A\00"
@curvatureflag = private constant [12 x i8] c"--curvature\00"
@visitsflag = private constant [9 x i8] c"--visits\00"
@clipflag = private constant [7 x i8] c"--clip\00"
@accurateflag = private constant [11 x i8] c"--accurate\00"
@trustflag = private constant [8 x i8] c"--trust\00"
@slopeflag = private constant [8 x i8] c"--slope\00"
@adamflag = private constant [7 x i8] c"--adam\00"
@riskflag = private constant [7 x i8] c"--risk\00"
@confidenceflag = private constant [13 x i8] c"--confidence\00"
@mode = private constant [11 x i8] c"--validate\00"
@curve = private constant [17 x i8] c"%lld %.12g %lld\0A\00"
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
declare i32 @dprintf(i32,ptr,...)
declare i32 @strcmp(ptr,ptr)

; Preserve each edge mean and cap every segment in normalized knot units.
define private double @limit_edge(i64 %edge) {
entry:
  %start = mul i64 %edge,10
  %base = getelementptr double,ptr @knots,i64 %start
  %origin = load double,ptr %base
  br label %scan
scan:
  %i = phi i64 [1,%entry],[%inc,%scan]
  %prior = phi double [%origin,%entry],[%w,%scan]
  %sum = phi double [%origin,%entry],[%add,%scan]
  %high = phi double [0.0,%entry],[%top,%scan]
  %p = getelementptr double,ptr %base,i64 %i
  %w = load double,ptr %p
  %add = fadd double %sum,%w
  %diff = fsub double %w,%prior
  %abs = call double @llvm.fabs.f64(double %diff)
  %higher = fcmp ogt double %abs,%high
  %top = select i1 %higher,double %abs,double %high
  %inc = add i64 %i,1
  %again = icmp ult i64 %inc,9
  br i1 %again,label %scan,label %check
check:
  %over = fcmp ogt double %top,1.0
  br i1 %over,label %prepare,label %done
prepare:
  %scratch = alloca [9 x double]
  br label %knot
knot:
  %k = phi i64 [0,%prepare],[%kn,%save]
  %acc = phi double [0.0,%prepare],[%accn,%save]
  br label %envelope
envelope:
  %s = phi i64 [0,%knot],[%sn,%envelope]
  %highenv = phi double [-1.0e+100,%knot],[%upper,%envelope]
  %lowenv = phi double [1.0e+100,%knot],[%lower,%envelope]
  %address = getelementptr double,ptr %base,i64 %s
  %value = load double,ptr %address
  %gap = sub i64 %k,%s
  %signed = sitofp i64 %gap to double
  %distance = call double @llvm.fabs.f64(double %signed)
  %above = fadd double %value,%distance
  %below = fsub double %value,%distance
  %greater = fcmp ogt double %below,%highenv
  %less = fcmp olt double %above,%lowenv
  %upper = select i1 %greater,double %below,double %highenv
  %lower = select i1 %less,double %above,double %lowenv
  %sn = add i64 %s,1
  %nexts = icmp ult i64 %sn,9
  br i1 %nexts,label %envelope,label %save
save:
  %both = fadd double %upper,%lower
  %projected = fmul double %both,0.5
  %ptr = getelementptr double,ptr %scratch,i64 %k
  store double %projected,ptr %ptr
  %accn = fadd double %acc,%projected
  %kn = add i64 %k,1
  %nextk = icmp ult i64 %kn,9
  br i1 %nextk,label %knot,label %restore
restore:
  %shift = fsub double %add,%accn
  %adjustment = fdiv double %shift,9.0
  br label %rescale
rescale:
  %j = phi i64 [0,%restore],[%next,%rescale]
  %q = getelementptr double,ptr %base,i64 %j
  %tmp = getelementptr double,ptr %scratch,i64 %j
  %old = load double,ptr %tmp
  %new = fadd double %old,%adjustment
  store double %new,ptr %q
  %next = add i64 %j,1
  %more = icmp ult i64 %next,9
  br i1 %more,label %rescale,label %done
done:
  ret double %top
}

@slopeline = private constant [23 x i8] c"%lld %lld %.12g %.12g\0A\00"
; Two moving averages and their accumulated observation masses per knot.
; The mass recurrence avoids subtracting powers close to one.
@moments = internal global [200 x [4 x double]] zeroinitializer
define private double @adam_step(i64 %slot,double %g) {
entry:
  %mp = getelementptr [4 x double],ptr @moments,i64 %slot
  %vp = getelementptr double,ptr %mp,i64 1
  %ap = getelementptr double,ptr %mp,i64 2
  %bp = getelementptr double,ptr %mp,i64 3
  ; Preserve valid neighbors. Reject an incoming value too large to
  ; square safely and use fresh masses on the next valid observation.
  %size = call double @llvm.fabs.f64(double %g)
  %safe = fcmp ole double %size,1.0e+100
  br i1 %safe,label %inspect,label %skip
skip:
  store [4 x double] zeroinitializer,ptr %mp
  ret double 0.0
inspect:
  %rawm = load double,ptr %mp
  %rawv = load double,ptr %vp
  %rawa = load double,ptr %ap
  %rawb = load double,ptr %bp
  %abs = call double @llvm.fabs.f64(double %rawm)
  %validm = fcmp ole double %abs,1.0e+100
  %nonnegative = fcmp oge double %rawv,0.0
  %bounded = fcmp ole double %rawv,1.0e+200
  %validv = and i1 %nonnegative,%bounded
  %alo = fcmp oge double %rawa,0.1
  %ahi = fcmp ole double %rawa,1.0
  %blo = fcmp oge double %rawb,0.001
  %bhi = fcmp ole double %rawb,1.0
  %valida = and i1 %alo,%ahi
  %validb = and i1 %blo,%bhi
  %mov = and i1 %validm,%validv
  %ages = and i1 %valida,%validb
  %keep = and i1 %mov,%ages
  %m = select i1 %keep,double %rawm,double 0.0
  %v = select i1 %keep,double %rawv,double 0.0
  %a = select i1 %keep,double %rawa,double 0.0
  %b = select i1 %keep,double %rawb,double 0.0
  %oldm = fmul double %m,0.9
  %newm = fmul double %g,0.1
  %mn = fadd double %oldm,%newm
  %g2 = fmul double %g,%g
  %oldv = fmul double %v,0.999
  %newv = fmul double %g2,0.001
  %vn = fadd double %oldv,%newv
  %olda = fmul double %a,0.9
  %oldb = fmul double %b,0.999
  %an = fadd double %olda,0.1
  %bn = fadd double %oldb,0.001
  store double %mn,ptr %mp
  store double %vn,ptr %vp
  store double %an,ptr %ap
  store double %bn,ptr %bp
  %mean = fdiv double %mn,%an
  %power = fdiv double %vn,%bn
  %root = call double @llvm.sqrt.f64(double %power)
  %denom = fadd double %root,1.0e-8
  %direction = fdiv double %mean,%denom
  %step = fmul double %direction,0.025
  ret double %step
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %pw = alloca double
  %wy = alloca double
  %ty = alloca double
  %default = icmp eq i32 %argc,1
  br i1 %default,label %ready,label %option
option:
  %pair = icmp eq i32 %argc,2
  br i1 %pair,label %checkarg,label %bad
checkarg:
  %addr = getelementptr ptr,ptr %argv,i64 1
  %flag = load ptr,ptr %addr
  %cmp = call i32 @strcmp(ptr %flag,ptr @mode)
  %validmode = icmp eq i32 %cmp,0
  %lossarg = call i32 @strcmp(ptr %flag,ptr @lossflag)
  %wantloss = icmp eq i32 %lossarg,0
  %allowedcurvature = or i1 %validmode,%wantloss
  %argcurvature = call i32 @strcmp(ptr %flag,ptr @curvatureflag)
  %wantcurvature = icmp eq i32 %argcurvature,0
  %allowedvisits = or i1 %allowedcurvature,%wantcurvature
  %argvisits = call i32 @strcmp(ptr %flag,ptr @visitsflag)
  %wantvisits = icmp eq i32 %argvisits,0
  %allowedclip = or i1 %allowedvisits,%wantvisits
  %argclip = call i32 @strcmp(ptr %flag,ptr @clipflag)
  %wantclip = icmp eq i32 %argclip,0
  %allowedaccurate = or i1 %allowedclip,%wantclip
  %argaccurate = call i32 @strcmp(ptr %flag,ptr @accurateflag)
  %wantaccurate = icmp eq i32 %argaccurate,0
  %allowedtrust = or i1 %allowedaccurate,%wantaccurate
  %argtrust = call i32 @strcmp(ptr %flag,ptr @trustflag)
  %wanttrust = icmp eq i32 %argtrust,0
  %allowedslope = or i1 %allowedtrust,%wanttrust
  %argslope = call i32 @strcmp(ptr %flag,ptr @slopeflag)
  %wantslope = icmp eq i32 %argslope,0
  %allowedadam = or i1 %allowedslope,%wantslope
  %argadam = call i32 @strcmp(ptr %flag,ptr @adamflag)
  %wantadam = icmp eq i32 %argadam,0
  %allowedrisk = or i1 %allowedadam,%wantadam
  %argrisk = call i32 @strcmp(ptr %flag,ptr @riskflag)
  %wantrisk = icmp eq i32 %argrisk,0
  %allowedconfidence = or i1 %allowedrisk,%wantrisk
  %argconfidence = call i32 @strcmp(ptr %flag,ptr @confidenceflag)
  %wantconfidence = icmp eq i32 %argconfidence,0
  %accepted = or i1 %allowedconfidence,%wantconfidence
  br i1 %accepted,label %ready,label %bad
ready:
  %curvature = phi i1 [false,%entry],[%wantcurvature,%checkarg]
  %visits = phi i1 [false,%entry],[%wantvisits,%checkarg]
  %clip = phi i1 [false,%entry],[%wantclip,%checkarg]
  %accurate = phi i1 [false,%entry],[%wantaccurate,%checkarg]
  %trust = phi i1 [false,%entry],[%wanttrust,%checkarg]
  %slope = phi i1 [false,%entry],[%wantslope,%checkarg]
  %adam = phi i1 [false,%entry],[%wantadam,%checkarg]
  %risk = phi i1 [false,%entry],[%wantrisk,%checkarg]
  %confidence = phi i1 [false,%entry],[%wantconfidence,%checkarg]
  %validating = phi i1 [false,%entry],[%validmode,%checkarg]
  %record = phi i1 [false,%entry],[%wantloss,%checkarg]
  %plain = xor i1 %validating,true
  br label %read
read:
  %n = phi i64 [0,%ready],[%inc,%accept]
  %total = phi double [0.0,%ready],[%mass,%accept]
  %sy = phi double [0.0,%ready],[%acc,%accept]
  %rc = call i32 (ptr,...) @scanf(ptr @header,ptr %wy,ptr %ty)
  %end = icmp eq i32 %rc,-1
  br i1 %end,label %finish,label %parse
parse:
  %room = icmp ult i64 %n,4096
  %got = icmp eq i32 %rc,2
  %valid = and i1 %room,%got
  br i1 %valid,label %check,label %bad
check:
  %w = load double,ptr %wy
  %truth = load double,ptr %ty
  br i1 %risk,label %forecast,label %target
forecast:
  %readmean = call i32 (ptr,...) @scanf(ptr @scalar,ptr %pw)
  %hasmean = icmp eq i32 %readmean,1
  br i1 %hasmean,label %innovation,label %bad
innovation:
  %guess = load double,ptr %pw
  %error = fsub double %truth,%guess
  %deviation = call double @llvm.fabs.f64(double %error)
  %mag = call double @llvm.fabs.f64(double %truth)
  %finiteerror = fcmp olt double %mag,256.0
  br i1 %finiteerror,label %target,label %bad
target:
  %t = phi double [%truth,%check],[%deviation,%innovation]
  %negative = fcmp oeq double %w,-1.0
  %normal = fcmp oge double %w,0.0
  %allow = select i1 %plain,i1 false,i1 %negative
  %aw = or i1 %normal,%allow
  %effective = select i1 %negative,double 0.0,double %w
  %bw = fcmp ole double %w,4096.0
  %at = call double @llvm.fabs.f64(double %t)
  %bt = fcmp olt double %at,256.0
  %ww = and i1 %aw,%bw
  %ok = and i1 %ww,%bt
  %ptr = getelementptr [22 x double],ptr @table,i64 %n
  br i1 %ok,label %coords,label %bad
coords:
  %lane = phi i64 [0,%target],[%ln,%continue]
  %dest = getelementptr double,ptr %ptr,i64 %lane
  %scan = call i32 (ptr,...) @scanf(ptr @scalar,ptr %dest)
  %full = icmp eq i32 %scan,1
  br i1 %full,label %value,label %bad
value:
  %v = load double,ptr %dest
  %a = call double @llvm.fabs.f64(double %v)
  %finite = fcmp olt double %a,1.0e+06
  %ln = add i64 %lane,1
  %again = icmp ult i64 %ln,20
  br i1 %finite,label %continue,label %bad
continue:
  br i1 %again,label %coords,label %accept
accept:
  %wp = getelementptr double,ptr %ptr,i64 20
  %tp = getelementptr double,ptr %ptr,i64 21
  store double %w,ptr %wp
  store double %t,ptr %tp
  %mass = fadd double %total,%effective
  %term = fmul double %t,%effective
  %acc = fadd double %sy,%term
  %inc = add i64 %n,1
  br label %read
finish:
  %positive = fcmp oge double %total,1.0
  br i1 %positive,label %start,label %bad
start:
  store i1 %confidence,ptr @measure_energy
  store i1 %visits,ptr @linear_mass
  %stats = or i1 %visits,%curvature
  %mean = fdiv double %sy,%total
  %rate = fdiv double 0.125,%total
  br label %epoch
epoch:
  %e = phi i64 [0,%start],[%en,%advance]
  %best = phi double [1.0e+20,%start],[%loss,%advance]
  %chosen = phi i64 [0,%start],[%pick,%advance]
  %limit = icmp eq i64 %e,64
  %final = and i1 %plain,%limit
  br label %begin
restore:
  call void @llvm.memcpy.p0.p0.i64(ptr @knots,ptr @best_knots,i64 1600,i1 false)
  br label %begin
begin:
  %output = phi i1 [%final,%epoch],[true,%restore]
  br label %row
row:
  %i = phi i64 [0,%begin],[%next,%step]
  %score = phi double [0.0,%begin],[%accum,%step]
  %count = phi i64 [0,%begin],[%seen,%step]
  %point = getelementptr [22 x double],ptr @table,i64 %i
  %wptr = getelementptr double,ptr %point,i64 20
  %yptr = getelementptr double,ptr %point,i64 21
  %weight = load double,ptr %wptr
  %label = load double,ptr %yptr
  %fit = call double @edges(ptr %point,double 0.0)
  %pred = fadd double %mean,%fit
  %diff = fsub double %label,%pred
  %validation = fcmp olt double %weight,0.0
  %take = zext i1 %validation to i64
  %seen = add i64 %count,%take
  %squared = fmul double %diff,%diff
  %validationloss = select i1 %validation,double %squared,double 0.0
  %trainingloss = fmul double %weight,%squared
  %sq = select i1 %record,double %trainingloss,double %validationloss
  %accum = fadd double %score,%sq
  br i1 %output,label %print,label %train
train:
  %factor = select i1 %validation,double 0.0,double %weight
  %delta = fmul double %factor,%diff
  %initial = icmp eq i64 %e,0
  %measure = and i1 %initial,%stats
  %sample = select i1 %measure,double %factor,double 0.0
  call double @evaluate(ptr %point,double %delta,double %sample,i1 %accurate)
  br label %step
print:
  ; Project an absolute deviation estimate onto nonnegative values.
  %negativefit = fcmp olt double %pred,0.0
  %clamp = and i1 %risk,%negativefit
  %reported = select i1 %clamp,double 0.0,double %pred
  %printed = call i32 (ptr,...) @printf(ptr @trace,i64 %i,double %mean,double %reported,double %label)
  %wrote = icmp sgt i32 %printed,0
  br i1 %wrote,label %step,label %bad
step:
  %next = add i64 %i,1
  %more = icmp ult i64 %next,%n
  br i1 %more,label %row,label %close
close:
  br i1 %record,label %track,label %dispatch
track:
  %mse = fdiv double %accum,%total
  %receipt = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @lossline,i64 %e,double %mse,double %total)
  %received = icmp sgt i32 %receipt,0
  br i1 %received,label %dispatch,label %bad
dispatch:
  br i1 %output,label %summary,label %select
summary:
  br i1 %stats,label %describe,label %done
describe:
  %slot = phi i64 [0,%summary],[%another,%emit]
  %hp = getelementptr double,ptr @hessian,i64 %slot
  %h = load double,ptr %hp
  %diagonal = fdiv double %h,%total
  %sent = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @curveline,i64 %slot,double %diagonal)
  %okline = icmp sgt i32 %sent,0
  br i1 %okline,label %emit,label %bad
emit:
  %another = add i64 %slot,1
  %repeat = icmp ult i64 %another,200
  br i1 %repeat,label %describe,label %done
select:
  %better = fcmp olt double %accum,%best
  %loss = select i1 %better,double %accum,double %best
  %pick = select i1 %better,i64 %e,i64 %chosen
  br i1 %plain,label %apply,label %validate
validate:
  %some = icmp ugt i64 %seen,0
  br i1 %some,label %curvepoint,label %bad
curvepoint:
  %log = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @curve,i64 %e,double %accum,i64 %pick)
  %logged = icmp sgt i32 %log,0
  br i1 %logged,label %keep,label %bad
keep:
  br i1 %better,label %save,label %patience
save:
  call void @llvm.memcpy.p0.p0.i64(ptr @best_knots,ptr @knots,i64 1600,i1 false)
  br label %patience
patience:
  %gap = sub i64 %e,%pick
  %stale = icmp uge i64 %gap,5
  %stop = or i1 %stale,%limit
  br i1 %stop,label %restore,label %apply
apply:
  %constrain = or i1 %clip,%trust
  br i1 %constrain,label %normloop,label %scaled
normloop:
  %coord = phi i64 [0,%apply],[%nc,%normloop]
  %ss = phi double [0.0,%apply],[%ssn,%normloop]
  %item = getelementptr double,ptr @grad,i64 %coord
  %g = load double,ptr %item
  %g2 = fmul double %g,%g
  %ssn = fadd double %ss,%g2
  %nc = add i64 %coord,1
  %ncok = icmp ult i64 %nc,200
  br i1 %ncok,label %normloop,label %bound
bound:
  br i1 %trust,label %project,label %unit
project:
  ; The predictor is linear in the spline coefficients. Evaluate the
  ; directional response on each training row, without changing any label.
  call void @llvm.memcpy.p0.p0.i64(ptr @best_knots,ptr @knots,i64 1600,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @knots,ptr @grad,i64 1600,i1 false)
  br label %responses
responses:
  %ri = phi i64 [0,%project],[%rn,%responses]
  %prevpower = phi double [0.0,%project],[%power,%responses]
  %rp = getelementptr [22 x double],ptr @table,i64 %ri
  %rw = getelementptr double,ptr %rp,i64 20
  %massrow = load double,ptr %rw
  %response = call double @edges(ptr %rp,double 0.0)
  %r2 = fmul double %response,%response
  %portion = fmul double %massrow,%r2
  %power = fadd double %prevpower,%portion
  %rn = add i64 %ri,1
  %againrow = icmp ult i64 %rn,%n
  br i1 %againrow,label %responses,label %radius
radius:
  call void @llvm.memcpy.p0.p0.i64(ptr @knots,ptr @best_knots,i64 1600,i1 false)
  %nonzero = fcmp ogt double %power,1.0e-30
  %safePower = select i1 %nonzero,double %power,double 1.0
  %avgpower = fdiv double %safePower,%total
  %rms = call double @llvm.sqrt.f64(double %avgpower)
  %maxstep = fdiv double 0.25,%rms
  %opt = fdiv double %ssn,%safePower
  %restrict = fcmp ogt double %opt,%maxstep
  %small = select i1 %restrict,double %maxstep,double %opt
  %stepvalue = select i1 %nonzero,double %small,double 0.0
  %shift = fmul double %stepvalue,%rms
  %observed = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @lossline,i64 %e,double %shift,double %stepvalue)
  %good = icmp sgt i32 %observed,0
  br i1 %good,label %scaled,label %bad
unit:
  %length = call double @llvm.sqrt.f64(double %ssn)
  %norm = fdiv double %length,%total
  %excess = fcmp ogt double %norm,1.0
  %den = select i1 %excess,double %norm,double 1.0
  %scale = fdiv double 1.0,%den
  %lognorm = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @lossline,i64 %e,double %norm,double %scale)
  %loggednorm = icmp sgt i32 %lognorm,0
  br i1 %loggednorm,label %scaled,label %bad
scaled:
  %layer = phi double [1.0,%apply],[%scale,%unit],[1.0,%radius]
  %chosenrate = phi double [%rate,%apply],[%rate,%unit],[%stepvalue,%radius]
  %lr = fmul double %layer,%chosenrate
  br label %update
update:
  %j = phi i64 [0,%scaled],[%jn,%depositstep]
  %gp = getelementptr double,ptr @grad,i64 %j
  %kp = getelementptr double,ptr @knots,i64 %j
  %uncorrected = load double,ptr %gp
  %cp = getelementptr double,ptr @compensation,i64 %j
  %tail = load double,ptr %cp
  %withtail = fadd double %uncorrected,%tail
  %gradval = select i1 %accurate,double %withtail,double %uncorrected
  store double 0.0,ptr %cp
  %old = load double,ptr %kp
  ; Normalize against one quarter of the total training mass.
  %ep = getelementptr double,ptr @hessian,i64 %j
  %massj = load double,ptr %ep
  %active = fcmp ogt double %massj,0.0
  %safe = select i1 %active,double %massj,double %total
  %reference = fmul double %total,0.25
  %ratio = fdiv double %reference,%safe
  %root = call double @llvm.sqrt.f64(double %ratio)
  %too = fcmp ogt double %root,2.0
  %cap = select i1 %too,double 2.0,double %root
  %gain = select i1 %active,double %cap,double 0.0
  %multiplier = select i1 %visits,double %gain,double 1.0
  %basechange = fmul double %gradval,%lr
  %usual = fmul double %basechange,%multiplier
  br i1 %confidence,label %weightstep,label %normalstep
weightstep:
  %eng = getelementptr double,ptr @energy,i64 %j
  %qsum = load double,ptr %eng
  store double 0.0,ptr %eng
  %signal = fmul double %gradval,%gradval
  %both = fadd double %signal,%qsum
  %usable = fcmp ogt double %both,0.0
  %safe_sum = select i1 %usable,double %both,double 1.0
  %support = fdiv double %signal,%safe_sum
  %adjustment = fmul double %support,1.5
  %modified = fmul double %usual,%adjustment
  %off = mul i64 %e,200
  %seqno = add i64 %off,%j
  %reportedgain = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @lossline,i64 %seqno,double %qsum,double %adjustment)
  %sentgain = icmp sgt i32 %reportedgain,0
  br i1 %sentgain,label %depositstep,label %bad
normalstep:
  br i1 %adam,label %optimize,label %depositstep
optimize:
  %average = fdiv double %gradval,%total
  %proposalAdam = call double @adam_step(i64 %j,double %average)
  br label %depositstep
depositstep:
  %change = phi double [%usual,%normalstep],[%modified,%weightstep],[%proposalAdam,%optimize]
  %new = fadd double %old,%change
  store double %new,ptr %kp
  store double 0.0,ptr %gp
  %jn = add i64 %j,1
  %left = icmp ult i64 %jn,200
  br i1 %left,label %update,label %projectedges
projectedges:
  br i1 %slope,label %capedge,label %advance
capedge:
  %edge = phi i64 [0,%projectedges],[%following,%capedge]
  %maximum = call double @limit_edge(i64 %edge)
  %following = add i64 %edge,1
  %edgemore = icmp ult i64 %following,20
  br i1 %edgemore,label %capedge,label %inspect
inspect:
  br label %segments
segments:
  %seg = phi i64 [0,%inspect],[%nextseg,%continueedge]
  %edgeno = udiv i64 %seg,8
  %skip = mul i64 %edgeno,2
  %slotno = add i64 %seg,%skip
  %lp = getelementptr double,ptr @knots,i64 %slotno
  %up = getelementptr double,ptr %lp,i64 1
  %lower = load double,ptr %lp
  %upper = load double,ptr %up
  %receiptseg = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @slopeline,i64 %e,i64 %seg,double %lower,double %upper)
  %printedseg = icmp sgt i32 %receiptseg,0
  br i1 %printedseg,label %continueedge,label %bad
continueedge:
  %nextseg = add i64 %seg,1
  %anotherseg = icmp ult i64 %nextseg,160
  br i1 %anotherseg,label %segments,label %advance
advance:
  %en = add i64 %e,1
  br label %epoch
done:
  ret i32 0
bad:
  ret i32 1
}
