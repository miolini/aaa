; Online linear spline KAN edge per packet class. Each record is scored
; with the old edge, then the two active knots take a normalized LMS step.
@coeffs = internal global [2 x [10 x double]] zeroinitializer
@bendflag = private constant [7 x i8] c"--bend\00"
@driftflag = private constant [8 x i8] c"--drift\00"
@dampflag = private constant [7 x i8] c"--damp\00"
@input = private constant [22 x i8] c"%lld %d %lld %lf %lld\00"
@line = private constant [21 x i8] c"%lld %.9f %.9f %.9f\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)

@debtflag = private constant [7 x i8] c"--debt\00"
@budget = private constant [7 x i8] c"%lf %d\00"
@event = private constant [16 x i8] c"%lld %.9f %.9f\0A\00"
declare i32 @strcmp(ptr,ptr)
declare i32 @dprintf(i32,ptr,...)

; Change in each interior second difference under a sparse two knot
; update. Include the triplets adjacent to the active segment.
declare double @llvm.fabs.f64(double)
define private double @curvature(i64 %i,double %d0,double %d1) {
entry:
  %r = add i64 %i,1
  br label %loop
loop:
  %j = phi i64 [0,%entry],[%n,%loop]
  %prev = phi double [0.0,%entry],[%peak,%loop]
  %n = add i64 %j,1
  %k = add i64 %j,2
  %a0 = icmp eq i64 %j,%i
  %a1 = icmp eq i64 %j,%r
  %b0 = icmp eq i64 %n,%i
  %b1 = icmp eq i64 %n,%r
  %c0 = icmp eq i64 %k,%i
  %c1 = icmp eq i64 %k,%r
  %a = select i1 %a0,double %d0,double 0.0
  %left = select i1 %a1,double %d1,double %a
  %b = select i1 %b0,double %d0,double 0.0
  %mid = select i1 %b1,double %d1,double %b
  %c = select i1 %c0,double %d0,double 0.0
  %right = select i1 %c1,double %d1,double %c
  %pair = fadd double %left,%right
  %twice = fmul double %mid,2.0
  %diff = fsub double %pair,%twice
  %abs = call double @llvm.fabs.f64(double %diff)
  %larger = fcmp ogt double %abs,%prev
  %peak = select i1 %larger,double %abs,double %prev
  %more = icmp ult i64 %n,7
  br i1 %more,label %loop,label %done
done:
  ret double %peak
}

@anchor = internal global [2 x [10 x double]] zeroinitializer
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
; Reference both edges at the beginning of the reset packet. The
; bound holds at every interpolated density by convexity.
define private double @project(double %v,ptr %base) {
  %ref = load double,ptr %base
  %gap = fsub double %v,%ref
  %high = fcmp ogt double %gap,0.5
  %up = fadd double %ref,0.5
  %top = select i1 %high,double %up,double %v
  %low = fcmp olt double %gap,-0.5
  %down = fsub double %ref,0.5
  %out = select i1 %low,double %down,double %top
  ret double %out
}

define private double @distance(double %x,double %y,ptr %a,ptr %b) {
  %first = load double,ptr %a
  %second = load double,ptr %b
  %d = fsub double %x,%first
  %e = fsub double %y,%second
  %u = call double @llvm.fabs.f64(double %d)
  %v = call double @llvm.fabs.f64(double %e)
  %choose = fcmp ogt double %u,%v
  %peak = select i1 %choose,double %u,double %v
  ret double %peak
}

; One step hypergradient. Remember the derivative of the last
; coefficient update for each class, with respect to its gain.
@tangent = internal global [2 x [10 x double]] zeroinitializer
@gains = internal global [2 x double] zeroinitializer
define private double @adapt(i32 %k,i64 %i,double %l,double %r,double %err,double %norm) {
  %vec = getelementptr [10 x double],ptr @tangent,i32 %k
  %lp = getelementptr double,ptr %vec,i64 %i
  %rp = getelementptr double,ptr %lp,i64 1
  %a = load double,ptr %lp
  %b = load double,ptr %rp
  %x = fmul double %a,%l
  %y = fmul double %b,%r
  %slope = fadd double %x,%y
  %hyper = fmul double %slope,%err
  %g = getelementptr double,ptr @gains,i32 %k
  %old = load double,ptr %g
  %proposal = fadd double %old,%hyper
  %small = fcmp olt double %proposal,0.0625
  %low = select i1 %small,double 0.0625,double %proposal
  %big = fcmp ogt double %low,1.0
  %new = select i1 %big,double 1.0,double %low
  store double %new,ptr %g
  call void @llvm.memset.p0.i64(ptr %vec,i8 0,i64 80,i1 false)
  %scale = fdiv double %err,%norm
  %u = fmul double %scale,%l
  %v = fmul double %scale,%r
  store double %u,ptr %lp
  store double %v,ptr %rp
  ret double %new
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %pf = alloca i64
  %pk = alloca i32
  %pn = alloca i64
  %ph = alloca double
  %py = alloca i64
  %pm = alloca double
  %pfixed = alloca i32
  %plain = icmp eq i32 %argc,1
  br i1 %plain,label %start,label %args
args:
  %one = icmp eq i32 %argc,2
  br i1 %one,label %option,label %bad
option:
  %p = getelementptr ptr,ptr %argv,i64 1
  %arg = load ptr,ptr %p
  %cmp = call i32 @strcmp(ptr %arg,ptr @debtflag)
  %prevbend = icmp eq i32 %cmp,0
  %checkbend = call i32 @strcmp(ptr %arg,ptr @bendflag)
  %matchbend = icmp eq i32 %checkbend,0
  %prevdrift = or i1 %prevbend,%matchbend
  %checkdrift = call i32 @strcmp(ptr %arg,ptr @driftflag)
  %matchdrift = icmp eq i32 %checkdrift,0
  %prevdamp = or i1 %prevdrift,%matchdrift
  %checkdamp = call i32 @strcmp(ptr %arg,ptr @dampflag)
  %matchdamp = icmp eq i32 %checkdamp,0
  %accepted = or i1 %prevdamp,%matchdamp
  br i1 %accepted,label %start,label %bad
start:
  %bend = phi i1 [false,%entry],[%matchbend,%option]
  %drift = phi i1 [false,%entry],[%matchdrift,%option]
  %damp = phi i1 [false,%entry],[%matchdamp,%option]
  %debt = phi i1 [false,%entry],[%prevbend,%option]
  br label %read
read:
  %prior = phi double [0.0,%start],[%balance,%save]
  %next = phi i64 [0,%start],[%inc,%save]
  %rc = call i32 (ptr,...) @scanf(ptr @input,ptr %pf,ptr %pk,ptr %pn,ptr %ph,ptr %py)
  %eof = icmp eq i32 %rc,-1
  br i1 %eof,label %finish,label %fields
fields:
  %all = icmp eq i32 %rc,5
  br i1 %all,label %validate,label %bad
validate:
  %f = load i64,ptr %pf
  %k = load i32,ptr %pk
  %n = load i64,ptr %pn
  %h = load double,ptr %ph
  %y = load i64,ptr %py
  %first = icmp eq i64 %f,0
  %seq = icmp eq i64 %f,%next
  %cont = or i1 %first,%seq
  %class = icmp ult i32 %k,2
  %pos = icmp sgt i64 %n,0
  %size = icmp sge i64 %y,40
  %rem = and i64 %y,7
  %byte = icmp eq i64 %rem,0
  %low = fcmp ogt double %h,36.0
  %count = uitofp i64 %n to double
  %entropy = fsub double %h,36.0
  %high = fcmp ole double %entropy,%count
  %a = and i1 %low,%high
  %b = and i1 %pos,%size
  %c = and i1 %cont,%class
  %d = and i1 %a,%b
  %e = and i1 %c,%byte
  %ok = and i1 %d,%e
  br i1 %ok,label %begin,label %bad
begin:
  br i1 %debt,label %charge,label %route
charge:
  %got = call i32 (ptr,...) @scanf(ptr @budget,ptr %pm,ptr %pfixed)
  %parsed = icmp eq i32 %got,2
  br i1 %parsed,label %bounds,label %bad
bounds:
  %allowance = load double,ptr %pm
  %above = fcmp oge double %allowance,1.0
  %below = fcmp ole double %allowance,1.0e+9
  %fixed = load i32,ptr %pfixed
  %noextra = icmp eq i32 %fixed,20
  %extended = icmp eq i32 %fixed,24
  %overhead = uitofp i32 %fixed to double
  %allowed = or i1 %noextra,%extended
  %sane = and i1 %above,%below
  %sound = and i1 %allowed,%sane
  br i1 %sound,label %route,label %bad
route:
  %fixedbytes = phi double [0.0,%begin],[%overhead,%bounds]
  %plan = phi double [1.0,%begin],[%allowance,%bounds]
  %carry = select i1 %first,double 0.0,double %prior
  br i1 %first,label %reset,label %eval
reset:
  call void @llvm.memset.p0.i64(ptr @tangent,i8 0,i64 160,i1 false)
  store [2 x double] [double 1.0,double 1.0],ptr @gains
  call void @llvm.memset.p0.i64(ptr @coeffs,i8 0,i64 160,i1 false)
  br label %eval
eval:
  %density = fdiv double %entropy,%count
  %x = fmul double %density,8.0
  %i = fptoui double %x to i64
  %fi = uitofp i64 %i to double
  %r = fsub double %x,%fi
  %l = fsub double 1.0,%r
  %left = getelementptr [2 x [10 x double]],ptr @coeffs,i64 0,i32 %k,i64 %i
  %right = getelementptr double,ptr %left,i64 1
  %w0 = load double,ptr %left
  %w1 = load double,ptr %right
  %lo = fmul double %l,%w0
  %hi = fmul double %r,%w1
  %offset = fadd double %lo,%hi
  %ratio = fadd double %offset,1.0
  %base = fmul double %h,0.125
  %raw = fmul double %base,%ratio
  %small = fcmp olt double %raw,5.0
  %pred = select i1 %small,double 5.0,double %raw
  %yf = uitofp i64 %y to double
  %label = fmul double %yf,0.125
  %out = call i32 (ptr,...) @printf(ptr @line,i64 %f,double %base,double %pred,double %label)
  %done = icmp sgt i32 %out,0
  br i1 %done,label %penalty,label %bad
penalty:
  ; Add a one sided quadratic cost for underpricing a packet when
  ; prior bytes exceed the target. The multiplier is in [1,2).
  %behind = fcmp ogt double %carry,0.0
  %owed = select i1 %behind,double %carry,double 0.0
  %den = fadd double %plan,%owed
  %pressure = fdiv double %owed,%den
  %extra = fadd double 1.0,%pressure
  %paid = fadd double %label,%fixedbytes
  %used = fadd double %carry,%paid
  %balance = fsub double %used,%plan
  br i1 %debt,label %audit,label %learn
audit:
  %wrote = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @event,i64 %f,double %carry,double %extra)
  %sent = icmp sgt i32 %wrote,0
  br i1 %sent,label %learn,label %bad
learn:
  %target = fdiv double %label,%base
  %err = fsub double %target,%ratio
  %positive = fcmp ogt double %err,0.5
  %cap = select i1 %positive,double 0.5,double %err
  %negative = fcmp olt double %cap,-0.5
  %e0 = select i1 %negative,double -0.5,double %cap
  %l2 = fmul double %l,%l
  %r2 = fmul double %r,%r
  %norm = fadd double %l2,%r2
  %under = fcmp ogt double %e0,0.0
  %apply = and i1 %debt,%under
  %scale = select i1 %apply,double %extra,double 1.0
  %weighted = fmul double %scale,%e0
  br i1 %damp,label %trainrate,label %update
trainrate:
  %gp = getelementptr double,ptr @gains,i32 %k
  %oldgain = load double,ptr %gp
  %gain = call double @adapt(i32 %k,i64 %i,double %l,double %r,double %e0,double %norm)
  %loggain = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @event,i64 %f,double %oldgain,double %gain)
  %gainok = icmp sgt i32 %loggain,0
  br i1 %gainok,label %update,label %bad
update:
  %lr = phi double [0.25,%learn],[%gain,%trainrate]
  %step = fmul double %weighted,%lr
  %delta = fdiv double %step,%norm
  %d0 = fmul double %delta,%l
  %d1 = fmul double %delta,%r
  br i1 %bend,label %limit,label %commit
limit:
  %peak = call double @curvature(i64 %i,double %d0,double %d1)
  %large = fcmp ogt double %peak,0.125
  %safe = select i1 %large,double %peak,double 0.125
  %shrink = fdiv double 0.125,%safe
  %s0 = fmul double %shrink,%d0
  %s1 = fmul double %shrink,%d1
  ; A uniform offset lies in the null space of all second differences.
  ; Restore the original interpolated update at this packet density.
  %lost0 = fsub double %d0,%s0
  %lost1 = fsub double %d1,%s1
  %a0 = fmul double %l,%lost0
  %a1 = fmul double %r,%lost1
  %dc = fadd double %a0,%a1
  %dc0 = fadd double %s0,%dc
  %dc1 = fadd double %s1,%dc
  br label %shift
shift:
  %slot = phi i64 [0,%limit],[%slotn,%shift]
  %q = getelementptr [2 x [10 x double]],ptr @coeffs,i64 0,i32 %k,i64 %slot
  %before = load double,ptr %q
  %after = fadd double %before,%dc
  store double %after,ptr %q
  %slotn = add i64 %slot,1
  %more = icmp ult i64 %slotn,9
  br i1 %more,label %shift,label %summarize
summarize:
  %actual = call double @curvature(i64 %i,double %s0,double %s1)
  %emit = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @event,i64 %f,double %peak,double %actual)
  %reported = icmp sgt i32 %emit,0
  br i1 %reported,label %commit,label %bad
commit:
  %u0 = phi double [%d0,%update],[%dc0,%summarize]
  %u1 = phi double [%d1,%update],[%dc1,%summarize]
  %v0 = fadd double %u0,%w0
  %v1 = fadd double %u1,%w1
  br i1 %drift,label %checkanchor,label %save
checkanchor:
  %key = icmp eq i32 %k,1
  %renew = or i1 %first,%key
  br i1 %renew,label %snapshot,label %bound
snapshot:
  call void @llvm.memcpy.p0.p0.i64(ptr @anchor,ptr @coeffs,i64 160,i1 false)
  br label %bound
bound:
  %a0p = getelementptr [2 x [10 x double]],ptr @anchor,i64 0,i32 %k,i64 %i
  %a1p = getelementptr double,ptr %a0p,i64 1
  %p0 = call double @project(double %v0,ptr %a0p)
  %p1 = call double @project(double %v1,ptr %a1p)
  %pre = call double @distance(double %v0,double %v1,ptr %a0p,ptr %a1p)
  %post = call double @distance(double %p0,double %p1,ptr %a0p,ptr %a1p)
  %logged = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @event,i64 %f,double %pre,double %post)
  %loggedok = icmp sgt i32 %logged,0
  br i1 %loggedok,label %save,label %bad
save:
  %next0 = phi double [%v0,%commit],[%p0,%bound]
  %next1 = phi double [%v1,%commit],[%p1,%bound]
  store double %next0,ptr %left
  store double %next1,ptr %right
  %inc = add i64 %f,1
  br label %read
finish:
  %empty = icmp eq i64 %next,0
  %status = zext i1 %empty to i32
  ret i32 %status
bad:
  ret i32 1
}
