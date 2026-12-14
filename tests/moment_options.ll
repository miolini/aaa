; Optional trainer experiments. Zero leaves the linear basis unchanged.
@option = internal global i64 0
@option_name = private constant [15 x i8] c"MOMENT_VARIANT\00"
declare ptr @getenv(ptr)
define internal void @options() {
  %s = call ptr @getenv(ptr @option_name)
  %absent = icmp eq ptr %s,null
  br i1 %absent,label %done,label %parse
parse:
  %ch = load i8,ptr %s
  %n = sub i8 %ch,48
  %valid = icmp ule i8 %n,6
  br i1 %valid,label %suffix,label %fail
suffix:
  %p = getelementptr i8,ptr %s,i64 1
  %tail = load i8,ptr %p
  %end = icmp eq i8 %tail,0
  %ok = and i1 %valid,%end
  br i1 %ok,label %record,label %fail
record:
  %mode = zext i8 %n to i64
  store i64 %mode,ptr @option
  br label %done
fail:
  call void @exit(i32 1)
  unreachable
done:
  ret void
}

; Seven C1 spans, nine trainable control coefficients. The last
; two spans share their endpoints exactly like the interior spans.
define internal {double,double,double} @quadratic_basis(double %u) {
  %v = fsub double 1.0,%u
  %uu = fmul double %u,%u
  %vv = fmul double %v,%v
  %left = fmul double %vv,0.5
  %right = fmul double %uu,0.5
  %side = fadd double %left,%right
  %center = fsub double 1.0,%side
  %a = insertvalue {double,double,double} poison,double %left,0
  %b = insertvalue {double,double,double} %a,double %center,1
  %c = insertvalue {double,double,double} %b,double %right,2
  ret {double,double,double} %c
}
define internal void @quadratic(i64 %base,double %x,ptr %dst,ptr %d,i1 %back) {
  %scaled = fmul double %x,0.875
  %bin = fptoui double %scaled to i64
  %last = icmp eq i64 %bin,7
  %k = select i1 %last,i64 6,i64 %bin
  %kf = uitofp i64 %k to double
  %u = fsub double %scaled,%kf
  %weights = call {double,double,double} @quadratic_basis(double %u)
  %l = extractvalue {double,double,double} %weights,0
  %m = extractvalue {double,double,double} %weights,1
  %h = extractvalue {double,double,double} %weights,2
  %a = add i64 %base,%k
  %b = add i64 %a,1
  %c = add i64 %a,2
  br i1 %back,label %vjp,label %eval
eval:
  %x1 = call double @value(ptr @weights,i64 %a)
  %x2 = call double @value(ptr @weights,i64 %b)
  %x3 = call double @value(ptr @weights,i64 %c)
  %v1 = fmul double %l,%x1
  %v2 = fmul double %m,%x2
  %v3 = fmul double %h,%x3
  %sum = fadd double %v1,%v2
  %y = fadd double %sum,%v3
  call void @accum(ptr %dst,double %y)
  ret void
vjp:
  %dy = load double,ptr %d
  %dl = fmul double %dy,%l
  %dm = fmul double %dy,%m
  %dh = fmul double %dy,%h
  %pl = getelementptr double,ptr @grad,i64 %a
  %pm = getelementptr double,ptr @grad,i64 %b
  %ph = getelementptr double,ptr @grad,i64 %c
  call void @accum(ptr %pl,double %dl)
  call void @accum(ptr %pm,double %dm)
  call void @accum(ptr %ph,double %dh)
  ret void
}

; Penalize squared jumps in adjacent linear edge slopes. Never cross
; edge boundaries. The derivative is the transpose of the difference.
define internal double @roughness(double %samples) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %sum = phi double [0.0,%entry],[%total,%loop]
  %edge = udiv i64 %i,7
  %local = urem i64 %i,7
  %lane = udiv i64 %edge,6
  %col = urem i64 %edge,6
  %row = mul i64 %lane,63
  %offset = mul i64 %col,9
  %base = add i64 %row,%offset
  %l = add i64 %base,%local
  %m = add i64 %l,1
  %r = add i64 %l,2
  %a = call double @value(ptr @weights,i64 %l)
  %b = call double @value(ptr @weights,i64 %m)
  %c = call double @value(ptr @weights,i64 %r)
  %sides = fadd double %a,%c
  %center = fmul double %b,2.0
  %jump = fsub double %sides,%center
  %scaled = fmul double %jump,0.015625
  %d = fmul double %scaled,%samples
  %opp = fmul double %d,-2.0
  %dl = getelementptr double,ptr @grad,i64 %l
  %dm = getelementptr double,ptr @grad,i64 %m
  %dr = getelementptr double,ptr @grad,i64 %r
  call void @accum(ptr %dl,double %d)
  call void @accum(ptr %dm,double %opp)
  call void @accum(ptr %dr,double %d)
  %part = fmul double %jump,%scaled
  %total = fadd double %sum,%part
  %next = add i64 %i,1
  %last = icmp eq i64 %next,168
  br i1 %last,label %done,label %loop
done:
  %loss = fmul double %total,0.5
  ret double %loss
}

; Population variance of the four native observations at KAN input.
; Only the training prefix contributes. Welford updates keep constant
; signals exactly at zero variance regardless of the prefix length.
@steps = internal global [4 x double] zeroinitializer
define internal void @scale_steps(i64 %samples) {
entry:
  br label %lane
lane:
  %i = phi i64 [0,%entry],[%in,%finish]
  %off = mul i64 %i,18
  %rgb = add i64 %off,7
  %audio = icmp eq i64 %i,3
  %key = select i1 %audio,i64 2,i64 %rgb
  %scale = select i1 %audio,double 4.0,double 1.0
  br label %observe
observe:
  %j = phi i64 [0,%lane],[%next,%observe]
  %avg = phi double [0.0,%lane],[%mean,%observe]
  %m2 = phi double [0.0,%lane],[%total,%observe]
  %p = getelementptr [58 x double],ptr @rows,i64 %j,i64 %key
  %raw = load double,ptr %p
  %v = fmul double %raw,%scale
  %x = call double @llvm.minnum.f64(double %v,double 1.0)
  %next = add i64 %j,1
  %n = uitofp i64 %next to double
  %d = fsub double %x,%avg
  %step = fdiv double %d,%n
  %mean = fadd double %avg,%step
  %diff = fsub double %x,%mean
  %term = fmul double %diff,%d
  %total = fadd double %m2,%term
  %done = icmp eq i64 %next,%samples
  br i1 %done,label %finish,label %observe
finish:
  %var = fdiv double %total,%n
  %norm = fmul double %var,16.0
  %floor = fadd double %norm,1.0
  %den = call double @llvm.sqrt.f64(double %floor)
  %factor = fdiv double 2.0,%den
  %slot = getelementptr double,ptr @steps,i64 %i
  store double %factor,ptr %slot
  %in = add i64 %i,1
  %last = icmp eq i64 %in,4
  br i1 %last,label %doneAll,label %lane
doneAll:
  ret void
}

; Per knot effective observations are the sum of its interpolation
; weights in one complete training pass. Rarely touched supports retain
; less momentum. A fresh pass always starts with a zero mass ledger.
@hits = internal global [252 x double] zeroinitializer
@velocity = internal global [252 x double] zeroinitializer
define internal double @direction(i64 %method,i64 %idx,double %gradient) {
  %on = icmp uge i64 %method,4
  br i1 %on,label %adapt,label %plain
plain:
  ret double %gradient
adapt:
  %n = call double @value(ptr @hits,i64 %idx)
  %den = fadd double %n,64.0
  %beta = fdiv double %n,%den
  %ptr = getelementptr double,ptr @velocity,i64 %idx
  %old = load double,ptr %ptr
  %prior = fmul double %old,%beta
  %dot = fmul double %old,%gradient
  %opposed = fcmp olt double %dot,0.0
  %restart = icmp uge i64 %method,5
  %clear = and i1 %restart,%opposed
  %memory = select i1 %clear,double 0.0,double %prior
  %step = fadd double %memory,%gradient
  store double %step,ptr %ptr
  ret double %step
}

; Shrink parameters independently of the observed gradient. This is a
; per-batch shrinkage factor, not part of the velocity or its history.
define internal double @proposal(i64 %method,i64 %idx,double %w,double %dw,double %lr) {
  %observed = call double @value(ptr @hits,i64 %idx)
  %untouched = fcmp oeq double %observed,0.0
  %protect = icmp eq i64 %method,6
  %hold = and i1 %untouched,%protect
  br i1 %hold,label %freeze,label %update
freeze:
  ret double %w
update:
  %dir = call double @direction(i64 %method,i64 %idx,double %dw)
  %step = fmul double %dir,%lr
  %decay = icmp eq i64 %method,6
  %shrunk = fmul double %w,0.9990234375
  %base = select i1 %decay,double %shrunk,double %w
  %new = fsub double %base,%step
  ret double %new
}
