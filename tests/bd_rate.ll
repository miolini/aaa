; Bjontegaard delta rate on the strictly improving frontier of measured
; joint rates. Input is sorted by side and then by increasing actual kbps.
; The x coordinate is quality, the y coordinate is natural log of bitrate.
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
declare double @llvm.log.f64(double)
declare double @llvm.exp.f64(double)
declare double @llvm.minnum.f64(double, double)
declare double @llvm.maxnum.f64(double, double)
declare i1 @llvm.is.fpclass.f64(double, i32 immarg)

@input = private constant [11 x i8] c"%d %lf %lf\00"
@missing = private constant [19 x i8] c"%d\09%d\09NA\09NA\09NA\09NA\0A\00"
@result = private constant [29 x i8] c"%d\09%d\09%.12g\09%.12g\09%.8f\09%.8f\0A\00"

; The frontiers are strictly increasing in both coordinates. Interior
; derivatives use the weighted harmonic mean of the adjacent secants.
define private double @tangent(ptr %x, ptr %y, i32 %i, i32 %last) {
entry:
  %first = icmp eq i32 %i, 0
  %end = icmp eq i32 %i, %last
  %endpoint = or i1 %first, %end
  %sign = select i1 %end, i32 -1, i32 1
  %left = sub i32 %i, 1
  %a = select i1 %endpoint, i32 %i, i32 %left
  %b = add i32 %a, %sign
  %c = add i32 %b, %sign
  %axp = getelementptr double, ptr %x, i32 %a
  %bxp = getelementptr double, ptr %x, i32 %b
  %ayp = getelementptr double, ptr %y, i32 %a
  %byp = getelementptr double, ptr %y, i32 %b
  %ax = load double, ptr %axp
  %bx = load double, ptr %bxp
  %ay = load double, ptr %ayp
  %by = load double, ptr %byp
  %h = fsub double %bx, %ax
  %dy = fsub double %by, %ay
  %s = fdiv double %dy, %h
  %two = icmp eq i32 %last, 1
  br i1 %two, label %linear, label %three
linear:
  ret double %s
three:
  %cxp = getelementptr double, ptr %x, i32 %c
  %cyp = getelementptr double, ptr %y, i32 %c
  %cx = load double, ptr %cxp
  %cy = load double, ptr %cyp
  %k = fsub double %cx, %bx
  %dz = fsub double %cy, %by
  %t = fdiv double %dz, %k
  %sum = fadd double %h, %k
  %v = fadd double %sum, %h
  br i1 %endpoint, label %outer, label %inner
outer:
  %p = fmul double %v, %s
  %q = fmul double %h, %t
  %num = fsub double %p, %q
  %est = fdiv double %num, %sum
  %bound = call double @llvm.maxnum.f64(double %est, double 0.0)
  ret double %bound
inner:
  %w = fadd double %sum, %k
  %den1 = fdiv double %w, %s
  %den2 = fdiv double %v, %t
  %den = fadd double %den1, %den2
  %total = fadd double %v, %w
  %d = fdiv double %total, %den
  ret double %d
}

; Integral of y0 + a*t + b*t^2 + c*t^3 over the normalized segment.
define private double @primitive(double %y0, double %a, double %b, double %c, double %t) {
  %c4 = fmul double %c, 0.25
  %b3 = fdiv double %b, 3.0
  %a2 = fmul double %a, 0.5
  %t3 = fmul double %c4, %t
  %l3 = fadd double %b3, %t3
  %t2 = fmul double %l3, %t
  %l2 = fadd double %a2, %t2
  %t1 = fmul double %l2, %t
  %l1 = fadd double %y0, %t1
  %area = fmul double %l1, %t
  ret double %area
}

define private double @integrate(ptr %x, ptr %y, i32 %last, double %lo, double %hi, i1 %linear) {
entry:
  br label %loop
loop:
  %i = phi i32 [0, %entry], [%j, %next]
  %sum = phi double [0.0, %entry], [%updated, %next]
  %j = add i32 %i, 1
  %xp = getelementptr double, ptr %x, i32 %i
  %xq = getelementptr double, ptr %x, i32 %j
  %x0 = load double, ptr %xp
  %x1 = load double, ptr %xq
  %start = call double @llvm.maxnum.f64(double %x0, double %lo)
  %stop = call double @llvm.minnum.f64(double %x1, double %hi)
  %inside = fcmp olt double %start, %stop
  br i1 %inside, label %segment, label %next
segment:
  %yp = getelementptr double, ptr %y, i32 %i
  %yq = getelementptr double, ptr %y, i32 %j
  %y0 = load double, ptr %yp
  %y1 = load double, ptr %yq
  %width = fsub double %x1, %x0
  %l = fsub double %start, %x0
  %r = fsub double %stop, %x0
  %u = fdiv double %l, %width
  %v = fdiv double %r, %width
  %dy = fsub double %y1, %y0
  %d0 = call double @tangent(ptr %x, ptr %y, i32 %i, i32 %last)
  %d1 = call double @tangent(ptr %x, ptr %y, i32 %j, i32 %last)
  %m0 = fmul double %width, %d0
  %m1 = fmul double %width, %d1
  %a = select i1 %linear, double %dy, double %m0
  %z = select i1 %linear, double %dy, double %m1
  %left = fsub double %dy, %a
  %right = fsub double %dy, %z
  %both = fadd double %left, %right
  %b = fadd double %left, %both
  %c = fneg double %both
  %pu = call double @primitive(double %y0, double %a, double %b, double %c, double %u)
  %pv = call double @primitive(double %y0, double %a, double %b, double %c, double %v)
  %part = fsub double %pv, %pu
  %area = fmul double %part, %width
  %acc = fadd double %sum, %area
  br label %next
next:
  %updated = phi double [%sum, %loop], [%acc, %segment]
  %done = icmp eq i32 %j, %last
  br i1 %done, label %finish, label %loop
finish:
  ret double %updated
}

define private double @delta(ptr %xa, ptr %ya, i32 %na, ptr %xb, ptr %yb, i32 %nb,
                             double %lo, double %hi, i1 %linear) {
  %base = call double @integrate(ptr %xa, ptr %ya, i32 %na, double %lo, double %hi, i1 %linear)
  %test = call double @integrate(ptr %xb, ptr %yb, i32 %nb, double %lo, double %hi, i1 %linear)
  %diff = fsub double %test, %base
  %length = fsub double %hi, %lo
  %avg = fdiv double %diff, %length
  %ratio = call double @llvm.exp.f64(double %avg)
  %frac = fsub double %ratio, 1.0
  %pct = fmul double %frac, 1.0e2
  ret double %pct
}

define i32 @main() {
entry:
  %xa = alloca [1024 x double]
  %ya = alloca [1024 x double]
  %xb = alloca [1024 x double]
  %yb = alloca [1024 x double]
  %side = alloca i32
  %rate = alloca double
  %value = alloca double
  br label %read
read:
  %na = phi i32 [0, %entry], [%newa, %keep], [%na, %drop]
  %nb = phi i32 [0, %entry], [%newb, %keep], [%nb, %drop]
  %prev = phi double [0.0, %entry], [%rateval, %keep], [%rateval, %drop]
  %got = call i32 (ptr, ...) @scanf(ptr @input, ptr %side, ptr %rate, ptr %value)
  %eof = icmp slt i32 %got, 0
  br i1 %eof, label %check, label %row
row:
  %exact = icmp eq i32 %got, 3
  br i1 %exact, label %validate, label %bad
validate:
  %s = load i32, ptr %side
  %rateval = load double, ptr %rate
  %quality = load double, ptr %value
  %base = icmp eq i32 %s, 0
  %validside = icmp ult i32 %s, 2
  %first = icmp eq i32 %nb, 0
  %order = select i1 %base, i1 %first, i1 %validside
  %count = select i1 %base, i32 %na, i32 %nb
  %empty = icmp eq i32 %count, 0
  %floor = select i1 %empty, double 0.0, double %prev
  %rises = fcmp ogt double %rateval, %floor
  %okq = call i1 @llvm.is.fpclass.f64(double %quality, i32 504)
  %okr = call i1 @llvm.is.fpclass.f64(double %rateval, i32 504)
  %ok1 = and i1 %order, %rises
  %ok2 = and i1 %okq, %okr
  %valid = and i1 %ok1, %ok2
  br i1 %valid, label %select, label %bad
select:
  %x = select i1 %base, ptr %xa, ptr %xb
  %y = select i1 %base, ptr %ya, ptr %yb
  br i1 %empty, label %capacity, label %frontier
frontier:
  %last = sub i32 %count, 1
  %lp = getelementptr double, ptr %x, i32 %last
  %best = load double, ptr %lp
  %better = fcmp ogt double %quality, %best
  br i1 %better, label %capacity, label %drop
drop:
  br label %read
capacity:
  %room = icmp ult i32 %count, 1024
  br i1 %room, label %keep, label %bad
keep:
  %xp = getelementptr double, ptr %x, i32 %count
  %yp = getelementptr double, ptr %y, i32 %count
  %logr = call double @llvm.log.f64(double %rateval)
  store double %quality, ptr %xp
  store double %logr, ptr %yp
  %next = add i32 %count, 1
  %newa = select i1 %base, i32 %next, i32 %na
  %newb = select i1 %base, i32 %nb, i32 %next
  br label %read
check:
  %hasa = icmp sgt i32 %na, 0
  %hasb = icmp sgt i32 %nb, 0
  %have = and i1 %hasa, %hasb
  br i1 %have, label %bounds, label %bad
bounds:
  %a = sub i32 %na, 1
  %b = sub i32 %nb, 1
  %ap = getelementptr double, ptr %xa, i32 %a
  %bp = getelementptr double, ptr %xb, i32 %b
  %l1 = load double, ptr %xa
  %l2 = load double, ptr %xb
  %h1 = load double, ptr %ap
  %h2 = load double, ptr %bp
  %lo = call double @llvm.maxnum.f64(double %l1, double %l2)
  %hi = call double @llvm.minnum.f64(double %h1, double %h2)
  %common = fcmp olt double %lo, %hi
  br i1 %common, label %measure, label %missing
measure:
  %bd = call double @delta(ptr %xa, ptr %ya, i32 %a, ptr %xb, ptr %yb, i32 %b, double %lo, double %hi, i1 false)
  %linear = call double @delta(ptr %xa, ptr %ya, i32 %a, ptr %xb, ptr %yb, i32 %b, double %lo, double %hi, i1 true)
  %okbd = call i1 @llvm.is.fpclass.f64(double %bd, i32 504)
  %oklinear = call i1 @llvm.is.fpclass.f64(double %linear, i32 504)
  %ok = and i1 %okbd, %oklinear
  br i1 %ok, label %report, label %bad
report:
  %r = call i32 (ptr, ...) @printf(ptr @result, i32 %na, i32 %nb, double %lo, double %hi, double %bd, double %linear)
  ret i32 0
missing:
  %n = call i32 (ptr, ...) @printf(ptr @missing, i32 %na, i32 %nb)
  ret i32 0
bad:
  ret i32 1
}
