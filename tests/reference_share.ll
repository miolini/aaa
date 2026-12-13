; Each record describes a closed reference group. Compute its prediction
; before revealing the label. Learn two piecewise linear spline edges on
; the prior share and the last reference step. Every file starts cold.
@history = internal global [9 x double] zeroinitializer
@scale = internal global [9 x double] zeroinitializer
@group = private constant [16 x i8] c"%ld%ld%ld%ld%ld\00"
@result = private constant [37 x i8] c"%ld %ld %ld %ld %.9f %.9f %.9f %.9f\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
declare double @llvm.maxnum.f64(double, double)
declare double @llvm.minnum.f64(double, double)
define i32 @main() {
entry:
  %fp = alloca i64
  %np = alloca i64
  %kp = alloca i64
  %bp = alloca i64
  %qp = alloca i64
  br label %read
read:
  %start = phi i64 [0,%entry],[%next,%learn]
  %x = phi double [0.0,%entry],[%actual,%learn]
  %origin = phi double [0.0,%entry],[%initial,%learn]
  %y = phi double [0.0,%entry],[%step,%learn]
  %rc = call i32 (ptr, ...) @scanf(ptr @group, ptr %fp, ptr %np, ptr %kp, ptr %bp, ptr %qp)
  %done = icmp eq i32 %rc, -1
  br i1 %done, label %finish, label %check
check:
  %row = icmp eq i32 %rc, 5
  br i1 %row, label %validate, label %bad
validate:
  %f = load i64, ptr %fp
  %n = load i64, ptr %np
  %k = load i64, ptr %kp
  %b = load i64, ptr %bp
  %q = load i64, ptr %qp
  %ordered = icmp eq i64 %f, %start
  %n0 = sub i64 %n, 1
  %valid_n = icmp ult i64 %n0, 1000000
  %valid_k = icmp sge i64 %k, 25
  %valid_b = icmp ule i64 %b, 1000000000000
  %floor = mul i64 %n0, 25
  %left = sub i64 %b, %k
  %ok = icmp sge i64 %left, %floor
  %q0 = sub i64 %q, 1
  %valid_q = icmp ult i64 %q0, 65535
  %a = and i1 %ordered, %valid_n
  %c = and i1 %valid_k, %valid_b
  %d = and i1 %valid_q, %ok
  %e = and i1 %a, %c
  %good = and i1 %e, %d
  br i1 %good, label %learn, label %bad
learn:
  %next = add i64 %start, %n
  %qd = uitofp i64 %q to double
  %step = fdiv double %qd, 6.5535e4
  %kx = call double @edge(ptr @history, double %x, double 0.0)
  %ky = call double @edge(ptr @scale, double %y, double 0.0)
  %offset = fadd double %kx, %ky
  %nd = uitofp i64 %n to double
  %base = fdiv double 1.0, %nd
  %cold = icmp eq i64 %start, 0
  %center = fadd double %origin, %offset
  %shift = fsub double %center, %x
  %move = fmul double %shift, 0.25
  %smooth = fadd double %x, %move
  %estimate = select i1 %cold, double %base, double %smooth
  %positive = call double @llvm.maxnum.f64(double %estimate, double 0.0)
  %share = call double @llvm.minnum.f64(double %positive, double 1.0)
  %kd = uitofp i64 %k to double
  %bd = uitofp i64 %b to double
  %actual = fdiv double %kd, %bd
  %initial = select i1 %cold, double %actual, double %origin
  %error = fsub double %actual, %center
  %update = fmul double %error, 0.375
  %gradient = select i1 %cold, double 0.0, double %update
  call double @edge(ptr @history, double %x, double %gradient)
  call double @edge(ptr @scale, double %y, double %gradient)
  %u = call double @edge(ptr @history, double %actual, double 0.0)
  %v = call double @edge(ptr @scale, double %step, double 0.0)
  %correction = fadd double %u, %v
  %posterior = fadd double %initial, %correction
  %change = fsub double %posterior, %actual
  %learned = fmul double %change, 0.25
  %out = call i32 (ptr, ...) @printf(ptr @result, i64 %start, i64 %n, i64 %k, i64 %b, double %base, double %share, double %actual, double %learned)
  %written = icmp sge i32 %out, 0
  br i1 %written, label %read, label %bad
finish:
  %empty = icmp eq i64 %start, 0
  %exit = zext i1 %empty to i32
  ret i32 %exit
bad:
  ret i32 1
}
