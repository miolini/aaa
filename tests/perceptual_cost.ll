; One row per source presentation time. Equal means need not imply equal
; packet losses. A quadratic shortfall gives bad frames more influence.
@row = private constant [10 x i8] c"%d%lf%lf\00\00"
@out = private constant [24 x i8] c"%d %.9f %.9f %.9f %.9f\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
declare double @llvm.sqrt.f64(double)
define i32 @main() {
  %ip = alloca i32
  %vp = alloca double
  %np = alloca double
  br label %read
read:
  %i = phi i32 [0,%0],[%next,%add]
  %vs = phi double [0.0,%0],[%vsn,%add]
  %ns = phi double [0.0,%0],[%nsn,%add]
  %vl = phi double [0.0,%0],[%vln,%add]
  %nl = phi double [0.0,%0],[%nln,%add]
  %got = call i32 (ptr, ...) @scanf(ptr @row, ptr %ip, ptr %vp, ptr %np)
  %end = icmp eq i32 %got, -1
  br i1 %end, label %finish, label %check
check:
  %valid = icmp eq i32 %got, 3
  br i1 %valid, label %measure, label %bad
measure:
  %frame = load i32, ptr %ip
  %same = icmp eq i32 %frame, %i
  %v = load double, ptr %vp
  %n = load double, ptr %np
  %vok = fcmp oge double %v, 0.0
  %nok = fcmp oge double %n, 0.0
  %vhi = fcmp ole double %v, 1.0e2
  %nhi = fcmp ole double %n, 1.0e2
  %a = and i1 %vok, %nok
  %b = and i1 %vhi, %nhi
  %c = and i1 %a, %b
  %ok = and i1 %same, %c
  br i1 %ok, label %add, label %bad
add:
  %x = fsub double 1.0e2, %v
  %y = fsub double 1.0e2, %n
  %xx = fmul double %x, %x
  %yy = fmul double %y, %y
  %vln = fadd double %vl, %xx
  %nln = fadd double %nl, %yy
  %vsn = fadd double %vs, %v
  %nsn = fadd double %ns, %n
  %next = add i32 %i, 1
  br label %read
finish:
  %some = icmp sgt i32 %i, 0
  br i1 %some, label %report, label %bad
report:
  %count = uitofp i32 %i to double
  %vm = fdiv double %vs, %count
  %nm = fdiv double %ns, %count
  %vx = fdiv double %vl, %count
  %nx = fdiv double %nl, %count
  %vloss = call double @llvm.sqrt.f64(double %vx)
  %nloss = call double @llvm.sqrt.f64(double %nx)
  %r = call i32 (ptr, ...) @printf(ptr @out, i32 %i, double %vm, double %nm, double %vloss, double %nloss)
  %error = icmp slt i32 %r, 0
  %status = zext i1 %error to i32
  ret i32 %status
bad:
  ret i32 1
}
