; One row per source presentation time. Equal means need not imply equal
; packet losses. A quadratic shortfall gives bad frames more influence.
@row = private constant [10 x i8] c"%d%lf%lf\00\00"
@out = private constant [24 x i8] c"%d %.9f %.9f %.9f %.9f\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
declare double @llvm.sqrt.f64(double)
@flag = private constant [12 x i8] c"--sustained\00"
declare i32 @strcmp(ptr,ptr)
declare double @llvm.maxnum.f64(double,double)

; Each slot stores the shortfall a second ago at the native 30 Hz.
define internal double @update(ptr %ring, i32 %i, double %sum, double %x) {
  %slot = urem i32 %i, 30
  %ptr = getelementptr double, ptr %ring, i32 %slot
  %old = load double, ptr %ptr
  store double %x, ptr %ptr
  %left = fsub double %sum, %old
  %new = fadd double %left, %x
  ret double %new
}

define internal double @adjust(double %rms, double %peak, i1 %on) {
  %avg = fdiv double %peak, 3.0e1
  %worst = call double @llvm.maxnum.f64(double %rms, double %avg)
  %excess = fsub double %worst, %rms
  %part = fmul double %excess, 2.5e-1
  %total = fadd double %part, %rms
  %loss = select i1 %on, double %total, double %rms
  ret double %loss
}

define i32 @main(i32 %argc, ptr %argv) {
entry:
  switch i32 %argc, label %bad [i32 1, label %init i32 2, label %mode]
mode:
  %argp = getelementptr ptr, ptr %argv, i32 1
  %arg = load ptr, ptr %argp
  %match = call i32 @strcmp(ptr %arg, ptr @flag)
  %known = icmp eq i32 %match, 0
  br i1 %known, label %init, label %bad
init:
  %on = icmp eq i32 %argc, 2
  %vr = alloca [30 x double]
  %nr = alloca [30 x double]
  store [30 x double] zeroinitializer, ptr %vr
  store [30 x double] zeroinitializer, ptr %nr
  %ip = alloca i32
  %vp = alloca double
  %np = alloca double
  br label %read
read:
  %i = phi i32 [0,%init],[%next,%add]
  %vs = phi double [0.0,%init],[%vsn,%add]
  %ns = phi double [0.0,%init],[%nsn,%add]
  %vl = phi double [0.0,%init],[%vln,%add]
  %nl = phi double [0.0,%init],[%nln,%add]
  %vsum = phi double [0.0,%init],[%vu,%add]
  %nsum = phi double [0.0,%init],[%nu,%add]
  %vpeak = phi double [0.0,%init],[%vmax,%add]
  %npeak = phi double [0.0,%init],[%nmax,%add]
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
  %vu = call double @update(ptr %vr, i32 %i, double %vsum, double %x)
  %nu = call double @update(ptr %nr, i32 %i, double %nsum, double %y)
  ; Nonnegative losses make each prefix bounded by the first full sum.
  %vmax = call double @llvm.maxnum.f64(double %vpeak, double %vu)
  %nmax = call double @llvm.maxnum.f64(double %npeak, double %nu)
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
  %vfinal = call double @adjust(double %vloss, double %vpeak, i1 %on)
  %nfinal = call double @adjust(double %nloss, double %npeak, i1 %on)
  %r = call i32 (ptr, ...) @printf(ptr @out, i32 %i, double %vm, double %nm, double %vfinal, double %nfinal)
  %error = icmp slt i32 %r, 0
  %status = zext i1 %error to i32
  ret i32 %status
bad:
  ret i32 1
}
