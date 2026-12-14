; Require two consecutive commands before moving. Scale the step by predicted advantage.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [8 x i8] c"%lf %lf\00"
@out = private constant [13 x i8] c"%.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_gain = alloca double
  %p_reset = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]
  %prev = phi double [0.5,%entry],[%p,%emit]
  %last = phi double [0.0,%entry],[%gain,%emit]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_gain,ptr %p_reset)
  switch i32 %got,label %bad [ i32 -1,label %done i32 2,label %check ]
check:
  %gain = load double,ptr %p_gain
  %reset = load double,ptr %p_reset
  %lo0 = fcmp oge double %gain,-1.0
  %hi0 = fcmp ole double %gain,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %reset,0.0
  %hi1 = fcmp ole double %reset,1.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  br i1 %valid1,label %compute,label %bad
compute:
  %zero = fcmp oeq double %reset,0.0
  %one = fcmp oeq double %reset,1.0
  %legal = or i1 %zero,%one
  br i1 %legal,label %update,label %bad
update:
  %start = select i1 %one,double 0.5,double %prev
  %agreement = fmul double %gain,%last
  %same = fcmp ogt double %agreement,0.0
  %confirmed = and i1 %same,%zero
  %raw = fmul double %gain,8.0
  %lo = call double @llvm.maxnum.f64(double %raw,double -0.125)
  %bounded = call double @llvm.minnum.f64(double %lo,double 0.125)
  %step = select i1 %confirmed,double %bounded,double 0.0
  %next = fadd double %start,%step
  %floor = call double @llvm.maxnum.f64(double %next,double 0.0)
  %p = call double @llvm.minnum.f64(double %floor,double 1.0)
  %move = fsub double %p,%start
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %p,double %move)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
