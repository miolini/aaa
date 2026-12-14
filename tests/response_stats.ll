; Running weighted action difference, effective sample count and estimated standard error.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [8 x i8] c"%lf %lf\00"
@out = private constant [19 x i8] c"%.12g %.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_delta = alloca double
  %p_weight = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]
  %total = phi double [0.0,%entry],[%w,%emit]
  %squares = phi double [0.0,%entry],[%ss,%emit]
  %mean = phi double [0.0,%entry],[%m,%emit]
  %m2 = phi double [0.0,%entry],[%v,%emit]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_delta,ptr %p_weight)
  switch i32 %got,label %bad [ i32 -1,label %done i32 2,label %check ]
check:
  %delta = load double,ptr %p_delta
  %weight = load double,ptr %p_weight
  %lo0 = fcmp oge double %delta,-1.0
  %hi0 = fcmp ole double %delta,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %weight,0.0
  %hi1 = fcmp ole double %weight,1.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  br i1 %valid1,label %compute,label %bad
compute:
  %w = fadd double %total,%weight
  %positive = fcmp ogt double %w,0.0
  %safe = select i1 %positive,double %w,double 1.0
  %ws = fmul double %weight,%weight
  %ss = fadd double %squares,%ws
  %den = select i1 %positive,double %ss,double 1.0
  %ratio = fdiv double %weight,%safe
  %diff = fsub double %delta,%mean
  %motion = fmul double %ratio,%diff
  %m = fadd double %mean,%motion
  %tail = fsub double %delta,%m
  %cross = fmul double %tail,%diff
  %term = fmul double %weight,%cross
  %v = fadd double %m2,%term
  %square = fmul double %w,%w
  %count = fdiv double %square,%den
  %df = fsub double %count,1.0
  %known = fcmp ogt double %df,1.0e-12
  %divisor = select i1 %known,double %df,double 1.0
  %pop = fdiv double %v,%safe
  %scaled = fdiv double %pop,%divisor
  %var = call double @llvm.maxnum.f64(double %scaled,double 0.0)
  %se = call double @llvm.sqrt.f64(double %var)
  %error = select i1 %known,double %se,double 1.0
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %m,double %count,double %error)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
