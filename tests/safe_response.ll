; Shrink the directional gain by two estimated standard errors.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [12 x i8] c"%lf %lf %lf\00"
@out = private constant [7 x i8] c"%.12g\0A\00"
define i32 @main() {
entry:
  %p_mean = alloca double
  %p_count = alloca double
  %p_err = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]

  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_mean,ptr %p_count,ptr %p_err)
  switch i32 %got,label %bad [ i32 -1,label %done i32 3,label %check ]
check:
  %mean = load double,ptr %p_mean
  %count = load double,ptr %p_count
  %err = load double,ptr %p_err
  %lo0 = fcmp oge double %mean,-1.0
  %hi0 = fcmp ole double %mean,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %count,0.0
  %hi1 = fcmp ole double %count,1000000000.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %err,0.0
  %hi2 = fcmp ole double %err,2.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  br i1 %valid2,label %compute,label %bad
compute:
  %support = fcmp oge double %count,2.0
  %radius = fmul double %err,2.0
  %mag = call double @llvm.fabs.f64(double %mean)
  %outside = fsub double %mag,%radius
  %positive = call double @llvm.maxnum.f64(double %outside,double 0.0)
  %neg = fneg double %positive
  %reverse = fcmp olt double %mean,0.0
  %signed = select i1 %reverse,double %neg,double %positive
  %gain = select i1 %support,double %signed,double 0.0
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %gain)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
