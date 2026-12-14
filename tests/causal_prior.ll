; Publish forecast before observing a gain. Turnover shrinks old history toward neutrality.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [12 x i8] c"%lf %lf %lf\00"
@out = private constant [13 x i8] c"%.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_gain = alloca double
  %p_mass = alloca double
  %p_churn = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]
  %state = phi double [0.0,%entry],[%posterior,%emit]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_gain,ptr %p_mass,ptr %p_churn)
  switch i32 %got,label %bad [ i32 -1,label %done i32 3,label %check ]
check:
  %gain = load double,ptr %p_gain
  %mass = load double,ptr %p_mass
  %churn = load double,ptr %p_churn
  %lo0 = fcmp oge double %gain,-1.0
  %hi0 = fcmp ole double %gain,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %mass,0.0
  %hi1 = fcmp ole double %mass,1.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %churn,0.0
  %hi2 = fcmp ole double %churn,1.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  br i1 %valid2,label %compute,label %bad
compute:
  %retained = fsub double 1.0,%churn
  %prediction = fmul double %state,%retained
  %alpha = fmul double %mass,0.5
  %diff = fsub double %gain,%prediction
  %move = fmul double %alpha,%diff
  %value = fadd double %prediction,%move
  %missing = fcmp oeq double %mass,0.0
  %faded = fmul double %prediction,0.5
  %posterior = select i1 %missing,double %faded,double %value
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %prediction,double %posterior)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
