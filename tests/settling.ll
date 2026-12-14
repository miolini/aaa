; Consecutive rounds satisfying both strategy and utility tolerances. Missing reports break runs.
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
  %p_step = alloca double
  %p_gap = alloca double
  %p_support = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]
  %run = phi i64 [0,%entry],[%updated,%emit]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_step,ptr %p_gap,ptr %p_support)
  switch i32 %got,label %bad [ i32 -1,label %done i32 3,label %check ]
check:
  %step = load double,ptr %p_step
  %gap = load double,ptr %p_gap
  %support = load double,ptr %p_support
  %lo0 = fcmp oge double %step,-1.0
  %hi0 = fcmp ole double %step,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %gap,0.0
  %hi1 = fcmp ole double %gap,1.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %support,0.0
  %hi2 = fcmp ole double %support,1.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  br i1 %valid2,label %compute,label %bad
compute:
  %abs = call double @llvm.fabs.f64(double %step)
  %still = fcmp ole double %abs,1.0e-4
  %near = fcmp ole double %gap,1.0e-4
  %observed = fcmp ogt double %support,0.0
  %joint = and i1 %still,%near
  %ok = and i1 %joint,%observed
  %inc = add i64 %run,1
  %updated = select i1 %ok,i64 %inc,i64 0
  %stable = icmp uge i64 %updated,8
  %count = uitofp i64 %updated to double
  %ready = uitofp i1 %stable to double
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %count,double %ready)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
