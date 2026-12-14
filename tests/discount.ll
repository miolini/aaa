; Age and half life in the same units. Ignore feedback older than eight half lives.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [16 x i8] c"%lf %lf %lf %lf\00"
@out = private constant [13 x i8] c"%.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_delta = alloca double
  %p_weight = alloca double
  %p_age = alloca double
  %p_half = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]

  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_delta,ptr %p_weight,ptr %p_age,ptr %p_half)
  switch i32 %got,label %bad [ i32 -1,label %done i32 4,label %check ]
check:
  %delta = load double,ptr %p_delta
  %weight = load double,ptr %p_weight
  %age = load double,ptr %p_age
  %half = load double,ptr %p_half
  %lo0 = fcmp oge double %delta,-1.0
  %hi0 = fcmp ole double %delta,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %weight,0.0
  %hi1 = fcmp ole double %weight,1.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %age,0.0
  %hi2 = fcmp ole double %age,1000000000.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  %lo3 = fcmp oge double %half,1.0
  %hi3 = fcmp ole double %half,1000000000.0
  %range3 = and i1 %lo3,%hi3
  %valid3 = and i1 %range3,%valid2
  br i1 %valid3,label %compute,label %bad
compute:
  %elapsed = fdiv double %age,%half
  %old = fcmp ogt double %elapsed,8.0
  %negative = fneg double %elapsed
  %factor = call double @llvm.exp2.f64(double %negative)
  %product = fmul double %weight,%factor
  %outw = select i1 %old,double 0.0,double %product
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %delta,double %outw)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
