; One sided improvements of shared actions over the causal mixture.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [12 x i8] c"%lf %lf %lf\00"
@out = private constant [19 x i8] c"%.12g %.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_gain = alloca double
  %p_probability = alloca double
  %p_support = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]

  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_gain,ptr %p_probability,ptr %p_support)
  switch i32 %got,label %bad [ i32 -1,label %done i32 3,label %check ]
check:
  %gain = load double,ptr %p_gain
  %probability = load double,ptr %p_probability
  %support = load double,ptr %p_support
  %lo0 = fcmp oge double %gain,-1.0
  %hi0 = fcmp ole double %gain,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %probability,0.0
  %hi1 = fcmp ole double %probability,1.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %support,0.0
  %hi2 = fcmp ole double %support,1.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  br i1 %valid2,label %compute,label %bad
compute:
  %present = fcmp ogt double %support,0.0
  %u = select i1 %present,double %gain,double 0.0
  %mix = fmul double %probability,%u
  %toA = fneg double %mix
  %toB = fsub double %u,%mix
  %best = call double @llvm.maxnum.f64(double %toA,double %toB)
  %gap = call double @llvm.maxnum.f64(double %best,double 0.0)
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %toA,double %toB,double %gap)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
