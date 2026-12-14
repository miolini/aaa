; Reprice the VMAF and NEG component at decision time. Use equal emphasis once the new policy expires.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [24 x i8] c"%lf %lf %lf %lf %lf %lf\00"
@out = private constant [19 x i8] c"%.12g %.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_v = alloca double
  %p_neg = alloca double
  %p_old = alloca double
  %p_now = alloca double
  %p_expiry = alloca double
  %p_requested = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]

  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_v,ptr %p_neg,ptr %p_old,ptr %p_now,ptr %p_expiry,ptr %p_requested)
  switch i32 %got,label %bad [ i32 -1,label %done i32 6,label %check ]
check:
  %v = load double,ptr %p_v
  %neg = load double,ptr %p_neg
  %old = load double,ptr %p_old
  %now = load double,ptr %p_now
  %expiry = load double,ptr %p_expiry
  %requested = load double,ptr %p_requested
  %lo0 = fcmp oge double %v,-1000.0
  %hi0 = fcmp ole double %v,1000.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %neg,-1000.0
  %hi1 = fcmp ole double %neg,1000.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %old,0.0
  %hi2 = fcmp ole double %old,1.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  %lo3 = fcmp oge double %now,0.0
  %hi3 = fcmp ole double %now,9007199254740991.0
  %range3 = and i1 %lo3,%hi3
  %valid3 = and i1 %range3,%valid2
  %lo4 = fcmp oge double %expiry,0.0
  %hi4 = fcmp ole double %expiry,9007199254740991.0
  %range4 = and i1 %lo4,%hi4
  %valid4 = and i1 %range4,%valid3
  %lo5 = fcmp oge double %requested,0.0
  %hi5 = fcmp ole double %requested,1.0
  %range5 = and i1 %lo5,%hi5
  %valid5 = and i1 %range5,%valid4
  br i1 %valid5,label %compute,label %bad
compute:
  %fresh = fcmp olt double %now,%expiry
  %weight = select i1 %fresh,double %requested,double 0.5
  %vl = call double @llvm.maxnum.f64(double %v,double 0.0)
  %vh = call double @llvm.minnum.f64(double %vl,double 100.0)
  %nl = call double @llvm.maxnum.f64(double %neg,double 0.0)
  %nh = call double @llvm.minnum.f64(double %nl,double 100.0)
  %d = fsub double %vh,%nh
  %delta = fmul double %d,%weight
  %ref = fmul double %d,%old
  %active = fadd double %nh,%delta
  %previous = fadd double %nh,%ref
  %score = fdiv double %active,100.0
  %legacy = fdiv double %previous,100.0
  %changed = fcmp one double %weight,%old
  %flag = uitofp i1 %changed to double
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %score,double %legacy,double %flag)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
