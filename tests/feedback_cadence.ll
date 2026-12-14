; Aggregate p90 report latency in seconds and mass. Increase quickly and release conservatively.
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
  %p_delay = alloca double
  %p_mass = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]
  %prev = phi double [0.1,%entry],[%next,%emit]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_delay,ptr %p_mass)
  switch i32 %got,label %bad [ i32 -1,label %done i32 2,label %check ]
check:
  %delay = load double,ptr %p_delay
  %mass = load double,ptr %p_mass
  %lo0 = fcmp oge double %delay,0.0
  %hi0 = fcmp ole double %delay,10000.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %mass,0.0
  %hi1 = fcmp ole double %mass,1000000000.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  br i1 %valid1,label %compute,label %bad
compute:
  %seen = fcmp ogt double %mass,0.0
  %guard = fmul double %delay,1.25
  %lower = call double @llvm.maxnum.f64(double %guard,double 0.032)
  %target = call double @llvm.minnum.f64(double %lower,double 1.0)
  %grow = fcmp ogt double %target,%prev
  %alpha = select i1 %grow,double 0.75,double 0.25
  %distance = fsub double %target,%prev
  %step = fmul double %distance,%alpha
  %candidate = fadd double %prev,%step
  %next = select i1 %seen,double %candidate,double %prev
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %prev,double %next)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
