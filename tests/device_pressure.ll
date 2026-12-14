; Project CPU demand at a common frame cadence. Inputs are system CPU percent, measured FPS and requested FPS.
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
  %p_cpu = alloca double
  %p_fps = alloca double
  %p_goal = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]

  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_cpu,ptr %p_fps,ptr %p_goal)
  switch i32 %got,label %bad [ i32 -1,label %done i32 3,label %check ]
check:
  %cpu = load double,ptr %p_cpu
  %fps = load double,ptr %p_fps
  %goal = load double,ptr %p_goal
  %lo0 = fcmp oge double %cpu,0.0
  %hi0 = fcmp ole double %cpu,100.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %fps,0.0
  %hi1 = fcmp ole double %fps,1000000.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %goal,0.0
  %hi2 = fcmp ole double %goal,1000000.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  br i1 %valid2,label %compute,label %bad
compute:
  %a = fcmp ogt double %fps,1.0e-6
  %b = fcmp ogt double %goal,0.0
  %ok = and i1 %a,%b
  br i1 %ok,label %project,label %bad
project:
  %service = fdiv double %goal,%fps
  %projected = fmul double %cpu,%service
  %pressure = fdiv double %projected,30.0
  %over = fcmp ogt double %pressure,1.0
  %slow = fcmp ogt double %service,1.0
  %miss = or i1 %over,%slow
  %badness = uitofp i1 %miss to double
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %pressure,double %service,double %badness)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
