; Classify observed report ages in units of a feedback half life.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [12 x i8] c"%lf %lf %lf\00"
@out = private constant [37 x i8] c"%.12g %.12g %.12g %.12g %.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_now = alloca double
  %p_sentTime = alloca double
  %p_half = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]
  %prior = phi double [0.0,%entry],[%now,%emit]
  %seen1 = phi double [0.0,%entry],[%a1,%emit]
  %seen2 = phi double [0.0,%entry],[%b1,%emit]
  %seen8 = phi double [0.0,%entry],[%c1,%emit]
  %n = phi double [0.0,%entry],[%total,%emit]
  %mean = phi double [0.0,%entry],[%avg,%emit]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_now,ptr %p_sentTime,ptr %p_half)
  switch i32 %got,label %bad [ i32 -1,label %done i32 3,label %check ]
check:
  %now = load double,ptr %p_now
  %sentTime = load double,ptr %p_sentTime
  %half = load double,ptr %p_half
  %lo0 = fcmp oge double %now,0.0
  %hi0 = fcmp ole double %now,9007199254740991.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %sentTime,0.0
  %hi1 = fcmp ole double %sentTime,9007199254740991.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %half,1.0
  %hi2 = fcmp ole double %half,1000000000.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  br i1 %valid2,label %compute,label %bad
compute:
  %age = fsub double %now,%sentTime
  %causal = fcmp oge double %age,0.0
  %ordered = fcmp oge double %now,%prior
  %ok = and i1 %causal,%ordered
  br i1 %ok,label %record,label %bad
record:
  %unit = fdiv double %age,%half
  %le1 = fcmp ole double %unit,1.0
  %le2 = fcmp ole double %unit,2.0
  %le8 = fcmp ole double %unit,8.0
  %a = uitofp i1 %le1 to double
  %b = uitofp i1 %le2 to double
  %c = uitofp i1 %le8 to double
  %a1 = fadd double %seen1,%a
  %b1 = fadd double %seen2,%b
  %c1 = fadd double %seen8,%c
  %total = fadd double %n,1.0
  %mid = fsub double %b1,%a1
  %tail = fsub double %c1,%b1
  %expired = fsub double %total,%c1
  %delta = fsub double %age,%mean
  %inc = fdiv double %delta,%total
  %avg = fadd double %mean,%inc
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %age,double %avg,double %a1,double %mid,double %tail,double %expired)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
