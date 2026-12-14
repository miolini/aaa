; Joint quality, encoder CPU percent, decoder CPU percent.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [12 x i8] c"%lf %lf %lf\00"
@out = private constant [16 x i8] c"%.12g %.12g %d\0A\00"
define i32 @main() {
entry:
  %p_q = alloca double
  %p_enc = alloca double
  %p_dec = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_q,ptr %p_enc,ptr %p_dec)
  switch i32 %got,label %bad [ i32 -1,label %done i32 3,label %check ]
check:
  %q = load double,ptr %p_q
  %enc = load double,ptr %p_enc
  %dec = load double,ptr %p_dec
  %lo0 = fcmp oge double %q,0.0
  %hi0 = fcmp ole double %q,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %enc,0.0
  %hi1 = fcmp ole double %enc,100.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %dec,0.0
  %hi2 = fcmp ole double %dec,100.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  br i1 %valid2,label %compute,label %bad
compute:
  %peak = call double @llvm.maxnum.f64(double %enc,double %dec)
  %allow = fcmp ole double %peak,30.0
  %cost = fdiv double %peak,300.0
  %factor = fsub double 1.0,%cost
  %net = fmul double %q,%factor
  %value = select i1 %allow,double %net,double 0.0
  %flag = zext i1 %allow to i32
  br label %emit
emit:
  %written = call i32 (ptr,...) @printf(ptr @out,double %value,double %peak,i32 %flag)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
