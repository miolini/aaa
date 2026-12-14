; Online phi correlation for synchronized binary stall events. Missing pairs are excluded.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [8 x i8] c"%lf %lf\00"
@out = private constant [31 x i8] c"%.12g %.12g %.12g %.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_left = alloca double
  %p_right = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]
  %count = phi double [0.0,%entry],[%n,%emit]
  %prevX = phi double [0.0,%entry],[%sx,%emit]
  %prevY = phi double [0.0,%entry],[%sy,%emit]
  %prevPair = phi double [0.0,%entry],[%both,%emit]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_left,ptr %p_right)
  switch i32 %got,label %bad [ i32 -1,label %done i32 2,label %check ]
check:
  %left = load double,ptr %p_left
  %right = load double,ptr %p_right
  %lo0 = fcmp oge double %left,-1.0
  %hi0 = fcmp ole double %left,1.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %right,-1.0
  %hi1 = fcmp ole double %right,1.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  br i1 %valid1,label %compute,label %bad
compute:
  %l = call double @llvm.round.f64(double %left)
  %r = call double @llvm.round.f64(double %right)
  %a = fcmp oeq double %left,%l
  %b = fcmp oeq double %right,%r
  %valid = and i1 %a,%b
  br i1 %valid,label %update,label %bad
update:
  %ok1 = fcmp oge double %l,0.0
  %ok2 = fcmp oge double %r,0.0
  %pair = and i1 %ok1,%ok2
  %inc = uitofp i1 %pair to double
  %x = select i1 %pair,double %l,double 0.0
  %y = select i1 %pair,double %r,double 0.0
  %xy = fmul double %x,%y
  %n = fadd double %count,%inc
  %sx = fadd double %prevX,%x
  %sy = fadd double %prevY,%y
  %both = fadd double %prevPair,%xy
  %missX = fsub double %n,%sx
  %missY = fsub double %n,%sy
  %num = fmul double %both,%n
  %product = fmul double %sx,%sy
  %cov = fsub double %num,%product
  %rest = fmul double %missX,%missY
  %sq = fmul double %product,%rest
  %norm = call double @llvm.sqrt.f64(double %sq)
  %defined = fcmp ogt double %norm,0.0
  %safe = select i1 %defined,double %norm,double 1.0
  %phi = fdiv double %cov,%safe
  %supported = uitofp i1 %defined to double
  %enough = fcmp oge double %n,8.0
  %positive = fcmp oge double %phi,0.5
  %warn = and i1 %enough,%positive
  %alert = uitofp i1 %warn to double
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %n,double %both,double %phi,double %supported,double %alert)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
