; Interpolate a joint byte reservation between measured over and under budget encodes. Keep both sides reachable.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.fabs.f64(double)
declare double @llvm.sqrt.f64(double)
@in = private constant [20 x i8] c"%lf %lf %lf %lf %lf\00"
@out = private constant [13 x i8] c"%.12g %.12g\0A\00"
define i32 @main() {
entry:
  %p_target = alloca double
  %p_lo = alloca double
  %p_large = alloca double
  %p_hi = alloca double
  %p_small = alloca double
  br label %loop
loop:
  %empty = phi i32 [1,%entry],[0,%emit]

  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %p_target,ptr %p_lo,ptr %p_large,ptr %p_hi,ptr %p_small)
  switch i32 %got,label %bad [ i32 -1,label %done i32 5,label %check ]
check:
  %target = load double,ptr %p_target
  %lo = load double,ptr %p_lo
  %large = load double,ptr %p_large
  %hi = load double,ptr %p_hi
  %small = load double,ptr %p_small
  %lo0 = fcmp oge double %target,1.0
  %hi0 = fcmp ole double %target,1000000000000.0
  %range0 = and i1 %lo0,%hi0
  %valid0 = and i1 %range0,true
  %lo1 = fcmp oge double %lo,0.0
  %hi1 = fcmp ole double %lo,1000000000.0
  %range1 = and i1 %lo1,%hi1
  %valid1 = and i1 %range1,%valid0
  %lo2 = fcmp oge double %large,1.0
  %hi2 = fcmp ole double %large,1000000000000.0
  %range2 = and i1 %lo2,%hi2
  %valid2 = and i1 %range2,%valid1
  %lo3 = fcmp oge double %hi,0.0
  %hi3 = fcmp ole double %hi,1000000000.0
  %range3 = and i1 %lo3,%hi3
  %valid3 = and i1 %range3,%valid2
  %lo4 = fcmp oge double %small,1.0
  %hi4 = fcmp ole double %small,1000000000000.0
  %range4 = and i1 %lo4,%hi4
  %valid4 = and i1 %range4,%valid3
  br i1 %valid4,label %compute,label %bad
compute:
  %over = fcmp ogt double %large,%target
  %under = fcmp olt double %small,%target
  %bracket = and i1 %over,%under
  %width = fsub double %hi,%lo
  %room = fcmp oge double %width,2.0
  %a = and i1 %room,%bracket
  %ft = call double @llvm.floor.f64(double %target)
  %fl = call double @llvm.floor.f64(double %lo)
  %fh = call double @llvm.floor.f64(double %hi)
  %fb = call double @llvm.floor.f64(double %large)
  %fs = call double @llvm.floor.f64(double %small)
  %t = fcmp oeq double %ft,%target
  %l = fcmp oeq double %fl,%lo
  %h = fcmp oeq double %fh,%hi
  %b = fcmp oeq double %fb,%large
  %s = fcmp oeq double %fs,%small
  %ints = and i1 %t,%l
  %ints1 = and i1 %h,%b
  %ints2 = and i1 %ints,%ints1
  %ints3 = and i1 %ints2,%s
  %ok = and i1 %a,%ints3
  br i1 %ok,label %predict,label %bad
predict:
  %gap = fsub double %large,%small
  %excess = fsub double %large,%target
  %slope = fdiv double %gap,%width
  %proposal = fdiv double %excess,%slope
  %guard = fmul double %width,0.125
  %limit = fsub double %width,%guard
  %min = call double @llvm.maxnum.f64(double %guard,double %proposal)
  %bounded = call double @llvm.minnum.f64(double %min,double %limit)
  %ceil = call double @llvm.ceil.f64(double %bounded)
  %last = fsub double %width,1.0
  %offset = call double @llvm.minnum.f64(double %ceil,double %last)
  %reserve = fadd double %lo,%offset
  br label %emit
emit:

  %written = call i32 (ptr,...) @printf(ptr @out,double %reserve,double %offset)
  %sent = icmp sgt i32 %written,0
  br i1 %sent,label %loop,label %bad
done:
  ret i32 %empty
bad:
  ret i32 1
}
