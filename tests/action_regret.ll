; Full information, two action regret matching. Inputs are ordered
; utility differences after enforcing the wire constraint.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.fabs.f64(double)
@in = private constant [4 x i8] c"%lf\00"
@out = private constant [30 x i8] c"%lld %.12g %.12g %.12g %.12g\0A\00"
define i32 @main() {
entry:
  %d = alloca double
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%update]
  %ra = phi double [0.0,%entry],[%a,%update]
  %rb = phi double [0.0,%entry],[%b,%update]
  ; Select before observing the new difference, retaining negative debt.
  %x = call double @llvm.maxnum.f64(double %ra,double 0.0)
  %y = call double @llvm.maxnum.f64(double %rb,double 0.0)
  %sum = fadd double %x,%y
  %reset = fcmp oeq double %sum,0.0
  %den = select i1 %reset,double 1.0,double %sum
  %share = fdiv double %y,%den
  %p = select i1 %reset,double 0.5,double %share
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %d)
  switch i32 %got,label %bad [ i32 -1,label %done i32 1,label %check ]
check:
  %d0 = load double,ptr %d
  %abs = call double @llvm.fabs.f64(double %d0)
  %ok = fcmp ole double %abs,1.0
  br i1 %ok,label %update,label %bad
update:
  %paid = fmul double %p,%d0
  %missed = fsub double %d0,%paid
  %a = fsub double %ra,%paid
  %b = fadd double %rb,%missed
  %best = call double @llvm.maxnum.f64(double %a,double %b)
  %positive = call double @llvm.maxnum.f64(double %best,double 0.0)
  %next = add i64 %i,1
  %count = uitofp i64 %next to double
  %average = fdiv double %positive,%count
  %n = call i32 (ptr,...) @printf(ptr @out,i64 %next,double %p,double %a,double %b,double %average)
  %sent = icmp sgt i32 %n,0
  br i1 %sent,label %loop,label %bad
done:
  %empty = icmp eq i64 %i,0
  %rc = zext i1 %empty to i32
  ret i32 %rc
bad:
  ret i32 1
}
