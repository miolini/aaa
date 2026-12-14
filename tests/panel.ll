; One reporting window. Keep a dynamically sized array of value and mass.
%Pair = type { double, double }
declare ptr @realloc(ptr,i64)
declare void @free(ptr)
declare void @qsort(ptr,i64,i64,ptr)
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.fabs.f64(double)
@in = private constant [8 x i8] c"%lf %lf\00"
@out = private constant [31 x i8] c"%.12g %.12g %.12g %.12g %.12g\0A\00"
define private i32 @order(ptr %a,ptr %b) {
  %x = load double,ptr %a
  %y = load double,ptr %b
  %lt = fcmp olt double %x,%y
  %gt = fcmp ogt double %x,%y
  %lo = zext i1 %lt to i32
  %hi = zext i1 %gt to i32
  %r = sub i32 %hi,%lo
  ret i32 %r
}
define private double @quantile(ptr %a,i64 %n,double %target) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %sum = phi double [0.0,%entry],[%s,%loop]
  %p = getelementptr %Pair,ptr %a,i64 %i
  %q = getelementptr %Pair,ptr %p,i64 0,i32 1
  %w = load double,ptr %q
  %s = fadd double %sum,%w
  %hit = fcmp oge double %s,%target
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%n
  %stop = or i1 %hit,%end
  br i1 %stop,label %done,label %loop
done:
  %v = load double,ptr %p
  ret double %v
}
define i32 @main() {
entry:
  %pv = alloca double
  %pw = alloca double
  br label %read
read:
  %a = phi ptr [null,%entry],[%base,%put],[%a,%valid]
  %cap = phi i64 [0,%entry],[%limit,%put],[%cap,%valid]
  %n = phi i64 [0,%entry],[%next,%put],[%n,%valid]
  %total = phi double [0.0,%entry],[%mass,%put],[%total,%valid]
  %sum = phi double [0.0,%entry],[%s,%put],[%sum,%valid]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %pv,ptr %pw)
  switch i32 %got,label %fail [i32 -1,label %finish i32 2,label %check]
check:
  %x = load double,ptr %pv
  %w = load double,ptr %pw
  %abs = call double @llvm.fabs.f64(double %x)
  %vok = fcmp ole double %abs,1.0
  %lo = fcmp oge double %w,0.0
  %hi = fcmp ole double %w,1.0
  %wok = and i1 %lo,%hi
  %ok = and i1 %vok,%wok
  br i1 %ok,label %valid,label %fail
valid:
  %missing = fcmp oeq double %w,0.0
  br i1 %missing,label %read,label %reserve
reserve:
  %full = icmp eq i64 %n,%cap
  br i1 %full,label %grow,label %put
grow:
  %safe = icmp ult i64 %cap,36028797018963968
  br i1 %safe,label %allocate,label %fail
allocate:
  %twice = shl i64 %cap,1
  %size = add i64 %twice,16
  %bytes = shl i64 %size,4
  %mem = call ptr @realloc(ptr %a,i64 %bytes)
  %oom = icmp eq ptr %mem,null
  br i1 %oom,label %fail,label %put
put:
  %base = phi ptr [%mem,%allocate],[%a,%reserve]
  %limit = phi i64 [%size,%allocate],[%cap,%reserve]
  %p = getelementptr %Pair,ptr %base,i64 %n
  %q = getelementptr %Pair,ptr %p,i64 0,i32 1
  store double %x,ptr %p
  store double %w,ptr %q
  %mass = fadd double %total,%w
  %term = fmul double %w,%x
  %s = fadd double %sum,%term
  %next = add i64 %n,1
  br label %read
finish:
  %empty = icmp eq i64 %n,0
  br i1 %empty,label %fail,label %calc
calc:
  call void @qsort(ptr %a,i64 %n,i64 16,ptr @order)
  %t1 = fmul double %total,0.1
  %t5 = fmul double %total,0.5
  %t9 = fmul double %total,0.9
  %low = call double @quantile(ptr %a,i64 %n,double %t1)
  %mid = call double @quantile(ptr %a,i64 %n,double %t5)
  %high = call double @quantile(ptr %a,i64 %n,double %t9)
  %mean = fdiv double %sum,%total
  %outn = call i32 (ptr,...) @printf(ptr @out,double %low,double %mid,double %high,double %mean,double %total)
  call void @free(ptr %a)
  %error = icmp slt i32 %outn,0
  %rc = zext i1 %error to i32
  ret i32 %rc
fail:
  call void @free(ptr %a)
  ret i32 1
}
