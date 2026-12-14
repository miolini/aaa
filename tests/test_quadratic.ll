; Quadratic control coefficients j^2 give t^2+t+1/2 on every span.
define i32 @main() {
entry:
  %buf = alloca double
  br label %init
init:
  %i = phi i64 [0,%entry],[%in,%init]
  %n = mul i64 %i,%i
  %v = uitofp i64 %n to double
  %p = getelementptr double,ptr @weights,i64 %i
  store double %v,ptr %p
  %in = add i64 %i,1
  %ready = icmp eq i64 %in,9
  br i1 %ready,label %sample,label %init
sample:
  %j = phi i64 [0,%init],[%next,%advance]
  %a = uitofp i64 %j to double
  %t = fdiv double %a,1024.0
  %x = fdiv double %t,0.875
  store double 0.0,ptr %buf
  call void @quadratic(i64 0,double %x,ptr %buf,ptr null,i1 false)
  %got = load double,ptr %buf
  %sq = fmul double %t,%t
  %sum = fadd double %sq,%t
  %want = fadd double %sum,0.5
  %diff = fsub double %want,%got
  %error = call double @llvm.fabs.f64(double %diff)
  %ok = fcmp olt double %error,1.0e-12
  br i1 %ok,label %advance,label %fail
advance:
  %next = add i64 %j,1
  %end = icmp eq i64 %j,7168
  br i1 %end,label %done,label %sample
done:
  ret i32 0
fail:
  ret i32 1
}
