declare void @kn_reduce(ptr,ptr,ptr,i64,i64)
declare i32 @memcmp(ptr,ptr,i64)
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1)
declare void @exit(i32) noreturn
@words = internal global [303 x i8] zeroinitializer
@dy = internal global [2727 x double] zeroinitializer
@ref = internal global [81 x double] zeroinitializer
@out = internal global [81 x double] zeroinitializer

define internal void @equal(ptr %a,ptr %b,i64 %bytes) {
  %d = call i32 @memcmp(ptr %a,ptr %b,i64 %bytes)
  %ok = icmp eq i32 %d,0
  br i1 %ok,label %done,label %fail
fail:
  call void @exit(i32 1)
  unreachable
done:
  ret void
}
define internal void @add(ptr %p,i64 %i,double %v) {
  %a = getelementptr double,ptr %p,i64 %i
  %b = load double,ptr %a
  %c = fadd double %b,%v
  store double %c,ptr %a
  ret void
}
; Scatter the gradient in observation order, consuming low trits first.
define internal void @reduce_case(i64 %frames,i64 %cols) {
entry:
  call void @llvm.memset.p0.i64(ptr @ref,i8 0,i64 648,i1 false)
  call void @llvm.memset.p0.i64(ptr @out,i8 0,i64 648,i1 false)
  %limit = mul i64 %frames,%cols
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%inc,%advance]
  %end = icmp eq i64 %i,%limit
  br i1 %end,label %check,label %sample
sample:
  %f = udiv i64 %i,%cols
  %c = urem i64 %i,%cols
  %pos = mul i64 %f,9
  %j = add i64 %pos,%c
  %w = urem i64 %f,55
  %b = trunc i64 %w to i8
  %p = getelementptr i8,ptr @words,i64 %f
  store i8 %b,ptr %p
  %v = urem i64 %i,41
  %vs = sub i64 %v,20
  %s = sitofp i64 %vs to double
  %y = fdiv double %s,7.0
  %a = getelementptr double,ptr @dy,i64 %j
  store double %y,ptr %a
  %skip = icmp eq i64 %w,54
  br i1 %skip,label %advance,label %scatter
scatter:
  %axis = phi i64 [2,%sample],[%dec,%scatter]
  %code = phi i64 [%w,%sample],[%hi,%scatter]
  %base = mul i64 %axis,%cols
  %edge = add i64 %base,%c
  %table = getelementptr [3 x double],ptr @ref,i64 %edge
  %trit = urem i64 %code,3
  %low = icmp eq i64 %trit,0
  %high = icmp eq i64 %trit,2
  %l = select i1 %low,i64 0,i64 1
  %r = add i64 %l,1
  %frac = select i1 %high,double 0.25,double 0.0
  %right = select i1 %low,double 0.75,double %frac
  %left = fsub double 1.0,%right
  %u = fmul double %y,%left
  %t = fmul double %y,%right
  call void @add(ptr %table,i64 %l,double %u)
  call void @add(ptr %table,i64 %r,double %t)
  %hi = udiv i64 %code,3
  %dec = sub i64 %axis,1
  %last = icmp eq i64 %axis,0
  br i1 %last,label %advance,label %scatter
advance:
  %inc = add i64 %i,1
  br label %loop
check:
  call void @kn_reduce(ptr @words,ptr @dy,ptr @out,i64 %frames,i64 %cols)
  call void @equal(ptr @ref,ptr @out,i64 648)
  call void @kn_reduce(ptr @words,ptr @dy,ptr @out,i64 %frames,i64 %cols)
  call void @equal(ptr @ref,ptr @out,i64 648)
  ret void
}
define i32 @main() {
  call void @reduce_case(i64 0,i64 9)
  call void @reduce_case(i64 300,i64 7)
  call void @reduce_case(i64 300,i64 8)
  call void @reduce_case(i64 303,i64 9)
  ret i32 0
}
