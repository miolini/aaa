; Instrumentation for the single stream native decode driver only.
declare i32 @clock_gettime(i32,ptr)
declare i32 @dprintf(i32,ptr,...)
declare void @abort() noreturn
@service_audio = internal global i64 0
@service_fmt = private constant [49 x i8] c"service %lld %lld %lld %lld %lld %lld %lld %lld\0A\00"
define internal i64 @ticks() {
  %ts = alloca [2 x i64],align 8
  %rc = call i32 @clock_gettime(i32 1,ptr %ts)
  %ok = icmp eq i32 %rc,0
  br i1 %ok,label %read,label %fail
fail:
  call void @abort()
  unreachable
read:
  %ns = getelementptr i64,ptr %ts,i64 1
  %sec = load i64,ptr %ts
  %part = load i64,ptr %ns
  %whole = mul i64 %sec,1000000000
  %result = add i64 %whole,%part
  ret i64 %result
}
define internal void @service_emit(i64 %frame,i64 %bytes,i64 %t0,i64 %t1,i64 %t2,double %c0) {
  %end = call i64 @ticks()
  %c1 = call double @aaa_cpu_sec()
  %used = fsub double %c1,%c0
  %micro = fmul double %used,1.000000e+06
  %rounded = fadd double %micro,5.000000e-01
  %cpu = fptosi double %rounded to i64
  %input = sub i64 %t1,%t0
  %infer = sub i64 %t2,%t1
  %finish = sub i64 %end,%t2
  %total = sub i64 %end,%t0
  %audio = load i64,ptr @service_audio
  %written = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @service_fmt,i64 %frame,i64 %bytes,i64 %input,i64 %infer,i64 %audio,i64 %finish,i64 %total,i64 %cpu)
  ret void
}
