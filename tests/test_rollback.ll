declare i32 @memcmp(ptr,ptr,i64)
define i32 @main() {
entry:
  %before = alloca [252 x double]
  %history = alloca [252 x double]
  store double 1.0,ptr @weights
  store double 2.0,ptr @velocity
  store double 64.0,ptr @hits
  store double 0.5,ptr @grad
  store double 1.0,ptr @steps
  %tail = getelementptr double,ptr @grad,i64 251
  %scale = getelementptr double,ptr @steps,i64 3
  store double 1.0,ptr %scale
  call void @llvm.memcpy.p0.p0.i64(ptr %before,ptr @weights,i64 2016,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %history,ptr @velocity,i64 2016,i1 false)
  store double 0x7FF8000000000000,ptr %tail
  %bad = call i1 @transaction(i64 4,double 0.25)
  %wr = call i32 @memcmp(ptr %before,ptr @weights,i64 2016)
  %vr = call i32 @memcmp(ptr %history,ptr @velocity,i64 2016)
  %both = or i32 %wr,%vr
  %corrupt = icmp ne i32 %both,0
  %invalid = or i1 %bad,%corrupt
  br i1 %invalid,label %fail,label %normal
normal:
  store double 0.0,ptr %tail
  %taken = call i1 @transaction(i64 4,double 0.25)
  %w = load double,ptr @weights
  %expected = fcmp oeq double %w,0.625
  %ok = and i1 %taken,%expected
  br i1 %ok,label %adaptive,label %fail
adaptive:
  store double 64.0,ptr %tail
  %count = call i64 @retry_fit(i64 4,double 0.25)
  %two = icmp eq i64 %count,2
  %value = load double,ptr @weights
  %exact = fcmp oeq double %value,0.46875
  %mass = load double,ptr @hits
  %once = fcmp oeq double %mass,64.0
  %vel = load double,ptr @velocity
  %fresh = fcmp oeq double %vel,1.25
  %result = and i1 %two,%exact
  %state = and i1 %once,%fresh
  %adaptiveOK = and i1 %result,%state
  store double 0x7FF0000000000000,ptr %tail
  %exhaust = call i64 @retry_fit(i64 4,double 0.25)
  %none = icmp eq i64 %exhaust,0
  %post = load double,ptr @velocity
  %preserved = fcmp oeq double %post,1.25
  %clean = and i1 %none,%preserved
  %all = and i1 %adaptiveOK,%clean
  %status = select i1 %all,i32 0,i32 1
  ret i32 %status
fail:
  ret i32 1
}
