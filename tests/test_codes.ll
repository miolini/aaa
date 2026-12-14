define i32 @main() {
entry:
  %z = alloca [3 x double]
  %d = alloca [3 x double]
  store i1 true,ptr @quant_live
  store i64 26,ptr @setting
  br label %loop
loop:
  %k = phi i8 [0,%entry],[%next,%advance]
  call void @unpack(i8 %k,ptr %z,double 0.25)
  call void @wire(i64 0,i64 0,ptr %z,ptr %d,i1 false)
  %read = load i8,ptr @words
  %ok = icmp eq i8 %read,%k
  br i1 %ok,label %advance,label %fail
advance:
  %next = add i8 %k,1
  %end = icmp eq i8 %next,27
  br i1 %end,label %check,label %loop
check:
  %a = call double @straight(double -1.0,i64 26)
  %b = call double @straight(double 1.01,i64 26)
  %c = call double @straight(double 0.99,i64 26)
  %u = fcmp oeq double %a,0.0
  %v = fcmp oeq double %b,0.0
  %w = fcmp oeq double %c,1.0
  %both = and i1 %u,%v
  %clip = and i1 %both,%w
  %randomok = call i1 @sample_rounding()
  %random = and i1 %clip,%randomok
  store i64 64,ptr @cycles
  store i64 31,ptr @cycle
  %hard = call double @relaxation(i64 28)
  store i1 false,ptr @reporting
  %middle = call double @relaxation(i64 28)
  store i64 63,ptr @cycle
  %last = call double @relaxation(i64 28)
  %sumsoft = fadd double %last,%hard
  %zero = fcmp oeq double %sumsoft,0.0
  %half = fcmp oeq double %middle,0.5
  %softok = and i1 %zero,%half
  %soft = and i1 %random,%softok
  store i64 29,ptr @setting
  %far = getelementptr double,ptr %z,i64 2
  store double 5.0,ptr %far
  call void @wire(i64 0,i64 0,ptr %z,ptr %d,i1 false)
  %byte = load i8,ptr @words
  %field = lshr i8 %byte,5
  %three = icmp eq i8 %field,3
  store double 0.0,ptr %far
  call void @receive(i8 %byte,ptr %z,i8 0,i64 29)
  %x = load double,ptr %far
  %exact = fcmp oeq double %x,5.0
  %scaleok = and i1 %three,%exact
  %scale = and i1 %soft,%scaleok
  %status = select i1 %scale,i32 0,i32 1
  ret i32 %status
fail:
  ret i32 1
}

define internal i1 @sample_rounding() {
entry:
  store i64 1048576,ptr @cycles
  store i1 false,ptr @reporting
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %sum = phi double [0.0,%entry],[%total,%loop]
  store i64 %i,ptr @cycle
  %q = call double @choose(double -0.25,i64 2,i64 1,i64 27)
  %total = fadd double %sum,%q
  %next = add i64 %i,1
  %done = icmp eq i64 %next,65536
  br i1 %done,label %verify,label %loop
verify:
  %error = fadd double %total,16384.0
  %abs = call double @llvm.fabs.f64(double %error)
  %sample = fcmp olt double %abs,512.0
  store i1 true,ptr @reporting
  %test = call double @choose(double -0.25,i64 2,i64 1,i64 27)
  %exact = fcmp oeq double %test,0.0
  %ok = and i1 %sample,%exact
  ret i1 %ok
}
