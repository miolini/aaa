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
  %status = select i1 %clip,i32 0,i32 1
  ret i32 %status
fail:
  ret i32 1
}
