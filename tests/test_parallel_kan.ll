declare void @analysis_basis(ptr,ptr,ptr,ptr,i64,i64)
@inputs = internal global [1212 x double] zeroinitializer
@basisBins = internal global [1212 x i64] zeroinitializer
@lefts = internal global [1212 x double] zeroinitializer
@rights = internal global [1212 x double] zeroinitializer

define internal void @assert_gpu(i1 %ok) {
  br i1 %ok,label %pass,label %bad
bad:
  call void @exit(i32 1)
  unreachable
pass:
  ret void
}

define internal void @check_basis(i64 %policy,i64 %n) {
entry:
  store i64 %policy,ptr @setting
  call void @analysis_basis(ptr @inputs,ptr @basisBins,ptr @lefts,ptr @rights,i64 %n,i64 %policy)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %x = call double @value(ptr @inputs,i64 %i)
  %b = call %JointBasis @joint_basis(double %x)
  %k = extractvalue %JointBasis %b,0
  %l = extractvalue %JointBasis %b,1
  %r = extractvalue %JointBasis %b,2
  %p = getelementptr i64,ptr @basisBins,i64 %i
  %g = load i64,ptr %p
  %a = call double @value(ptr @lefts,i64 %i)
  %d = call double @value(ptr @rights,i64 %i)
  %m = icmp eq i64 %k,%g
  %s = fcmp oeq double %l,%a
  %t = fcmp oeq double %r,%d
  call void @assert_gpu(i1 %m)
  call void @assert_gpu(i1 %s)
  call void @assert_gpu(i1 %t)
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%n
  br i1 %end,label %done,label %loop
done:
  ret void
}

define i32 @main() {
entry:
  call void @seed()
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %step = sub i64 %i,96
  %real = sitofp i64 %step to double
  %v = fmul double %real,0.0078125
  %p = getelementptr double,ptr @inputs,i64 %i
  store double %v,ptr %p
  %next = add i64 %i,1
  %end = icmp eq i64 %next,1212
  br i1 %end,label %done,label %loop
done:
  call void @check_basis(i64 0,i64 1212)
  call void @check_basis(i64 22,i64 1212)
  ret i32 0
}
