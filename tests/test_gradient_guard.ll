; A stub records optimizer entry, so a late check cannot pass this test.
@buf = internal global [4096 x i32] zeroinitializer
@entered = internal global i32 1
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
declare void @trace_step(ptr,ptr,ptr,ptr,float,i64,i32)
declare i64 @strtol(ptr, ptr, i32)
define void @aaa10_adam_step(ptr %w,ptr %g,ptr %m,ptr %v,float %lr,i64 %step) {
  store i32 0, ptr @entered
  call void @llvm.memset.p0.i64(ptr %g, i8 0, i64 16384, i1 false)
  ret void
}
define i32 @main(i32 %argc,ptr %argv) {
  %has = icmp eq i32 %argc, 3
  br i1 %has, label %run, label %invalid
run:
  %pa = getelementptr ptr, ptr %argv, i64 1
  %pb = getelementptr ptr, ptr %argv, i64 2
  %a = load ptr, ptr %pa
  %b = load ptr, ptr %pb
  %i = call i64 @strtol(ptr %a, ptr null, i32 10)
  %val = call i64 @strtol(ptr %b, ptr null, i32 16)
  %in = icmp ult i64 %i, 4096
  br i1 %in, label %probe, label %invalid
probe:
  %word = trunc i64 %val to i32
  %p = getelementptr i32, ptr @buf, i64 %i
  store i32 %word, ptr %p
  call void @trace_step(ptr @buf, ptr @buf, ptr @buf, ptr @buf, float 0.5, i64 73, i32 9)
  %rc = load i32, ptr @entered
  ret i32 %rc
invalid:
  ret i32 2
}
