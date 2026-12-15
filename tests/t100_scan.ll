; Retain full plane observations only in the encoder workspace.
declare void @t100_observe(ptr,ptr,i64,i64,ptr,i64)
@src100 = internal global [24883200 x i8] zeroinitializer, align 64
@obs = internal global [5454000 x float] zeroinitializer, align 64
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,5
  call void @require(i1 %ok)
  %sw = call ptr @arg(ptr %argv,i64 2)
  %sh = call ptr @arg(ptr %argv,i64 3)
  %sn = call ptr @arg(ptr %argv,i64 4)
  %w = call i64 @decimal(ptr %sw)
  %h = call i64 @decimal(ptr %sh)
  %n = call i64 @decimal(ptr %sn)
  call void @geometry(i64 %w,i64 %h,i64 %n)
  %ref = call ptr @open(ptr %argv,i64 1,ptr @rb)
  %base = call ptr @fdopen(i32 0,ptr @rb)
  %hasbase = icmp ne ptr %base,null
  call void @require(i1 %hasbase)
  %a = mul i64 %w,%h
  %size = mul i64 %a,3
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  call void @read_exact(ptr %ref,ptr @src100,i64 %size)
  call void @read_exact(ptr %base,ptr @plane,i64 %size)
  call void @t100_observe(ptr @src100,ptr @plane,i64 %w,i64 %h,ptr @obs,i64 %i)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %end,label %loop
end:
  call void @finish(ptr %ref,i1 true)
  call void @finish(ptr %base,i1 true)
  %out = call ptr @fdopen(i32 1,ptr @wb)
  %hasout = icmp ne ptr %out,null
  call void @require(i1 %hasout)
  call void @write_exact(ptr %out,ptr @obs,i64 21816000)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
