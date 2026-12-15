declare void @field_gradient(ptr,ptr,i64,i64,i64,i64,ptr,ptr,ptr)
@ref = internal global [24883200 x i8] zeroinitializer,align 64
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %args = icmp eq i32 %argc,5
  call void @require(i1 %args)
  %sw = call ptr @arg(ptr %argv,i64 2)
  %sh = call ptr @arg(ptr %argv,i64 3)
  %sn = call ptr @arg(ptr %argv,i64 4)
  %w = call i64 @atol(ptr %sw)
  %h = call i64 @atol(ptr %sh)
  %n = call i64 @atol(ptr %sn)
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
  call void @read_exact(ptr %ref,ptr @ref,i64 %size)
  call void @read_exact(ptr %base,ptr @plane,i64 %size)
  call void @field_gradient(ptr @ref,ptr @plane,i64 %w,i64 %h,i64 %i,i64 %n,ptr @grad,ptr @mass,ptr @target)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %end,label %loop
end:
  call void @finish(ptr %ref,i1 true)
  call void @finish(ptr %base,i1 true)
  %out = call ptr @fdopen(i32 1,ptr @wb)
  %hasout = icmp ne ptr %out,null
  call void @require(i1 %hasout)
  call void @write_exact(ptr %out,ptr @grad,i64 72000)
  call void @write_exact(ptr %out,ptr @mass,i64 72000)
  call void @write_exact(ptr %out,ptr @target,i64 6060)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
