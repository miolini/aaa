declare void @joint_moments(ptr,i64,i64,ptr,ptr,i64,i1)
@path = internal global [303 x [3 x i16]] zeroinitializer,align 64
@adj = internal global [454388 x float] zeroinitializer,align 64
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %initial = icmp eq i32 %argc,5
  %refit = icmp eq i32 %argc,6
  %args = or i1 %initial,%refit
  call void @require(i1 %args)
  %sw = call ptr @arg(ptr %argv,i64 2)
  %sh = call ptr @arg(ptr %argv,i64 3)
  %sn = call ptr @arg(ptr %argv,i64 4)
  %w = call i64 @decimal(ptr %sw)
  %h = call i64 @decimal(ptr %sh)
  %n = call i64 @decimal(ptr %sn)
  call void @benchmark_geometry(i64 %w,i64 %h,i64 %n,i64 0)
  %ref = call ptr @open(ptr %argv,i64 1,ptr @rb)
  %out = call ptr @fdopen(i32 1,ptr @wb)
  %hasout = icmp ne ptr %out,null
  call void @require(i1 %hasout)
  %a = mul i64 %w,%h
  %size = mul i64 %a,3
  br i1 %refit,label %init,label %start
init:
  %motion = call ptr @open(ptr %argv,i64 5,ptr @rb)
  %len = mul i64 %n,6
  call void @read_exact(ptr %motion,ptr @path,i64 %len)
  call void @finish(ptr %motion,i1 true)
  br label %start
start:
  br label %loop
loop:
  %i = phi i64 [0,%start],[%next,%loop]
  call void @read_exact(ptr %ref,ptr @plane,i64 %size)
  call void @joint_moments(ptr @plane,i64 %w,i64 %h,ptr @adj,ptr @path,i64 %i,i1 %refit)
  call void @write_exact(ptr %out,ptr @adj,i64 1817552)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %end,label %loop
end:
  call void @finish(ptr %ref,i1 true)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
