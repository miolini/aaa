; Collect exact sufficient statistics for the RGB spline skip from a
; reference and a full K100 decode. Fitting never opens the output stream.
declare void @color_observe(ptr, ptr, i64, ptr, ptr)
@src100 = internal global [24883200 x i8] zeroinitializer, align 64
@pairs = internal global [589824 x i64] zeroinitializer, align 64
@sums = internal global [2304 x i64] zeroinitializer, align 64

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,5
  call void @require(i1 %ok)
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
  call void @read_exact(ptr %ref,ptr @src100,i64 %size)
  call void @read_exact(ptr %base,ptr @plane,i64 %size)
  call void @color_observe(ptr @src100,ptr @plane,i64 %a,ptr @pairs,ptr @sums)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %end,label %loop
end:
  call void @finish(ptr %ref,i1 true)
  call void @finish(ptr %base,i1 true)
  %out = call ptr @fdopen(i32 1,ptr @wb)
  %hasout = icmp ne ptr %out,null
  call void @require(i1 %hasout)
  call void @write_exact(ptr %out,ptr @pairs,i64 4718592)
  call void @write_exact(ptr %out,ptr @sums,i64 18432)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
