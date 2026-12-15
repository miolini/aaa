declare i32 @fseek(ptr,i64,i32)
declare void @joint_track(ptr,ptr,ptr,i64,i64)
@anchor = internal global [113597 x <4 x float>] zeroinitializer,align 64
@raw = internal global [113597 x <4 x float>] zeroinitializer,align 64
@motion = internal global [303 x [3 x i16]] zeroinitializer,align 64

; Fit away from the midpoint, resetting the warm start for the second half.
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %args = icmp eq i32 %argc,3
  call void @require(i1 %args)
  %arg = call ptr @arg(ptr %argv,i64 2)
  %n = call i64 @decimal(ptr %arg)
  %clip = icmp eq i64 %n,300
  %long = icmp eq i64 %n,303
  %ok = or i1 %clip,%long
  call void @require(i1 %ok)
  %fp = call ptr @open(ptr %argv,i64 1,ptr @rb)
  %out = call ptr @stdout_file()
  %mid = lshr i64 %n,1
  %len = mul i64 %n,6
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%inc,%loop]
  %left = icmp ule i64 %i,%mid
  %back = sub i64 %mid,%i
  %f = select i1 %left,i64 %back,i64 %i
  %a = add i64 %f,1
  %b = sub i64 %f,1
  %idx = select i1 %left,i64 %a,i64 %b
  %first = icmp eq i64 %i,0
  %start = select i1 %first,i64 %mid,i64 %idx
  %pos = mul i64 %f,1817552
  %err = call i32 @fseek(ptr %fp,i64 %pos,i32 0)
  %good = icmp eq i32 %err,0
  call void @require(i1 %good)
  call void @read_exact(ptr %fp,ptr @raw,i64 1817552)
  call void @verify_moments(ptr @raw,i1 true)
  call void @joint_track(ptr @anchor,ptr @raw,ptr @motion,i64 %f,i64 %start)
  %inc = add i64 %i,1
  %done = icmp eq i64 %inc,%n
  br i1 %done,label %end,label %loop
end:
  call void @finish(ptr %fp,i1 true)
  call void @write_exact(ptr %out,ptr @motion,i64 %len)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
