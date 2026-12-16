; Encoder only. Evaluate native coordinate derivatives on the quantized
; joint model. Only the six bytes of each existing pose can change.
declare void @joint_refit(ptr,ptr,ptr,i64,i64,i64,i64,ptr,float,float,i64,i64,i64,i64,i64,i64)
@target_rgb = internal global [24883200 x i8] zeroinitializer,align 64
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,4
  call void @require(i1 %ok)
  %step = call ptr @arg(ptr %argv,i64 3)
  %radius = call i64 @decimal(ptr %step)
  %dec = sub i64 %radius,1
  %bounded = icmp ult i64 %dec,256
  call void @require(i1 %bounded)
  %layout = call i64 @read_layout(ptr %argv,i1 true)
  %dims = call <5 x i64> @joint_dims(i64 %layout)
  %ax = extractelement <5 x i64> %dims,i32 0
  %ay = extractelement <5 x i64> %dims,i32 1
  %bx = extractelement <5 x i64> %dims,i32 2
  %by = extractelement <5 x i64> %dims,i32 3
  %bt = extractelement <5 x i64> %dims,i32 4
  %w = call i64 @get(i64 1)
  %h = call i64 @get(i64 2)
  %n = call i64 @get(i64 3)
  %flag = call i64 @get(i64 11)
  %contrast = lshr i64 %flag,16
  %slope = and i64 %flag,65535
  %boost = call float @fraction(i64 %contrast,float 100.0)
  %steep = uitofp i64 %slope to float
  %trajectory = getelementptr i8,ptr @jwire,i64 122522
  %bytes = mul i64 %n,6
  %length = add i64 %bytes,122522
  %area = mul i64 %w,%h
  %size = mul i64 %area,3
  %fp = call ptr @open(ptr %argv,i64 2,ptr @rb)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  call void @read_exact(ptr %fp,ptr @target_rgb,i64 %size)
  call void @joint_refit(ptr @data,ptr @plane,ptr @target_rgb,i64 %w,i64 %h,i64 %n,i64 %i,ptr %trajectory,float %steep,float %boost,i64 %radius,i64 %ax,i64 %ay,i64 %bx,i64 %by,i64 %bt)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %exit,label %loop
exit:
  call void @finish(ptr %fp,i1 true)
  %hash = call i32 @aaa_checksum32(ptr @jwire,i64 %length)
  %p = getelementptr i8,ptr @jwire,i64 %length
  store i32 %hash,ptr %p,align 1
  %len = add i64 %length,4
  %out = call ptr @stdout_file()
  call void @write_exact(ptr %out,ptr @jwire,i64 %len)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
