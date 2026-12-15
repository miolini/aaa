declare void @joint_picture(ptr,ptr,i64,i64,i64,i64,i64,i64,i64,i64,i64,ptr,float,float)
@exclusive = internal constant [4 x i8] c"wbx\00"
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %args = icmp eq i32 %argc,3
  call void @require(i1 %args)
  %layout = call i64 @read_layout(ptr %argv,i1 true)
  %w = call i64 @get(i64 1)
  %h = call i64 @get(i64 2)
  %n = call i64 @get(i64 3)
  %ch = call i64 @get(i64 4)
  %samples = call i64 @get(i64 6)
  %flag = call i64 @get(i64 11)
  %dims = call <5 x i64> @joint_dims(i64 %layout)
  %ax = extractelement <5 x i64> %dims,i32 0
  %ay = extractelement <5 x i64> %dims,i32 1
  %bx = extractelement <5 x i64> %dims,i32 2
  %by = extractelement <5 x i64> %dims,i32 3
  %bt = extractelement <5 x i64> %dims,i32 4
  %a = mul i64 %ax,%ay
  %plane = mul i64 %bx,%by
  %b = mul i64 %plane,%bt
  %count = add i64 %a,%b
  %path = add i64 %count,3909
  %trajectory = getelementptr i8,ptr @jwire,i64 %path
  %contrast = lshr i64 %flag,16
  %slope = and i64 %flag,65535
  %boost = call float @fraction(i64 %contrast,float 100.0)
  %steep = uitofp i64 %slope to float
  call void @joint_pcm(ptr @audio,i64 %samples,i64 %ch,ptr @scratch,ptr @data,i64 %a,i64 %count,i1 false)
  %bytes = mul i64 %samples,%ch
  %lenpcm = shl i64 %bytes,1
  %out = call ptr @stdout_file()
  %pcm = call ptr @open(ptr %argv,i64 2,ptr @exclusive)
  call void @write_exact(ptr %pcm,ptr @audio,i64 %lenpcm)
  call void @finish(ptr %pcm,i1 false)
  %area = mul i64 %w,%h
  %size = mul i64 %area,3
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  call void @joint_picture(ptr @data,ptr @plane,i64 %w,i64 %h,i64 %n,i64 %i,i64 %ax,i64 %ay,i64 %bx,i64 %by,i64 %bt,ptr %trajectory,float %steep,float %boost)
  call void @write_exact(ptr %out,ptr @plane,i64 %size)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %exit,label %loop
exit:
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
