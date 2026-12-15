declare void @joint_unpack(ptr,i64,ptr,ptr)
declare void @joint_picture(ptr,ptr,i64,i64,i64,i64,i64,i64,i64,i64,i64,ptr,float,float)
@exclusive = internal constant [4 x i8] c"wbx\00"
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %args = icmp eq i32 %argc,3
  call void @require(i1 %args)
  %fp = call ptr @open(ptr %argv,i64 1,ptr @rb)
  %len = call i64 @fread(ptr @jwire,i64 1,i64 126250,ptr %fp)
  call void @finish(ptr %fp,i1 true)
  %magic = load i32,ptr @magic,align 1
  %tag = load i32,ptr @jwire
  %same = icmp eq i32 %tag,%magic
  call void @require(i1 %same)
  %w = call i64 @get(i64 1)
  %h = call i64 @get(i64 2)
  %n = call i64 @get(i64 3)
  %ch = call i64 @get(i64 4)
  %hz = call i64 @get(i64 5)
  %samples = call i64 @get(i64 6)
  %mode = call i64 @get(i64 7)
  %gain = call i64 @get(i64 8)
  %p = call i64 @get(i64 9)
  %q = call i64 @get(i64 10)
  %flag = call i64 @get(i64 11)
  call void @geometry(i64 %w,i64 %h,i64 %n)
  ; Fixed nested support counts. Header fields never determine an allocation.
  %ax = add i64 0,449
  %ay = add i64 0,253
  %bx = add i64 0,33
  %by = add i64 0,19
  %bt = add i64 0,8
  %a = mul i64 %ax,%ay
  %plane = mul i64 %bx,%by
  %b = mul i64 %plane,%bt
  %count = add i64 %a,%b
  call void @check(i64 %n,i64 %ch,i64 %hz,i64 %samples,i64 %count)
  %d2 = getelementptr [8 x float],ptr @data,i64 %a
  %second = getelementptr i8,ptr @tokens,i64 %a
  %path = add i64 %count,3909
  %trajectory = getelementptr i8,ptr @jwire,i64 %path
  %motionbytes = mul i64 %n,6
  %payload = add i64 %path,%motionbytes
  %total = add i64 %payload,4
  %tail = getelementptr i8,ptr @jwire,i64 %payload
  %long = icmp eq i64 %n,303
  %num = select i1 %long,i64 30000,i64 30
  %den = select i1 %long,i64 1001,i64 1
  %sizeok = icmp eq i64 %total,%len
  %ok1 = icmp eq i64 %p,%num
  %ok2 = icmp eq i64 %q,%den
  %focus = lshr i64 %mode,16
  %detail = and i64 %mode,65535
  %contrast = lshr i64 %flag,16
  %slope = and i64 %flag,65535
  call void @controls(i64 %detail,i64 %focus,i64 %slope,i64 %contrast,i64 %gain)
  %boost = call float @fraction(i64 %contrast,float 100.0)
  %steep = uitofp i64 %slope to float
  %padding = getelementptr i8,ptr %trajectory,i64 -1
  %pad = load i8,ptr %padding
  %ok3 = icmp eq i8 %pad,0
  call void @require(i1 %sizeok)
  call void @require(i1 %ok1)
  call void @require(i1 %ok2)
  call void @require(i1 %ok3)
  %sum = call i32 @aaa_checksum32(ptr @jwire,i64 %payload)
  %v = load i32,ptr %tail,align 1
  %intact = icmp eq i32 %sum,%v
  call void @require(i1 %intact)
  call void @joint_unpack(ptr @data,i64 %a,ptr @static,ptr @tokens)
  call void @joint_unpack(ptr %d2,i64 %b,ptr @resid,ptr %second)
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
