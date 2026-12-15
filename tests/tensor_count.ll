; Verify decoder output before accepting paired metrics. Frame sync can hide
; a short input. The witness is the native source spec, never a wire length.
@buffer = internal global [65536 x i8] zeroinitializer,align 64
declare i64 @llvm.umin.i64(i64,i64)

define internal i64 @number(ptr %argv,i64 %i) {
  %s = call ptr @arg(ptr %argv,i64 %i)
  %v = call i64 @decimal(ptr %s)
  ret i64 %v
}

define internal void @drain(ptr %src,ptr %dst,i64 %size) {
entry:
  %copy = icmp ne ptr %dst,null
  br label %loop
loop:
  %left = phi i64 [%size,%entry],[%rest,%next]
  %end = icmp eq i64 %left,0
  br i1 %end,label %done,label %read
read:
  %chunk = call i64 @llvm.umin.i64(i64 %left,i64 65536)
  call void @read_exact(ptr %src,ptr @buffer,i64 %chunk)
  br i1 %copy,label %pass,label %next
pass:
  call void @write_exact(ptr %dst,ptr @buffer,i64 %chunk)
  br label %next
next:
  %rest = sub i64 %left,%chunk
  br label %loop
done:
  call void @finish(ptr %src,i1 true)
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
  %ok = icmp eq i32 %argc,6
  call void @require(i1 %ok)
  %w = call i64 @number(ptr %argv,i64 1)
  %h = call i64 @number(ptr %argv,i64 2)
  %n = call i64 @number(ptr %argv,i64 3)
  %ch = call i64 @number(ptr %argv,i64 4)
  call void @benchmark_geometry(i64 %w,i64 %h,i64 %n,i64 %ch)
  %uhd = icmp eq i64 %w,3840
  %mono = icmp eq i64 %ch,1
  %same = icmp eq i1 %mono,%uhd
  call void @require(i1 %same)
  %long = icmp eq i64 %n,303
  %silent = icmp eq i64 %ch,0
  %pair = select i1 %long,i64 450526,i64 480000
  %sound = select i1 %mono,i64 441000,i64 %pair
  %samples = select i1 %silent,i64 0,i64 %sound
  %hz2 = select i1 %long,i64 44100,i64 48000
  %rate = select i1 %mono,i64 44100,i64 %hz2
  %hz = select i1 %silent,i64 0,i64 %rate
  call void @check(i64 %n,i64 %ch,i64 %hz,i64 %samples,i64 0)
  %area = mul i64 %w,%h
  %pixels = mul i64 %area,%n
  %rgb = mul i64 %pixels,3
  %elements = mul i64 %samples,%ch
  %bytes = mul i64 %elements,2
  %in = call ptr @fdopen(i32 0,ptr @rb)
  %opened = icmp ne ptr %in,null
  call void @require(i1 %opened)
  %out = call ptr @stdout_file()
  call void @drain(ptr %in,ptr %out,i64 %rgb)
  ; Both supported decoders close PCM before closing their RGB pipe.
  %pcm = call ptr @open(ptr %argv,i64 5,ptr @rb)
  call void @drain(ptr %pcm,ptr null,i64 %bytes)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
