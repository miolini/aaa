; Read only the PCM evaluations of the two shared symbol banks. This
; scalar test implementation has no independent audio symbols or prior.
declare float @llvm.roundeven.f32(float)
declare i64 @llvm.umin.i64(i64,i64)

define internal { i64,float } @position(i64 %i,i64 %max,i64 %last) {
  %num = mul i64 %i,%last
  %q = udiv i64 %num,%max
  %end = sub i64 %last,1
  %k = call i64 @llvm.umin.i64(i64 %q,i64 %end)
  %start = mul i64 %k,%max
  %rem = sub i64 %num,%start
  %a = uitofp i64 %rem to float
  %b = uitofp i64 %max to float
  %r = fdiv float %a,%b
  %x = insertvalue {i64,float} poison,i64 %k,0
  %v = insertvalue {i64,float} %x,float %r,1
  ret {i64,float} %v
}

define internal float @mix_pcm(float %x,float %y,float %r) {
  %l = fsub float 1.0,%r
  %a = fmul float %x,%l
  %b = fmul float %y,%r
  %v = fadd float %a,%b
  ret float %v
}

define void @joint_unpack(ptr %base,i64 %count,ptr %bank,ptr %tokens) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %p = getelementptr i8,ptr %tokens,i64 %i
  %byte = load i8,ptr %p
  %code = zext i8 %byte to i64
  %pos = call {i64,float} @position(i64 %code,i64 255,i64 192)
  %k = extractvalue {i64,float} %pos,0
  %r = extractvalue {i64,float} %pos,1
  br label %channels
channels:
  %c = phi i64 [3,%loop],[%inc,%channels]
  %a = getelementptr [5 x i16],ptr %bank,i64 %k,i64 %c
  %b = getelementptr i16,ptr %a,i64 5
  %s = load i16,ptr %a,align 2
  %t = load i16,ptr %b,align 2
  %x = sitofp i16 %s to float
  %y = sitofp i16 %t to float
  %v = call float @mix_pcm(float %x,float %y,float %r)
  %out = getelementptr [8 x float],ptr %base,i64 %i,i64 %c
  store float %v,ptr %out,align 4
  %next = add i64 %i,1
  %inc = add i64 %c,1
  %more = icmp ult i64 %inc,5
  br i1 %more,label %channels,label %advance
advance:
  %done = icmp eq i64 %next,%count
  br i1 %done,label %exit,label %loop
exit:
  ret void
}

define internal float @read_pcm(i64 %k,i64 %c,i64 %a,i64 %count) {
  %b = sub i64 %count,%a
  %prod = mul i64 %k,%b
  %j = udiv i64 %prod,%count
  %remainder = urem i64 %prod,%count
  %first = icmp ult i64 %remainder,%a
  %index0 = sub i64 %k,%j
  %index1 = add i64 %a,%j
  %index = select i1 %first,i64 %index0,i64 %index1
  %addr = getelementptr [8 x float],ptr @data,i64 %index,i64 %c
  %v = load float,ptr %addr,align 4
  ret float %v
}

define i32 @main(i32 %argc,ptr %args) {
entry:
  %ok = icmp eq i32 %argc,2
  call void @require(i1 %ok)
  call void @load_joint(ptr %args)
  %ch = call i64 @get(i64 4)
  %n = call i64 @get(i64 6)
  %has = icmp ne i64 %ch,0
  call void @require(i1 %has)
  %a = mul i64 449,253
  %count = add i64 %a,5016
  %last = sub i64 %count,1
  %max = sub i64 %n,1
  %samples = mul i64 %n,%ch
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %time = udiv i64 %i,%ch
  %lane = urem i64 %i,%ch
  %c = add i64 %lane,3
  %pos = call {i64,float} @position(i64 %time,i64 %max,i64 %last)
  %k = extractvalue {i64,float} %pos,0
  %r = extractvalue {i64,float} %pos,1
  %j = add i64 %k,1
  %x = call float @read_pcm(i64 %k,i64 %c,i64 %a,i64 %count)
  %y = call float @read_pcm(i64 %j,i64 %c,i64 %a,i64 %count)
  %v = call float @mix_pcm(float %x,float %y,float %r)
  %round = call float @llvm.roundeven.f32(float %v)
  %val = fptosi float %round to i16
  %dst = getelementptr i16,ptr @audio,i64 %i
  store i16 %val,ptr %dst,align 2
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%samples
  br i1 %done,label %exit,label %loop
exit:
  %out = call ptr @stdout_file()
  %bytes = mul i64 %samples,2
  call void @write_exact(ptr %out,ptr @audio,i64 %bytes)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
