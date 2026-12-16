; Select a pose for each native frame. Only allow another rendering of
; the identical quantized field. No symbol, model or PCM changes.
declare i32 @fscanf(ptr,ptr,...)
declare i32 @memcmp(ptr,ptr,i64)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
@other = internal global [126250 x i8] zeroinitializer,align 64
@fmt = internal constant [5 x i8] c"%lf \00"

define internal double @metric(ptr %fp,double %lo,double %hi) {
  %v = alloca double
  %n = call i32 (ptr,ptr,...) @fscanf(ptr %fp,ptr @fmt,ptr %v)
  %ok = icmp eq i32 %n,1
  call void @require(i1 %ok)
  %x = load double,ptr %v
  %low = fcmp oge double %x,%lo
  %high = fcmp ole double %x,%hi
  %good = and i1 %low,%high
  call void @require(i1 %good)
  ret double %x
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,4
  call void @require(i1 %ok)
  %layout = call i64 @read_layout(ptr %argv,i1 true)
  %n = call i64 @get(i64 3)
  %bytes = mul i64 %n,6
  %pos = add i64 %bytes,122522
  %len = add i64 %pos,4
  %fp = call ptr @open(ptr %argv,i64 2,ptr @rb)
  call void @read_exact(ptr %fp,ptr @other,i64 %len)
  call void @finish(ptr %fp,i1 true)
  %cmp = call i32 @memcmp(ptr @jwire,ptr @other,i64 122522)
  %same = icmp eq i32 %cmp,0
  call void @require(i1 %same)
  %sum = call i32 @aaa_checksum32(ptr @other,i64 %pos)
  %check = getelementptr i8,ptr @other,i64 %pos
  %stored = load i32,ptr %check,align 1
  %valid = icmp eq i32 %sum,%stored
  call void @require(i1 %valid)
  %table = call ptr @open(ptr %argv,i64 3,ptr @rb)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %frame = uitofp i64 %i to double
  call double @metric(ptr %table,double %frame,double %frame)
  %v = call double @metric(ptr %table,double 0.0,double 100.0)
  %g = call double @metric(ptr %table,double 0.0,double 100.0)
  %m = call double @metric(ptr %table,double 0.0,double 65025.0)
  %s = call double @metric(ptr %table,double -1.0,double 1.0)
  call double @metric(ptr %table,double %frame,double %frame)
  %vv = call double @metric(ptr %table,double 0.0,double 100.0)
  %gg = call double @metric(ptr %table,double 0.0,double 100.0)
  %mm = call double @metric(ptr %table,double 0.0,double 65025.0)
  %ss = call double @metric(ptr %table,double -1.0,double 1.0)
  %vok = fcmp oge double %vv,%v
  %gok = fcmp oge double %gg,%g
  %mok = fcmp ole double %mm,%m
  %sok = fcmp oge double %ss,%s
  %perceptual = and i1 %vok,%gok
  %rgb = and i1 %mok,%sok
  %all = and i1 %perceptual,%rgb
  %prior = fadd double %v,%g
  %after = fadd double %vv,%gg
  %improved = fcmp ogt double %after,%prior
  %use = and i1 %all,%improved
  br i1 %use,label %accept,label %advance
accept:
  %offset = mul i64 %i,6
  %x = add i64 %offset,122522
  %from = getelementptr i8,ptr @other,i64 %x
  %to = getelementptr i8,ptr @jwire,i64 %x
  call void @llvm.memcpy.p0.p0.i64(ptr %to,ptr %from,i64 6,i1 false)
  br label %advance
advance:
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %exit,label %loop
exit:
  call void @finish(ptr %table,i1 true)
  %hash = call i32 @aaa_checksum32(ptr @jwire,i64 %pos)
  %p = getelementptr i8,ptr @jwire,i64 %pos
  store i32 %hash,ptr %p,align 1
  %out = call ptr @stdout_file()
  call void @write_exact(ptr %out,ptr @jwire,i64 %len)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
