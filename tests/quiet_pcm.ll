; Full track diagnostic. Only the measurement is indexed by tenths of
; a second. Include every channel and the fractional final interval.
@recon = internal global [960000 x i16] zeroinitializer,align 64
@stats_fmt = internal constant [31 x i8] c"%llu %llu %llu %llu %llu %llu\0A\00"
declare i32 @printf(ptr,...)
declare i64 @llvm.umin.i64(i64,i64)
declare i32 @strcmp(ptr,ptr)
@mono = internal constant [7 x i8] c"441000\00"
@park = internal constant [7 x i8] c"450526\00"
@chart = internal constant [7 x i8] c"480000\00"

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,4
  call void @require(i1 %ok)
  %key = call ptr @arg(ptr %argv,i64 3)
  %a = call i32 @strcmp(ptr %key,ptr @mono)
  %b = call i32 @strcmp(ptr %key,ptr @park)
  %c = call i32 @strcmp(ptr %key,ptr @chart)
  %m = icmp eq i32 %a,0
  %p = icmp eq i32 %b,0
  %v = icmp eq i32 %c,0
  %pair = or i1 %m,%p
  %valid = or i1 %pair,%v
  call void @require(i1 %valid)
  %ch = select i1 %m,i64 1,i64 2
  %n0 = select i1 %p,i64 450526,i64 441000
  %n = select i1 %v,i64 480000,i64 %n0
  %span = select i1 %v,i64 4800,i64 4410
  %samples = mul i64 %n,%ch
  %bytes = shl i64 %samples,1
  %f = call ptr @open(ptr %argv,i64 1,ptr @rb)
  call void @read_exact(ptr %f,ptr @plane,i64 %bytes)
  call void @finish(ptr %f,i1 true)
  %g = call ptr @open(ptr %argv,i64 2,ptr @rb)
  call void @read_exact(ptr %g,ptr @recon,i64 %bytes)
  call void @finish(ptr %g,i1 true)
  br label %channel
channel:
  %lane = phi i64 [0,%entry],[%advance,%next]
  br label %interval
interval:
  %start = phi i64 [0,%channel],[%end,%print]
  %raw = add i64 %start,%span
  %end = call i64 @llvm.umin.i64(i64 %n,i64 %raw)
  br label %sample
sample:
  %i = phi i64 [%start,%interval],[%inc,%sample]
  %aa = phi i64 [0,%interval],[%u,%sample]
  %bb = phi i64 [0,%interval],[%w,%sample]
  %ee = phi i64 [0,%interval],[%z,%sample]
  %base = mul i64 %i,%ch
  %pos = add i64 %base,%lane
  %ap = getelementptr i16,ptr @plane,i64 %pos
  %bp = getelementptr i16,ptr @recon,i64 %pos
  %av = load i16,ptr %ap,align 2
  %bv = load i16,ptr %bp,align 2
  %x = sext i16 %av to i64
  %y = sext i16 %bv to i64
  %d = sub i64 %x,%y
  %xx = mul i64 %x,%x
  %yy = mul i64 %y,%y
  %dd = mul i64 %d,%d
  %u = add i64 %aa,%xx
  %w = add i64 %bb,%yy
  %z = add i64 %ee,%dd
  %inc = add i64 %i,1
  %done = icmp eq i64 %inc,%end
  br i1 %done,label %print,label %sample
print:
  %len = sub i64 %end,%start
  %rc = call i32 (ptr,...) @printf(ptr @stats_fmt,i64 %lane,i64 %start,i64 %len,i64 %u,i64 %w,i64 %z)
  %success = icmp sgt i32 %rc,0
  call void @require(i1 %success)
  %last = icmp eq i64 %end,%n
  br i1 %last,label %next,label %interval
next:
  %advance = add i64 %lane,1
  %all = icmp eq i64 %advance,%ch
  br i1 %all,label %exit,label %channel
exit:
  ret i32 0
}
