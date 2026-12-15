; Native 1080p planar RGB diagnostic captures. Examine complete rows in
; every plane. Choose isolated rising or falling steps from reference alone.
@decoded = internal global [6220800 x i8] zeroinitializer,align 64
@summary = internal constant [21 x i8] c"%llu %llu %llu %llu\0A\00"
declare i32 @printf(ptr,...)
declare i32 @llvm.abs.i32(i32,i1 immarg)

define internal i32 @value(ptr %base,i64 %i) {
  %p = getelementptr i8,ptr %base,i64 %i
  %b = load i8,ptr %p
  %v = zext i8 %b to i32
  ret i32 %v
}

; Return signed endpoint contrast and total variation on 48 samples.
define internal {i32,i32} @profile(ptr %base,i64 %x) {
entry:
  %lo = sub i64 %x,24
  %hi = add i64 %x,23
  %first = call i32 @value(ptr %base,i64 %lo)
  br label %walk
walk:
  %j = phi i64 [%lo,%entry],[%k,%walk]
  %a = phi i32 [%first,%entry],[%b,%walk]
  %sum = phi i32 [0,%entry],[%total,%walk]
  %k = add i64 %j,1
  %b = call i32 @value(ptr %base,i64 %k)
  %d = sub i32 %b,%a
  %abs = call i32 @llvm.abs.i32(i32 %d,i1 false)
  %total = add i32 %sum,%abs
  %done = icmp eq i64 %k,%hi
  br i1 %done,label %end,label %walk
end:
  %delta = sub i32 %b,%first
  %r = insertvalue {i32,i32} poison,i32 %delta,0
  %result = insertvalue {i32,i32} %r,i32 %total,1
  ret {i32,i32} %result
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %args = icmp eq i32 %argc,3
  call void @require(i1 %args)
  %ref = call ptr @open(ptr %argv,i64 1,ptr @rb)
  call void @read_exact(ptr %ref,ptr @plane,i64 6220800)
  call void @finish(ptr %ref,i1 true)
  %test = call ptr @open(ptr %argv,i64 2,ptr @rb)
  call void @read_exact(ptr %test,ptr @decoded,i64 6220800)
  call void @finish(ptr %test,i1 true)
  br label %scan
scan:
  %x = phi i64 [24,%entry],[%next,%advance]
  %edges = phi i64 [0,%entry],[%en,%advance]
  %kept = phi i64 [0,%entry],[%kn,%advance]
  %ring = phi i64 [0,%entry],[%rn,%advance]
  %extra = phi i64 [0,%entry],[%xn,%advance]
  %left = sub i64 %x,1
  %a = call i32 @value(ptr @plane,i64 %left)
  %b = call i32 @value(ptr @plane,i64 %x)
  %d = sub i32 %b,%a
  %jump = call i32 @llvm.abs.i32(i32 %d,i1 false)
  %strong = icmp uge i32 %jump,96
  br i1 %strong,label %check,label %advance
check:
  %p = call {i32,i32} @profile(ptr @plane,i64 %x)
  %amp = extractvalue {i32,i32} %p,0
  %tv = extractvalue {i32,i32} %p,1
  %mag = call i32 @llvm.abs.i32(i32 %amp,i1 false)
  %flat = sub i32 %tv,%jump
  %simple = icmp ule i32 %flat,32
  %large = icmp uge i32 %mag,128
  %use = and i1 %simple,%large
  br i1 %use,label %measure,label %advance
measure:
  %q = call {i32,i32} @profile(ptr @decoded,i64 %x)
  %response = extractvalue {i32,i32} %q,0
  %variation = extractvalue {i32,i32} %q,1
  %magnitude = call i32 @llvm.abs.i32(i32 %response,i1 false)
  %twice = shl i32 %magnitude,1
  %enough = icmp uge i32 %twice,%mag
  %sign = xor i32 %response,%amp
  %same = icmp sge i32 %sign,0
  %visible = and i1 %same,%enough
  %baseline = sub i32 %tv,%mag
  %actual = sub i32 %variation,%magnitude
  %diff = sub i32 %actual,%baseline
  %positive = icmp sgt i32 %diff,0
  %count = and i1 %visible,%positive
  %half = ashr i32 %diff,1
  %added = select i1 %count,i32 %half,i32 0
  %flag = icmp uge i32 %added,8
  %e = add i64 %edges,1
  %k1 = zext i1 %visible to i64
  %r1 = zext i1 %flag to i64
  %x1 = zext i32 %added to i64
  %k = add i64 %kept,%k1
  %r = add i64 %ring,%r1
  %z = add i64 %extra,%x1
  br label %advance
advance:
  %en = phi i64 [%edges,%scan],[%edges,%check],[%e,%measure]
  %kn = phi i64 [%kept,%scan],[%kept,%check],[%k,%measure]
  %rn = phi i64 [%ring,%scan],[%ring,%check],[%r,%measure]
  %xn = phi i64 [%extra,%scan],[%extra,%check],[%z,%measure]
  %col = urem i64 %x,1920
  %last = icmp eq i64 %col,1896
  %step = select i1 %last,i64 48,i64 1
  %next = add i64 %x,%step
  %more = icmp ult i64 %next,6220800
  br i1 %more,label %scan,label %end
end:
  %rc = call i32 (ptr,...) @printf(ptr @summary,i64 %en,i64 %kn,i64 %rn,i64 %xn)
  %error = icmp slt i32 %rc,0
  %ret = zext i1 %error to i32
  ret i32 %ret
}
