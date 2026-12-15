; A0434. Trial writes are private. Only an improving complete payload
; may replace the committed model, its update credits and count state.
@choice = internal constant [7 x i8] c"choose\00"
@winner = internal global [4608 x i16] zeroinitializer,align 64
@remains = internal global [4608 x i16] zeroinitializer,align 64
@counts = internal global [65536 x i16] zeroinitializer,align 64
@selected = internal global i32 0
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)

define internal i64 @choose(ptr %dst,i64 %n,i1 %reverse) {
entry:
  br label %loop
loop:
  %i = phi i32 [0,%entry],[%next,%advance]
  %best = phi i64 [16777217,%entry],[%result,%advance]
  %rev = sub i32 4,%i
  %m = select i1 %reverse,i32 %rev,i32 %i
  ; One extra byte distinguishes an exact tie from buffer saturation.
  %more = add i64 %best,1
  %bytes = call i64 @trial(i1 true,ptr @proof,i64 %more,i64 %n,i32 %m)
  %less = icmp ult i64 %bytes,%best
  %tie = icmp eq i64 %bytes,%best
  %ok = icmp ule i64 %bytes,16777216
  %prev = load i32,ptr @selected
  %earlier = icmp ult i32 %m,%prev
  %prefer = and i1 %tie,%earlier
  %better = or i1 %less,%prefer
  %accept = and i1 %ok,%better
  br i1 %accept,label %publish,label %advance
publish:
  call void @llvm.memcpy.p0.p0.i64(ptr %dst,ptr @proof,i64 %bytes,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @winner,ptr @model,i64 9216,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @remains,ptr @fraction,i64 9216,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @counts,ptr @events,i64 131072,i1 false)
  store i32 %m,ptr @selected
  br label %advance
advance:
  %result = phi i64 [%bytes,%publish],[%best,%loop]
  %next = add i32 %i,1
  %last = icmp eq i32 %next,5
  br i1 %last,label %done,label %loop
done:
  %fits = icmp ule i64 %result,16777216
  call void @require(i1 %fits)
  call void @llvm.memcpy.p0.p0.i64(ptr @model,ptr @winner,i64 9216,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @fraction,ptr @remains,i64 9216,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @events,ptr @counts,i64 131072,i1 false)
  %win = load i32,ptr @selected
  store i32 %win,ptr @mode
  ret i64 %result
}
