; Every possible byte value occurs at every native coordinate in the
; prediction. The target is constant in each plane, including both rails.
@target = internal global [24883200 x i8] zeroinitializer,align 64
@pred = internal global [24883200 x i8] zeroinitializer,align 64
@hist = internal global [2949120 x i32] zeroinitializer,align 64
@pairs = internal global [5898240 x i32] zeroinitializer,align 64
@axisgrid = internal global [11520 x i8] zeroinitializer,align 64
@edges = internal global [195 x i16] zeroinitializer,align 64
declare void @v100_observe(ptr,ptr,i64,i64,ptr,ptr)
declare void @v100_fit(ptr,ptr,i64,ptr,ptr)
declare void @v100_apply(ptr,i64,i64,ptr,ptr)
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
declare i32 @memcmp(ptr,ptr,i64)

define i32 @main() {
entry:
  %mid = getelementptr i8,ptr @target,i64 8294400
  %last = getelementptr i8,ptr @target,i64 16588800
  call void @llvm.memset.p0.i64(ptr %mid,i8 127,i64 8294400,i1 false)
  call void @llvm.memset.p0.i64(ptr %last,i8 -1,i64 8294400,i1 false)
  br label %rows
rows:
  %y = phi i64 [0,%entry],[%yn,%rows]
  %start = mul i64 %y,3840
  %p = getelementptr i8,ptr @pred,i64 %start
  %sample = trunc i64 %y to i8
  call void @llvm.memset.p0.i64(ptr %p,i8 %sample,i64 3840,i1 false)
  %yn = add i64 %y,1
  %done = icmp eq i64 %yn,6480
  br i1 %done,label %train,label %rows
train:
  call void @v100_observe(ptr @target,ptr @pred,i64 3840,i64 2160,ptr @hist,ptr @pairs)
  call void @v100_fit(ptr @hist,ptr @pairs,i64 3840,ptr @axisgrid,ptr @edges)
  call void @v100_apply(ptr @pred,i64 3840,i64 2160,ptr @axisgrid,ptr @edges)
  %diff = call i32 @memcmp(ptr @pred,ptr @target,i64 24883200)
  %same = icmp eq i32 %diff,0
  ; Nonzero neighbors must never bleed into an exact center response.
  call void @llvm.memset.p0.i64(ptr @edges,i8 3,i64 390,i1 false)
  %a = getelementptr i16,ptr @edges,i64 32
  %b = getelementptr i16,ptr @edges,i64 97
  %c = getelementptr i16,ptr @edges,i64 162
  store i16 0,ptr %a
  store i16 0,ptr %b
  store i16 0,ptr %c
  call void @v100_apply(ptr @pred,i64 3840,i64 2160,ptr @axisgrid,ptr @edges)
  %diff2 = call i32 @memcmp(ptr @pred,ptr @target,i64 24883200)
  %same2 = icmp eq i32 %diff2,0
  %ok = and i1 %same,%same2
  %status = select i1 %ok,i32 0,i32 1
  ret i32 %status
}
