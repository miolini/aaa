; One signed coordinate is shared across three outputs. The two color
; responses are deliberately not negatives or multiples of each other.
@target = internal global [24883200 x i8] zeroinitializer,align 64
@base = internal global [24883200 x i8] zeroinitializer,align 64
@error = internal global [24883200 x float] zeroinitializer,align 64
@weights = internal global [126000 x i8] zeroinitializer,align 64
declare void @r100_sum(ptr,ptr,i64,ptr)
declare void @r100_fit(ptr,i64,i64,i64,ptr)
declare void @r100_apply(ptr,i64,i64,i64,ptr)
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)

define i32 @main() {
entry:
  call void @llvm.memset.p0.i64(ptr @base,i8 112,i64 24883200,i1 false)
  %a = getelementptr i8,ptr @target,i64 4147200
  %b = getelementptr i8,ptr @target,i64 8294400
  %c = getelementptr i8,ptr @target,i64 12441600
  %d = getelementptr i8,ptr @target,i64 16588800
  %e = getelementptr i8,ptr @target,i64 20736000
  call void @llvm.memset.p0.i64(ptr @target,i8 144,i64 4147200,i1 false)
  call void @llvm.memset.p0.i64(ptr %a,i8 48,i64 4147200,i1 false)
  call void @llvm.memset.p0.i64(ptr %b,i8 176,i64 4147200,i1 false)
  call void @llvm.memset.p0.i64(ptr %c,i8 80,i64 4147200,i1 false)
  call void @llvm.memset.p0.i64(ptr %d,i8 144,i64 4147200,i1 false)
  call void @llvm.memset.p0.i64(ptr %e,i8 80,i64 4147200,i1 false)
  call void @r100_sum(ptr @target,ptr @base,i64 24883200,ptr @error)
  call void @r100_sum(ptr @target,ptr @base,i64 24883200,ptr @error)
  call void @r100_fit(ptr @error,i64 3840,i64 2160,i64 2,ptr @weights)
  call void @r100_apply(ptr @base,i64 3840,i64 2160,i64 0,ptr @weights)
  %first = load i8,ptr @base
  %identity = icmp eq i8 %first,112
  call void @r100_apply(ptr @base,i64 3840,i64 2160,i64 1,ptr @weights)
  br label %check
check:
  %i = phi i64 [0,%entry],[%next,%check]
  %ok = phi i1 [%identity,%entry],[%all,%check]
  %p = getelementptr i8,ptr @base,i64 %i
  %q = getelementptr i8,ptr @target,i64 %i
  %x = load i8,ptr %p
  %y = load i8,ptr %q
  %xx = zext i8 %x to i16
  %yy = zext i8 %y to i16
  %err = sub i16 %xx,%yy
  %shift = add i16 %err,1
  %good = icmp ule i16 %shift,2
  %all = and i1 %ok,%good
  %next = add i64 %i,1
  %done = icmp eq i64 %next,24883200
  br i1 %done,label %exit,label %check
exit:
  %rc = select i1 %all,i32 0,i32 1
  ret i32 %rc
}
