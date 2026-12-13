; Accepted joint proposals for offline diagnosis. Native byte order.
@record = internal global [1548 x i8] zeroinitializer, align 8
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
declare i64 @write(i32,ptr,i64)
declare void @exit(i32) noreturn
define void @snapshot_joint(ptr %v,ptr %a,ptr %w,ptr %q,ptr %h) {
  %lin = getelementptr float, ptr %w, i64 2496
  %curves = getelementptr float, ptr %w, i64 3600
  call void @llvm.memcpy.p0.p0.i64(ptr getelementptr(i8,ptr @record,i64 8), ptr %v, i64 24, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr getelementptr(i8,ptr @record,i64 32), ptr %a, i64 16, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr getelementptr(i8,ptr @record,i64 48), ptr %q, i64 20, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr getelementptr(i8,ptr @record,i64 68), ptr %h, i64 40, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr getelementptr(i8,ptr @record,i64 108), ptr %lin, i64 480, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr getelementptr(i8,ptr @record,i64 588), ptr %curves, i64 960, i1 false)
  ret void
}

define void @emit_joint(i64 %frame,i64 %pcm) {
  %none = icmp eq i64 %pcm, 0
  br i1 %none, label %done, label %emit
emit:
  store i64 %frame, ptr @record
  %n = call i64 @write(i32 2,ptr @record,i64 1548)
  %ok = icmp eq i64 %n, 1548
  br i1 %ok, label %done, label %bad
bad:
  call void @exit(i32 1)
  unreachable
done:
  ret void
}
