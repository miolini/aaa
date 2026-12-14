; Called once per accepted request. Zero CLI values indicate inheritance.
declare i32 @dprintf(i32,ptr,...)
@request = private constant [73 x i8] c"AAA_REQUEST\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\0A\00"
define private void @request_info(i64 %w,i64 %h,i64 %fps,i64 %rw,i64 %rh,i64 %rate,i64 %den,i64 %dw,i64 %dh,i64 %num,i64 %arena,i1 %custom) {
  %scheduled = zext i1 %custom to i64
  call i32 (i32,ptr,...) @dprintf(i32 2,ptr @request,i64 %w,i64 %h,i64 %fps,i64 %rw,i64 %rh,i64 %rate,i64 %den,i64 %dw,i64 %dh,i64 %num,i64 %arena,i64 %scheduled)
  ret void
}
