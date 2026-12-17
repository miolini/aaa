; Single encoder, parent thread only. Each committed joint reference swap
; closes the observations since the previous swap. Count trial encodes at
; the frame entry point, without inferring them from the final packet size.
declare i64 @actual_encode_frame(ptr, ptr, i64, i64, float, i64)
declare void @actual_ctx_swap_ref(ptr)
declare i32 @printf(ptr, ...)
@calls = private global i64 0
@frame = private global i64 0
@first = private global i64 0
@last = private global i64 0
@key = private global i64 0
@q12 = private global i32 0
@format = private constant [40 x i8] c"retry\09%llu\09%llu\09%llu\09%llu\09%llu\09%llu\09%u\0A\00"

define i64 @aaa_encode_frame(ptr %ctx, ptr %dst, i64 %cap, i64 %k, float %q, i64 %samples) {
  %bytes = call i64 @actual_encode_frame(ptr %ctx, ptr %dst, i64 %cap, i64 %k, float %q, i64 %samples)
  %n = load i64, ptr @calls
  %begin = icmp eq i64 %n, 0
  %prior = load i64, ptr @first
  %initial = select i1 %begin, i64 %bytes, i64 %prior
  store i64 %initial, ptr @first
  store i64 %bytes, ptr @last
  store i64 %k, ptr @key
  %p = getelementptr i8, ptr %dst, i64 2
  %raw = load i16, ptr %p, align 1
  %wide = zext i16 %raw to i32
  store i32 %wide, ptr @q12
  %inc = add i64 %n, 1
  store i64 %inc, ptr @calls
  ret i64 %bytes
}

define void @aaa_ctx_swap_ref(ptr %ctx) {
  %i = load i64, ptr @frame
  %n = load i64, ptr @calls
  %extra = sub i64 %n, 1
  %k = load i64, ptr @key
  %reset = icmp ne i64 %k, 0
  %probes = select i1 %reset, i64 %extra, i64 0
  %retries = select i1 %reset, i64 0, i64 %extra
  %initial = load i64, ptr @first
  %accepted = load i64, ptr @last
  %q = load i32, ptr @q12
  %r = call i32 (ptr, ...) @printf(ptr @format, i64 %i, i64 %k, i64 %probes,
                                    i64 %retries, i64 %initial, i64 %accepted, i32 %q)
  %next = add i64 %i, 1
  store i64 %next, ptr @frame
  store i64 0, ptr @calls
  call void @actual_ctx_swap_ref(ptr %ctx)
  ret void
}
