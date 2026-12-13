; Test binary only. The planner's span can differ from the real interval
; when a short tail is absorbed by the preceding reference.
declare i32 @printf(ptr, ...)
@format = private constant [47 x i8] c"GROUP\09%llu\09%llu\09%llu\09%.9f\09%.9f\09%llu\09%llu\09%.9f\0A\00"
@first = private global i64 0
@span = private global i64 0
@budget = private global double 0.0
@key_budget = private global double 0.0
@key_cost = private global i64 0
@spent = private global i64 0

define private void @flush_group(i64 %end) {
  %s = load i64, ptr @first
  %p = load i64, ptr @span
  %frames = sub i64 %end, %s
  %limit = load double, ptr @budget
  %allow = load double, ptr @key_budget
  %key = load i64, ptr @key_cost
  %bytes = load i64, ptr @spent
  %cost = uitofp i64 %bytes to double
  %delta = fsub double %cost, %limit
  %rc = call i32 (ptr, ...) @printf(ptr @format, i64 %s, i64 %p, i64 %frames, double %limit, double %allow, i64 %key, i64 %bytes, double %delta)
  ret void
}

define void @trace_plan(i64 %index, i64 %length, double %total, double %allow) {
  %active = icmp ne i64 %index, 0
  br i1 %active, label %close, label %start
close:
  call void @flush_group(i64 %index)
  br label %start
start:
  store i64 %index, ptr @first
  store i64 %length, ptr @span
  store double %total, ptr @budget
  store double %allow, ptr @key_budget
  store i64 0, ptr @spent
  ret void
}

define void @trace_commit(i64 %index, i64 %count, i64 %size) {
  %s = load i64, ptr @first
  %key = icmp eq i64 %s, %index
  br i1 %key, label %save, label %add
save:
  store i64 %size, ptr @key_cost
  br label %add
add:
  %prev = load i64, ptr @spent
  %sum = add i64 %prev, %size
  store i64 %sum, ptr @spent
  %end = add i64 %index, 1
  %final = icmp eq i64 %end, %count
  br i1 %final, label %flush, label %done
flush:
  call void @flush_group(i64 %end)
  br label %done
done:
  ret void
}

; Count only calls from retry_packet. Reference probes and the pilot do
; not pass through this hook. Read Q12 from the actual accepted packet.
@retry_format = private constant [35 x i8] c"RETRY\09%llu\09%llu\09%llu\09%llu\09%llu\09%u\0A\00"
@retry_count = private global i64 0

define void @trace_retry() {
  %n = load i64, ptr @retry_count
  %next = add i64 %n, 1
  store i64 %next, ptr @retry_count
  ret void
}

define void @trace_frame(i64 %frame, i64 %key, i64 %initial, i64 %actual, ptr %packet) {
  %n = load i64, ptr @retry_count
  %p = getelementptr i8, ptr %packet, i64 2
  %q = load i16, ptr %p, align 1
  %step = zext i16 %q to i32
  %rc = call i32 (ptr, ...) @printf(ptr @retry_format, i64 %frame, i64 %key, i64 %n, i64 %initial, i64 %actual, i32 %step)
  store i64 0, ptr @retry_count
  ret void
}
