; Test decoder only. The range decoder has returned all ten wire symbols,
; and the causal KAN has not yet restored the predictor.
declare i32 @printf(ptr, ...)
@hit_fmt = private constant [20 x i8] c"HIT\09%llu\09%llu\09%llu\0A\00"

define void @joint_hits(ptr %q, i64 %key) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %j, %loop ]
  %mask = phi i64 [ 0, %entry ], [ %m, %loop ]
  %count = phi i64 [ 0, %entry ], [ %c, %loop ]
  %p = getelementptr i16, ptr %q, i64 %i
  %x = load i16, ptr %p
  %zero = icmp eq i16 %x, 0
  %v = zext i1 %zero to i64
  %bit = shl i64 %v, %i
  %m = or i64 %bit, %mask
  %c = add i64 %count, %v
  %j = add i64 %i, 1
  %end = icmp eq i64 %j, 10
  br i1 %end, label %emit, label %loop
emit:
  call i32 (ptr, ...) @printf(ptr @hit_fmt, i64 %key, i64 %m, i64 %c)
  ret void
}

; Native file decoder serializes range decisions on one thread.
; Accumulate exact integer units so frame aggregation is bit weighted.
@decisions = internal global i64 0
@certainty = internal global i64 0
@assigned = internal global i64 0
@confidence_fmt = private constant [21 x i8] c"PROB\09%llu\09%llu\09%llu\0A\00"

define void @entropy_observe(i32 %p0, i32 %result) {
  %p1 = sub i32 4096, %p0
  %is0 = icmp eq i32 %result, 0
  %p = select i1 %is0, i32 %p0, i32 %p1
  %larger = icmp ugt i32 %p0, %p1
  %confidence = select i1 %larger, i32 %p0, i32 %p1
  %a = zext i32 %p to i64
  %b = zext i32 %confidence to i64
  %count = load i64, ptr @decisions
  %best = load i64, ptr @certainty
  %actual = load i64, ptr @assigned
  %n = add i64 %count, 1
  %c = add i64 %best, %b
  %v = add i64 %actual, %a
  store i64 %n, ptr @decisions
  store i64 %c, ptr @certainty
  store i64 %v, ptr @assigned
  ret void
}

define void @entropy_frame() {
  %n = load i64, ptr @decisions
  %c = load i64, ptr @certainty
  %v = load i64, ptr @assigned
  call i32 (ptr, ...) @printf(ptr @confidence_fmt, i64 %n, i64 %c, i64 %v)
  store i64 0, ptr @decisions
  store i64 0, ptr @certainty
  store i64 0, ptr @assigned
  ret void
}
