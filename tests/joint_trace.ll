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
