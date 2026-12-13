; Test decoder only, one worker. Count active basis evaluations, not
; nonzero weights. RGB inputs share four basis values across six outputs.
declare i32 @printf(ptr, ...)
@counts = internal global [4096 x i64] zeroinitializer
@kfmt = private constant [16 x i8] c"KNOT\09%llu\09%llu\0A\00"

define internal void @hit(i64 %i, float %x) alwaysinline {
  %p = getelementptr i64, ptr @counts, i64 %i
  %v = load i64, ptr %p
  %active = fcmp ogt float %x, 0.0
  %one = zext i1 %active to i64
  %sum = add i64 %v, %one
  store i64 %sum, ptr %p
  ret void
}

define void @rgb_basis(i64 %idx, float %a, float %b, float %c, float %d) {
  %i = add i64 %idx, 3456
  %j = add i64 %i, 1
  %k = add i64 %i, 2
  %l = add i64 %i, 3
  call void @hit(i64 %i, float %a)
  call void @hit(i64 %j, float %b)
  call void @hit(i64 %k, float %c)
  call void @hit(i64 %l, float %d)
  ret void
}

define void @knot_pair(i64 %i, float %a, float %b) {
  %j = add i64 %i, 1
  call void @hit(i64 %i, float %a)
  call void @hit(i64 %j, float %b)
  ret void
}

define void @history_pair(i64 %offset, float %a, float %b) {
  %block = udiv i64 %offset, 10
  %i = sub i64 %block, 1
  call void @knot_pair(i64 %i, float %a, float %b)
  ret void
}

define internal void @emit_range(i64 %begin, i64 %end) {
entry:
  br label %loop
loop:
  %i = phi i64 [ %begin, %entry ], [ %j, %loop ]
  %p = getelementptr i64, ptr @counts, i64 %i
  %n = load i64, ptr %p
  call i32 (ptr, ...) @printf(ptr @kfmt, i64 %i, i64 %n)
  %j = add i64 %i, 1
  %done = icmp eq i64 %j, %end
  br i1 %done, label %finish, label %loop
finish:
  ret void
}

define void @emit_knots() {
  call void @emit_range(i64 0, i64 90)
  call void @emit_range(i64 3456, i64 3480)
  call void @emit_range(i64 3600, i64 3960)
  ret void
}
