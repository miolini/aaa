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

; Each perturbation changes a single joint symbol while holding the
; current decoder weights fixed. Accumulate only opposite block responses.
declare void @aaa_joint_decode(ptr, ptr, ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare double @llvm.sqrt.f64(double)
@influence_fmt = private constant [18 x i8] c"INFL\09%.12g\09%.12g\0A\00"

define internal double @cross_norm(ptr %q, ptr %w, i64 %first, i64 %end, i64 %from, i64 %to) {
entry:
  %copy = alloca [10 x i16], align 8
  %plus = alloca [10 x float], align 8
  %minus = alloca [10 x float], align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr %q, i64 20, i1 false)
  br label %outer
outer:
  %i = phi i64 [ %first, %entry ], [ %next, %step ]
  %acc = phi double [ 0.0, %entry ], [ %sum, %step ]
  %p = getelementptr i16, ptr %copy, i64 %i
  %v = load i16, ptr %p
  %max = icmp eq i16 %v, 32767
  %min = icmp eq i16 %v, -32768
  %u = add i16 %v, 1
  %d = sub i16 %v, 1
  %up = select i1 %max, i16 %v, i16 %u
  %down = select i1 %min, i16 %v, i16 %d
  %boundary = or i1 %max, %min
  %scale = select i1 %boundary, double 1.0, double 0.5
  store i16 %up, ptr %p
  call void @aaa_joint_decode(ptr %copy, ptr %w, ptr %plus)
  store i16 %down, ptr %p
  call void @aaa_joint_decode(ptr %copy, ptr %w, ptr %minus)
  store i16 %v, ptr %p
  br label %inner
inner:
  %j = phi i64 [ %from, %outer ], [ %inc, %inner ]
  %old = phi double [ %acc, %outer ], [ %sum, %inner ]
  %a = getelementptr float, ptr %plus, i64 %j
  %b = getelementptr float, ptr %minus, i64 %j
  %hi = load float, ptr %a
  %lo = load float, ptr %b
  %x = fpext float %hi to double
  %y = fpext float %lo to double
  %delta = fsub double %x, %y
  %slope = fmul double %delta, %scale
  %squared = fmul double %slope, %slope
  %sum = fadd double %old, %squared
  %inc = add i64 %j, 1
  %endrow = icmp eq i64 %inc, %to
  br i1 %endrow, label %step, label %inner
step:
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %end
  br i1 %done, label %finish, label %outer
finish:
  %norm = call double @llvm.sqrt.f64(double %sum)
  ret double %norm
}

define void @influence(ptr %q, ptr %w) {
  %va = call double @cross_norm(ptr %q, ptr %w, i64 0, i64 6, i64 6, i64 10)
  %av = call double @cross_norm(ptr %q, ptr %w, i64 6, i64 10, i64 0, i64 6)
  call i32 (ptr, ...) @printf(ptr @influence_fmt, double %va, double %av)
  ret void
}
