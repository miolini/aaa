declare void @aaa_joint_kan(ptr, ptr, ptr, i64, i64)
@prev = internal global [910 x float] zeroinitializer
@next = internal global [910 x float] zeroinitializer
@q = internal global [10 x i16] [i16 -32768, i16 -9, i16 -8, i16 -7, i16 -1, i16 1, i16 7, i16 8, i16 9, i16 32767]

; All ten source coordinates address the central knot. Every active
; target gradient must be clipped before the 1/32 learning rate.
@expected = constant [10 x float] [float -0.25, float -0.25, float -0.25, float -0.21875, float -0.03125, float 0.03125, float 0.21875, float 0.25, float 0.25, float 0.25]
define i32 @main() {
entry:
  call void @aaa_joint_kan(ptr @q, ptr @prev, ptr @next, i64 0, i64 0)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %step ]
  %rowpos = urem i64 %i, 90
  %slot = udiv i64 %rowpos, 10
  %ch = urem i64 %rowpos, 10
  %p = getelementptr float, ptr @expected, i64 %ch
  %delta = load float, ptr %p
  %active = icmp eq i64 %slot, 4
  %ref = select i1 %active, float %delta, float 0.0
  %idx = add i64 %i, 10
  %out = getelementptr float, ptr @next, i64 %idx
  %v = load float, ptr %out
  %same = fcmp oeq float %v, %ref
  br i1 %same, label %step, label %fail
step:
  %inc = add i64 %i, 1
  %done = icmp eq i64 %inc, 900
  br i1 %done, label %pass, label %loop
fail:
  ret i32 1
pass:
  ret i32 0
}
