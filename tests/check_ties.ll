declare void @aaa_joint_kan(ptr, ptr, ptr, i64, i64)
@prev = internal global [910 x float] zeroinitializer
@next = internal global [910 x float] zeroinitializer
@q = internal global [10 x i16] zeroinitializer

; Put each exactly representable tie on the active central knot of edge 0.
; Encoding zero must emit the negative of the signed nearest prediction.
define i32 @main() {
entry:
  %knot = getelementptr float, ptr @prev, i64 50
  br label %check
check:
  %i = phi i32 [ -32768, %entry ], [ %inc, %step ]
  %lo = sitofp i32 %i to float
  %tie = fadd float %lo, 0.5
  store float %tie, ptr %knot
  store i16 0, ptr @q
  call void @aaa_joint_kan(ptr @q, ptr @prev, ptr @next, i64 0, i64 0)
  %wire = load i16, ptr @q
  %nonneg = icmp sge i32 %i, 0
  %plus = zext i1 %nonneg to i32
  %rounded = add i32 %i, %plus
  %expected = sub i32 0, %rounded
  %short = trunc i32 %expected to i16
  %correct = icmp eq i16 %wire, %short
  br i1 %correct, label %step, label %fail
step:
  %inc = add i32 %i, 1
  %done = icmp eq i32 %inc, 32768
  br i1 %done, label %pass, label %check
fail:
  ret i32 1
pass:
  ret i32 0
}
