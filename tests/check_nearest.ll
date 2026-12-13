declare void @aaa_joint_kan(ptr, ptr, ptr, i64, i64)
@prev = internal global [910 x float] zeroinitializer
@next = internal global [910 x float] zeroinitializer
@q = internal global [10 x i16] zeroinitializer

; Only source 0 has nonzero splines. Its value of 5 selects the central
; interval with fraction 5/16. Test each output against an integer oracle.
@truth = constant [10 x i16] [i16 32767, i16 -32768, i16 -7, i16 0, i16 8, i16 -1, i16 1, i16 100, i16 -100, i16 33]
@receiver = internal global [910 x float] zeroinitializer
declare i32 @memcmp(ptr, ptr, i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
define i32 @main() {
entry:
  %expected = alloca [10 x i16], align 4
  store float 5.0, ptr @prev
  br label %frame
frame:
  %n = phi i32 [ -256, %entry ], [ %inc, %step ]
  call void @llvm.memcpy.p0.p0.i64(ptr @q, ptr @truth, i64 20, i1 false)
  br label %lane
lane:
  %i = phi i32 [ 0, %frame ], [ %j, %lane ]
  %k = add i32 %i, 60
  %r = getelementptr float, ptr @prev, i32 %k
  %s = sub i32 %n, %i
  %v = sitofp i32 %s to float
  store float %v, ptr %r
  %mult = mul i32 %s, 5
  %first = icmp eq i32 %i, 0
  %skip = select i1 %first, i32 80, i32 0
  %num = add i32 %mult, %skip
  %neg = icmp slt i32 %num, 0
  %bias = select i1 %neg, i32 -8, i32 8
  %biased = add i32 %num, %bias
  %nearest = sdiv i32 %biased, 16
  %guess = trunc i32 %nearest to i16
  %in = getelementptr i16, ptr @truth, i32 %i
  %symbol = load i16, ptr %in
  %diff = sub i16 %symbol, %guess
  %out = getelementptr i16, ptr %expected, i32 %i
  store i16 %diff, ptr %out
  %j = add i32 %i, 1
  %end = icmp eq i32 %j, 10
  br i1 %end, label %check, label %lane
check:
  call void @aaa_joint_kan(ptr @q, ptr @prev, ptr @next, i64 0, i64 0)
  %wire = call i32 @memcmp(ptr @q, ptr %expected, i64 20)
  call void @aaa_joint_kan(ptr %expected, ptr @prev, ptr @receiver, i64 0, i64 1)
  %decoded = call i32 @memcmp(ptr %expected, ptr @truth, i64 20)
  %state = call i32 @memcmp(ptr @receiver, ptr @next, i64 3640)
  %a = or i32 %wire, %decoded
  %b = or i32 %a, %state
  %ok = icmp eq i32 %b, 0
  br i1 %ok, label %step, label %fail
step:
  %inc = add i32 %n, 1
  %done = icmp eq i32 %inc, 257
  br i1 %done, label %pass, label %frame
pass:
  ret i32 0
fail:
  ret i32 1
}
