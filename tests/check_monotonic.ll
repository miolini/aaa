; Quantization may create plateaus. Count them and reject reversals.
declare i32 @printf(ptr, ...)
@fmt = private constant [13 x i8] c"plateaus %d\0A\00"
declare float @tanh_r(float)
declare float @na_tanh_r(float)
define internal i1 @ordered(ptr %fn) {
entry:
  br label %loop
loop:
  %i = phi i32 [ -262144, %entry ], [ %inc, %step ]
  %prev = phi float [ -1.0, %entry ], [ %y, %step ]
  %ties = phi i32 [ 0, %entry ], [ %count, %step ]
  %v = sitofp i32 %i to float
  %x = fmul float %v, 0.000244140625
  %y = call float %fn(float %x)
  %cap = fcmp ole float %y, 1.0
  %up = fcmp oge float %y, %prev
  %same = fcmp oeq float %y, %prev
  %tie = zext i1 %same to i32
  %count = add i32 %ties, %tie
  %ok = and i1 %cap, %up
  br i1 %ok, label %step, label %fail
step:
  %inc = add i32 %i, 1
  %done = icmp eq i32 %i, 262144
  br i1 %done, label %pass, label %loop
pass:
  call i32 (ptr, ...) @printf(ptr @fmt, i32 %count)
  %limited = icmp ult i32 %count, 5243
  ret i1 %limited
fail:
  ret i1 false
}
define i32 @main() {
  %a = call i1 @ordered(ptr @tanh_r)
  %b = call i1 @ordered(ptr @na_tanh_r)
  %ok = and i1 %a, %b
  %ret = select i1 %ok, i32 0, i32 1
  ret i32 %ret
}
