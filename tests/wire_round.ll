; The generated @wire_step function uses the encoder's Q12 instruction
; sequence. Probe each integer boundary from one quarter step below.
declare i16 @wire_step(float)
define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %j, %next ]
  %n = uitofp i32 %i to float
  %above = fadd float %n, 0.75
  %q = fmul float %above, 0.000244140625
  %v = call i16 @wire_step(float %q)
  %actual = zext i16 %v to i32
  %low = icmp eq i32 %i, 0
  %high = icmp ugt i32 %i, 65535
  %min = select i1 %low, i32 1, i32 %i
  %expected = select i1 %high, i32 65535, i32 %min
  %same = icmp eq i32 %actual, %expected
  br i1 %same, label %next, label %fail
next:
  %j = add i32 %i, 1
  %end = icmp eq i32 %j, 65537
  br i1 %end, label %pass, label %loop
pass:
  ret i32 0
fail:
  ret i32 1
}
