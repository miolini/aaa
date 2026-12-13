; Parse reference activations at full escape precision before narrowing.
; The AA12 coarse quantizer saturates both signs at 2047.
@bad_coordinate = global i1 false

define i1 @absolute_ok(i32 %value) alwaysinline {
  %lo = icmp sge i32 %value, -2047
  %hi = icmp sle i32 %value, 2047
  %ok = and i1 %lo, %hi
  br i1 %ok, label %done, label %fail
fail:
  store i1 true, ptr @bad_coordinate
  ret i1 false
done:
  ret i1 true
}
