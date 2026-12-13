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

; Convert only ordered, representable means. At this magnitude f32
; spacing exceeds the half unit added by round_f32_i32.
define i1 @mean_ok(float %mu) alwaysinline {
  %lo = fcmp oge float %mu, -2147483648.0
  %hi = fcmp olt float %mu, 2147483648.0
  %ok = and i1 %lo, %hi
  br i1 %ok, label %done, label %fail
fail:
  store i1 true, ptr @bad_coordinate
  ret i1 false
done:
  ret i1 true
}

; The ten joint innovations may use all of signed i16. Compute the
; permitted residual window in i64 before doing the original addition.
define i1 @delta_ok(i32 %prediction, i32 %residual) alwaysinline {
  %p = sext i32 %prediction to i64
  %d = sext i32 %residual to i64
  %lo = sub i64 -32768, %p
  %hi = sub i64 32767, %p
  %l = icmp sge i64 %d, %lo
  %h = icmp sle i64 %d, %hi
  %valid = and i1 %l, %h
  br i1 %valid, label %done, label %fail
fail:
  store i1 true, ptr @bad_coordinate
  ret i1 false
done:
  ret i1 true
}
