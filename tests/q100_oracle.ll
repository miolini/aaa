; Independent integer reference for the Q100 MLIR entropy KAN.
; Operate on one knot at a time. Return the contribution before the
; signed gradient update. Negative division must round toward zero.
define internal i32 @knot(ptr %p, i32 %weight, i32 %error) {
  %v = load i16, ptr %p, align 2
  %x = sext i16 %v to i32
  %contribution = mul i32 %weight, %x
  %g = mul i32 %weight, %error
  %d = sdiv i32 %g, 2048
  %value = add i32 %x, %d
  %high = icmp sgt i32 %value, 16384
  %low = icmp slt i32 %value, -16384
  %t = select i1 %high, i32 16384, i32 %value
  %clipped = select i1 %low, i32 -16384, i32 %t
  %n = trunc i32 %clipped to i16
  store i16 %n, ptr %p, align 2
  ret i32 %contribution
}

define internal i32 @spline(ptr %bank, i32 %x, i32 %error) {
  %last = icmp eq i32 %x, 256
  %bucket = udiv i32 %x, 32
  %i = select i1 %last, i32 7, i32 %bucket
  %origin = mul i32 %i, 32
  %r = sub i32 %x, %origin
  %l = sub i32 32, %r
  %a = getelementptr i16, ptr %bank, i32 %i
  %b = getelementptr i16, ptr %a, i32 1
  %first = call i32 @knot(ptr %a, i32 %l, i32 %error)
  %second = call i32 @knot(ptr %b, i32 %r, i32 %error)
  %sum = add i32 %first, %second
  ret i32 %sum
}

define i32 @q100_kan(ptr %model, i64 %prefix, i32 %previous, i32 %ones, i32 %error) {
  %i = mul i64 %prefix, 18
  %p = getelementptr i16, ptr %model, i64 %i
  %q = getelementptr i16, ptr %p, i64 9
  %zero = icmp eq i32 %previous, 0
  %v = mul i32 %previous, 7
  %scaled = udiv i32 %v, 8
  %nz = add i32 %scaled, 32
  %x = select i1 %zero, i32 0, i32 %nz
  %y = mul i32 %ones, 8
  %a = call i32 @spline(ptr %p, i32 %x, i32 %error)
  %b = call i32 @spline(ptr %q, i32 %y, i32 %error)
  %s = add i32 %a, %b
  %neg = icmp slt i32 %s, 0
  %opposite = sub i32 0, %s
  %mag = select i1 %neg, i32 %opposite, i32 %s
  %den = add i32 %mag, 8192
  %num = mul i32 %mag, 2047
  %step = udiv i32 %num, %den
  %below = sub i32 2048, %step
  %above = add i32 2048, %step
  %p0 = select i1 %neg, i32 %below, i32 %above
  ret i32 %p0
}
