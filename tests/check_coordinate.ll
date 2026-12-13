@exhausted = global i1 false
@bad_coordinate = external global i1
declare void @aaa10_reference(ptr, ptr, i64, i64, i32)
declare void @rc_enc_init(ptr, ptr, i64)
declare void @rc_dec_init(ptr, ptr, i64)
declare i64 @rc_enc_finish(ptr)
declare i1 @absolute_ok(i32)
define void @price(i32 %a, i32 %b, i32 %c) { ret void }
define void @forecast_escape(i32 %a, i32 %b) { ret void }
define void @observed_escape() { ret void }

; Encode a real escape into the last of the six reference coordinates.
; An invalid escape must leave its destination untouched.
define i1 @probe(i16 %x, i1 %invalid) {
  %rc = alloca [64 x i8], align 8
  %buf = alloca [256 x i8]
  %q = alloca [6 x i16]
  store [6 x i16] zeroinitializer, ptr %q, align 2
  %last = getelementptr i16, ptr %q, i64 5
  store i16 %x, ptr %last
  store i1 false, ptr @bad_coordinate
  call void @rc_enc_init(ptr %rc, ptr %buf, i64 256)
  call void @aaa10_reference(ptr %rc, ptr %q, i64 1, i64 1, i32 0)
  %n = call i64 @rc_enc_finish(ptr %rc)
  store i16 30583, ptr %last
  call void @rc_dec_init(ptr %rc, ptr %buf, i64 %n)
  call void @aaa10_reference(ptr %rc, ptr %q, i64 1, i64 1, i32 1)
  %reject = load i1, ptr @bad_coordinate
  %flag = icmp eq i1 %reject, %invalid
  %expected = select i1 %invalid, i16 30583, i16 %x
  %got = load i16, ptr %last
  %match = icmp eq i16 %expected, %got
  %ok = and i1 %flag, %match
  ret i1 %ok
}

define i32 @main() {
  %a = call i1 @probe(i16 -2047, i1 false)
  %b = call i1 @probe(i16 2047, i1 false)
  %c = call i1 @probe(i16 -2048, i1 true)
  %d = call i1 @probe(i16 2048, i1 true)
  %e = call i1 @probe(i16 -32768, i1 true)
  %f = call i1 @absolute_ok(i32 65537)
  %g = call i1 @absolute_ok(i32 -65537)
  %h = or i1 %f, %g
  %i = and i1 %a, %b
  %j = and i1 %c, %d
  %k = and i1 %i, %j
  %l = and i1 %k, %e
  %m = load i1, ptr @exhausted
  %n = or i1 %m, %h
  %p = xor i1 %l, true
  %fail = or i1 %p, %n
  %rc = zext i1 %fail to i32
  ret i32 %rc
}
