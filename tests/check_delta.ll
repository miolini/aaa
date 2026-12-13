@exhausted = global i1 false
@bad_coordinate = external global i1
@weights = internal global [4096 x float] zeroinitializer, align 64
declare void @rc_enc_init(ptr, ptr, i64)
declare void @rc_dec_init(ptr, ptr, i64)
declare i64 @rc_enc_finish(ptr)
declare void @aaa10_rc_encode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_rc_decode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare i1 @delta_ok(i32,i32)
declare i1 @mean_ok(float)
define void @price(i32 %a, i32 %b, i32 %c) { ret void }
define void @forecast_escape(i32 %a, i32 %b) { ret void }
define void @observed_escape() { ret void }

; Change just the neural mean bias at decode. Entropy probabilities
; stay fixed so the innovation arriving at the store is known exactly.
define i1 @probe(i16 %innovation, float %bias, i1 %invalid, i16 %want) {
  %rc = alloca [64 x i8], align 8
  %buf = alloca [256 x i8]
  %q = alloca i16
  %b = getelementptr float, ptr @weights, i64 4064
  store float 0.0, ptr %b
  store i16 %innovation, ptr %q
  store i1 false, ptr @bad_coordinate
  call void @rc_enc_init(ptr %rc, ptr %buf, i64 256)
  call void @aaa10_rc_encode_scale(ptr %rc, ptr %q, ptr @weights, i64 1, i64 1, i64 1, i64 0)
  %n = call i64 @rc_enc_finish(ptr %rc)
  store i16 1234, ptr %q
  store float %bias, ptr %b
  call void @rc_dec_init(ptr %rc, ptr %buf, i64 %n)
  call void @aaa10_rc_decode_scale(ptr %rc, ptr %q, ptr @weights, i64 1, i64 1, i64 1, i64 0)
  %reject = load i1, ptr @bad_coordinate
  %flag = icmp eq i1 %reject, %invalid
  %got = load i16, ptr %q
  %match = icmp eq i16 %want, %got
  %ok = and i1 %flag, %match
  ret i1 %ok
}
define i32 @main() {
  %a = call i1 @probe(i16 10, float 32757.0, i1 false, i16 32767)
  %b = call i1 @probe(i16 -10, float -32758.0, i1 false, i16 -32768)
  %c = call i1 @probe(i16 10, float 32758.0, i1 true, i16 1234)
  %d = call i1 @probe(i16 -10, float -32759.0, i1 true, i16 1234)
  %e = call i1 @probe(i16 1, float 2147483648.0, i1 true, i16 1234)
  %f = call i1 @delta_ok(i32 2147483647, i32 2147483647)
  %g = call i1 @delta_ok(i32 -2147483648, i32 -2147483648)
  %h = or i1 %f, %g
  %i = and i1 %a, %b
  %j = and i1 %c, %d
  %k = and i1 %i, %j
  %l = and i1 %k, %e
  %m = load i1, ptr @exhausted
  %n = or i1 %m, %h
  %p = xor i1 %l, true
  %fail = or i1 %p, %n
  %nan = call i1 @mean_ok(float 0x7FF8000000000000)
  %bad = or i1 %fail, %nan
  %rc = zext i1 %bad to i32
  ret i32 %rc
}
