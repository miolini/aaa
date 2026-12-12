; Quantized common code must depend on both inputs, and a single changed
; coordinate must affect both synthesis paths. Test with nonzero trained
; projection slots and compare the range coded round trip exactly.
declare void @aaa_joint_encode(ptr, ptr, ptr, ptr, ptr)
declare void @aaa_joint_decode(ptr, ptr, ptr)
declare void @aaa_joint_shift(ptr, ptr, ptr, i64, i64, i64, float)
declare void @rc_enc_init(ptr, ptr, i64)
declare i64 @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa10_rc_encode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_rc_decode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare i32 @memcmp(ptr, ptr, i64)

@w = private global [4096 x float] zeroinitializer
@silence = private constant [8 x float] zeroinitializer
@signal = private constant [8 x float] [float 0.5, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0]
@features = private global [12 x float] zeroinitializer

define i32 @main() {
entry:
  %q = alloca [10 x i16], align 8
  %decoded = alloca [10 x i16], align 8
  %origin = alloca [10 x float], align 8
  %out = alloca [10 x float], align 8
  %rc = alloca [64 x i8], align 8
  %buf = alloca [1024 x i8], align 8
  %va = getelementptr float, ptr @w, i64 2560
  %av = getelementptr float, ptr @w, i64 2496
  store float 1.0, ptr %va
  store float 1.0, ptr %av
  call void @aaa_joint_encode(ptr @silence, ptr @signal, ptr @w, ptr %q, ptr %origin)
  %v = load i16, ptr %q
  %av_ok = icmp eq i16 %v, 8
  call void @aaa_joint_encode(ptr @signal, ptr @silence, ptr @w, ptr %q, ptr %origin)
  %ap = getelementptr i16, ptr %q, i64 6
  %a = load i16, ptr %ap
  %va_ok = icmp eq i16 %a, 8
  call void @aaa_joint_encode(ptr @signal, ptr @signal, ptr @w, ptr %q, ptr %origin)
  call void @rc_enc_init(ptr %rc, ptr %buf, i64 1024)
  call void @aaa10_rc_encode_scale(ptr %rc, ptr %q, ptr @w, i64 1, i64 1, i64 10, i64 1)
  %len = call i64 @rc_enc_finish(ptr %rc)
  call void @rc_dec_init(ptr %rc, ptr %buf, i64 %len)
  call void @aaa10_rc_decode_scale(ptr %rc, ptr %decoded, ptr @w, i64 1, i64 1, i64 10, i64 1)
  %diff = call i32 @memcmp(ptr %decoded, ptr %q, i64 20)
  %same = icmp eq i32 %diff, 0
  call void @aaa_joint_decode(ptr %decoded, ptr @w, ptr %out)
  %rd = call i32 @memcmp(ptr %origin, ptr %out, i64 40)
  %exact = icmp eq i32 %rd, 0
  %v0 = load float, ptr %out
  %ap0 = getelementptr float, ptr %out, i64 6
  %a0 = load float, ptr %ap0
  store i16 0, ptr %decoded
  call void @aaa_joint_decode(ptr %decoded, ptr @w, ptr %out)
  call void @aaa_joint_shift(ptr @features, ptr @features, ptr %out, i64 2, i64 6, i64 0, float 1.0)
  %vp = getelementptr float, ptr @features, i64 6
  %v1 = load float, ptr %vp
  %a1 = load float, ptr %ap0
  %vc = fcmp one float %v0, %v1
  %ac = fcmp one float %a0, %a1
  %input = and i1 %av_ok, %va_ok
  %round = and i1 %same, %exact
  %output = and i1 %vc, %ac
  %io = and i1 %input, %output
  %ok = and i1 %io, %round
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
