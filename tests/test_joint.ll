; Quantized common code must depend on both inputs, and a single changed
; coordinate must affect both synthesis paths. Test with nonzero trained
; projection slots and compare the range coded round trip exactly.
declare void @aaa_joint_encode(ptr, ptr, ptr, ptr, ptr)
declare void @aaa_joint_decode(ptr, ptr, ptr)
declare void @aaa_joint_shift(ptr, ptr, ptr, i64, i64, i64, float)
declare void @aaa10_reference(ptr, ptr, i64, i64, i32)
declare void @rc_enc_init(ptr, ptr, i64)
declare i64 @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa10_rc_encode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_rc_decode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare i32 @memcmp(ptr, ptr, i64)

@w = private global [4096 x float] zeroinitializer
@silence = private constant [8 x float] zeroinitializer
@signal = private constant [8 x float] [float 0.5, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0, float 0.0]
; Four tokens exercise repetition, vertical reuse, zero, sign and escapes.
@codes = private constant [24 x i16] [
  i16 0, i16 -1, i16 1, i16 -32768, i16 32767, i16 2,
  i16 0, i16 -1, i16 2, i16 3, i16 -4, i16 -2,
  i16 1, i16 0, i16 1, i16 -32768, i16 0, i16 2,
  i16 1, i16 -1, i16 0, i16 0, i16 -4, i16 -2]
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
  ; The nonlinear inverse moves the first rounded symbol from 16 to 17.
  %av_ok = icmp eq i16 %v, 17
  call void @aaa_joint_encode(ptr @signal, ptr @silence, ptr @w, ptr %q, ptr %origin)
  %ap = getelementptr i16, ptr %q, i64 6
  %a = load i16, ptr %ap
  %va_ok = icmp eq i16 %a, 16
  call void @aaa_joint_encode(ptr @signal, ptr @signal, ptr @w, ptr %q, ptr %origin)
  call void @rc_enc_init(ptr %rc, ptr %buf, i64 1024)
  call void @aaa10_rc_encode_scale(ptr %rc, ptr %q, ptr @w, i64 1, i64 1, i64 10, i64 1)
  %copy = alloca [24 x i16], align 8
  call void @aaa10_reference(ptr %rc, ptr @codes, i64 4, i64 2, i32 0)
  %len = call i64 @rc_enc_finish(ptr %rc)
  call void @rc_dec_init(ptr %rc, ptr %buf, i64 %len)
  call void @aaa10_rc_decode_scale(ptr %rc, ptr %decoded, ptr @w, i64 1, i64 1, i64 10, i64 1)
  call void @aaa10_reference(ptr %rc, ptr %copy, i64 4, i64 2, i32 1)
  %ref_diff = call i32 @memcmp(ptr %copy, ptr @codes, i64 48)
  %ref_ok = icmp eq i32 %ref_diff, 0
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
  %legacy = and i1 %io, %round
  %prior_ok = and i1 %legacy, %ref_ok
  %kan_ok = call i1 @check_joint_kan()
  %ok = and i1 %prior_ok, %kan_ok
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}

; The same shared history must produce the same update at both peers and
; on a rate control retry. A key packet must be independent of history.
declare void @aaa_cross_commit(ptr, ptr)
declare void @aaa_joint_kan(ptr, ptr, ptr, i64, i64)
@zero_q = private constant [10 x i16] zeroinitializer
@event = private constant [10 x i16] [i16 8, i16 0, i16 0, i16 0, i16 0, i16 0, i16 -8, i16 0, i16 0, i16 0]
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
define private i1 @check_joint_kan() {
  %past = alloca [910 x float], align 16
  %a = alloca [910 x float], align 16
  %b = alloca [910 x float], align 16
  %q = alloca [10 x i16], align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %q, ptr @zero_q, i64 20, i1 false)
  call void @aaa_joint_kan(ptr %q, ptr %b, ptr %past, i64 1, i64 0)
  call void @llvm.memcpy.p0.p0.i64(ptr %q, ptr @event, i64 20, i1 false)
  call void @aaa_joint_kan(ptr %q, ptr %past, ptr %a, i64 0, i64 0)
  call void @aaa_joint_kan(ptr %q, ptr %past, ptr %b, i64 0, i64 1)
  %d = call i32 @memcmp(ptr %a, ptr %b, i64 3640)
  %same = icmp eq i32 %d, 0
  ; x6 -> output 0 and x0 -> output 6 learn in opposite directions.
  %av = getelementptr float, ptr %a, i64 590
  %va = getelementptr float, ptr %a, i64 56
  %av_w = load float, ptr %av
  %va_w = load float, ptr %va
  %positive = fcmp ogt float %av_w, 0.0
  %negative = fcmp olt float %va_w, 0.0
  %temporal = and i1 %positive, %negative
  %model = alloca [4096 x float], align 16
  store [4096 x float] zeroinitializer, ptr %model
  call void @aaa_cross_commit(ptr %a, ptr %model)
  %ca = getelementptr float, ptr %model, i64 3602
  %cv = getelementptr float, ptr %model, i64 3722
  %wa = load float, ptr %ca
  %wv = load float, ptr %cv
  %left = fcmp olt float %wa, 0.0
  %right = fcmp ogt float %wv, 0.0
  %coupled = and i1 %left, %right
  ; Simulate a rate retry with the trained coupling. A tentative encode
  ; must leave every weight unchanged until both peers commit.
  %peer = alloca [4096 x float], align 16
  store [4096 x float] zeroinitializer, ptr %peer
  call void @aaa_cross_commit(ptr %b, ptr %peer)
  %symbols = alloca [10 x i16], align 8
  %sender = alloca [10 x float], align 16
  %receiver = alloca [10 x float], align 16
  call void @aaa_joint_encode(ptr @signal, ptr @silence, ptr %model, ptr %symbols, ptr %sender)
  call void @aaa_joint_encode(ptr @signal, ptr @signal, ptr %model, ptr %symbols, ptr %sender)
  call void @aaa_joint_decode(ptr %symbols, ptr %peer, ptr %receiver)
  %model_diff = call i32 @memcmp(ptr %model, ptr %peer, i64 16384)
  %origin_diff = call i32 @memcmp(ptr %sender, ptr %receiver, i64 40)
  %unchanged = icmp eq i32 %model_diff, 0
  %decoded_ok = icmp eq i32 %origin_diff, 0
  %peers = and i1 %unchanged, %decoded_ok
  %adapted = and i1 %temporal, %coupled
  %both = and i1 %adapted, %peers
  call void @aaa_joint_kan(ptr %q, ptr %past, ptr %b, i64 0, i64 0)
  %r = call i32 @memcmp(ptr %a, ptr %b, i64 3640)
  %retry = icmp eq i32 %r, 0
  call void @aaa_joint_kan(ptr %q, ptr %a, ptr %past, i64 0, i64 0)
  %wire = load i16, ptr %q
  %learned = icmp slt i16 %wire, 0
  call void @aaa_joint_kan(ptr %q, ptr %b, ptr %a, i64 0, i64 1)
  %dr = call i32 @memcmp(ptr %q, ptr @event, i64 20)
  %exact = icmp eq i32 %dr, 0
  %dd = call i32 @memcmp(ptr %past, ptr %a, i64 3640)
  %sync = icmp eq i32 %dd, 0
  call void @aaa_joint_kan(ptr %q, ptr %past, ptr %a, i64 1, i64 1)
  %clear = load float, ptr %av
  %reset = fcmp oeq float %clear, 0.0
  %aa = and i1 %same, %both
  %bb = and i1 %retry, %learned
  %cc = and i1 %sync, %exact
  %ab = and i1 %aa, %bb
  %abc = and i1 %ab, %cc
  %all = and i1 %abc, %reset
  ret i1 %all
}
