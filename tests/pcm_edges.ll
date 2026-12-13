; Single file test decoder. Reuse the accepted common latent tensors.
; Only the private model and shadow PCM are writable on this path.
declare void @aaa10_audio_dec(ptr, ptr, ptr, ptr, i64, i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare i64 @write(i32, ptr, i64)
declare void @abort() noreturn
@shadow = internal global [8192 x i16] zeroinitializer, align 16
@capacity = internal global i64 0

define void @mute_pcm(ptr %coarse, ptr %detail, ptr %w, i64 %frames, i64 %channels) {
entry:
  %valid = icmp ule i64 %frames, 4096
  %stereo = icmp ule i64 %channels, 2
  %fits = and i1 %valid, %stereo
  br i1 %fits, label %run, label %error
run:
  %copy = alloca [4096 x float], align 16
  call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr %w, i64 16384, i1 false)
  %knots = getelementptr float, ptr %copy, i64 3840
  call void @llvm.memset.p0.i64(ptr %knots, i8 0, i64 480, i1 false)
  %n = mul i64 %frames, %channels
  store i64 %n, ptr @capacity
  call void @aaa10_audio_dec(ptr %coarse, ptr %detail, ptr %copy, ptr @shadow, i64 %frames, i64 %channels)
  ret void
error:
  call void @abort()
  unreachable
}

; Emit only valid sample pairs, never the packet padding.
define void @emit_pcm(i64 %n) {
entry:
  %limit = load i64, ptr @capacity
  %fits = icmp ule i64 %n, %limit
  br i1 %fits, label %emit, label %error
emit:
  %bytes = mul i64 %n, 2
  %ret = call i64 @write(i32 3, ptr @shadow, i64 %bytes)
  %ok = icmp eq i64 %ret, %bytes
  br i1 %ok, label %done, label %error
done:
  store i64 0, ptr @capacity
  ret void
error:
  call void @abort()
  unreachable
}
