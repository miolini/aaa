; Verify each incomplete token against explicit last sample replication.
; Fitting must ignore the repeated samples and arbitrary bytes after valid.
declare void @aaa10_init_weights(ptr)
declare void @aaa10_init_kan(ptr)
declare void @aaa10_audio_enc(ptr,ptr,ptr,ptr,ptr,i64,i64)
declare void @aaa10_fit_audio(ptr,ptr,ptr,ptr,i64,i64,i64)
declare i32 @memcmp(ptr,ptr,i64)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
@w = internal global [4096 x float] zeroinitializer
@g = internal global [8 x float] zeroinitializer
@lengths = internal constant [4 x i64] [i64 8,i64 1472,i64 1600,i64 4096]

define internal i1 @check(i64 %frames, i64 %valid, i64 %ch) {
entry:
  %pcm = alloca [8192 x i16], align 16
  %pad = alloca [8192 x i16], align 16
  %a = alloca [2049 x float], align 16
  %b = alloca [4097 x float], align 16
  %c = alloca [2049 x float], align 16
  %d = alloca [4097 x float], align 16
  %w1 = alloca [4096 x float], align 16
  %w2 = alloca [4096 x float], align 16
  %n = mul i64 %frames, %ch
  %limit = mul i64 %valid, %ch
  br label %fill
fill:
  %i = phi i64 [0,%entry],[%next,%fill]
  %in = icmp ult i64 %i, %limit
  %last = sub i64 %limit, %ch
  %lane = urem i64 %i, %ch
  %edge = add i64 %last, %lane
  %src = select i1 %in, i64 %i, i64 %edge
  %mix = mul i64 %src, 19771
  %base = add i64 %mix, 32003
  %sample = trunc i64 %base to i16
  %poison = xor i16 %sample, -1
  %value = select i1 %in, i16 %sample, i16 %poison
  %x = getelementptr i16, ptr %pcm, i64 %i
  %y = getelementptr i16, ptr %pad, i64 %i
  store i16 %value, ptr %x
  store i16 %sample, ptr %y
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %fill, label %compare
compare:
  %coarse = mul i64 %frames, 2
  %fine = mul i64 %frames, 4
  %p = getelementptr i8, ptr %a, i64 %coarse
  %q = getelementptr i8, ptr %b, i64 %fine
  call void @llvm.memset.p0.i64(ptr %a, i8 -1, i64 %coarse, i1 false)
  call void @llvm.memset.p0.i64(ptr %b, i8 -1, i64 %fine, i1 false)
  call void @llvm.memset.p0.i64(ptr %c, i8 0, i64 %coarse, i1 false)
  call void @llvm.memset.p0.i64(ptr %d, i8 0, i64 %fine, i1 false)
  store i32 12345, ptr %p
  store i32 67890, ptr %q
  call void @aaa10_audio_enc(ptr %pcm, ptr @g, ptr @w, ptr %a, ptr %b, i64 %valid, i64 %ch)
  call void @aaa10_audio_enc(ptr %pad, ptr @g, ptr @w, ptr %c, ptr %d, i64 %frames, i64 %ch)
  %pa = load i32, ptr %p
  %pb = load i32, ptr %q
  %over1 = xor i32 %pa, 12345
  %over2 = xor i32 %pb, 67890
  %m1 = call i32 @memcmp(ptr %a, ptr %c, i64 %coarse)
  %m2 = call i32 @memcmp(ptr %b, ptr %d, i64 %fine)
  call void @llvm.memcpy.p0.p0.i64(ptr %w1, ptr @w, i64 16384, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %w2, ptr @w, i64 16384, i1 false)
  call void @aaa10_fit_audio(ptr %a, ptr %b, ptr %w1, ptr %pcm, i64 %frames, i64 %ch, i64 %valid)
  call void @aaa10_fit_audio(ptr %c, ptr %d, ptr %w2, ptr %pad, i64 %frames, i64 %ch, i64 %valid)
  %m3 = call i32 @memcmp(ptr %w1, ptr %w2, i64 16384)
  %m4 = call i32 @memcmp(ptr %w1, ptr @w, i64 16384)
  %guards = or i32 %over1, %over2
  %both = or i32 %m1, %m2
  %same = or i32 %both, %m3
  %bad = or i32 %same, %guards
  %equal = icmp eq i32 %bad, 0
  %changed = icmp ne i32 %m4, 0
  %ok = and i1 %equal, %changed
  ret i1 %ok
}

define i32 @main() {
entry:
  call void @aaa10_init_weights(ptr @w)
  call void @aaa10_init_kan(ptr @w)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%pass]
  %index = lshr i64 %i, 4
  %ptr = getelementptr i64, ptr @lengths, i64 %index
  %size = load i64, ptr %ptr
  %missing = and i64 %i, 7
  %valid = sub i64 %size, %missing
  %flag = and i64 %i, 8
  %mono = icmp eq i64 %flag, 0
  %ch = select i1 %mono, i64 1, i64 2
  %ok = call i1 @check(i64 %size, i64 %valid, i64 %ch)
  %next = add i64 %i, 1
  br i1 %ok, label %pass, label %fail
pass:
  %more = icmp ult i64 %next, 64
  br i1 %more, label %loop, label %done
fail:
  %code = trunc i64 %next to i32
  ret i32 %code
done:
  ret i32 0
}
