; Exhaust the sign bits of all six visual and four waveform inputs to
; the coupling network. Repeat with the complementary lanes carrying data.
@x = internal global [16 x float] zeroinitializer
@y = internal global [16 x float] zeroinitializer
@weights = internal global [4096 x float] zeroinitializer
declare void @aaa10_init_weights(ptr)
declare void @aaa10_init_kan(ptr)
declare void @aaa_joint_encode(ptr,ptr,ptr,ptr,ptr)
declare void @aaa_joint_decode(ptr,ptr,ptr)
declare i32 @memcmp(ptr,ptr,i64)
define i32 @main() {
entry:
  %u = alloca [10 x float]
  %v = alloca [10 x float]
  %z = alloca [10 x float]
  %a = alloca [10 x i16]
  %b = alloca [10 x i16]
  %xa = getelementptr float, ptr @x, i32 8
  %ya = getelementptr float, ptr @y, i32 8
  call void @aaa10_init_weights(ptr @weights)
  call void @aaa10_init_kan(ptr @weights)
  br label %cases
cases:
  %mask = phi i32 [0,%entry],[%next,%advance]
  %mixed = icmp uge i32 %mask, 1024
  br label %fill
fill:
  %i = phi i32 [0,%cases],[%j,%fill]
  %offset = add i32 %i, 2
  %audio = icmp uge i32 %i, 6
  %index = select i1 %audio, i32 %offset, i32 %i
  %bit = shl i32 1, %i
  %and = and i32 %mask, %bit
  %toggle = icmp ne i32 %and, 0
  %shift = sub i32 %i, 5
  %value = sitofp i32 %shift to float
  %sample = fmul float %value, 0.125
  %normal = select i1 %mixed, float %sample, float 0.0
  %plain = select i1 %toggle, float 0.0, float %normal
  %signed = select i1 %toggle, float -0.0, float %normal
  %p = getelementptr float, ptr @x, i32 %index
  %q = getelementptr float, ptr @y, i32 %index
  store float %plain, ptr %p
  store float %signed, ptr %q
  %j = add i32 %i, 1
  %again = icmp ult i32 %j, 10
  br i1 %again, label %fill, label %measure
measure:
  call void @aaa_joint_encode(ptr @x,ptr %xa,ptr @weights,ptr %a,ptr %u)
  call void @aaa_joint_encode(ptr @y,ptr %ya,ptr @weights,ptr %b,ptr %v)
  call void @aaa_joint_decode(ptr %b,ptr @weights,ptr %z)
  %codes = call i32 @memcmp(ptr %a,ptr %b,i64 20)
  %state = call i32 @memcmp(ptr %u,ptr %v,i64 40)
  %decoded = call i32 @memcmp(ptr %v,ptr %z,i64 40)
  %diff = or i32 %codes, %state
  %error = or i32 %diff, %decoded
  %ok = icmp eq i32 %error, 0
  br i1 %ok, label %advance, label %fail
advance:
  %next = add i32 %mask, 1
  %more = icmp ult i32 %next, 2048
  br i1 %more, label %cases, label %done
done:
  ret i32 0
fail:
  ret i32 1
}
