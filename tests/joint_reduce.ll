; Verify the actual horizontal distortion used by integer search, including
; coordinate masks spanning the four trailing cross modal outputs.
declare void @aaa10_init_weights(ptr)
declare void @aaa10_init_kan(ptr)
declare void @aaa_joint_decode(ptr,ptr,ptr)
declare float @joint_error(ptr,ptr,ptr,ptr,float)
@q = private constant [10 x i16] [i16 15,i16 -41,i16 0,i16 7,i16 -3,i16 11,i16 32,i16 99,i16 -12,i16 1]
@w = internal global [4096 x float] zeroinitializer
define i32 @main() {
entry:
  %ref = alloca [10 x float]
  %scratch = alloca [10 x float]
  %target = alloca [10 x float]
  call void @aaa10_init_weights(ptr @w)
  call void @aaa10_init_kan(ptr @w)
  call void @aaa_joint_decode(ptr @q,ptr @w,ptr %ref)
  br label %test
test:
  %mask = phi i32 [0,%entry],[%next,%advance]
  br label %lane
lane:
  %i = phi i32 [0,%test],[%j,%lane]
  %sum = phi float [0.0,%test],[%add,%lane]
  %p = getelementptr float, ptr %ref, i32 %i
  %x = load float, ptr %p
  %bit = shl i32 1, %i
  %sel = and i32 %mask, %bit
  %enabled = icmp ne i32 %sel, 0
  %scale = uitofp i32 %bit to float
  %amp = fmul float %scale, 0.015625
  %d = select i1 %enabled, float %amp, float 0.0
  %y = fsub float %x, %d
  %dest = getelementptr float, ptr %target, i32 %i
  store float %y, ptr %dest
  %error = fsub float %x, %y
  %square = fmul float %error, %error
  %add = fadd float %sum, %square
  %j = add i32 %i, 1
  %more = icmp ult i32 %j, 10
  br i1 %more, label %lane, label %check
check:
  %cost = call float @joint_error(ptr @q,ptr @w,ptr %target,ptr %scratch,float 1.0e15)
  %eq = fcmp oeq float %add, %cost
  %zero = icmp eq i32 %mask, 0
  %positive = fcmp ogt float %cost, 0.0
  %live = xor i1 %zero, %positive
  %valid = and i1 %eq, %live
  br i1 %valid, label %advance, label %bad
advance:
  %next = add i32 %mask, 1
  %again = icmp ult i32 %next, 1024
  br i1 %again, label %test, label %done
done:
  ret i32 0
bad:
  ret i32 1
}
