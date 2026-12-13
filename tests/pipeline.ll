; Emit packed observations from the same workload in two native builds.
declare void @aaa_joint_encode(ptr, ptr, ptr, ptr, ptr)
declare void @aaa_joint_kan(ptr, ptr, ptr, i64, i64)
declare float @na_silu_deriv(float)
declare i64 @write(i32, ptr, i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
@prev = internal global [910 x float] zeroinitializer
@next = internal global [910 x float] zeroinitializer
@w = internal global [4096 x float] zeroinitializer

define i32 @main() {
entry:
  %v = alloca [16 x float], align 8
  %a = getelementptr float, ptr %v, i64 8
  %h = alloca [10 x float], align 8
  %q = alloca [10 x i16], align 8
  %g = alloca float
  br label %init
init:
  %k = phi i64 [ 0, %entry ], [ %nk, %init ]
  %mod = urem i64 %k, 17
  %shift = sub i64 %mod, 8
  %f = sitofp i64 %shift to float
  %z = fmul float %f, 0.015625
  %w = getelementptr float, ptr @w, i64 %k
  store float %z, ptr %w
  %nk = add i64 %k, 1
  %ready = icmp eq i64 %nk, 4096
  br i1 %ready, label %loop, label %init
loop:
  %i = phi i64 [ 0, %init ], [ %j, %step ]
  %seed = phi i32 [ 71, %init ], [ %rand, %step ]
  br label %fill
fill:
  %l = phi i64 [ 0, %loop ], [ %m, %fill ]
  %r = phi i32 [ %seed, %loop ], [ %rand, %fill ]
  %mul = mul i32 %r, 1664525
  %rand = add i32 %mul, 1013904223
  %high = ashr i32 %rand, 20
  %num = sitofp i32 %high to float
  %x = fmul float %num, 0.00048828125
  %p = getelementptr float, ptr %v, i64 %l
  store float %x, ptr %p
  %m = add i64 %l, 1
  %full = icmp eq i64 %m, 16
  br i1 %full, label %run, label %fill
run:
  %deriv = call float @na_silu_deriv(float %x)
  store float %deriv, ptr %g
  call void @aaa_joint_encode(ptr %v, ptr %a, ptr @w, ptr %q, ptr %h)
  %pos = urem i64 %i, 61
  %key = icmp eq i64 %pos, 0
  %reset = zext i1 %key to i64
  call void @aaa_joint_kan(ptr %q, ptr @prev, ptr @next, i64 %reset, i64 0)
  call void @llvm.memcpy.p0.p0.i64(ptr @prev, ptr @next, i64 3640, i1 false)
  %a1 = call i64 @write(i32 1, ptr %g, i64 4)
  %a2 = call i64 @write(i32 1, ptr %h, i64 40)
  %a3 = call i64 @write(i32 1, ptr %q, i64 20)
  %a4 = call i64 @write(i32 1, ptr @next, i64 3640)
  %t = add i64 %a1, %a2
  %u = add i64 %a3, %a4
  %total = add i64 %t, %u
  %ok = icmp eq i64 %total, 3704
  br i1 %ok, label %step, label %fail
step:
  %j = add i64 %i, 1
  %done = icmp eq i64 %j, 512
  br i1 %done, label %pass, label %loop
pass:
  ret i32 0
fail:
  ret i32 1
}
