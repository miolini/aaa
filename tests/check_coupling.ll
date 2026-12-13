declare void @joint_layer(ptr, ptr, i64, i64, i64, i64, i64, float, i1)
declare float @llvm.fabs.f32(float)
declare i32 @memcmp(ptr, ptr, i64)
@w = internal global [4096 x float] zeroinitializer

define i32 @main() {
entry:
  %input = alloca [10 x float]
  %h = alloca [10 x float]
  br label %weights
weights:
  %k = phi i64 [ 2496, %entry ], [ %nk, %weights ]
  %rem = urem i64 %k, 13
  %center = sub i64 %rem, 6
  %f = sitofp i64 %center to float
  %v = fmul float %f, 0.015625
  %p = getelementptr float, ptr @w, i64 %k
  store float %v, ptr %p
  %nk = add i64 %k, 1
  %ready = icmp eq i64 %nk, 3840
  br i1 %ready, label %vector, label %weights
vector:
  %n = phi i32 [ 0, %weights ], [ %next, %step ]
  %seed = phi i32 [ 731, %weights ], [ %rand, %step ]
  br label %fill
fill:
  %i = phi i64 [ 0, %vector ], [ %j, %fill ]
  %s = phi i32 [ %seed, %vector ], [ %rand, %fill ]
  %a = mul i32 %s, 1664525
  %rand = add i32 %a, 1013904223
  %b = ashr i32 %rand, 21
  %t = sitofp i32 %b to float
  %x = fmul float %t, 0.0009765625
  %in = getelementptr float, ptr %input, i64 %i
  %out = getelementptr float, ptr %h, i64 %i
  store float %x, ptr %in
  store float %x, ptr %out
  %j = add i64 %i, 1
  %full = icmp eq i64 %j, 10
  br i1 %full, label %transform, label %fill
transform:
  call void @joint_layer(ptr %h, ptr @w, i64 6, i64 0, i64 4, i64 6, i64 2496, float 0.5, i1 false)
  call void @joint_layer(ptr %h, ptr @w, i64 0, i64 6, i64 6, i64 4, i64 2560, float 0.5, i1 false)
  %d = call i32 @memcmp(ptr %h, ptr %input, i64 40)
  %changed = icmp ne i32 %d, 0
  call void @joint_layer(ptr %h, ptr @w, i64 0, i64 6, i64 6, i64 4, i64 2560, float -0.5, i1 false)
  call void @joint_layer(ptr %h, ptr @w, i64 6, i64 0, i64 4, i64 6, i64 2496, float -0.5, i1 false)
  br i1 %changed, label %compare, label %fail
compare:
  %l = phi i64 [ 0, %transform ], [ %m, %advance ]
  %ip = getelementptr float, ptr %input, i64 %l
  %op = getelementptr float, ptr %h, i64 %l
  %orig = load float, ptr %ip
  %back = load float, ptr %op
  %diff = fsub float %orig, %back
  %err = call float @llvm.fabs.f32(float %diff)
  %ok = fcmp ole float %err, 0x3E90000000000000
  br i1 %ok, label %advance, label %fail
advance:
  %m = add i64 %l, 1
  %done = icmp eq i64 %m, 10
  br i1 %done, label %step, label %compare
step:
  %next = add i32 %n, 1
  %end = icmp eq i32 %next, 4096
  br i1 %end, label %pass, label %vector
fail:
  ret i32 1
pass:
  ret i32 0
}
