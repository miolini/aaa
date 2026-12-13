; Check the actual training input Jacobian against the forward sum.
; Probe each input and output separately. At a knot the training path
; takes the outward derivative, choosing the positive side at zero.
@w = internal global [4096 x float] zeroinitializer
@x = internal global [11 x float] zeroinitializer
@dir = internal global [6 x float] zeroinitializer
@out = internal global [2 x float] zeroinitializer
@points = private constant [11 x float] [float -1.5, float -0.625, float -0.125, float 0.125, float 0.625, float 1.5, float -1.0, float -0.25, float 0.0, float 0.25, float 1.0]
declare void @projection(ptr,ptr,ptr,i64,ptr)
declare float @llvm.fabs.f32(float)
define internal float @eval(i64 %i, float %v) {
  %p = getelementptr float, ptr @x, i64 %i
  store float %v, ptr %p
  call void @projection(ptr @w, ptr @x, ptr @dir, i64 %i, ptr @out)
  store float 0.0, ptr %p
  %val = load float, ptr @out
  ret float %val
}

define i32 @main() {
entry:
  br label %init
init:
  %k = phi i64 [0,%entry], [%next,%init]
  %a = mul i64 %k, 31
  %b = urem i64 %a, 149
  %z = sub i64 %b, 74
  %v = sitofp i64 %z to float
  %scaled = fmul float %v, 0.0078125
  %base = add i64 %k, 3456
  %address = getelementptr float, ptr @w, i64 %base
  store float %scaled, ptr %address
  %next = add i64 %k, 1
  %more = icmp ult i64 %next, 144
  br i1 %more, label %init, label %test
test:
  %n = phi i64 [0,%init], [%inc,%pass]
  %edge = udiv i64 %n, 11
  %pt = urem i64 %n, 11
  %i = udiv i64 %edge, 6
  %j = urem i64 %edge, 6
  %d = getelementptr float, ptr @dir, i64 %j
  store float 1.0, ptr %d
  %point = getelementptr float, ptr @points, i64 %pt
  %u = load float, ptr %point
  %center = call float @eval(i64 %i, float %u)
  %dp = getelementptr float, ptr @out, i64 1
  %expected = load float, ptr %dp
  %hi = fadd float %u, 0.00390625
  %lo = fsub float %u, 0.00390625
  %upper = call float @eval(i64 %i, float %hi)
  %lower = call float @eval(i64 %i, float %lo)
  store float 0.0, ptr %d
  %inside = icmp ult i64 %pt, 6
  %left = icmp ult i64 %pt, 8
  %side = select i1 %left, float %lower, float %upper
  %step = fsub float %side, %center
  %scale = select i1 %left, float -256.0, float 256.0
  %one = fmul float %step, %scale
  %diff = fsub float %upper, %lower
  %two = fmul float %diff, 128.0
  %num = select i1 %inside, float %two, float %one
  %err = fsub float %num, %expected
  %abs = call float @llvm.fabs.f32(float %err)
  %ok = fcmp olt float %abs, 0.000030517578125
  br i1 %ok, label %pass, label %fail
pass:
  %inc = add i64 %n, 1
  %repeat = icmp ult i64 %inc, 396
  br i1 %repeat, label %test, label %end
fail:
  ret i32 1
end:
  ret i32 0
}
