; Direct gradient oracle with the RGB KAN marker enabled.
; Each green lane is equal, so blue/red AC feedback cancels exactly.
declare void @aaa10_video_gradient(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, ptr, float)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
@w = private global [4096 x float] zeroinitializer
@g = private global [4096 x float] zeroinitializer
@z = private global [16384 x float] zeroinitializer
@green = private global [4096 x i8] zeroinitializer
@blue = private global [4096 x i8] zeroinitializer
@red = private global [4096 x i8] zeroinitializer

define private i1 @probe(i8 %ref, float %blueBias, float %dg, float %db) {
  call void @llvm.memset.p0.i64(ptr @blue, i8 %ref, i64 4096, i1 false)
  %bias = getelementptr float, ptr @w, i64 1140
  store float %blueBias, ptr %bias
  call void @aaa10_video_gradient(ptr @z, ptr @z, ptr @z, ptr @w, ptr @green, ptr @blue, ptr @red, i64 64, i64 64, ptr @g, float 0.125)
  %p = getelementptr float, ptr @g, i64 1136
  %v = load <6 x float>, ptr %p, align 4
  %s = insertelement <6 x float> poison, float %dg, i32 0
  %same = shufflevector <6 x float> %s, <6 x float> poison, <6 x i32> zeroinitializer
  %want = insertelement <6 x float> %same, float %db, i32 4
  %matches = fcmp oeq <6 x float> %v, %want
  %bits = bitcast <6 x i1> %matches to i6
  %ok = icmp eq i6 %bits, -1
  ret i1 %ok
}

; Green has zero direct error. The only contribution is the neutral
; penalty. This isolates the switch from the robust blue loss.
define private i1 @boundary(float %density, float %expected) {
  %bias = getelementptr float, ptr @w, i64 1140
  store float -1.0, ptr %bias
  call void @aaa10_video_gradient(ptr @z, ptr @z, ptr @z, ptr @w, ptr @green, ptr @blue, ptr @red, i64 64, i64 64, ptr @g, float %density)
  %gp = getelementptr float, ptr @g, i64 1136
  %green_grad = load float, ptr %gp
  %ok = fcmp oeq float %green_grad, %expected
  ret i1 %ok
}

define i32 @main() {
  %tag = getelementptr float, ptr @w, i64 3455
  store float -1234.5, ptr %tag
  call void @llvm.memset.p0.i64(ptr @green, i8 128, i64 4096, i1 false)
  call void @llvm.memset.p0.i64(ptr @red, i8 128, i64 4096, i1 false)
  ; With a blue logit of −1, the normalized error is −0.5 and slope 0.25.
  %neutral = call i1 @probe(i8 128, float -1.0, float 0.0625, float -0.15625)
  ; Blue differs by 16 codes. The squared taper cuts gain to one quarter.
  %mid = call i1 @probe(i8 144, float 0.0, float 0.00390625, float -0.1328125)
  ; Far from neutral, the update is exactly the ordinary quadratic gradient.
  %outside = call i1 @probe(i8 192, float 0.0, float 0.0, float -0.5)
  %zero = call i1 @probe(i8 128, float 0.0, float 0.0, float 0.0)
  %a = and i1 %neutral, %mid
  %b = and i1 %outside, %zero
  %base = and i1 %a, %b
  %before = call i1 @boundary(float 0.2490234375, float 0.0625)
  %start = call i1 @boundary(float 0.25, float 0.0)
  %inside = call i1 @boundary(float 0.4990234375, float 0.0)
  %after = call i1 @boundary(float 0.5, float 0.0625)
  %low = and i1 %before, %start
  %high = and i1 %inside, %after
  %band = and i1 %low, %high
  %ok = and i1 %base, %band
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
