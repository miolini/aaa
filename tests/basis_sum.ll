; Independent dense evaluation of all five linear hat functions. Compare
; with the production sparse cell and its two interpolation weights.
declare {i64,i64,float,float} @cross_basis(float,i64,i64)
declare <4 x float> @llvm.fabs.v4f32(<4 x float>)
declare <4 x float> @llvm.maxnum.v4f32(<4 x float>,<4 x float>)
declare float @llvm.vector.reduce.fadd.v4f32(float,<4 x float>)
declare float @llvm.maxnum.f32(float,float)
declare float @llvm.minnum.f32(float,float)
@knots = private constant [5 x float] [float 1.0,float -3.0,float 7.0,float 0.5,float -2.0]

define i32 @main() {
entry:
  br label %test
test:
  %i = phi i64 [-8192,%entry],[%next,%compare]
  %f = sitofp i64 %i to float
  %x = fdiv float %f, 8192.0
  %id = and i64 %i, 15
  %s = call {i64,i64,float,float} @cross_basis(float %x,i64 17,i64 %id)
  %l = extractvalue {i64,i64,float,float} %s, 0
  %r = extractvalue {i64,i64,float,float} %s, 1
  %a = extractvalue {i64,i64,float,float} %s, 2
  %b = extractvalue {i64,i64,float,float} %s, 3
  %offset = mul i64 %id, 5
  %base = add i64 %offset, 17
  %lo = sub i64 %l, %base
  %hi = sub i64 %r, %base
  %diff = sub i64 %hi, %lo
  %adjacent = icmp eq i64 %diff, 1
  %inside = icmp ult i64 %lo, 4
  %safe = and i1 %inside, %adjacent
  br i1 %safe, label %measure, label %bad
measure:
  %p = getelementptr float, ptr @knots, i64 %lo
  %q = getelementptr float, ptr @knots, i64 %hi
  %u = load float, ptr %p
  %v = load float, ptr %q
  %left = fmul float %a, %u
  %right = fmul float %b, %v
  %sparse = fadd float %left, %right
  %sum = fadd float %a, %b
  %normalized = fcmp oeq float %sum, 1.0
  %scaled = fmul float %x, 4.0
  %z = fadd float %scaled, 2.0
  %lower = call float @llvm.maxnum.f32(float %z,float 0.0)
  %t = call float @llvm.minnum.f32(float %lower,float 4.0)
  %one = insertelement <4 x float> poison, float %t, i32 0
  %ts = shufflevector <4 x float> %one, <4 x float> poison, <4 x i32> zeroinitializer
  %delta = fsub <4 x float> %ts, <float 0.0,float 1.0,float 2.0,float 3.0>
  %abs = call <4 x float> @llvm.fabs.v4f32(<4 x float> %delta)
  %hat = fsub <4 x float> <float 1.0,float 1.0,float 1.0,float 1.0>, %abs
  %w = call <4 x float> @llvm.maxnum.v4f32(<4 x float> %hat, <4 x float> zeroinitializer)
  %end = fsub float %t, 3.0
  %last = call float @llvm.maxnum.f32(float %end,float 0.0)
  %tail = fmul float %last, -2.0
  %coef = load <4 x float>, ptr @knots, align 4
  %terms = fmul <4 x float> %w, %coef
  %dense = call float @llvm.vector.reduce.fadd.v4f32(float %tail, <4 x float> %terms)
  %same = fcmp oeq float %sparse, %dense
  %ok = and i1 %normalized, %same
  br i1 %ok, label %compare, label %bad
compare:
  %next = add i64 %i, 1
  %more = icmp sle i64 %next, 8192
  br i1 %more, label %test, label %done
done:
  ret i32 0
bad:
  ret i32 1
}
