; Independent endpoint power fixture. Six banks have twelve outer
; coefficients and twelve interior coefficients each.
declare void @aaa10_finish_synthesis(ptr, float)
@model = private global [4096 x float] zeroinitializer, align 64

define private i1 @exercise(float %tag, float %outer, float %inner, float %gain) {
entry:
  store float %tag, ptr getelementptr (float, ptr @model, i64 3455)
  store float 7.0, ptr getelementptr (float, ptr @model, i64 3600)
  br label %init
init:
  %i = phi i64 [3456, %entry], [%next, %init]
  %k = urem i64 %i, 24
  %offset = sub i64 %k, 6
  %inside = icmp ult i64 %offset, 12
  %abs = select i1 %inside, float %inner, float %outer
  %negative = icmp ult i64 %k, 12
  %minus = fneg float %abs
  %x = select i1 %negative, float %minus, float %abs
  %p = getelementptr float, ptr @model, i64 %i
  store float %x, ptr %p
  %next = add i64 %i, 1
  %ready = icmp eq i64 %next, 3600
  br i1 %ready, label %apply, label %init
apply:
  call void @aaa10_finish_synthesis(ptr @model, float 1.0)
  %left = load float, ptr getelementptr (float, ptr @model, i64 3455)
  %right = load float, ptr getelementptr (float, ptr @model, i64 3600)
  %l = fcmp oeq float %left, %tag
  %r = fcmp oeq float %right, 7.0
  %ok = and i1 %l, %r
  br label %check
check:
  %j = phi i64 [0, %apply], [%inc, %check]
  %good = phi i1 [%ok, %apply], [%pass, %check]
  %index = add i64 %j, 3456
  %ptr = getelementptr float, ptr @model, i64 %index
  %got = load float, ptr %ptr
  %row = udiv i64 %j, 6
  %q = and i64 %row, 3
  %a = icmp eq i64 %q, 0
  %b = icmp eq i64 %q, 3
  %end = or i1 %a, %b
  %v = select i1 %end, float %outer, float %inner
  %pos = fmul float %v, %gain
  %neg = fneg float %pos
  %high = icmp uge i64 %q, 2
  %expect = select i1 %high, float %pos, float %neg
  %equal = fcmp oeq float %got, %expect
  %pass = and i1 %good, %equal
  %inc = add i64 %j, 1
  %done = icmp eq i64 %inc, 144
  br i1 %done, label %exit, label %check
exit:
  ret i1 %pass
}

define i32 @main() {
  ; (1/8)^2 minus (1/16)^2 is 3/4 of the reference power.
  ; 1 / sqrt(1 + (3/4)^2) = 4/5.
  %a = call i1 @exercise(float -1234.5, float 0.125, float 0.0625, float 0x3FE99999A0000000)
  %b = call i1 @exercise(float -1234.5, float 0.5, float 0.5, float 1.0)
  %c = call i1 @exercise(float -1234.5, float 0.125, float 1.0, float 1.0)
  %d = call i1 @exercise(float -1234.0, float 0.125, float 0.0625, float 1.0)
  %e = call i1 @exercise(float -1234.5, float 0.0, float 0.0, float 1.0)
  %ab = and i1 %a, %b
  %cd = and i1 %c, %d
  %abcd = and i1 %ab, %cd
  %ok = and i1 %abcd, %e
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
