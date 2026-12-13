 ; Softsign SiLU derivative is 0.5/(1+abs(x))^2 on the negative
; branch and one minus that term on the positive branch.
declare float @na_silu_deriv(float)
declare double @llvm.fabs.f64(double)

define i32 @main() {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %advance ]
  %exp = lshr i32 %i, 1
  %raw = shl i32 %exp, 23
  %last = icmp eq i32 %exp, 255
  %mag = select i1 %last, i32 2139095039, i32 %raw
  %sign = shl i32 %i, 31
  %bits = or i32 %mag, %sign
  %x = bitcast i32 %bits to float
  %g = call float @na_silu_deriv(float %x)
  %gd = fpext float %g to double
  %xd = fpext float %x to double
  %abs = call double @llvm.fabs.f64(double %xd)
  %d = fadd double %abs, 1.0
  %sq = fmul double %d, %d
  %tail = fdiv double 0.5, %sq
  %upper = fsub double 1.0, %tail
  %neg = icmp ne i32 %sign, 0
  %ref = select i1 %neg, double %tail, double %upper
  %diff = fsub double %ref, %gd
  %err = call double @llvm.fabs.f64(double %diff)
  %ok = fcmp ole double %err, 0x3E80000000000000
  br i1 %ok, label %advance, label %fail
advance:
  %inc = add i32 %i, 1
  %done = icmp eq i32 %inc, 512
  br i1 %done, label %pass, label %loop
pass:
  ret i32 0
fail:
  ret i32 1
}
