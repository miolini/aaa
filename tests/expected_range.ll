; Conditional expectation before the current decision. The path length is
; observed, so this is a rate surrogate, not a forecast of future symbols.
@mean_bits = private global double 0.0
@var_bits = private global double 0.0
@decisions = private global i64 0
@expect_fmt = private constant [28 x i8] c"EXPECT %lld %lld %.9f %.9f\0A\00"

define void @anticipate(i32 %mass) {
  %raw = uitofp i32 %mass to double
  %p = fmul double %raw, 0.000244140625
  %q = fsub double 1.0, %p
  %a = call double @llvm.log2.f64(double %p)
  %b = call double @llvm.log2.f64(double %q)
  %pa = fmul double %p, %a
  %qb = fmul double %q, %b
  %neg = fadd double %pa, %qb
  %total = load double, ptr @mean_bits
  %mean = fsub double %total, %neg
  store double %mean, ptr @mean_bits
  %pq = fmul double %p, %q
  %logodds = fsub double %a, %b
  %square = fmul double %logodds, %logodds
  %var = fmul double %pq, %square
  %prev = load double, ptr @var_bits
  %sum = fadd double %prev, %var
  store double %sum, ptr @var_bits
  %i = load i64, ptr @decisions
  %next = add i64 %i, 1
  store i64 %next, ptr @decisions
  ret void
}

define private void @prediction(i64 %idx) {
  %n = load i64, ptr @decisions
  %h = load double, ptr @mean_bits
  %v = load double, ptr @var_bits
  ; The byte alignment term spans 32 to 40 bits.
  %bits = fadd double %h, 36.0
  call i32 (i32, ptr, ...) @dprintf(i32 1, ptr @expect_fmt, i64 %idx, i64 %n, double %bits, double %v)
  store i64 0, ptr @decisions
  store double 0.0, ptr @mean_bits
  store double 0.0, ptr @var_bits
  ret void
}
