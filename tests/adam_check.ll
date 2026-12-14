; Compare against independent closed form direction for t=1,2 and 3.
define i32 @main() {
  %a = call double @adam_step(i64 0,double 2.0)
  %b = call double @adam_step(i64 0,double 2.0)
  %c = call double @adam_step(i64 1,double -2.0)
  %d = call double @adam_step(i64 0,double -2.0)
  %e = call double @adam_step(i64 2,double 0.0)
  %n = call i32 (ptr,...) @printf(ptr @trace,i64 0,double %a,double %b,double %c)
  %k = call i32 (ptr,...) @printf(ptr @trace,i64 1,double %d,double %e,double 0.0)
  ; Corrupt one field at a time. Each repaired step must equal a
  ; fresh slot, and the untouched neighbor must still carry history.
  %q0 = getelementptr double,ptr @moments,i64 0
  store double 0x7FF8000000000000,ptr %q0
  %s0 = call double @adam_step(i64 0,double 2.0)
  %cmp0 = fcmp oeq double %s0,%a
  %ok0 = and i1 %cmp0,true
  %q1 = getelementptr double,ptr @moments,i64 1
  store double 0x7FF0000000000000,ptr %q1
  %s1 = call double @adam_step(i64 0,double -2.0)
  %cmp1 = fcmp oeq double %s1,%c
  %ok1 = and i1 %cmp1,%ok0
  %q2 = getelementptr double,ptr @moments,i64 1
  store double -1.0,ptr %q2
  %s2 = call double @adam_step(i64 0,double 2.0)
  %cmp2 = fcmp oeq double %s2,%a
  %ok2 = and i1 %cmp2,%ok1
  %q3 = getelementptr double,ptr @moments,i64 2
  store double 0.0,ptr %q3
  %s3 = call double @adam_step(i64 0,double -2.0)
  %cmp3 = fcmp oeq double %s3,%c
  %ok3 = and i1 %cmp3,%ok2
  %q4 = getelementptr double,ptr @moments,i64 3
  store double 1.5,ptr %q4
  %s4 = call double @adam_step(i64 0,double 2.0)
  %cmp4 = fcmp oeq double %s4,%a
  %ok4 = and i1 %cmp4,%ok3
  %q5 = getelementptr double,ptr @moments,i64 2
  store double 0x7FF8000000000000,ptr %q5
  %s5 = call double @adam_step(i64 0,double -2.0)
  %cmp5 = fcmp oeq double %s5,%c
  %ok5 = and i1 %cmp5,%ok4
  %q6 = getelementptr double,ptr @moments,i64 0
  store double 1.0e+250,ptr %q6
  %s6 = call double @adam_step(i64 0,double 2.0)
  %cmp6 = fcmp oeq double %s6,%a
  %ok6 = and i1 %cmp6,%ok5
  %skipped = call double @adam_step(i64 0,double 0x7FF8000000000000)
  %next = call double @adam_step(i64 0,double -2.0)
  %other = call double @adam_step(i64 1,double 2.0)
  %zero = fcmp oeq double %skipped,0.0
  %fresh = fcmp oeq double %next,%c
  %lo = fcmp ogt double %other,0.00131
  %hi = fcmp olt double %other,0.00132
  %remembers = and i1 %lo,%hi
  %first = and i1 %zero,%fresh
  %second = and i1 %remembers,%ok6
  %pass = and i1 %first,%second
  %rc = select i1 %pass,i32 0,i32 1
  ret i32 %rc
}
