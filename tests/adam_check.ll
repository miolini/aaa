; Compare against independent closed form direction for t=1,2 and 3.
define i32 @main() {
  %a = call double @adam_step(i64 0,double 2.0)
  %b = call double @adam_step(i64 0,double 2.0)
  %c = call double @adam_step(i64 1,double -2.0)
  %d = call double @adam_step(i64 0,double -2.0)
  %e = call double @adam_step(i64 2,double 0.0)
  %n = call i32 (ptr,...) @printf(ptr @trace,i64 0,double %a,double %b,double %c)
  %k = call i32 (ptr,...) @printf(ptr @trace,i64 1,double %d,double %e,double 0.0)
  ret i32 0
}
