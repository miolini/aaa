define i32 @main() {
  %a = call double @lag(i64 0,double 2.0)
  %b = call double @lag(i64 0,double 2.0)
  %c = call double @lag(i64 0,double -2.0)
  %d = call double @lag(i64 0,double 0.0)
  %e = call double @lag(i64 0,double 0.0)
  %f = call double @lag(i64 0,double 1.0)
  %g = call double @lag(i64 1,double 1.0)
  %u = fcmp oeq double %a,2.0
  %v = fcmp oeq double %b,3.5
  %w = fcmp oeq double %c,-2.0
  %x = fcmp oeq double %d,0.0
  %y = fcmp oeq double %e,0.0
  %z = fcmp oeq double %f,1.0
  %fresh = fcmp oeq double %g,1.0
  %i = and i1 %u,%v
  %j = and i1 %w,%x
  %k = and i1 %y,%z
  %l = and i1 %i,%j
  %m = and i1 %k,%fresh
  %lag = and i1 %l,%m
  %status = select i1 %lag,i32 0,i32 1
  ret i32 %status
}
