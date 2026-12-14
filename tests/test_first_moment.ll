define i32 @main() {
  %a = call double @direction(i64 4,i64 0,double 2.0)
  %b = call double @direction(i64 4,i64 0,double 1.0)
  store double 64.0,ptr @hits
  %c = call double @direction(i64 4,i64 0,double 1.0)
  store double 192.0,ptr @hits
  %d = call double @direction(i64 4,i64 0,double -1.0)
  %e = call double @direction(i64 4,i64 1,double 2.0)
  %inactive = fcmp oeq double %b,1.0
  %half = fcmp oeq double %c,1.5
  %quarter = fcmp oeq double %d,0.125
  %separate = fcmp oeq double %e,2.0
  %x = and i1 %inactive,%half
  %y = and i1 %quarter,%separate
  %ok = and i1 %x,%y
  %status = select i1 %ok,i32 0,i32 1
  ret i32 %status
}
