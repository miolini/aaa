define i32 @main() {
  %a = call double @direction(i64 4,i64 0,double 2.0)
  %b = call double @direction(i64 4,i64 0,double 1.0)
  store double 64.0,ptr @hits
  %c = call double @direction(i64 4,i64 0,double 1.0)
  store double 192.0,ptr @hits
  %d = call double @direction(i64 4,i64 0,double -1.0)
  %e = call double @direction(i64 4,i64 1,double 2.0)
  %seed = call double @direction(i64 5,i64 0,double 1.0)
  %restart = call double @direction(i64 5,i64 0,double -0.125)
  %aligned = call double @direction(i64 5,i64 0,double -0.125)
  %clean = fcmp oeq double %restart,-0.125
  %retained = fcmp oeq double %aligned,-0.21875
  %restartOK = and i1 %clean,%retained
  %inactive = fcmp oeq double %b,1.0
  %half = fcmp oeq double %c,1.5
  %quarter = fcmp oeq double %d,0.125
  %separate = fcmp oeq double %e,2.0
  %x = and i1 %inactive,%half
  %y = and i1 %quarter,%separate
  %priorOK = and i1 %x,%y
  %ok = and i1 %priorOK,%restartOK
  store double 0.0,ptr @velocity
  %shrink = call double @proposal(i64 6,i64 0,double 2.0,double 0.5,double 0.25)
  %moment = load double,ptr @velocity
  %uncoupled = fcmp oeq double %moment,0.5
  %applied = fcmp oeq double %shrink,1.873046875
  %good = and i1 %uncoupled,%applied
  %both = and i1 %ok,%good
  store double 0.0,ptr @hits
  %frozen = call double @proposal(i64 6,i64 0,double 2.0,double 0.0,double 0.25)
  %retainedMoment = load double,ptr @velocity
  %held = fcmp oeq double %frozen,2.0
  %saved = fcmp oeq double %retainedMoment,0.5
  %state = and i1 %held,%saved
  %pass = and i1 %both,%state
  %status = select i1 %pass,i32 0,i32 1
  ret i32 %status
}
