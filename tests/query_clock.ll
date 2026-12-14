; Print after both dispatches and before plane writes.
@query_times = private constant [41 x i8] c"AAA_QUERY\09%lld\09%lld\09%lld\09%lld\09%.9f\09%.9f\0A\00"
define private void @query_times_emit(i64 %anchor,i64 %sample,i64 %fraction,i64 %den,double %t0,double %t1,double %t2) {
  %grid = fsub double %t1,%t0
  %synth = fsub double %t2,%t1
  call i32 (i32,ptr,...) @dprintf(i32 2,ptr @query_times,i64 %anchor,i64 %sample,i64 %fraction,i64 %den,double %grid,double %synth)
  ret void
}
