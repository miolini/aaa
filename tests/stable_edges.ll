; One complete ten knot edge is a unit. Retain a short streak only
; after warmup. Once held, an edge cannot drift for the rest of this fit.
@quiet = private global [20 x i32] zeroinitializer
@hold_fmt = private constant [25 x i8] c"EDGE %lld %lld %.12g %d\0A\00"
define private i1 @hold_edge(i64 %index,i64 %epoch,double %lr) {
entry:
  %band = udiv i64 %index,10
  %start = mul i64 %band,10
  %counter = getelementptr i32,ptr @quiet,i64 %band
  %previous = load i32,ptr %counter
  %frozen = icmp eq i32 %previous,3
  %first = icmp eq i64 %index,%start
  br i1 %first,label %scan,label %known
known:
  ret i1 %frozen
scan:
  %j = phi i64 [0,%entry],[%next,%scan]
  %peak = phi double [0.0,%entry],[%maximum,%scan]
  %at = add i64 %start,%j
  %gp = getelementptr double,ptr @grad,i64 %at
  %raw = load double,ptr %gp
  %step = fmul double %raw,%lr
  %magnitude = call double @llvm.fabs.f64(double %step)
  %greater = fcmp ogt double %magnitude,%peak
  %maximum = select i1 %greater,double %magnitude,double %peak
  %next = add i64 %j,1
  %again = icmp ult i64 %next,10
  br i1 %again,label %scan,label %decide
decide:
  %warm = icmp uge i64 %epoch,8
  %small = fcmp olt double %maximum,0.001953125
  %calm = and i1 %warm,%small
  %continued = add i32 %previous,1
  %tested = select i1 %calm,i32 %continued,i32 0
  %count = select i1 %frozen,i32 3,i32 %tested
  store i32 %count,ptr %counter
  %hold = icmp eq i32 %count,3
  %flag = zext i1 %hold to i32
  call i32 (i32,ptr,...) @dprintf(i32 2,ptr @hold_fmt,i64 %epoch,i64 %band,double %maximum,i32 %flag)
  ret i1 %hold
}
