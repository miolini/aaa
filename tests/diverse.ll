; Greedy covering of simultaneous source features. Pick the first frame,
; then maximize distance to the nearest example already selected.
@nearest = internal global [4096 x float] zeroinitializer
@selected = internal global [4096 x i8] zeroinitializer
@row = private constant [16 x i8] c"%lld\09%lld\09%.9g\0A\00"
define internal i32 @analyze(i64 %n) {
entry:
  br label %choose
choose:
  %rank = phi i64 [0,%entry],[%newrank,%step]
  %center = phi i64 [0,%entry],[%pick,%step]
  %first = icmp eq i64 %rank,0
  %flag = getelementptr i8,ptr @selected,i64 %center
  store i8 1,ptr %flag
  br label %scan
scan:
  %i = phi i64 [0,%choose],[%inc,%scan]
  %best = phi float [0.0,%choose],[%radius,%scan]
  %idx = phi i64 [0,%choose],[%pick,%scan]
  %seenp = getelementptr i8,ptr @selected,i64 %i
  %seen = load i8,ptr %seenp
  %fresh = icmp eq i8 %seen,0
  %p = getelementptr float,ptr @nearest,i64 %i
  %old = load float,ptr %p
  %current = call float @distance(i64 %center,i64 %i)
  %smaller = fcmp olt float %current,%old
  %use = or i1 %first,%smaller
  %dist = select i1 %use,float %current,float %old
  store float %dist,ptr %p
  %further = fcmp ogt float %dist,%best
  %better = and i1 %further,%fresh
  %radius = select i1 %better,float %dist,float %best
  %pick = select i1 %better,i64 %i,i64 %idx
  %inc = add i64 %i,1
  %more = icmp ult i64 %inc,%n
  br i1 %more,label %scan,label %step
step:
  %value = call float @llvm.sqrt.f32(float %radius)
  %d = fpext float %value to double
  %newrank = add i64 %rank,1
  call i32 (ptr,...) @printf(ptr @row,i64 %newrank,i64 %center,double %d)
  %enough = icmp uge i64 %newrank,16
  %covered = fcmp oeq float %radius,0.0
  %stop = or i1 %covered,%enough
  br i1 %stop,label %end,label %choose
end:
  ret i32 0
}
