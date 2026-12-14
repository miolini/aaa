; A proposed cut must dominate local variation on both sides and
; persist over four observations. This rejects a single transient.
@cut = private constant [21 x i8] c"%lld\09%.9g\09%.9g\09%.9g\0A\00"
define internal i32 @analyze(i64 %n) {
entry:
  %last = sub i64 %n,4
  br label %test
test:
  %i = phi i64 [4,%entry],[%next,%advance]
  %a = sub i64 %i,1
  %left = sub i64 %i,4
  %right = add i64 %i,3
  %jump = call float @distance(i64 %a,i64 %i)
  %span = call float @distance(i64 %left,i64 %right)
  br label %background
background:
  %j = phi i64 [1,%test],[%jn,%background]
  %peak = phi float [0.0,%test],[%max,%background]
  %prev = sub i64 %a,%j
  %after = add i64 %i,%j
  %before = call float @distance(i64 %prev,i64 %a)
  %later = call float @distance(i64 %i,i64 %after)
  %m = call float @llvm.maximum.f32(float %before,float %later)
  %max = call float @llvm.maximum.f32(float %peak,float %m)
  %jn = add i64 %j,1
  %all = icmp eq i64 %jn,4
  br i1 %all,label %decide,label %background
decide:
  %threshold = fmul float %max,2.25
  %large = fcmp ogt float %jump,0x3F30000000000000
  %clear = fcmp ogt float %jump,%threshold
  %lasting = fcmp ogt float %span,%threshold
  %strong = and i1 %large,%clear
  %ok = and i1 %strong,%lasting
  br i1 %ok,label %report,label %advance
report:
  %u = call float @llvm.sqrt.f32(float %jump)
  %v = call float @llvm.sqrt.f32(float %max)
  %w = call float @llvm.sqrt.f32(float %span)
  %d0 = fpext float %u to double
  %d1 = fpext float %v to double
  %d2 = fpext float %w to double
  call i32 (ptr,...) @printf(ptr @cut,i64 %i,double %d0,double %d1,double %d2)
  br label %advance
advance:
  %done = icmp eq i64 %i,%last
  %next = add i64 %i,1
  br i1 %done,label %end,label %test
end:
  ret i32 0
}
