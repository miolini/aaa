; Before refinement, the encoder knows the fractional position within
; the nearest bin. Train on inverse feature error, not distance to its
; integer center. Compare an edge given no position at the same rate.
@plain_curve = internal global [50 x float] zeroinitializer
@refined_curve = internal global [50 x float] zeroinitializer
@plain_blind = internal global [50 x float] zeroinitializer
@refined_blind = internal global [50 x float] zeroinitializer
@bin_fmt = private constant [44 x i8] c"%lld\09%d\09%.9g\09%.9g\09%.9g\09%.9g\09%.9g\09%.9g\09%.9g\0A\00"
declare float @risk_step(ptr,i64,float,float,i64,float)
declare float @llvm.round.f32(float)
define internal i1 @bin_risk(i64 %frame,i32 %lane,float %coded,float %target,float %plain,float %actual) {
  %i = zext i32 %lane to i64
  %first = icmp eq i64 %frame,0
  %reset = zext i1 %first to i64
  %x = fmul float %coded,64.0
  %q = call float @llvm.round.f32(float %x)
  %offset = fsub float %x,%q
  %coord = fadd float %offset,0.5
  %a = fsub float %target,%plain
  %b = fsub float %target,%actual
  %ea = call float @llvm.fabs.f32(float %a)
  %eb = call float @llvm.fabs.f32(float %b)
  %p = call float @risk_step(ptr @plain_curve,i64 %i,float %coord,float %ea,i64 %reset,float 0.00390625)
  %r = call float @risk_step(ptr @refined_curve,i64 %i,float %coord,float %eb,i64 %reset,float 0.00390625)
  %pa = call float @risk_step(ptr @plain_blind,i64 %i,float 0.5,float %ea,i64 %reset,float 0.00390625)
  %ra = call float @risk_step(ptr @refined_blind,i64 %i,float 0.5,float %eb,i64 %reset,float 0.00390625)
  %od = fpext float %offset to double
  %ad = fpext float %ea to double
  %bd = fpext float %eb to double
  %pd0 = fpext float %p to double
  %rd0 = fpext float %r to double
  %pd1 = fpext float %pa to double
  %rd1 = fpext float %ra to double
  call i32 (ptr,...) @printf(ptr @bin_fmt,i64 %frame,i32 %lane,double %od,double %ad,double %pd0,double %pd1,double %bd,double %rd0,double %rd1)
  %inside = fcmp oge float %coord,0.0
  %range = fcmp ole float %coord,1.0
  %ok = and i1 %inside,%range
  ret i1 %ok
}
