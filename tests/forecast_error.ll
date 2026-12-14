; Predict the next absolute innovation using the last decoded error.
; Reference frames clear both the delayed signal and the learned edge.
@risk_bank = internal global [50 x float] zeroinitializer
@last_error = internal global [10 x float] zeroinitializer
@forecast_fmt = private constant [24 x i8] c"%lld\09%d\09%.9g\09%.9g\09%.9g\0A\00"
declare float @risk_step(ptr,i64,float,float,i64,float)
define internal i1 @forecast_error(i64 %frame,i32 %lane,i32 %key,float %pred,float %reconstructed) {
  %i = zext i32 %lane to i64
  %p = getelementptr float,ptr @last_error,i64 %i
  %old = load float,ptr %p
  %reset = icmp eq i32 %key,1
  %f = zext i1 %reset to i64
  %diff = fsub float %reconstructed,%pred
  %err = call float @llvm.fabs.f32(float %diff)
  %value = select i1 %reset,float 0.015625,float %err
  %history = select i1 %reset,float 0.0,float %old
  %coord = fmul float %history,16.0
  %estimate = call float @risk_step(ptr @risk_bank,i64 %i,float %coord,float %value,i64 %f,float 0.015625)
  %delayed = select i1 %reset,float 0.0,float %err
  store float %delayed,ptr %p
  %a = fpext float %estimate to double
  %b = fpext float %err to double
  %c = fpext float %history to double
  %ok = fcmp oge float %estimate,0.0
  %range = fcmp olt float %err,1.0e+5
  %good = and i1 %ok,%range
  br i1 %reset,label %done,label %print
print:
  call i32 (ptr,...) @printf(ptr @forecast_fmt,i64 %frame,i32 %lane,double %a,double %b,double %c)
  br label %done
done:
  ret i1 %good
}
