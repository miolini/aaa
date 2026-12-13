; Compare actual online parameter changes with a central difference of
; the forward loss before rounding the prediction to signed PCM.
@model = internal global [4096 x float] zeroinitializer
@work = internal global [4096 x float] zeroinitializer
@x = internal global [8 x float] zeroinitializer
@pcm = private constant [16 x i16] [i16 20000,i16 -5000,i16 -12000,i16 28000,i16 21000,i16 500,i16 31111,i16 -31000,i16 25000,i16 -7000,i16 6000,i16 -8000,i16 30000,i16 18000,i16 -30000,i16 -30000]
@loss = internal global double 0.0
@hits = internal global [120 x i1] zeroinitializer
@message = private constant [15 x i8] c"max %.9f %d\0A\00\00\00"
declare void @aaa10_fit_audio(ptr,ptr,ptr,ptr,i64,i64,i64)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
declare double @llvm.fabs.f64(double)
declare double @llvm.maxnum.f64(double,double)
declare i32 @printf(ptr,...)

define void @observe_pcm(float %out,float %label) {
  %a = fpext float %out to double
  %b = fpext float %label to double
  %d = fsub double %a, %b
  %sq = fmul double %d, %d
  %half = fmul double %sq, 0.5
  %prev = load double, ptr @loss
  %sum = fadd double %prev, %half
  store double %sum, ptr @loss
  ret void
}

define internal double @probe(ptr %p,float %v,i64 %ch) {
  store double 0.0, ptr @loss
  call void @llvm.memcpy.p0.p0.i64(ptr @work,ptr @model,i64 16384,i1 false)
  store float %v, ptr %p
  call void @aaa10_fit_audio(ptr @x,ptr @x,ptr @work,ptr @pcm,i64 8,i64 %ch,i64 7)
  %value = load double, ptr @loss
  ret double %value
}

define i32 @main() {
entry:
  store float -1234.5, ptr getelementptr (float,ptr @model,i32 3455)
  store float 0.25, ptr getelementptr (float,ptr @model,i32 2224)
  store float -0.25, ptr getelementptr (float,ptr @model,i32 2225)
  store float 0.125, ptr getelementptr (float,ptr @model,i32 2226)
  store float -0.5, ptr getelementptr (float,ptr @model,i32 2227)
  br label %iteration
iteration:
  %i = phi i32 [0,%entry],[%next,%compare]
  %peak = phi double [0.0,%entry],[%highest,%compare]
  %live = phi i32 [0,%entry],[%found,%compare]
  %slot = urem i32 %i, 120
  %group = udiv i32 %i, 120
  %cell = urem i32 %group, 6
  %stereo = icmp uge i32 %group, 6
  %ch = select i1 %stereo, i64 2, i64 1
  br label %fill
fill:
  %j = phi i32 [0,%iteration],[%inc,%fill]
  %sum = add i32 %cell, %j
  %ring = urem i32 %sum, 6
  %shift = mul i32 %ring, 2
  %center = sub i32 %shift, 5
  %f = sitofp i32 %center to float
  %feature = fmul float %f, 0.125
  %pos = getelementptr float, ptr @x, i32 %j
  store float %feature, ptr %pos
  %inc = add i32 %j, 1
  %more = icmp ult i32 %inc, 8
  br i1 %more, label %fill, label %compare
compare:
  %idx = add i32 %slot, 3840
  %p = getelementptr float, ptr @work, i32 %idx
  %low = call double @probe(ptr %p,float -0.001953125,i64 %ch)
  %high = call double @probe(ptr %p,float 0.001953125,i64 %ch)
  %delta = fsub double %low, %high
  %numeric = fmul double %delta, 256.0
  call double @probe(ptr %p,float 0.0,i64 %ch)
  %update = load float, ptr %p
  %u = fpext float %update to double
  %descent = fmul double %u, 448.0
  %err = fsub double %descent, %numeric
  %abs = call double @llvm.fabs.f64(double %err)
  %highest = call double @llvm.maxnum.f64(double %peak,double %abs)
  %hit = getelementptr i1, ptr @hits, i32 %slot
  %past = load i1, ptr %hit
  %moves = fcmp one double %descent, 0.0
  %now = or i1 %past, %moves
  store i1 %now, ptr %hit
  %first = xor i1 %past, %now
  %count = zext i1 %first to i32
  %found = add i32 %live, %count
  %finite = fcmp ord double %abs, %abs
  %next = add i32 %i, 1
  %again = icmp ult i32 %next, 1440
  %go = and i1 %again, %finite
  br i1 %go, label %iteration, label %report
report:
  call i32 (ptr,...) @printf(ptr @message, double %highest, i32 %found)
  %complete = icmp eq i32 %found, 120
  %small = fcmp olt double %highest, 1.0e-4
  %ok = and i1 %small, %complete
  %success = and i1 %ok, %finite
  %status = select i1 %success, i32 0, i32 1
  ret i32 %status
}
