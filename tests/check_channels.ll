; Index normalized predictions as interleaved stereo, before i16 packing.
; Compute an independent loss against the native interleaved source.
@model = internal global [4096 x float] zeroinitializer
@work = internal global [4096 x float] zeroinitializer
@raw = internal global [16 x float] zeroinitializer
@packed = internal global [16 x i16] zeroinitializer
@x = internal constant [8 x float] [float -0.25,float 0.125,float 0.5,float -0.125,float 0.25,float 0.75,float -0.5,float 0.375]
@target = internal constant [16 x i16] [i16 -31000,i16 827,i16 24000,i16 -642,i16 14736,i16 -18046,i16 -7700,i16 19000,i16 31000,i16 -8000,i16 -12345,i16 21764,i16 13000,i16 -20001,i16 32000,i16 1200]
@stdin = external global ptr
@fmt = private constant [11 x i8] c"%lld\09%.9g\0A\00"
declare void @aaa10_audio_dec(ptr,ptr,ptr,ptr,i64,i64)
declare void @aaa10_fit_audio(ptr,ptr,ptr,ptr,i64,i64,i64)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
declare double @llvm.fabs.f64(double)
declare double @llvm.maximum.f64(double,double)
declare i64 @fread(ptr,i64,i64,ptr)
declare i32 @printf(ptr,...)

define void @record_channels(i64 %t,float %l0,float %l1,float %r0,float %r1) {
  %i = mul i64 %t,2
  %p = getelementptr float,ptr @raw,i64 %i
  %a = insertelement <4 x float> poison,float %l0,i32 0
  %b = insertelement <4 x float> %a,float %r0,i32 1
  %c = insertelement <4 x float> %b,float %l1,i32 2
  %d = insertelement <4 x float> %c,float %r1,i32 3
  store <4 x float> %d,ptr %p,align 4
  ret void
}

define internal double @loss(i64 %ch,i64 %valid,ptr %where,float %v) {
entry:
  store float %v,ptr %where
  call void @aaa10_audio_dec(ptr @x,ptr @x,ptr @model,ptr @packed,i64 8,i64 %ch)
  %n = mul i64 %valid,%ch
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%inc,%loop]
  %s = phi double [0.0,%entry],[%next,%loop]
  %targetp = getelementptr i16,ptr @target,i64 %i
  %sample = load i16,ptr %targetp
  %f = sitofp i16 %sample to double
  %label = fdiv double %f,32767.0
  %mono = icmp eq i64 %ch,1
  %left = mul i64 %i,2
  %j = select i1 %mono,i64 %left,i64 %i
  %pos = getelementptr float,ptr @raw,i64 %j
  %pred = load float,ptr %pos
  %y = fpext float %pred to double
  %err = fsub double %y,%label
  %sq = fmul double %err,%err
  %next = fadd double %s,%sq
  %inc = add i64 %i,1
  %done = icmp eq i64 %inc,%n
  br i1 %done,label %finish,label %loop
finish:
  %value = fmul double %next,0.5
  ret double %value
}

define i32 @main() {
entry:
  %file = load ptr,ptr @stdin
  %read = call i64 @fread(ptr @model,i64 1,i64 16384,ptr %file)
  %complete = icmp eq i64 %read,16384
  %tag = load float,ptr getelementptr(float,ptr @model,i64 3455)
  %kan = fcmp oeq float %tag,-1234.5
  %ok = and i1 %complete,%kan
  br i1 %ok,label %shape,label %bad
shape:
  %trial = phi i64 [0,%entry],[%tn,%advance]
  %worst = phi double [0.0,%entry],[%mx,%advance]
  %side = lshr i64 %trial,3
  %ch = add i64 %side,1
  %tail = and i64 %trial,7
  %valid = add i64 %tail,1
  %v = uitofp i64 %valid to double
  %norm = fmul double %v,4.0
  call void @llvm.memcpy.p0.p0.i64(ptr @work,ptr @model,i64 16384,i1 false)
  call void @aaa10_fit_audio(ptr @x,ptr @x,ptr @work,ptr @target,i64 8,i64 %ch,i64 %valid)
  br label %column
column:
  %idx = phi i64 [2160,%shape],[%inc,%column]
  %peak = phi double [%worst,%shape],[%mx,%column]
  %src = getelementptr float,ptr @model,i64 %idx
  %dst = getelementptr float,ptr @work,i64 %idx
  %old = load float,ptr %src
  %new = load float,ptr %dst
  %grad = fsub float %new,%old
  %wide = fpext float %grad to double
  %analytic = fmul double %wide,%norm
  %hi = fadd float %old,0.0009765625
  %lo = fsub float %old,0.0009765625
  %plus = call double @loss(i64 %ch,i64 %valid,ptr %src,float %hi)
  %minus = call double @loss(i64 %ch,i64 %valid,ptr %src,float %lo)
  store float %old,ptr %src
  %diff = fsub double %minus,%plus
  %numerical = fmul double %diff,512.0
  %e = fsub double %analytic,%numerical
  %abs = call double @llvm.fabs.f64(double %e)
  %mx = call double @llvm.maximum.f64(double %peak,double %abs)
  %inc = add i64 %idx,1
  %end = icmp eq i64 %inc,2252
  br i1 %end,label %advance,label %column
advance:
  %tn = add i64 %trial,1
  %done = icmp eq i64 %tn,16
  br i1 %done,label %report,label %shape
report:
  call i32 (ptr,...) @printf(ptr @fmt,i64 1472,double %mx)
  %small = fcmp olt double %mx,0x3F60000000000000
  %rc = select i1 %small,i32 0,i32 1
  ret i32 %rc
bad:
  ret i32 1
}
