define i32 @main() {
  call void @verify_table(i64 7)
  call void @verify_table(i64 8)
  call void @verify_table(i64 9)
  call void @verify_amp()
  call void @verify_plane(i64 8294400,double 1.0,double 0.5)
  call void @verify_plane(i64 2073600,double -2.25,double 321.875)
  call void @verify_plane(i64 65537,double 1.125,double -1.5)
  call void @verify_readout(i64 7)
  call void @verify_readout(i64 8)
  call void @verify_readout(i64 9)
  call void @verify_pcm(i64 8192,i64 2)
  call void @verify_pcm(i64 1471,i64 1)
  call void @verify_pcm(i64 2940,i64 2)
  ret i32 0
}

@kraw = internal global [81 x double] zeroinitializer
@ktab = internal global [81 x double] zeroinitializer
declare void @kn_prepare(ptr,ptr,i64)
define internal void @verify_table(i64 %cols) {
entry:
  br label %init
init:
  %i = phi i64 [0,%entry],[%next,%init]
  %j = mul i64 %i,59
  %r = urem i64 %j,97
  %s = sub i64 %r,47
  %v = sitofp i64 %s to double
  %x = fdiv double %v,7.0
  %p = getelementptr double,ptr @kraw,i64 %i
  store double %x,ptr %p
  %next = add i64 %i,1
  %done = icmp eq i64 %next,81
  br i1 %done,label %prepare,label %init
prepare:
  call void @llvm.memset.p0.i64(ptr @ktab,i8 0,i64 648,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @frozenHead,ptr @kraw,i64 648,i1 false)
  %edges = mul i64 %cols,3
  call void @prepare_head(ptr @frozenHead,i64 %edges)
  call void @kn_prepare(ptr @kraw,ptr @ktab,i64 %cols)
  br label %check
check:
  %n = phi i64 [0,%prepare],[%inc,%check]
  %a = call double @value(ptr @ktab,i64 %n)
  %b = call double @value(ptr @frozenHead,i64 %n)
  %ok = fcmp oeq double %a,%b
  call void @require(i1 %ok)
  %inc = add i64 %n,1
  %end = icmp eq i64 %inc,81
  br i1 %end,label %finish,label %check
finish:
  ret void
}

@samplesK = internal global [131072 x i16] zeroinitializer
@deltasK = internal global [131072 x double] zeroinitializer
declare void @kn_amplitude(ptr,ptr,ptr,i64,i64)
define internal void @verify_amp() {
entry:
  call void @pack_amplitudes(ptr @kraw,ptr @frozenAmp,i64 2)
  br label %fill
fill:
  %i = phi i64 [0,%entry],[%in,%fill]
  %x = lshr i64 %i,1
  %s = trunc i64 %x to i16
  %p = getelementptr i16,ptr @samplesK,i64 %i
  store i16 %s,ptr %p
  %in = add i64 %i,1
  %end = icmp eq i64 %in,131072
  br i1 %end,label %launch,label %fill
launch:
  call void @kn_amplitude(ptr @samplesK,ptr @kraw,ptr @deltasK,i64 131072,i64 2)
  br label %check
check:
  %j = phi i64 [0,%launch],[%jn,%check]
  %lane = and i64 %j,1
  %table = getelementptr [10 x double],ptr @frozenAmp,i64 %lane
  %v = call double @pcm_value(ptr @samplesK,i64 %j)
  %u = fmul double %v,8.0
  %ref = call double @paired_span(ptr %table,double %u)
  %got = call double @value(ptr @deltasK,i64 %j)
  %ok = fcmp oeq double %ref,%got
  call void @require(i1 %ok)
  %jn = add i64 %j,1
  %done = icmp eq i64 %jn,131072
  br i1 %done,label %finish,label %check
finish:
  ret void
}

declare void @kn_plane(ptr,i64,double,double)
define internal void @verify_plane(i64 %n,double %g,double %shift) {
entry:
  br label %fill
fill:
  %i = phi i64 [0,%entry],[%in,%fill]
  %v = trunc i64 %i to i8
  %p = getelementptr i8,ptr @renderPlane,i64 %i
  store i8 %v,ptr %p
  %in = add i64 %i,1
  %end = icmp eq i64 %in,%n
  br i1 %end,label %launch,label %fill
launch:
  call void @kn_plane(ptr @renderPlane,i64 %n,double %g,double %shift)
  br label %check
check:
  %j = phi i64 [0,%launch],[%jn,%check]
  %x = trunc i64 %j to i8
  %d = uitofp i8 %x to double
  %a = fmul double %d,%g
  %b = fadd double %a,%shift
  %r = call double @llvm.roundeven.f64(double %b)
  %ref = call i8 @llvm.fptoui.sat.i8.f64(double %r)
  %q = getelementptr i8,ptr @renderPlane,i64 %j
  %y = load i8,ptr %q
  %ok = icmp eq i8 %ref,%y
  call void @require(i1 %ok)
  %jn = add i64 %j,1
  %done = icmp eq i64 %jn,%n
  br i1 %done,label %finish,label %check
finish:
  ret void
}

@kheads = internal global [2727 x double] zeroinitializer
declare void @kn_decode(ptr,ptr,ptr,i64,i64)
define internal void @verify_readout(i64 %cols) {
entry:
  call void @verify_table(i64 %cols)
  call void @llvm.memset.p0.i64(ptr @kheads,i8 -1,i64 21816,i1 false)
  br label %fill
fill:
  %i = phi i64 [0,%entry],[%next,%fill]
  %mod = urem i64 %i,27
  %code = trunc i64 %mod to i8
  %p = getelementptr i8,ptr @words,i64 %i
  store i8 %code,ptr %p
  %next = add i64 %i,1
  %last = icmp eq i64 %next,303
  br i1 %last,label %launch,label %fill
launch:
  call void @kn_decode(ptr @ktab,ptr @words,ptr @kheads,i64 303,i64 %cols)
  br label %frame
frame:
  %j = phi i64 [0,%launch],[%jn,%advance]
  %at = getelementptr i8,ptr @words,i64 %j
  %w = load i8,ptr %at
  call void @readout(ptr @frozenHead,i8 %w)
  %row = getelementptr [9 x double],ptr @kheads,i64 %j
  br label %out
out:
  %c = phi i64 [0,%frame],[%cn,%out]
  %ref = call double @value(ptr @renderHead,i64 %c)
  %v = call double @value(ptr %row,i64 %c)
  %bits = bitcast double %v to i64
  %skip = icmp eq i64 %bits,-1
  %used = icmp ult i64 %c,%cols
  %matches = fcmp oeq double %v,%ref
  %ok = select i1 %used,i1 %matches,i1 %skip
  call void @require(i1 %ok)
  %cn = add i64 %c,1
  %end = icmp eq i64 %cn,9
  br i1 %end,label %advance,label %out
advance:
  %jn = add i64 %j,1
  %done = icmp eq i64 %jn,303
  br i1 %done,label %finish,label %frame
finish:
  ret void
}

@outputK = internal global [8193 x i16] zeroinitializer
@kGain = internal constant [9 x double] [double 0.0,double 0.0,double 0.0,double 0.0,double 0.0,double 0.0,double 0.0,double 0.125,double -0.125]
declare void @kn_pcm(ptr,ptr,ptr,i64,i64)
define internal void @verify_pcm(i64 %n,i64 %ch) {
entry:
  %stop = getelementptr i16,ptr @outputK,i64 %n
  store i16 771,ptr %stop
  br label %fill
fill:
  %i = phi i64 [0,%entry],[%in,%fill]
  %j = mul i64 %i,6221
  %s = trunc i64 %j to i16
  %p = getelementptr i16,ptr @outputK,i64 %i
  store i16 %s,ptr %p
  %in = add i64 %i,1
  %last = icmp eq i64 %in,%n
  br i1 %last,label %launch,label %fill
launch:
  call void @kn_pcm(ptr @outputK,ptr @kraw,ptr @kGain,i64 %n,i64 %ch)
  %sentinel = load i16,ptr %stop
  %safe = icmp eq i16 %sentinel,771
  call void @require(i1 %safe)
  br label %check
check:
  %k = phi i64 [0,%launch],[%kn,%check]
  %lane = urem i64 %k,%ch
  %m = mul i64 %k,6221
  %q = trunc i64 %m to i16
  %x = sitofp i16 %q to double
  %u = fmul double %x,0.000244140625
  %h = getelementptr [10 x double],ptr @frozenAmp,i64 %lane
  %span = call double @paired_span(ptr %h,double %u)
  %delta = fmul double %span,16384.0
  %left = icmp eq i64 %lane,0
  %gain = select i1 %left,double 0.5,double -0.5
  %change = fmul double %x,%gain
  %diff = fadd double %change,%delta
  %amp = fadd double %x,%diff
  %r = call double @llvm.roundeven.f64(double %amp)
  %ref = call i16 @llvm.fptosi.sat.i16.f64(double %r)
  %src = getelementptr i16,ptr @outputK,i64 %k
  %v = load i16,ptr %src
  %ok = icmp eq i16 %ref,%v
  call void @require(i1 %ok)
  %kn = add i64 %k,1
  %done = icmp eq i64 %kn,%n
  br i1 %done,label %finish,label %check
finish:
  ret void
}
