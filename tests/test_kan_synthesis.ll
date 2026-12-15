define i32 @main() {
  call void @verify_table(i64 7)
  call void @verify_table(i64 8)
  call void @verify_table(i64 9)
  call void @verify_amp()
  call void @verify_plane(i64 8294400,double 1.0,double 0.5)
  call void @verify_plane(i64 2073600,double -2.25,double 321.875)
  call void @verify_plane(i64 65537,double 1.125,double -1.5)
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
