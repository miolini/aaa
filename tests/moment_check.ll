; Centered differences on all knots of a small batch of whole frames.
; The objective returns the visual term, so exclude the seven-output
; network's independently supervised PCM readout from this derivative.
define i32 @main() {
entry:
  call void @options()
  %mp = alloca i64
  %np = alloca i64
  %ep = alloca i64
  %rc = call i32 (ptr,...) @scanf(ptr @args,ptr %mp,ptr %np,ptr %ep)
  %ok = icmp eq i32 %rc,3
  br i1 %ok,label %load,label %fail
load:
  %mode = load i64,ptr %mp
  br label %row
row:
  %i = phi i64 [0,%load],[%in,%next]
  %p = getelementptr [58 x double],ptr @rows,i64 %i
  %v = call i1 @readrow(ptr %p,i64 %i)
  br i1 %v,label %next,label %fail
next:
  %in = add i64 %i,1
  %ready = icmp eq i64 %in,6
  br i1 %ready,label %init,label %row
init:
  %k = phi i64 [0,%next],[%kn,%init]
  %t = urem i64 %k,13
  %s = sub i64 %t,6
  %z = sitofp i64 %s to double
  %w = fmul double %z,0.015625
  %wp = getelementptr double,ptr @weights,i64 %k
  store double %w,ptr %wp
  %kn = add i64 %k,1
  %done = icmp eq i64 %kn,252
  br i1 %done,label %analytic,label %init
analytic:
  call void @fit_noise(i64 6)
  %copy = alloca [252 x double],align 16
  %base = call double @pass(i64 0,i64 6,i64 %mode,i1 true)
  call void @llvm.memcpy.p0.p0.i64(ptr %copy,ptr @grad,i64 2016,i1 false)
  br label %loop
loop:
  %j = phi i64 [0,%analytic],[%jn,%advance]
  %hits = phi i64 [0,%analytic],[%after,%advance]
  %col = urem i64 %j,63
  %visual = icmp ult i64 %col,54
  br i1 %visual,label %compare,label %advance
compare:
  %ptr = getelementptr double,ptr @weights,i64 %j
  %q = load double,ptr %ptr
  %up = fadd double %q,0x3EB0000000000000
  %down = fsub double %q,0x3EB0000000000000
  store double %up,ptr %ptr
  %a = call double @pass(i64 0,i64 6,i64 %mode,i1 false)
  store double %down,ptr %ptr
  %b = call double @pass(i64 0,i64 6,i64 %mode,i1 false)
  store double %q,ptr %ptr
  %diff = fsub double %a,%b
  %fd = fmul double %diff,524288.0
  %raw = call double @value(ptr %copy,i64 %j)
  %grad = fdiv double %raw,6.0
  %gap = fsub double %grad,%fd
  %err = call double @llvm.fabs.f64(double %gap)
  %mag = call double @llvm.fabs.f64(double %grad)
  %hit = fcmp ogt double %mag,1.0e-12
  %count = zext i1 %hit to i64
  %added = add i64 %hits,%count
  %good = fcmp olt double %err,1.0e-8
  br i1 %good,label %advance,label %fail
advance:
  %after = phi i64 [%hits,%loop],[%added,%compare]
  %jn = add i64 %j,1
  %end = icmp eq i64 %jn,252
  br i1 %end,label %finish,label %loop
finish:
  %active = icmp ugt i64 %after,0
  %status = select i1 %active,i32 0,i32 1
  ret i32 %status
fail:
  ret i32 1
}
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
