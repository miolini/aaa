; The record validator already reproduced the transmitted integers and
; the accepted inverse using the complete single precision bank. Reuse
; the same state for both perturbations with no subsequent adaptation.
@precision_fmt = private constant [25 x i8] c"%d\09%d\09%.10g\09%.10g\09%.10g\0A\00"
declare double @llvm.maximum.f64(double,double)
declare double @llvm.fabs.f64(double)

define internal i1 @joint_precision(ptr %x,ptr %a,ptr %w,ptr %q,ptr %h,ptr %target,i1 %bf) {
entry:
  %model = alloca [4096 x float],align 16
  %symbols = alloca [10 x i16],align 16
  %fixed = alloca [10 x float],align 16
  %fresh = alloca [10 x float],align 16
  br label %cast
cast:
  %k = phi i64 [0,%entry],[%kn,%cast]
  %src = getelementptr float,ptr %w,i64 %k
  %dst = getelementptr float,ptr %model,i64 %k
  %v = load float,ptr %src
  %half = fptrunc float %v to half
  %fp = fpext half %half to float
  ; Preserve the exponent, round the mantissa to nearest with even ties.
  %word = bitcast float %v to i32
  %high = lshr i32 %word,16
  %odd = and i32 %high,1
  %bias = add i32 %odd,32767
  %sum = add i32 %word,%bias
  %rounded = and i32 %sum,-65536
  %b = bitcast i32 %rounded to float
  %out = select i1 %bf,float %b,float %fp
  store float %out,ptr %dst
  %kn = add i64 %k,1
  %done = icmp eq i64 %kn,4096
  br i1 %done,label %run,label %cast
run:
  call void @aaa_joint_decode(ptr %q,ptr %model,ptr %fixed)
  call void @aaa_joint_encode(ptr %x,ptr %a,ptr %model,ptr %symbols,ptr %fresh)
  br label %lane
lane:
  %i = phi i64 [0,%run],[%next,%lane]
  %count = phi i32 [0,%run],[%changes,%lane]
  %base = phi double [0.0,%run],[%total,%lane]
  %perturb = phi double [0.0,%run],[%sse,%lane]
  %drift = phi double [0.0,%run],[%peak,%lane]
  %pp = getelementptr i16,ptr %q,i64 %i
  %qp = getelementptr i16,ptr %symbols,i64 %i
  %p = load i16,ptr %pp,align 1
  %r = load i16,ptr %qp,align 1
  %diff = icmp ne i16 %p,%r
  %inc = zext i1 %diff to i32
  %changes = add i32 %count,%inc
  %hp = getelementptr float,ptr %h,i64 %i
  %tp = getelementptr float,ptr %target,i64 %i
  %dp = getelementptr float,ptr %fixed,i64 %i
  %rp = getelementptr float,ptr %fresh,i64 %i
  %hv = load float,ptr %hp,align 1
  %tv = load float,ptr %tp
  %dv = load float,ptr %dp
  %rv = load float,ptr %rp
  %hd = fpext float %hv to double
  %td = fpext float %tv to double
  %dd = fpext float %dv to double
  %rd = fpext float %rv to double
  %fd = fsub double %dd,%hd
  %abs = call double @llvm.fabs.f64(double %fd)
  %peak = call double @llvm.maximum.f64(double %drift,double %abs)
  %e = fsub double %td,%hd
  %f = fsub double %td,%rd
  %orig = fmul double %e,%e
  %lower = fmul double %f,%f
  %total = fadd double %base,%orig
  %sse = fadd double %perturb,%lower
  %next = add i64 %i,1
  %last = icmp eq i64 %next,10
  br i1 %last,label %report,label %lane
report:
  %mode = zext i1 %bf to i32
  call i32 (ptr,...) @printf(ptr @precision_fmt,i32 %mode,i32 %changes,double %total,double %sse,double %peak)
  %finite = fcmp olt double %peak,1.0e+20
  %valid = fcmp olt double %sse,1.0e+20
  %ok = and i1 %valid,%finite
  ret i1 %ok
}
