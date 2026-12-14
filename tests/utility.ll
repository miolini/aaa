; Normalize native receiver quality reports. Audio missing is distinct
; from a zero dB reconstruction and never receives a perfect score.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.fabs.f64(double)
@in = private constant [23 x i8] c"%lf %lf %lf %lf %d %lf\00"
@out = private constant [19 x i8] c"%.12g %.12g %.12g\0A\00"

define private double @unit(double %x,double %limit) {
  %r = fdiv double %x,%limit
  %lo = call double @llvm.maxnum.f64(double %r,double 0.0)
  %y = call double @llvm.minnum.f64(double %lo,double 1.0)
  ret double %y
}

define i32 @main() {
entry:
  %v = alloca double
  %n = alloca double
  %r = alloca double
  %s = alloca double
  %m = alloca i32
  %a = alloca double
  br label %read
read:
  %rows = phi i64 [0,%entry],[%next,%score]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %v,ptr %n,ptr %r,ptr %s,ptr %m,ptr %a)
  %eof = icmp eq i32 %got,-1
  br i1 %eof,label %done,label %count
count:
  %full = icmp eq i32 %got,6
  br i1 %full,label %check,label %bad
check:
  %vmaf = load double,ptr %v
  %neg = load double,ptr %n
  %rgb = load double,ptr %r
  %ssim = load double,ptr %s
  %mask = load i32,ptr %m
  %pcm = load double,ptr %a
  %valid = icmp ult i32 %mask,2
  %has = icmp eq i32 %mask,1
  %zero = fcmp oeq double %pcm,0.0
  %audio = or i1 %has,%zero
  %format = and i1 %valid,%audio
  %a1 = call double @llvm.fabs.f64(double %vmaf)
  %a2 = call double @llvm.fabs.f64(double %neg)
  %a3 = call double @llvm.fabs.f64(double %rgb)
  %a4 = call double @llvm.fabs.f64(double %ssim)
  %a5 = call double @llvm.fabs.f64(double %pcm)
  %t = fadd double %a1,%a2
  %u = fadd double %a3,%a5
  %b = fadd double %t,%u
  %all = fadd double %b,%a4
  %finite = fcmp olt double %all,0x7FF0000000000000
  %legal = fcmp ole double %a4,1.0
  %bounded = and i1 %finite,%legal
  %ok = and i1 %format,%bounded
  br i1 %ok,label %score,label %bad
score:
  %x0 = call double @unit(double %vmaf,double 100.0)
  %x1 = call double @unit(double %neg,double 100.0)
  %x2 = call double @unit(double %rgb,double 60.0)
  %x3 = call double @unit(double %ssim,double 1.0)
  %x4 = call double @unit(double %pcm,double 60.0)
  %both = fadd double %x0,%x1
  %visual = fmul double %both,8.0
  %other = fadd double %x2,%x3
  %video = fadd double %visual,%other
  %picture = fdiv double %video,18.0
  %sound = fmul double %x4,2.0
  %sum = fadd double %video,%sound
  %joint = fdiv double %sum,20.0
  %utility = select i1 %has,double %joint,double %picture
  %channel = select i1 %has,double %x4,double -1.0
  %written = call i32 (ptr,...) @printf(ptr @out,double %picture,double %channel,double %utility)
  %sent = icmp sgt i32 %written,0
  %next = add i64 %rows,1
  br i1 %sent,label %read,label %bad
done:
  %empty = icmp eq i64 %rows,0
  %rc = zext i1 %empty to i32
  ret i32 %rc
bad:
  ret i32 1
}
