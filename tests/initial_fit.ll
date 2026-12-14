; First reference cost has no decoded history. Use native analysis and
; the joint packet budget. The measured size enters only the label.
@fmt = private constant [40 x i8] c"%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf\00"
@columns = private constant [66 x i8] c"%.0f %.0f 0 %.0f %.14g %.14g %.14g %.14g %.14g %.14g %.14g %.14g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.log2.f64(double)
declare i1 @llvm.is.fpclass.f64(double,i32 immarg)
define i32 @main(){
entry:
  %ptitle = alloca double
  %prate = alloca double
  %pbytes = alloca double
  %parea = alloca double
  %pg = alloca double
  %pb = alloca double
  %pr = alloca double
  %pu = alloca double
  %pv = alloca double
  %pw = alloca double
  br label %read
read:
  %n = call i32 (ptr,...) @scanf(ptr @fmt,ptr %ptitle,ptr %prate,ptr %pbytes,ptr %parea,ptr %pg,ptr %pb,ptr %pr,ptr %pu,ptr %pv,ptr %pw)
  %end = icmp eq i32 %n,-1
  br i1 %end,label %done,label %check
check:
  %ok = icmp eq i32 %n,10
  br i1 %ok,label %values,label %fail
values:
  %title = load double,ptr %ptitle
  %valid0 = call i1 @llvm.is.fpclass.f64(double %title,i32 504)
  %pass0 = and i1 %valid0,true
  %rate = load double,ptr %prate
  %valid1 = call i1 @llvm.is.fpclass.f64(double %rate,i32 504)
  %pass1 = and i1 %valid1,%pass0
  %bytes = load double,ptr %pbytes
  %valid2 = call i1 @llvm.is.fpclass.f64(double %bytes,i32 504)
  %pass2 = and i1 %valid2,%pass1
  %area = load double,ptr %parea
  %valid3 = call i1 @llvm.is.fpclass.f64(double %area,i32 504)
  %pass3 = and i1 %valid3,%pass2
  %g = load double,ptr %pg
  %valid4 = call i1 @llvm.is.fpclass.f64(double %g,i32 504)
  %pass4 = and i1 %valid4,%pass3
  %b = load double,ptr %pb
  %valid5 = call i1 @llvm.is.fpclass.f64(double %b,i32 504)
  %pass5 = and i1 %valid5,%pass4
  %r = load double,ptr %pr
  %valid6 = call i1 @llvm.is.fpclass.f64(double %r,i32 504)
  %pass6 = and i1 %valid6,%pass5
  %u = load double,ptr %pu
  %valid7 = call i1 @llvm.is.fpclass.f64(double %u,i32 504)
  %pass7 = and i1 %valid7,%pass6
  %v = load double,ptr %pv
  %valid8 = call i1 @llvm.is.fpclass.f64(double %v,i32 504)
  %pass8 = and i1 %valid8,%pass7
  %w = load double,ptr %pw
  %valid9 = call i1 @llvm.is.fpclass.f64(double %w,i32 504)
  %pass9 = and i1 %valid9,%pass8
  %validarea = fcmp ogt double %area,0.0
  %validrate = fcmp ogt double %rate,0.0
  %positive = and i1 %validarea,%validrate
  %actual = fcmp ogt double %bytes,0.0
  %sensible = and i1 %positive,%actual
  %legal = and i1 %pass9,%sensible
  br i1 %legal,label %compute,label %fail
compute:
  %bits = fmul double %rate,1.0e+03
  %budget = fdiv double %bits,2.4e+02
  %ratio = fdiv double %bytes,%budget
  %target = call double @llvm.log2.f64(double %ratio)
  %joint = fdiv double %rate,6.4e+04
  %pixels = fmul double %area,0.00390625
  %density = fdiv double %joint,%area
  %sqg = fmul double %g,%g
  %sqb = fmul double %b,%b
  %sqr = fmul double %r,%r
  %squ = fmul double %u,%u
  %sqv = fmul double %v,%v
  %sqw = fmul double %w,%w
  %egu = fadd double %sqg,%squ
  %xgu = fdiv double %egu,6.4e+01
  %ebv = fadd double %sqb,%sqv
  %xbv = fdiv double %ebv,6.4e+01
  %erw = fadd double %sqr,%sqw
  %xrw = fdiv double %erw,6.4e+01
  %written = call i32 (ptr,...) @printf(ptr @columns,double %title,double %rate,double %bytes,double %budget,double %target,double %joint,double %pixels,double %density,double %xgu,double %xbv,double %xrw)
  %success = icmp sgt i32 %written,0
  br i1 %success,label %read,label %fail
done:
  ret i32 0
fail:
  ret i32 1
}
