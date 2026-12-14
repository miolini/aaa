; Frozen predictor replay. Only the temporary probe is projected into
; the training domain. The univariate basis uses absolute magnitudes.
@support_fmt = private constant [37 x i8] c"SUPPORT %lld %lld %.12g %.12g %.12g\0A\00"
declare double @llvm.minnum.f64(double,double)
declare double @llvm.maxnum.f64(double,double)
define private void @support(i64 %n,double %mean) {
entry:
  %probe = alloca [20 x double],align 16
  %min = alloca [20 x double],align 16
  %max = alloca [20 x double],align 16
  br label %feature
feature:
  %j = phi i64 [0,%entry],[%jn,%savebounds]
  br label %learn
learn:
  %i = phi i64 [0,%feature],[%in,%learn]
  %lo = phi double [1.0e+20,%feature],[%lower,%learn]
  %hi = phi double [0.0,%feature],[%upper,%learn]
  %x = getelementptr [22 x double],ptr @table,i64 %i,i64 %j
  %wp = getelementptr [22 x double],ptr @table,i64 %i,i64 20
  %w = load double,ptr %wp
  %active = fcmp ogt double %w,0.0
  %signed = load double,ptr %x
  %abs = call double @llvm.fabs.f64(double %signed)
  %l = call double @llvm.minnum.f64(double %abs,double %lo)
  %h = call double @llvm.maxnum.f64(double %abs,double %hi)
  %lower = select i1 %active,double %l,double %lo
  %upper = select i1 %active,double %h,double %hi
  %in = add i64 %i,1
  %more = icmp ult i64 %in,%n
  br i1 %more,label %learn,label %savebounds
savebounds:
  %a = getelementptr double,ptr %min,i64 %j
  %b = getelementptr double,ptr %max,i64 %j
  store double %lower,ptr %a
  store double %upper,ptr %b
  %jn = add i64 %j,1
  %again = icmp ult i64 %jn,20
  br i1 %again,label %feature,label %row
row:
  %r = phi i64 [0,%savebounds],[%rn,%report]
  %base = getelementptr [22 x double],ptr @table,i64 %r
  br label %clamp
clamp:
  %p = phi i64 [0,%row],[%pn,%clamp]
  %count = phi i64 [0,%row],[%cn,%clamp]
  %lp = getelementptr double,ptr %min,i64 %p
  %hp = getelementptr double,ptr %max,i64 %p
  %source = getelementptr double,ptr %base,i64 %p
  %dest = getelementptr double,ptr %probe,i64 %p
  %v = load double,ptr %source
  %m = call double @llvm.fabs.f64(double %v)
  %bottom = load double,ptr %lp
  %top = load double,ptr %hp
  %u = call double @llvm.maxnum.f64(double %m,double %bottom)
  %z = call double @llvm.minnum.f64(double %u,double %top)
  store double %z,ptr %dest
  %outside = fcmp one double %m,%z
  %extra = zext i1 %outside to i64
  %cn = add i64 %count,%extra
  %pn = add i64 %p,1
  %next = icmp ult i64 %pn,20
  br i1 %next,label %clamp,label %report
report:
  %normal = call double @edges(ptr %base,double 0.0)
  %limited = call double @edges(ptr %probe,double 0.0)
  %full = fadd double %normal,%mean
  %clipped = fadd double %limited,%mean
  %ref = getelementptr double,ptr %base,i64 21
  %actual = load double,ptr %ref
  call i32 (i32,ptr,...) @dprintf(i32 2,ptr @support_fmt,i64 %r,i64 %cn,double %full,double %clipped,double %actual)
  %rn = add i64 %r,1
  %remaining = icmp ult i64 %rn,%n
  br i1 %remaining,label %row,label %done
done:
  ret void
}
