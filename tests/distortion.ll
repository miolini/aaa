; Batch fit a common error model from the ten joint coordinates and their inverse errors. A zero
; training weight excludes the row from every gradient and mean.
@table = internal global [4096 x [22 x double]] zeroinitializer
@knots = internal global [200 x double] zeroinitializer
@grad = internal global [200 x double] zeroinitializer
@header = private constant [8 x i8] c"%lf %lf\00"
@scalar = private constant [4 x i8] c"%lf\00"
@trace = private constant [21 x i8] c"%lld %.9g %.9g %.9g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.fabs.f64(double)

define private double @edges(ptr %row,double %err) {
entry:
  br label %loop
loop:
  %j = phi i64 [0,%entry],[%next,%loop]
  %prev = phi double [0.0,%entry],[%sum,%loop]
  %p = getelementptr double,ptr %row,i64 %j
  %v = load double,ptr %p
  %abs = call double @llvm.fabs.f64(double %v)
  %den = fadd double %abs,0.015625
  %u = fdiv double %abs,%den
  %x = fmul double %u,8.0
  %k = fptoui double %x to i64
  %base = mul i64 %j,10
  %idx = add i64 %base,%k
  %start = uitofp i64 %k to double
  %r = fsub double %x,%start
  %l = fsub double 1.0,%r
  %a = getelementptr double,ptr @knots,i64 %idx
  %b = getelementptr double,ptr %a,i64 1
  %lo = load double,ptr %a
  %hi = load double,ptr %b
  %w0 = fmul double %lo,%l
  %w1 = fmul double %hi,%r
  %edge = fadd double %w0,%w1
  %sum = fadd double %prev,%edge
  %g0 = getelementptr double,ptr @grad,i64 %idx
  %g1 = getelementptr double,ptr %g0,i64 1
  %old0 = load double,ptr %g0
  %old1 = load double,ptr %g1
  %d0 = fmul double %l,%err
  %d1 = fmul double %r,%err
  %new0 = fadd double %old0,%d0
  %new1 = fadd double %old1,%d1
  store double %new0,ptr %g0
  store double %new1,ptr %g1
  %next = add i64 %j,1
  %more = icmp ult i64 %next,20
  br i1 %more,label %loop,label %done
done:
  ret double %sum
}

define i32 @main() {
entry:
  %wy = alloca double
  %ty = alloca double
  br label %read
read:
  %n = phi i64 [0,%entry],[%inc,%accept]
  %total = phi double [0.0,%entry],[%mass,%accept]
  %sy = phi double [0.0,%entry],[%acc,%accept]
  %rc = call i32 (ptr,...) @scanf(ptr @header,ptr %wy,ptr %ty)
  %end = icmp eq i32 %rc,-1
  br i1 %end,label %finish,label %parse
parse:
  %room = icmp ult i64 %n,4096
  %got = icmp eq i32 %rc,2
  %valid = and i1 %room,%got
  br i1 %valid,label %check,label %bad
check:
  %w = load double,ptr %wy
  %t = load double,ptr %ty
  %aw = fcmp oge double %w,0.0
  %bw = fcmp ole double %w,4096.0
  %at = call double @llvm.fabs.f64(double %t)
  %bt = fcmp olt double %at,256.0
  %ww = and i1 %aw,%bw
  %ok = and i1 %ww,%bt
  %ptr = getelementptr [22 x double],ptr @table,i64 %n
  br i1 %ok,label %coords,label %bad
coords:
  %lane = phi i64 [0,%check],[%ln,%continue]
  %dest = getelementptr double,ptr %ptr,i64 %lane
  %scan = call i32 (ptr,...) @scanf(ptr @scalar,ptr %dest)
  %full = icmp eq i32 %scan,1
  br i1 %full,label %value,label %bad
value:
  %v = load double,ptr %dest
  %a = call double @llvm.fabs.f64(double %v)
  %finite = fcmp olt double %a,1.0e+06
  %ln = add i64 %lane,1
  %again = icmp ult i64 %ln,20
  br i1 %finite,label %continue,label %bad
continue:
  br i1 %again,label %coords,label %accept
accept:
  %wp = getelementptr double,ptr %ptr,i64 20
  %tp = getelementptr double,ptr %ptr,i64 21
  store double %w,ptr %wp
  store double %t,ptr %tp
  %mass = fadd double %total,%w
  %term = fmul double %t,%w
  %acc = fadd double %sy,%term
  %inc = add i64 %n,1
  br label %read
finish:
  %positive = fcmp oge double %total,1.0
  br i1 %positive,label %start,label %bad
start:
  %mean = fdiv double %sy,%total
  %rate = fdiv double 0.125,%total
  br label %epoch
epoch:
  %e = phi i64 [0,%start],[%en,%advance]
  %final = icmp eq i64 %e,64
  br label %row
row:
  %i = phi i64 [0,%epoch],[%next,%step]
  %point = getelementptr [22 x double],ptr @table,i64 %i
  %wptr = getelementptr double,ptr %point,i64 20
  %yptr = getelementptr double,ptr %point,i64 21
  %weight = load double,ptr %wptr
  %label = load double,ptr %yptr
  %fit = call double @edges(ptr %point,double 0.0)
  %pred = fadd double %mean,%fit
  br i1 %final,label %print,label %train
train:
  %diff = fsub double %label,%pred
  %delta = fmul double %weight,%diff
  call double @edges(ptr %point,double %delta)
  br label %step
print:
  %printed = call i32 (ptr,...) @printf(ptr @trace,i64 %i,double %mean,double %pred,double %label)
  %wrote = icmp sgt i32 %printed,0
  br i1 %wrote,label %step,label %bad
step:
  %next = add i64 %i,1
  %more = icmp ult i64 %next,%n
  br i1 %more,label %row,label %close
close:
  br i1 %final,label %done,label %update
update:
  %j = phi i64 [0,%close],[%jn,%update]
  %gp = getelementptr double,ptr @grad,i64 %j
  %kp = getelementptr double,ptr @knots,i64 %j
  %gradval = load double,ptr %gp
  %old = load double,ptr %kp
  %change = fmul double %gradval,%rate
  %new = fadd double %old,%change
  store double %new,ptr %kp
  store double 0.0,ptr %gp
  %jn = add i64 %j,1
  %left = icmp ult i64 %jn,200
  br i1 %left,label %update,label %advance
advance:
  %en = add i64 %e,1
  br label %epoch
done:
  ret i32 0
bad:
  ret i32 1
}
