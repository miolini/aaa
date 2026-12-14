; One reporting window. Keep a dynamically sized array of value and mass.
%Pair = type { double, double }
declare ptr @realloc(ptr,i64)
declare void @free(ptr)
declare void @qsort(ptr,i64,i64,ptr)
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.fabs.f64(double)
@in = private constant [8 x i8] c"%lf %lf\00"
@out = private constant [31 x i8] c"%.12g %.12g %.12g %.12g %.12g\0A\00"
define private i32 @order(ptr %a,ptr %b) {
  %x = load double,ptr %a
  %y = load double,ptr %b
  %lt = fcmp olt double %x,%y
  %gt = fcmp ogt double %x,%y
  %lo = zext i1 %lt to i32
  %hi = zext i1 %gt to i32
  %r = sub i32 %hi,%lo
  ret i32 %r
}
define private double @quantile(ptr %a,i64 %n,double %target) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %sum = phi double [0.0,%entry],[%s,%loop]
  %p = getelementptr %Pair,ptr %a,i64 %i
  %q = getelementptr %Pair,ptr %p,i64 0,i32 1
  %w = load double,ptr %q
  %s = fadd double %sum,%w
  %hit = fcmp oge double %s,%target
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%n
  %stop = or i1 %hit,%end
  br i1 %stop,label %done,label %loop
done:
  %v = load double,ptr %p
  ret double %v
}
declare i32 @strcmp(ptr,ptr)
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %pv = alloca double
  %pw = alloca double
  br label %read
read:
  %a = phi ptr [null,%entry],[%base,%put],[%a,%valid]
  %cap = phi i64 [0,%entry],[%limit,%put],[%cap,%valid]
  %n = phi i64 [0,%entry],[%next,%put],[%n,%valid]
  %total = phi double [0.0,%entry],[%mass,%put],[%total,%valid]
  %sum = phi double [0.0,%entry],[%s,%put],[%sum,%valid]
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %pv,ptr %pw)
  switch i32 %got,label %fail [i32 -1,label %finish i32 2,label %check]
check:
  %x = load double,ptr %pv
  %w = load double,ptr %pw
  %abs = call double @llvm.fabs.f64(double %x)
  %vok = fcmp ole double %abs,1.0
  %lo = fcmp oge double %w,0.0
  %hi = fcmp ole double %w,1.0
  %wok = and i1 %lo,%hi
  %ok = and i1 %vok,%wok
  br i1 %ok,label %valid,label %fail
valid:
  %missing = fcmp oeq double %w,0.0
  br i1 %missing,label %read,label %reserve
reserve:
  %full = icmp eq i64 %n,%cap
  br i1 %full,label %grow,label %put
grow:
  %safe = icmp ult i64 %cap,36028797018963968
  br i1 %safe,label %allocate,label %fail
allocate:
  %twice = shl i64 %cap,1
  %size = add i64 %twice,16
  %bytes = shl i64 %size,4
  %mem = call ptr @realloc(ptr %a,i64 %bytes)
  %oom = icmp eq ptr %mem,null
  br i1 %oom,label %fail,label %put
put:
  %base = phi ptr [%mem,%allocate],[%a,%reserve]
  %limit = phi i64 [%size,%allocate],[%cap,%reserve]
  %p = getelementptr %Pair,ptr %base,i64 %n
  %q = getelementptr %Pair,ptr %p,i64 0,i32 1
  store double %x,ptr %p
  store double %w,ptr %q
  %mass = fadd double %total,%w
  %term = fmul double %w,%x
  %s = fadd double %sum,%term
  %next = add i64 %n,1
  br label %read
finish:
  %empty = icmp eq i64 %n,0
  br i1 %empty,label %fail,label %calc
calc:
  call void @qsort(ptr %a,i64 %n,i64 16,ptr @order)
  %plain = icmp eq i32 %argc,1
  br i1 %plain,label %ordinary,label %option
option:
  %onearg = icmp eq i32 %argc,2
  br i1 %onearg,label %dispatch,label %fail
dispatch:
  %optp = getelementptr ptr,ptr %argv,i64 1
  %opt = load ptr,ptr %optp
  %loadcmp = call i32 @strcmp(ptr %opt,ptr @loadKey)
  %loadok = icmp eq i32 %loadcmp,0
  br i1 %loadok,label %loadRun,label %loadNext
loadRun:
  %loadstatus = call i32 @loadReport(ptr %a,i64 %n,double %total,double %sum)
  ret i32 %loadstatus
loadNext:
  %capcmp = call i32 @strcmp(ptr %opt,ptr @capKey)
  %capok = icmp eq i32 %capcmp,0
  br i1 %capok,label %capRun,label %capNext
capRun:
  %capstatus = call i32 @capReport(ptr %a,i64 %n,double %total,double %sum)
  ret i32 %capstatus
capNext:
  %faircmp = call i32 @strcmp(ptr %opt,ptr @fairKey)
  %fairok = icmp eq i32 %faircmp,0
  br i1 %fairok,label %fairRun,label %fairNext
fairRun:
  %fairstatus = call i32 @fairReport(ptr %a,i64 %n,double %total,double %sum)
  ret i32 %fairstatus
fairNext:
  ; modes
  br label %fail
ordinary:
  %t1 = fmul double %total,0.1
  %t5 = fmul double %total,0.5
  %t9 = fmul double %total,0.9
  %low = call double @quantile(ptr %a,i64 %n,double %t1)
  %mid = call double @quantile(ptr %a,i64 %n,double %t5)
  %high = call double @quantile(ptr %a,i64 %n,double %t9)
  %mean = fdiv double %sum,%total
  %outn = call i32 (ptr,...) @printf(ptr @out,double %low,double %mid,double %high,double %mean,double %total)
  call void @free(ptr %a)
  %error = icmp slt i32 %outn,0
  %rc = zext i1 %error to i32
  ret i32 %rc
fail:
  call void @free(ptr %a)
  ret i32 1
}

; Winsorized aggregate CPU load.
@loadKey = private constant [5 x i8] c"load\00"
@loadOut = private constant [25 x i8] c"%.12g %.12g %.12g %.12g\0A\00"
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
define private i32 @loadReport(ptr %a,i64 %n,double %total,double %sum) {
entry:
  %first = load double,ptr %a
  %valid = fcmp oge double %first,0.0
  br i1 %valid,label %calc,label %fail
calc:
  %half = fmul double %total,0.5
  %median = call double @quantile(ptr %a,i64 %n,double %half)
  %bytes2 = shl i64 %n,4
  %buf = call ptr @realloc(ptr null,i64 %bytes2)
  %failed = icmp eq ptr %buf,null
  br i1 %failed,label %fail,label %deviations
deviations:
  %i = phi i64 [0,%calc],[%i1,%deviations]
  %src = getelementptr %Pair,ptr %a,i64 %i
  %dst = getelementptr %Pair,ptr %buf,i64 %i
  %entryval = load %Pair,ptr %src
  %raw = extractvalue %Pair %entryval,0
  %off = fsub double %raw,%median
  %dev = call double @llvm.fabs.f64(double %off)
  %pair = insertvalue %Pair %entryval,double %dev,0
  store %Pair %pair,ptr %dst
  %i1 = add i64 %i,1
  %last = icmp eq i64 %i1,%n
  br i1 %last,label %scale,label %deviations
scale:
  call void @qsort(ptr %buf,i64 %n,i64 16,ptr @order)
  %mad = call double @quantile(ptr %buf,i64 %n,double %half)
  call void @free(ptr %buf)
  %triple = fmul double %mad,3.0
  %range = call double @llvm.maxnum.f64(double %triple,double 0.01)
  %lower = fsub double %median,%range
  %upper = fadd double %median,%range
  br label %aggregate
aggregate:
  %j = phi i64 [0,%scale],[%j1,%aggregate]
  %acc = phi double [0.0,%scale],[%new,%aggregate]
  %rp = getelementptr %Pair,ptr %a,i64 %j
  %r = load %Pair,ptr %rp
  %val = extractvalue %Pair %r,0
  %wt = extractvalue %Pair %r,1
  %floor = call double @llvm.maxnum.f64(double %val,double %lower)
  %capval = call double @llvm.minnum.f64(double %floor,double %upper)
  %add = fmul double %capval,%wt
  %new = fadd double %acc,%add
  %j1 = add i64 %j,1
  %end = icmp eq i64 %j1,%n
  br i1 %end,label %report,label %aggregate
report:
  %mean = fdiv double %sum,%total
  %estimate = fdiv double %new,%total
  %outn = call i32 (ptr,...) @printf(ptr @loadOut,double %median,double %mad,double %mean,double %estimate)
  call void @free(ptr %a)
  %error = icmp slt i32 %outn,0
  %rc = zext i1 %error to i32
  ret i32 %rc
fail:
  call void @free(ptr %a)
  ret i32 1
}

; Keep the largest masses under one third of total weight, equalize smaller populations.
@capKey = private constant [4 x i8] c"cap\00"
@capOut = private constant [25 x i8] c"%.12g %.12g %.12g %.12g\0A\00"
define private i32 @byMass(ptr %p,ptr %q) {
  %a = getelementptr %Pair,ptr %p,i64 0,i32 1
  %b = getelementptr %Pair,ptr %q,i64 0,i32 1
  %r = call i32 @order(ptr %a,ptr %b)
  ret i32 %r
}
define private i32 @capReport(ptr %a,i64 %n,double %total,double %sum) {
entry:
  %first = load double,ptr %a
  %valid = fcmp oge double %first,-1.0
  br i1 %valid,label %calc,label %fail
calc:
  call void @qsort(ptr %a,i64 %n,i64 16,ptr @byMass)
  %small = icmp ule i64 %n,3
  %pmin = getelementptr %Pair,ptr %a,i64 0,i32 1
  %min = load double,ptr %pmin
  br i1 %small,label %start,label %scan
scan:
  %k = phi i64 [0,%calc],[%next,%scan]
  %prefix = phi double [0.0,%calc],[%plus,%scan]
  %src = getelementptr %Pair,ptr %a,i64 %k,i32 1
  %v = load double,ptr %src
  %plus = fadd double %prefix,%v
  %next = add i64 %k,1
  %remaining = sub i64 %n,%next
  %den0 = sub i64 3,%remaining
  %possible = icmp sgt i64 %den0,0
  %den = select i1 %possible,i64 %den0,i64 1
  %d = uitofp i64 %den to double
  %ceiling = fdiv double %plus,%d
  %atEnd = icmp eq i64 %remaining,0
  %idx = select i1 %atEnd,i64 %k,i64 %next
  %np = getelementptr %Pair,ptr %a,i64 %idx,i32 1
  %nv = load double,ptr %np
  %clip = fcmp oge double %nv,%ceiling
  %matched = and i1 %possible,%clip
  %stop = or i1 %atEnd,%matched
  br i1 %stop,label %start,label %scan
start:
  %limit = phi double [%min,%calc],[%ceiling,%scan]
  br label %apply
apply:
  %i = phi i64 [0,%start],[%i1,%apply]
  %s = phi double [0.0,%start],[%s1,%apply]
  %w = phi double [0.0,%start],[%w1,%apply]
  %p = getelementptr %Pair,ptr %a,i64 %i
  %pair = load %Pair,ptr %p
  %x = extractvalue %Pair %pair,0
  %orig = extractvalue %Pair %pair,1
  %mass = call double @llvm.minnum.f64(double %orig,double %limit)
  %term = fmul double %x,%mass
  %s1 = fadd double %s,%term
  %w1 = fadd double %w,%mass
  %i1 = add i64 %i,1
  %end = icmp eq i64 %i1,%n
  br i1 %end,label %report,label %apply
report:
  %mean = fdiv double %sum,%total
  %adjusted = fdiv double %s1,%w1
  %share = fdiv double %mass,%w1
  %outn = call i32 (ptr,...) @printf(ptr @capOut,double %mean,double %adjusted,double %share,double %limit)
  call void @free(ptr %a)
  %error = icmp slt i32 %outn,0
  %rc = zext i1 %error to i32
  ret i32 %rc
fail:
  call void @free(ptr %a)
  ret i32 1
}

; Weighted Jain index and worst shortfall with explicit zero service.
@fairKey = private constant [5 x i8] c"fair\00"
@fairOut = private constant [25 x i8] c"%.12g %.12g %.12g %.12g\0A\00"

define private i32 @fairReport(ptr %a,i64 %n,double %total,double %sum) {
entry:
  %first = load double,ptr %a
  %valid = fcmp oge double %first,0.0
  br i1 %valid,label %calc,label %fail
calc:
  br label %scan
scan:
  %i = phi i64 [0,%calc],[%next,%scan]
  %s = phi double [0.0,%calc],[%s1,%scan]
  %p = getelementptr %Pair,ptr %a,i64 %i
  %pair = load %Pair,ptr %p
  %x = extractvalue %Pair %pair,0
  %w = extractvalue %Pair %pair,1
  %peakidx = sub i64 %n,1
  %peakp = getelementptr %Pair,ptr %a,i64 %peakidx
  %peak = load double,ptr %peakp
  %positive = fcmp ogt double %peak,0.0
  %den = select i1 %positive,double %peak,double 1.0
  %scaled = fdiv double %x,%den
  %sq = fmul double %scaled,%scaled
  %term = fmul double %sq,%w
  %s1 = fadd double %s,%term
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%n
  br i1 %end,label %report,label %scan
report:
  %mean = fdiv double %sum,%total
  %shortfall = fsub double %mean,%first
  %ms = fdiv double %mean,%den
  %num = fmul double %ms,%ms
  %avg = fdiv double %s1,%total
  %safe = select i1 %positive,double %avg,double 1.0
  %jain = fdiv double %num,%safe
  %outn = call i32 (ptr,...) @printf(ptr @fairOut,double %mean,double %first,double %shortfall,double %jain)
  call void @free(ptr %a)
  %error = icmp slt i32 %outn,0
  %rc = zext i1 %error to i32
  ret i32 %rc
fail:
  call void @free(ptr %a)
  ret i32 1
}
