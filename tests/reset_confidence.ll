; Prequential reliability of a perceptual scale forecast. Two copies
; see the same data. Only the second reopens knot learning at a reset.
@levels = internal global [2 x [5 x double]] zeroinitializer
@counts = internal global [2 x [5 x double]] zeroinitializer
@input = private constant [14 x i8] c"%d %d %lf %lf\00"
@line = private constant [21 x i8] c"%d %.12g %.12g %.0f\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)

; Accumulate fractional participation. The prior has unit mass at 0.5.
define private void @learn(ptr %level,ptr %count,double %basis,double %error) {
  %n = load double,ptr %count
  %updated = fadd double %n,%basis
  store double %updated,ptr %count
  %den = fadd double 1.0,%updated
  %weighted = fmul double %basis,%error
  %delta = fdiv double %weighted,%den
  %old = load double,ptr %level
  %v = fadd double %old,%delta
  store double %v,ptr %level
  ret void
}

define private double @forecast(i64 %id,double %risk,double %target) {
  %den = fadd double %risk,1.0
  %unit = fdiv double %risk,%den
  %x = fmul double %unit,4.0
  %k = fptoui double %x to i64
  %start = uitofp i64 %k to double
  %r = fsub double %x,%start
  %l = fsub double 1.0,%r
  %a = getelementptr [5 x double],ptr @levels,i64 %id,i64 %k
  %b = getelementptr double,ptr %a,i64 1
  %na = getelementptr [5 x double],ptr @counts,i64 %id,i64 %k
  %nb = getelementptr double,ptr %na,i64 1
  %u = load double,ptr %a
  %v = load double,ptr %b
  %lo = fmul double %l,%u
  %hi = fmul double %r,%v
  %off = fadd double %lo,%hi
  %pred = fadd double %off,0.5
  %neg = fcmp olt double %pred,0.0
  %low = select i1 %neg,double 0.0,double %pred
  %high = fcmp ogt double %low,1.0
  %p = select i1 %high,double 1.0,double %low
  %err = fsub double %target,%pred
  call void @learn(ptr %a,ptr %na,double %l,double %err)
  call void @learn(ptr %b,ptr %nb,double %r,double %err)
  ret double %p
}

define i32 @main() {
entry:
  %pf = alloca i32
  %pk = alloca i32
  %pr = alloca double
  %py = alloca double
  br label %read
read:
  %expected = phi i32 [0,%entry],[%next,%step]
  %got = call i32 (ptr,...) @scanf(ptr @input,ptr %pf,ptr %pk,ptr %pr,ptr %py)
  %eof = icmp eq i32 %got,-1
  br i1 %eof,label %finish,label %fields
fields:
  %four = icmp eq i32 %got,4
  br i1 %four,label %check,label %bad
check:
  %f = load i32,ptr %pf
  %key = load i32,ptr %pk
  %risk = load double,ptr %pr
  %y = load double,ptr %py
  %first = icmp eq i32 %f,0
  %seq = icmp eq i32 %f,%expected
  %ordered = or i1 %first,%seq
  %flag = icmp ult i32 %key,2
  %a = fcmp oge double %risk,0.0
  %b = fcmp olt double %risk,256.0
  %c = fcmp oge double %y,0.0
  %d = fcmp olt double %y,256.0
  %x = and i1 %a,%b
  %z = and i1 %c,%d
  %scores = and i1 %x,%z
  %keys = and i1 %ordered,%flag
  %valid = and i1 %scores,%keys
  br i1 %valid,label %start,label %bad
start:
  br i1 %first,label %fresh,label %ordinary
fresh:
  call void @llvm.memset.p0.i64(ptr @levels,i8 0,i64 80,i1 false)
  call void @llvm.memset.p0.i64(ptr @counts,i8 0,i64 80,i1 false)
  br label %step
ordinary:
  %restart = icmp eq i32 %key,1
  br i1 %restart,label %reopen,label %step
reopen:
  %second = getelementptr [5 x double],ptr @counts,i64 1
  call void @llvm.memset.p0.i64(ptr %second,i8 0,i64 40,i1 false)
  br label %step
step:
  %hit = fcmp ole double %y,1.0
  %target = uitofp i1 %hit to double
  %base = call double @forecast(i64 0,double %risk,double %target)
  %adapt = call double @forecast(i64 1,double %risk,double %target)
  %out = call i32 (ptr,...) @printf(ptr @line,i32 %f,double %base,double %adapt,double %target)
  %next = add i32 %f,1
  %ok = icmp sgt i32 %out,0
  br i1 %ok,label %read,label %bad
finish:
  %empty = icmp eq i32 %expected,0
  %status = zext i1 %empty to i32
  ret i32 %status
bad:
  ret i32 1
}
