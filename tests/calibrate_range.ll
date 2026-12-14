; Online linear spline KAN edge per packet class. Each record is scored
; with the old edge, then the two active knots take a normalized LMS step.
@coeffs = internal global [2 x [10 x double]] zeroinitializer
@input = private constant [22 x i8] c"%lld %d %lld %lf %lld\00"
@line = private constant [21 x i8] c"%lld %.9f %.9f %.9f\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)

define i32 @main() {
entry:
  %pf = alloca i64
  %pk = alloca i32
  %pn = alloca i64
  %ph = alloca double
  %py = alloca i64
  br label %read
read:
  %next = phi i64 [0,%entry],[%inc,%learn]
  %rc = call i32 (ptr,...) @scanf(ptr @input,ptr %pf,ptr %pk,ptr %pn,ptr %ph,ptr %py)
  %eof = icmp eq i32 %rc,-1
  br i1 %eof,label %finish,label %fields
fields:
  %all = icmp eq i32 %rc,5
  br i1 %all,label %validate,label %bad
validate:
  %f = load i64,ptr %pf
  %k = load i32,ptr %pk
  %n = load i64,ptr %pn
  %h = load double,ptr %ph
  %y = load i64,ptr %py
  %first = icmp eq i64 %f,0
  %seq = icmp eq i64 %f,%next
  %cont = or i1 %first,%seq
  %class = icmp ult i32 %k,2
  %pos = icmp sgt i64 %n,0
  %size = icmp sge i64 %y,40
  %rem = and i64 %y,7
  %byte = icmp eq i64 %rem,0
  %low = fcmp ogt double %h,36.0
  %count = uitofp i64 %n to double
  %entropy = fsub double %h,36.0
  %high = fcmp ole double %entropy,%count
  %a = and i1 %low,%high
  %b = and i1 %pos,%size
  %c = and i1 %cont,%class
  %d = and i1 %a,%b
  %e = and i1 %c,%byte
  %ok = and i1 %d,%e
  br i1 %ok,label %begin,label %bad
begin:
  br i1 %first,label %reset,label %eval
reset:
  call void @llvm.memset.p0.i64(ptr @coeffs,i8 0,i64 160,i1 false)
  br label %eval
eval:
  %density = fdiv double %entropy,%count
  %x = fmul double %density,8.0
  %i = fptoui double %x to i64
  %fi = uitofp i64 %i to double
  %r = fsub double %x,%fi
  %l = fsub double 1.0,%r
  %left = getelementptr [2 x [10 x double]],ptr @coeffs,i64 0,i32 %k,i64 %i
  %right = getelementptr double,ptr %left,i64 1
  %w0 = load double,ptr %left
  %w1 = load double,ptr %right
  %lo = fmul double %l,%w0
  %hi = fmul double %r,%w1
  %offset = fadd double %lo,%hi
  %ratio = fadd double %offset,1.0
  %base = fmul double %h,0.125
  %raw = fmul double %base,%ratio
  %small = fcmp olt double %raw,5.0
  %pred = select i1 %small,double 5.0,double %raw
  %yf = uitofp i64 %y to double
  %label = fmul double %yf,0.125
  %out = call i32 (ptr,...) @printf(ptr @line,i64 %f,double %base,double %pred,double %label)
  %done = icmp sgt i32 %out,0
  br i1 %done,label %learn,label %bad
learn:
  %target = fdiv double %label,%base
  %err = fsub double %target,%ratio
  %positive = fcmp ogt double %err,0.5
  %cap = select i1 %positive,double 0.5,double %err
  %negative = fcmp olt double %cap,-0.5
  %e0 = select i1 %negative,double -0.5,double %cap
  %l2 = fmul double %l,%l
  %r2 = fmul double %r,%r
  %norm = fadd double %l2,%r2
  %step = fmul double %e0,0.25
  %delta = fdiv double %step,%norm
  %d0 = fmul double %delta,%l
  %d1 = fmul double %delta,%r
  %v0 = fadd double %d0,%w0
  %v1 = fadd double %d1,%w1
  store double %v0,ptr %left
  store double %v1,ptr %right
  %inc = add i64 %f,1
  br label %read
finish:
  %empty = icmp eq i64 %next,0
  %status = zext i1 %empty to i32
  ret i32 %status
bad:
  ret i32 1
}
