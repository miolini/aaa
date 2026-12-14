; Offline comparisons of measured actions. Never pay a quality bonus
; to a file that exceeds the available bytes. Bits and frames are exact.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
@record = private constant [28 x i8] c"%lld %lld %lld %lld %lf %lf\00"
@row = private constant [21 x i8] c"%lld %d %.12g %.12g\0A\00"

define i32 @main() {
entry:
  %r = alloca i64
  %f = alloca i64
  %a = alloca i64
  %b = alloca i64
  %x = alloca double
  %y = alloca double
  br label %read
read:
  %rows = phi i64 [0,%entry],[%next,%score]
  %got = call i32 (ptr,...) @scanf(ptr @record,ptr %r,ptr %f,ptr %a,ptr %b,ptr %x,ptr %y)
  %eof = icmp eq i32 %got,-1
  br i1 %eof,label %done,label %check
check:
  %full = icmp eq i32 %got,6
  br i1 %full,label %range,label %bad
range:
  %rate = load i64,ptr %r
  %frames = load i64,ptr %f
  %left = load i64,ptr %a
  %right = load i64,ptr %b
  %first = load double,ptr %x
  %second = load double,ptr %y
  %rx = sub i64 %rate,1
  %fx = sub i64 %frames,1
  %rv = icmp ult i64 %rx,1000000
  %fv = icmp ult i64 %fx,10000000
  %lv = icmp sgt i64 %left,0
  %hv = icmp sgt i64 %right,0
  %xlo = fcmp oge double %first,0.0
  %xhi = fcmp ole double %first,1.0
  %ylo = fcmp oge double %second,0.0
  %yhi = fcmp ole double %second,1.0
  %one = and i1 %xlo,%xhi
  %two = and i1 %ylo,%yhi
  %sizes = and i1 %lv,%hv
  %geom = and i1 %rv,%fv
  %finite = and i1 %one,%two
  %format = and i1 %sizes,%geom
  %ok = and i1 %format,%finite
  br i1 %ok,label %score,label %bad
score:
  %units = mul i64 %rate,%frames
  %bits = mul i64 %units,1000
  %cap = udiv i64 %bits,240
  %le = icmp ule i64 %left,%cap
  %re = icmp ule i64 %right,%cap
  %lo = zext i1 %le to i32
  %hi = select i1 %re,i32 2,i32 0
  %status = or i32 %lo,%hi
  %u = select i1 %le,double %first,double 0.0
  %v = select i1 %re,double %second,double 0.0
  %change = fsub double %v,%u
  %win = fcmp ogt double %change,0.0
  %gap = select i1 %win,double %change,double 0.0
  %n = call i32 (ptr,...) @printf(ptr @row,i64 %cap,i32 %status,double %change,double %gap)
  %sent = icmp sgt i32 %n,0
  %next = add i64 %rows,1
  br i1 %sent,label %read,label %bad
done:
  %empty = icmp eq i64 %rows,0
  %ret = zext i1 %empty to i32
  ret i32 %ret
bad:
  ret i32 1
}
