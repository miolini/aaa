; Assign bounded influence from the residual obtained without this title.
@arg = private constant [11 x i8] c"%d %lf %lf\00"
@fmt = private constant [7 x i8] c"%.15g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
define i32 @main() {
entry:
  %kind = alloca i32
  %x = alloca double
  %y = alloca double
  br label %read
read:
  %rc = call i32 (ptr,...) @scanf(ptr @arg,ptr %kind,ptr %x,ptr %y)
  %eof = icmp eq i32 %rc,-1
  br i1 %eof,label %done,label %parse
parse:
  %full = icmp eq i32 %rc,3
  br i1 %full,label %fields,label %bad
fields:
  %k = load i32,ptr %kind
  %a = load double,ptr %x
  %b = load double,ptr %y
  %diff = fsub double %a,%b
  %sq = fmul double %diff,%diff
  %valid = icmp ult i32 %k,3
  %finite = fcmp olt double %sq,1.0e+06
  %ok = and i1 %finite,%valid
  br i1 %ok,label %select,label %bad
select:
  %den = fadd double %sq,4.0
  %u = fdiv double %sq,%den
  %extra = fmul double %u,3.0
  %influence = fadd double %extra,1.0
  %reference = icmp eq i32 %k,2
  %held = icmp eq i32 %k,0
  %train = select i1 %reference,double %influence,double 1.0
  %weight = select i1 %held,double 0.0,double %train
  %out = call i32 (ptr,...) @printf(ptr @fmt,double %weight)
  %good = icmp sgt i32 %out,0
  br i1 %good,label %read,label %bad
done:
  ret i32 0
bad:
  ret i32 1
}
