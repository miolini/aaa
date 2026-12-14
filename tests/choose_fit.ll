; Rank six fixed training recipes by squared error on validation
; observations only. Consume exactly three title panels of 50 rows.
@loss = internal global [6 x double] zeroinitializer
@value = private constant [4 x i8] c"%lf\00"
@result = private constant [16 x i8] c"%d %.12g %.12g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.fabs.f64(double)

define i32 @main() {
entry:
  %p = alloca double
  br label %read
read:
  %row = phi i32 [0,%entry],[%more,%advance]
  %got = call i32 (ptr,...) @scanf(ptr @value,ptr %p)
  %one = icmp eq i32 %got,1
  %room = icmp ult i32 %row,150
  %take = and i1 %one,%room
  br i1 %take,label %observe,label %check
observe:
  %label = load double,ptr %p
  %a = call double @llvm.fabs.f64(double %label)
  %finite = fcmp olt double %a,256.0
  br i1 %finite,label %column,label %bad
column:
  %j = phi i32 [0,%observe],[%next,%deposit]
  %rc = call i32 (ptr,...) @scanf(ptr @value,ptr %p)
  %valid = icmp eq i32 %rc,1
  br i1 %valid,label %compare,label %bad
compare:
  %pred = load double,ptr %p
  %err = fsub double %label,%pred
  %sq = fmul double %err,%err
  %safe = fcmp olt double %sq,1.0e+12
  br i1 %safe,label %deposit,label %bad
deposit:
  %dest = getelementptr double,ptr @loss,i32 %j
  %old = load double,ptr %dest
  %new = fadd double %old,%sq
  store double %new,ptr %dest
  %next = add i32 %j,1
  %again = icmp ult i32 %next,6
  br i1 %again,label %column,label %advance
advance:
  %more = add i32 %row,1
  br label %read
check:
  %end = icmp eq i32 %got,-1
  %full = icmp eq i32 %row,150
  %ok = and i1 %end,%full
  br i1 %ok,label %start,label %bad
start:
  %base = load double,ptr @loss
  br label %choose
choose:
  %id = phi i32 [1,%start],[%inc,%choose]
  %min = phi double [%base,%start],[%best,%choose]
  %which = phi i32 [0,%start],[%winner,%choose]
  %addr = getelementptr double,ptr @loss,i32 %id
  %score = load double,ptr %addr
  %win = fcmp olt double %score,%min
  %best = select i1 %win,double %score,double %min
  %winner = select i1 %win,i32 %id,i32 %which
  %inc = add i32 %id,1
  %another = icmp ult i32 %inc,6
  br i1 %another,label %choose,label %done
done:
  %b = fdiv double %base,150.0
  %v = fdiv double %best,150.0
  %n = call i32 (ptr,...) @printf(ptr @result,i32 %winner,double %b,double %v)
  %failed = icmp slt i32 %n,1
  %status = zext i1 %failed to i32
  ret i32 %status
bad:
  ret i32 1
}
