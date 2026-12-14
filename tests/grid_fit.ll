; Aggregate training energy and distortion for one layer across models.
; Grid rows must arrive in complete ascending sweeps of bits 6 through 20.
@energy = internal global [15 x double] zeroinitializer
@loss = internal global [15 x double] zeroinitializer
@in = private constant [11 x i8] c"%d %lf %lf\00"
@out = private constant [4 x i8] c"%d\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)

define i32 @main() {
entry:
  %bits = alloca i32
  %e = alloca double
  %s = alloca double
  br label %read
read:
  %n = phi i64 [0,%entry],[%next,%store]
  %k = urem i64 %n,15
  %got = call i32 (ptr,...) @scanf(ptr @in,ptr %bits,ptr %e,ptr %s)
  switch i32 %got,label %bad [ i32 -1,label %end i32 3,label %check ]
check:
  %b = load i32,ptr %bits
  %wide = sext i32 %b to i64
  %expected = add i64 %k,6
  %seq = icmp eq i64 %expected,%wide
  %x = load double,ptr %e
  %y = load double,ptr %s
  %xp = fcmp oge double %x,0.0
  %yp = fcmp oge double %y,0.0
  %positive = and i1 %xp,%yp
  %tot = fadd double %x,%y
  %finite = fcmp olt double %tot,1.0e+100
  %range = and i1 %positive,%finite
  %ok = and i1 %seq,%range
  br i1 %ok,label %store,label %bad
store:
  %pe = getelementptr double,ptr @energy,i64 %k
  %ps = getelementptr double,ptr @loss,i64 %k
  %e0 = load double,ptr %pe
  %s0 = load double,ptr %ps
  %e1 = fadd double %e0,%x
  %s1 = fadd double %s0,%y
  store double %e1,ptr %pe
  store double %s1,ptr %ps
  %next = add i64 %n,1
  br label %read
end:
  %complete = icmp eq i64 %k,0
  %any = icmp ne i64 %n,0
  %valid = and i1 %complete,%any
  br i1 %valid,label %scan,label %bad
scan:
  %i = phi i64 [0,%end],[%j,%scan]
  %a = getelementptr double,ptr @energy,i64 %i
  %d = getelementptr double,ptr @loss,i64 %i
  %energy = load double,ptr %a
  %loss = load double,ptr %d
  %limit = fmul double %energy,1.0e-5
  %within = fcmp ole double %loss,%limit
  %j = add i64 %i,1
  %last = icmp eq i64 %j,15
  %stop = or i1 %last,%within
  br i1 %stop,label %result,label %scan
result:
  br i1 %within,label %emit,label %bad
emit:
  %id = trunc i64 %i to i32
  %answer = add i32 %id,6
  %written = call i32 (ptr,...) @printf(ptr @out,i32 %answer)
  %err = icmp slt i32 %written,0
  %rc = zext i1 %err to i32
  ret i32 %rc
bad:
  ret i32 1
}
