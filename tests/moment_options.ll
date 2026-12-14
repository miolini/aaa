; Optional trainer experiments. Zero leaves the linear basis unchanged.
@option = internal global i64 0
@option_name = private constant [15 x i8] c"MOMENT_VARIANT\00"
declare ptr @getenv(ptr)
define internal void @options() {
  %s = call ptr @getenv(ptr @option_name)
  %absent = icmp eq ptr %s,null
  br i1 %absent,label %done,label %parse
parse:
  %ch = load i8,ptr %s
  %n = sub i8 %ch,48
  %valid = icmp ule i8 %n,1
  br i1 %valid,label %suffix,label %fail
suffix:
  %p = getelementptr i8,ptr %s,i64 1
  %tail = load i8,ptr %p
  %end = icmp eq i8 %tail,0
  %ok = and i1 %valid,%end
  br i1 %ok,label %record,label %fail
record:
  %mode = zext i8 %n to i64
  store i64 %mode,ptr @option
  br label %done
fail:
  call void @exit(i32 1)
  unreachable
done:
  ret void
}

; Seven C1 spans, nine trainable control coefficients. The last
; two spans share their endpoints exactly like the interior spans.
define internal {double,double,double} @quadratic_basis(double %u) {
  %v = fsub double 1.0,%u
  %uu = fmul double %u,%u
  %vv = fmul double %v,%v
  %left = fmul double %vv,0.5
  %right = fmul double %uu,0.5
  %side = fadd double %left,%right
  %center = fsub double 1.0,%side
  %a = insertvalue {double,double,double} poison,double %left,0
  %b = insertvalue {double,double,double} %a,double %center,1
  %c = insertvalue {double,double,double} %b,double %right,2
  ret {double,double,double} %c
}
define internal void @quadratic(i64 %base,double %x,ptr %dst,ptr %d,i1 %back) {
  %scaled = fmul double %x,0.875
  %bin = fptoui double %scaled to i64
  %last = icmp eq i64 %bin,7
  %k = select i1 %last,i64 6,i64 %bin
  %kf = uitofp i64 %k to double
  %u = fsub double %scaled,%kf
  %weights = call {double,double,double} @quadratic_basis(double %u)
  %l = extractvalue {double,double,double} %weights,0
  %m = extractvalue {double,double,double} %weights,1
  %h = extractvalue {double,double,double} %weights,2
  %a = add i64 %base,%k
  %b = add i64 %a,1
  %c = add i64 %a,2
  br i1 %back,label %vjp,label %eval
eval:
  %x1 = call double @value(ptr @weights,i64 %a)
  %x2 = call double @value(ptr @weights,i64 %b)
  %x3 = call double @value(ptr @weights,i64 %c)
  %v1 = fmul double %l,%x1
  %v2 = fmul double %m,%x2
  %v3 = fmul double %h,%x3
  %sum = fadd double %v1,%v2
  %y = fadd double %sum,%v3
  call void @accum(ptr %dst,double %y)
  ret void
vjp:
  %dy = load double,ptr %d
  %dl = fmul double %dy,%l
  %dm = fmul double %dy,%m
  %dh = fmul double %dy,%h
  %pl = getelementptr double,ptr @grad,i64 %a
  %pm = getelementptr double,ptr @grad,i64 %b
  %ph = getelementptr double,ptr @grad,i64 %c
  call void @accum(ptr %pl,double %dl)
  call void @accum(ptr %pm,double %dm)
  call void @accum(ptr %ph,double %dh)
  ret void
}
