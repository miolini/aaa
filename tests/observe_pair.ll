; For each parameter, compare the local loss gradient with the extra
; gradient induced by the other modality at the very same model state.
@pair_fmt = private constant [40 x i8] c"%lld\09%d\09%d\09%lld\09%lld\09%.17g\09%.17g\09%.17g\0A\00"
declare i32 @dprintf(i32,ptr,...)
declare void @exit(i32) noreturn
define void @observe_pair(ptr %local, ptr %joint, i64 %step, i32 %site) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %dot = phi double [0.0,%entry],[%dd,%loop]
  %aa = phi double [0.0,%entry],[%aaa,%loop]
  %bb = phi double [0.0,%entry],[%bbb,%loop]
  %overlap = phi i64 [0,%entry],[%oo,%loop]
  %opposed = phi i64 [0,%entry],[%cc,%loop]
  %pa = getelementptr float, ptr %local, i64 %i
  %pj = getelementptr float, ptr %joint, i64 %i
  %la = load float, ptr %pa
  %lj = load float, ptr %pj
  %a = fpext float %la to double
  %j = fpext float %lj to double
  %b = fsub double %j, %a
  %ab = fmul double %a, %b
  %a2 = fmul double %a, %a
  %b2 = fmul double %b, %b
  %dd = fadd double %dot, %ab
  %aaa = fadd double %aa, %a2
  %bbb = fadd double %bb, %b2
  %active = fcmp one double %ab, 0.0
  %negative = fcmp olt double %ab, 0.0
  %o = zext i1 %active to i64
  %c = zext i1 %negative to i64
  %oo = add i64 %overlap, %o
  %cc = add i64 %opposed, %c
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, 4096
  br i1 %end, label %check, label %loop
check:
  %sum = fadd double %aaa, %bbb
  %finite = fcmp olt double %sum, 0x7FF0000000000000
  br i1 %finite, label %emit, label %fail
emit:
  %neg = fcmp olt double %dd, 0.0
  %flag = zext i1 %neg to i32
  %rc = call i32 (i32,ptr,...) @dprintf(i32 3,ptr @pair_fmt,i64 %step,i32 %site,i32 %flag,i64 %oo,i64 %cc,double %aaa,double %bbb,double %dd)
  %ok = icmp sgt i32 %rc, 0
  br i1 %ok, label %done, label %fail
fail:
  call void @exit(i32 67)
  unreachable
done:
  ret void
}
