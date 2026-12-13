; Linked only with the instrumented serial training optimizer.
; A stall requires a finite nonzero proposed delta and an unchanged
; binary32 subtraction result, before any clipping or normalization.
@attempts = internal global i64 0
@lost = internal global i64 0
@no_step = internal global i64 0
@rows = private constant [29 x i8] c"step\09%lld\09%d\09%lld\09%lld\09%lld\0A\00"
@detail = private constant [21 x i8] c"lost\09%lld\09%08x\09%08x\0A\00"
declare i32 @dprintf(i32,ptr,...)
declare void @exit(i32) noreturn

define void @observe_sub(i64 %idx, float %old, float %delta, float %result) {
  %x = load i64, ptr @attempts
  %y = add i64 %x, 1
  store i64 %y, ptr @attempts
  %ob = bitcast float %old to i32
  %db = bitcast float %delta to i32
  %ao = and i32 %ob, 2147483647
  %ad = and i32 %db, 2147483647
  %finite_o = icmp ult i32 %ao, 2139095040
  %finite_d = icmp ult i32 %ad, 2139095040
  %good = and i1 %finite_o, %finite_d
  br i1 %good, label %check, label %error
check:
  %zero = icmp eq i32 %ad, 0
  br i1 %zero, label %inactive, label %active
inactive:
  %z = load i64, ptr @no_step
  %zz = add i64 %z, 1
  store i64 %zz, ptr @no_step
  ret void
active:
  %same = fcmp oeq float %old, %result
  br i1 %same, label %stall, label %done
stall:
  %l = load i64, ptr @lost
  %ll = add i64 %l, 1
  store i64 %ll, ptr @lost
  %rc = call i32 (i32,ptr,...) @dprintf(i32 3,ptr @detail,i64 %idx,i32 %ob,i32 %db)
  %ok = icmp sgt i32 %rc, 0
  br i1 %ok, label %done, label %error
error:
  call void @exit(i32 66)
  unreachable
done:
  ret void
}

define void @finish_sub(i64 %step, i32 %site) {
  %n = load i64, ptr @attempts
  %z = load i64, ptr @no_step
  %s = load i64, ptr @lost
  %rc = call i32 (i32,ptr,...) @dprintf(i32 3,ptr @rows,i64 %step,i32 %site,i64 %n,i64 %z,i64 %s)
  %ok = icmp sgt i32 %rc, 0
  br i1 %ok, label %reset, label %error
error:
  call void @exit(i32 66)
  unreachable
reset:
  store i64 0, ptr @attempts
  store i64 0, ptr @no_step
  store i64 0, ptr @lost
  ret void
}
