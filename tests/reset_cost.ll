; Retrospective cost of a reference relative to an uninterrupted
; continuation packet. The baseline is the previous eight inter packets.
@input = private constant [10 x i8] c"%ld%ld%ld\00"
@price = private constant [23 x i8] c"%ld %ld %.3f %.3f %ld\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
define i32 @main() {
entry:
  %fp = alloca i64
  %bp = alloca i64
  %kp = alloca i64
  %ring = alloca [8 x i64]
  store [8 x i64] zeroinitializer, ptr %ring
  br label %read
read:
  %i = phi i64 [0,%entry],[%next,%advance]
  %n = phi i64 [0,%entry],[%count,%advance]
  %total = phi i64 [0,%entry],[%sum,%advance]
  %spent = phi i64 [0,%entry],[%new,%advance]
  %got = call i32 (ptr, ...) @scanf(ptr @input, ptr %fp, ptr %bp, ptr %kp)
  %eof = icmp eq i32 %got, -1
  br i1 %eof, label %end, label %check
check:
  %full = icmp eq i32 %got, 3
  br i1 %full, label %validate, label %bad
validate:
  %f = load i64, ptr %fp
  %b = load i64, ptr %bp
  %k = load i64, ptr %kp
  %order = icmp eq i64 %i, %f
  %nonempty = icmp sge i64 %b, 25
  %within = icmp ule i64 %b, 16777224
  %flag = icmp ult i64 %k, 2
  %size = and i1 %nonempty, %within
  %a = and i1 %size, %order
  %b0 = and i1 %a, %flag
  %first = icmp eq i64 %i, 0
  %key = icmp eq i64 %k, 1
  %wrong = xor i1 %key, true
  %missing = and i1 %first, %wrong
  %limit = icmp ult i64 %i, 2147483647
  %ok = and i1 %b0, %limit
  %valid = select i1 %missing, i1 false, i1 %ok
  br i1 %valid, label %route, label %bad
route:
  br i1 %key, label %reset, label %inter
reset:
  br i1 %first, label %advance, label %require
require:
  %enough = icmp uge i64 %n, 8
  br i1 %enough, label %emit, label %bad
emit:
  %td = uitofp i64 %total to double
  %expected = fmul double %td, 0.125
  %actual = uitofp i64 %b to double
  %extra = fsub double %actual, %expected
  %ret = call i32 (ptr, ...) @printf(ptr @price, i64 %i, i64 %b, double %expected, double %extra, i64 %spent)
  %success = icmp sge i32 %ret, 0
  br i1 %success, label %advance, label %bad
inter:
  %slot = and i64 %n, 7
  %p = getelementptr i64, ptr %ring, i64 %slot
  %old = load i64, ptr %p
  %keep = icmp ult i64 %n, 8
  %remove = select i1 %keep, i64 0, i64 %old
  store i64 %b, ptr %p
  %left = sub i64 %total, %remove
  %plus = add i64 %left, %b
  %inc = add i64 %n, 1
  br label %advance
advance:
  %sum = phi i64 [0,%reset],[0,%emit],[%plus,%inter]
  %count = phi i64 [0,%reset],[0,%emit],[%inc,%inter]
  %new = add i64 %spent, %b
  %next = add i64 %i, 1
  br label %read
end:
  %empty = icmp eq i64 %i, 0
  %rc = zext i1 %empty to i32
  ret i32 %rc
bad:
  ret i32 1
}
