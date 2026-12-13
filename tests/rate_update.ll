; One feedback step per complete measured joint offer. Target 98 percent
; of capacity and limit changes to an eighth of the previous request.
@fmt = private constant [10 x i8] c"%ld%ld%ld\00"
@out = private constant [5 x i8] c"%ld\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
declare i64 @llvm.umin.i64(i64, i64)
declare i64 @llvm.umax.i64(i64, i64)
define i32 @main() {
entry:
  %rp = alloca i64
  %cp = alloca i64
  %bp = alloca i64
  %n = call i32 (ptr, ...) @scanf(ptr @fmt, ptr %rp, ptr %cp, ptr %bp)
  %row = icmp eq i32 %n, 3
  br i1 %row, label %validate, label %bad
validate:
  %r = load i64, ptr %rp
  %c = load i64, ptr %cp
  %b = load i64, ptr %bp
  %extra = call i32 (ptr, ...) @scanf(ptr @fmt, ptr %rp, ptr %cp, ptr %bp)
  %end = icmp eq i32 %extra, -1
  %r0 = sub i64 %r, 1
  %c0 = sub i64 %c, 1
  %b0 = sub i64 %b, 1
  %rate = icmp ult i64 %r0, 1000000
  %cap = icmp ult i64 %c0, 1262500000
  %bytes = icmp ult i64 %b0, 10000000000
  %a = and i1 %rate, %cap
  %d = and i1 %bytes, %end
  %valid = and i1 %a, %d
  br i1 %valid, label %update, label %bad
update:
  %product = mul i64 %r, %c
  %goal = mul i64 %product, 98
  %half = mul i64 %b, 50
  %scale = mul i64 %b, 100
  %rounded = add i64 %goal, %half
  %proposal = udiv i64 %rounded, %scale
  %step = lshr i64 %r, 3
  %radius = call i64 @llvm.umax.i64(i64 %step, i64 1)
  %lo = sub i64 %r, %radius
  %hi = add i64 %r, %radius
  %floor = call i64 @llvm.umax.i64(i64 %lo, i64 1)
  %ceiling = call i64 @llvm.umin.i64(i64 %hi, i64 1000000)
  %lower = call i64 @llvm.umax.i64(i64 %proposal, i64 %floor)
  %next = call i64 @llvm.umin.i64(i64 %lower, i64 %ceiling)
  %result = call i32 (ptr, ...) @printf(ptr @out, i64 %next)
  %err = icmp slt i32 %result, 0
  %exit = zext i1 %err to i32
  ret i32 %exit
bad:
  ret i32 1
}
