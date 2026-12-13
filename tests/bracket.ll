; Consume strictly increasing (request, bytes, chosen) tuples for one
; side of a single native capture. Only the winning neighbors matter.
@fmt = private constant [13 x i8] c"%lld%lld%lld\00"
@out = private constant [11 x i8] c"%lld %lld\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
define i32 @main() {
entry:
  %rp = alloca i64
  %bp = alloca i64
  %wp = alloca i64
  br label %read
read:
  %prev = phi i64 [0,%entry],[%r,%keep]
  %count = phi i32 [0,%entry],[%next,%keep]
  %winner = phi i1 [false,%entry],[%w,%keep]
  %seen = phi i1 [false,%entry],[%found,%keep]
  %low = phi i64 [0,%entry],[%left,%keep]
  %high = phi i64 [0,%entry],[%right,%keep]
  %got = call i32 (ptr, ...) @scanf(ptr @fmt, ptr %rp, ptr %bp, ptr %wp)
  %eof = icmp eq i32 %got, -1
  br i1 %eof, label %finish, label %check
check:
  %row = icmp eq i32 %got, 3
  %space = icmp ult i32 %count, 32
  %ok = and i1 %space, %row
  br i1 %ok, label %validate, label %bad
validate:
  %r = load i64, ptr %rp
  %b = load i64, ptr %bp
  %flag = load i64, ptr %wp
  %ordered = icmp sgt i64 %r, %prev
  %range = icmp ule i64 %r, 1000000
  %size = icmp sgt i64 %b, 0
  %bounded = icmp ule i64 %b, 1000000000000
  %legal = icmp ult i64 %flag, 2
  %w = icmp eq i64 %flag, 1
  %double = and i1 %seen, %w
  %once = xor i1 %double, true
  %rates = and i1 %ordered, %range
  %bytes = and i1 %size, %bounded
  %win = and i1 %legal, %once
  %a = and i1 %rates, %bytes
  %valid = and i1 %a, %win
  br i1 %valid, label %keep, label %bad
keep:
  %next = add i32 %count, 1
  %found = or i1 %seen, %w
  %gap = sub i64 %r, %prev
  %open = icmp ugt i64 %gap, 1
  %notfirst = icmp ne i64 %prev, 0
  %usable = and i1 %open, %notfirst
  %half = lshr i64 %gap, 1
  %mid = add i64 %prev, %half
  %value = select i1 %usable, i64 %mid, i64 0
  %left = select i1 %w, i64 %value, i64 %low
  %right = select i1 %winner, i64 %value, i64 %high
  br label %read
finish:
  br i1 %seen, label %emit, label %bad
emit:
  %res = call i32 (ptr, ...) @printf(ptr @out, i64 %low, i64 %high)
  %err = icmp slt i32 %res, 0
  %rc = zext i1 %err to i32
  ret i32 %rc
bad:
  ret i32 1
}
