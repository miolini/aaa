; At each group boundary, protect predicted future reset bytes plus
; minimum continuation framing before issuing a spendable allowance.
@cfg = private constant [10 x i8] c"%ld%ld%ld\00"
@record = private constant [13 x i8] c"%ld%ld%ld%lf\00"
@ledger = private constant [25 x i8] c"%ld %ld %ld %ld %ld %ld\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
declare i64 @llvm.smax.i64(i64, i64)
declare double @llvm.ceil.f64(double)
define i32 @main() {
entry:
  %ap = alloca i64
  %bp = alloca i64
  %cp = alloca i64
  %dp = alloca double
  %got = call i32 (ptr, ...) @scanf(ptr @cfg, ptr %ap, ptr %bp, ptr %cp)
  %ok = icmp eq i32 %got, 3
  br i1 %ok, label %header, label %bad
header:
  %frames = load i64, ptr %ap
  %period = load i64, ptr %bp
  %cap = load i64, ptr %cp
  %n0 = sub i64 %frames, 1
  %length = icmp ult i64 %n0, 1000000
  %c0 = sub i64 %cap, 1
  %ceiling = icmp ult i64 %c0, 1000000000000
  %a = icmp eq i64 %period, 30
  %b = icmp eq i64 %period, 50
  %c = icmp eq i64 %period, 150
  %ab = or i1 %a, %b
  %cadence = or i1 %ab, %c
  %bounds = and i1 %length, %ceiling
  %valid = and i1 %bounds, %cadence
  %half = lshr i64 %period, 1
  %join = add i64 %period, %half
  %payload = sub i64 %cap, 16416
  br i1 %valid, label %read, label %bad
read:
  %i = phi i64 [0,%header],[%end,%emit]
  %balance = phi i64 [%payload,%header],[%remaining,%emit]
  %rc = call i32 (ptr, ...) @scanf(ptr @record, ptr %ap, ptr %bp, ptr %cp, ptr %dp)
  %eof = icmp eq i32 %rc, -1
  br i1 %eof, label %finish, label %check
check:
  %row = icmp eq i32 %rc, 4
  br i1 %row, label %input, label %bad
input:
  %start = load i64, ptr %ap
  %n = load i64, ptr %bp
  %cost = load i64, ptr %cp
  %share = load double, ptr %dp
  %before = sub i64 %frames, %i
  %tail = icmp ult i64 %before, %join
  %expected = select i1 %tail, i64 %before, i64 %period
  %match = icmp eq i64 %start, %i
  %group = icmp eq i64 %n, %expected
  %more = icmp ult i64 %i, %frames
  %lo = fcmp oge double %share, 0.0
  %hi = fcmp ole double %share, 1.0
  %min = mul i64 %n, 25
  %possible = icmp uge i64 %cost, %min
  %max = mul i64 %n, 16777224
  %within = icmp ule i64 %cost, %max
  %one = and i1 %match, %group
  %two = and i1 %one, %more
  %three = and i1 %lo, %hi
  %four = and i1 %possible, %within
  %five = and i1 %two, %three
  %all = and i1 %five, %four
  br i1 %all, label %emit, label %bad
emit:
  %end = add i64 %i, %n
  %left = sub i64 %frames, %end
  %round = add i64 %left, %half
  %future = udiv i64 %round, %period
  %price = uitofp i64 %cost to double
  %forecast = fmul double %price, %share
  %up = call double @llvm.ceil.f64(double %forecast)
  %bytes = fptoui double %up to i64
  %key = call i64 @llvm.smax.i64(i64 %bytes, i64 25)
  %held = mul i64 %key, %future
  %inter = sub i64 %left, %future
  %floor = mul i64 %inter, 25
  %need = add i64 %held, %floor
  %remaining = sub i64 %balance, %cost
  %free = sub i64 %remaining, %need
  %owed = sub i64 %need, %remaining
  %usable = call i64 @llvm.smax.i64(i64 %free, i64 0)
  %debt = call i64 @llvm.smax.i64(i64 %owed, i64 0)
  %out = call i32 (ptr, ...) @printf(ptr @ledger, i64 %end, i64 %future, i64 %held, i64 %floor, i64 %usable, i64 %debt)
  %success = icmp sge i32 %out, 0
  br i1 %success, label %read, label %bad
finish:
  %missing = icmp ne i64 %i, %frames
  %status = zext i1 %missing to i32
  ret i32 %status
bad:
  ret i32 1
}
