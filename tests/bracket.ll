; Consume strictly increasing (request, bytes, chosen) tuples for one
; side of a single native capture. Only the winning neighbors matter.
@fmt = private constant [13 x i8] c"%lld%lld%lld\00"
@out = private constant [11 x i8] c"%lld %lld\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
@flag_jump = private constant [7 x i8] c"--jump\00"
declare i32 @strcmp(ptr,ptr)
declare double @llvm.fabs.f64(double)
define i32 @main(i32 %argc, ptr %argv) {
start:
  switch i32 %argc, label %bad [i32 1, label %entry i32 2, label %mode]
mode:
  %p = getelementptr ptr, ptr %argv, i32 1
  %arg = load ptr, ptr %p
  %diff = call i32 @strcmp(ptr %arg, ptr @flag_jump)
  %known = icmp eq i32 %diff, 0
  br i1 %known, label %entry, label %bad
entry:
  %jump = icmp eq i32 %argc, 2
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
  %old = phi i64 [0,%entry],[%b,%keep]
  %best = phi double [0.0,%entry],[%score,%keep]
  %probe = phi i64 [0,%entry],[%pick,%keep]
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
  %single = xor i1 %double, true
  %once = or i1 %jump, %single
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
  ; Score the change in bytes per requested kbps. Cross products
  ; are bounded by 10^18. A crossing takes precedence over magnitude.
  %x = mul i64 %prev, %b
  %y = mul i64 %r, %old
  %sum = add i64 %x, %y
  %delta = sub i64 %x, %y
  %d = sitofp i64 %delta to double
  %abs = call double @llvm.fabs.f64(double %d)
  %nonzero = select i1 %notfirst, i64 %sum, i64 1
  %den = uitofp i64 %nonzero to double
  %rel = fdiv double %abs, %den
  %cross = xor i1 %w, %winner
  %inverted = icmp ult i64 %b, %old
  %bonus = select i1 %cross, double 2.0, double 0.0
  %bias = select i1 %inverted, double 1.0, double 0.0
  %weight = fadd double %bonus, %bias
  %test = fadd double %weight, %rel
  %large = fcmp ogt double %test, 1.25e-1
  %better = fcmp ogt double %test, %best
  %promising = and i1 %large, %better
  %choose = and i1 %usable, %promising
  %pick = select i1 %choose, i64 %mid, i64 %probe
  %score = select i1 %choose, double %test, double %best
  %left = select i1 %w, i64 %value, i64 %low
  %right = select i1 %winner, i64 %value, i64 %high
  br label %read
finish:
  %enough = icmp uge i32 %count, 2
  %ready = select i1 %jump, i1 %enough, i1 %seen
  br i1 %ready, label %emit, label %bad
emit:
  %one = select i1 %jump, i64 %probe, i64 %low
  %two = select i1 %jump, i64 0, i64 %high
  %res = call i32 (ptr, ...) @printf(ptr @out, i64 %one, i64 %two)
  %err = icmp slt i32 %res, 0
  %rc = zext i1 %err to i32
  ret i32 %rc
bad:
  ret i32 1
}
