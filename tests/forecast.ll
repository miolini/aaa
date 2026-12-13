; Online byte projection for a single native file. Two linear spline edges
; learn the departure from nominal packet size using only the prior state.
@q = internal global [9 x double] zeroinitializer
@h = internal global [9 x double] zeroinitializer
@in = private constant [7 x i8] c"%d%d%d\00"
@fmt = private constant [23 x i8] c"%d %ld %.6f %.6f %.6f\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
declare double @llvm.maxnum.f64(double, double)

; x is in [0,1]. Return the preupdate value and apply the gradient
; only to the two knots whose basis functions cover the input.
define internal double @edge(ptr %s, double %x, double %step) {
  %t = fmul double %x, 8.0
  %i = fptoui double %t to i32
  %last = icmp eq i32 %i, 8
  %j = select i1 %last, i32 7, i32 %i
  %k = uitofp i32 %j to double
  %f = fsub double %t, %k
  %g = fsub double 1.0, %f
  %a = getelementptr double, ptr %s, i32 %j
  %b = getelementptr double, ptr %a, i64 1
  %u = load double, ptr %a
  %v = load double, ptr %b
  %p = fmul double %g, %u
  %r = fmul double %f, %v
  %out = fadd double %p, %r
  %l = fmul double %g, %step
  %m = fmul double %f, %step
  %un = fadd double %u, %l
  %vn = fadd double %v, %m
  store double %un, ptr %a
  store double %vn, ptr %b
  ret double %out
}

define i32 @main() {
  %ip = alloca i32
  %bp = alloca i32
  %qp = alloca i32
  %n = call i32 (ptr, ...) @scanf(ptr @in, ptr %ip, ptr %bp, ptr %qp)
  %frames = load i32, ptr %ip
  %rate = load i32, ptr %bp
  %header = load i32, ptr %qp
  %read = icmp eq i32 %n, 3
  br i1 %read, label %setup, label %fail
setup:
  %len = icmp sgt i32 %frames, 0
  %hz = icmp sgt i32 %rate, 0
  %size = icmp sge i32 %header, 0
  %both = and i1 %len, %hz
  %ok = and i1 %both, %size
  br i1 %ok, label %start, label %fail
start:
  %nd = uitofp i32 %frames to double
  %rd = uitofp i32 %rate to double
  %initial = zext i32 %header to i64
  %hd = uitofp i32 %header to double
  %bits = fmul double %rd, 1000.0
  %budget = fdiv double %bits, 240.0
  %cap = fmul double %budget, %nd
  %payload = fsub double %cap, %hd
  %avg = fdiv double %payload, %nd
  %nominal = call double @llvm.maxnum.f64(double %avg, double 25.0)
  br label %loop
loop:
  %i = phi i32 [0,%start],[%next,%emit]
  %used = phi i64 [%initial,%start],[%spent,%emit]
  %lastq = phi double [0.0,%start],[%x,%emit]
  %prev = phi double [0.5,%start],[%y,%emit]
  %excess_debt = phi double [0.0,%start],[%new_debt,%emit]
  %m = call i32 (ptr, ...) @scanf(ptr @in, ptr %ip, ptr %bp, ptr %qp)
  %full = icmp eq i32 %m, 3
  br i1 %full, label %valid, label %fail
valid:
  %id = load i32, ptr %ip
  %b = load i32, ptr %bp
  %q12 = load i32, ptr %qp
  %same = icmp eq i32 %id, %i
  %pos = icmp sge i32 %b, 25
  %minus = sub i32 %q12, 1
  %range = icmp ult i32 %minus, 65535
  %pair = and i1 %same, %pos
  %good = and i1 %pair, %range
  br i1 %good, label %learn, label %fail
learn:
  %bytes = zext i32 %b to i64
  %spent = add i64 %used, %bytes
  %sample = uitofp i32 %b to double
  %ratio = fdiv double %sample, %nominal
  %a = call double @edge(ptr @q, double %lastq, double 0.0)
  %z = call double @edge(ptr @h, double %prev, double 0.0)
  %offset = fadd double %a, %z
  %guess = fadd double %offset, 1.0
  %error = fsub double %ratio, %guess
  %grad = fmul double %error, 0.03125
  %first = icmp eq i32 %i, 0
  %step = select i1 %first, double 0.0, double %grad
  call double @edge(ptr @q, double %lastq, double %step)
  call double @edge(ptr @h, double %prev, double %step)
  %qd = uitofp i32 %q12 to double
  %x = fdiv double %qd, 65535.0
  %den = fadd double %sample, %nominal
  %y = fdiv double %sample, %den
  %u = call double @edge(ptr @q, double %x, double 0.0)
  %v = call double @edge(ptr @h, double %y, double 0.0)
  %sum = fadd double %u, %v
  %factor = fadd double %sum, 1.0
  %cost = fmul double %factor, %nominal
  %next = add i32 %i, 1
  %left = sub i32 %frames, %next
  %remaining = uitofp i32 %left to double
  %minimum = fmul double %remaining, 25.0
  %past = uitofp i64 %spent to double
  %slack = fsub double %cap, %past
  %terminal = icmp eq i32 %left, 0
  %available = select i1 %terminal, double 0.0, double %slack
  %flat = call double @llvm.maxnum.f64(double %minimum, double %available)
  %projection = fmul double %remaining, %cost
  ; At the shared step ceiling, rate control can no longer spend down
  ; excess debt by increasing that step. Forecast the learned excess.
  %ceiling = icmp eq i32 %q12, 65535
  %limited = call double @llvm.maxnum.f64(double %flat, double %projection)
  ; Do not extrapolate a high step alone. A reference burst can be
  ; followed by cheap packets even at that step. Require cumulative
  ; excess exceeding a quarter of the nominal cost of saturated
  ; packets only. This excludes expensive unsaturated resets.
  %margin = fmul double %nominal, 1.25
  %debt = fsub double %sample, %margin
  %added = fadd double %excess_debt, %debt
  %new_debt = select i1 %ceiling, double %added, double %excess_debt
  %excess = fcmp ogt double %new_debt, 0.0
  %constrained = and i1 %ceiling, %excess
  %future = select i1 %constrained, double %limited, double %flat
  %total = fadd double %past, %future
  %baseline = fadd double %past, %flat
  br label %emit
emit:
  call i32 (ptr, ...) @printf(ptr @fmt, i32 %i, i64 %spent, double %future, double %total, double %baseline)
  %done = icmp eq i32 %next, %frames
  br i1 %done, label %end, label %loop
end:
  %eof = call i32 (ptr, ...) @scanf(ptr @in, ptr %ip, ptr %bp, ptr %qp)
  %clean = icmp eq i32 %eof, -1
  %rc = select i1 %clean, i32 0, i32 1
  ret i32 %rc
fail:
  ret i32 1
}
