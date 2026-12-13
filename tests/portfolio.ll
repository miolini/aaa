; Offline search over whole, independently decodable joint streams.
; The ID maps to an immutable capture, never to a modality or packet range.
%Point = type {i64, double, double, double}
@points = internal global [64 x %Point] zeroinitializer
@present = internal global i64 0
@front = internal global i64 0
@input = private constant [18 x i8] c"%lld%lld%lf%lf%lf\00"
@keep = private constant [11 x i8] c"KEEP %lld\0A\00"
declare i32 @scanf(ptr, ...)
declare i32 @printf(ptr, ...)
declare i1 @llvm.is.fpclass.f64(double, i32 immarg)

; A lower ID breaks exact ties independent of input order.
define internal i1 @dominates(i64 %x, i64 %y) {
  %a = getelementptr %Point, ptr @points, i64 %x
  %b = getelementptr %Point, ptr @points, i64 %y
  %ca = load i64, ptr %a
  %cb = load i64, ptr %b
  %cheaper = icmp ult i64 %ca, %cb
  %fits = icmp ule i64 %ca, %cb
  br i1 %fits, label %axis, label %no
axis:
  %k = phi i64 [1,%0],[%next,%step]
  %strict = phi i1 [%cheaper,%0],[%gain,%step]
  %pa = getelementptr double, ptr %a, i64 %k
  %pb = getelementptr double, ptr %b, i64 %k
  %av = load double, ptr %pa
  %bv = load double, ptr %pb
  %ok = fcmp oge double %av, %bv
  br i1 %ok, label %step, label %no
step:
  %better = fcmp ogt double %av, %bv
  %gain = or i1 %strict, %better
  %next = add i64 %k, 1
  %done = icmp eq i64 %next, 4
  br i1 %done, label %tie, label %axis
tie:
  %lower = icmp ult i64 %x, %y
  %result = or i1 %gain, %lower
  ret i1 %result
no:
  ret i1 false
}

; Remove dominated entries only after checking all possible dominators.
define internal void @insert(i64 %id, i64 %bit) {
  %old = load i64, ptr @front
  %added = or i64 %old, %bit
  br label %loop
loop:
  %i = phi i64 [0,%0],[%inc,%next]
  %mask = phi i64 [%added,%0],[%m,%next]
  %flag = shl i64 1, %i
  %v = and i64 %old, %flag
  %yes = icmp ne i64 %v, 0
  br i1 %yes, label %compare, label %next
compare:
  %drop = call i1 @dominates(i64 %i, i64 %id)
  br i1 %drop, label %done, label %replace
replace:
  %evict = call i1 @dominates(i64 %id, i64 %i)
  %without = xor i64 %mask, %flag
  %updated = select i1 %evict, i64 %without, i64 %mask
  br label %next
next:
  %m = phi i64 [%mask,%loop],[%updated,%replace]
  %inc = add i64 %i, 1
  %full = icmp eq i64 %inc, 64
  br i1 %full, label %commit, label %loop
commit:
  store i64 %m, ptr @front
  br label %done
done:
  ret void
}

define i32 @main(i32 %argc, ptr %argv) {
  %slot = alloca i64
  %tmp = alloca %Point
  %v = getelementptr %Point, ptr %tmp, i32 0, i32 1
  %n = getelementptr %Point, ptr %tmp, i32 0, i32 2
  %a = getelementptr %Point, ptr %tmp, i32 0, i32 3
  br label %read
read:
  %fields = call i32 (ptr, ...) @scanf(ptr @input, ptr %slot, ptr %tmp, ptr %v, ptr %n, ptr %a)
  %end = icmp eq i32 %fields, -1
  br i1 %end, label %report, label %validate
validate:
  %row = icmp eq i32 %fields, 5
  br i1 %row, label %key, label %bad
key:
  %id = load i64, ptr %slot
  %bound = icmp ult i64 %id, 64
  %bytes = load i64, ptr %tmp
  %positive = icmp sgt i64 %bytes, 0
  %good = and i1 %bound, %positive
  br i1 %good, label %metrics, label %bad
metrics:
  %k = phi i64 [1,%key],[%next,%advance]
  %p = getelementptr double, ptr %tmp, i64 %k
  %x = load double, ptr %p
  %finite = call i1 @llvm.is.fpclass.f64(double %x, i32 504)
  br i1 %finite, label %advance, label %bad
advance:
  %next = add i64 %k, 1
  %last = icmp eq i64 %next, 4
  br i1 %last, label %duplicate, label %metrics
duplicate:
  %bit = shl i64 1, %id
  %seen = load i64, ptr @present
  %already = and i64 %seen, %bit
  %new = icmp eq i64 %already, 0
  br i1 %new, label %save, label %bad
save:
  %all = or i64 %seen, %bit
  store i64 %all, ptr @present
  %point = load %Point, ptr %tmp
  %dst = getelementptr %Point, ptr @points, i64 %id
  store %Point %point, ptr %dst
  call void @insert(i64 %id, i64 %bit)
  br label %read
report:
  %frontier = load i64, ptr @front
  %any = icmp ne i64 %frontier, 0
  br i1 %any, label %each, label %bad
each:
  %i = phi i64 [0,%report],[%inc,%step]
  %flag = shl i64 1, %i
  %test = and i64 %frontier, %flag
  %live = icmp ne i64 %test, 0
  br i1 %live, label %print, label %step
print:
  %r = call i32 (ptr, ...) @printf(ptr @keep, i64 %i)
  %ok = icmp sgt i32 %r, 0
  br i1 %ok, label %step, label %bad
step:
  %inc = add i64 %i, 1
  %done = icmp eq i64 %inc, 64
  br i1 %done, label %success, label %each
success:
  %plain = icmp eq i32 %argc, 1
  br i1 %plain, label %complete, label %search
search:
  %status = call i32 @search(i32 %argc, ptr %argv)
  ret i32 %status
complete:
  ret i32 0
bad:
  ret i32 1
}

@winner = private constant [18 x i8] c"SELECT %lld %lld\0A\00"
@miss = private constant [12 x i8] c"INFEASIBLE\0A\00"

; Parse a positive decimal cap without rounding bytes through floating point.
define internal i64 @budget(ptr %s) {
  br label %loop
loop:
  %p = phi ptr [%s,%0],[%next,%add]
  %acc = phi i64 [0,%0],[%sum,%add]
  %byte = load i8, ptr %p
  %end = icmp eq i8 %byte, 0
  br i1 %end, label %done, label %check
check:
  %d = sub i8 %byte, 48
  %digit = icmp ult i8 %d, 10
  %room = icmp ule i64 %acc, 922337203685477580
  %ok = and i1 %digit, %room
  br i1 %ok, label %add, label %fail
add:
  %wide = zext i8 %d to i64
  %ten = mul i64 %acc, 10
  %sum = add i64 %ten, %wide
  %next = getelementptr i8, ptr %p, i64 1
  %safe = icmp sgt i64 %sum, -1
  br i1 %safe, label %loop, label %fail
done:
  ret i64 %acc
fail:
  ret i64 0
}

@protect = private constant [8 x i8] c"protect\00"
declare i32 @strcmp(ptr, ptr)
define internal i32 @search(i32 %argc, ptr %argv) {
  %args = icmp eq i32 %argc, 2
  br i1 %args, label %parse, label %extra
extra:
  %three = icmp eq i32 %argc, 3
  br i1 %three, label %check, label %bad
check:
  %pp = getelementptr ptr, ptr %argv, i64 2
  %mode = load ptr, ptr %pp
  %cmp = call i32 @strcmp(ptr %mode, ptr @protect)
  %guard = icmp eq i32 %cmp, 0
  br i1 %guard, label %parse, label %bad
parse:
  %arg = getelementptr ptr, ptr %argv, i64 1
  %s = load ptr, ptr %arg
  %cap = call i64 @budget(ptr %s)
  %valid = icmp ne i64 %cap, 0
  %mask = load i64, ptr @front
  br i1 %valid, label %loop, label %bad
loop:
  %i = phi i64 [0,%parse],[%next,%advance]
  %winner = phi i64 [-1,%parse],[%id,%advance]
  %cost = phi i64 [0,%parse],[%bytes,%advance]
  %best = phi double [0.0,%parse],[%quality,%advance]
  %bit = shl i64 1, %i
  %test = and i64 %mask, %bit
  %live = icmp ne i64 %test, 0
  %point = getelementptr %Point, ptr @points, i64 %i
  %size = load i64, ptr %point
  %fits = icmp ule i64 %size, %cap
  ; In protected mode the audio coordinate is the worst change in dB
  ; across the native mix and all present channels relative to the anchor.
  %ap = getelementptr %Point, ptr %point, i32 0, i32 3
  %margin = load double, ptr %ap
  %preserved = fcmp oge double %margin, 0.0
  %sound = or i1 %args, %preserved
  %possible = and i1 %live, %fits
  %candidate = and i1 %possible, %sound
  br i1 %candidate, label %score, label %skip
score:
  %vp = getelementptr %Point, ptr %point, i32 0, i32 1
  %np = getelementptr %Point, ptr %point, i32 0, i32 2
  %v = load double, ptr %vp
  %n = load double, ptr %np
  %vl = fcmp olt double %v, %n
  %value = select i1 %vl, double %v, double %n
  %better = fcmp ogt double %value, %best
  %equal = fcmp oeq double %value, %best
  %lower = icmp ult i64 %size, %cost
  %tie = and i1 %equal, %lower
  %first = icmp eq i64 %winner, -1
  %preferred = or i1 %better, %tie
  %use = or i1 %first, %preferred
  br i1 %use, label %advance, label %skip
skip:
  br label %advance
advance:
  %id = phi i64 [%winner,%skip],[%i,%score]
  %bytes = phi i64 [%cost,%skip],[%size,%score]
  %quality = phi double [%best,%skip],[%value,%score]
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, 64
  br i1 %end, label %report, label %loop
report:
  %empty = icmp eq i64 %id, -1
  %fmt = select i1 %empty, ptr @miss, ptr @winner
  %rc = call i32 (ptr, ...) @printf(ptr %fmt, i64 %id, i64 %bytes)
  %error = icmp slt i32 %rc, 0
  %exit = zext i1 %error to i32
  ret i32 %exit
bad:
  ret i32 1
}
