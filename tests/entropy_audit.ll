; One capture per process. Replay the real AA12 entropy kernels, with one
; bounded scratch tensor reused between scales and a single range state.
%RangeDec = type { ptr, i64, i64, i32, i32 }
@weights = internal global [4096 x float] zeroinitializer, align 64
@storage = internal global ptr null
@cols = internal global i64 0
@area = internal global i64 0
@exhausted = global i1 false
@bad_coordinate = external global i1
@.coordinate = private constant [33 x i8] c"AA12 invalid lattice coordinate\0A\00"
@.nonzero = private constant [37 x i8] c"AA12 noncanonical range termination\0A\00"
@.surplus = private constant [32 x i8] c"AA12 surplus joint range bytes\0A\00"
@.short = private constant [34 x i8] c"AA12 exhausted joint range input\0A\00"
declare i32 @dprintf(i32, ptr, ...)
declare ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare i32 @aaa_walk_packets(ptr, ptr, ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa10_rc_decode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_reference(ptr, ptr, i64, i64, i32)

define internal i1 @setup(ptr %buf) {
  %wp = getelementptr i32, ptr %buf, i64 2
  %hp = getelementptr i32, ptr %buf, i64 3
  %w = load i32, ptr %wp
  %h = load i32, ptr %hp
  %wi = sub i32 %w, 1
  %hi = sub i32 %h, 1
  %wok = icmp ult i32 %wi, 8192
  %hok = icmp ult i32 %hi, 8192
  %dims = or i32 %w, %h
  %rem = and i32 %dims, 7
  %grid = icmp eq i32 %rem, 0
  %size = and i1 %wok, %hok
  %valid = and i1 %size, %grid
  br i1 %valid, label %alloc, label %fail
alloc:
  %w8 = lshr i32 %w, 3
  %h8 = lshr i32 %h, 3
  %width = zext i32 %w8 to i64
  %height = zext i32 %h8 to i64
  %n = mul i64 %width, %height
  store i64 %width, ptr @cols
  store i64 %n, ptr @area
  ; Fine RGB has 32 words per coarse site, fine PCM at most 4096 words.
  %rgb = mul i64 %n, 64
  %small = icmp ult i64 %rgb, 8192
  %bytes = select i1 %small, i64 8192, i64 %rgb
  %cap = add i64 %bytes, 4
  %s = call ptr @malloc(i64 %cap)
  store ptr %s, ptr @storage
  %ok = icmp ne ptr %s, null
  %params = getelementptr i8, ptr %buf, i64 32
  call void @llvm.memcpy.p0.p0.i64(ptr @weights, ptr %params, i64 16384, i1 false)
  br label %scan
scan:
  %i = phi i64 [0, %alloc], [%next, %step]
  %p = getelementptr i32, ptr @weights, i64 %i
  %word = load i32, ptr %p
  %exp = and i32 %word, 2139095040
  %invalid = icmp eq i32 %exp, 2139095040
  br i1 %invalid, label %fail, label %step
step:
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, 4096
  br i1 %more, label %scan, label %ready
ready:
  ret i1 %ok
fail:
  ret i1 false
}

; A poison word just inside the expected extent detects short writes.
; The two adjacent guard words detect an off by one in either direction.
define internal i1 @extent(ptr %base, i64 %words) {
  %end = getelementptr i16, ptr %base, i64 %words
  %past = getelementptr i16, ptr %end, i64 1
  %l = load i16, ptr %base
  %v = load i16, ptr %end
  %r = load i16, ptr %past
  %left = icmp eq i16 %l, 23130
  %right = icmp eq i16 %r, 23130
  %filled = icmp ne i16 %v, -32768
  %guards = and i1 %left, %right
  %ok = and i1 %filled, %guards
  ret i1 %ok
}

define internal i1 @scale(ptr %rc, i64 %n, i64 %width, i64 %channels, i64 %inter, i1 %reference) {
  %base = load ptr, ptr @storage
  %words = mul i64 %n, %channels
  %q = getelementptr i16, ptr %base, i64 1
  %end = getelementptr i16, ptr %base, i64 %words
  %past = getelementptr i16, ptr %end, i64 1
  store i16 23130, ptr %base
  store i16 -32768, ptr %end
  store i16 23130, ptr %past
  br i1 %reference, label %reset, label %prior
reset:
  call void @aaa10_reference(ptr %rc, ptr %q, i64 %n, i64 %width, i32 1)
  br label %done
prior:
  call void @aaa10_rc_decode_scale(ptr %rc, ptr %q, ptr @weights, i64 %n, i64 %width, i64 %channels, i64 %inter)
  br label %done
done:
  %short = load i1, ptr @exhausted
  br i1 %short, label %reject, label %check
reject:
  call i32 (i32, ptr, ...) @dprintf(i32 2, ptr @.short)
  ret i1 false
check:
  %bad = load i1, ptr @bad_coordinate
  br i1 %bad, label %invalid, label %extent
invalid:
  call i32 (i32, ptr, ...) @dprintf(i32 2, ptr @.coordinate)
  ret i1 false
extent:
  %ok = call i1 @extent(ptr %base, i64 %words)
  ret i1 %ok
}

define internal i1 @audit(ptr %data, i64 %len, i1 %key, i16 %af) {
  %rc = alloca %RangeDec, align 16
  store i1 false, ptr @exhausted
  store i1 false, ptr @bad_coordinate
  call void @rc_dec_init(ptr %rc, ptr %data, i64 %len)
  %inter = select i1 %key, i64 0, i64 1
  %pcm = icmp ne i16 %af, 0
  br i1 %pcm, label %origin, label %coarse
origin:
  %o = call i1 @scale(ptr %rc, i64 1, i64 1, i64 10, i64 %inter, i1 false)
  br i1 %o, label %coarse, label %bad
coarse:
  %w = load i64, ptr @cols
  %n = load i64, ptr @area
  %c = call i1 @scale(ptr %rc, i64 %n, i64 %w, i64 6, i64 %inter, i1 %key)
  br i1 %c, label %middle, label %bad
middle:
  %wm = shl i64 %w, 1
  %nm = shl i64 %n, 2
  %m = call i1 @scale(ptr %rc, i64 %nm, i64 %wm, i64 3, i64 %inter, i1 false)
  br i1 %m, label %fine, label %bad
fine:
  %wf = shl i64 %w, 2
  %nf = shl i64 %n, 4
  %f = call i1 @scale(ptr %rc, i64 %nf, i64 %wf, i64 2, i64 %inter, i1 false)
  br i1 %f, label %tail, label %bad
tail:
  br i1 %pcm, label %sound, label %finish
sound:
  %samples = zext i16 %af to i64
  %nc = lshr i64 %samples, 3
  %na = lshr i64 %samples, 1
  %ac = call i1 @scale(ptr %rc, i64 %nc, i64 1, i64 4, i64 %inter, i1 false)
  br i1 %ac, label %detail, label %bad
detail:
  %ad = call i1 @scale(ptr %rc, i64 %na, i64 1, i64 2, i64 %inter, i1 false)
  br i1 %ad, label %finish, label %bad
finish:
  %posp = getelementptr %RangeDec, ptr %rc, i32 0, i32 1
  %pos = load i64, ptr %posp
  %same = icmp eq i64 %pos, %len
  br i1 %same, label %terminal, label %unused
terminal:
  ; Five ShiftLow operations flush the exact lower endpoint. The decoder
  ; subtracts the same interval offsets, so the residual must be zero.
  %cp = getelementptr %RangeDec, ptr %rc, i32 0, i32 4
  %code = load i32, ptr %cp
  %lower = icmp eq i32 %code, 0
  br i1 %lower, label %success, label %noncanonical
noncanonical:
  call i32 (i32, ptr, ...) @dprintf(i32 2, ptr @.nonzero)
  ret i1 false
unused:
  call i32 (i32, ptr, ...) @dprintf(i32 2, ptr @.surplus)
  ret i1 false
success:
  %reported = call i1 @report(i64 %len, i1 %key)
  ret i1 %reported
bad:
  ret i1 false
}

define i32 @main(i32 %argc, ptr %argv) {
  %ok = icmp eq i32 %argc, 2
  br i1 %ok, label %run, label %option
option:
  %extra = icmp eq i32 %argc, 3
  br i1 %extra, label %read, label %usage
read:
  %slot = getelementptr ptr, ptr %argv, i64 2
  %arg = load ptr, ptr %slot
  %cmp = call i32 @strcmp(ptr %arg, ptr @flag)
  %match = icmp eq i32 %cmp, 0
  store i1 %match, ptr @enabled
  br i1 %match, label %run, label %usage
run:
  %p = getelementptr ptr, ptr %argv, i64 1
  %path = load ptr, ptr %p
  %status = call i32 @aaa_walk_packets(ptr %path, ptr @setup, ptr @audit)
  %s = load ptr, ptr @storage
  call void @free(ptr %s)
  ret i32 %status
usage:
  ret i32 2
}

@enabled = internal global i1 false
@ideal = internal global double 0.0
@shrink = internal global double 0.0
@serial = internal global i64 0
@flag = private constant [7 x i8] c"--cost\00"
@.cost = private constant [45 x i8] c"COST %lld %d %.9f %.9f %lld %lld %.12g %lld\0A\00"
declare i32 @strcmp(ptr, ptr)
declare double @llvm.log2.f64(double)

; Accumulate surprisal under the rounded probability model and under the
; actual integer splits separately. Bypass decisions include EG tails.
define void @price(i32 %mass, i32 %before, i32 %after) {
  %active = load i1, ptr @enabled
  br i1 %active, label %count, label %done
count:
  %m = uitofp i32 %mass to double
  %l = call double @llvm.log2.f64(double %m)
  %bits = fsub double 1.200000e+01, %l
  %v = load double, ptr @ideal
  %total = fadd double %v, %bits
  store double %total, ptr @ideal
  %r = uitofp i32 %before to double
  %s = uitofp i32 %after to double
  %ratio = fdiv double %r, %s
  %actual = call double @llvm.log2.f64(double %ratio)
  %old = load double, ptr @shrink
  %sum = fadd double %old, %actual
  store double %sum, ptr @shrink
  br label %done
done:
  ret void
}

define internal i1 @report(i64 %bytes, i1 %key) {
  %active = load i1, ptr @enabled
  br i1 %active, label %write, label %skip
write:
  %i = load i64, ptr @serial
  %next = add i64 %i, 1
  store i64 %next, ptr @serial
  %k = zext i1 %key to i32
  %model = load double, ptr @ideal
  %real = load double, ptr @shrink
  %wire = shl i64 %bytes, 3
  %n = load i64, ptr @opportunities
  %est = load double, ptr @expected
  %obs = load i64, ptr @escapes
  %r = call i32 (i32, ptr, ...) @dprintf(i32 1, ptr @.cost, i64 %i, i32 %k, double %model, double %real, i64 %wire, i64 %n, double %est, i64 %obs)
  store i64 0, ptr @opportunities
  store double 0.0, ptr @expected
  store i64 0, ptr @escapes
  store double 0.0, ptr @ideal
  store double 0.0, ptr @shrink
  %ok = icmp sgt i32 %r, 0
  ret i1 %ok
skip:
  ret i1 true
}

@opportunities = internal global i64 0
@expected = internal global double 0.0
@escapes = internal global i64 0
declare double @escape_mass(i32, i32)
define void @forecast_escape(i32 %zero, i32 %stop) {
  %active = load i1, ptr @enabled
  br i1 %active, label %run, label %done
run:
  %n = load i64, ptr @opportunities
  %next = add i64 %n, 1
  store i64 %next, ptr @opportunities
  %e = call double @escape_mass(i32 %zero, i32 %stop)
  %old = load double, ptr @expected
  %sum = fadd double %old, %e
  store double %sum, ptr @expected
  br label %done
done:
  ret void
}
define void @observed_escape() {
  %n = load i64, ptr @escapes
  %next = add i64 %n, 1
  store i64 %next, ptr @escapes
  ret void
}
