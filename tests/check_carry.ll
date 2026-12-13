; Exercise the real private shift routine with controlled pending digits.
; Set the most significant byte to FF repeatedly, then resolve either
; below the carry threshold or across it. Check every cached byte.
%RangeEnc = type { ptr, i64, i64, i64, i32, i8, i64 }
declare void @rc_enc_init(ptr, ptr, i64)
declare void @rc_enc_shift_low(ptr)
@buf = private global [65538 x i8] zeroinitializer

define private i1 @chain(i64 %length, i64 %cap, i1 %carry) {
entry:
  %r = alloca %RangeEnc, align 8
  call void @rc_enc_init(ptr %r, ptr @buf, i64 %cap)
  %pos = getelementptr %RangeEnc, ptr %r, i32 0, i32 1
  %low = getelementptr %RangeEnc, ptr %r, i32 0, i32 3
  %head = getelementptr %RangeEnc, ptr %r, i32 0, i32 5
  %size = getelementptr %RangeEnc, ptr %r, i32 0, i32 6
  %guard = getelementptr i8, ptr @buf, i64 %cap
  store i8 73, ptr %guard
  store i8 -2, ptr %head
  ; Inject an extreme pending count directly for bounded work checks.
  %direct = icmp ugt i64 %length, 65536
  br i1 %direct, label %seed, label %defer
seed:
  store i64 %length, ptr %size
  br label %pending
defer:
  %i = phi i64 [1, %entry], [%next, %more]
  %ready = icmp eq i64 %i, %length
  br i1 %ready, label %pending, label %more
more:
  store i64 4278190080, ptr %low
  call void @rc_enc_shift_low(ptr %r)
  %next = add i64 %i, 1
  br label %defer
pending:
  %queued = load i64, ptr %size
  %written = load i64, ptr %pos
  %a = icmp eq i64 %queued, %length
  %b = icmp eq i64 %written, 0
  %ok = and i1 %a, %b
  br i1 %ok, label %resolve, label %bad
resolve:
  %new = select i1 %carry, i64 4294967296, i64 4278190079
  store i64 %new, ptr %low
  call void @rc_enc_shift_low(ptr %r)
  %count = load i64, ptr %pos
  %remaining = load i64, ptr %size
  %digit = load i8, ptr %head
  %sentinel = load i8, ptr %guard
  %low2 = load i64, ptr %low
  %top = select i1 %carry, i8 0, i8 -2
  %bottom = select i1 %carry, i64 0, i64 4294967040
  %c = icmp eq i8 %digit, %top
  %d = icmp eq i64 %remaining, 1
  %e = icmp eq i8 %sentinel, 73
  %f = icmp eq i64 %count, %cap
  %g = icmp eq i64 %low2, %bottom
  %cd = and i1 %c, %d
  %ef = and i1 %e, %f
  %cdg = and i1 %cd, %g
  %valid = and i1 %cdg, %ef
  br i1 %valid, label %scan, label %bad
scan:
  %j = phi i64 [0, %resolve], [%inc, %check]
  %done = icmp eq i64 %j, %cap
  br i1 %done, label %good, label %check
check:
  %first = icmp eq i64 %j, 0
  %lead = select i1 %carry, i8 -1, i8 -2
  %rest = select i1 %carry, i8 0, i8 -1
  %expected = select i1 %first, i8 %lead, i8 %rest
  %p = getelementptr i8, ptr @buf, i64 %j
  %actual = load i8, ptr %p
  %equal = icmp eq i8 %actual, %expected
  %inc = add i64 %j, 1
  br i1 %equal, label %scan, label %bad
good:
  ret i1 true
bad:
  ret i1 false
}

define i32 @main() {
entry:
  br label %loop
loop:
  %n = phi i64 [1, %entry], [%next, %pass]
  %short = sub i64 %n, 1
  %a = call i1 @chain(i64 %n, i64 %n, i1 false)
  %b = call i1 @chain(i64 %n, i64 %n, i1 true)
  %c = call i1 @chain(i64 %n, i64 %short, i1 false)
  %d = call i1 @chain(i64 %n, i64 %short, i1 true)
  %ab = and i1 %a, %b
  %cd = and i1 %c, %d
  %ok = and i1 %ab, %cd
  br i1 %ok, label %pass, label %bad
pass:
  %next = shl i64 %n, 1
  %done = icmp eq i64 %n, 65536
  br i1 %done, label %exit, label %loop
exit:
  %long = call i1 @chain(i64 1152921504606846976, i64 3, i1 true)
  %full = call i1 @chain(i64 1152921504606846976, i64 0, i1 false)
  %bounded = and i1 %long, %full
  br i1 %bounded, label %success, label %bad
success:
  ret i32 0
bad:
  ret i32 1
}
