%RangeEnc = type { ptr, i64, i64, i64, i32, i8, i64 }
%RangeDec = type { ptr, i64, i64, i32, i32 }
declare void @rc_enc_init(ptr, ptr, i64)
declare void @rc_enc_bit_neural(ptr, i32, i32)
declare i64 @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare i32 @rc_dec_bit_neural(ptr, i32)

; Compare every prefix with its independently expected terminal cost.
; The cache always includes one pending leading byte.
define private i1 @prefix(i64 %n) {
entry:
  %buf = alloca [1032 x i8], align 16
  %r = alloca %RangeEnc, align 8
  %d = alloca %RangeDec, align 8
  call void @rc_enc_init(ptr %r, ptr %buf, i64 1031)
  br label %enc
enc:
  %i = phi i64 [0, %entry], [%inc, %put]
  %full = icmp eq i64 %i, %n
  br i1 %full, label %finish, label %put
put:
  %p = call i32 @prob(i64 %i)
  %v = call i32 @symbol(i64 %i)
  call void @rc_enc_bit_neural(ptr %r, i32 %p, i32 %v)
  %inc = add i64 %i, 1
  br label %enc
finish:
  %p1 = getelementptr %RangeEnc, ptr %r, i32 0, i32 1
  %p6 = getelementptr %RangeEnc, ptr %r, i32 0, i32 6
  %written = load i64, ptr %p1
  %cache = load i64, ptr %p6
  %before = add i64 %written, %cache
  %expected = add i64 %before, 4
  %sane = icmp ule i64 %expected, 1031
  br i1 %sane, label %flush, label %bad
flush:
  %guard = getelementptr i8, ptr %buf, i64 %expected
  store i8 93, ptr %guard
  %size = call i64 @rc_enc_finish(ptr %r)
  %check = load i8, ptr %guard
  %ok = icmp eq i8 %check, 93
  %correct = icmp eq i64 %size, %expected
  %valid = and i1 %ok, %correct
  br i1 %valid, label %init, label %bad
init:
  call void @rc_dec_init(ptr %d, ptr %buf, i64 %size)
  br label %decode
decode:
  %j = phi i64 [0, %init], [%next, %read]
  %done = icmp eq i64 %j, %n
  br i1 %done, label %last, label %read
read:
  %chance = call i32 @prob(i64 %j)
  %want = call i32 @symbol(i64 %j)
  %got = call i32 @rc_dec_bit_neural(ptr %d, i32 %chance)
  %same = icmp eq i32 %want, %got
  %next = add i64 %j, 1
  br i1 %same, label %decode, label %bad
last:
  %pp = getelementptr %RangeDec, ptr %d, i32 0, i32 1
  %readbytes = load i64, ptr %pp
  %exact = icmp eq i64 %readbytes, %size
  ret i1 %exact
bad:
  ret i1 false
}

define private i32 @prob(i64 %index) {
  %i = trunc i64 %index to i32
  %h = mul i32 %i, 1103515245
  %x = urem i32 %h, 4065
  %p = add i32 %x, 16
  ret i32 %p
}
define private i32 @symbol(i64 %index) {
  %i = trunc i64 %index to i32
  %x = mul i32 %i, 2654435761
  %top = lshr i32 %x, 31
  ret i32 %top
}
define i32 @main() {
entry:
  br label %run
run:
  %i = phi i64 [0, %entry], [%next, %pass]
  %ok = call i1 @prefix(i64 %i)
  br i1 %ok, label %pass, label %bad
pass:
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, 1025
  br i1 %done, label %exit, label %run
exit:
  ret i32 0
bad:
  ret i32 1
}
