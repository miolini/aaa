%Enc = type {ptr,i64,i64,i64,i32,i8,i64}
%Dec = type {ptr,i64,i64,i32,i32}
declare void @rc_enc_init(ptr,ptr,i64)
declare void @rc_dec_init(ptr,ptr,i64)
declare void @rc_enc_bit_neural(ptr,i32,i32)
declare i32 @rc_dec_bit_neural(ptr,i32)
declare i64 @rc_enc_finish(ptr)

; Follow a rare branch for a long run, then switch to the opposite branch.
; Check every intermediate width rather than just the final output.
define i1 @chain(i32 %p, i32 %side) {
  %buf = alloca [8192 x i8], align 8
  %trace = alloca [2048 x i32], align 8
  %enc = alloca %Enc, align 8
  %dec = alloca %Dec, align 8
  %ep = getelementptr %Enc, ptr %enc, i32 0, i32 4
  %dp = getelementptr %Dec, ptr %dec, i32 0, i32 3
  call void @rc_enc_init(ptr %enc, ptr %buf, i64 8192)
  br label %put
put:
  %i = phi i32 [0,%0],[%in,%more]
  %k = and i32 %i, 31
  %flip = icmp eq i32 %k, 31
  %flag = zext i1 %flip to i32
  %bit = xor i32 %flag, %side
  call void @rc_enc_bit_neural(ptr %enc, i32 %p, i32 %bit)
  %width = load i32, ptr %ep
  %valid = icmp uge i32 %width, 256
  br i1 %valid, label %more, label %bad
more:
  %a = getelementptr i32, ptr %trace, i32 %i
  store i32 %width, ptr %a
  %in = add i32 %i, 1
  %end = icmp eq i32 %in, 2048
  br i1 %end, label %flush, label %put
flush:
  %len = call i64 @rc_enc_finish(ptr %enc)
  call void @rc_dec_init(ptr %dec, ptr %buf, i64 %len)
  br label %read
read:
  %j = phi i32 [0,%flush],[%jn,%advance]
  %l = and i32 %j, 31
  %sw = icmp eq i32 %l, 31
  %f = zext i1 %sw to i32
  %expected = xor i32 %f, %side
  %got = call i32 @rc_dec_bit_neural(ptr %dec, i32 %p)
  %same = icmp eq i32 %expected, %got
  %b = getelementptr i32, ptr %trace, i32 %j
  %want = load i32, ptr %b
  %actual = load i32, ptr %dp
  %match = icmp eq i32 %want, %actual
  %ok = and i1 %same, %match
  br i1 %ok, label %advance, label %bad
advance:
  %jn = add i32 %j, 1
  %done = icmp eq i32 %jn, 2048
  br i1 %done, label %finish, label %read
finish:
  %posp = getelementptr %Dec, ptr %dec, i32 0, i32 1
  %pos = load i64, ptr %posp
  %exact = icmp eq i64 %pos, %len
  ret i1 %exact
bad:
  ret i1 false
}

define i32 @main() {
  br label %run
run:
  %p = phi i32 [1,%0],[%next,%advance]
  %inv = sub i32 4096, %p
  %a = call i1 @chain(i32 %p, i32 0)
  %b = call i1 @chain(i32 %inv, i32 1)
  %ok = and i1 %a, %b
  br i1 %ok, label %advance, label %fail
advance:
  %next = add i32 %p, 1
  %done = icmp eq i32 %next, 2049
  br i1 %done, label %success, label %run
success:
  ret i32 0
fail:
  ret i32 1
}
