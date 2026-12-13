declare void @rc_enc_init(ptr, ptr, i64)
declare i64 @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @reset_edges(ptr)
declare i32 @live_bit(ptr, i32, i32, i32)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
declare i32 @memcmp(ptr, ptr, i64)

; Exercise occupancy, initial continuation and subsequent continuations.
define internal i1 @segment(ptr %s, i1 %read, i32 %flip, i32 %first, i32 %last) {
  br label %loop
loop:
  %i = phi i32 [%first,%0],[%next,%advance]
  %d = urem i32 %i, 5
  %depth = sub i32 %d, 1
  %k = mul i32 %i, 1777
  %j = and i32 %k, 2047
  %p = add i32 %j, 1024
  %b = lshr i32 %k, 6
  %c = and i32 %b, 1
  %bit = xor i32 %c, %flip
  %arg = select i1 %read, i32 -1, i32 %bit
  %v = call i32 @live_bit(ptr %s, i32 %p, i32 %depth, i32 %arg)
  %match = icmp eq i32 %v, %bit
  br i1 %match, label %advance, label %bad
advance:
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, %last
  br i1 %done, label %ok, label %loop
ok:
  ret i1 true
bad:
  ret i1 false
}

define i32 @main() {
  %a = alloca [296 x i8], align 8
  %b = alloca [296 x i8], align 8
  %x = alloca [8192 x i8]
  %y = alloca [8192 x i8]
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 296, i1 false)
  call void @llvm.memset.p0.i64(ptr %b, i8 42, i64 296, i1 false)
  %guard = getelementptr i8, ptr %b, i64 292
  %ea = getelementptr i8, ptr %a, i64 64
  %eb = getelementptr i8, ptr %b, i64 64
  call void @rc_enc_init(ptr %a, ptr %x, i64 8192)
  call i1 @pass(ptr %a, i1 false, i32 0)
  %n = call i64 @rc_enc_finish(ptr %a)
  call void @rc_enc_init(ptr %b, ptr %y, i64 3)
  call i1 @pass(ptr %b, i1 false, i32 1)
  call i64 @rc_enc_finish(ptr %b)
  %different = call i32 @memcmp(ptr %ea, ptr %eb, i64 228)
  %changed = icmp ne i32 %different, 0
  call void @rc_enc_init(ptr %b, ptr %y, i64 8192)
  call i1 @pass(ptr %b, i1 false, i32 0)
  %m = call i64 @rc_enc_finish(ptr %b)
  %length = icmp eq i64 %m, %n
  %safe = icmp ule i64 %n, 8192
  %enough = icmp ugt i64 %n, 5
  %v = and i1 %safe, %enough
  %w = and i1 %length, %changed
  %ok = and i1 %v, %w
  br i1 %ok, label %verify, label %bad
verify:
  %bytes = call i32 @memcmp(ptr %x, ptr %y, i64 %n)
  %models = call i32 @memcmp(ptr %ea, ptr %eb, i64 228)
  %rp = getelementptr i8, ptr %a, i64 32
  %sp = getelementptr i8, ptr %b, i64 32
  %r = load i32, ptr %rp
  %s = load i32, ptr %sp
  %diff = xor i32 %r, %s
  %aa = or i32 %bytes, %models
  %bb = or i32 %aa, %diff
  %same = icmp eq i32 %bb, 0
  br i1 %same, label %read, label %bad
read:
  call void @rc_dec_init(ptr %b, ptr %y, i64 %m)
  %decoded = call i1 @pass(ptr %b, i1 true, i32 0)
  %dm = call i32 @memcmp(ptr %ea, ptr %eb, i64 228)
  %value = load i32, ptr %guard
  %intact = icmp eq i32 %value, 707406378
  %equal = icmp eq i32 %dm, 0
  %both = and i1 %intact, %equal
  %complete = and i1 %both, %decoded
  %partial = call i1 @rollback(ptr %a, ptr %x, i64 %n)
  %all = and i1 %complete, %partial
  %rc = select i1 %all, i32 0, i32 1
  ret i32 %rc
bad:
  ret i32 1
}

define internal i1 @pass(ptr %s, i1 %read, i32 %flip) {
  call void @reset_edges(ptr %s)
  %ok = call i1 @segment(ptr %s, i1 %read, i32 %flip, i32 0, i32 4096)
  ret i1 %ok
}

declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)

; Keep the committed prefix in place. A speculative suffix can flush
; pending carries. Restore the range state, cursor and all three KANs,
; then replay the real suffix and compare against the full encode.
define internal i1 @rollback(ptr %truth, ptr %encoded, i64 %size) {
entry:
  %buf = alloca [8192 x i8], align 8
  %state = alloca [296 x i8], align 8
  %snapshot = alloca [292 x i8], align 8
  call void @llvm.memset.p0.i64(ptr %state, i8 0, i64 296, i1 false)
  %ref = getelementptr i8, ptr %truth, i64 8
  %body = getelementptr i8, ptr %state, i64 8
  br label %probe
probe:
  %cut = phi i32 [1,%entry], [%next,%advance]
  call void @rc_enc_init(ptr %state, ptr %buf, i64 8192)
  call void @reset_edges(ptr %state)
  call i1 @segment(ptr %state, i1 false, i32 0, i32 0, i32 %cut)
  call void @llvm.memcpy.p0.p0.i64(ptr %snapshot, ptr %state, i64 292, i1 false)
  call i1 @segment(ptr %state, i1 false, i32 1, i32 %cut, i32 4096)
  call i64 @rc_enc_finish(ptr %state)
  call void @llvm.memcpy.p0.p0.i64(ptr %state, ptr %snapshot, i64 292, i1 false)
  call i1 @segment(ptr %state, i1 false, i32 0, i32 %cut, i32 4096)
  %length = call i64 @rc_enc_finish(ptr %state)
  %equal = icmp eq i64 %length, %size
  %bytes = call i32 @memcmp(ptr %encoded, ptr %buf, i64 %size)
  %models = call i32 @memcmp(ptr %body, ptr %ref, i64 284)
  %diff = or i32 %bytes, %models
  %same = icmp eq i32 %diff, 0
  %valid = and i1 %equal, %same
  br i1 %valid, label %advance, label %bad
advance:
  %next = add i32 %cut, 1
  %more = icmp ult i32 %next, 4096
  br i1 %more, label %probe, label %ok
ok:
  ret i1 true
bad:
  ret i1 false
}
