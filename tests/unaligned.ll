; Exercise the real byte aligned prefix reader on both sides of every
; cache line boundary. Byte guards also protect partial input paths.
declare i32 @fseek(ptr, i64, i32)
declare i32 @memcmp(ptr, ptr, i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
define i32 @main(i32 %argc, ptr %argv) {
entry:
  %valid = icmp eq i32 %argc, 3
  br i1 %valid, label %args, label %bad
args:
  %p = getelementptr ptr, ptr %argv, i64 1
  %q = getelementptr ptr, ptr %argv, i64 2
  %path = load ptr, ptr %p
  %arg = load ptr, ptr %q
  %n = call i64 @atol(ptr %arg)
  %bound = icmp ule i64 %n, 16416
  %fp = call ptr @fopen(ptr %path, ptr @rb)
  %opened = icmp ne ptr %fp, null
  %already = and i1 %opened, %bound
  br i1 %already, label %init, label %bad
init:
  %expected = alloca [16416 x i8], align 64
  %storage = alloca [16545 x i8], align 64
  %got = call i64 @fread(ptr %expected, i64 1, i64 16416, ptr %fp)
  %exact = icmp eq i64 %got, %n
  %whole = icmp eq i64 %n, 16416
  br i1 %exact, label %test, label %fail
test:
  %i = phi i64 [0,%init],[%next,%advance]
  %seek = call i32 @fseek(ptr %fp, i64 0, i32 0)
  %pos = add i64 %i, 64
  %buf = getelementptr i8, ptr %storage, i64 %pos
  %prev = getelementptr i8, ptr %buf, i64 -1
  %tail = getelementptr i8, ptr %buf, i64 %n
  call void @llvm.memset.p0.i64(ptr %storage, i8 91, i64 16545, i1 false)
  %status = call i1 @read_model_prefix(ptr %fp, ptr %buf)
  %l = load i8, ptr %prev
  %r = load i8, ptr %tail
  %left = icmp eq i8 %l, 91
  %right = icmp eq i8 %r, 91
  %match = call i32 @memcmp(ptr %buf, ptr %expected, i64 %n)
  %same = or i32 %match, %seek
  %bytes = icmp eq i32 %same, 0
  %result = icmp eq i1 %status, %whole
  %guards = and i1 %left, %right
  %data = and i1 %bytes, %result
  %ok = and i1 %guards, %data
  br i1 %ok, label %advance, label %fail
advance:
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, 64
  br i1 %more, label %test, label %done
done:
  %closed = call i32 @fclose(ptr %fp)
  ret i32 %closed
fail:
  call i32 @fclose(ptr %fp)
  br label %bad
bad:
  ret i32 1
}
declare i64 @atol(ptr)
