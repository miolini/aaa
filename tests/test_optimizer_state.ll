; Independent byte oracle for both directions of the optimizer transfer.
declare i64 @aaa_optimizer_state(ptr, i1, ptr, ptr, ptr, i64)
declare ptr @tmpfile()
declare i64 @fread(ptr, i64, i64, ptr)
declare i64 @fwrite(ptr, i64, i64, ptr)
declare void @rewind(ptr)
declare i32 @fclose(ptr)
declare i32 @memcmp(ptr, ptr, i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
define i32 @main() {
entry:
  %in = alloca [12288 x i32], align 16
  %out = alloca [12288 x i32], align 16
  %f = call ptr @tmpfile()
  %g = call ptr @tmpfile()
  %fok = icmp ne ptr %f, null
  %gok = icmp ne ptr %g, null
  %open = and i1 %fok, %gok
  br i1 %open, label %init, label %bad
init:
  %i = phi i64 [0, %entry], [%next, %init]
  %p = getelementptr i32, ptr %in, i64 %i
  %k = trunc i64 %i to i32
  %x = add i32 %k, 1056964608
  store i32 %x, ptr %p
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, 12288
  br i1 %done, label %save, label %init
save:
  %m = getelementptr i32, ptr %in, i64 4096
  %v = getelementptr i32, ptr %in, i64 8192
  %mo = getelementptr i32, ptr %out, i64 4096
  %vo = getelementptr i32, ptr %out, i64 8192
  %a = call i64 @aaa_optimizer_state(ptr %f, i1 true, ptr %in, ptr %m, ptr %v, i64 99)
  call void @rewind(ptr %f)
  %n = call i64 @fread(ptr %out, i64 1, i64 49152, ptr %f)
  %eq = call i32 @memcmp(ptr %in, ptr %out, i64 49152)
  %good = icmp eq i32 %eq, 0
  %full = icmp eq i64 %n, 49152
  %write = and i1 %good, %full
  call void @llvm.memset.p0.i64(ptr %out, i8 0, i64 49152, i1 false)
  call void @rewind(ptr %f)
  %b = call i64 @aaa_optimizer_state(ptr %f, i1 false, ptr %out, ptr %mo, ptr %vo, i64 99)
  %diff = call i32 @memcmp(ptr %in, ptr %out, i64 49152)
  %read = icmp eq i32 %diff, 0
  %same = icmp eq i64 %a, %b
  %nonzero = icmp ne i64 %a, 0
  %hash = and i1 %same, %nonzero
  %both = and i1 %write, %read
  %pass = and i1 %both, %hash
  %short = call i64 @fwrite(ptr %in, i64 1, i64 49151, ptr %g)
  %incomplete = icmp eq i64 %short, 49151
  call void @rewind(ptr %g)
  %c = call i64 @aaa_optimizer_state(ptr %g, i1 false, ptr %out, ptr %mo, ptr %vo, i64 99)
  %rejected = icmp eq i64 %c, 0
  %neg = and i1 %incomplete, %rejected
  %ok = and i1 %pass, %neg
  %fc = call i32 @fclose(ptr %f)
  %gc = call i32 @fclose(ptr %g)
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
bad:
  ret i32 1
}
