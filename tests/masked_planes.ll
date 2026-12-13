; The next byte after each plane is unreadable. Exercise complete
; blocks and every mask length, including a one byte plane.
declare float @rgb_mean(ptr, i64)
declare i32 @getpagesize()
declare i32 @mprotect(ptr,i64,i32)
declare i32 @posix_memalign(ptr,i64,i64)
declare void @free(ptr)
define i32 @main() {
entry:
  %slot = alloca ptr
  %page = call i32 @getpagesize()
  %len = zext i32 %page to i64
  %total = mul i64 %len, 2
  %rc = call i32 @posix_memalign(ptr %slot,i64 %len,i64 %total)
  %ok = icmp eq i32 %rc, 0
  br i1 %ok, label %protect, label %bad
protect:
  %base = load ptr, ptr %slot
  %guard = getelementptr i8, ptr %base, i64 %len
  %change = call i32 @mprotect(ptr %guard,i64 %len,i32 0)
  %active = icmp eq i32 %change, 0
  br i1 %active, label %loop, label %release
loop:
  %n = phi i64 [1,%protect],[%next,%pass]
  %back = sub i64 0, %n
  %start = getelementptr i8, ptr %guard, i64 %back
  br label %fill
fill:
  %index = phi i64 [0,%loop],[%j,%fill]
  %acc = phi i64 [0,%loop],[%sum,%fill]
  %v = mul i64 %index, 197
  %shift = add i64 %v, 255
  %byte = trunc i64 %shift to i8
  %p = getelementptr i8, ptr %start, i64 %index
  store i8 %byte, ptr %p
  %u = zext i8 %byte to i64
  %sum = add i64 %acc, %u
  %j = add i64 %index, 1
  %again = icmp ult i64 %j, %n
  br i1 %again, label %fill, label %test
test:
  %size = mul i64 %n, 128
  %value = sub i64 %sum, %size
  %top = sitofp i64 %value to float
  %bottom = sitofp i64 %size to float
  %expected = fdiv float %top, %bottom
  %actual = call float @rgb_mean(ptr %start,i64 %n)
  %eq = fcmp oeq float %expected, %actual
  br i1 %eq, label %pass, label %finish
pass:
  %next = add i64 %n, 1
  %more = icmp ule i64 %next, 96
  br i1 %more, label %loop, label %finish
finish:
  %status = phi i32 [1,%test],[0,%pass]
  %unprotect = call i32 @mprotect(ptr %guard,i64 %len,i32 3)
  %result = or i32 %status, %unprotect
  br label %release
release:
  %exit = phi i32 [1,%protect],[%result,%finish]
  call void @free(ptr %base)
  ret i32 %exit
bad:
  ret i32 1
}
