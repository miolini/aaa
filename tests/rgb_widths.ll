; Exact plane means at four native vector widths. Include the final
; signed center and division in the comparison, not just the byte sum.
declare float @mean8(ptr,i64)
declare float @mean16(ptr,i64)
declare float @mean32(ptr,i64)
declare float @mean64(ptr,i64)
declare i64 @clock()
declare ptr @fopen(ptr,ptr)
declare i64 @fread(ptr,i64,i64,ptr)
declare i32 @fclose(ptr)
declare i32 @ferror(ptr)
declare i32 @printf(ptr,...)
declare i64 @atol(ptr)
declare ptr @malloc(i64)
declare void @free(ptr)
@rb = internal constant [3 x i8] c"rb\00"
@fmt = internal constant [13 x i8] c"%ld %ld %ld\0A\00"

define internal float @scalar(ptr %p,i64 %n) noinline {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%j,%loop]
  %s = phi i64 [0,%entry],[%add,%loop]
  %q = getelementptr i8, ptr %p, i64 %i
  %x = load i8, ptr %q
  %u = zext i8 %x to i64
  %add = add i64 %s, %u
  %j = add i64 %i, 1
  %more = icmp ult i64 %j, %n
  br i1 %more, label %loop, label %done
done:
  %scale = mul i64 %n, 128
  %center = sub i64 %add, %scale
  %num = sitofp i64 %center to float
  %den = sitofp i64 %scale to float
  %out = fdiv float %num, %den
  ret float %out
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc, 4
  br i1 %ok, label %args, label %fail
args:
  %fp = getelementptr ptr, ptr %argv, i32 1
  %np = getelementptr ptr, ptr %argv, i32 2
  %cp = getelementptr ptr, ptr %argv, i32 3
  %file = load ptr, ptr %fp
  %size = load ptr, ptr %np
  %count = load ptr, ptr %cp
  %n = call i64 @atol(ptr %size)
  %planes = call i64 @atol(ptr %count)
  %offset = sub i64 %n, 1
  %valid = icmp ult i64 %offset, 8294400
  %nonempty = icmp sgt i64 %planes, 0
  %go = and i1 %nonempty, %valid
  br i1 %go, label %open, label %fail
open:
  %src = call ptr @fopen(ptr %file,ptr @rb)
  %exists = icmp ne ptr %src, null
  br i1 %exists, label %alloc, label %fail
alloc:
  %p = call ptr @malloc(i64 %n)
  %ready = icmp ne ptr %p, null
  br i1 %ready, label %loop, label %bad
loop:
  %i = phi i64 [0,%alloc],[%j,%advance]
  %old = phi i64 [0,%alloc],[%os,%advance]
  %new = phi i64 [0,%alloc],[%ns,%advance]
  %read = call i64 @fread(ptr %p,i64 1,i64 %n,ptr %src)
  %full = icmp eq i64 %read, %n
  br i1 %full, label %measure, label %bad
measure:
  %t0 = call i64 @clock()
  %base = call float @scalar(ptr %p,i64 %n)
  %t1 = call i64 @clock()
  %c = call float @mean32(ptr %p,i64 %n)
  %t2 = call i64 @clock()
  %a = call float @mean8(ptr %p,i64 %n)
  %b = call float @mean16(ptr %p,i64 %n)
  %d = call float @mean64(ptr %p,i64 %n)
  %ref = bitcast float %base to i32
  %x = bitcast float %a to i32
  %y = bitcast float %b to i32
  %z = bitcast float %c to i32
  %w = bitcast float %d to i32
  %xa = xor i32 %x, %ref
  %yb = xor i32 %y, %ref
  %zc = xor i32 %z, %ref
  %wd = xor i32 %w, %ref
  %ab = or i32 %xa, %yb
  %cd = or i32 %zc, %wd
  %err = or i32 %ab, %cd
  %same = icmp eq i32 %err, 0
  br i1 %same, label %advance, label %bad
advance:
  %ot = sub i64 %t1, %t0
  %nt = sub i64 %t2, %t1
  %os = add i64 %old, %ot
  %ns = add i64 %new, %nt
  %j = add i64 %i, 1
  %more = icmp ult i64 %j, %planes
  br i1 %more, label %loop, label %end
end:
  %extra = call i64 @fread(ptr %p,i64 1,i64 1,ptr %src)
  %eof = icmp eq i64 %extra, 0
  %io = call i32 @ferror(ptr %src)
  %clean = icmp eq i32 %io, 0
  %complete = and i1 %eof, %clean
  br i1 %complete, label %done, label %bad
done:
  call i32 (ptr,...) @printf(ptr @fmt, i64 %planes,i64 %os,i64 %ns)
  call void @free(ptr %p)
  %close = call i32 @fclose(ptr %src)
  ret i32 %close
bad:
  call void @free(ptr %p)
  call i32 @fclose(ptr %src)
  br label %fail
fail:
  ret i32 1
}
