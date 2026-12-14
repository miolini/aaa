; Inspect bounded framing only. Reuse the exact KSE1 edge map and widths.
@sample = internal global [200307 x i8] zeroinitializer,align 16
@chain = private constant [4 x i8] c"KDS1"
@delta = private constant [4 x i8] c"KDP2"
@aa = private constant [4 x i8] c"AA12"
@offset_fmt = private constant [6 x i8] c"%lld\0A\00"

define i32 @main() {
entry:
  %in = load ptr,ptr @stdin
  %n = call i64 @fread(ptr @sample,i64 1,i64 200307,ptr %in)
  %e = call i32 @ferror(ptr %in)
  %clean = icmp eq i32 %e,0
  %atleast = icmp uge i64 %n,32
  %valid = and i1 %clean,%atleast
  br i1 %valid,label %identify,label %bad
identify:
  %a = call i32 @memcmp(ptr @sample,ptr @tag,i64 4)
  %sparse = icmp eq i32 %a,0
  br i1 %sparse,label %map,label %other
map:
  call void @llvm.memcpy.p0.p0.i64(ptr @prefix,ptr @sample,i64 19,i1 false)
  %last = load i8,ptr getelementptr(i8,ptr @prefix,i64 18)
  %canonical = icmp ult i8 %last,64
  br i1 %canonical,label %loop,label %bad
loop:
  %i = phi i32 [0,%map],[%next,%loop]
  %total = phi i64 [16435,%map],[%remaining,%loop]
  %on = call i1 @flag(i32 %i,i1 false)
  %width = call i32 @width(i32 %i)
  %w = zext i32 %width to i64
  %bytes = shl i64 %w,2
  %omit = select i1 %on,i64 0,i64 %bytes
  %remaining = sub i64 %total,%omit
  %next = add i32 %i,1
  %more = icmp ult i32 %next,118
  br i1 %more,label %loop,label %check
other:
  %b = call i32 @memcmp(ptr @sample,ptr @chain,i64 4)
  %refine = icmp eq i32 %b,0
  br i1 %refine,label %update,label %check
update:
  %len = load i32,ptr getelementptr(i8,ptr @sample,i64 4)
  %size = zext i32 %len to i64
  %lo = icmp uge i64 %size,139
  %hi = icmp ule i64 %size,200266
  %within = and i1 %lo,%hi
  %id = call i32 @memcmp(ptr getelementptr(i8,ptr @sample,i64 136),ptr @delta,i64 4)
  %supported = icmp eq i32 %id,0
  %ok = and i1 %within,%supported
  %start = add i64 %size,8
  %end = add i64 %start,32
  br i1 %ok,label %check,label %bad
check:
  %at = phi i64 [19,%loop],[0,%other],[%start,%update]
  %offset = phi i64 [%remaining,%loop],[16416,%other],[%end,%update]
  %present = icmp ugt i64 %n,%offset
  br i1 %present,label %version,label %bad
version:
  %p = getelementptr i8,ptr @sample,i64 %at
  %magic = call i32 @memcmp(ptr %p,ptr @aa,i64 4)
  %matched = icmp eq i32 %magic,0
  %rp = getelementptr i8,ptr %p,i64 4
  %revision = load i32,ptr %rp,align 1
  br i1 %matched,label %layout,label %bad
layout:
  switch i32 %revision,label %bad [
    i32 12,label %emit
    i32 1263538177,label %emit
    i32 1263538178,label %emit
    i32 1263538181,label %emit
    i32 1263538182,label %emit
    i32 1263538185,label %emit
    i32 1263538192,label %emit
    i32 1263538193,label %emit
  ]
emit:
  %rc = call i32 (ptr,...) @printf(ptr @offset_fmt,i64 %offset)
  %success = icmp sgt i32 %rc,0
  %result = select i1 %success,i32 0,i32 1
  ret i32 %result
bad:
  ret i32 1
}
