; Read native RGB once. Reject wrong observations, partial planes, omitted
; frames and trailing data on either side. Limit memory to two 4K frames.
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @fgetc(ptr)
declare i32 @feof(ptr)
declare i32 @fclose(ptr)
declare i32 @memcmp(ptr,ptr,i64)
declare i64 @strtol(ptr,ptr,i32)
@mode = private constant [3 x i8] c"rb\00"
@a = internal global [24883200 x i8] zeroinitializer
@b = internal global [24883200 x i8] zeroinitializer

define i32 @main(i32 %argc, ptr %argv) {
  %args = icmp eq i32 %argc, 6
  br i1 %args, label %spec, label %fail
spec:
  %a1 = getelementptr ptr, ptr %argv, i64 1
  %a2 = getelementptr ptr, ptr %argv, i64 2
  %a3 = getelementptr ptr, ptr %argv, i64 3
  %a4 = getelementptr ptr, ptr %argv, i64 4
  %a5 = getelementptr ptr, ptr %argv, i64 5
  %p = load ptr, ptr %a1
  %q = load ptr, ptr %a2
  %nstr = load ptr, ptr %a3
  %size = load ptr, ptr %a4
  %every = load ptr, ptr %a5
  %n = call i64 @strtol(ptr %nstr,ptr null,i32 10)
  %bytes = call i64 @strtol(ptr %size,ptr null,i32 10)
  %stride = call i64 @strtol(ptr %every,ptr null,i32 10)
  %limited = sub i64 %bytes, 1
  %ok = icmp ult i64 %limited, 24883200
  %np = icmp sgt i64 %n, 0
  %sp = icmp sgt i64 %stride, 0
  %valid = and i1 %np, %sp
  %good = and i1 %valid, %ok
  br i1 %good, label %open, label %fail
open:
  %src = call ptr @fopen(ptr %p, ptr @mode)
  %sparse = call ptr @fopen(ptr %q, ptr @mode)
  %x = icmp ne ptr %src, null
  %y = icmp ne ptr %sparse, null
  %both = and i1 %x, %y
  br i1 %both, label %loop, label %fail
loop:
  %i = phi i64 [0,%open],[%next,%advance]
  %rn = call i64 @fread(ptr @a,i64 1,i64 %bytes,ptr %src)
  %full = icmp eq i64 %rn, %bytes
  br i1 %full, label %schedule, label %fail
schedule:
  %phase = urem i64 %i, %stride
  %due = icmp eq i64 %phase, 0
  br i1 %due, label %read, label %advance
read:
  %rs = call i64 @fread(ptr @b,i64 1,i64 %bytes,ptr %sparse)
  %whole = icmp eq i64 %rs, %bytes
  %diff = call i32 @memcmp(ptr @a,ptr @b,i64 %bytes)
  %same = icmp eq i32 %diff, 0
  %exact = and i1 %whole, %same
  br i1 %exact, label %advance, label %fail
advance:
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, %n
  br i1 %end, label %eof, label %loop
eof:
  %c1 = call i32 @fgetc(ptr %src)
  %c2 = call i32 @fgetc(ptr %sparse)
  %e1 = call i32 @feof(ptr %src)
  %e2 = call i32 @feof(ptr %sparse)
  %f1 = call i32 @fclose(ptr %src)
  %f2 = call i32 @fclose(ptr %sparse)
  %end1 = icmp ne i32 %e1, 0
  %end2 = icmp ne i32 %e2, 0
  %ended = and i1 %end1, %end2
  %err = or i32 %f1, %f2
  %rc = select i1 %ended, i32 %err, i32 1
  ret i32 %rc
fail:
  ret i32 1
}
