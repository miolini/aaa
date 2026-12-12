; Compare every source instant and require genuine intermediate output.
; The 303 frame gallery clip has one terminal hold at double cadence.
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @memcmp(ptr, ptr, i64)
declare i32 @fgetc(ptr)
declare i32 @fclose(ptr)
@mode = private constant [3 x i8] c"rb\00"
@anchor = internal global [3110400 x i8] zeroinitializer
@sample = internal global [3110400 x i8] zeroinitializer
@middle = internal global [3110400 x i8] zeroinitializer

define i32 @main(i32 %argc, ptr %argv) {
entry:
  %args = icmp eq i32 %argc, 3
  br i1 %args, label %open, label %fail
open:
  %p = getelementptr ptr, ptr %argv, i64 1
  %q = getelementptr ptr, ptr %argv, i64 2
  %a = load ptr, ptr %p
  %b = load ptr, ptr %q
  %src = call ptr @fopen(ptr %a, ptr @mode)
  %dst = call ptr @fopen(ptr %b, ptr @mode)
  %x = icmp ne ptr %src, null
  %y = icmp ne ptr %dst, null
  %ok = and i1 %x, %y
  br i1 %ok, label %loop, label %fail
loop:
  %i = phi i64 [ 0, %open ], [ %n, %check ]
  %changes = phi i64 [ 0, %open ], [ %updated, %check ]
  %na = call i64 @fread(ptr @anchor, i64 3110400, i64 1, ptr %src)
  %nb = call i64 @fread(ptr @sample, i64 3110400, i64 1, ptr %dst)
  %nc = call i64 @fread(ptr @middle, i64 3110400, i64 1, ptr %dst)
  %ab = and i64 %na, %nb
  %abc = and i64 %ab, %nc
  %read = icmp eq i64 %abc, 1
  %cmp = call i32 @memcmp(ptr @anchor, ptr @sample, i64 3110400)
  %equal = icmp eq i32 %cmp, 0
  %valid = and i1 %read, %equal
  br i1 %valid, label %check, label %fail
check:
  %diff = call i32 @memcmp(ptr @anchor, ptr @middle, i64 3110400)
  %different = icmp ne i32 %diff, 0
  %inc = zext i1 %different to i64
  %updated = add i64 %changes, %inc
  %n = add i64 %i, 1
  %last = icmp eq i64 %n, 303
  br i1 %last, label %end, label %loop
end:
  %sa = call i32 @fgetc(ptr %src)
  %sb = call i32 @fgetc(ptr %dst)
  %ca = call i32 @fclose(ptr %src)
  %cb = call i32 @fclose(ptr %dst)
  %ea = icmp eq i32 %sa, -1
  %eb = icmp eq i32 %sb, -1
  %finished = and i1 %ea, %eb
  %hold = icmp eq i32 %diff, 0
  %motion = icmp ugt i64 %updated, 0
  %temporal = and i1 %motion, %hold
  %pass = and i1 %finished, %temporal
  %code = select i1 %pass, i32 0, i32 1
  ret i32 %code
fail:
  ret i32 1
}
