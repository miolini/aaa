; Emit the exact little endian checksum of a test payload. This lets
; format tests reach the structural checks beyond payload integrity.
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @ferror(ptr)
declare i32 @fclose(ptr)
declare i32 @putchar(i32)
declare i32 @aaa_checksum32(ptr, i64)
@mode = private constant [3 x i8] c"rb\00"
@bytes = private global [16777216 x i8] zeroinitializer
define i32 @main(i32 %argc, ptr %argv) {
entry:
  %one = icmp eq i32 %argc, 2
  br i1 %one, label %open, label %fail
open:
  %p = getelementptr ptr, ptr %argv, i64 1
  %name = load ptr, ptr %p
  %f = call ptr @fopen(ptr %name, ptr @mode)
  %ok = icmp ne ptr %f, null
  br i1 %ok, label %read, label %fail
read:
  %n = call i64 @fread(ptr @bytes, i64 1, i64 16777216, ptr %f)
  %err = call i32 @ferror(ptr %f)
  %close = call i32 @fclose(ptr %f)
  %io = or i32 %err, %close
  %valid = icmp eq i32 %io, 0
  %v = sub i64 %n, 1
  %size = icmp ult i64 %v, 16777200
  %good = and i1 %valid, %size
  br i1 %good, label %hash, label %fail
hash:
  %digest = call i32 @aaa_checksum32(ptr @bytes, i64 %n)
  br label %loop
loop:
  %i = phi i32 [0, %hash], [%next, %check]
  %word = lshr i32 %digest, %i
  %byte = and i32 %word, 255
  %out = call i32 @putchar(i32 %byte)
  %same = icmp eq i32 %out, %byte
  br i1 %same, label %check, label %fail
check:
  %next = add i32 %i, 8
  %done = icmp eq i32 %next, 32
  br i1 %done, label %pass, label %loop
pass:
  ret i32 0
fail:
  ret i32 1
}
