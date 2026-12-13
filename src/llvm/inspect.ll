; Inspect the encoded model, without instantiating a decoder or reading
; the current training checkpoint. AA12 stores no training revision ID.
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @fclose(ptr)
declare i32 @printf(ptr, ...)
declare i32 @aaa_checksum32(ptr, i64)
@rb = private constant [3 x i8] c"rb\00"
@kan = private constant [8 x i8] c"enabled\00"
@base = private constant [9 x i8] c"disabled\00"
@.model = private constant [86 x i8] c"AA12 revision %u, embedded model 4096 f32, RGB spline marker %s, model checksum %08x\0A\00"

define i32 @aaa_inspect(ptr %path) {
entry:
  %buf = alloca [16416 x i8], align 16
  %file = call ptr @fopen(ptr %path, ptr @rb)
  %ok = icmp ne ptr %file, null
  br i1 %ok, label %read, label %fail
read:
  %n = call i64 @fread(ptr %buf, i64 1, i64 16416, ptr %file)
  %full = icmp eq i64 %n, 16416
  br i1 %full, label %check, label %reject
check:
  %magic = load i32, ptr %buf
  %vp = getelementptr i32, ptr %buf, i64 1
  %version = load i32, ptr %vp
  %family = icmp eq i32 %magic, 842088769
  %current = icmp eq i32 %version, 12
  %valid = and i1 %family, %current
  br i1 %valid, label %model, label %reject
model:
  %weights = getelementptr i8, ptr %buf, i64 32
  %tagp = getelementptr float, ptr %weights, i64 3455
  %tag = load float, ptr %tagp
  %enabled = fcmp oeq float %tag, -1234.5
  %name = select i1 %enabled, ptr @kan, ptr @base
  %hash = call i32 @aaa_checksum32(ptr %weights, i64 16384)
  %printed = call i32 (ptr, ...) @printf(ptr @.model, i32 %version, ptr %name, i32 %hash)
  %closed = call i32 @fclose(ptr %file)
  %error = icmp slt i32 %printed, 0
  %close_error = icmp ne i32 %closed, 0
  %bad = or i1 %error, %close_error
  %result = zext i1 %bad to i32
  ret i32 %result
reject:
  call i32 @fclose(ptr %file)
  br label %fail
fail:
  ret i32 1
}
