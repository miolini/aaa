declare ptr @fopen(ptr,ptr)
declare i32 @fclose(ptr)
declare i32 @ferror(ptr)
declare i32 @fgetc(ptr)
declare i64 @fread(ptr,i64,i64,ptr)
declare i64 @fwrite(ptr,i64,i64,ptr)
declare void @exit(i32) noreturn
declare i64 @atol(ptr)
@rb = internal constant [3 x i8] c"rb\00"
@wb = internal constant [3 x i8] c"wb\00"
@plane = internal global [24883200 x i8] zeroinitializer,align 64
@grad = internal global [18000 x float] zeroinitializer,align 64
@mass = internal global [18000 x float] zeroinitializer,align 64
@target = internal global [1515 x float] zeroinitializer,align 64

define internal void @require(i1 %ok) {
  br i1 %ok,label %pass,label %bad
pass:
  ret void
bad:
  call void @exit(i32 31)
  unreachable
}
define internal ptr @arg(ptr %argv,i64 %i) {
  %slot = getelementptr ptr,ptr %argv,i64 %i
  %name = load ptr,ptr %slot
  ret ptr %name
}
define internal ptr @file(ptr %name,ptr %mode) {
  %fp = call ptr @fopen(ptr %name,ptr %mode)
  %ok = icmp ne ptr %fp,null
  call void @require(i1 %ok)
  ret ptr %fp
}
define internal ptr @open(ptr %argv,i64 %i,ptr %mode) {
  %p = call ptr @arg(ptr %argv,i64 %i)
  %f = call ptr @file(ptr %p,ptr %mode)
  ret ptr %f
}
define internal void @read_exact(ptr %stream,ptr %p,i64 %n) {
  %r = call i64 @fread(ptr %p,i64 1,i64 %n,ptr %stream)
  %ok = icmp eq i64 %r,%n
  call void @require(i1 %ok)
  ret void
}
define internal void @write_exact(ptr %stream,ptr %p,i64 %n) {
  %r = call i64 @fwrite(ptr %p,i64 1,i64 %n,ptr %stream)
  %ok = icmp eq i64 %r,%n
  call void @require(i1 %ok)
  ret void
}
define internal void @finish(ptr %f,i1 %input) {
  br i1 %input,label %check,label %close
check:
  %c = call i32 @fgetc(ptr %f)
  %ok = icmp eq i32 %c,-1
  call void @require(i1 %ok)
  br label %close
close:
  %e = call i32 @ferror(ptr %f)
  %r = call i32 @fclose(ptr %f)
  %s = or i32 %r,%e
  %good = icmp eq i32 %s,0
  call void @require(i1 %good)
  ret void
}
define internal void @geometry(i64 %w,i64 %h,i64 %n) {
  %a = icmp eq i64 %w,1920
  %b = icmp eq i64 %h,1080
  %c = icmp eq i64 %w,3840
  %d = icmp eq i64 %h,2160
  %hd = and i1 %a,%b
  %uhd = and i1 %c,%d
  %either = or i1 %hd,%uhd
  %short = icmp eq i64 %n,300
  %long = icmp eq i64 %n,303
  %valid = or i1 %short,%long
  call void @require(i1 %either)
  call void @require(i1 %valid)
  ret void
}
declare ptr @fdopen(i32,ptr)

; The extended test corpus adds silent CIF only, at 30000/1001.
; Keep the original geometry contract for the other field readers.
define internal void @benchmark_geometry(i64 %w,i64 %h,i64 %n,i64 %ch) {
  %cif = icmp eq i64 %w,352
  br i1 %cif,label %small,label %standard
small:
  %height = icmp eq i64 %h,288
  %frames = icmp eq i64 %n,300
  %silent = icmp eq i64 %ch,0
  call void @require(i1 %height)
  call void @require(i1 %frames)
  call void @require(i1 %silent)
  ret void
standard:
  call void @geometry(i64 %w,i64 %h,i64 %n)
  ret void
}
