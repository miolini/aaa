; Native model publication. The build binds the 64 bit stat entry point
; and device width. inode is at byte 8 on Linux and Darwin inode64.
declare i32 @stat(ptr,ptr)
declare i32 @fstat(i32,ptr)
declare ptr @__errno_location()
define internal void @model_distinct(ptr %path,ptr %input) {
entry:
  %dst = alloca [512 x i8],align 16
  %src = alloca [512 x i8],align 16
  %a = call i32 @stat(ptr %path,ptr %dst)
  %ok = icmp eq i32 %a,0
  br i1 %ok,label %inspect,label %absent
absent:
  %ep = call ptr @__errno_location()
  %e = load i32,ptr %ep
  %enoent = icmp eq i32 %e,2
  br i1 %enoent,label %pass,label %reject
inspect:
  %pipe = icmp eq ptr %input,null
  br i1 %pipe,label %stream,label %file
stream:
  %f = call i32 @fstat(i32 0,ptr %src)
  br label %check
file:
  %s = call i32 @stat(ptr %input,ptr %src)
  br label %check
check:
  %rc = phi i32 [%f,%stream],[%s,%file]
  %readable = icmp eq i32 %rc,0
  br i1 %readable,label %compare,label %reject
compare:
  %x = load i64,ptr %src
  %y = load i64,ptr %dst
  %diff = xor i64 %x,%y
  %dev = and i64 %diff,-1
  %p = getelementptr i8,ptr %src,i64 8
  %q = getelementptr i8,ptr %dst,i64 8
  %i = load i64,ptr %p
  %j = load i64,ptr %q
  %ino = xor i64 %i,%j
  %any = or i64 %dev,%ino
  %different = icmp ne i64 %any,0
  br i1 %different,label %pass,label %reject
reject:
  call void @exit(i32 24)
  unreachable
pass:
  ret void
}

; One export per process. Never truncate the last committed model.
@stageName = internal global [4096 x i8] zeroinitializer
@stageSuffix = private constant [12 x i8] c".tmp.XXXXXX\00"
declare i64 @strlen(ptr)
declare i32 @lstat(ptr,ptr)
declare i32 @mkstemp(ptr)
declare ptr @fdopen(i32,ptr)
declare i32 @close(i32)
declare i32 @unlink(ptr)
declare i32 @rename(ptr,ptr)
declare i32 @fflush(ptr)
define internal void @discard_stage() noreturn {
  %removed = call i32 @unlink(ptr @stageName)
  call void @model_error(ptr @phase5,i32 %removed)
  call void @exit(i32 25)
  unreachable
}
define internal ptr @begin_stage(ptr %name) {
entry:
  %statbuf = alloca [512 x i8],align 16
  %rc = call i32 @lstat(ptr %name,ptr %statbuf)
  %exists = icmp eq i32 %rc,0
  br i1 %exists,label %type,label %missing
missing:
  %ep = call ptr @__errno_location()
  %e = load i32,ptr %ep
  %absent = icmp eq i32 %e,2
  br i1 %absent,label %build,label %bad
type:
  %mp = getelementptr i8,ptr %statbuf,i64 24
  %mode = load i16,ptr %mp
  %kind = and i16 %mode,-4096
  %regular = icmp eq i16 %kind,-32768
  br i1 %regular,label %build,label %bad
build:
  %n = call i64 @strlen(ptr %name)
  %fits = icmp ule i64 %n,4084
  br i1 %fits,label %create,label %bad
create:
  call void @llvm.memcpy.p0.p0.i64(ptr @stageName,ptr %name,i64 %n,i1 false)
  %tail = getelementptr i8,ptr @stageName,i64 %n
  call void @llvm.memcpy.p0.p0.i64(ptr %tail,ptr @stageSuffix,i64 12,i1 false)
  %fd = call i32 @mkstemp(ptr @stageName)
  %ok = icmp sge i32 %fd,0
  br i1 %ok,label %wrap,label %bad
wrap:
  %stream = call ptr @fdopen(i32 %fd,ptr @writeBin)
  %valid = icmp ne ptr %stream,null
  br i1 %valid,label %done,label %cleanup
cleanup:
  %ignored = call i32 @close(i32 %fd)
  call void @discard_stage()
  unreachable
bad:
  call void @exit(i32 25)
  unreachable
done:
  ret ptr %stream
}
define internal void @stage_data(ptr %stream,ptr %buf,i64 %n) {
  %sent = call i64 @fwrite(ptr %buf,i64 1,i64 %n,ptr %stream)
  %ok = icmp eq i64 %sent,%n
  br i1 %ok,label %done,label %bad
bad:
  call void @perror(ptr @phase0)
  %ignored = call i32 @fclose(ptr %stream)
  call void @discard_stage()
  unreachable
done:
  ret void
}
define internal void @publish_stage(ptr %stream,ptr %name) {
  %flush = call i32 @fflush(ptr %stream)
  call void @model_error(ptr @phase1,i32 %flush)
  %error = call i32 @ferror(ptr %stream)
  %flushed = icmp eq i32 %flush,0
  %sticky = select i1 %flushed,i32 %error,i32 0
  %warn = icmp ne i32 %sticky,0
  br i1 %warn,label %diagnose,label %finish
diagnose:
  %sent = call i64 @write(i32 2,ptr @stickyText,i64 19)
  br label %finish
finish:
  %closed = call i32 @fclose(ptr %stream)
  call void @model_error(ptr @phase3,i32 %closed)
  %a = or i32 %flush,%error
  %b = or i32 %a,%closed
  %ok = icmp eq i32 %b,0
  br i1 %ok,label %publish,label %bad
publish:
  %rc = call i32 @rename(ptr @stageName,ptr %name)
  call void @model_error(ptr @phase4,i32 %rc)
  %renamed = icmp eq i32 %rc,0
  br i1 %renamed,label %done,label %bad
bad:
  call void @discard_stage()
  unreachable
done:
  ret void
}

@phase0 = private constant [12 x i8] c"model write\00"
@phase1 = private constant [12 x i8] c"model flush\00"
@phase3 = private constant [12 x i8] c"model close\00"
@phase4 = private constant [13 x i8] c"model rename\00"
@phase5 = private constant [14 x i8] c"model cleanup\00"
declare void @perror(ptr)
declare i64 @write(i32,ptr,i64)
@stickyText = private constant [19 x i8] c"model stream error\0A"
define internal void @model_error(ptr %phase,i32 %status) {
  %ok = icmp eq i32 %status,0
  br i1 %ok,label %done,label %warn
warn:
  call void @perror(ptr %phase)
  br label %done
done:
  ret void
}
