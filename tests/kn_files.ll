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
