; Snapshot format: count followed by strictly increasing nonnegative client IDs.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare ptr @malloc(i64)
declare void @free(ptr)
@read = private constant [5 x i8] c"%lld\00"
@out = private constant [32 x i8] c"%lld %lld %lld %lld %lld %.12g\0A\00"
define i32 @main() {
entry:
  %slot = alloca i64
  br label %head
head:
  %old = phi ptr [null,%entry],[%buf,%ok]
  %size = phi i64 [0,%entry],[%n,%ok]
  %epoch = phi i64 [0,%entry],[%generation,%ok]
  %empty = phi i32 [1,%entry],[0,%ok]
  %r = call i32 (ptr,...) @scanf(ptr @read,ptr %slot)
  switch i32 %r,label %bad [i32 -1,label %eof i32 1,label %check]
check:
  %n = load i64,ptr %slot
  %valid = icmp ult i64 %n,1152921504606846976
  br i1 %valid,label %alloc,label %bad
alloc:
  %bytes = shl i64 %n,3
  %padded = add i64 %bytes,8
  %buf = call ptr @malloc(i64 %padded)
  %oom = icmp eq ptr %buf,null
  br i1 %oom,label %bad,label %loop
loop:
  %i = phi i64 [0,%alloc],[%next,%advance]
  %j = phi i64 [0,%alloc],[%after,%advance]
  %common = phi i64 [0,%alloc],[%matches,%advance]
  %prev = phi i64 [-1,%alloc],[%id,%advance]
  %last = icmp eq i64 %i,%n
  br i1 %last,label %stats,label %get
get:
  %input = call i32 (ptr,...) @scanf(ptr @read,ptr %slot)
  %id = load i64,ptr %slot
  %present = icmp eq i32 %input,1
  %ordered = icmp sgt i64 %id,%prev
  %good = and i1 %present,%ordered
  br i1 %good,label %search,label %fail
search:
  %index = phi i64 [%j,%get],[%inc,%compare]
  %exhausted = icmp eq i64 %index,%size
  br i1 %exhausted,label %advance,label %compare
compare:
  %src = getelementptr i64,ptr %old,i64 %index
  %key = load i64,ptr %src
  %inc = add i64 %index,1
  %lt = icmp slt i64 %key,%id
  %same = icmp eq i64 %key,%id
  %cursor = select i1 %same,i64 %inc,i64 %index
  %hit = zext i1 %same to i64
  %count = add i64 %common,%hit
  br i1 %lt,label %search,label %advance
advance:
  %after = phi i64 [%index,%search],[%cursor,%compare]
  %matches = phi i64 [%common,%search],[%count,%compare]
  %dst = getelementptr i64,ptr %buf,i64 %i
  store i64 %id,ptr %dst
  %next = add i64 %i,1
  br label %loop
stats:
  %joined = sub i64 %n,%common
  %left = sub i64 %size,%common
  %diff = add i64 %joined,%left
  %any = icmp ne i64 %diff,0
  %change = zext i1 %any to i64
  %generation = add i64 %epoch,%change
  %union = add i64 %n,%left
  %nonzero = icmp ne i64 %union,0
  %safe = select i1 %nonzero,i64 %union,i64 1
  %num = uitofp i64 %diff to double
  %den = uitofp i64 %safe to double
  %churn = fdiv double %num,%den
  %w = call i32 (ptr,...) @printf(ptr @out,i64 %generation,i64 %n,i64 %joined,i64 %left,i64 %common,double %churn)
  %sent = icmp sgt i32 %w,0
  br i1 %sent,label %ok,label %fail
ok:
  call void @free(ptr %old)
  br label %head
eof:
  call void @free(ptr %old)
  ret i32 %empty
fail:
  call void @free(ptr %buf)
  br label %bad
bad:
  call void @free(ptr %old)
  ret i32 1
}
