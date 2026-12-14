; At each five knot edge, transpose two complete bit patterns:
; the checkpoint row and the previous restored row. This is an
; involution even when a literal equals the checkpoint exactly.
@data = private global [32769 x i8] zeroinitializer,align 16
@stdin = external global ptr
@stdout = external global ptr
@pack = private constant [5 x i8] c"pack\00"
@unpack = private constant [7 x i8] c"unpack\00"
declare i32 @strcmp(ptr,ptr)
declare i64 @fread(ptr,i64,i64,ptr)
declare i64 @fwrite(ptr,i64,i64,ptr)
declare i32 @feof(ptr)
declare i32 @ferror(ptr)
declare i32 @fflush(ptr)
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,2
  br i1 %ok,label %options,label %bad
options:
  %p = getelementptr ptr,ptr %argv,i64 1
  %arg = load ptr,ptr %p
  %a = call i32 @strcmp(ptr %arg,ptr @pack)
  %b = call i32 @strcmp(ptr %arg,ptr @unpack)
  %enc = icmp eq i32 %a,0
  %dec = icmp eq i32 %b,0
  %valid = or i1 %enc,%dec
  br i1 %valid,label %read,label %bad
read:
  %in = load ptr,ptr @stdin
  %f = call i64 @fread(ptr @data,i64 1,i64 32769,ptr %in)
  %exact = icmp eq i64 %f,32768
  %e = call i32 @feof(ptr %in)
  %err = call i32 @ferror(ptr %in)
  %eof = icmp ne i32 %e,0
  %clean = icmp eq i32 %err,0
  %end = and i1 %clean,%eof
  %ready = and i1 %end,%exact
  %model = getelementptr i8,ptr @data,i64 16384
  br i1 %ready,label %loop,label %bad
loop:
  %i = phi i64 [14400,%read],[%next,%loop]
  %prior = phi i160 [0,%read],[%row,%loop]
  %src = getelementptr i8,ptr @data,i64 %i
  %dst = getelementptr i8,ptr %model,i64 %i
  %base = load i160,ptr %src,align 4
  %value = load i160,ptr %dst,align 4
  %same = icmp eq i160 %value,%prior
  %alias = icmp eq i160 %value,%base
  %literal = select i1 %alias,i160 %prior,i160 %value
  %result = select i1 %same,i160 %base,i160 %literal
  store i160 %result,ptr %dst,align 4
  %row = select i1 %enc,i160 %value,i160 %result
  %next = add i64 %i,20
  %more = icmp ult i64 %next,15360
  br i1 %more,label %loop,label %write
write:
  %out = load ptr,ptr @stdout
  %n = call i64 @fwrite(ptr %model,i64 1,i64 16384,ptr %out)
  %flush = call i32 @fflush(ptr %out)
  %full = icmp eq i64 %n,16384
  %sent = icmp eq i32 %flush,0
  %success = and i1 %full,%sent
  %rc = select i1 %success,i32 0,i32 1
  ret i32 %rc
bad:
  ret i32 1
}
