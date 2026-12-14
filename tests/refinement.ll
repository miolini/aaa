; KDS1 transport for a joint native stream. Carry the complete KDP2
; update followed by the unchanged AA12 preamble and packet bytes.
@prefix = private global [8 x i8] c"KDS1\00\00\00\00",align 8
@buf = private global [200267 x i8] zeroinitializer,align 16
@dense = private global [16385 x i8] zeroinitializer
@head = private global [32 x i8] zeroinitializer
@tag = private constant [4 x i8] c"KDS1"
@magic = private constant [4 x i8] c"AA12"
@prior = private constant [4 x i8] c"KDP2"
@pack = private constant [5 x i8] c"pack\00"
@unpack = private constant [7 x i8] c"unpack\00"
@extract = private constant [8 x i8] c"extract\00"
@rb = private constant [3 x i8] c"rb\00"
@stdin = external global ptr
@stdout = external global ptr
declare ptr @fopen(ptr,ptr)
declare i32 @fclose(ptr)
declare i64 @fread(ptr,i64,i64,ptr)
declare i64 @fwrite(ptr,i64,i64,ptr)
declare i32 @feof(ptr)
declare i32 @ferror(ptr)
declare i32 @fflush(ptr)
declare i32 @memcmp(ptr,ptr,i64)
declare i32 @strcmp(ptr,ptr)

define private i1 @put(ptr %buf,i64 %n) {
  %out = load ptr,ptr @stdout
  %w = call i64 @fwrite(ptr %buf,i64 1,i64 %n,ptr %out)
  %equal = icmp eq i64 %w,%n
  ret i1 %equal
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %in = load ptr,ptr @stdin
  %sizep = getelementptr i8,ptr @prefix,i64 4
  %two = icmp eq i32 %argc,2
  %three = icmp eq i32 %argc,3
  %args = or i1 %two,%three
  br i1 %args,label %mode,label %bad
mode:
  %np = getelementptr ptr,ptr %argv,i64 1
  %action = load ptr,ptr %np
  %a = call i32 @strcmp(ptr %action,ptr @pack)
  %b = call i32 @strcmp(ptr %action,ptr @unpack)
  %c = call i32 @strcmp(ptr %action,ptr @extract)
  %pack = icmp eq i32 %a,0
  %unpack = icmp eq i32 %b,0
  %extract = icmp eq i32 %c,0
  %file = or i1 %pack,%unpack
  %need = and i1 %file,%three
  %peek = and i1 %extract,%two
  br i1 %need,label %source,label %check
check:
  br i1 %peek,label %prefix,label %bad
source:
  %ap = getelementptr ptr,ptr %argv,i64 2
  %path = load ptr,ptr %ap
  %fp = call ptr @fopen(ptr %path,ptr @rb)
  %present = icmp ne ptr %fp,null
  br i1 %present,label %load,label %bad
load:
  %dst = select i1 %pack,ptr @buf,ptr @dense
  %cap = select i1 %pack,i64 200267,i64 16385
  %n = call i64 @fread(ptr %dst,i64 1,i64 %cap,ptr %fp)
  %err = call i32 @ferror(ptr %fp)
  %eof = call i32 @feof(ptr %fp)
  %closed = call i32 @fclose(ptr %fp)
  %failure = or i32 %err,%closed
  %good = icmp eq i32 %failure,0
  %complete = icmp ne i32 %eof,0
  %full = icmp eq i64 %n,16384
  %length = or i1 %pack,%full
  %clean = and i1 %good,%complete
  %ok = and i1 %clean,%length
  br i1 %ok,label %dispatch,label %bad
dispatch:
  br i1 %pack,label %create,label %prefix
create:
  %count = trunc i64 %n to i32
  store i32 %count,ptr %sizep
  br label %bounds
prefix:
  %read = call i64 @fread(ptr @prefix,i64 1,i64 8,ptr %in)
  %cmp = call i32 @memcmp(ptr @prefix,ptr @tag,i64 4)
  %match = icmp eq i32 %cmp,0
  %exact = icmp eq i64 %read,8
  %header = and i1 %match,%exact
  br i1 %header,label %bounds,label %bad
bounds:
  %field = load i32,ptr %sizep
  %size = zext i32 %field to i64
  %low = icmp uge i64 %size,139
  %high = icmp ule i64 %size,200266
  %safe = and i1 %low,%high
  br i1 %safe,label %input,label %bad
input:
  br i1 %pack,label %version,label %body
body:
  %len = call i64 @fread(ptr @buf,i64 1,i64 %size,ptr %in)
  %enough = icmp eq i64 %len,%size
  br i1 %enough,label %version,label %bad
version:
  %p = getelementptr i8,ptr @buf,i64 128
  %marker = call i32 @memcmp(ptr %p,ptr @prior,i64 4)
  %right = icmp eq i32 %marker,0
  br i1 %right,label %select,label %bad
select:
  br i1 %extract,label %show,label %stream
show:
  %sent = call i1 @put(ptr @buf,i64 %size)
  br i1 %sent,label %flush,label %bad
stream:
  %h = call i64 @fread(ptr @head,i64 1,i64 32,ptr %in)
  %m = call i32 @memcmp(ptr @head,ptr @magic,i64 4)
  %aa = icmp eq i32 %m,0
  %preamble = icmp eq i64 %h,32
  %native = and i1 %aa,%preamble
  br i1 %native,label %direction,label %bad
direction:
  br i1 %pack,label %replace,label %restore
replace:
  %old = call i64 @fread(ptr @dense,i64 1,i64 16384,ptr %in)
  %got = icmp eq i64 %old,16384
  %w0 = call i1 @put(ptr @prefix,i64 8)
  %w1 = call i1 @put(ptr @buf,i64 %size)
  %w2 = call i1 @put(ptr @head,i64 32)
  %first = and i1 %got,%w0
  %second = and i1 %w1,%w2
  %valid = and i1 %first,%second
  br i1 %valid,label %payload,label %bad
restore:
  %w3 = call i1 @put(ptr @head,i64 32)
  %w4 = call i1 @put(ptr @dense,i64 16384)
  %both = and i1 %w3,%w4
  br i1 %both,label %payload,label %bad
payload:
  %more = call i64 @fread(ptr @buf,i64 1,i64 131072,ptr %in)
  %written = call i1 @put(ptr @buf,i64 %more)
  %repeat = icmp eq i64 %more,131072
  br i1 %written,label %next,label %bad
next:
  br i1 %repeat,label %payload,label %end
end:
  %done = call i32 @feof(ptr %in)
  %finished = icmp ne i32 %done,0
  br i1 %finished,label %flush,label %bad
flush:
  %out = load ptr,ptr @stdout
  %e = call i32 @fflush(ptr %out)
  %f = call i32 @ferror(ptr %out)
  %g = call i32 @ferror(ptr %in)
  %or = or i32 %e,%f
  %errors = or i32 %or,%g
  %success = icmp eq i32 %errors,0
  %rc = select i1 %success,i32 0,i32 1
  ret i32 %rc
bad:
  ret i32 1
}
