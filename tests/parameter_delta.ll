; KDP1 body. Only exact 4096 coefficient models are accepted.
; Input is the trusted base followed by a model or a sparse body.
@base = private global [4096 x i32] zeroinitializer,align 16
@model = private global [4096 x i32] zeroinitializer,align 16
@body = private global [16901 x i8] zeroinitializer,align 16
@tag = private constant [4 x i8] c"KDP1"
@pack = private constant [5 x i8] c"pack\00"
@unpack = private constant [7 x i8] c"unpack\00"
@stdin = external global ptr
@stdout = external global ptr
declare i64 @fread(ptr,i64,i64,ptr)
declare i64 @fwrite(ptr,i64,i64,ptr)
declare i32 @feof(ptr)
declare i32 @ferror(ptr)
declare i32 @fflush(ptr)
declare i32 @memcmp(ptr,ptr,i64)
declare i32 @strcmp(ptr,ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)

define private i1 @write_exact(ptr %src,i64 %n) {
  %out = load ptr,ptr @stdout
  %written = call i64 @fwrite(ptr %src,i64 1,i64 %n,ptr %out)
  %flush = call i32 @fflush(ptr %out)
  %error = call i32 @ferror(ptr %out)
  %errors = or i32 %flush,%error
  %clean = icmp eq i32 %errors,0
  %full = icmp eq i64 %written,%n
  %ok = and i1 %clean,%full
  ret i1 %ok
}

define private i1 @convert(i1 %read,i64 %size) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%step]
  %pos = phi i64 [516,%entry],[%end,%step]
  %bp = getelementptr i32,ptr @base,i64 %i
  %mp = getelementptr i32,ptr @model,i64 %i
  %b = load i32,ptr %bp
  %index = lshr i64 %i,3
  %byte = add i64 %index,4
  %flagp = getelementptr i8,ptr @body,i64 %byte
  %flags = load i8,ptr %flagp
  %low = trunc i64 %i to i8
  %bit = and i8 %low,7
  %mask = shl i8 1,%bit
  %p = getelementptr i8,ptr @body,i64 %pos
  %inc = add i64 %pos,4
  br i1 %read,label %decode,label %encode
encode:
  %m = load i32,ptr %mp
  %delta = xor i32 %b,%m
  %changed = icmp ne i32 %delta,0
  br i1 %changed,label %emit,label %advance
emit:
  %new = or i8 %flags,%mask
  store i8 %new,ptr %flagp
  store i32 %delta,ptr %p,align 1
  br label %advance
decode:
  %set = and i8 %flags,%mask
  %present = icmp ne i8 %set,0
  br i1 %present,label %check,label %copy
check:
  %fits = icmp ule i64 %inc,%size
  br i1 %fits,label %restore,label %fail
restore:
  %x = load i32,ptr %p,align 1
  %valid = icmp ne i32 %x,0
  %restored = xor i32 %x,%b
  store i32 %restored,ptr %mp
  br i1 %valid,label %advance,label %fail
copy:
  store i32 %b,ptr %mp
  br label %advance
advance:
  %end = phi i64 [%pos,%encode],[%inc,%emit],[%pos,%copy],[%inc,%restore]
  %active = load i32,ptr %mp
  %exp0 = and i32 %b,2139095040
  %exp1 = and i32 %active,2139095040
  %inf0 = icmp eq i32 %exp0,2139095040
  %inf1 = icmp eq i32 %exp1,2139095040
  %invalid = or i1 %inf0,%inf1
  br i1 %invalid,label %fail,label %step
step:
  %next = add i64 %i,1
  %more = icmp ult i64 %next,4096
  br i1 %more,label %loop,label %done
done:
  %exact = icmp eq i64 %size,%end
  %pack = xor i1 %read,true
  %ok = or i1 %pack,%exact
  br i1 %ok,label %write,label %fail
write:
  %src = select i1 %read,ptr @model,ptr @body
  %n = select i1 %read,i64 16384,i64 %end
  %result = call i1 @write_exact(ptr %src,i64 %n)
  ret i1 %result
fail:
  ret i1 false
}

define i32 @main(i32 %argc,ptr %argv) {
  %args = icmp eq i32 %argc,2
  br i1 %args,label %mode,label %bad
mode:
  %ap = getelementptr ptr,ptr %argv,i64 1
  %name = load ptr,ptr %ap
  %a = call i32 @strcmp(ptr %name,ptr @pack)
  %b = call i32 @strcmp(ptr %name,ptr @unpack)
  %pack = icmp eq i32 %a,0
  %read = icmp eq i32 %b,0
  %valid = or i1 %pack,%read
  br i1 %valid,label %base,label %bad
base:
  %in = load ptr,ptr @stdin
  %first = call i64 @fread(ptr @base,i64 1,i64 16384,ptr %in)
  %full = icmp eq i64 %first,16384
  br i1 %full,label %data,label %bad
data:
  %size = call i64 @fread(ptr @body,i64 1,i64 16901,ptr %in)
  %err = call i32 @ferror(ptr %in)
  %end = call i32 @feof(ptr %in)
  %eof = icmp ne i32 %end,0
  %clean = icmp eq i32 %err,0
  %finished = and i1 %eof,%clean
  br i1 %finished,label %dispatch,label %bad
dispatch:
  br i1 %read,label %header,label %dense
header:
  %cmp = call i32 @memcmp(ptr @body,ptr @tag,i64 4)
  %magic = icmp eq i32 %cmp,0
  %enough = icmp uge i64 %size,516
  %ok = and i1 %magic,%enough
  br i1 %ok,label %convert,label %bad
dense:
  %exact = icmp eq i64 %size,16384
  br i1 %exact,label %prepare,label %bad
prepare:
  call void @llvm.memcpy.p0.p0.i64(ptr @model,ptr @body,i64 16384,i1 false)
  store [129 x i32] zeroinitializer,ptr @body,align 1
  call void @llvm.memcpy.p0.p0.i64(ptr @body,ptr @tag,i64 4,i1 false)
  br label %convert
convert:
  %success = call i1 @convert(i1 %read,i64 %size)
  %rc = select i1 %success,i32 0,i32 1
  ret i32 %rc
bad:
  ret i32 1
}
