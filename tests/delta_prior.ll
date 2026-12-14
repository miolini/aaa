; KDP2. The first 128 bytes retain the two SHA256 identities.
; Each endpoint trains the same piecewise linear KAN from decoded bits.
@activity = private global [33 x i32] zeroinitializer
@edges = private global [33 x [2 x [9 x i32]]] zeroinitializer
@payload = private global [17032 x i8] zeroinitializer
@wire = private global [200134 x i8] zeroinitializer
@one = private constant [4 x i8] c"KDP1"
@two = private constant [4 x i8] c"KDP2"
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
declare void @rc_enc_init(ptr,ptr,i64)
declare void @rc_dec_init(ptr,ptr,i64)
declare void @rc_enc_bit_neural(ptr,i32,i32)
declare i32 @rc_dec_bit_neural(ptr,i32)
declare i64 @rc_enc_finish(ptr)
declare i32 @llvm.smin.i32(i32,i32)
declare i32 @llvm.smax.i32(i32,i32)

; Inputs in [0,255]. Use exact integer fractions and project knot
; updates so that every possible combination remains bounded.
define private i32 @edge(ptr %row,i32 %x,i32 %error) {
  %k = lshr i32 %x,5
  %r = and i32 %x,31
  %l = sub i32 32,%r
  %p = getelementptr i32,ptr %row,i32 %k
  %q = getelementptr i32,ptr %p,i32 1
  %a = load i32,ptr %p
  %b = load i32,ptr %q
  %left = mul i32 %l,%a
  %right = mul i32 %r,%b
  %sum = add i32 %left,%right
  %y = sdiv i32 %sum,32
  %da = mul i32 %error,%l
  %db = mul i32 %error,%r
  %ga = sdiv i32 %da,512
  %gb = sdiv i32 %db,512
  %na = add i32 %a,%ga
  %nb = add i32 %b,%gb
  %lo0 = call i32 @llvm.smax.i32(i32 %na,i32 -2048)
  %lo1 = call i32 @llvm.smax.i32(i32 %nb,i32 -2048)
  %v0 = call i32 @llvm.smin.i32(i32 %lo0,i32 2048)
  %v1 = call i32 @llvm.smin.i32(i32 %lo1,i32 2048)
  store i32 %v0,ptr %p
  store i32 %v1,ptr %q
  ret i32 %y
}

define private void @code(ptr %rc,i1 %read,i64 %size) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%update]
  %prefix = phi i32 [0,%entry],[%history,%update]
  %index = lshr i64 %i,3
  %addr = getelementptr i8,ptr @payload,i64 %index
  %old = load i8,ptr %addr
  %offset = trunc i64 %i to i8
  %bit = and i8 %offset,7
  %map = icmp ult i64 %i,4096
  %pos = and i64 %i,31
  %word = add i64 %pos,1
  %role = select i1 %map,i64 0,i64 %word
  %h = getelementptr i32,ptr @activity,i64 %role
  %x = load i32,ptr %h
  %a = getelementptr [2 x [9 x i32]],ptr @edges,i64 %role,i32 0
  %b = getelementptr i32,ptr %a,i64 9
  %f = call i32 @edge(ptr %a,i32 %x,i32 0)
  %g = call i32 @edge(ptr %b,i32 %prefix,i32 0)
  %sum = add i32 %f,%g
  %raw = add i32 %sum,2048
  %lo = call i32 @llvm.smax.i32(i32 %raw,i32 16)
  %p = call i32 @llvm.smin.i32(i32 %lo,i32 4080)
  br i1 %read,label %decode,label %encode
encode:
  %part = lshr i8 %old,%bit
  %unit = and i8 %part,1
  %given = zext i8 %unit to i32
  call void @rc_enc_bit_neural(ptr %rc,i32 %p,i32 %given)
  br label %update
decode:
  %found = call i32 @rc_dec_bit_neural(ptr %rc,i32 %p)
  %v = trunc i32 %found to i8
  %m = shl i8 %v,%bit
  %out = or i8 %old,%m
  store i8 %out,ptr %addr
  br label %update
update:
  %y = phi i32 [%given,%encode],[%found,%decode]
  %zero = icmp eq i32 %y,0
  %target = select i1 %zero,i32 4096,i32 0
  %err = sub i32 %target,%raw
  call i32 @edge(ptr %a,i32 %x,i32 %err)
  call i32 @edge(ptr %b,i32 %prefix,i32 %err)
  %decay = mul i32 %x,7
  %impulse = mul i32 %y,255
  %mix = add i32 %decay,%impulse
  %level = lshr i32 %mix,3
  store i32 %level,ptr %h
  %recent = lshr i32 %prefix,1
  %top = shl i32 %y,7
  %history = or i32 %recent,%top
  %next = add i64 %i,1
  %more = icmp ult i64 %next,%size
  br i1 %more,label %loop,label %done
done:
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
  %rc = alloca [128 x i8],align 16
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
  br i1 %valid,label %data,label %bad
data:
  %in = load ptr,ptr @stdin
  %id = alloca [128 x i8]
  %tag = alloca [4 x i8]
  %n0 = call i64 @fread(ptr %id,i64 1,i64 128,ptr %in)
  %n1 = call i64 @fread(ptr %tag,i64 1,i64 4,ptr %in)
  %full = icmp eq i64 %n1,4
  br i1 %full,label %check,label %bad
check:
  %expected = select i1 %read,ptr @two,ptr @one
  %cmp = call i32 @memcmp(ptr %tag,ptr %expected,i64 4)
  %same = icmp eq i32 %cmp,0
  %input = select i1 %read,ptr @wire,ptr @payload
  %cap = select i1 %read,i64 200134,i64 17032
  %n = call i64 @fread(ptr %input,i64 1,i64 %cap,ptr %in)
  %error = call i32 @ferror(ptr %in)
  %end = call i32 @feof(ptr %in)
  %eof = icmp ne i32 %end,0
  %clean = icmp eq i32 %error,0
  %finished = and i1 %eof,%clean
  %ready = and i1 %same,%finished
  %enough = icmp uge i64 %n,7
  %ok = and i1 %ready,%enough
  br i1 %ok,label %size,label %bad
size:
  %short = load i16,ptr @wire,align 1
  %declared = zext i16 %short to i64
  %len = select i1 %read,i64 %declared,i64 %n
  %rest = sub i64 %len,512
  %fits = icmp ule i64 %rest,16384
  %part = and i64 %len,3
  %aligned = icmp eq i64 %part,0
  %bounded = and i1 %fits,%aligned
  %bits = shl i64 %len,3
  %stream = getelementptr i8,ptr @wire,i64 2
  br i1 %bounded,label %dispatch,label %bad
dispatch:
  br i1 %read,label %decode,label %encode
decode:
  %compressed = sub i64 %n,2
  call void @rc_dec_init(ptr %rc,ptr %stream,i64 %compressed)
  call void @code(ptr %rc,i1 true,i64 %bits)
  br label %emit
encode:
  %length = trunc i64 %len to i16
  store i16 %length,ptr @wire,align 1
  call void @rc_enc_init(ptr %rc,ptr %stream,i64 200132)
  call void @code(ptr %rc,i1 false,i64 %bits)
  %bytes = call i64 @rc_enc_finish(ptr %rc)
  %sizeout = add i64 %bytes,2
  %within = icmp ule i64 %sizeout,200134
  br i1 %within,label %emit,label %bad
emit:
  %count = phi i64 [%len,%decode],[%sizeout,%encode]
  %out = load ptr,ptr @stdout
  %output = select i1 %read,ptr @payload,ptr @wire
  %magic = select i1 %read,ptr @one,ptr @two
  %w0 = call i64 @fwrite(ptr %id,i64 1,i64 128,ptr %out)
  %w1 = call i64 @fwrite(ptr %magic,i64 1,i64 4,ptr %out)
  %w2 = call i64 @fwrite(ptr %output,i64 1,i64 %count,ptr %out)
  %f = call i32 @fflush(ptr %out)
  %e = call i32 @ferror(ptr %out)
  %err = or i32 %e,%f
  %written = icmp eq i64 %w2,%count
  %tagged = icmp eq i64 %w1,4
  %copied = icmp eq i64 %w0,128
  %clear = icmp eq i32 %err,0
  %all = and i1 %written,%tagged
  %good = and i1 %copied,%clear
  %success = and i1 %all,%good
  %ret = select i1 %success,i32 0,i32 1
  ret i32 %ret
bad:
  ret i32 1
}
