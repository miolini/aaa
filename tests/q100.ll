; Q100 binds the serialized K10C decoder state and the exact checkpoint
; in a single adaptive stream. No dictionary or trained prior is imported.
declare i32 @q100_kan(ptr,i64,i32,i32,i32)
declare i32 @llvm.ctpop.i32(i32)
declare i32 @strcmp(ptr,ptr)
declare i32 @memcmp(ptr,ptr,i64)
@source = internal global [142634 x i8] zeroinitializer,align 64
@wire = internal global [126250 x i8] zeroinitializer,align 64
@proof = internal global [126250 x i8] zeroinitializer,align 64
@model = internal global [4608 x i16] zeroinitializer,align 64
@tag = internal constant [4 x i8] c"Q100"
@pack = internal constant [5 x i8] c"pack\00"
@unpack = internal constant [7 x i8] c"unpack\00"
@new = internal constant [4 x i8] c"wbx\00"

; A0424. A normalized interval cannot survive 32768 binary decisions
; without taking another byte. Decoder initialization consumes five.
define internal i1 @progress_bound(i64 %cap,i64 %n) {
  %room = icmp uge i64 %cap,5
  %last = sub i64 %cap,5
  %needed = lshr i64 %n,12
  %fits = icmp ule i64 %needed,%last
  %nonempty = icmp ne i64 %n,0
  %valid = and i1 %nonempty,%room
  %ok = and i1 %valid,%fits
  ret i1 %ok
}

; At depth d the prefix lies in [2^d,2^(d+1)). This bounds all 18
; coefficients per prefix independently of the source and its length.
define internal i64 @run(i1 %encode,ptr %buf,i64 %cap,i64 %n) {
entry:
  %rc = alloca %RangeEnc,align 16
  %nonempty = icmp ne i64 %n,0
  call void @require(i1 %nonempty)
  call void @llvm.memset.p0.i64(ptr @model,i8 0,i64 9216,i1 false)
  br i1 %encode,label %init,label %read
init:
  call void @rc_enc_init(ptr %rc,ptr %buf,i64 %cap)
  br label %loop
read:
  %possible = call i1 @progress_bound(i64 %cap,i64 %n)
  call void @require(i1 %possible)
  call void @rc_dec_init(ptr %rc,ptr %buf,i64 %cap)
  br label %loop
loop:
  %i = phi i64 [0,%init],[0,%read],[%next,%byte]
  %past = phi i32 [0,%init],[0,%read],[%history,%byte]
  %prev = and i32 %past,255
  %pop = call i32 @llvm.ctpop.i32(i32 %past)
  %p = getelementptr i8,ptr @source,i64 %i
  %input = load i8,ptr %p
  %value = zext i8 %input to i32
  br label %bit
bit:
  %shift = phi i32 [7,%loop],[%lower,%update]
  %node = phi i32 [1,%loop],[%child,%update]
  %j = zext i32 %node to i64
  %p0 = call i32 @q100_kan(ptr @model,i64 %j,i32 %prev,i32 %pop,i32 0)
  br i1 %encode,label %write,label %receive
write:
  %v = lshr i32 %value,%shift
  %x = and i32 %v,1
  call void @rc_enc_bit_neural(ptr %rc,i32 %p0,i32 %x)
  br label %update
receive:
  %y = call i32 @rc_dec_bit_neural(ptr %rc,i32 %p0)
  br label %update
update:
  %b = phi i32 [%x,%write],[%y,%receive]
  %zero = icmp eq i32 %b,0
  %label = select i1 %zero,i32 4096,i32 0
  %err = sub i32 %label,%p0
  call i32 @q100_kan(ptr @model,i64 %j,i32 %prev,i32 %pop,i32 %err)
  %high = shl i32 %node,1
  %child = or i32 %high,%b
  %lower = sub i32 %shift,1
  %end = icmp eq i32 %shift,0
  br i1 %end,label %byte,label %bit
byte:
  %out = trunc i32 %child to i8
  store i8 %out,ptr %p
  %low = and i32 %child,255
  %old = shl i32 %past,8
  %history = or i32 %old,%low
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %finish,label %loop
finish:
  br i1 %encode,label %flush,label %check
flush:
  %len = call i64 @rc_enc_finish(ptr %rc)
  %fits = icmp ule i64 %len,%cap
  call void @require(i1 %fits)
  ret i64 %len
check:
  %pos = getelementptr %RangeDec,ptr %rc,i32 0,i32 1
  %used = load i64,ptr %pos
  %exact = icmp eq i64 %used,%cap
  call void @require(i1 %exact)
  ret i64 %used
}

define internal void @verify_inner(i64 %n) {
  %magic = load i32,ptr @source
  %is = icmp eq i32 %magic,1127231819
  call void @require(i1 %is)
  %key = getelementptr i8,ptr @source,i64 4
  %wanted = load i32,ptr %key
  %m = getelementptr i8,ptr @source,i64 %n
  %ck = call i32 @aaa_checksum32(ptr %m,i64 16384)
  %ok = icmp eq i32 %wanted,%ck
  call void @require(i1 %ok)
  %pos = sub i64 %n,4
  %p = getelementptr i8,ptr @source,i64 %pos
  %stored = load i32,ptr %p,align 1
  %measured = call i32 @aaa_checksum32(ptr @source,i64 %pos)
  %valid = icmp eq i32 %stored,%measured
  call void @require(i1 %valid)
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,4
  call void @require(i1 %ok)
  %cmd = call ptr @arg(ptr %argv,i64 1)
  %a = call i32 @strcmp(ptr %cmd,ptr @pack)
  %b = call i32 @strcmp(ptr %cmd,ptr @unpack)
  %enc = icmp eq i32 %a,0
  %dec = icmp eq i32 %b,0
  %valid = or i1 %enc,%dec
  call void @require(i1 %valid)
  %in = call ptr @open(ptr %argv,i64 2,ptr @rb)
  %dest = select i1 %enc,ptr @source,ptr @wire
  %length = call i64 @fread(ptr %dest,i64 1,i64 126250,ptr %in)
  call void @finish(ptr %in,i1 true)
  %out = call ptr @fdopen(i32 1,ptr @wb)
  %opened = icmp ne ptr %out,null
  call void @require(i1 %opened)
  %tag = load i32,ptr @tag,align 1
  %np = getelementptr i8,ptr @wire,i64 4
  %data = getelementptr i8,ptr @wire,i64 8
  br i1 %enc,label %compress,label %restore
compress:
  %min = icmp uge i64 %length,10421
  call void @require(i1 %min)
  %ck = call ptr @open(ptr %argv,i64 3,ptr @rb)
  %p = getelementptr i8,ptr @source,i64 %length
  call void @read_exact(ptr %ck,ptr %p,i64 16384)
  call void @finish(ptr %ck,i1 true)
  call void @verify_inner(i64 %length)
  store i32 %tag,ptr @wire
  %word = trunc i64 %length to i32
  store i32 %word,ptr %np
  %n = add i64 %length,16384
  %size = call i64 @run(i1 true,ptr %data,i64 126238,i64 %n)
  %pos = add i64 %size,8
  %tail = getelementptr i8,ptr @wire,i64 %pos
  %hash = call i32 @aaa_checksum32(ptr @wire,i64 %pos)
  store i32 %hash,ptr %tail,align 1
  %total = add i64 %pos,4
  call void @write_exact(ptr %out,ptr @wire,i64 %total)
  br label %end
restore:
  %room = icmp uge i64 %length,17
  call void @require(i1 %room)
  %magic = load i32,ptr @wire
  %matches = icmp eq i32 %magic,%tag
  call void @require(i1 %matches)
  %endpos = sub i64 %length,4
  %last = getelementptr i8,ptr @wire,i64 %endpos
  %stored = load i32,ptr %last,align 1
  %sum = call i32 @aaa_checksum32(ptr @wire,i64 %endpos)
  %intact = icmp eq i32 %stored,%sum
  call void @require(i1 %intact)
  %size32 = load i32,ptr %np
  %len = zext i32 %size32 to i64
  %l = icmp uge i64 %len,10421
  %h = icmp ule i64 %len,126250
  %bounded = and i1 %l,%h
  call void @require(i1 %bounded)
  %count = add i64 %len,16384
  %span = sub i64 %length,12
  call i64 @run(i1 false,ptr %data,i64 %span,i64 %count)
  call void @verify_inner(i64 %len)
  ; Reproduce the canonical range termination, including the dummy byte.
  %again = call i64 @run(i1 true,ptr @proof,i64 %span,i64 %count)
  %full = icmp eq i64 %again,%span
  call void @require(i1 %full)
  %test = call i32 @memcmp(ptr @proof,ptr %data,i64 %span)
  %exact = icmp eq i32 %test,0
  call void @require(i1 %exact)
  %weights = call ptr @open(ptr %argv,i64 3,ptr @new)
  %model = getelementptr i8,ptr @source,i64 %len
  call void @write_exact(ptr %weights,ptr %model,i64 16384)
  call void @finish(ptr %weights,i1 false)
  call void @write_exact(ptr %out,ptr @source,i64 %len)
  br label %end
end:
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
