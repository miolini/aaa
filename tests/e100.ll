; Offline entropy experiment on the complete expanded joint representation.
; Reuse the Q100 traversal and integer spline response. Mode zero
; keeps the original truncating control. Modes 2 to 4 use count inputs.
@fraction = internal global [4608 x i16] zeroinitializer, align 64
@mode = internal global i32 0
declare i32 @llvm.abs.i32(i32,i1 immarg)
@control = internal constant [8 x i8] c"control\00"

define internal i32 @knot(ptr %p,i32 %weight,i32 %error) alwaysinline {
entry:
  %v = load i16,ptr %p
  %x = sext i16 %v to i32
  %response = mul i32 %weight,%x
  %g = mul i32 %weight,%error
  %idle = icmp eq i32 %g,0
  br i1 %idle,label %done,label %learn
learn:
  %addr = ptrtoint ptr %p to i64
  %start = ptrtoint ptr @model to i64
  %offset = sub i64 %addr,%start
  %fp = getelementptr i8,ptr @fraction,i64 %offset
  %old = load i16,ptr %fp
  %credit = sext i16 %old to i32
  %sum = add i32 %g,%credit
  %kind = load i32,ptr @mode
  %fast = icmp eq i32 %kind,3
  %slow = icmp eq i32 %kind,4
  %normal = select i1 %fast,i32 10,i32 11
  %bits = select i1 %slow,i32 13,i32 %normal
  %abs = call i32 @llvm.abs.i32(i32 %sum,i1 false)
  %mag = lshr i32 %abs,%bits
  %neg = sub i32 0,%mag
  %negative = icmp slt i32 %sum,0
  %step = select i1 %negative,i32 %neg,i32 %mag
  %applied = shl i32 %step,%bits
  %rem = sub i32 %sum,%applied
  %value = add i32 %x,%step
  %above = icmp sge i32 %value,16384
  %below = icmp sle i32 %value,-16384
  %upper = select i1 %above,i32 16384,i32 %value
  %clipped = select i1 %below,i32 -16384,i32 %upper
  %small = trunc i32 %clipped to i16
  store i16 %small,ptr %p
  ; At either rail keep credit only if it can move the parameter inward.
  %pos = icmp sgt i32 %rem,0
  %out = select i1 %pos,i1 %above,i1 %below
  %m = load i32,ptr @mode
  %legacy = icmp eq i32 %m,0
  %discard = or i1 %out,%legacy
  %r = trunc i32 %rem to i16
  %saved = select i1 %discard,i16 0,i16 %r
  store i16 %saved,ptr %fp
  br label %done
done:
  ret i32 %response
}

define internal i64 @trial(i1 %encode,ptr %dest,i64 %cap,i64 %len,i32 %m) {
  store i32 %m,ptr @mode
  call void @llvm.memset.p0.i64(ptr @events,i8 0,i64 131072,i1 false)
  call void @llvm.memset.p0.i64(ptr @fraction,i8 0,i64 9216,i1 false)
  %n = call i64 @run(i1 %encode,ptr %dest,i64 %cap,i64 %len)
  ret i64 %n
}

; E10 plus an ASCII version digit, native length as little endian u32,
; range payload and a checksum of the complete header and payload.
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,3
  call void @require(i1 %ok)
  %cmd = call ptr @arg(ptr %argv,i64 1)
  %a = call i32 @strcmp(ptr %cmd,ptr @control)
  %b = call i32 @strcmp(ptr %cmd,ptr @pack)
  %c = call i32 @strcmp(ptr %cmd,ptr @unpack)
  %base = icmp eq i32 %a,0
  %newer = icmp eq i32 %b,0
  %d = call i32 @strcmp(ptr %cmd,ptr @count_cmd)
  %count = icmp eq i32 %d,0
  %simple = or i1 %base,%newer
  %fixed = or i1 %simple,%count
  %e = call i32 @strcmp(ptr %cmd,ptr @choice)
  %auto = icmp eq i32 %e,0
  %enc = or i1 %fixed,%auto
  %dec = icmp eq i32 %c,0
  %valid = or i1 %enc,%dec
  call void @require(i1 %valid)
  %in = call ptr @open(ptr %argv,i64 2,ptr @rb)
  %buf = select i1 %enc,ptr @source,ptr @wire
  %cap = select i1 %enc,i64 16777216,i64 16777228
  %n = call i64 @fread(ptr %buf,i64 1,i64 %cap,ptr %in)
  call void @finish(ptr %in,i1 true)
  %out = call ptr @fdopen(i32 1,ptr @wb)
  %opened = icmp ne ptr %out,null
  call void @require(i1 %opened)
  %np = getelementptr i8,ptr @wire,i64 4
  %data = getelementptr i8,ptr @wire,i64 8
  br i1 %enc,label %compress,label %restore
compress:
  %nonempty = icmp ne i64 %n,0
  call void @require(i1 %nonempty)
  %basic = zext i1 %newer to i32
  br i1 %auto,label %probe,label %single
probe:
  %picked = call i64 @choose(ptr %data,i64 %n,i1 false)
  br label %emit
single:
  %singleMode = select i1 %count,i32 2,i32 %basic
  %direct = call i64 @trial(i1 true,ptr %data,i64 16777217,i64 %n,i32 %singleMode)
  br label %emit
emit:
  %size = phi i64 [%picked,%probe],[%direct,%single]
  %m = load i32,ptr @mode
  %fits = icmp ule i64 %size,16777216
  call void @require(i1 %fits)
  %version = shl i32 %m,24
  %tag = or i32 %version,808464709
  store i32 %tag,ptr @wire
  %word = trunc i64 %n to i32
  store i32 %word,ptr %np
  %pos = add i64 %size,8
  %tail = getelementptr i8,ptr @wire,i64 %pos
  %hash = call i32 @aaa_checksum32(ptr @wire,i64 %pos)
  store i32 %hash,ptr %tail,align 1
  %total = add i64 %pos,4
  call void @write_exact(ptr %out,ptr @wire,i64 %total)
  br label %done
restore:
  %room = icmp uge i64 %n,17
  call void @require(i1 %room)
  %magic = load i32,ptr @wire
  %delta = xor i32 %magic,808464709
  %channel = lshr i32 %delta,24
  %masked = and i32 %delta,16777215
  %family = icmp eq i32 %masked,0
  %allowed = icmp ule i32 %channel,4
  %known = and i1 %family,%allowed
  call void @require(i1 %known)
  %end = sub i64 %n,4
  %last = getelementptr i8,ptr @wire,i64 %end
  %stored = load i32,ptr %last,align 1
  %sum = call i32 @aaa_checksum32(ptr @wire,i64 %end)
  %intact = icmp eq i32 %stored,%sum
  call void @require(i1 %intact)
  %size32 = load i32,ptr %np
  %bound = sub i32 %size32,1
  %legal = icmp ult i32 %bound,16777216
  call void @require(i1 %legal)
  %len = zext i32 %size32 to i64
  %span = sub i64 %n,12
  call i64 @trial(i1 false,ptr %data,i64 %span,i64 %len,i32 %channel)
  %extra = add i64 %span,1
  %again = call i64 @trial(i1 true,ptr @proof,i64 %extra,i64 %len,i32 %channel)
  %full = icmp eq i64 %again,%span
  call void @require(i1 %full)
  %test = call i32 @memcmp(ptr @proof,ptr %data,i64 %span)
  %same = icmp eq i32 %test,0
  call void @require(i1 %same)
  call void @write_exact(ptr %out,ptr @source,i64 %len)
  br label %done
done:
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
