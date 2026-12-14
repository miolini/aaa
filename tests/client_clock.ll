; Client timing sidecar. All input and output units are integer ticks.
; The source time base belongs to the source, not the AA12 frame rate.
declare i32 @getchar()
declare i32 @printf(ptr,...)
declare void @exit(i32) noreturn
@clockrow = private constant [76 x i8] c"%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\0A\00"

define internal i64 @integer(i32 %delimiter) {
entry:
  %first = call i32 @getchar()
  %minus = icmp eq i32 %first,45
  br i1 %minus,label %negative,label %loop
negative:
  %second = call i32 @getchar()
  br label %loop
loop:
  %c = phi i32 [%first,%entry],[%second,%negative],[%next,%more]
  %n = phi i64 [0,%entry],[0,%negative],[%sum,%more]
  %d = sub i32 %c,48
  %ok = icmp ult i32 %d,10
  %fits = icmp ule i64 %n,922337203685477580
  %both = and i1 %ok,%fits
  br i1 %both,label %number,label %invalid
number:
  %ten = mul i64 %n,10
  %v = zext i32 %d to i64
  %sum = add i64 %ten,%v
  %good = icmp sge i64 %sum,0
  br i1 %good,label %more,label %invalid
more:
  %next = call i32 @getchar()
  %done = icmp eq i32 %next,%delimiter
  br i1 %done,label %return,label %loop
return:
  %neg = sub i64 0,%sum
  %result = select i1 %minus,i64 %neg,i64 %sum
  ret i64 %result
invalid:
  call void @exit(i32 2)
  unreachable
}

define internal i1 @base(i64 %value) {
  %z = sub i64 %value,1
  %ok = icmp ult i64 %z,2147483647
  ret i1 %ok
}

define internal i64 @boundary(i128 %tick,i128 %scale,i128 %divisor) {
  %product = mul i128 %tick,%scale
  %q = sdiv i128 %product,%divisor
  %r = srem i128 %product,%divisor
  %minus = icmp slt i128 %r,0
  %down = sext i1 %minus to i128
  %floor = add i128 %q,%down
  %out = trunc i128 %floor to i64
  %wide = sext i64 %out to i128
  %fits = icmp eq i128 %wide,%floor
  br i1 %fits,label %good,label %reject
good:
  ret i64 %out
reject:
  call void @exit(i32 3)
  unreachable
}

declare {i64,i1} @llvm.ssub.with.overflow.i64(i64,i64)
define internal i64 @skew(i64 %actual,i64 %expected) {
  %diff = call {i64,i1} @llvm.ssub.with.overflow.i64(i64 %actual,i64 %expected)
  %overflow = extractvalue {i64,i1} %diff,1
  br i1 %overflow,label %reject,label %good
reject:
  call void @exit(i32 4)
  unreachable
good:
  %value = extractvalue {i64,i1} %diff,0
  ret i64 %value
}

define i32 @main() {
entry:
  %num = call i64 @integer(i32 32)
  %den = call i64 @integer(i32 32)
  %hz = call i64 @integer(i32 32)
  %frames = call i64 @integer(i32 32)
  %origin = call i64 @integer(i32 10)
  %n = call i1 @base(i64 %num)
  %d = call i1 @base(i64 %den)
  %r = icmp ule i64 %hz,384000
  %f = call i1 @base(i64 %frames)
  %rational = and i1 %n,%d
  %size = and i1 %r,%f
  %scale64 = mul i64 %hz,%num
  %scale = zext i64 %scale64 to i128
  %divisor = zext i64 %den to i128
  %ok = and i1 %rational,%size
  br i1 %ok,label %loop,label %bad
loop:
  %expected = phi i64 [0,%entry],[%after,%emit]
  %expectedTick = phi i64 [0,%entry],[%nextTick,%emit]
  %lastPTS = phi i64 [-9223372036854775808,%entry],[%pts,%emit]
  %lastPCM = phi i64 [-1,%entry],[%start,%emit]
  %i = phi i64 [0,%entry],[%next,%emit]
  %pts = call i64 @integer(i32 32)
  %span = call i64 @integer(i32 32)
  %start = call i64 @integer(i32 32)
  %samples = call i64 @integer(i32 32)
  %reset = call i64 @integer(i32 10)
  %count = icmp ule i64 %samples,4096
  %flag = icmp ule i64 %reset,1
  %nonnegative = icmp sge i64 %start,0
  %format = and i1 %count,%flag
  %row = and i1 %format,%nonnegative
  %positive = icmp sgt i64 %span,0
  %formed = and i1 %row,%positive
  %forward = icmp sgt i64 %pts,%lastPTS
  %ordered = icmp sge i64 %start,%lastPCM
  %clock = and i1 %forward,%ordered
  %basic = and i1 %formed,%clock
  %remaining = sub i64 9223372036854775807,%start
  %fits = icmp ule i64 %samples,%remaining
  %timeleft = sub i64 9223372036854775807,%pts
  %representable = icmp ule i64 %span,%timeleft
  %inrange = and i1 %fits,%representable
  %rawok = and i1 %basic,%inrange
  %room = sub i64 %remaining,%samples
  %shiftok = icmp sle i64 %origin,%room
  %shifted = and i1 %rawok,%shiftok
  %first = icmp eq i64 %i,0
  %inter = icmp eq i64 %reset,0
  %initialOrInter = or i1 %first,%inter
  %audioLinked = icmp eq i64 %expected,%start
  %videoLinked = icmp eq i64 %expectedTick,%pts
  %continuous = and i1 %audioLinked,%videoLinked
  %linked = or i1 %initialOrInter,%continuous
  %valid = and i1 %shifted,%linked
  br i1 %valid,label %emit,label %bad
emit:
  %nextTick = add i64 %pts,%span
  %tick = sext i64 %pts to i128
  %duration = zext i64 %span to i128
  %until = add i128 %tick,%duration
  %lo = call i64 @boundary(i128 %tick,i128 %scale,i128 %divisor)
  %hi = call i64 @boundary(i128 %until,i128 %scale,i128 %divisor)
  %after = add i64 %start,%samples
  %audioLo = add i64 %start,%origin
  %audioHi = add i64 %after,%origin
  %delta0 = call i64 @skew(i64 %audioLo,i64 %lo)
  %delta1 = call i64 @skew(i64 %audioHi,i64 %hi)
  %print = call i32 (ptr,...) @printf(ptr @clockrow,i64 %i,i64 %pts,i64 %num,i64 %den,i64 %start,i64 %hz,i64 %reset,i64 %span,i64 %lo,i64 %hi,i64 %after,i64 %audioLo,i64 %audioHi,i64 %delta0,i64 %delta1)
  %next = add i64 %i,1
  %last = icmp eq i64 %next,%frames
  br i1 %last,label %finish,label %loop
finish:
  %end = call i32 @getchar()
  %eof = icmp eq i32 %end,-1
  %status = select i1 %eof,i32 0,i32 1
  ret i32 %status
bad:
  ret i32 1
}
