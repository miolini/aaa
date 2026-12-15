; Development corpus only. Partition the actual files, never an estimated
; rate. Fail before any read outside the file or across the K10C trailer.
declare i8 @llvm.ctpop.i8(i8)
declare i32 @printf(ptr,...)
@wire = internal global [16777216 x i8] zeroinitializer,align 64
@ckpt = internal global [16384 x i8] zeroinitializer,align 64
@fmt = internal constant [36 x i8] c"%llu %llu %llu %llu %llu %llu %llu\0A\00"

define internal i64 @word(i64 %offset) {
  %p = getelementptr i8,ptr @wire,i64 %offset
  %x = load i32,ptr %p,align 1
  %v = zext i32 %x to i64
  ret i64 %v
}

define internal void @equal(i64 %a,i64 %b) {
  %ok = icmp eq i64 %a,%b
  call void @require(i1 %ok)
  ret void
}

define internal void @integrity(i64 %start,i64 %len,i64 %at) {
  %p = getelementptr i8,ptr @wire,i64 %start
  %hash = call i32 @aaa_checksum32(ptr %p,i64 %len)
  %actual = zext i32 %hash to i64
  %expected = call i64 @word(i64 %at)
  call void @equal(i64 %actual,i64 %expected)
  ret void
}

; Header and integrity, inline model, common codes, geometry and routing,
; complete wire size, required external model and cold start total.
define internal void @report(i64 %meta,i64 %model,i64 %codes,i64 %side,i64 %size,i64 %external) {
  %a = add i64 %meta,%model
  %b = add i64 %codes,%side
  %n = add i64 %a,%b
  call void @equal(i64 %n,i64 %size)
  %cold = add i64 %n,%external
  %r = call i32 (ptr,...) @printf(ptr @fmt,i64 %meta,i64 %model,i64 %codes,i64 %side,i64 %n,i64 %external,i64 %cold)
  %ok = icmp sgt i32 %r,0
  call void @require(i1 %ok)
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %args = icmp eq i32 %argc,4
  call void @require(i1 %args)
  %arg = call ptr @arg(ptr %argv,i64 2)
  %n = call i64 @decimal(ptr %arg)
  %long = icmp eq i64 %n,303
  %short = icmp eq i64 %n,300
  %valid = or i1 %long,%short
  call void @require(i1 %valid)
  %f = call ptr @open(ptr %argv,i64 1,ptr @rb)
  %len = call i64 @fread(ptr @wire,i64 1,i64 16777216,ptr %f)
  call void @finish(ptr %f,i1 true)
  %ok = icmp uge i64 %len,48
  call void @require(i1 %ok)
  %magic = call i64 @word(i64 0)
  %end = sub i64 %len,4
  switch i64 %magic,label %bad [i64 808464714,label %j100
                                i64 1127231819,label %k10c
                                i64 842088769,label %aa12]
bad:
  ret i32 1
j100:
  %frames = call i64 @word(i64 12)
  call void @equal(i64 %frames,i64 %n)
  %num = call i64 @word(i64 36)
  %den = call i64 @word(i64 40)
  %fps = select i1 %long,i64 30000,i64 30
  %div = select i1 %long,i64 1001,i64 1
  call void @equal(i64 %num,i64 %fps)
  call void @equal(i64 %den,i64 %div)
  %static = mul i64 449,253
  %dynamic = mul i64 627,8
  %tokens = add i64 %static,%dynamic
  %path = mul i64 %n,6
  %prefix = add i64 %tokens,3909
  %tail = add i64 %prefix,%path
  call void @equal(i64 %end,i64 %tail)
  %padOffset = sub i64 %prefix,1
  %pad = getelementptr i8,ptr @wire,i64 %padOffset
  %byte = load i8,ptr %pad
  %zero = icmp eq i8 %byte,0
  call void @require(i1 %zero)
  call void @integrity(i64 0,i64 %end,i64 %end)
  call void @report(i64 53,i64 3860,i64 %tokens,i64 %path,i64 %len,i64 0)
  ret i32 0
k10c:
  %room = icmp uge i64 %len,10421
  call void @require(i1 %room)
  call void @integrity(i64 0,i64 %end,i64 %end)
  %file = call ptr @open(ptr %argv,i64 3,ptr @rb)
  call void @read_exact(ptr %file,ptr @ckpt,i64 16384)
  call void @finish(ptr %file,i1 true)
  %key = call i32 @aaa_checksum32(ptr @ckpt,i64 16384)
  %wanted = zext i32 %key to i64
  %id = call i64 @word(i64 4)
  call void @equal(i64 %wanted,i64 %id)
  br label %mask
mask:
  %j = phi i64 [40,%k10c],[%inc,%mask]
  %words = phi i64 [0,%k10c],[%total,%mask]
  %p = getelementptr i8,ptr @wire,i64 %j
  %v = load i8,ptr %p
  %k = call i8 @llvm.ctpop.i8(i8 %v)
  %count = zext i8 %k to i64
  %total = add i64 %words,%count
  %inc = add i64 %j,1
  %last = icmp eq i64 %inc,552
  br i1 %last,label %wrapped,label %mask
wrapped:
  %diff = mul i64 %total,4
  %begin = add i64 %diff,10035
  %limit = sub i64 %end,382
  ; Mask, learned field, head, color model and changed checkpoint words.
  %inline = add i64 %diff,9998
  br label %packets
aa12:
  br label %packets
packets:
  %base = phi i64 [0,%aa12],[8,%wrapped]
  %start = phi i64 [16416,%aa12],[%begin,%wrapped]
  %stop = phi i64 [%len,%aa12],[%limit,%wrapped]
  %model = phi i64 [16384,%aa12],[%inline,%wrapped]
  %meta = phi i64 [32,%aa12],[44,%wrapped]
  %external = phi i64 [0,%aa12],[16384,%wrapped]
  %obs = phi i64 [0,%aa12],[303,%wrapped]
  %routes = phi i64 [0,%aa12],[76,%wrapped]
  %tag = call i64 @word(i64 %base)
  call void @equal(i64 %tag,i64 842088769)
  %version = add i64 %base,4
  %rev = call i64 @word(i64 %version)
  call void @equal(i64 %rev,i64 12)
  %np = add i64 %base,28
  %numFrames = call i64 @word(i64 %np)
  call void @equal(i64 %numFrames,i64 %n)
  br label %loop
loop:
  %i = phi i64 [0,%packets],[%next,%loop]
  %pos = phi i64 [%start,%packets],[%after,%loop]
  %codes = phi i64 [%obs,%packets],[%sum,%loop]
  %side = phi i64 [%routes,%packets],[%geometry,%loop]
  %body = add i64 %pos,16
  %fits = icmp ule i64 %body,%stop
  call void @require(i1 %fits)
  %header = call i64 @word(i64 %pos)
  %flag = and i64 %header,512
  %moves = icmp ne i64 %flag,0
  %disp = select i1 %moves,i64 4,i64 0
  %lp = add i64 %pos,12
  %size = call i64 @word(i64 %lp)
  %after = add i64 %body,%size
  %within = icmp ule i64 %after,%stop
  %prefixSize = add i64 %disp,4
  %min = add i64 %prefixSize,5
  %enough = icmp uge i64 %size,%min
  %safe = and i1 %within,%enough
  call void @require(i1 %safe)
  %cp = add i64 %pos,8
  call void @integrity(i64 %body,i64 %size,i64 %cp)
  %joint = add i64 %body,%disp
  %bytes = call i64 @word(i64 %joint)
  %expected = add i64 %prefixSize,%bytes
  call void @equal(i64 %size,i64 %expected)
  %sum = add i64 %codes,%bytes
  %geometry = add i64 %side,%disp
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %result,label %loop
result:
  call void @equal(i64 %after,i64 %stop)
  %framing = mul i64 %n,20
  %all = add i64 %meta,%framing
  call void @report(i64 %all,i64 %model,i64 %sum,i64 %geometry,i64 %len,i64 %external)
  ret i32 0
}
