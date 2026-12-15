 ; KAV1 research envelope. One native AA12 stream and one shared KN41
; refinement. Bounds here are specific to the native comparison profile.
@storage = internal global [16777217 x i8] zeroinitializer, align 64
@writeMode = private constant [3 x i8] c"wb\00"
@readMode = private constant [3 x i8] c"rb\00"
@stdoutPath = private constant [12 x i8] c"/dev/stdout\00"
@full = private constant [5 x i8] c"full\00"
@keep = private constant [3 x i8] c"ac\00"
@base = private constant [5 x i8] c"base\00"
@model = private constant [6 x i8] c"model\00"
@mode = private constant [5 x i8] c"mode\00"
declare ptr @fopen(ptr,ptr)
declare i64 @fread(ptr,i64,i64,ptr)
declare i64 @fwrite(ptr,i64,i64,ptr)
declare i32 @fclose(ptr)
declare i32 @ferror(ptr)
declare i32 @strcmp(ptr,ptr)
declare void @exit(i32) noreturn

define internal void @check(i1 %ok) {
  br i1 %ok,label %pass,label %fail
fail:
  call void @exit(i32 2)
  unreachable
pass:
  ret void
}
define internal i64 @read_file(ptr %argv,i64 %slot,i64 %offset) {
  %p = getelementptr ptr,ptr %argv,i64 %slot
  %name = load ptr,ptr %p
  %f = call ptr @fopen(ptr %name,ptr @readMode)
  %open = icmp ne ptr %f,null
  call void @check(i1 %open)
  %room = sub i64 16777217,%offset
  %dst = getelementptr i8,ptr @storage,i64 %offset
  %n = call i64 @fread(ptr %dst,i64 1,i64 %room,ptr %f)
  %err = call i32 @ferror(ptr %f)
  %rc = call i32 @fclose(ptr %f)
  %or = or i32 %err,%rc
  %ok = icmp eq i32 %or,0
  %fit = icmp ult i64 %n,%room
  call void @check(i1 %ok)
  call void @check(i1 %fit)
  ret i64 %n
}
define internal void @emit(ptr %p,i64 %n) {
  %f = call ptr @fopen(ptr @stdoutPath,ptr @writeMode)
  %open = icmp ne ptr %f,null
  call void @check(i1 %open)
  %bytes = call i64 @fwrite(ptr %p,i64 1,i64 %n,ptr %f)
  %rc = call i32 @fclose(ptr %f)
  %ok = icmp eq i32 %rc,0
  %all = icmp eq i64 %bytes,%n
  call void @check(i1 %all)
  call void @check(i1 %ok)
  ret void
}
define internal i64 @word(ptr %p,i64 %index) {
  %addr = getelementptr i32,ptr %p,i64 %index
  %v = load i32,ptr %addr,align 1
  %w = zext i32 %v to i64
  ret i64 %w
}
define internal void @field(i1 %pack,i64 %index,i32 %value) {
  %addr = getelementptr i32,ptr @storage,i64 %index
  br i1 %pack,label %save,label %verify
save:
  store i32 %value,ptr %addr,align 1
  ret void
verify:
  %v = load i32,ptr %addr,align 1
  %same = icmp eq i32 %v,%value
  call void @check(i1 %same)
  ret void
}
define internal i1 @is(ptr %cmd,ptr %name) {
  %cmp = call i32 @strcmp(ptr %cmd,ptr %name)
  %eq = icmp eq i32 %cmp,0
  ret i1 %eq
}
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %enough = icmp sge i32 %argc,3
  call void @check(i1 %enough)
  %slot = getelementptr ptr,ptr %argv,i64 1
  %cmd = load ptr,ptr %slot
  %f = call i1 @is(ptr %cmd,ptr @full)
  %a = call i1 @is(ptr %cmd,ptr @keep)
  %b = call i1 @is(ptr %cmd,ptr @base)
  %m = call i1 @is(ptr %cmd,ptr @model)
  %show = call i1 @is(ptr %cmd,ptr @mode)
  %requested = or i1 %f,%a
  %auto = call i1 @is(ptr %cmd,ptr @choose)
  %pack = or i1 %requested,%auto
  %out = or i1 %b,%m
  %read = or i1 %out,%show
  %known = or i1 %pack,%read
  %basic = select i1 %pack,i32 4,i32 3
  %want = select i1 %auto,i32 7,i32 %basic
  %args = icmp eq i32 %argc,%want
  call void @check(i1 %known)
  call void @check(i1 %args)
  br i1 %pack,label %encode,label %decode
encode:
  %nb = call i64 @read_file(ptr %argv,i64 2,i64 32)
  %start = add i64 %nb,32
  %nk = call i64 @read_file(ptr %argv,i64 3,i64 %start)
  %all = add i64 %start,%nk
  %n32 = trunc i64 %nb to i32
  %flag = zext i1 %a to i32
  call void @field(i1 true,i64 1,i32 32)
  call void @field(i1 true,i64 2,i32 %n32)
  call void @field(i1 true,i64 3,i32 %flag)
  br label %parse
decode:
  %file = call i64 @read_file(ptr %argv,i64 2,i64 0)
  %minimum = icmp uge i64 %file,32
  call void @check(i1 %minimum)
  br label %parse
parse:
  %size = phi i64 [%all,%encode],[%file,%decode]
  call void @field(i1 %pack,i64 0,i32 827736395)
  %h = call i64 @word(ptr @storage,i64 1)
  %atLeast = icmp uge i64 %h,32
  %capped = icmp ule i64 %h,4096
  %inside = icmp ule i64 %h,%size
  call void @check(i1 %atLeast)
  call void @check(i1 %capped)
  call void @check(i1 %inside)
  br label %nextField
nextField:
  %cursor = phi i64 [32,%parse],[%advance,%extension]
  %end = icmp eq i64 %cursor,%h
  br i1 %end,label %body,label %extension
extension:
  %payloadAt = add i64 %cursor,4
  %prefixOk = icmp ule i64 %payloadAt,%h
  call void @check(i1 %prefixOk)
  %recordAt = getelementptr i8,ptr @storage,i64 %cursor
  %tag16 = load i16,ptr %recordAt,align 1
  %optional = icmp sgt i16 %tag16,0
  call void @check(i1 %optional)
  %lengthAt = getelementptr i16,ptr %recordAt,i64 1
  %short = load i16,ptr %lengthAt,align 1
  %length = zext i16 %short to i64
  %advance = add i64 %payloadAt,%length
  %complete = icmp ule i64 %advance,%h
  call void @check(i1 %complete)
  br label %nextField
body:
  %len = call i64 @word(ptr @storage,i64 2)
  %kind = call i64 @word(ptr @storage,i64 3)
  %legal = icmp ule i64 %kind,1
  %big = icmp uge i64 %len,16416
  %off = add i64 %len,%h
  %floor = add i64 %off,16
  %fits = icmp ule i64 %floor,%size
  call void @check(i1 %legal)
  call void @check(i1 %big)
  call void @check(i1 %fits)
  %raw = getelementptr i8,ptr @storage,i64 %h
  %kan = getelementptr i8,ptr @storage,i64 %off
  %remain = sub i64 %size,%off
  %id = call i64 @word(ptr %raw,i64 0)
  %version = call i64 @word(ptr %raw,i64 1)
  %tag = call i64 @word(ptr %kan,i64 0)
  %v1 = icmp eq i64 %id,842088769
  %v2 = icmp eq i64 %version,12
  %v3 = icmp eq i64 %tag,825511499
  call void @check(i1 %v1)
  call void @check(i1 %v2)
  call void @check(i1 %v3)
  %width = call i64 @word(ptr %raw,i64 2)
  %height = call i64 @word(ptr %raw,i64 3)
  %area = mul i64 %width,%height
  %pixels = call i64 @word(ptr %kan,i64 1)
  %same = icmp eq i64 %area,%pixels
  %last = sub i64 %area,1
  %native = icmp ult i64 %last,8294400
  call void @check(i1 %same)
  call void @check(i1 %native)
  call void @field(i1 %pack,i64 4,i32 944915015)
  %ch = call i64 @word(ptr %raw,i64 6)
  %hz = call i64 @word(ptr %raw,i64 5)
  %silent = icmp eq i64 %ch,0
  %none = icmp eq i64 %hz,0
  %track = icmp eq i1 %silent,%none
  call void @check(i1 %track)
  ; S16L means signed little endian PCM. Silence has no format tag.
  %format = select i1 %silent,i32 0,i32 1278619987
  call void @field(i1 %pack,i64 5,i32 %format)
  %kc = call i64 @word(ptr %kan,i64 3)
  %equal = icmp eq i64 %kc,%ch
  %supported = icmp ule i64 %ch,2
  call void @check(i1 %supported)
  call void @check(i1 %equal)
  %mono = icmp eq i64 %ch,1
  %layout = select i1 %mono,i32 1330532173,i32 843665996
  %channels = select i1 %silent,i32 0,i32 %layout
  call void @field(i1 %pack,i64 6,i32 %channels)
  ; Derive native sample frames, including the final audio tail.
  %frames = call i64 @word(ptr %raw,i64 7)
  %numFrames = call i64 @word(ptr %kan,i64 2)
  %fps = call i64 @word(ptr %raw,i64 4)
  %hasRate = icmp ne i64 %fps,0
  %matches = icmp eq i64 %numFrames,%frames
  %nm = sub i64 %frames,1
  %valid = icmp ult i64 %nm,303
  call void @check(i1 %hasRate)
  call void @check(i1 %matches)
  call void @check(i1 %valid)
  %extra = mul i64 %ch,144
  %header = add i64 %extra,520
  %payload = mul i64 %frames,3
  %expected = add i64 %header,%payload
  %lengthOk = icmp eq i64 %remain,%expected
  call void @check(i1 %lengthOk)
  %extent = getelementptr i8,ptr %kan,i64 %header
  %divisor = select i1 %silent,i64 1,i64 %ch
  %twice = mul i64 %frames,2
  %split = udiv i64 %twice,3
  br label %duration
duration:
  %i = phi i64 [0,%body],[%next,%duration]
  %acc = phi i64 [0,%body],[%sum,%duration]
  %total = phi i64 [0,%body],[%prefix,%duration]
  %ptr = getelementptr i16,ptr %extent,i64 %i
  %s16 = load i16,ptr %ptr,align 1
  %s = zext i16 %s16 to i64
  %r = urem i64 %s,%divisor
  %aligned = icmp eq i64 %r,0
  %zero = icmp eq i64 %s,0
  %consistent = icmp eq i1 %zero,%silent
  %bounded = icmp ule i64 %s,8192
  call void @check(i1 %aligned)
  call void @check(i1 %consistent)
  call void @check(i1 %bounded)
  %sum = add i64 %acc,%s
  %early = icmp ult i64 %i,%split
  %prefix = select i1 %early,i64 %sum,i64 %total
  %next = add i64 %i,1
  %finished = icmp eq i64 %next,%frames
  br i1 %finished,label %record,label %duration
record:
  %perChannel = udiv i64 %sum,%divisor
  %count32 = trunc i64 %perChannel to i32
  call void @field(i1 %pack,i64 7,i32 %count32)
  br i1 %pack,label %write,label %extract
write:
  br i1 %auto,label %chooseMode,label %direct
chooseMode:
  %nonempty = icmp ne i64 %split,0
  call void @check(i1 %nonempty)
  call void @pick(ptr %argv,i64 %size,ptr %raw,i64 %len,i64 %sum,i64 %prefix)
  ret i32 0
direct:
  call void @emit(ptr @storage,i64 %size)
  ret i32 0
extract:
  %ac = icmp eq i64 %kind,1
  %text = select i1 %ac,ptr @keep,ptr @full
  %count = select i1 %ac,i64 2,i64 4
  %data = select i1 %b,ptr %raw,ptr %kan
  %n = select i1 %b,i64 %len,i64 %remain
  %src = select i1 %show,ptr %text,ptr %data
  %bytes = select i1 %show,i64 %count,i64 %n
  call void @emit(ptr %src,i64 %bytes)
  ret i32 0
}

; Read six prefix means (base, full, contrast preserving) in VMAF, NEG
; order. The caller binds them to the same base, words and checkpoint.
@choose = private constant [7 x i8] c"choose\00"
@metricFmt = private constant [4 x i8] c"%lf\00"
@pcmTrial = internal global [3 x [2482177 x i16]] zeroinitializer
declare i32 @scanf(ptr,...)
declare i32 @getchar()
define internal double @score() {
  %p = alloca double
  %n = call i32 (ptr,...) @scanf(ptr @metricFmt,ptr %p)
  %read = icmp eq i32 %n,1
  call void @check(i1 %read)
  %v = load double,ptr %p
  %lo = fcmp oge double %v,0.0
  %hi = fcmp ole double %v,100.0
  %ok = and i1 %lo,%hi
  call void @check(i1 %ok)
  ret double %v
}
define internal double @gain(double %v,double %g) {
  %a = call double @score()
  %b = call double @score()
  %x = fsub double %a,%v
  %y = fsub double %b,%g
  %less = fcmp olt double %x,%y
  %weak = select i1 %less,double %x,double %y
  ret double %weak
}
define internal ptr @pcm_file(ptr %argv,i64 %index,i64 %n) {
  %at = add i64 %index,4
  %p = getelementptr ptr,ptr %argv,i64 %at
  %name = load ptr,ptr %p
  %f = call ptr @fopen(ptr %name,ptr @readMode)
  %ok = icmp ne ptr %f,null
  call void @check(i1 %ok)
  %dst = getelementptr [2482177 x i16],ptr @pcmTrial,i64 %index
  %bytes = mul i64 %n,2
  %room = add i64 %bytes,1
  %got = call i64 @fread(ptr %dst,i64 1,i64 %room,ptr %f)
  %err = call i32 @ferror(ptr %f)
  %rc = call i32 @fclose(ptr %f)
  %or = or i32 %err,%rc
  %clean = icmp eq i32 %or,0
  %exact = icmp eq i64 %got,%bytes
  call void @check(i1 %clean)
  call void @check(i1 %exact)
  ret ptr %dst
}
define internal i64 @error2(ptr %pcm,i64 %i,i64 %target) {
  %p = getelementptr i16,ptr %pcm,i64 %i
  %v = load i16,ptr %p
  %x = sext i16 %v to i64
  %d = sub i64 %x,%target
  %square = mul i64 %d,%d
  ret i64 %square
}
define internal i1 @audio_safe(ptr %argv,i64 %n,i64 %prefix) {
entry:
  %src = call ptr @pcm_file(ptr %argv,i64 0,i64 %n)
  %base = call ptr @pcm_file(ptr %argv,i64 1,i64 %n)
  %test = call ptr @pcm_file(ptr %argv,i64 2,i64 %n)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%sample]
  %a = phi i64 [0,%entry],[%an,%sample]
  %b = phi i64 [0,%entry],[%bn,%sample]
  %done = icmp eq i64 %i,%prefix
  br i1 %done,label %end,label %sample
sample:
  %p = getelementptr i16,ptr %src,i64 %i
  %v = load i16,ptr %p
  %x = sext i16 %v to i64
  %ref = call i64 @error2(ptr %base,i64 %i,i64 %x)
  %alt = call i64 @error2(ptr %test,i64 %i,i64 %x)
  %an = add i64 %a,%ref
  %bn = add i64 %b,%alt
  %next = add i64 %i,1
  br label %loop
end:
  %safe = icmp ule i64 %b,%a
  ret i1 %safe
}
define internal void @pick(ptr %argv,i64 %size,ptr %raw,i64 %len,i64 %samples,i64 %prefix) {
entry:
  %v = call double @score()
  %g = call double @score()
  %fullGain = call double @gain(double %v,double %g)
  %keepGain = call double @gain(double %v,double %g)
  br label %tail
tail:
  %c = call i32 @getchar()
  %space = icmp eq i32 %c,32
  %lf = icmp eq i32 %c,10
  %ws = or i1 %space,%lf
  br i1 %ws,label %tail,label %decide
decide:
  %end = icmp eq i32 %c,-1
  call void @check(i1 %end)
  %audio = call i1 @audio_safe(ptr %argv,i64 %samples,i64 %prefix)
  %ac = fcmp oge double %keepGain,%fullGain
  %gain = select i1 %ac,double %keepGain,double %fullGain
  %better = fcmp ogt double %gain,0.0
  %extra = sub i64 %size,%len
  %scaled = mul i64 %extra,50
  %fits = icmp ule i64 %scaled,%len
  %eligible = and i1 %audio,%fits
  %accept = and i1 %eligible,%better
  br i1 %accept,label %pack,label %pass
pack:
  %mode = zext i1 %ac to i32
  call void @field(i1 true,i64 3,i32 %mode)
  call void @emit(ptr @storage,i64 %size)
  ret void
pass:
  call void @emit(ptr %raw,i64 %len)
  ret void
}
