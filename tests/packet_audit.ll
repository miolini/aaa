; Audit complete native AA12 corpus streams. Arguments are the stream and
; optionally its original interleaved PCM. Only print records for valid packets.
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @fgetc(ptr)
declare i32 @ferror(ptr)
declare i32 @fclose(ptr)
declare i32 @fseek(ptr, i64, i32)
declare i64 @ftell(ptr)
declare i64 @llvm.umin.i64(i64, i64)
declare i64 @llvm.umax.i64(i64, i64)
declare i32 @printf(ptr, ...)
declare i32 @aaa_checksum32(ptr, i64)
@rb = private constant [3 x i8] c"rb\00"
@row = private constant [19 x i8] c"%u\09%u\09%u\09%u\09%u\09%d\0A\00"
@buf = private global [16777216 x i8] zeroinitializer, align 16
@pcm = private global [8192 x i16] zeroinitializer, align 16

define private i1 @ended(ptr %file) {
  %x = call i32 @fgetc(ptr %file)
  %e = call i32 @ferror(ptr %file)
  %end = icmp slt i32 %x, 0
  %ok = icmp eq i32 %e, 0
  %both = and i1 %end, %ok
  ret i1 %both
}

@indexfmt = private constant [36 x i8] c"%u %lld %u %u %u %lld %u %lld %lld\0A\00"
@flag_index = private constant [8 x i8] c"--index\00"
declare i32 @strcmp(ptr,ptr)
declare i32 @fflush(ptr)

define private i1 @scan(ptr %f, ptr %a, i1 %indexing) {
entry:
  %n = call i64 @fread(ptr @buf, i64 1, i64 16416, ptr %f)
  %full = icmp eq i64 %n, 16416
  br i1 %full, label %model, label %fail
model:
  %magic = load i32, ptr @buf
  %ver = load i32, ptr getelementptr (i32, ptr @buf, i64 1)
  %fps = load i32, ptr getelementptr (i32, ptr @buf, i64 4)
  %channels = load i32, ptr getelementptr (i32, ptr @buf, i64 6)
  %frames = load i32, ptr getelementptr (i32, ptr @buf, i64 7)
  %id = icmp eq i32 %magic, 842088769
  %v = icmp eq i32 %ver, 12
  %clock = icmp eq i32 %fps, 30
  %external = icmp ne ptr %a, null
  %has = icmp ne i32 %channels, 0
  %sound = select i1 %indexing,i1 %has,i1 %external
  %channelMatch = icmp eq i1 %sound, %has
  %known = icmp ule i32 %channels, 2
  %nonempty = icmp ugt i32 %frames, 0
  %aa = and i1 %id, %v
  %ab = and i1 %aa, %clock
  %ac = and i1 %ab, %channelMatch
  %ad = and i1 %ac, %known
  %ok = and i1 %ad, %nonempty
  br i1 %ok, label %track, label %fail
track:
  %hz = load i32, ptr getelementptr (i32, ptr @buf, i64 5)
  %nom32 = udiv i32 %hz, 30
  %nominal = zext i32 %nom32 to i64
  %nf = zext i32 %frames to i64
  br i1 %indexing,label %local,label %source
local:
  %width = load i32,ptr getelementptr (i32,ptr @buf,i64 2)
  %height = load i32,ptr getelementptr (i32,ptr @buf,i64 3)
  %w = add i32 %width,-1
  %h = add i32 %height,-1
  %wok = icmp ult i32 %w,8192
  %hok = icmp ult i32 %h,8192
  %dims = or i32 %width,%height
  %bits8 = and i32 %dims,7
  %grid = icmp eq i32 %bits8,0
  %bounded = and i1 %wok,%hok
  %shape = and i1 %grid,%bounded
  %deltaHz = sub i32 %hz,30
  %hzOk = icmp ule i32 %deltaHz,122850
  %absent = icmp eq i32 %hz,0
  %rateOk = select i1 %has,i1 %hzOk,i1 %absent
  %legal = and i1 %shape,%rateOk
  br i1 %legal,label %coeff,label %fail
coeff:
  %knot = phi i64 [8,%local],[%kn,%finite]
  %slot = getelementptr i32,ptr @buf,i64 %knot
  %word = load i32,ptr %slot
  %mag = and i32 %word,2147483647
  %real = icmp ult i32 %mag,2139095040
  br i1 %real,label %finite,label %fail
finite:
  %kn = add i64 %knot,1
  %endmodel = icmp eq i64 %kn,4104
  br i1 %endmodel,label %packet,label %coeff
source:
  br i1 %sound, label %seek, label %missing
missing:
  %no_clock = icmp eq i32 %hz, 0
  br i1 %no_clock, label %packet, label %fail
seek:
  %seekend = call i32 @fseek(ptr %a, i64 0, i32 2)
  %length = call i64 @ftell(ptr %a)
  %seekstart = call i32 @fseek(ptr %a, i64 0, i32 0)
  %status = or i32 %seekend, %seekstart
  %seekable = icmp eq i32 %status, 0
  %ch = zext i32 %channels to i64
  %stride = shl i64 %ch, 1
  %pairs = udiv i64 %length, %stride
  %part = urem i64 %length, %stride
  %complete_sample = icmp eq i64 %part, 0
  %max_pairs = shl i64 %nf, 12
  %fits_ref = icmp ule i64 %pairs, %max_pairs
  %rate_offset = sub i32 %hz, 30
  %native_rate = icmp ule i32 %rate_offset, 122850
  %valid_size = and i1 %complete_sample, %fits_ref
  %valid_ref = and i1 %seekable, %native_rate
  %ready = and i1 %valid_size, %valid_ref
  br i1 %ready, label %packet, label %fail
packet:
  %cursor = phi i64 [16416,%finite],[16416,%missing],[16416,%seek],[%stop,%advance]
  %sample0 = phi i64 [0,%finite],[0,%missing],[0,%seek],[%sample1,%advance]
  %lastKey = phi i32 [0,%finite],[0,%missing],[0,%seek],[%anchor,%advance]
  %lastPos = phi i64 [0,%finite],[0,%missing],[0,%seek],[%base,%advance]
  %lastPcm = phi i64 [0,%finite],[0,%missing],[0,%seek],[%pcmBase,%advance]
  %i = phi i32 [0,%finite], [0, %missing], [0, %seek], [%next, %advance]
  %remaining = phi i64 [0,%finite], [0, %missing], [%pairs, %seek], [%after, %advance]
  %got = call i64 @fread(ptr @buf, i64 1, i64 16, ptr %f)
  %complete = icmp eq i64 %got, 16
  br i1 %complete, label %parse, label %fail
parse:
  %type = load i8, ptr @buf
  %flags = load i8, ptr getelementptr (i8, ptr @buf, i64 1)
  %q = load i16, ptr getelementptr (i16, ptr @buf, i64 1)
  %reserved = load i16, ptr getelementptr (i16, ptr @buf, i64 2)
  %af = load i16, ptr getelementptr (i16, ptr @buf, i64 3)
  %expected = load i32, ptr getelementptr (i32, ptr @buf, i64 2)
  %bytes = load i32, ptr getelementptr (i32, ptr @buf, i64 3)
  %size = zext i32 %bytes to i64
  %min = icmp uge i32 %bytes, 4
  %cap = icmp ule i32 %bytes, 16777200
  %knownType = icmp ule i8 %type, 1
  %key = icmp eq i8 %type, 0
  %later = icmp ne i32 %i, 0
  %initial = or i1 %later, %key
  %step = icmp ne i16 %q, 0
  %joint = icmp eq i16 %reserved, 0
  %bound = icmp ule i16 %af, 4096
  %low = and i16 %af, 7
  %aligned = icmp eq i16 %low, 0
  %flag = and i8 %flags, 161
  %required = select i1 %sound, i8 161, i8 0
  %flagOk = icmp eq i8 %flag, %required
  %padding = and i8 %flags, 28
  %trim = lshr i8 %padding, 2
  %drop = zext i8 %trim to i16
  %actual = sub i16 %af, %drop
  %count = zext i16 %actual to i32
  %proper = icmp ult i16 %drop, %af
  %none = or i16 %af, %drop
  %empty = icmp eq i16 %none, 0
  %samples = select i1 %sound, i1 %proper, i1 %empty
  %b0 = and i1 %min, %cap
  %refPart = and i8 %flags, 64
  %refSet = icmp ne i8 %refPart, 0
  %coding = icmp eq i1 %refSet, %key
  %allowed = and i1 %knownType, %coding
  %flowFlag = and i8 %flags, 2
  %moves = icmp ne i8 %flowFlag, 0
  %invalidWarp = and i1 %key, %moves
  %hasHistory = xor i1 %invalidWarp, true
  %sequence = and i1 %initial, %hasHistory
  %b1 = and i1 %allowed, %sequence
  %b2 = and i1 %step, %joint
  %b3 = and i1 %bound, %aligned
  %b4 = and i1 %flagOk, %samples
  %c0 = and i1 %b0, %b1
  %c1 = and i1 %b2, %b3
  %c2 = and i1 %c0, %c1
  %valid = and i1 %c2, %b4
  br i1 %valid, label %read, label %fail
read:
  %len = call i64 @fread(ptr @buf, i64 1, i64 %size, ptr %f)
  %all = icmp eq i64 %len, %size
  br i1 %all, label %check, label %fail
check:
  %hash = call i32 @aaa_checksum32(ptr @buf, i64 %size)
  %same = icmp eq i32 %hash, %expected
  %st = and i8 %flags, 2
  %warp = icmp ne i8 %st, 0
  %offset = select i1 %warp, i64 4, i64 0
  %prefix = add i64 %offset, 4
  %enough = icmp uge i64 %size, %prefix
  %fits = and i1 %same, %enough
  br i1 %fits, label %prefix_check, label %fail
prefix_check:
  %p = getelementptr i8, ptr @buf, i64 %offset
  %jointBytes = load i32, ptr %p
  %jb = zext i32 %jointBytes to i64
  %payload = add i64 %prefix, %jb
  %exact = icmp eq i64 %payload, %size
  ; The encoder emits an initial cache byte followed by four code bytes.
  %seeded = icmp uge i64 %jb, 5
  %completeCode = and i1 %exact, %seeded
  br i1 %completeCode, label %leader, label %fail
leader:
  %firstCode = getelementptr i8, ptr %p, i64 4
  %leaderByte = load i8, ptr %firstCode
  %canonical = icmp eq i8 %leaderByte, 0
  br i1 %canonical, label %measure, label %fail
measure:
  ; Reconstruct the count from source length and future capacity.
  ; Opposite trim changes must not cancel out at the end of the file.
  %index = zext i32 %i to i64
  %left = sub i64 %nf, %index
  %future = sub i64 %left, 1
  %room = shl i64 %future, 12
  %reserve = call i64 @llvm.umin.i64(i64 %room, i64 %remaining)
  %minimum = sub i64 %remaining, %reserve
  %want = call i64 @llvm.umax.i64(i64 %minimum, i64 %nominal)
  %take = call i64 @llvm.umin.i64(i64 %want, i64 %remaining)
  %after = sub i64 %remaining, %take
  %received = zext i32 %count to i64
  %ontime = icmp eq i64 %received, %take
  %accept = or i1 %indexing,%ontime
  br i1 %accept, label %matched, label %fail
matched:
  br i1 %external, label %audio, label %report
audio:
  %nc = mul i32 %count, %channels
  %ns = zext i32 %nc to i64
  %need = shl i64 %ns, 1
  %nr = call i64 @fread(ptr @pcm, i64 1, i64 %need, ptr %a)
  %readAll = icmp eq i64 %nr, %need
  br i1 %readAll, label %sample, label %fail
sample:
  %j = phi i64 [0, %audio], [%inc, %sample]
  %bits = phi i16 [0, %audio], [%any, %sample]
  %addr = getelementptr i16, ptr @pcm, i64 %j
  %x = load i16, ptr %addr
  %any = or i16 %bits, %x
  %inc = add i64 %j, 1
  %done = icmp eq i64 %inc, %ns
  br i1 %done, label %classify, label %sample
classify:
  %zero = icmp eq i16 %any, 0
  %silent = zext i1 %zero to i32
  br label %report
report:
  %silence = phi i32 [-1, %matched], [%silent, %classify]
  %reset = zext i1 %key to i32
  %quant = zext i16 %q to i32
  %total = add i32 %bytes, 16
  %anchor = select i1 %key,i32 %i,i32 %lastKey
  %base = select i1 %key,i64 %cursor,i64 %lastPos
  %pcmBase = select i1 %key,i64 %sample0,i64 %lastPcm
  %length64 = zext i32 %total to i64
  %stop = add i64 %cursor,%length64
  %sample1 = add i64 %sample0,%received
  br i1 %indexing,label %emit,label %audit
emit:
  %indexed = call i32 (ptr,...) @printf(ptr @indexfmt,i32 %i,i64 %cursor,i32 %total,i32 %reset,i32 %count,i64 %sample0,i32 %anchor,i64 %base,i64 %pcmBase)
  br label %advance
audit:
  %written = call i32 (ptr, ...) @printf(ptr @row, i32 %i, i32 %total, i32 %reset, i32 %quant, i32 %count, i32 %silence)
  br label %advance
advance:
  %result = phi i32 [%written,%audit],[%indexed,%emit]
  %sent = icmp sgt i32 %result,0
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %frames
  %continue = and i1 %sent,%more
  br i1 %continue, label %packet, label %finish
finish:
  %doneReading = call i1 @ended(ptr %f)
  %flushed = call i32 @fflush(ptr null)
  %success = icmp eq i32 %flushed,0
  %outOk = and i1 %sent,%success
  %tail = and i1 %outOk,%doneReading
  br i1 %external, label %audio_end, label %noaudio
audio_end:
  %pcmEnd = call i1 @ended(ptr %a)
  %both = and i1 %pcmEnd, %tail
  ret i1 %both
noaudio:
  ret i1 %tail
fail:
  ret i1 false
}

define i32 @main(i32 %argc, ptr %argv) {
  %simple = icmp eq i32 %argc, 2
  %extra = icmp eq i32 %argc, 3
  %allowed = or i1 %simple, %extra
  br i1 %allowed, label %open, label %bad
open:
  %p = getelementptr ptr, ptr %argv, i64 1
  %name = load ptr, ptr %p
  %matchArg = call i32 @strcmp(ptr %name,ptr @flag_index)
  %flagArg = icmp eq i32 %matchArg,0
  %indexing = and i1 %extra,%flagArg
  %ordinary = xor i1 %indexing,true
  %audio = and i1 %extra,%ordinary
  %idx = select i1 %indexing,i64 2,i64 1
  %sp = getelementptr ptr,ptr %argv,i64 %idx
  %stream = load ptr,ptr %sp
  %f = call ptr @fopen(ptr %stream, ptr @rb)
  %exists = icmp ne ptr %f, null
  br i1 %exists, label %choose, label %bad
choose:
  br i1 %audio, label %pcm_open, label %run
pcm_open:
  %ref = getelementptr ptr, ptr %argv, i64 2
  %name2 = load ptr, ptr %ref
  %file = call ptr @fopen(ptr %name2, ptr @rb)
  %present = icmp ne ptr %file, null
  br i1 %present, label %run, label %close
run:
  %a = phi ptr [null, %choose], [%file, %pcm_open]
  %ok = call i1 @scan(ptr %f, ptr %a,i1 %indexing)
  br i1 %audio, label %close_audio, label %close
close_audio:
  %ca = call i32 @fclose(ptr %a)
  br label %close
close:
  %result = phi i1 [false, %pcm_open], [%ok, %run], [%ok, %close_audio]
  %cf = call i32 @fclose(ptr %f)
  %status = select i1 %result, i32 0, i32 1
  ret i32 %status
bad:
  ret i32 1
}
