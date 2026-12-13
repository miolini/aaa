 ; Entropy transcode test, no player or public format change. Recreate
; original symbols using only decoded history and the prior stream, then
; compare the regenerated legacy bytes to the input after each packet.
@reverse = internal global i1 false
@state = internal global [57 x float] zeroinitializer, align 16
@tail = internal global i1 false
@encoder = internal global [64 x i8] zeroinitializer, align 16
@alt = internal global [16777224 x i8] zeroinitializer, align 16
@.sizes = private constant [18 x i8] c"SPLINE %lld %lld\0A\00"
declare i32 @dprintf(i32, ptr, ...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
declare i1 @replay_tensor(ptr, i64, i1, i16)
declare void @rc_enc_init(ptr, ptr, i64)
declare void @rc_enc_bit_neural(ptr, i32, i32)
declare void @rc_enc_bypass(ptr, i32)
declare i64 @rc_enc_finish(ptr)
declare i32 @rc_dec_bit_neural(ptr, i32)
declare i32 @rc_dec_bypass(ptr)
declare i32 @prior_spline(ptr, i32, i32, i32)

define i32 @bridge_bypass(ptr %rc) {
  %bit = call i32 @rc_dec_bypass(ptr %rc)
  call void @rc_enc_bypass(ptr @encoder, i32 %bit)
  ret i32 %bit
}

define i32 @bridge(ptr %rc, i32 %base, i32 %role) {
  ; The first unary continuation and rarer subsequent continuations
  ; have different conditional priors. Share their edges across scales.
  %token = icmp eq i32 %role, 1
  %enabled = load i1, ptr @tail
  %unary = icmp uge i32 %role, 3
  %calibrate = and i1 %enabled, %unary
  %active = or i1 %token, %calibrate
  br i1 %active, label %adapt, label %fixed
fixed:
  %v = call i32 @rc_dec_bit_neural(ptr %rc, i32 %base)
  call void @rc_enc_bit_neural(ptr @encoder, i32 %base, i32 %v)
  ret i32 %v
adapt:
  %first = icmp eq i32 %role, 3
  %offset = select i1 %first, i64 19, i64 38
  %index = select i1 %calibrate, i64 %offset, i64 0
  %edge = getelementptr float, ptr @state, i64 %index
  %learned = call i32 @prior_spline(ptr %edge, i32 %base, i32 -1, i32 0)
  %back = load i1, ptr @reverse
  %read = select i1 %back, i32 %learned, i32 %base
  %write = select i1 %back, i32 %base, i32 %learned
  %bit = call i32 @rc_dec_bit_neural(ptr %rc, i32 %read)
  call void @rc_enc_bit_neural(ptr @encoder, i32 %write, i32 %bit)
  call i32 @prior_spline(ptr %edge, i32 %base, i32 %bit, i32 %learned)
  ret i32 %bit
}


; A private revision separates the experimental prior from AA12 playback.
@pack_tail = private constant [10 x i8] c"pack-tail\00"
@header = global i128 0, align 16
@output = internal global ptr null
@pack = private constant [5 x i8] c"pack\00"
@unpack = private constant [7 x i8] c"unpack\00"
@mode = private constant [4 x i8] c"wbx\00"
declare i1 @setup(ptr)
declare i32 @aaa_walk_packets(ptr, ptr, ptr)
declare i32 @aaa_checksum32(ptr, i64)
declare i32 @strcmp(ptr, ptr)
declare ptr @fopen(ptr, ptr)
declare i32 @fclose(ptr)
declare i32 @remove(ptr)
declare i64 @fwrite(ptr, i64, i64, ptr)
declare void @free(ptr)
@storage = external global ptr

define internal i1 @prepare(ptr %buf) {
  %ok = call i1 @setup(ptr %buf)
  br i1 %ok, label %copy, label %bad
copy:
  %v = getelementptr i32, ptr %buf, i64 1
  %back = load i1, ptr @reverse
  %extended = load i1, ptr @tail
  %codec = select i1 %extended, i32 1263538178, i32 1263538177
  %new = select i1 %back, i32 12, i32 %codec
  store i32 %new, ptr %v
  %file = load ptr, ptr @output
  %n = call i64 @fwrite(ptr %buf, i64 1, i64 16416, ptr %file)
  %full = icmp eq i64 %n, 16416
  ret i1 %full
bad:
  ret i1 false
}

define i1 @audit(ptr %data, i64 %len, i1 %key, i16 %af) {
  call void @llvm.memset.p0.i64(ptr @state, i8 0, i64 228, i1 false)
  %dest = getelementptr i8, ptr @alt, i64 8
  call void @rc_enc_init(ptr @encoder, ptr %dest, i64 16777216)
  %ok = call i1 @replay_tensor(ptr %data, i64 %len, i1 %key, i16 %af)
  %bytes = call i64 @rc_enc_finish(ptr @encoder)
  %flagp = getelementptr i8, ptr @header, i64 1
  %flags = load i8, ptr %flagp
  %flow = and i8 %flags, 2
  %warp = icmp ne i8 %flow, 0
  %prefix = select i1 %warp, i64 8, i64 4
  %size = add i64 %bytes, %prefix
  %fits = icmp ule i64 %size, 16777200
  %valid = and i1 %ok, %fits
  br i1 %valid, label %copy, label %fail
copy:
  %offset = sub i64 0, %prefix
  %body = getelementptr i8, ptr %dest, i64 %offset
  br i1 %warp, label %motion, label %seal
motion:
  %src = getelementptr i8, ptr %data, i64 -8
  %word = load i32, ptr %src, align 1
  store i32 %word, ptr %body
  br label %seal
seal:
  %length = getelementptr i32, ptr %dest, i64 -1
  %n = trunc i64 %bytes to i32
  store i32 %n, ptr %length
  %hash = call i32 @aaa_checksum32(ptr %body, i64 %size)
  %hp = getelementptr i32, ptr @header, i64 2
  %sp = getelementptr i32, ptr @header, i64 3
  %s = trunc i64 %size to i32
  store i32 %hash, ptr %hp
  store i32 %s, ptr %sp
  %file = load ptr, ptr @output
  %a = call i64 @fwrite(ptr @header, i64 1, i64 16, ptr %file)
  %b = call i64 @fwrite(ptr %body, i64 1, i64 %size, ptr %file)
  %h = icmp eq i64 %a, 16
  %p = icmp eq i64 %b, %size
  %both = and i1 %h, %p
  br i1 %both, label %report, label %fail
report:
  %rc = call i32 (i32, ptr, ...) @dprintf(i32 1, ptr @.sizes, i64 %len, i64 %bytes)
  %printed = icmp sgt i32 %rc, 0
  ret i1 %printed
fail:
  ret i1 false
}

define i32 @main(i32 %argc, ptr %argv) {
  %ok = icmp eq i32 %argc, 4
  br i1 %ok, label %args, label %usage
args:
  %mp = getelementptr ptr, ptr %argv, i64 1
  %ip = getelementptr ptr, ptr %argv, i64 2
  %op = getelementptr ptr, ptr %argv, i64 3
  %m = load ptr, ptr %mp
  %src = load ptr, ptr %ip
  %dst = load ptr, ptr %op
  %a = call i32 @strcmp(ptr %m, ptr @pack)
  %b = call i32 @strcmp(ptr %m, ptr @unpack)
  %c = call i32 @strcmp(ptr %m, ptr @pack_tail)
  %basic = icmp eq i32 %a, 0
  %extended = icmp eq i32 %c, 0
  store i1 %extended, ptr @tail
  %forward = or i1 %basic, %extended
  %back = icmp eq i32 %b, 0
  %valid = or i1 %forward, %back
  br i1 %valid, label %open, label %usage
open:
  store i1 %back, ptr @reverse
  %out = call ptr @fopen(ptr %dst, ptr @mode)
  %have = icmp ne ptr %out, null
  br i1 %have, label %run, label %usage
run:
  store ptr %out, ptr @output
  %result = call i32 @aaa_walk_packets(ptr %src, ptr @prepare, ptr @audit)
  %scratch = load ptr, ptr @storage
  call void @free(ptr %scratch)
  %closed = call i32 @fclose(ptr %out)
  %errors = or i32 %result, %closed
  %good = icmp eq i32 %errors, 0
  br i1 %good, label %success, label %fail
success:
  ret i32 0
fail:
  call i32 @remove(ptr %dst)
  ret i32 1
usage:
  ret i32 2
}

define i1 @check_version(i32 %version) {
  %back = load i1, ptr @reverse
  br i1 %back, label %input, label %source
input:
  %basic = icmp eq i32 %version, 1263538177
  %extended = icmp eq i32 %version, 1263538178
  store i1 %extended, ptr @tail
  %valid = or i1 %basic, %extended
  ret i1 %valid
source:
  %legacy = icmp eq i32 %version, 12
  ret i1 %legacy
}
