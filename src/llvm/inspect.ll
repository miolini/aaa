; Inspect the encoded model, without instantiating a decoder or reading
; the current training checkpoint. AA12 stores no training revision ID.
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @fclose(ptr)
declare i32 @printf(ptr, ...)
declare i32 @aaa_checksum32(ptr, i64)
@rb = private constant [3 x i8] c"rb\00"
@kan = private constant [8 x i8] c"enabled\00"
@base = private constant [9 x i8] c"disabled\00"
@.model = private constant [86 x i8] c"AA12 revision %u, embedded model 4096 f32, RGB spline marker %s, model checksum %08x\0A\00"

@.support = private constant [117 x i8] c"Active KAN coefficients: RGB analysis %lld/24, PCM analysis %lld/20, RGB synthesis %lld/144, PCM synthesis %lld/120\0A\00"
; Count structural support. Exclude both signed zeros, NaNs and infinities.
define private i64 @support(ptr %model, i64 %first, i64 %end, i1 %enabled) {
entry:
  br i1 %enabled, label %scan, label %inactive
inactive:
  ret i64 0
scan:
  %i = phi i64 [%first, %entry], [%next, %scan]
  %sum = phi i64 [0, %entry], [%total, %scan]
  %pos = getelementptr i32, ptr %model, i64 %i
  %word = load i32, ptr %pos
  %mag = and i32 %word, 2147483647
  %index = sub i32 %mag, 1
  %used = icmp ult i32 %index, 2139095039
  %inc = zext i1 %used to i64
  %total = add i64 %sum, %inc
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, %end
  br i1 %more, label %scan, label %done
done:
  ret i64 %total
}

@short_header = private constant [45 x i8] c"Incomplete stream header (%llu of 32 bytes)\0A\00"
@short_model = private constant [45 x i8] c"Incomplete AA12 model (%llu of 16384 bytes)\0A\00"
declare i32 @ferror(ptr)

; Diagnose a short read only after checking for an I/O failure. A
; foreign header is not evidence of a truncated AA12 model.
define private i1 @read_model_prefix(ptr %file, ptr %buf) {
entry:
  %n = call i64 @fread(ptr %buf, i64 1, i64 16416, ptr %file)
  %full = icmp eq i64 %n, 16416
  br i1 %full, label %done, label %partial
partial:
  %err = call i32 @ferror(ptr %file)
  %clean = icmp eq i32 %err, 0
  br i1 %clean, label %classify, label %done
classify:
  %complete = icmp uge i64 %n, 32
  br i1 %complete, label %check, label %header
header:
  call i32 (ptr, ...) @printf(ptr @short_header, i64 %n)
  br label %done
check:
  %magic = load i32, ptr %buf, align 1
  %vp = getelementptr i8, ptr %buf, i64 4
  %v = load i32, ptr %vp, align 1
  %current = icmp eq i32 %v, 12
  %aa = icmp eq i32 %magic, 842088769
  %valid = and i1 %aa, %current
  br i1 %valid, label %model, label %done
model:
  %bytes = sub i64 %n, 32
  call i32 (ptr, ...) @printf(ptr @short_model, i64 %bytes)
  br label %done
done:
  ret i1 %full
}

define i32 @aaa_inspect(ptr %path) {
entry:
  %buf = alloca [16416 x i8], align 16
  %file = call ptr @fopen(ptr %path, ptr @rb)
  %ok = icmp ne ptr %file, null
  br i1 %ok, label %read, label %fail
read:
  %full = call i1 @read_model_prefix(ptr %file, ptr %buf)
  br i1 %full, label %check, label %reject
check:
  %magic = load i32, ptr %buf
  %vp = getelementptr i32, ptr %buf, i64 1
  %version = load i32, ptr %vp
  %family = icmp eq i32 %magic, 842088769
  %current = icmp eq i32 %version, 12
  %valid = and i1 %family, %current
  br i1 %valid, label %model, label %reject
model:
  %weights = getelementptr i8, ptr %buf, i64 32
  %tagp = getelementptr float, ptr %weights, i64 3455
  %tag = load float, ptr %tagp
  %enabled = fcmp oeq float %tag, -1234.5
  %name = select i1 %enabled, ptr @kan, ptr @base
  %hash = call i32 @aaa_checksum32(ptr %weights, i64 16384)
  %printed = call i32 (ptr, ...) @printf(ptr @.model, i32 %version, ptr %name, i32 %hash)
  %chp = getelementptr i32, ptr %buf, i64 6
  %channels = load i32, ptr %chp
  %index = sub i32 %channels, 1
  %sound = icmp ult i32 %index, 2
  %audio = and i1 %enabled, %sound
  %va = call i64 @support(ptr %weights, i64 3400, i64 3424, i1 %enabled)
  %aa = call i64 @support(ptr %weights, i64 3424, i64 3444, i1 %audio)
  %vs = call i64 @support(ptr %weights, i64 3456, i64 3600, i1 %enabled)
  %as = call i64 @support(ptr %weights, i64 3840, i64 3960, i1 %audio)
  %counts = call i32 (ptr, ...) @printf(ptr @.support, i64 %va, i64 %aa, i64 %vs, i64 %as)
  %closed = call i32 @fclose(ptr %file)
  %writes = or i32 %counts, %printed
  %error = icmp slt i32 %writes, 0
  %close_error = icmp ne i32 %closed, 0
  %bad = or i1 %error, %close_error
  %result = zext i1 %bad to i32
  ret i32 %result
reject:
  call i32 @fclose(ptr %file)
  br label %fail
fail:
  ret i32 1
}

; Header and payload accounting without pixel reconstruction. Kept separate
; from the PCM audit fixture so this also works without the source files.
declare ptr @realloc(ptr, i64)
declare void @free(ptr)
@.packets = private constant [115 x i8] c"AA12 packets %lld, references %lld, total bytes %lld, peak packet bytes %lld, PCM frames %lld, saturated Q12 %lld\0A\00"

declare i32 @dprintf(i32, ptr, ...)
@.invalid_packet = private constant [26 x i8] c"AA12 invalid packet %lld\0A\00"
@.invalid_weight = private constant [33 x i8] c"AA12 nonfinite coefficient %lld\0A\00"

define i32 @aaa_packets(ptr %path) {
  %result = call i32 @aaa_walk_packets(ptr %path, ptr null, ptr null)
  ret i32 %result
}

; The optional audit sees the complete header once, then each verified
; joint range stream before the shared read buffer is reused.
define i32 @aaa_walk_packets(ptr %path, ptr %setup, ptr %audit) {
entry:
  %f = call ptr @fopen(ptr %path, ptr @rb)
  %open = icmp ne ptr %f, null
  br i1 %open, label %alloc, label %error
alloc:
  ; Reuse the fixed model scratch for packet headers and small bodies.
  ; Grow a separate buffer only after checking a large packet length.
  %buf = alloca [16416 x i8], align 16
  %block = alloca ptr
  %capacity_ptr = alloca i64
  store ptr null, ptr %block
  store i64 0, ptr %capacity_ptr
  %full = call i1 @read_model_prefix(ptr %f, ptr %buf)
  br i1 %full, label %model, label %fail
model:
  %magic = load i32, ptr %buf
  %vp = getelementptr i32, ptr %buf, i64 1
  %chp = getelementptr i32, ptr %buf, i64 6
  %np = getelementptr i32, ptr %buf, i64 7
  %ver = load i32, ptr %vp
  %ch = load i32, ptr %chp
  %expected_count = load i32, ptr %np
  %num = zext i32 %expected_count to i64
  %sound = icmp ne i32 %ch, 0
  %family = icmp eq i32 %magic, 842088769
  %current = icmp eq i32 %ver, 12
  ; A missing track has neither a channel count nor a sample clock.
  ; For a present track mirror the file encoder's per frame capacity.
  %fp = getelementptr i32, ptr %buf, i64 4
  %rp = getelementptr i32, ptr %buf, i64 5
  %fps = load i32, ptr %fp
  %hz = load i32, ptr %rp
  %fi = sub i32 %fps, 1
  %valid_fps = icmp ult i32 %fi, 1000
  %capacity = shl i32 %fps, 12
  %min_hz = icmp uge i32 %hz, %fps
  %max_hz = icmp ule i32 %hz, %capacity
  %present = and i1 %min_hz, %max_hz
  %absent = icmp eq i32 %hz, 0
  %consistent = select i1 %sound, i1 %present, i1 %absent
  %channels = icmp ule i32 %ch, 2
  %valid_track = and i1 %channels, %consistent
  %layout = and i1 %valid_fps, %valid_track
  %revision = and i1 %family, %current
  %ok = and i1 %revision, %layout
  %deep = icmp ne ptr %audit, null
  br i1 %ok, label %scan_weights, label %fail
scan_weights:
  ; Check integer exponents before any hook can prepare neural state.
  %index = phi i64 [0, %model], [%successor, %advance_weight]
  %slot = add i64 %index, 8
  %weight = getelementptr i32, ptr %buf, i64 %slot
  %word = load i32, ptr %weight, align 4
  %exponent = and i32 %word, 2139095040
  %nonfinite = icmp eq i32 %exponent, 2139095040
  br i1 %nonfinite, label %invalid_weight, label %advance_weight
invalid_weight:
  call i32 (i32, ptr, ...) @dprintf(i32 2, ptr @.invalid_weight, i64 %index)
  br label %fail
advance_weight:
  %successor = add i64 %index, 1
  %more_weights = icmp ult i64 %successor, 4096
  br i1 %more_weights, label %scan_weights, label %hooks
hooks:
  br i1 %deep, label %init, label %ready
init:
  %prepared = call i1 %setup(ptr %buf)
  br i1 %prepared, label %ready, label %fail
ready:
  br label %packet
packet:
  %i = phi i64 [0, %ready], [%next, %measure]
  %total = phi i64 [16416, %ready], [%tn, %measure]
  %peak = phi i64 [0, %ready], [%pn, %measure]
  %pcm = phi i64 [0, %ready], [%sn, %measure]
  %refs = phi i64 [0, %ready], [%rn, %measure]
  %sat = phi i64 [0, %ready], [%qn, %measure]
  %got = call i64 @fread(ptr %buf, i64 1, i64 16, ptr %f)
  %complete = icmp eq i64 %got, 16
  br i1 %complete, label %parse, label %end
parse:
  %type = load i8, ptr %buf
  %ptr_flags = getelementptr i8, ptr %buf, i64 1
  %flags = load i8, ptr %ptr_flags
  %ptr_q = getelementptr i16, ptr %buf, i64 1
  %q = load i16, ptr %ptr_q
  %ptr_reserved = getelementptr i16, ptr %buf, i64 2
  %reserved = load i16, ptr %ptr_reserved
  %ptr_af = getelementptr i16, ptr %buf, i64 3
  %af = load i16, ptr %ptr_af
  %ptr_expected = getelementptr i32, ptr %buf, i64 2
  %expected = load i32, ptr %ptr_expected
  %ptr_bytes = getelementptr i32, ptr %buf, i64 3
  %bytes = load i32, ptr %ptr_bytes
  %size = zext i32 %bytes to i64
  %min = icmp uge i32 %bytes, 4
  %cap = icmp ule i32 %bytes, 16777200
  %knownType = icmp ule i8 %type, 1
  %key = icmp eq i8 %type, 0
  %later = icmp ne i64 %i, 0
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
  %inBounds = icmp ult i64 %i, %num
  %streaming = icmp eq i64 %num, 0
  %within = or i1 %streaming, %inBounds
  %fields = and i1 %c2, %b4
  %valid = and i1 %fields, %within
  br i1 %valid, label %read, label %packet_failure
read:
  %small = icmp ule i64 %size, 16416
  br i1 %small, label %body, label %large
large:
  %old = load ptr, ptr %block
  %available = load i64, ptr %capacity_ptr
  %reuse = icmp uge i64 %available, %size
  br i1 %reuse, label %body, label %grow
grow:
  %grown = call ptr @realloc(ptr %old, i64 %size)
  %have = icmp ne ptr %grown, null
  br i1 %have, label %save, label %packet_failure
save:
  store ptr %grown, ptr %block
  store i64 %size, ptr %capacity_ptr
  br label %body
body:
  %data = phi ptr [%buf, %read], [%old, %large], [%grown, %save]
  %len = call i64 @fread(ptr %data, i64 1, i64 %size, ptr %f)
  %all = icmp eq i64 %len, %size
  br i1 %all, label %check, label %packet_failure
check:
  %hash = call i32 @aaa_checksum32(ptr %data, i64 %size)
  %same = icmp eq i32 %hash, %expected
  %st = and i8 %flags, 2
  %warp = icmp ne i8 %st, 0
  %offset = select i1 %warp, i64 4, i64 0
  %prefix = add i64 %offset, 4
  %enough = icmp uge i64 %size, %prefix
  %fits = and i1 %same, %enough
  br i1 %fits, label %prefix_check, label %packet_failure
prefix_check:
  %p = getelementptr i8, ptr %data, i64 %offset
  %jointBytes = load i32, ptr %p
  %jb = zext i32 %jointBytes to i64
  %payload = add i64 %prefix, %jb
  %exact = icmp eq i64 %payload, %size
  ; The encoder emits an initial cache byte followed by four code bytes.
  %seeded = icmp uge i64 %jb, 5
  %completeCode = and i1 %exact, %seeded
  br i1 %completeCode, label %leader, label %packet_failure
leader:
  %firstCode = getelementptr i8, ptr %p, i64 4
  %leaderByte = load i8, ptr %firstCode
  %canonical = icmp eq i8 %leaderByte, 0
  br i1 %canonical, label %dispatch, label %packet_failure
dispatch:
  br i1 %deep, label %verify, label %measure
verify:
  %checked = call i1 %audit(ptr %firstCode, i64 %jb, i1 %key, i16 %af)
  br i1 %checked, label %measure, label %packet_failure
measure:
  %whole = add i64 %size, 16
  %tn = add i64 %total, %whole
  %bigger = icmp ugt i64 %whole, %peak
  %pn = select i1 %bigger, i64 %whole, i64 %peak
  %ns = zext i32 %count to i64
  %sn = add i64 %pcm, %ns
  %reset = zext i1 %key to i64
  %rn = add i64 %refs, %reset
  %maxed = icmp eq i16 %q, -1
  %hit = zext i1 %maxed to i64
  %qn = add i64 %sat, %hit
  %next = add i64 %i, 1
  br label %packet
end:
  %e = call i32 @ferror(ptr %f)
  %clean = icmp eq i32 %e, 0
  %boundary = icmp eq i64 %got, 0
  %some = icmp ugt i64 %i, 0
  %unknown = icmp eq i64 %num, 0
  %match = icmp eq i64 %num, %i
  %fits_count = or i1 %unknown, %match
  %normal = and i1 %clean, %boundary
  %counts = and i1 %some, %fits_count
  %done = and i1 %normal, %counts
  br i1 %done, label %report, label %packet_failure
packet_failure:
  %ordinal = add i64 %i, 1
  call i32 (i32, ptr, ...) @dprintf(i32 2, ptr @.invalid_packet, i64 %ordinal)
  br label %fail
report:
  %result_buf = load ptr, ptr %block
  call void @free(ptr %result_buf)
  %closed = call i32 @fclose(ptr %f)
  %rc = call i32 (ptr, ...) @printf(ptr @.packets, i64 %i, i64 %refs, i64 %total, i64 %peak, i64 %pcm, i64 %sat)
  %bad = icmp slt i32 %rc, 0
  %ce = icmp ne i32 %closed, 0
  %any = or i1 %bad, %ce
  %result = zext i1 %any to i32
  ret i32 %result
fail:
  %failed_buf = load ptr, ptr %block
  call void @free(ptr %failed_buf)
  call i32 @fclose(ptr %f)
  br label %error
error:
  ret i32 1
}
