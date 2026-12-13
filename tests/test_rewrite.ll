; Observe actual file offsets during a full native joint encode.
; The production call site is renamed only in the instrumented test object.
declare i32 @aaa_encode_cbr_file(ptr, ptr, i64, i64, i64, i64, i64, ptr, i64, i64, i64)
declare i64 @ftell(ptr)
declare i64 @fwrite(ptr, i64, i64, ptr)
declare i32 @memcmp(ptr, ptr, i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
@first = private global [16384 x i8] zeroinitializer
@writes = private global i32 0
@next_packet = private global i64 16416
@failed = private global i1 false

; The header has 28 immutable bytes, a frame count and one 4096 float model.
define private i1 @model_bounds(i64 %offset, i64 %bytes) {
  %begin = icmp eq i64 %offset, 32
  %exact = icmp eq i64 %bytes, 16384
  %ok = and i1 %begin, %exact
  ret i1 %ok
}

define i64 @observe_write(ptr %p, i64 %size, i64 %n, ptr %file) {
  %index = load i32, ptr @writes
  %offset = call i64 @ftell(ptr %file)
  %bytes = mul i64 %size, %n
  switch i32 %index, label %packet [
    i32 0, label %header
    i32 1, label %initial
    i32 305, label %count
    i32 306, label %final
  ]
header:
  %zero = icmp eq i64 %offset, 0
  %fixed = icmp eq i64 %bytes, 32
  %hdr = and i1 %zero, %fixed
  br i1 %hdr, label %write, label %error
initial:
  %model = call i1 @model_bounds(i64 %offset, i64 %bytes)
  br i1 %model, label %save, label %error
save:
  call void @llvm.memcpy.p0.p0.i64(ptr @first, ptr %p, i64 16384, i1 false)
  br label %write
packet:
  %expected = load i64, ptr @next_packet
  %aligned = icmp eq i64 %offset, %expected
  %large = icmp ugt i64 %bytes, 16
  %inside = icmp ult i32 %index, 305
  %joint = and i1 %aligned, %large
  %valid = and i1 %inside, %joint
  %end = add i64 %offset, %bytes
  store i64 %end, ptr @next_packet
  br i1 %valid, label %write, label %error
count:
  %slot = icmp eq i64 %offset, 28
  %word = icmp eq i64 %bytes, 4
  %match = and i1 %slot, %word
  br i1 %match, label %read_count, label %error
read_count:
  %frames = load i32, ptr %p, align 1
  %all = icmp eq i32 %frames, 303
  br i1 %all, label %write, label %error
final:
  %bounds = call i1 @model_bounds(i64 %offset, i64 %bytes)
  br i1 %bounds, label %changed, label %error
changed:
  %delta = call i32 @memcmp(ptr @first, ptr %p, i64 16384)
  %learned = icmp ne i32 %delta, 0
  br i1 %learned, label %write, label %error
write:
  %got = call i64 @fwrite(ptr %p, i64 %size, i64 %n, ptr %file)
  %pos = call i64 @ftell(ptr %file)
  %stop = add i64 %offset, %bytes
  %position = icmp eq i64 %stop, %pos
  %whole = icmp eq i64 %got, %n
  %correct = and i1 %position, %whole
  br i1 %correct, label %done, label %error
done:
  %inc = add i32 %index, 1
  store i32 %inc, ptr @writes
  ret i64 %got
error:
  store i1 true, ptr @failed
  ret i64 0
}

define i32 @main(i32 %argc, ptr %argv) {
  %args = icmp eq i32 %argc, 4
  %left = call i1 @model_bounds(i64 31, i64 16384)
  %right = call i1 @model_bounds(i64 33, i64 16384)
  %short = call i1 @model_bounds(i64 32, i64 16383)
  %long = call i1 @model_bounds(i64 32, i64 16385)
  %positions = or i1 %left, %right
  %lengths = or i1 %short, %long
  %unexpected = or i1 %positions, %lengths
  %clean = xor i1 %unexpected, true
  %ready = and i1 %args, %clean
  br i1 %ready, label %run, label %fail
run:
  %ap = getelementptr ptr, ptr %argv, i64 1
  %bp = getelementptr ptr, ptr %argv, i64 2
  %cp = getelementptr ptr, ptr %argv, i64 3
  %rgb = load ptr, ptr %ap
  %pcm = load ptr, ptr %bp
  %stream = load ptr, ptr %cp
  %rc = call i32 @aaa_encode_cbr_file(ptr %rgb, ptr %stream, i64 1920, i64 1080, i64 30, i64 100, i64 3, ptr %pcm, i64 44100, i64 2, i64 1)
  %success = icmp eq i32 %rc, 0
  %observations = load i32, ptr @writes
  %full = icmp eq i32 %observations, 307
  %complete = and i1 %success, %full
  %bad = load i1, ptr @failed
  %ok = xor i1 %bad, true
  %pass = and i1 %complete, %ok
  %result = select i1 %pass, i32 0, i32 1
  ret i32 %result
fail:
  ret i32 1
}
