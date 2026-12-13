; Native training checkpoints are distinct from the AA12 wire model.
; All transfers operate on private trainer buffers. On failure the caller
; destroys the entire context without exposing partially restored state.
declare i64 @fread(ptr, i64, i64, ptr)
declare i64 @fwrite(ptr, i64, i64, ptr)
declare ptr @fopen(ptr, ptr)
declare i32 @fclose(ptr)
declare i32 @ferror(ptr)
declare i32 @fgetc(ptr)
declare i32 @remove(ptr)
declare i64 @ftell(ptr)
declare i32 @fseek(ptr, i64, i32)
declare ptr @getenv(ptr)
declare i64 @strtoll(ptr, ptr, i32)
declare i32 @memcmp(ptr, ptr, i64)

; A rolling checksum covers every word, including header and position.
; Zero is reserved for failure. This is not an authenticity check.
define internal i64 @state_words(ptr %f, i1 %save, ptr %p, i64 %count, i64 %seed) {
entry:
  %dead = icmp eq i64 %seed, 0
  br i1 %dead, label %fail, label %transfer
transfer:
  br i1 %save, label %write, label %read
write:
  %nw = call i64 @fwrite(ptr %p, i64 4, i64 %count, ptr %f)
  br label %check
read:
  %nr = call i64 @fread(ptr %p, i64 4, i64 %count, ptr %f)
  br label %check
check:
  %n = phi i64 [ %nw, %write ], [ %nr, %read ]
  %ok = icmp eq i64 %n, %count
  br i1 %ok, label %loop, label %fail
loop:
  %i = phi i64 [ 0, %check ], [ %next, %loop ]
  %a = phi i64 [ %seed, %check ], [ %h, %loop ]
  %q = getelementptr i32, ptr %p, i64 %i
  %v = load i32, ptr %q, align 4
  %w = zext i32 %v to i64
  %mix = xor i64 %a, %w
  %h = mul i64 %mix, 1099511628211
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, %count
  br i1 %more, label %loop, label %done
done:
  %zero = icmp eq i64 %h, 0
  %r = select i1 %zero, i64 1, i64 %h
  ret i64 %r
fail:
  ret i64 0
}

; All 4096 entries of each tensor travel together, including inactive
; projections and the entropy model. Preserve the bits of both moments.
define i64 @aaa_optimizer_state(ptr %f, i1 %save, ptr %w, ptr %m, ptr %v, i64 %seed) {
  %wh = call i64 @state_words(ptr %f, i1 %save, ptr %w, i64 4096, i64 %seed)
  %mh = call i64 @state_words(ptr %f, i1 %save, ptr %m, i64 4096, i64 %wh)
  %vh = call i64 @state_words(ptr %f, i1 %save, ptr %v, i64 4096, i64 %mh)
  ret i64 %vh
}

; The training step is global, the cursor wraps at the next source read.
; Store actual byte offsets, including native PCM tail distribution.
define i1 @aaa_training_position(ptr %video, ptr %audio, i64 %w, i64 %h,
    i64 %sr, i64 %ch, i64 %slack, ptr %record, i1 %save) {
entry:
  %step = load i64, ptr %record
  %cp = getelementptr i64, ptr %record, i64 1
  %cursor = load i64, ptr %cp
  %vp = getelementptr i64, ptr %record, i64 2
  %ap = getelementptr i64, ptr %record, i64 3
  %px = mul i64 %w, %h
  %stride = mul i64 %px, 3
  %positive = icmp sgt i64 %stride, 0
  %valid = icmp sgt i64 %step, 0
  %base = and i1 %positive, %valid
  %has = icmp ne ptr %audio, null
  %with = icmp ne i64 %ch, 0
  %match = icmp eq i1 %has, %with
  %can = and i1 %match, %base
  br i1 %can, label %measure, label %fail
measure:
  %pos = call i64 @ftell(ptr %video)
  %seek = call i32 @fseek(ptr %video, i64 0, i32 2)
  %len = call i64 @ftell(ptr %video)
  %seeks = icmp eq i32 %seek, 0
  %size = icmp sge i64 %len, %stride
  %whole = urem i64 %len, %stride
  %aligned = icmp eq i64 %whole, 0
  %pair = and i1 %seeks, %size
  %ok = and i1 %pair, %aligned
  br i1 %ok, label %boundary, label %fail
boundary:
  %frames = udiv i64 %len, %stride
  %prev = sub i64 %step, 1
  %index = urem i64 %prev, %frames
  %next = add i64 %index, 1
  %correct = icmp eq i64 %cursor, %next
  %bytes = mul i64 %next, %stride
  br i1 %correct, label %check, label %fail
check:
  br i1 %save, label %capture, label %restore
capture:
  store i64 %pos, ptr %vp
  %current = icmp eq i64 %pos, %bytes
  br i1 %current, label %set, label %fail
restore:
  %rv = load i64, ptr %vp
  %same = icmp eq i64 %rv, %bytes
  br i1 %same, label %set, label %fail
set:
  %back = call i32 @fseek(ptr %video, i64 %bytes, i32 0)
  %good = icmp eq i32 %back, 0
  br i1 %good, label %pcm, label %fail
pcm:
  br i1 %has, label %samples, label %silent
silent:
  br i1 %save, label %zero, label %empty
zero:
  store i64 0, ptr %ap
  ret i1 true
empty:
  %missing = load i64, ptr %ap
  %none = icmp eq i64 %missing, 0
  ret i1 %none
samples:
  %nominal = udiv i64 %sr, 30
  %regular = mul i64 %next, %nominal
  %cap = mul i64 %next, 4096
  %need = sub i64 %cap, %slack
  %extra = icmp sgt i64 %need, %regular
  %required = select i1 %extra, i64 %need, i64 %regular
  %total = mul i64 %frames, 4096
  %available = sub i64 %total, %slack
  %over = icmp ugt i64 %required, %available
  %actual = select i1 %over, i64 %available, i64 %required
  %n = mul i64 %actual, %ch
  %offset = shl i64 %n, 1
  br i1 %save, label %tell, label %read
tell:
  %apos = call i64 @ftell(ptr %audio)
  store i64 %apos, ptr %ap
  %matchpos = icmp eq i64 %apos, %offset
  ret i1 %matchpos
read:
  %ra = load i64, ptr %ap
  %samepcm = icmp eq i64 %ra, %offset
  br i1 %samepcm, label %seekpcm, label %fail
seekpcm:
  %ar = call i32 @fseek(ptr %audio, i64 %offset, i32 0)
  %pcmok = icmp eq i32 %ar, 0
  ret i1 %pcmok
fail:
  ret i1 false
}

@export = private constant [17 x i8] c"AAA_TRAIN_EXPORT\00"
@import = private constant [17 x i8] c"AAA_TRAIN_IMPORT\00"
@at = private constant [13 x i8] c"AAA_TRAIN_AT\00"
@new = private constant [4 x i8] c"wbx\00"
@existing = private constant [3 x i8] c"rb\00"

; Select a single recovery point without changing the schedule horizon.
define i64 @aaa_checkpoint_step(i64 %steps) {
entry:
  %out = call ptr @getenv(ptr @export)
  %s = call ptr @getenv(ptr @at)
  %no = icmp eq ptr %out, null
  %none = icmp eq ptr %s, null
  %mismatch = xor i1 %no, %none
  br i1 %mismatch, label %fail, label %valid
valid:
  br i1 %no, label %off, label %parse
parse:
  %end = alloca ptr
  %n = call i64 @strtoll(ptr %s, ptr %end, i32 10)
  %last = load ptr, ptr %end
  %c = load i8, ptr %last
  %entire = icmp eq i8 %c, 0
  %positive = icmp sgt i64 %n, 0
  %inside = icmp slt i64 %n, %steps
  %bounded = and i1 %positive, %inside
  %ok = and i1 %entire, %bounded
  %result = select i1 %ok, i64 %n, i64 -1
  ret i64 %result
off:
  ret i64 0
fail:
  ret i64 -1
}

; Private native snapshot. No stream or checkpoint model format change.
; I/O failure aborts this training context, never falling back to a cold run.
define i64 @aaa_checkpoint(i1 %save, i64 %w, i64 %h, i64 %sr, i64 %ch, i64 %steps, i64 %n2, i64 %slack, ptr %fin, ptr %audio, ptr %wt, ptr %am, ptr %av, ptr %hp, ptr %z1p, ptr %z0p, ptr %cursor) {
entry:
  %var = select i1 %save, ptr @export, ptr @import
  %path = call ptr @getenv(ptr %var)
  %absent = icmp eq ptr %path, null
  br i1 %absent, label %cold, label %open
cold:
  %default = select i1 %save, i64 -1, i64 0
  ret i64 %default
open:
  %mode = select i1 %save, ptr @new, ptr @existing
  %f = call ptr @fopen(ptr %path, ptr %mode)
  %opened = icmp ne ptr %f, null
  br i1 %opened, label %header, label %error
header:
  %expected = alloca [8 x i64], align 8
  %got = alloca [8 x i64], align 8
  store i64 4702111275124785153, ptr %expected
  %w_p = getelementptr i64, ptr %expected, i64 1
  store i64 %w, ptr %w_p
  %h_p = getelementptr i64, ptr %expected, i64 2
  store i64 %h, ptr %h_p
  %sr_p = getelementptr i64, ptr %expected, i64 3
  store i64 %sr, ptr %sr_p
  %ch_p = getelementptr i64, ptr %expected, i64 4
  store i64 %ch, ptr %ch_p
  %steps_p = getelementptr i64, ptr %expected, i64 5
  store i64 %steps, ptr %steps_p
  %n2_p = getelementptr i64, ptr %expected, i64 6
  store i64 %n2, ptr %n2_p
  %slack_p = getelementptr i64, ptr %expected, i64 7
  store i64 %slack, ptr %slack_p
  %hdr = select i1 %save, ptr %expected, ptr %got
  %h0 = call i64 @state_words(ptr %f, i1 %save, ptr %hdr, i64 16, i64 -3750763034362895579)
  %full = icmp ne i64 %h0, 0
  br i1 %full, label %compare, label %fail
compare:
  %diff = call i32 @memcmp(ptr %hdr, ptr %expected, i64 64)
  %match = icmp eq i32 %diff, 0
  br i1 %match, label %position, label %fail
position:
  br i1 %save, label %capture, label %record
capture:
  %captured = call i1 @aaa_training_position(ptr %fin, ptr %audio, i64 %w, i64 %h, i64 %sr, i64 %ch, i64 %slack, ptr %cursor, i1 true)
  br i1 %captured, label %record, label %fail
record:
  %h1 = call i64 @state_words(ptr %f, i1 %save, ptr %cursor, i64 8, i64 %h0)
  %h2 = call i64 @aaa_optimizer_state(ptr %f, i1 %save, ptr %wt, ptr %am, ptr %av, i64 %h1)
  ; The full recurrent predictor and both latent histories are needed
  ; immediately if the completed step precedes temporal backpropagation.
  %coarse = mul i64 %n2, 6
  %middle = mul i64 %n2, 12
  %fine = mul i64 %n2, 32
  %h3 = call i64 @state_words(ptr %f, i1 %save, ptr %hp, i64 %coarse, i64 %h2)
  %h4 = call i64 @state_words(ptr %f, i1 %save, ptr %z1p, i64 %middle, i64 %h3)
  %h5 = call i64 @state_words(ptr %f, i1 %save, ptr %z0p, i64 %fine, i64 %h4)
  %valid = icmp ne i64 %h5, 0
  br i1 %valid, label %seal, label %fail
seal:
  %digest = alloca i64
  store i64 %h5, ptr %digest
  %sealed = call i64 @state_words(ptr %f, i1 %save, ptr %digest, i64 2, i64 1)
  %io = icmp ne i64 %sealed, 0
  %stored = load i64, ptr %digest
  %equal = icmp eq i64 %stored, %h5
  %verified = and i1 %io, %equal
  br i1 %verified, label %finish, label %fail
finish:
  br i1 %save, label %close, label %end
end:
  %byte = call i32 @fgetc(ptr %f)
  %eof = icmp eq i32 %byte, -1
  %st = load i64, ptr %cursor
  %pending = icmp ult i64 %st, %steps
  %correct = and i1 %pending, %eof
  br i1 %correct, label %restore, label %fail
restore:
  %ready = call i1 @aaa_training_position(ptr %fin, ptr %audio, i64 %w, i64 %h, i64 %sr, i64 %ch, i64 %slack, ptr %cursor, i1 false)
  br i1 %ready, label %close, label %fail
close:
  %err = call i32 @ferror(ptr %f)
  %rc = call i32 @fclose(ptr %f)
  %status = or i32 %err, %rc
  %ok = icmp eq i32 %status, 0
  br i1 %ok, label %success, label %discard
success:
  %step = load i64, ptr %cursor
  ret i64 %step
fail:
  %ignored = call i32 @fclose(ptr %f)
  br label %discard
discard:
  br i1 %save, label %unlink, label %error
unlink:
  %removed = call i32 @remove(ptr %path)
  br label %error
error:
  ret i64 -1
}
