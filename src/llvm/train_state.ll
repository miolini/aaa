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
