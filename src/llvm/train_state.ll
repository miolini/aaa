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
