; In the test link only, wrap ownership operations in codec.ll and threadpool.ll.
; All monitored acquisition and cleanup calls run on the parent thread.
declare i32 @aaa_decode_file(ptr, ptr, i64, ptr, i64, i64, i64, i64)
declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare ptr @fopen(ptr, ptr)
declare i32 @fclose(ptr)
declare i32 @pthread_create(ptr, ptr, ptr, ptr)
declare i32 @pthread_join(ptr, ptr)

@heap = private global i64 0
@files = private global i64 0
@threads = private global i64 0
@allocs = private global i64 0
@opens = private global i64 0
@starts = private global i64 0

define private void @count(ptr %balance, ptr %total, i1 %success) {
  %inc = zext i1 %success to i64
  %n = load i64, ptr %total
  %tmp = add i64 %n, %inc
  store i64 %tmp, ptr %total
  %b = load i64, ptr %balance
  %next = add i64 %b, %inc
  store i64 %next, ptr %balance
  ret void
}

define private void @release(ptr %balance, i1 %success) {
  %dec = zext i1 %success to i64
  %n = load i64, ptr %balance
  %next = sub i64 %n, %dec
  store i64 %next, ptr %balance
  ret void
}

define ptr @probe_calloc(i64 %n, i64 %size) {
  %p = call ptr @calloc(i64 %n, i64 %size)
  %ok = icmp ne ptr %p, null
  call void @count(ptr @heap, ptr @allocs, i1 %ok)
  ret ptr %p
}

define void @probe_free(ptr %p) {
  %ok = icmp ne ptr %p, null
  call void @release(ptr @heap, i1 %ok)
  call void @free(ptr %p)
  ret void
}

define ptr @probe_fopen(ptr %name, ptr %mode) {
  %p = call ptr @fopen(ptr %name, ptr %mode)
  %ok = icmp ne ptr %p, null
  call void @count(ptr @files, ptr @opens, i1 %ok)
  ret ptr %p
}

define i32 @probe_fclose(ptr %p) {
  %r = call i32 @fclose(ptr %p)
  %ok = icmp eq i32 %r, 0
  call void @release(ptr @files, i1 %ok)
  ret i32 %r
}

define i32 @probe_pthread_create(ptr %id, ptr %attr, ptr %fn, ptr %arg) {
  %r = call i32 @pthread_create(ptr %id, ptr %attr, ptr %fn, ptr %arg)
  %ok = icmp eq i32 %r, 0
  call void @count(ptr @threads, ptr @starts, i1 %ok)
  ret i32 %r
}

define i32 @probe_pthread_join(ptr %id, ptr %result) {
  %r = call i32 @pthread_join(ptr %id, ptr %result)
  %ok = icmp eq i32 %r, 0
  call void @release(ptr @threads, i1 %ok)
  ret i32 %r
}

define private i1 @exercise(ptr %in, ptr %out, ptr %pcm, i64 %expected) {
  store i64 0, ptr @opens
  store i64 0, ptr @allocs
  store i64 0, ptr @starts
  %r = call i32 @aaa_decode_file(ptr %in, ptr %out, i64 3, ptr %pcm, i64 0, i64 0, i64 0, i64 1)
  %rejected = icmp ne i32 %r, 0
  %alloc = load i64, ptr @allocs
  %open = load i64, ptr @opens
  %start = load i64, ptr @starts
  %late = icmp uge i64 %expected, 2
  %workers = select i1 %late, i64 2, i64 0
  %threads_ok = icmp eq i64 %start, %workers
  %context = icmp uge i64 %alloc, 4
  %heap_ok = icmp eq i1 %context, %late
  %files_ok = icmp eq i64 %open, %expected
  %h = load i64, ptr @heap
  %f = load i64, ptr @files
  %t = load i64, ptr @threads
  %hf = or i64 %h, %f
  %all = or i64 %hf, %t
  %balanced = icmp eq i64 %all, 0
  %a = and i1 %rejected, %balanced
  %b = and i1 %threads_ok, %heap_ok
  %c = and i1 %a, %b
  %ok = and i1 %c, %files_ok
  ret i1 %ok
}

define i32 @main(i32 %argc, ptr %argv) {
entry:
  %args = icmp eq i32 %argc, 5
  br i1 %args, label %run, label %fail
run:
  %ap = getelementptr ptr, ptr %argv, i64 1
  %bp = getelementptr ptr, ptr %argv, i64 2
  %cp = getelementptr ptr, ptr %argv, i64 3
  %dp = getelementptr ptr, ptr %argv, i64 4
  %file = load ptr, ptr %ap
  %video = load ptr, ptr %bp
  %audio = load ptr, ptr %cp
  %missing = load ptr, ptr %dp
  br label %repeat
repeat:
  %i = phi i32 [0, %run], [%n, %next]
  %a = call i1 @exercise(ptr %file, ptr %missing, ptr %audio, i64 1)
  %b = call i1 @exercise(ptr %file, ptr %video, ptr %missing, i64 2)
  %c = call i1 @exercise(ptr %file, ptr %video, ptr %audio, i64 3)
  %ab = and i1 %a, %b
  %ok = and i1 %ab, %c
  br i1 %ok, label %next, label %fail
next:
  %n = add i32 %i, 1
  %done = icmp eq i32 %n, 3
  br i1 %done, label %pass, label %repeat
pass:
  ret i32 0
fail:
  ret i32 1
}
