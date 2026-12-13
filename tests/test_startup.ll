; Inject failures into the pool only. Every successful worker is real.
declare i32 @pthread_create(ptr, ptr, ptr, ptr)
declare i32 @pthread_join(ptr, ptr)
declare void @exercise(i64, i64, i32)
declare i32 @alarm(i32)
declare void @abort()
@limit = private global i64 0
@attempts = private global i64 0
@joined = private global i64 0

define i32 @start(ptr %h, ptr %attr, ptr %fn, ptr %arg) {
  %n = load i64, ptr @attempts
  %next = add i64 %n, 1
  store i64 %next, ptr @attempts
  %limit = load i64, ptr @limit
  %failed = icmp uge i64 %n, %limit
  br i1 %failed, label %fail, label %spawn
fail:
  ret i32 11
spawn:
  %rc = call i32 @pthread_create(ptr %h, ptr %attr, ptr %fn, ptr %arg)
  ret i32 %rc
}

define i32 @join(ptr %h, ptr %out) {
  %rc = call i32 @pthread_join(ptr %h, ptr %out)
  %ok = icmp eq i32 %rc, 0
  br i1 %ok, label %done, label %fail
fail:
  call void @abort()
  unreachable
done:
  %n = load i64, ptr @joined
  %next = add i64 %n, 1
  store i64 %next, ptr @joined
  ret i32 0
}

define i32 @main() {
entry:
  call i32 @alarm(i32 30)
  br label %trial
trial:
  %i = phi i64 [0, %entry], [%next, %ok]
  store i64 %i, ptr @limit
  store i64 0, ptr @attempts
  store i64 0, ptr @joined
  %next = add i64 %i, 1
  call void @exercise(i64 5, i64 %next, i32 2048)
  %calls = load i64, ptr @attempts
  %joins = load i64, ptr @joined
  %full = icmp eq i64 %i, 4
  %expected = select i1 %full, i64 4, i64 %next
  %stopped = icmp eq i64 %calls, %expected
  %balanced = icmp eq i64 %joins, %i
  %valid = and i1 %stopped, %balanced
  br i1 %valid, label %ok, label %fail
ok:
  br i1 %full, label %pass, label %trial
pass:
  ret i32 0
fail:
  ret i32 1
}
