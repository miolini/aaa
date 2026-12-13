; Check dispatch visibility, exactly one visit per participant and shutdown.
declare ptr @aaa_tp_create(i64)
declare void @aaa_tp_run(ptr, ptr, ptr)
declare void @aaa_tp_destroy(ptr)
declare i32 @alarm(i32)
declare i32 @usleep(i32)
declare void @abort()
@round = private global i32 0
@visits = private global [16 x i32] zeroinitializer
@expected = private global i64 0

define void @job(i64 %tid, i64 %nt, ptr %ctx) {
  %n = load i64, ptr @expected
  %size = icmp eq i64 %nt, %n
  %valid = icmp ult i64 %tid, %n
  %good = and i1 %size, %valid
  br i1 %good, label %count, label %bad
count:
  %p = getelementptr i32, ptr %ctx, i64 %tid
  %prior = atomicrmw add ptr %p, i32 1 monotonic
  %r = load i32, ptr @round
  %fresh = icmp eq i32 %prior, %r
  br i1 %fresh, label %end, label %bad
bad:
  call void @abort()
  unreachable
end:
  ret void
}

define void @exercise(i64 %requested, i64 %participants, i32 %steps) {
entry:
  store i64 %participants, ptr @expected
  store [16 x i32] zeroinitializer, ptr @visits
  %pool = call ptr @aaa_tp_create(i64 %requested)
  br label %run
run:
  %i = phi i32 [0, %entry], [%next, %advance]
  store i32 %i, ptr @round
  %phase = and i32 %i, 1023
  %pause = icmp eq i32 %phase, 0
  br i1 %pause, label %idle, label %dispatch
idle:
  call i32 @usleep(i32 1500)
  br label %dispatch
dispatch:
  call void @aaa_tp_run(ptr %pool, ptr @job, ptr @visits)
  %next = add i32 %i, 1
  br label %check
check:
  %j = phi i64 [0, %dispatch], [%inc, %ok]
  %v = getelementptr i32, ptr @visits, i64 %j
  %s = load atomic i32, ptr %v acquire, align 4
  %once = icmp eq i32 %s, %next
  br i1 %once, label %ok, label %bad
bad:
  call void @abort()
  unreachable
ok:
  %inc = add i64 %j, 1
  %end = icmp eq i64 %inc, %participants
  br i1 %end, label %advance, label %check
advance:
  %complete = icmp eq i32 %next, %steps
  br i1 %complete, label %done, label %run
done:
  call void @aaa_tp_destroy(ptr %pool)
  ret void
}

define i32 @main() {
  call i32 @alarm(i32 40)
  call void @exercise(i64 2, i64 2, i32 50000)
  call void @exercise(i64 4, i64 4, i32 20000)
  ret i32 0
}
