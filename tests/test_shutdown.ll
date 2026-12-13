; Mixed feedback and stalled peers must share one shutdown budget.
declare i32 @socketpair(i32, i32, i32, ptr)
declare i32 @close(i32)
declare i32 @shutdown(i32, i32)
declare i64 @send(i32, ptr, i64, i32)
declare i64 @recv(i32, ptr, i64, i32)
declare i32 @aaa_plat_msg_dontwait()
declare i64 @aaa_net_finish(ptr, i64, i32)
declare double @aaa_now_sec()
declare i32 @alarm(i32)

define i32 @main() {
entry:
  call i32 @alarm(i32 5)
  %fds = alloca [32 x i32], align 4
  %clients = alloca [32 x i32], align 4
  %pair = alloca [2 x i32], align 4
  %buf = alloca [24 x i8], align 8
  store [24 x i8] zeroinitializer, ptr %buf, align 8
  %second = getelementptr i32, ptr %pair, i64 1
  %flags = call i32 @aaa_plat_msg_dontwait()
  %zero = call i64 @aaa_net_finish(ptr null, i64 0, i32 0)
  %empty = icmp eq i64 %zero, 0
  br i1 %empty, label %create, label %fail
create:
  %j = phi i64 [0, %entry], [%j1, %record]
  %rc = call i32 @socketpair(i32 1, i32 1, i32 0, ptr %pair)
  %ok = icmp eq i32 %rc, 0
  br i1 %ok, label %bind, label %fail
bind:
  %s = load i32, ptr %pair, align 4
  %c = load i32, ptr %second, align 4
  %ps = getelementptr i32, ptr %fds, i64 %j
  %pc = getelementptr i32, ptr %clients, i64 %j
  store i32 %s, ptr %ps, align 4
  store i32 %c, ptr %pc, align 4
  %sent = call i64 @send(i32 %c, ptr %buf, i64 24, i32 0)
  %full = icmp eq i64 %sent, 24
  br i1 %full, label %record, label %fail
record:
  %j1 = add i64 %j, 1
  %more = icmp ult i64 %j1, 32
  br i1 %more, label %create, label %finish
finish:
  ; Only the last peer sends EOF. The others leave feedback open.
  call i32 @shutdown(i32 %c, i32 1)
  %start = call double @aaa_now_sec()
  %unresponsive = call i64 @aaa_net_finish(ptr %fds, i64 32, i32 50)
  %end = call double @aaa_now_sec()
  %dt = fsub double %end, %start
  %fast = fcmp olt double %dt, 8.0e-1
  %waited = fcmp oge double %dt, 4.0e-2
  %interval = and i1 %fast, %waited
  %mixed = icmp eq i64 %unresponsive, 31
  %valid = and i1 %mixed, %interval
  br i1 %valid, label %inspect, label %fail
inspect:
  %i = phi i64 [0, %finish], [%i1, %step]
  %srv = getelementptr i32, ptr %fds, i64 %i
  %cli = getelementptr i32, ptr %clients, i64 %i
  %sv = load i32, ptr %srv, align 4
  %cv = load i32, ptr %cli, align 4
  %invalid = icmp eq i32 %sv, -1
  %bytes = call i64 @recv(i32 %cv, ptr %buf, i64 24, i32 %flags)
  %eof = icmp eq i64 %bytes, 0
  %closed = and i1 %invalid, %eof
  call i32 @close(i32 %cv)
  br i1 %closed, label %step, label %fail
step:
  %i1 = add i64 %i, 1
  %next = icmp ult i64 %i1, 32
  br i1 %next, label %inspect, label %retry
retry:
  %again = call i64 @aaa_net_finish(ptr %fds, i64 32, i32 1)
  %clean = icmp eq i64 %again, 0
  %status = select i1 %clean, i32 0, i32 1
  ret i32 %status
fail:
  ret i32 1
}
