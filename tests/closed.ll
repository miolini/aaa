; Closed files must agree with the independent source manifest. Live
; inspection intentionally accepts a zero (unknown) count in the header.
declare i32 @aaa_walk_packets(ptr,ptr,ptr)
@remaining = internal global i64 0

define internal i1 @declared(ptr %header) {
  %p = getelementptr i32,ptr %header,i64 7
  %n = load i32,ptr %p,align 1
  %frames = zext i32 %n to i64
  %want = load i64,ptr @remaining
  %ok = icmp eq i64 %frames,%want
  ret i1 %ok
}

; Called once per complete packet after the wire checksum check.
define internal i1 @consume(ptr %body,i64 %bytes,i1 %key,i16 %samples) {
  %left = load i64,ptr @remaining
  %ok = icmp ne i64 %left,0
  %next = sub i64 %left,1
  store i64 %next,ptr @remaining
  ret i1 %ok
}

define i32 @main(i32 %argc,ptr %argv) {
  %args = icmp eq i32 %argc,3
  call void @require(i1 %args)
  %path = call ptr @arg(ptr %argv,i64 1)
  %s = call ptr @arg(ptr %argv,i64 2)
  %n = call i64 @decimal(ptr %s)
  %positive = icmp ne i64 %n,0
  call void @require(i1 %positive)
  store i64 %n,ptr @remaining
  %rc = call i32 @aaa_walk_packets(ptr %path,ptr @declared,ptr @consume)
  %left = load i64,ptr @remaining
  %missing = icmp ne i64 %left,0
  %bad = zext i1 %missing to i32
  %result = or i32 %rc,%bad
  ret i32 %result
}
