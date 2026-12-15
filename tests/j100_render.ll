; Reevaluate only the two existing synthesis controls. Validation and
; checksum cover the complete packet. No fitting state at the receiver.
define i32 @main(i32 %argc, ptr %argv) {
  %args = icmp eq i32 %argc,4
  call void @require(i1 %args)
  %layout = call i64 @read_layout(ptr %argv,i1 true)
  %s = call ptr @arg(ptr %argv,i64 2)
  %c = call ptr @arg(ptr %argv,i64 3)
  %slope = call i64 @decimal(ptr %s)
  %contrast = call i64 @decimal(ptr %c)
  call void @controls(i64 0,i64 0,i64 %slope,i64 %contrast,i64 1)
  %high = shl i64 %contrast,16
  %flag = or i64 %high,%slope
  call void @put(i64 11,i64 %flag)
  %frames = call i64 @get(i64 3)
  %motion = mul i64 %frames,6
  %payload = add i64 %motion,122522
  %size = add i64 %payload,4
  %tail = getelementptr i8,ptr @jwire,i64 %payload
  %sum = call i32 @aaa_checksum32(ptr @jwire,i64 %payload)
  store i32 %sum,ptr %tail,align 1
  %out = call ptr @stdout_file()
  call void @write_exact(ptr %out,ptr @jwire,i64 %size)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
