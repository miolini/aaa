; Exercise the last coefficient of a rarely visited terminal prefix.
define i32 @main() {
entry:
  store i32 1,ptr @mode
  %last = getelementptr i16,ptr @model,i64 4607
  %credit = getelementptr i16,ptr @fraction,i64 4607
  call i32 @knot(ptr %last,i32 1,i32 2047)
  %c = load i16,ptr %credit
  %kept = icmp eq i16 %c,2047
  call void @require(i1 %kept)
  %before = call i32 @knot(ptr %last,i32 1,i32 1)
  %old = icmp eq i32 %before,0
  call void @require(i1 %old)
  %after = call i32 @knot(ptr %last,i32 32,i32 0)
  %advanced = icmp eq i32 %after,32
  call void @require(i1 %advanced)
  call i32 @knot(ptr %last,i32 1,i32 -2047)
  call i32 @knot(ptr %last,i32 1,i32 -1)
  %back = load i16,ptr %last
  %cancel = icmp eq i16 %back,0
  call void @require(i1 %cancel)
  store i16 16384,ptr %last
  call i32 @knot(ptr %last,i32 32,i32 4095)
  %debt = load i16,ptr %credit
  %clear = icmp eq i16 %debt,0
  call void @require(i1 %clear)
  call i32 @knot(ptr %last,i32 1,i32 -1)
  %inward = load i16,ptr %credit
  %saved = icmp eq i16 %inward,-1
  call void @require(i1 %saved)
  store i16 -16384,ptr %last
  call i32 @knot(ptr %last,i32 32,i32 -4095)
  %lo = load i16,ptr %credit
  %lowclear = icmp eq i16 %lo,0
  call void @require(i1 %lowclear)
  ; Last index. A prediction must not mutate either count.
  %end = getelementptr i16,ptr @events,i64 65535
  %initial = call i32 @observe(i64 255,i32 255,i32 0)
  %neutral = icmp eq i32 %initial,16
  call void @require(i1 %neutral)
  %a = load i16,ptr %end
  %untouched = icmp eq i16 %a,0
  call void @require(i1 %untouched)
  store i16 127,ptr %end
  %at = call i32 @observe(i64 255,i32 255,i32 1)
  %left = load i16,ptr %end
  %halved = icmp eq i16 %left,64
  call void @require(i1 %halved)
  store i16 32512,ptr %end
  call i32 @observe(i64 255,i32 255,i32 -1)
  %right = load i16,ptr %end
  %other = icmp eq i16 %right,16384
  call void @require(i1 %other)
  store i16 0,ptr %end
  br label %stress
stress:
  %i = phi i32 [0,%entry],[%next,%stress]
  %bit = and i32 %i,1
  %zero = icmp eq i32 %bit,0
  %err = select i1 %zero,i32 4095,i32 -4095
  %coord = call i32 @observe(i64 255,i32 255,i32 %err)
  %inside = icmp ule i32 %coord,32
  call void @require(i1 %inside)
  %word = load i16,ptr %end
  %ls = and i16 %word,255
  %ms = lshr i16 %word,8
  %total = add i16 %ls,%ms
  %bounded = icmp ult i16 %total,128
  call void @require(i1 %bounded)
  %next = add i32 %i,1
  %done = icmp eq i32 %next,1000000
  br i1 %done,label %finish,label %stress
finish:
  %mid = call i32 @observe(i64 255,i32 255,i32 0)
  %balanced = icmp eq i32 %mid,16
  call void @require(i1 %balanced)
  ret i32 0
}
