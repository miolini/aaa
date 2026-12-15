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
  ret i32 0
}
