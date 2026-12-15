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
  ; Seed a nonuniform joint sequence. Check each piece of the published
  ; model against isolated training, then reverse the probe order.
  br label %seed
seed:
  %k = phi i64 [0,%finish],[%kn,%seed]
  %ptr = getelementptr i8,ptr @source,i64 %k
  %u = mul i64 %k,137
  %row = lshr i64 %k,8
  %mixed = xor i64 %u,%row
  %v = trunc i64 %mixed to i8
  store i8 %v,ptr %ptr
  %kn = add i64 %k,1
  %full = icmp eq i64 %kn,8192
  br i1 %full,label %verify,label %seed
verify:
  %bytes = call i64 @choose(ptr @wire,i64 8192,i1 false)
  %kind = load i32,ptr @mode
  call void @compare_commit()
  %n = call i64 @trial(i1 true,ptr @proof,i64 16777217,i64 8192,i32 %kind)
  %match = icmp eq i64 %n,%bytes
  call void @require(i1 %match)
  call void @compare_commit()
  %d = call i32 @memcmp(ptr @wire,ptr @proof,i64 %n)
  %equal = icmp eq i32 %d,0
  call void @require(i1 %equal)
  %dst = getelementptr i8,ptr @wire,i64 65536
  %rev = call i64 @choose(ptr %dst,i64 8192,i1 true)
  %same = icmp eq i64 %rev,%n
  call void @require(i1 %same)
  %r = load i32,ptr @mode
  %stable = icmp eq i32 %r,%kind
  call void @require(i1 %stable)
  %delta = call i32 @memcmp(ptr @wire,ptr %dst,i64 %n)
  %identical = icmp eq i32 %delta,0
  call void @require(i1 %identical)
  ; All modes have the same first octet. Stable tie must prefer control.
  call i64 @choose(ptr @wire,i64 1,i1 true)
  %chosen = load i32,ptr @mode
  %first = icmp eq i32 %chosen,0
  call void @require(i1 %first)
  call void @compare_commit()
  ret i32 0
}

define internal void @compare_commit() {
  %a = call i32 @memcmp(ptr @model,ptr @winner,i64 9216)
  %b = call i32 @memcmp(ptr @fraction,ptr @remains,i64 9216)
  %c = call i32 @memcmp(ptr @events,ptr @counts,i64 131072)
  %ab = or i32 %a,%b
  %abc = or i32 %ab,%c
  %ok = icmp eq i32 %abc,0
  call void @require(i1 %ok)
  ret void
}
