; Canonical range stream for a J100 joint vector with optional extra
; trained edge parameters. The decoded length determines every buffer.
@uheader = internal constant [4 x i8] c"U100"

define internal i1 @valid_length(i64 %len,i64 %base) {
  %plain = icmp eq i64 %len,%base
  %axis = add i64 %base,11910
  %rest = sub i64 %len,%axis
  %fits = icmp ule i64 %rest,126000
  %mod = urem i64 %rest,25200
  %exact = icmp eq i64 %mod,0
  %ext = and i1 %fits,%exact
  %ok = or i1 %plain,%ext
  ret i1 %ok
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %ok = icmp eq i32 %argc,3
  call void @require(i1 %ok)
  %cmd = call ptr @arg(ptr %argv,i64 1)
  %a = call i32 @strcmp(ptr %cmd,ptr @pack)
  %b = call i32 @strcmp(ptr %cmd,ptr @unpack)
  %enc = icmp eq i32 %a,0
  %dec = icmp eq i32 %b,0
  %valid = or i1 %enc,%dec
  call void @require(i1 %valid)
  %in = call ptr @open(ptr %argv,i64 2,ptr @rb)
  %dest = select i1 %enc,ptr @source,ptr @wire
  %cap = select i1 %enc,i64 305280,i64 126250
  %length = call i64 @fread(ptr %dest,i64 1,i64 %cap,ptr %in)
  call void @finish(ptr %in,i1 true)
  %out = call ptr @fdopen(i32 1,ptr @wb)
  %opened = icmp ne ptr %out,null
  call void @require(i1 %opened)
  %tag = load i32,ptr @uheader,align 1
  %np = getelementptr i8,ptr @wire,i64 4
  %data = getelementptr i8,ptr @wire,i64 8
  br i1 %enc,label %compress,label %restore
compress:
  %small = call i1 @valid_length(i64 %length,i64 166926)
  %big = call i1 @valid_length(i64 %length,i64 167370)
  %min = or i1 %small,%big
  call void @require(i1 %min)
  store i32 %tag,ptr @wire
  %word = trunc i64 %length to i32
  store i32 %word,ptr %np
  %budget = select i1 %small,i64 124988,i64 126238
  %extra = add i64 %budget,1
  %size = call i64 @run(i1 true,ptr %data,i64 %extra,i64 %length)
  %fits = icmp ule i64 %size,%budget
  call void @require(i1 %fits)
  %pos = add i64 %size,8
  %tail = getelementptr i8,ptr @wire,i64 %pos
  %hash = call i32 @aaa_checksum32(ptr @wire,i64 %pos)
  store i32 %hash,ptr %tail,align 1
  %total = add i64 %pos,4
  call void @write_exact(ptr %out,ptr @wire,i64 %total)
  br label %end
restore:
  %room = icmp uge i64 %length,17
  call void @require(i1 %room)
  %magic = load i32,ptr @wire
  %matches = icmp eq i32 %magic,%tag
  call void @require(i1 %matches)
  %endpos = sub i64 %length,4
  %last = getelementptr i8,ptr @wire,i64 %endpos
  %stored = load i32,ptr %last,align 1
  %sum = call i32 @aaa_checksum32(ptr @wire,i64 %endpos)
  %intact = icmp eq i32 %stored,%sum
  call void @require(i1 %intact)
  %size32 = load i32,ptr %np
  %len = zext i32 %size32 to i64
  %l = call i1 @valid_length(i64 %len,i64 166926)
  %h = call i1 @valid_length(i64 %len,i64 167370)
  %bounded = or i1 %l,%h
  %limit = select i1 %l,i64 125000,i64 126250
  %legal = icmp ule i64 %length,%limit
  call void @require(i1 %legal)
  call void @require(i1 %bounded)
  %span = sub i64 %length,12
  call i64 @run(i1 false,ptr %data,i64 %span,i64 %len)
  %room2 = add i64 %span,1
  %again = call i64 @run(i1 true,ptr @proof,i64 %room2,i64 %len)
  %full = icmp eq i64 %again,%span
  call void @require(i1 %full)
  %test = call i32 @memcmp(ptr @proof,ptr %data,i64 %span)
  %exact = icmp eq i32 %test,0
  call void @require(i1 %exact)
  call void @write_exact(ptr %out,ptr @source,i64 %len)
  br label %end
end:
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
