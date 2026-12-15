; Exercise every prefix against the complete (prev, pop) Cartesian product,
; including unreachable histories. Guard both ends of the 9 KiB context.
declare i32 @q100_kan(ptr,i64,i32,i32,i32)
@guarded = internal global [4610 x i16] zeroinitializer,align 64
define i32 @main() {
entry:
  %p = getelementptr i16,ptr @guarded,i64 1
  %tail = getelementptr i16,ptr %p,i64 4608
  store i16 23456,ptr @guarded
  store i16 -23456,ptr %tail
  br label %prefix
prefix:
  %j = phi i64 [1,%entry],[%next,%done]
  %initial = call i32 @q100_kan(ptr %p,i64 %j,i32 0,i32 0,i32 0)
  %neutral = icmp eq i32 %initial,2048
  br i1 %neutral,label %probe,label %fail
probe:
  %i = phi i32 [0,%prefix],[%inc,%advance]
  %prev = and i32 %i,255
  %pop = lshr i32 %i,8
  %odd = and i32 %i,1
  %left = icmp eq i32 %odd,0
  %error = select i1 %left,i32 4095,i32 -4095
  %q = call i32 @q100_kan(ptr %p,i64 %j,i32 %prev,i32 %pop,i32 %error)
  %lo = sub i32 %q,1
  %inside = icmp ult i32 %lo,4095
  br i1 %inside,label %advance,label %fail
advance:
  %inc = add i32 %i,1
  %last = icmp eq i32 %inc,8448
  br i1 %last,label %done,label %probe
done:
  %next = add i64 %j,1
  %full = icmp eq i64 %next,256
  br i1 %full,label %stress,label %prefix
stress:
  %step = phi i32 [0,%done],[%add,%stress]
  call i32 @q100_kan(ptr %p,i64 255,i32 255,i32 32,i32 4095)
  %add = add i32 %step,1
  %mid = icmp eq i32 %add,1024
  br i1 %mid,label %check,label %stress
check:
  %v = call i32 @q100_kan(ptr %p,i64 255,i32 255,i32 32,i32 0)
  %high = icmp ugt i32 %v,4000
  br i1 %high,label %stress2,label %fail
stress2:
  %k = phi i32 [0,%check],[%kn,%stress2]
  call i32 @q100_kan(ptr %p,i64 255,i32 255,i32 32,i32 -4095)
  %kn = add i32 %k,1
  %finished = icmp eq i32 %kn,2048
  br i1 %finished,label %guards,label %stress2
guards:
  %after = call i32 @q100_kan(ptr %p,i64 255,i32 255,i32 32,i32 0)
  %changed = icmp ult i32 %after,96
  %a = load i16,ptr @guarded
  %b = load i16,ptr %tail
  %good = icmp eq i16 %a,23456
  %fine = icmp eq i16 %b,-23456
  %valid = and i1 %good,%fine
  %pass = and i1 %valid,%changed
  br i1 %pass,label %success,label %fail
success:
  ret i32 0
fail:
  ret i32 1
}
