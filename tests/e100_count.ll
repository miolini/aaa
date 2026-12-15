; A0437. Each prefix and previous octet own two positive counts.
; Persist count minus one. An all zero buffer is a symmetric prior.
@events = internal global [65536 x i16] zeroinitializer,align 64
@count_cmd = internal constant [6 x i8] c"count\00"

define internal i32 @observe(i64 %prefix,i32 %prev,i32 %error) alwaysinline {
entry:
  %base = shl i64 %prefix,8
  %byte = zext i32 %prev to i64
  %idx = or i64 %base,%byte
  %p = getelementptr i16,ptr @events,i64 %idx
  %pair = load i16,ptr %p
  %v = zext i16 %pair to i32
  %a = and i32 %v,255
  %b = lshr i32 %v,8
  %n = add i32 %a,%b
  %mass = add i32 %n,2
  %one = add i32 %b,1
  %scale = shl i32 %one,5
  %half = lshr i32 %mass,1
  %num = add i32 %scale,%half
  %coordinate = udiv i32 %num,%mass
  %read = icmp eq i32 %error,0
  br i1 %read,label %done,label %commit
commit:
  ; The sign of the nonzero error identifies the observed bit.
  %zero = icmp sgt i32 %error,0
  %za = zext i1 %zero to i32
  %ob = xor i32 %za,1
  %moreA = add i32 %a,%za
  %moreB = add i32 %b,%ob
  %full = icmp uge i32 %n,127
  %sh = zext i1 %full to i32
  %left = lshr i32 %moreA,%sh
  %right = lshr i32 %moreB,%sh
  %hi = shl i32 %right,8
  %packed = or i32 %hi,%left
  %word = trunc i32 %packed to i16
  store i16 %word,ptr %p
  br label %done
done:
  ret i32 %coordinate
}

define internal i32 @adaptive(ptr %p,i64 %prefix,i32 %prev,i32 %pop,i32 %error) alwaysinline {
entry:
  %m = load i32,ptr @mode
  %counts = icmp uge i32 %m,2
  br i1 %counts,label %history,label %direct
history:
  %ratio = call i32 @observe(i64 %prefix,i32 %prev,i32 %error)
  br label %direct
direct:
  %feature = phi i32 [%ratio,%history],[%pop,%entry]
  %r = call i32 @q100_kan(ptr %p,i64 %prefix,i32 %prev,i32 %feature,i32 %error)
  ret i32 %r
}
