; Parse an exact nonnegative rational timestamp and map half-open display
; intervals to AA12 frame ordinals. Reject unrepresentable source times.
declare i32 @getchar()
declare i32 @printf(ptr,...)
@fmt = private constant [6 x i8] c"%lld\0A\00"
define internal i64 @component(i32 %end) {
entry:
  br label %loop
loop:
  %x = phi i128 [0,%entry],[%next,%number]
  %n = phi i32 [0,%entry],[%n1,%number]
  %c = call i32 @getchar()
  %stop = icmp eq i32 %c,%end
  br i1 %stop,label %done,label %digit
digit:
  %d = sub i32 %c,48
  %valid = icmp ult i32 %d,10
  %short = icmp ult i32 %n,20
  %ok = and i1 %valid,%short
  br i1 %ok,label %number,label %bad
number:
  %v = zext i32 %d to i128
  %shift = mul i128 %x,10
  %next = add i128 %shift,%v
  %n1 = add i32 %n,1
  br label %loop
done:
  %fits = icmp ule i128 %x,9223372036854775807
  %any = icmp ne i32 %n,0
  %ready = and i1 %any,%fits
  %r = trunc i128 %x to i64
  %result = select i1 %ready,i64 %r,i64 -1
  ret i64 %result
bad:
  ret i64 -1
}
define i32 @main() {
  %num = call i64 @component(i32 47)
  %den = call i64 @component(i32 10)
  %end = call i32 @getchar()
  %eof = icmp eq i32 %end,-1
  %n = icmp sge i64 %num,0
  %d = icmp sgt i64 %den,0
  %valid = and i1 %n,%d
  %ok = and i1 %valid,%eof
  br i1 %ok,label %map,label %bad
map:
  %a = zext i64 %num to i128
  %b = zext i64 %den to i128
  %p = mul i128 %a,30
  %q = udiv i128 %p,%b
  %fits = icmp ult i128 %q,4294967295
  br i1 %fits,label %write,label %bad
write:
  %ord = trunc i128 %q to i64
  %printed = call i32 (ptr,...) @printf(ptr @fmt,i64 %ord)
  ret i32 0
bad:
  ret i32 1
}
