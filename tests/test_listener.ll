; Query the live ephemeral listener without a close and rebind window.
; Both supported sockaddr_in layouts use network port bytes two and three.
@loopback = private constant [10 x i8] c"127.0.0.1\00"
declare i32 @getsockname(i32,ptr,ptr)
define private i64 @test_port(i32 %fd) {
  %addr = alloca [16 x i8],align 4
  %size = alloca i32,align 4
  store i32 16,ptr %size
  %rc = call i32 @getsockname(i32 %fd,ptr %addr,ptr %size)
  %n = load i32,ptr %size
  %valid = icmp eq i32 %rc,0
  %full = icmp eq i32 %n,16
  %ok = and i1 %valid,%full
  br i1 %ok,label %read,label %fail
read:
  %p = getelementptr i8,ptr %addr,i32 2
  %q = getelementptr i8,ptr %addr,i32 3
  %h = load i8,ptr %p
  %l = load i8,ptr %q
  %a = zext i8 %h to i64
  %b = zext i8 %l to i64
  %shift = shl i64 %a,8
  %port = or i64 %shift,%b
  ret i64 %port
fail:
  ret i64 0
}
