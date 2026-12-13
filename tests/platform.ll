; Link once per platform without making OS calls. Nonzero buffer contents
; expose missing zero padding. Guards detect writes past sockaddr_in.
declare void @aaa_plat_fill_sockaddr_in(ptr, i32, i32)
declare i32 @aaa_plat_sol_socket()
declare i32 @aaa_plat_so_reuseaddr()
declare i32 @aaa_plat_o_nonblock()
declare i32 @aaa_plat_sc_ncpu()
declare i32 @aaa_plat_msg_dontwait()
declare i32 @memcmp(ptr, ptr, i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
@linux = constant [16 x i8] c"\02\00\12\34\7F\00\00\01\00\00\00\00\00\00\00\00"
@darwin = constant [16 x i8] c"\10\02\12\34\7F\00\00\01\00\00\00\00\00\00\00\00"
@linux_values = constant [5 x i32] [i32 1, i32 2, i32 2048, i32 84, i32 64]
@darwin_values = constant [5 x i32] [i32 65535, i32 4, i32 4, i32 58, i32 128]

define i32 @main(i32 %argc, ptr %argv) {
  %mac = icmp eq i32 %argc, 2
  %values = select i1 %mac, ptr @darwin_values, ptr @linux_values
  %bytes = select i1 %mac, ptr @darwin, ptr @linux
  %actual = alloca [5 x i32], align 4
  %v0 = call i32 @aaa_plat_sol_socket()
  %p0 = getelementptr i32, ptr %actual, i64 0
  store i32 %v0, ptr %p0
  %v1 = call i32 @aaa_plat_so_reuseaddr()
  %p1 = getelementptr i32, ptr %actual, i64 1
  store i32 %v1, ptr %p1
  %v2 = call i32 @aaa_plat_o_nonblock()
  %p2 = getelementptr i32, ptr %actual, i64 2
  store i32 %v2, ptr %p2
  %v3 = call i32 @aaa_plat_sc_ncpu()
  %p3 = getelementptr i32, ptr %actual, i64 3
  store i32 %v3, ptr %p3
  %v4 = call i32 @aaa_plat_msg_dontwait()
  %p4 = getelementptr i32, ptr %actual, i64 4
  store i32 %v4, ptr %p4
  %ce = call i32 @memcmp(ptr %values, ptr %actual, i64 20)
  %area = alloca [32 x i8], align 8
  call void @llvm.memset.p0.i64(ptr %area, i8 -1, i64 32, i1 false)
  %sa = getelementptr i8, ptr %area, i64 8
  call void @aaa_plat_fill_sockaddr_in(ptr %sa, i32 4660, i32 16777343)
  %ae = call i32 @memcmp(ptr %bytes, ptr %sa, i64 16)
  %before = load i64, ptr %area
  %end = getelementptr i8, ptr %area, i64 24
  %after = load i64, ptr %end
  %guard = and i64 %before, %after
  %intact = icmp eq i64 %guard, -1
  %diff = or i32 %ce, %ae
  %same = icmp eq i32 %diff, 0
  %ok = and i1 %intact, %same
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
