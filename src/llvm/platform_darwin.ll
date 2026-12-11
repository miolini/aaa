; Adaptive Audio-visual Autoencoder (AAA) — Darwin/macOS POSIX ABI Constants (Pure LLVM IR)
; Architecture-agnostic (arm64 / x86_64 macOS).

define i32 @aaa_plat_sol_socket() { ret i32 65535 }
define i32 @aaa_plat_so_reuseaddr() { ret i32 4 }
define i32 @aaa_plat_o_nonblock() { ret i32 4 }
define i32 @aaa_plat_sc_ncpu() { ret i32 58 }
define i32 @aaa_plat_msg_dontwait() { ret i32 128 }

; Fill 16-byte sockaddr_in for AF_INET (2), big-endian port, IPv4 u32 (network order)
; Darwin layout: u8 sin_len=16, u8 sin_family=2, u16 sin_port (be), u32 sin_addr, u8[8] zero
define void @aaa_plat_fill_sockaddr_in(ptr %sa, i32 %port, i32 %ipv4_net) {
entry:
  store i8 16, ptr %sa, align 1
  %p1 = getelementptr inbounds i8, ptr %sa, i64 1
  store i8 2, ptr %p1, align 1
  %hi = lshr i32 %port, 8
  %hi8 = trunc i32 %hi to i8
  %lo8 = trunc i32 %port to i8
  %p2 = getelementptr inbounds i8, ptr %sa, i64 2
  %p3 = getelementptr inbounds i8, ptr %sa, i64 3
  store i8 %hi8, ptr %p2, align 1
  store i8 %lo8, ptr %p3, align 1
  %p4 = getelementptr inbounds i8, ptr %sa, i64 4
  store i32 %ipv4_net, ptr %p4, align 4
  %p8 = getelementptr inbounds i8, ptr %sa, i64 8
  store i64 0, ptr %p8, align 8
  ret void
}
