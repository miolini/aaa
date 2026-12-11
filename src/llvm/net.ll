; Adaptive Audio-visual Autoencoder (AAA) — Multi-Client Nash Network Streaming (Pure LLVM IR)
;
; Architecture- and OS-agnostic POSIX TCP streaming:
;   - @aaa_serve  : Streams live AAA1/AAAF residual packets to an unknown, dynamic list of
;                   up to 32 concurrent decoder instances, ingests 24-byte AAAB Nash feedback
;                   beacons, and runs @aaa_nash_encoder_step toward Nash equilibrium.
;   - @aaa_client : Connects to encoder server, decodes frames with local self-adaptation
;                   (@aaa_nash_decoder_step), writes YUV/PCM, and transmits AAAB Nash beacons.

declare i32  @socket(i32, i32, i32)
declare i32  @setsockopt(i32, i32, i32, ptr, i32)
declare i32  @bind(i32, ptr, i32)
declare i32  @listen(i32, i32)
declare i32  @accept(i32, ptr, ptr)
declare i32  @connect(i32, ptr, i32)
declare i64  @send(i32, ptr, i64, i32)
declare i64  @recv(i32, ptr, i64, i32)
declare i32  @close(i32)
declare i32  @fcntl(i32, i32, ...)
declare i32  @inet_addr(ptr)
declare i32  @usleep(i32)
declare ptr  @fopen(ptr, ptr)
declare i64  @fread(ptr, i64, i64, ptr)
declare i64  @fwrite(ptr, i64, i64, ptr)
declare i32  @fclose(ptr)
declare i32  @printf(ptr, ...)
declare ptr  @calloc(i64, i64)
declare void @free(ptr)

; Platform ABI helpers
declare i32  @aaa_plat_sol_socket()
declare i32  @aaa_plat_so_reuseaddr()
declare i32  @aaa_plat_o_nonblock()
declare i32  @aaa_plat_msg_dontwait()
declare void @aaa_plat_fill_sockaddr_in(ptr, i32, i32)

; Codec & MLIR Nash helpers
declare ptr    @aaa_ctx_create(i64, i64, i64, i64, i64, i64, i64)
declare void   @aaa_ctx_destroy(ptr)
declare i32    @aaa_ctx_read_yuv_file(ptr, ptr)
declare void   @aaa_ctx_write_yuv_file(ptr, ptr)
declare void   @aaa_ctx_swap_ref(ptr)
declare i64    @aaa_encode_frame(ptr, ptr, i64, i64, i64, i64, i64)
declare i32    @aaa_decode_frame(ptr, ptr, ptr, float)
declare i64    @aaa_nash_encoder_step(ptr, ptr, i64)
declare double @aaa_now_sec()
declare double @aaa_cpu_sec()
declare i64    @aaa_hw_cores()

%AaaStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }
%AaaFrameHdr = type {
  i32, i32, i8, i8, i16, i16, [3 x i16], i32, i32, i16, i16, i32, i32, i32, i32
}
; 24-byte Nash Feedback Beacon ("AAAB" = 0x42414141)
%AaaBeacon = type { i32, i32, float, float, float, float }

; Opaque AaaCtx field layout matches codec.ll (AAA4 full-frame joint neural autoencoder)
%AaaCtx = type {
  i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, ptr,
  ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
  ptr, ptr, ptr, ptr, ptr, ptr,
  [6 x ptr], [6 x i64], i64,
  i64, i64, i64, i64, [64 x i16], [256 x i16], [16 x i32], [16 x i32], ptr, [6 x i64],
  [16 x float], [16 x float], i64, i64,
  ptr, ptr, ptr, i64, ptr, i64, [16 x i16], i64, [64 x i8],
  ptr, i64, i64, i64, i64, i64, i64, i64, ptr
}

@.m_rb = private unnamed_addr constant [3 x i8] c"rb\00"
@.m_wb = private unnamed_addr constant [3 x i8] c"wb\00"
@.fmt_srv_start = private unnamed_addr constant [62 x i8] c"AAA server: listening on port %lld (waiting for %lld cli)...\0A\00"
@.fmt_srv_done  = private unnamed_addr constant [104 x i8] c"AAA server: %lld frames sent to %lld clients | %.2f FPS | eq_qp=%lld | Nash gap=%.4f | CPU load=%.1f%%\0A\00"
@.fmt_cli_done  = private unnamed_addr constant [89 x i8] c"AAA client: %lld frames decoded (%lldx%lld) | %.2f FPS | CPU load=%.1f%% | beacons=%lld\0A\00"
@.fmt_net_err   = private unnamed_addr constant [36 x i8] c"AAA NET ERROR: socket/connect fail\0A\00"

; Clear O_NONBLOCK on accepted client socket (BSD/macOS inherits O_NONBLOCK from listening fd)
define void @net_set_blocking(i32 %fd) {
entry:
  %fl0 = call i32 (i32, i32, ...) @fcntl(i32 %fd, i32 3) ; F_GETFL
  %nb  = call i32 @aaa_plat_o_nonblock()
  %mask = xor i32 %nb, -1
  %fl1 = and i32 %fl0, %mask
  call i32 (i32, i32, ...) @fcntl(i32 %fd, i32 4, i32 %fl1) ; F_SETFL
  ret void
}

; Reliable send_all over blocking socket (returns 0 on ok, -1 on error)
define i32 @net_send_all(i32 %fd, ptr %buf, i64 %len) {
entry:
  br label %loop

loop:
  %sent = phi i64 [ 0, %entry ], [ %sent_next, %ok_chunk ]
  %more = icmp slt i64 %sent, %len
  br i1 %more, label %do_send, label %done

do_send:
  %ptr = getelementptr inbounds i8, ptr %buf, i64 %sent
  %rem = sub i64 %len, %sent
  %n = call i64 @send(i32 %fd, ptr %ptr, i64 %rem, i32 0)
  %ok = icmp sgt i64 %n, 0
  br i1 %ok, label %ok_chunk, label %err

ok_chunk:
  %sent_next = add i64 %sent, %n
  br label %loop

done:
  ret i32 0

err:
  ret i32 -1
}

; Reliable recv_all (returns 0 on ok, -1 on EOF/error)
define i32 @net_recv_all(i32 %fd, ptr %buf, i64 %len) {
entry:
  br label %loop

loop:
  %got = phi i64 [ 0, %entry ], [ %got_next, %ok_chunk ]
  %more = icmp slt i64 %got, %len
  br i1 %more, label %do_recv, label %done

do_recv:
  %ptr = getelementptr inbounds i8, ptr %buf, i64 %got
  %rem = sub i64 %len, %got
  %n = call i64 @recv(i32 %fd, ptr %ptr, i64 %rem, i32 0)
  %ok = icmp sgt i64 %n, 0
  br i1 %ok, label %ok_chunk, label %err

ok_chunk:
  %got_next = add i64 %got, %n
  br label %loop

done:
  ret i32 0

err:
  ret i32 -1
}

; ---------------------------------------------------------------------------
; Multi-Client Dynamic Self-Adapting Nash Encoder Server
; ---------------------------------------------------------------------------
define i32 @aaa_serve(
    i64 %port, ptr %in_yuv_path, i64 %w, i64 %h, i64 %fps,
    i64 %init_qp, i64 %threads, ptr %in_pcm_path, i64 %sr, i64 %ch, i64 %min_clients) {
entry:
  %f_in = call ptr @fopen(ptr %in_yuv_path, ptr @.m_rb)
  %ok_f = icmp ne ptr %f_in, null
  br i1 %ok_f, label %open_pcm_chk, label %err_ret

err_ret:
  call i32 (ptr, ...) @printf(ptr @.fmt_net_err)
  ret i32 1

open_pcm_chk:
  %has_p = icmp ne ptr %in_pcm_path, null
  br i1 %has_p, label %open_pcm, label %no_pcm

open_pcm:
  %fp_p = call ptr @fopen(ptr %in_pcm_path, ptr @.m_rb)
  br label %make_sock

no_pcm:
  br label %make_sock

make_sock:
  %f_pcm = phi ptr [ %fp_p, %open_pcm ], [ null, %no_pcm ]
  %lfd = call i32 @socket(i32 2, i32 1, i32 0) ; AF_INET, SOCK_STREAM
  %ok_s = icmp sge i32 %lfd, 0
  br i1 %ok_s, label %bind_sock, label %err_close_f

err_close_f:
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_net_err)
  ret i32 1

bind_sock:
  %one = alloca i32, align 4
  store i32 1, ptr %one, align 4
  %sol = call i32 @aaa_plat_sol_socket()
  %sore = call i32 @aaa_plat_so_reuseaddr()
  call i32 @setsockopt(i32 %lfd, i32 %sol, i32 %sore, ptr %one, i32 4)

  %sa = alloca [16 x i8], align 4
  %port32 = trunc i64 %port to i32
  call void @aaa_plat_fill_sockaddr_in(ptr %sa, i32 %port32, i32 0)
  %br = call i32 @bind(i32 %lfd, ptr %sa, i32 16)
  %ok_b = icmp eq i32 %br, 0
  br i1 %ok_b, label %do_listen, label %err_sock

do_listen:
  %lr = call i32 @listen(i32 %lfd, i32 32)
  %ok_l = icmp eq i32 %lr, 0
  br i1 %ok_l, label %set_nb, label %err_sock

err_sock:
  call i32 @close(i32 %lfd)
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_net_err)
  ret i32 1

set_nb:
  ; Set listening socket non-blocking so unknown clients can join at ANY frame!
  %fl0 = call i32 (i32, i32, ...) @fcntl(i32 %lfd, i32 3) ; F_GETFL
  %nb  = call i32 @aaa_plat_o_nonblock()
  %fl1 = or i32 %fl0, %nb
  call i32 (i32, i32, ...) @fcntl(i32 %lfd, i32 4, i32 %fl1) ; F_SETFL

  %mc_lt1 = icmp slt i64 %min_clients, 1
  %mc = select i1 %mc_lt1, i64 1, i64 %min_clients
  call i32 (ptr, ...) @printf(ptr @.fmt_srv_start, i64 %port, i64 %mc)

  ; Prepare AAA1 stream header
  %gop = mul i64 %fps, 2
  %shdr = alloca %AaaStreamHdr, align 4
  %s0 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 0
  %s1 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 1
  %s2 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 2
  %s3 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 3
  %s4 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 4
  %s5 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 5
  %s6 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 6
  %s7 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 7
  store i32 927023425, ptr %s0, align 4 ; "AAA7"
  %w32 = trunc i64 %w to i32
  %h32 = trunc i64 %h to i32
  %fps32 = trunc i64 %fps to i32
  %sr32 = trunc i64 %sr to i32
  %ch32 = trunc i64 %ch to i32
  %gop32 = trunc i64 %gop to i32
  store i32 %w32, ptr %s1, align 4
  store i32 %h32, ptr %s2, align 4
  store i32 %fps32, ptr %s3, align 4
  store i32 %sr32, ptr %s4, align 4
  store i32 %ch32, ptr %s5, align 4
  store i32 %gop32, ptr %s6, align 4
  store i32 1, ptr %s7, align 4

  ; Dynamic client table: up to 32 concurrent decoder instances
  %cfds = alloca [32 x i32], align 4
  %cfb  = alloca [1024 x float], align 16
  %c_has_fb = alloca [32 x i32], align 4
  br label %init_ctbl

init_ctbl:
  %ci = phi i64 [ 0, %set_nb ], [ %ci_next, %init_ctbl ]
  %cfp = getelementptr inbounds [32 x i32], ptr %cfds, i64 0, i64 %ci
  %chp = getelementptr inbounds [32 x i32], ptr %c_has_fb, i64 0, i64 %ci
  store i32 -1, ptr %cfp, align 4
  store i32 0, ptr %chp, align 4
  %ci_next = add i64 %ci, 1
  %cmore = icmp slt i64 %ci_next, 32
  br i1 %cmore, label %init_ctbl, label %wait_min_clients

wait_min_clients:
  %nconn_w = phi i64 [ 0, %init_ctbl ], [ %nconn_w_next, %wait_sleep ]
  %enough = icmp sge i64 %nconn_w, %mc
  br i1 %enough, label %start_stream, label %try_acc_init

try_acc_init:
  %afd0 = call i32 @accept(i32 %lfd, ptr null, ptr null)
  %got_c0 = icmp sge i32 %afd0, 0
  br i1 %got_c0, label %add_init_c, label %wait_sleep_no

add_init_c:
  call void @net_set_blocking(i32 %afd0)
  %cfp0 = getelementptr inbounds [32 x i32], ptr %cfds, i64 0, i64 %nconn_w
  store i32 %afd0, ptr %cfp0, align 4
  call i32 @net_send_all(i32 %afd0, ptr %shdr, i64 32)
  %nconn_inc = add i64 %nconn_w, 1
  br label %wait_sleep

wait_sleep_no:
  call i32 @usleep(i32 2000)
  br label %wait_sleep

wait_sleep:
  %nconn_w_next = phi i64 [ %nconn_inc, %add_init_c ], [ %nconn_w, %wait_sleep_no ]
  br label %wait_min_clients

start_stream:
  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads)
  %ns0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 0
  %ns2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 2
  %ns3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 3
  %ns5 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 5
  %ns6 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 6
  %iqpf = sitofp i64 %init_qp to float
  store float %iqpf, ptr %ns0, align 4
  %tbpp = fdiv float 0.9, %iqpf
  store float %tbpp, ptr %ns2, align 4

  %p45 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %p49 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49
  %ain = load ptr, ptr %p45, align 8
  %pkt = load ptr, ptr %p49, align 8

  %fhdr = alloca %AaaFrameHdr, align 4
  %bcn  = alloca %AaaBeacon, align 4
  %aud_pf = sdiv i64 %sr, %fps
  %pixels = mul i64 %w, %h
  %pixels_f = sitofp i64 %pixels to float
  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double
  %msg_dw = call i32 @aaa_plat_msg_dontwait()

  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %srv_loop

srv_loop:
  %fidx = phi i64 [ 0, %start_stream ], [ %fidx_next, %srv_next ]
  %cur_qp = phi i64 [ %init_qp, %start_stream ], [ %next_qp, %srv_next ]
  %total_cli_seen = phi i64 [ %nconn_w, %start_stream ], [ %tot_cli_next, %srv_next ]

  ; Check for any newly joining unknown decoder client (non-blocking accept)
  %new_fd = call i32 @accept(i32 %lfd, ptr null, ptr null)
  %has_new = icmp sge i32 %new_fd, 0
  br i1 %has_new, label %reg_new_cli, label %no_new_cli

reg_new_cli:
  br label %find_slot

find_slot:
  %sl = phi i64 [ 0, %reg_new_cli ], [ %sl_next, %find_slot_inc ]
  %sl_ok = icmp slt i64 %sl, 32
  br i1 %sl_ok, label %chk_slot, label %slot_full

chk_slot:
  %sfp = getelementptr inbounds [32 x i32], ptr %cfds, i64 0, i64 %sl
  %sfd = load i32, ptr %sfp, align 4
  %is_free = icmp slt i32 %sfd, 0
  br i1 %is_free, label %store_slot, label %find_slot_inc

find_slot_inc:
  %sl_next = add i64 %sl, 1
  br label %find_slot

store_slot:
  call void @net_set_blocking(i32 %new_fd)
  store i32 %new_fd, ptr %sfp, align 4
  call i32 @net_send_all(i32 %new_fd, ptr %shdr, i64 32)
  %tot_cli_inc = add i64 %total_cli_seen, 1
  br label %after_accept

slot_full:
  call i32 @close(i32 %new_fd)
  br label %after_accept

no_new_cli:
  br label %after_accept

after_accept:
  %force_key = phi i1 [ true, %store_slot ], [ false, %slot_full ], [ false, %no_new_cli ]
  %tot_cli_next = phi i64 [ %tot_cli_inc, %store_slot ], [ %total_cli_seen, %slot_full ], [ %total_cli_seen, %no_new_cli ]

  %got_yuv = call i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %f_in)
  %has_f = icmp ne i32 %got_yuv, 0
  br i1 %has_f, label %read_aud_chk, label %srv_eof

read_aud_chk:
  %has_fp = icmp ne ptr %f_pcm, null
  %want_a = icmp sgt i64 %aud_pf, 0
  %do_a = and i1 %has_fp, %want_a
  br i1 %do_a, label %read_aud, label %no_aud

read_aud:
  %sw = mul i64 %aud_pf, %ch
  %bw = shl i64 %sw, 1
  %gab = call i64 @fread(ptr %ain, i64 1, i64 %bw, ptr %f_pcm)
  %gs = lshr i64 %gab, 1
  %gaf = sdiv i64 %gs, %ch
  br label %do_enc

no_aud:
  br label %do_enc

do_enc:
  %af_this = phi i64 [ %gaf, %read_aud ], [ 0, %no_aud ]
  %mod_g = srem i64 %fidx, %gop
  %is_gk = icmp eq i64 %mod_g, 0
  %is_k  = or i1 %is_gk, %force_key
  %ft = select i1 %is_k, i64 0, i64 1

  %pbytes = call i64 @aaa_encode_frame(ptr %ctx, ptr %fhdr, i64 %fidx, i64 %ft, i64 %cur_qp, i64 %af_this, i64 48)

  ; Broadcast AAAF header + payload to all connected clients & poll for AAAB Nash beacons
  br label %bcast_loop

bcast_loop:
  %k = phi i64 [ 0, %do_enc ], [ %k_next, %bcast_latch ]
  %k_ok = icmp slt i64 %k, 32
  br i1 %k_ok, label %bcast_chk, label %nash_update

bcast_chk:
  %cfpk = getelementptr inbounds [32 x i32], ptr %cfds, i64 0, i64 %k
  %fdk = load i32, ptr %cfpk, align 4
  %active = icmp sge i32 %fdk, 0
  br i1 %active, label %send_cli, label %bcast_latch

send_cli:
  %r1 = call i32 @net_send_all(i32 %fdk, ptr %fhdr, i64 48)
  %ok1 = icmp eq i32 %r1, 0
  br i1 %ok1, label %send_pl, label %drop_cli

send_pl:
  %r2 = call i32 @net_send_all(i32 %fdk, ptr %pkt, i64 %pbytes)
  %ok2 = icmp eq i32 %r2, 0
  br i1 %ok2, label %poll_bcn, label %drop_cli

drop_cli:
  call i32 @close(i32 %fdk)
  store i32 -1, ptr %cfpk, align 4
  %chpk_d = getelementptr inbounds [32 x i32], ptr %c_has_fb, i64 0, i64 %k
  store i32 0, ptr %chpk_d, align 4
  br label %bcast_latch

poll_bcn:
  ; Non-blocking poll for 24-byte AAAB feedback beacon from client k
  %got_b = call i64 @recv(i32 %fdk, ptr %bcn, i64 24, i32 %msg_dw)
  %is_24 = icmp eq i64 %got_b, 24
  br i1 %is_24, label %chk_bcn_magic, label %bcast_latch

chk_bcn_magic:
  %bm = load i32, ptr %bcn, align 4
  %ok_bm = icmp eq i32 %bm, 1111572801 ; "AAAB"
  br i1 %ok_bm, label %store_bcn, label %bcast_latch

store_bcn:
  %b2 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 2
  %b3 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 3
  %b4 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 4
  %b5 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 5
  %vq = load float, ptr %b2, align 4
  %vl = load float, ptr %b3, align 4
  %vd = load float, ptr %b4, align 4
  %vw = load float, ptr %b5, align 4

  %k4 = mul i64 %k, 4
  %k4_1 = add i64 %k4, 1
  %k4_2 = add i64 %k4, 2
  %k4_3 = add i64 %k4, 3
  %fb0 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 %k4
  %fb1 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 %k4_1
  %fb2 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 %k4_2
  %fb3 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 %k4_3
  store float %vq, ptr %fb0, align 4
  store float %vl, ptr %fb1, align 4
  store float %vd, ptr %fb2, align 4
  store float %vw, ptr %fb3, align 4
  %chpk = getelementptr inbounds [32 x i32], ptr %c_has_fb, i64 0, i64 %k
  store i32 1, ptr %chpk, align 4
  br label %bcast_latch

bcast_latch:
  %k_next = add i64 %k, 1
  br label %bcast_loop

nash_update:
  ; Pack active clients' latest Nash feedback into dense array for @aaa_nash_encoder_step
  %dense_fb = alloca [1024 x float], align 16
  br label %pack_fb

pack_fb:
  %pi = phi i64 [ 0, %nash_update ], [ %pi_next, %pack_latch ]
  %nfb = phi i64 [ 0, %nash_update ], [ %nfb_next, %pack_latch ]
  %pmore = icmp slt i64 %pi, 32
  br i1 %pmore, label %pack_chk, label %run_nash

pack_chk:
  %phk = getelementptr inbounds [32 x i32], ptr %c_has_fb, i64 0, i64 %pi
  %hfb = load i32, ptr %phk, align 4
  %is_fb = icmp ne i32 %hfb, 0
  br i1 %is_fb, label %pack_copy, label %pack_skip

pack_copy:
  %sbase = mul i64 %pi, 4
  %dbase = mul i64 %nfb, 4
  %sf0 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 %sbase
  %df0 = getelementptr inbounds [1024 x float], ptr %dense_fb, i64 0, i64 %dbase
  %s1i = add i64 %sbase, 1
  %s2i = add i64 %sbase, 2
  %s3i = add i64 %sbase, 3
  %d1i = add i64 %dbase, 1
  %d2i = add i64 %dbase, 2
  %d3i = add i64 %dbase, 3
  %sf1 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 %s1i
  %sf2 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 %s2i
  %sf3 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 %s3i
  %df1 = getelementptr inbounds [1024 x float], ptr %dense_fb, i64 0, i64 %d1i
  %df2 = getelementptr inbounds [1024 x float], ptr %dense_fb, i64 0, i64 %d2i
  %df3 = getelementptr inbounds [1024 x float], ptr %dense_fb, i64 0, i64 %d3i
  %fv0 = load float, ptr %sf0, align 4
  %fv1 = load float, ptr %sf1, align 4
  %fv2 = load float, ptr %sf2, align 4
  %fv3 = load float, ptr %sf3, align 4
  store float %fv0, ptr %df0, align 4
  store float %fv1, ptr %df1, align 4
  store float %fv2, ptr %df2, align 4
  store float %fv3, ptr %df3, align 4
  %nfb_inc = add i64 %nfb, 1
  br label %pack_latch

pack_skip:
  br label %pack_latch

pack_latch:
  %nfb_next = phi i64 [ %nfb_inc, %pack_copy ], [ %nfb, %pack_skip ]
  %pi_next = add i64 %pi, 1
  br label %pack_fb

run_nash:
  %bf = sitofp i64 %pbytes to float
  %b8 = fmul float %bf, 8.0
  %bpp = fdiv float %b8, %pixels_f
  store float %bpp, ptr %ns3, align 4

  %tn = call double @aaa_now_sec()
  %cn = call double @aaa_cpu_sec()
  %dw = fsub double %tn, %t0
  %dc = fsub double %cn, %c0
  %dw_s = fadd double %dw, 1.000000e-05
  %ld0 = fdiv double %dc, %dw_s
  %ld1 = fdiv double %ld0, %hw_cores_d
  %ld_f = fptrunc double %ld1 to float
  store float %ld_f, ptr %ns5, align 4

  %next_qp = call i64 @aaa_nash_encoder_step(ptr %ns0, ptr %dense_fb, i64 %nfb)
  br label %srv_next

srv_next:
  %fidx_next = add i64 %fidx, 1
  br label %srv_loop

srv_eof:
  ; Send AAAE EOF packet to all active clients and close sockets
  %eof_hdr = alloca %AaaFrameHdr, align 4
  %eh0 = getelementptr inbounds %AaaFrameHdr, ptr %eof_hdr, i32 0, i32 0
  store i32 1161904449, ptr %eh0, align 4 ; "AAAE"
  br label %close_all

close_all:
  %ci2 = phi i64 [ 0, %srv_eof ], [ %ci2_next, %close_latch ]
  %cm2 = icmp slt i64 %ci2, 32
  br i1 %cm2, label %close_chk, label %srv_report

close_chk:
  %cfp2 = getelementptr inbounds [32 x i32], ptr %cfds, i64 0, i64 %ci2
  %fd2 = load i32, ptr %cfp2, align 4
  %is_act = icmp sge i32 %fd2, 0
  br i1 %is_act, label %send_eof_c, label %close_latch

send_eof_c:
  call i32 @net_send_all(i32 %fd2, ptr %eof_hdr, i64 48)
  call i32 @close(i32 %fd2)
  br label %close_latch

close_latch:
  %ci2_next = add i64 %ci2, 1
  br label %close_all

srv_report:
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  %wall = fsub double %t1, %t0
  %cpu  = fsub double %c1, %c0
  %wall_s = fadd double %wall, 1.000000e-09
  %nf_d = sitofp i64 %fidx to double
  %fps_m = fdiv double %nf_d, %wall_s
  %ld_r0 = fdiv double %cpu, %wall_s
  %ld_r1 = fdiv double %ld_r0, %hw_cores_d
  %load_pct = fmul double %ld_r1, 100.0
  %ngf = load float, ptr %ns6, align 4
  %ngd = fpext float %ngf to double

  call i32 (ptr, ...) @printf(ptr @.fmt_srv_done, i64 %fidx, i64 %tot_cli_next, double %fps_m, i64 %cur_qp, double %ngd, double %load_pct)

  call void @aaa_ctx_destroy(ptr %ctx)
  call i32 @close(i32 %lfd)
  call i32 @fclose(ptr %f_in)
  %has_p_c = icmp ne ptr %f_pcm, null
  br i1 %has_p_c, label %close_p, label %ret_ok

close_p:
  call i32 @fclose(ptr %f_pcm)
  br label %ret_ok

ret_ok:
  ret i32 0
}

; ---------------------------------------------------------------------------
; Self-Adapting Decoder Client (receives AAA1/AAAF, sends AAAB Nash beacons)
; ---------------------------------------------------------------------------
define i32 @aaa_client(ptr %host_ip, i64 %port, ptr %out_yuv_path, i64 %threads, ptr %out_pcm_path) {
entry:
  %fd = call i32 @socket(i32 2, i32 1, i32 0)
  %ok_s = icmp sge i32 %fd, 0
  br i1 %ok_s, label %do_conn, label %err_ret

err_ret:
  call i32 (ptr, ...) @printf(ptr @.fmt_net_err)
  ret i32 1

do_conn:
  %sa = alloca [16 x i8], align 4
  %ip32 = call i32 @inet_addr(ptr %host_ip)
  %port32 = trunc i64 %port to i32
  call void @aaa_plat_fill_sockaddr_in(ptr %sa, i32 %port32, i32 %ip32)
  %cr = call i32 @connect(i32 %fd, ptr %sa, i32 16)
  %ok_c = icmp eq i32 %cr, 0
  br i1 %ok_c, label %recv_shdr, label %err_close

err_close:
  call i32 @close(i32 %fd)
  call i32 (ptr, ...) @printf(ptr @.fmt_net_err)
  ret i32 1

recv_shdr:
  %shdr = alloca %AaaStreamHdr, align 4
  %rh = call i32 @net_recv_all(i32 %fd, ptr %shdr, i64 32)
  %ok_h = icmp eq i32 %rh, 0
  br i1 %ok_h, label %chk_m, label %err_close

chk_m:
  %s0 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 0
  %mag = load i32, ptr %s0, align 4
  %ok_m = icmp eq i32 %mag, 927023425 ; "AAA7"
  br i1 %ok_m, label %open_out, label %err_close

open_out:
  %f_out = call ptr @fopen(ptr %out_yuv_path, ptr @.m_wb)
  %ok_o = icmp ne ptr %f_out, null
  br i1 %ok_o, label %open_pcm_chk, label %err_close

open_pcm_chk:
  %has_p = icmp ne ptr %out_pcm_path, null
  br i1 %has_p, label %open_p, label %no_p

open_p:
  %fp_p = call ptr @fopen(ptr %out_pcm_path, ptr @.m_wb)
  br label %init_cli

no_p:
  br label %init_cli

init_cli:
  %f_pcm = phi ptr [ %fp_p, %open_p ], [ null, %no_p ]
  %s1 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 1
  %s2 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 2
  %s3 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 3
  %s4 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 4
  %s5 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 5
  %s6 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 6

  %w32 = load i32, ptr %s1, align 4
  %h32 = load i32, ptr %s2, align 4
  %fps32 = load i32, ptr %s3, align 4
  %sr32 = load i32, ptr %s4, align 4
  %ch32 = load i32, ptr %s5, align 4
  %gop32 = load i32, ptr %s6, align 4

  %w = zext i32 %w32 to i64
  %h = zext i32 %h32 to i64
  %fps = zext i32 %fps32 to i64
  %sr = zext i32 %sr32 to i64
  %ch = zext i32 %ch32 to i64
  %gop = zext i32 %gop32 to i64

  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads)
  %p47 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47
  %p49 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49
  %arec = load ptr, ptr %p47, align 8
  %pkt  = load ptr, ptr %p49, align 8

  %fhdr = alloca %AaaFrameHdr, align 4
  %bcn  = alloca %AaaBeacon, align 4
  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double
  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %cli_loop

cli_loop:
  %fidx = phi i64 [ 0, %init_cli ], [ %fidx_next, %cli_next ]
  %beacons = phi i64 [ 0, %init_cli ], [ %bcn_next, %cli_next ]

  %rf = call i32 @net_recv_all(i32 %fd, ptr %fhdr, i64 48)
  %ok_rf = icmp eq i32 %rf, 0
  br i1 %ok_rf, label %chk_fmag, label %cli_done

chk_fmag:
  %h0 = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 0
  %fm = load i32, ptr %h0, align 4
  %is_eof = icmp eq i32 %fm, 1161904449 ; "AAAE"
  br i1 %is_eof, label %cli_done, label %recv_pl

recv_pl:
  %h14 = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 14
  %pl32 = load i32, ptr %h14, align 4
  %pl64 = zext i32 %pl32 to i64
  %rp = call i32 @net_recv_all(i32 %fd, ptr %pkt, i64 %pl64)
  %ok_rp = icmp eq i32 %rp, 0
  br i1 %ok_rp, label %do_dec, label %cli_done

do_dec:
  %tn = call double @aaa_now_sec()
  %cn = call double @aaa_cpu_sec()
  %dw = fsub double %tn, %t0
  %dc = fsub double %cn, %c0
  %dw_s = fadd double %dw, 1.000000e-05
  %ld0 = fdiv double %dc, %dw_s
  %ld1 = fdiv double %ld0, %hw_cores_d
  %ld_f = fptrunc double %ld1 to float

  call i32 @aaa_decode_frame(ptr %ctx, ptr %fhdr, ptr %pkt, float %ld_f)
  call void @aaa_ctx_write_yuv_file(ptr %ctx, ptr %f_out)

  %h8 = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 8
  %af32 = load i32, ptr %h8, align 4
  %af = zext i32 %af32 to i64
  %has_pf = icmp ne ptr %f_pcm, null
  %has_af = icmp sgt i64 %af, 0
  %wr_a = and i1 %has_pf, %has_af
  br i1 %wr_a, label %do_wr_a, label %send_bcn

do_wr_a:
  %ns = mul i64 %af, %ch
  %nb = shl i64 %ns, 1
  call i64 @fwrite(ptr %arec, i64 1, i64 %nb, ptr %f_pcm)
  br label %send_bcn

send_bcn:
  ; Send 24-byte AAAB Nash feedback beacon back to encoder!
  %ds5 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42, i64 5
  %ds6 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42, i64 6
  %pref_qp = load float, ptr %ds5, align 4
  %loss_pr = load float, ptr %ds6, align 4

  %b0 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 0
  %b1 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 1
  %b2 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 2
  %b3 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 3
  %b4 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 4
  %b5 = getelementptr inbounds %AaaBeacon, ptr %bcn, i32 0, i32 5
  store i32 1111572801, ptr %b0, align 4 ; "AAAB"
  %fid32 = trunc i64 %fidx to i32
  store i32 %fid32, ptr %b1, align 4
  store float %pref_qp, ptr %b2, align 4
  store float %ld_f, ptr %b3, align 4
  store float %loss_pr, ptr %b4, align 4
  store float 1.0, ptr %b5, align 4
  %sb = call i32 @net_send_all(i32 %fd, ptr %bcn, i64 24)
  %bcn_inc = add i64 %beacons, 1
  %bcn_next = select i1 true, i64 %bcn_inc, i64 %beacons
  br label %cli_next

cli_next:
  call void @aaa_ctx_swap_ref(ptr %ctx)
  %fidx_next = add i64 %fidx, 1
  br label %cli_loop

cli_done:
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  %wall = fsub double %t1, %t0
  %cpu  = fsub double %c1, %c0
  %wall_s = fadd double %wall, 1.000000e-09
  %nf_d = sitofp i64 %fidx to double
  %fps_m = fdiv double %nf_d, %wall_s
  %ld_d0 = fdiv double %cpu, %wall_s
  %ld_d1 = fdiv double %ld_d0, %hw_cores_d
  %load_pct = fmul double %ld_d1, 100.0

  call i32 (ptr, ...) @printf(ptr @.fmt_cli_done, i64 %fidx, i64 %w, i64 %h, double %fps_m, double %load_pct, i64 %beacons)

  call void @aaa_ctx_destroy(ptr %ctx)
  call i32 @close(i32 %fd)
  call i32 @fclose(ptr %f_out)
  %hp = icmp ne ptr %f_pcm, null
  br i1 %hp, label %cl_p, label %ret_ok

cl_p:
  call i32 @fclose(ptr %f_pcm)
  br label %ret_ok

ret_ok:
  ret i32 0
}
