; Adaptive Audio-visual Autoencoder (AAA12) — Multi-Client Nash Network Streaming (Pure LLVM IR)
; Serves an unknown, dynamic list of up to 32 concurrent decoder instances over POSIX TCP,
; transmits 32-byte AAA12 header + 16384-byte neural weights + per-frame neural latent packets,
; ingests 24-byte AAAB Nash feedback beacons, and runs @aaa_nash_encoder_step toward Nash equilibrium.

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
declare i64 @aaa_audio_plan(ptr, ptr, i64, i64, i64)
declare i64 @aaa_read_audio(ptr, ptr, i64, i64, i64, i64)
declare i64  @fwrite(ptr, i64, i64, ptr)
declare i32  @fclose(ptr)
declare i32  @printf(ptr, ...)
declare i32  @fflush(ptr)
declare ptr  @calloc(i64, i64)
declare void @free(ptr)

declare i32  @aaa_plat_sol_socket()
declare i32  @aaa_plat_so_reuseaddr()
declare i32  @aaa_plat_o_nonblock()
declare i32  @aaa_plat_msg_dontwait()
declare void @aaa_plat_fill_sockaddr_in(ptr, i32, i32)

declare ptr    @aaa_ctx_create(i64, i64, i64, i64, i64, i64, i64)
declare void   @aaa_ctx_destroy(ptr)
declare ptr    @aaa_ctx_get_weights(ptr)
declare ptr    @aaa_ctx_get_pcm(ptr)
declare ptr    @aaa_ctx_get_dec_state(ptr)
declare i32    @aaa_ctx_get_last_aud_frames(ptr)
declare i32    @aaa_ctx_read_gbr_file(ptr, ptr)
declare void   @aaa_ctx_write_gbr_file(ptr, ptr)
declare void   @aaa_ctx_swap_ref(ptr)
declare float  @aaa9_qp_to_qstep(i64)
declare i64    @aaa_encode_frame(ptr, ptr, i64, i64, float, i64)
declare i32    @aaa_decode_frame(ptr, ptr, i64, float)
declare float  @aaa_nash_encoder_step(ptr, ptr, ptr, i64, float)
declare double @aaa_now_sec()
declare double @aaa_cpu_sec()
declare i64    @aaa_hw_cores()

%Aaa9StreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }
%Aaa9FrameHdr  = type { i8, i8, i16, i16, i16, i32, i32 }
%AaaBeacon     = type { i32, i32, float, float, float, float }

@.m_rb = private unnamed_addr constant [3 x i8] c"rb\00"
@.m_wb = private unnamed_addr constant [3 x i8] c"wb\00"
@.fmt_srv_start = private unnamed_addr constant [64 x i8] c"AAA12 server: listening on port %lld (waiting for %lld cli)...\0A\00"
@.fmt_srv_done  = private unnamed_addr constant [106 x i8] c"AAA12 server: %lld frames sent to %lld clients | %.2f FPS | eq_qp=%lld | Nash gap=%.4f | CPU load=%.1f%%\0A\00"
@.fmt_cli_done  = private unnamed_addr constant [91 x i8] c"AAA12 client: %lld frames decoded (%lldx%lld) | %.2f FPS | CPU load=%.1f%% | beacons=%lld\0A\00"
@.fmt_net_err   = private unnamed_addr constant [38 x i8] c"AAA12 NET ERROR: socket/connect fail\0A\00"

define private void @net_set_blocking(i32 %fd) {
entry:
  %fl0  = call i32 (i32, i32, ...) @fcntl(i32 %fd, i32 3)
  %nb   = call i32 @aaa_plat_o_nonblock()
  %mask = xor i32 %nb, -1
  %fl1  = and i32 %fl0, %mask
  %r    = call i32 (i32, i32, ...) @fcntl(i32 %fd, i32 4, i32 %fl1)
  ret void
}

define private i32 @net_send_all(i32 %fd, ptr %buf, i64 %len) {
entry:
  br label %loop
loop:
  %sent = phi i64 [ 0, %entry ], [ %sent_n, %ok ]
  %more = icmp slt i64 %sent, %len
  br i1 %more, label %go, label %done
go:
  %p = getelementptr i8, ptr %buf, i64 %sent
  %r = sub i64 %len, %sent
  %n = call i64 @send(i32 %fd, ptr %p, i64 %r, i32 0)
  %ok_n = icmp sgt i64 %n, 0
  br i1 %ok_n, label %ok, label %err
ok:
  %sent_n = add i64 %sent, %n
  br label %loop
done:
  ret i32 0
err:
  ret i32 -1
}

define private i32 @net_recv_all(i32 %fd, ptr %buf, i64 %len) {
entry:
  br label %loop
loop:
  %got  = phi i64 [ 0, %entry ], [ %got_n, %ok ]
  %more = icmp slt i64 %got, %len
  br i1 %more, label %go, label %done
go:
  %p = getelementptr i8, ptr %buf, i64 %got
  %r = sub i64 %len, %got
  %n = call i64 @recv(i32 %fd, ptr %p, i64 %r, i32 0)
  %ok_n = icmp sgt i64 %n, 0
  br i1 %ok_n, label %ok, label %err
ok:
  %got_n = add i64 %got, %n
  br label %loop
done:
  ret i32 0
err:
  ret i32 -1
}

define i32 @aaa_serve(i64 %port, ptr %in_gbr, i64 %w, i64 %h, i64 %fps, i64 %qp, i64 %threads, ptr %in_pcm, i64 %sr, i64 %ch, i64 %min_cli) {
entry:
  %fin = call ptr @fopen(ptr %in_gbr, ptr @.m_rb)
  %ok_in = icmp ne ptr %fin, null
  br i1 %ok_in, label %mk_sock, label %fail
mk_sock:
  %lfd = call i32 @socket(i32 2, i32 1, i32 0)
  %ok_s = icmp sge i32 %lfd, 0
  br i1 %ok_s, label %bind_sock, label %fail
bind_sock:
  %one = alloca i32, align 4
  store i32 1, ptr %one, align 4
  %sol = call i32 @aaa_plat_sol_socket()
  %sor = call i32 @aaa_plat_so_reuseaddr()
  %so  = call i32 @setsockopt(i32 %lfd, i32 %sol, i32 %sor, ptr %one, i32 4)
  %sa  = alloca [16 x i8], align 4
  %p32 = trunc i64 %port to i32
  call void @aaa_plat_fill_sockaddr_in(ptr %sa, i32 %p32, i32 0)
  %br  = call i32 @bind(i32 %lfd, ptr %sa, i32 16)
  %ok_b = icmp eq i32 %br, 0
  br i1 %ok_b, label %do_listen, label %fail_sock
do_listen:
  %lr  = call i32 @listen(i32 %lfd, i32 32)
  %listening = icmp eq i32 %lr, 0
  br i1 %listening, label %ready, label %fail_sock
ready:
  %fl0 = call i32 (i32, i32, ...) @fcntl(i32 %lfd, i32 3)
  %nb  = call i32 @aaa_plat_o_nonblock()
  %fl1 = or i32 %fl0, %nb
  %fr  = call i32 (i32, i32, ...) @fcntl(i32 %lfd, i32 4, i32 %fl1)
  %ps  = call i32 (ptr, ...) @printf(ptr @.fmt_srv_start, i64 %port, i64 %min_cli)
  %flushed = call i32 @fflush(ptr null)

  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %threads, i64 1)
  %wt  = call ptr @aaa_ctx_get_weights(ptr %ctx)

  %hdr = alloca %Aaa9StreamHdr, align 4
  %h1  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 1
  %h2  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 2
  %h3  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 3
  %h4  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 4
  %h5  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 5
  %h6  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 6
  %h7  = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 7
  %w32  = trunc i64 %w to i32
  %h32  = trunc i64 %h to i32
  %f32  = trunc i64 %fps to i32
  %sr32 = trunc i64 %sr to i32
  %ch32 = trunc i64 %ch to i32
  store i32 842088769, ptr %hdr, align 4
  store i32 12,    ptr %h1, align 4
  store i32 %w32,  ptr %h2, align 4
  store i32 %h32,  ptr %h3, align 4
  store i32 %f32,  ptr %h4, align 4
  store i32 %sr32, ptr %h5, align 4
  store i32 %ch32, ptr %h6, align 4
  store i32 0,     ptr %h7, align 4

  %cfds   = call ptr @calloc(i64 32, i64 4)
  %nstate = call ptr @calloc(i64 16, i64 4)
  %cqp    = call ptr @calloc(i64 1024, i64 4)
  %cload  = call ptr @calloc(i64 1024, i64 4)
  %qpf0   = sitofp i64 %qp to float
  store float %qpf0, ptr %nstate, align 4

  ; Wait for min_cli initial clients
  br label %wait_cli

wait_cli:
  %nc = phi i64 [ 0, %ready ], [ %nc_n, %wait_next ]
  %enough = icmp sge i64 %nc, %min_cli
  br i1 %enough, label %start_stream, label %try_acc
try_acc:
  %cfd = call i32 @accept(i32 %lfd, ptr null, ptr null)
  %got_c = icmp sge i32 %cfd, 0
  br i1 %got_c, label %reg_cli, label %wait_sleep
reg_cli:
  call void @net_set_blocking(i32 %cfd)
  %s1 = call i32 @net_send_all(i32 %cfd, ptr %hdr, i64 32)
  %s2 = call i32 @net_send_all(i32 %cfd, ptr %wt, i64 16384)
  %pfd = getelementptr i32, ptr %cfds, i64 %nc
  store i32 %cfd, ptr %pfd, align 4
  %nc_inc = add i64 %nc, 1
  br label %wait_next
wait_sleep:
  %us = call i32 @usleep(i32 5000)
  br label %wait_next
wait_next:
  %nc_n = phi i64 [ %nc_inc, %reg_cli ], [ %nc, %wait_sleep ]
  br label %wait_cli

start_stream:
  %has_p = icmp ne ptr %in_pcm, null
  br i1 %has_p, label %open_p, label %no_p
open_p:
  %fp = call ptr @fopen(ptr %in_pcm, ptr @.m_rb)
  br label %loop_init
no_p:
  br label %loop_init

loop_init:
  %pcm_fp = phi ptr [ %fp, %open_p ], [ null, %no_p ]
  %fbuf   = call ptr @calloc(i64 8388608, i64 1)
  %bcn    = alloca %AaaBeacon, align 4
  %slack = call i64 @aaa_audio_plan(ptr %fin, ptr %pcm_fp, i64 %w, i64 %h, i64 %ch)
  %missing = icmp eq ptr %pcm_fp, null
  %failed = and i1 %has_p, %missing
  %invalid = icmp slt i64 %slack, 0
  %input_bad = or i1 %failed, %invalid
  %aud_pf = udiv i64 %sr, %fps
  %t0     = call double @aaa_now_sec()
  %c0     = call double @aaa_cpu_sec()
  %dw     = call i32 @aaa_plat_msg_dontwait()
  br label %srv_loop

srv_loop:
  %fidx  = phi i64   [ 0, %loop_init ], [ %fidx_n, %srv_next ]
  %ncli  = phi i64   [ %nc, %loop_init ], [ %ncli_u, %srv_next ]
  %gap_l = phi float [ 0.0, %loop_init ], [ %gap_n, %srv_next ]
  br i1 %input_bad, label %srv_done, label %read_video
read_video:
  %got_y = call i32 @aaa_ctx_read_gbr_file(ptr %ctx, ptr %fin)
  %has_f = icmp ne i32 %got_y, 0
  br i1 %has_f, label %check_dyn_acc, label %srv_done

check_dyn_acc:
  ; Non-blocking accept for dynamically joining clients
  %lt32 = icmp slt i64 %ncli, 32
  br i1 %lt32, label %dyn_acc, label %read_aud
dyn_acc:
  %nfd = call i32 @accept(i32 %lfd, ptr null, ptr null)
  %g_n = icmp sge i32 %nfd, 0
  br i1 %g_n, label %add_dyn, label %read_aud
add_dyn:
  call void @net_set_blocking(i32 %nfd)
  %ds1 = call i32 @net_send_all(i32 %nfd, ptr %hdr, i64 32)
  %ds2 = call i32 @net_send_all(i32 %nfd, ptr %wt, i64 16384)
  %pfd2 = getelementptr i32, ptr %cfds, i64 %ncli
  store i32 %nfd, ptr %pfd2, align 4
  %ncli_inc = add i64 %ncli, 1
  br label %read_aud

read_aud:
  %ncli_u = phi i64 [ %ncli, %check_dyn_acc ], [ %ncli, %dyn_acc ], [ %ncli_inc, %add_dyn ]
  %has_pf = icmp ne ptr %pcm_fp, null
  br i1 %has_pf, label %do_rd_a, label %no_a
do_rd_a:
  %pcm_b = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %af_g = call i64 @aaa_read_audio(ptr %pcm_fp, ptr %pcm_b, i64 %ch, i64 %aud_pf, i64 %slack, i64 %fidx)
  %pcm_ok = icmp sge i64 %af_g, 0
  br i1 %pcm_ok, label %do_enc, label %srv_done
no_a:
  br label %do_enc

do_enc:
  %af_c  = phi i64 [ %af_g, %do_rd_a ], [ 0, %no_a ]
  %qp_f  = load float, ptr %nstate, align 4
  %qp_i  = fptosi float %qp_f to i64
  %qs    = call float @aaa9_qp_to_qstep(i64 %qp_i)
  %m30   = urem i64 %fidx, 30
  %ik    = icmp eq i64 %m30, 0
  %ik64  = zext i1 %ik to i64
  %fb    = call i64 @aaa_encode_frame(ptr %ctx, ptr %fbuf, i64 8388608, i64 %ik64, float %qs, i64 %af_c)
  call void @aaa_ctx_swap_ref(ptr %ctx)

  ; Broadcast to all connected clients & poll AAAB Nash feedback beacons
  br label %bcast

bcast:
  %ci = phi i64 [ 0, %do_enc ], [ %ci_n, %bcast_next ]
  %bc = phi i64 [ 0, %do_enc ], [ %bc_n, %bcast_next ]
  %cm = icmp slt i64 %ci, %ncli_u
  br i1 %cm, label %send_one, label %do_nash
send_one:
  %p_cfd = getelementptr i32, ptr %cfds, i64 %ci
  %cfd_i = load i32, ptr %p_cfd, align 4
  %alive = icmp sge i32 %cfd_i, 0
  br i1 %alive, label %tx_one, label %bcast_next
tx_one:
  %sr_c = call i32 @net_send_all(i32 %cfd_i, ptr %fbuf, i64 %fb)
  %bad  = icmp ne i32 %sr_c, 0
  br i1 %bad, label %drop_cli, label %poll_bcn
drop_cli:
  %cl_c = call i32 @close(i32 %cfd_i)
  store i32 -1, ptr %p_cfd, align 4
  br label %bcast_next
poll_bcn:
  %rn = call i64 @recv(i32 %cfd_i, ptr %bcn, i64 24, i32 %dw)
  %got_b = icmp eq i64 %rn, 24
  br i1 %got_b, label %rec_bcn, label %bcast_next
rec_bcn:
  %bmag = load i32, ptr %bcn, align 4
  %bm_ok = icmp eq i32 %bmag, 1111572801 ; "AAAB"
  br i1 %bm_ok, label %store_bcn, label %bcast_next
store_bcn:
  %p_bqp = getelementptr %AaaBeacon, ptr %bcn, i32 0, i32 2
  %p_bld = getelementptr %AaaBeacon, ptr %bcn, i32 0, i32 3
  %bqp   = load float, ptr %p_bqp, align 4
  %bld   = load float, ptr %p_bld, align 4
  %pcq   = getelementptr float, ptr %cqp, i64 %bc
  %pcl   = getelementptr float, ptr %cload, i64 %bc
  store float %bqp, ptr %pcq, align 4
  store float %bld, ptr %pcl, align 4
  %bc_inc = add i64 %bc, 1
  br label %bcast_next
bcast_next:
  %bc_n = phi i64 [ %bc, %send_one ], [ %bc, %drop_cli ], [ %bc, %poll_bcn ], [ %bc, %rec_bcn ], [ %bc_inc, %store_bcn ]
  %ci_n = add i64 %ci, 1
  br label %bcast

do_nash:
  %gap_n = call float @aaa_nash_encoder_step(ptr %nstate, ptr %cqp, ptr %cload, i64 %bc, float 0.20)
  br label %srv_next

srv_next:
  %fidx_n = add i64 %fidx, 1
  br label %srv_loop

srv_done:
  %final_clients = phi i64 [ %ncli, %srv_loop ], [ %ncli, %read_video ], [ %ncli_u, %do_rd_a ]
  %bad_input = phi i1 [ true, %srv_loop ], [ false, %read_video ], [ true, %do_rd_a ]
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  call i64 @aaa_net_finish(ptr %cfds, i64 %final_clients, i32 5000)
  br label %print_srv

print_srv:
  %cl_l = call i32 @close(i32 %lfd)
  %dt0  = fsub double %t1, %t0
  %dtok = fcmp ogt double %dt0, 1.0e-6
  %dt   = select i1 %dtok, double %dt0, double 1.0e-6
  %dc   = fsub double %c1, %c0
  %crs  = call i64 @aaa_hw_cores()
  %cf_d = sitofp i64 %crs to double
  %den  = fmul double %dt, %cf_d
  %ld0  = fdiv double %dc, %den
  %ldp  = fmul double %ld0, 100.0
  %ff   = sitofp i64 %fidx to double
  %fpsm = fdiv double %ff, %dt
  %eqf  = load float, ptr %nstate, align 4
  %eqi  = fptosi float %eqf to i64
  %gapd = fpext float %gap_l to double
  %ps2  = call i32 (ptr, ...) @printf(ptr @.fmt_srv_done, i64 %fidx, i64 %final_clients, double %fpsm, i64 %eqi, double %gapd, double %ldp)

  call void @free(ptr %fbuf)
  call void @free(ptr %cfds)
  call void @free(ptr %nstate)
  call void @free(ptr %cqp)
  call void @free(ptr %cload)
  call void @aaa_ctx_destroy(ptr %ctx)
  %ci1 = call i32 @fclose(ptr %fin)
  %hp2 = icmp ne ptr %pcm_fp, null
  br i1 %hp2, label %clp, label %ret0
clp:
  %cp2 = call i32 @fclose(ptr %pcm_fp)
  br label %ret0
ret0:
  %status = zext i1 %bad_input to i32
  ret i32 %status

fail_sock:
  %cs = call i32 @close(i32 %lfd)
  br label %fail
fail:
  %pe = call i32 (ptr, ...) @printf(ptr @.fmt_net_err)
  ret i32 1
}

define i32 @aaa_client(ptr %host, i64 %port, ptr %out_gbr, i64 %threads, ptr %out_pcm) {
entry:
  %sfd = call i32 @socket(i32 2, i32 1, i32 0)
  %ok_s = icmp sge i32 %sfd, 0
  br i1 %ok_s, label %do_conn, label %fail
do_conn:
  %ip  = call i32 @inet_addr(ptr %host)
  %p32 = trunc i64 %port to i32
  %sa  = alloca [16 x i8], align 4
  call void @aaa_plat_fill_sockaddr_in(ptr %sa, i32 %p32, i32 %ip)
  %cr  = call i32 @connect(i32 %sfd, ptr %sa, i32 16)
  %ok_c = icmp eq i32 %cr, 0
  br i1 %ok_c, label %rd_hdr, label %fail_sock
rd_hdr:
  %hdr = alloca %Aaa9StreamHdr, align 4
  %rh  = call i32 @net_recv_all(i32 %sfd, ptr %hdr, i64 32)
  %ok_h = icmp eq i32 %rh, 0
  br i1 %ok_h, label %setup, label %fail_sock
setup:
  %magic = load i32, ptr %hdr, align 4
  %rgb = icmp eq i32 %magic, 842088769
  br i1 %rgb, label %rgb_setup, label %fail_sock
rgb_setup:
  %h2   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 2
  %h3   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 3
  %h4   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 4
  %h5   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 5
  %h6   = getelementptr %Aaa9StreamHdr, ptr %hdr, i32 0, i32 6
  %w32  = load i32, ptr %h2, align 4
  %h32  = load i32, ptr %h3, align 4
  %f32  = load i32, ptr %h4, align 4
  %sr32 = load i32, ptr %h5, align 4
  %ch32 = load i32, ptr %h6, align 4
  %w64  = zext i32 %w32 to i64
  %h64  = zext i32 %h32 to i64
  %f64  = zext i32 %f32 to i64
  %sr64 = zext i32 %sr32 to i64
  %ch64 = zext i32 %ch32 to i64

  %ctx = call ptr @aaa_ctx_create(i64 %w64, i64 %h64, i64 %f64, i64 %sr64, i64 %ch64, i64 %threads, i64 0)
  %wt  = call ptr @aaa_ctx_get_weights(ptr %ctx)
  %rw  = call i32 @net_recv_all(i32 %sfd, ptr %wt, i64 16384)
  %fout = call ptr @fopen(ptr %out_gbr, ptr @.m_wb)
  %has_op = icmp ne ptr %out_pcm, null
  br i1 %has_op, label %op_p, label %no_p
op_p:
  %fp = call ptr @fopen(ptr %out_pcm, ptr @.m_wb)
  br label %cli_init
no_p:
  br label %cli_init

cli_init:
  %pcm_fp = phi ptr [ %fp, %op_p ], [ null, %no_p ]
  %fbuf   = call ptr @calloc(i64 8388608, i64 1)
  %bcn    = alloca %AaaBeacon, align 4
  %t0     = call double @aaa_now_sec()
  %c0     = call double @aaa_cpu_sec()
  br label %cli_loop

cli_loop:
  %fidx = phi i64 [ 0, %cli_init ], [ %fidx_n, %cli_next ]
  %nbcn = phi i64 [ 0, %cli_init ], [ %nbcn_n, %cli_next ]
  %r1   = call i32 @net_recv_all(i32 %sfd, ptr %fbuf, i64 16)
  %ok1  = icmp eq i32 %r1, 0
  br i1 %ok1, label %rd_pay, label %cli_done
rd_pay:
  %fh6  = getelementptr %Aaa9FrameHdr, ptr %fbuf, i32 0, i32 6
  %pb32 = load i32, ptr %fh6, align 1
  %pb64 = zext i32 %pb32 to i64
  %payp = getelementptr i8, ptr %fbuf, i64 16
  %r2   = call i32 @net_recv_all(i32 %sfd, ptr %payp, i64 %pb64)
  %ok2  = icmp eq i32 %r2, 0
  br i1 %ok2, label %do_dec, label %cli_done
do_dec:
  %flen = add i64 16, %pb64
  %rc   = call i32 @aaa_decode_frame(ptr %ctx, ptr %fbuf, i64 %flen, float 0.20)
  %okd  = icmp eq i32 %rc, 0
  br i1 %okd, label %wr_out, label %cli_done
wr_out:
  call void @aaa_ctx_write_gbr_file(ptr %ctx, ptr %fout)
  %af32 = call i32 @aaa_ctx_get_last_aud_frames(ptr %ctx)
  %af64 = zext i32 %af32 to i64
  %hp   = icmp ne ptr %pcm_fp, null
  %ha   = icmp sgt i64 %af64, 0
  %dwp  = and i1 %hp, %ha
  br i1 %dwp, label %wr_pcm, label %send_bcn
wr_pcm:
  %pcmb = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %ns   = mul i64 %af64, %ch64
  %wp   = call i64 @fwrite(ptr %pcmb, i64 2, i64 %ns, ptr %pcm_fp)
  br label %send_bcn
send_bcn:
  call void @aaa_ctx_swap_ref(ptr %ctx)
  ; Send AAAB Nash feedback beacon every 5 frames
  %m5 = urem i64 %fidx, 5
  %db = icmp eq i64 %m5, 0
  br i1 %db, label %tx_bcn, label %cli_next
tx_bcn:
  %ds   = call ptr @aaa_ctx_get_dec_state(ptr %ctx)
  %pqp  = getelementptr float, ptr %ds, i64 3
  %qp_p = load float, ptr %pqp, align 4
  %b1   = getelementptr %AaaBeacon, ptr %bcn, i32 0, i32 1
  %b2   = getelementptr %AaaBeacon, ptr %bcn, i32 0, i32 2
  %b3   = getelementptr %AaaBeacon, ptr %bcn, i32 0, i32 3
  %b4   = getelementptr %AaaBeacon, ptr %bcn, i32 0, i32 4
  %b5   = getelementptr %AaaBeacon, ptr %bcn, i32 0, i32 5
  store i32 1111572801, ptr %bcn, align 4 ; "AAAB"
  %f32i = trunc i64 %fidx to i32
  store i32 %f32i,  ptr %b1, align 4
  store float %qp_p, ptr %b2, align 4
  store float 0.20,  ptr %b3, align 4
  store float 0.0,   ptr %b4, align 4
  store float 0.0,   ptr %b5, align 4
  %sb = call i32 @net_send_all(i32 %sfd, ptr %bcn, i64 24)
  %nb_inc = add i64 %nbcn, 1
  br label %cli_next
cli_next:
  %nbcn_n = phi i64 [ %nbcn, %send_bcn ], [ %nb_inc, %tx_bcn ]
  %fidx_n = add i64 %fidx, 1
  br label %cli_loop

cli_done:
  %t1   = call double @aaa_now_sec()
  %c1   = call double @aaa_cpu_sec()
  %dt0  = fsub double %t1, %t0
  %dtok = fcmp ogt double %dt0, 1.0e-6
  %dt   = select i1 %dtok, double %dt0, double 1.0e-6
  %dc   = fsub double %c1, %c0
  %crs  = call i64 @aaa_hw_cores()
  %cf_d = sitofp i64 %crs to double
  %den  = fmul double %dt, %cf_d
  %ld0  = fdiv double %dc, %den
  %ldp  = fmul double %ld0, 100.0
  %ff   = sitofp i64 %fidx to double
  %fpsm = fdiv double %ff, %dt
  %pc   = call i32 (ptr, ...) @printf(ptr @.fmt_cli_done, i64 %fidx, i64 %w64, i64 %h64, double %fpsm, double %ldp, i64 %nbcn)

  call void @free(ptr %fbuf)
  call void @aaa_ctx_destroy(ptr %ctx)
  %cs = call i32 @close(i32 %sfd)
  %cf = call i32 @fclose(ptr %fout)
  %hp2 = icmp ne ptr %pcm_fp, null
  br i1 %hp2, label %clp, label %ret0
clp:
  %cp = call i32 @fclose(ptr %pcm_fp)
  br label %ret0
ret0:
  ret i32 0

fail_sock:
  %cs2 = call i32 @close(i32 %sfd)
  br label %fail
fail:
  %pe = call i32 (ptr, ...) @printf(ptr @.fmt_net_err)
  ret i32 1
}

; Half close every writer first so a slow decoder cannot defer another
; peer's EOF. Drain trailing feedback fairly until EOF or a shared deadline.
; Return the number of clients still pending at expiry. All fds are consumed.
declare i32 @shutdown(i32, i32)
define i64 @aaa_net_finish(ptr %fds, i64 %count, i32 %rounds) {
entry:
  %scratch = alloca [4096 x i8], align 8
  %flags = call i32 @aaa_plat_msg_dontwait()
  %start = call double @aaa_now_sec()
  %ticks = uitofp i32 %rounds to double
  %period = fmul double %ticks, 1.0e-3
  %deadline = fadd double %start, %period
  br label %begin
begin:
  %j = phi i64 [0, %entry], [%j1, %advance]
  %more = icmp ult i64 %j, %count
  br i1 %more, label %check, label %scan
check:
  %slot = getelementptr i32, ptr %fds, i64 %j
  %s = load i32, ptr %slot, align 4
  %valid = icmp sge i32 %s, 0
  br i1 %valid, label %half, label %advance
half:
  call i32 @shutdown(i32 %s, i32 1)
  br label %advance
advance:
  %j1 = add i64 %j, 1
  br label %begin
scan:
  %left = phi i32 [%rounds, %begin], [%next, %pause]
  %now = call double @aaa_now_sec()
  %expired = fcmp oge double %now, %deadline
  %exhausted = icmp eq i32 %left, 0
  %final = or i1 %expired, %exhausted
  br label %loop
loop:
  %i = phi i64 [0, %scan], [%i1, %step]
  %pending = phi i64 [0, %scan], [%total, %step]
  %has = icmp ult i64 %i, %count
  br i1 %has, label %get, label %done
get:
  %p = getelementptr i32, ptr %fds, i64 %i
  %fd = load i32, ptr %p, align 4
  %live = icmp sge i32 %fd, 0
  br i1 %live, label %read, label %step
read:
  %n = call i64 @recv(i32 %fd, ptr %scratch, i64 4096, i32 %flags)
  %waiting = icmp ne i64 %n, 0
  %inc = zext i1 %waiting to i64
  %sum = add i64 %pending, %inc
  %keep = select i1 %final, i1 false, i1 %waiting
  br i1 %keep, label %step, label %release
release:
  call i32 @close(i32 %fd)
  store i32 -1, ptr %p, align 4
  br label %step
step:
  %total = phi i64 [%pending, %get], [%sum, %read], [%sum, %release]
  %i1 = add i64 %i, 1
  br label %loop
done:
  %empty = icmp eq i64 %pending, 0
  %stop = or i1 %empty, %final
  br i1 %stop, label %exit, label %pause
pause:
  call i32 @usleep(i32 1000)
  %next = sub i32 %left, 1
  br label %scan
exit:
  ret i64 %pending
}
