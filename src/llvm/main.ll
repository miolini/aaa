; Adaptive Audio-visual Autoencoder (AAA) — CLI Driver (Pure LLVM IR)
; Architecture-agnostic entrypoint for encode, decode, bench, serve, client.

declare i32 @aaa_encode_file(ptr, ptr, i64, i64, i64, i64, i64, ptr, i64, i64)
declare i32 @aaa_encode_cbr_file(ptr, ptr, i64, i64, i64, i64, i64, ptr, i64, i64, i64)
declare i32 @aaa_decode_file(ptr, ptr, i64, ptr)
declare i32 @aaa_bench_file(ptr, i64, i64, i64, i64, i64)
declare i32 @aaa_serve(i64, ptr, i64, i64, i64, i64, i64, ptr, i64, i64, i64)
declare i32 @aaa_client(ptr, i64, ptr, i64, ptr)

declare i32 @strcmp(ptr, ptr)
declare i64 @strtol(ptr, ptr, i32)
declare i32 @printf(ptr, ...)
declare ptr @signal(i32, ptr)

@.cmd_encode = private unnamed_addr constant [7 x i8] c"encode\00"
@.cmd_enccbr = private unnamed_addr constant [11 x i8] c"encode-cbr\00"
@.cmd_decode = private unnamed_addr constant [7 x i8] c"decode\00"
@.cmd_bench  = private unnamed_addr constant [6 x i8] c"bench\00"
@.cmd_serve  = private unnamed_addr constant [6 x i8] c"serve\00"
@.cmd_client = private unnamed_addr constant [7 x i8] c"client\00"
@.dash       = private unnamed_addr constant [2 x i8] c"-\00"

@.usage = private unnamed_addr constant [434 x i8] c"Adaptive Audio-visual Autoencoder (AAA) — Pure LLVM IR + MLIR Codec\0AUsage:\0A  aaa encode <in.yuv> <out.aaa> <w> <h> <fps> [qp=8] [threads=0] [in.pcm] [sr=0] [ch=0]\0A  aaa decode <in.aaa> <out.yuv> [threads=0] [out.pcm]\0A  aaa bench  <in.yuv> <w> <h> <frames> [qp=8] [threads=0]\0A  aaa serve  <port> <in.yuv> <w> <h> <fps> [qp=8] [threads=0] [in.pcm] [sr=0] [ch=0] [min_cli=1]\0A  aaa client <host> <port> <out.yuv> [threads=0] [out.pcm]\0A\00"

define private i64 @arg_i64(i32 %argc, ptr %argv, i32 %idx, i64 %def) {
entry:
  %has = icmp sgt i32 %argc, %idx
  br i1 %has, label %parse, label %ret_def

parse:
  %idx64 = sext i32 %idx to i64
  %ap = getelementptr inbounds ptr, ptr %argv, i64 %idx64
  %s = load ptr, ptr %ap, align 8
  %v = call i64 @strtol(ptr %s, ptr null, i32 10)
  ret i64 %v

ret_def:
  ret i64 %def
}

define private ptr @arg_str_opt(i32 %argc, ptr %argv, i32 %idx) {
entry:
  %has = icmp sgt i32 %argc, %idx
  br i1 %has, label %get, label %ret_null

get:
  %idx64 = sext i32 %idx to i64
  %ap = getelementptr inbounds ptr, ptr %argv, i64 %idx64
  %s = load ptr, ptr %ap, align 8
  %is_dash = call i32 @strcmp(ptr %s, ptr @.dash)
  %z = icmp eq i32 %is_dash, 0
  br i1 %z, label %ret_null, label %ret_s

ret_s:
  ret ptr %s

ret_null:
  ret ptr null
}

define i32 @main(i32 %argc, ptr %argv) {
entry:
  ; Ignore SIGPIPE (13) so dynamic client disconnects never terminate streaming processes
  call ptr @signal(i32 13, ptr inttoptr (i64 1 to ptr))
  %has_cmd = icmp sge i32 %argc, 2
  br i1 %has_cmd, label %dispatch, label %show_usage

show_usage:
  call i32 (ptr, ...) @printf(ptr @.usage)
  ret i32 1

dispatch:
  %p1 = getelementptr inbounds ptr, ptr %argv, i64 1
  %cmd = load ptr, ptr %p1, align 8

  %c_enc = call i32 @strcmp(ptr %cmd, ptr @.cmd_encode)
  %is_enc = icmp eq i32 %c_enc, 0
  br i1 %is_enc, label %do_encode, label %chk_enccbr

chk_enccbr:
  %c_ec = call i32 @strcmp(ptr %cmd, ptr @.cmd_enccbr)
  %is_ec = icmp eq i32 %c_ec, 0
  br i1 %is_ec, label %do_enccbr, label %chk_dec

chk_dec:
  %c_dec = call i32 @strcmp(ptr %cmd, ptr @.cmd_decode)
  %is_dec = icmp eq i32 %c_dec, 0
  br i1 %is_dec, label %do_decode, label %chk_bench

chk_bench:
  %c_b = call i32 @strcmp(ptr %cmd, ptr @.cmd_bench)
  %is_b = icmp eq i32 %c_b, 0
  br i1 %is_b, label %do_bench, label %chk_serve

chk_serve:
  %c_s = call i32 @strcmp(ptr %cmd, ptr @.cmd_serve)
  %is_s = icmp eq i32 %c_s, 0
  br i1 %is_s, label %do_serve, label %chk_client

chk_client:
  %c_c = call i32 @strcmp(ptr %cmd, ptr @.cmd_client)
  %is_c = icmp eq i32 %c_c, 0
  br i1 %is_c, label %do_client, label %show_usage

do_encode:
  %ok_e = icmp sge i32 %argc, 7
  br i1 %ok_e, label %run_encode, label %show_usage

run_encode:
  %e_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %e_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %e_w   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 1920)
  %e_h   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 1080)
  %e_fps = call i64 @arg_i64(i32 %argc, ptr %argv, i32 6, i64 30)
  %e_qp  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 8)
  %e_thr = call i64 @arg_i64(i32 %argc, ptr %argv, i32 8, i64 0)
  %e_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 9)
  %e_sr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 10, i64 0)
  %e_ch  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 11, i64 0)
  %rc_e = call i32 @aaa_encode_file(ptr %e_in, ptr %e_out, i64 %e_w, i64 %e_h, i64 %e_fps, i64 %e_qp, i64 %e_thr, ptr %e_pcm, i64 %e_sr, i64 %e_ch)
  ret i32 %rc_e

do_enccbr:
  %ok_ec = icmp sge i32 %argc, 8
  br i1 %ok_ec, label %run_enccbr, label %show_usage

run_enccbr:
  %ec_in   = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %ec_out  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %ec_w    = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 1920)
  %ec_h    = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 1080)
  %ec_fps  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 6, i64 30)
  %ec_kbps = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 3000)
  %ec_thr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 8, i64 0)
  %ec_pcm  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 9)
  %ec_sr   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 10, i64 0)
  %ec_ch   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 11, i64 0)
  %ec_qa   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 12, i64 48)
  %rc_ec = call i32 @aaa_encode_cbr_file(ptr %ec_in, ptr %ec_out, i64 %ec_w, i64 %ec_h, i64 %ec_fps, i64 %ec_kbps, i64 %ec_thr, ptr %ec_pcm, i64 %ec_sr, i64 %ec_ch, i64 %ec_qa)
  ret i32 %rc_ec

do_decode:
  %ok_d = icmp sge i32 %argc, 4
  br i1 %ok_d, label %run_decode, label %show_usage

run_decode:
  %d_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %d_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %d_thr = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 0)
  %d_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 5)
  %rc_d = call i32 @aaa_decode_file(ptr %d_in, ptr %d_out, i64 %d_thr, ptr %d_pcm)
  ret i32 %rc_d

do_bench:
  %ok_b = icmp sge i32 %argc, 6
  br i1 %ok_b, label %run_bench, label %show_usage

run_bench:
  %b_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %b_w   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 3, i64 3840)
  %b_h   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 2160)
  %b_nf  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 60)
  %b_qp  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 6, i64 8)
  %b_thr = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 0)
  %rc_b = call i32 @aaa_bench_file(ptr %b_in, i64 %b_w, i64 %b_h, i64 %b_nf, i64 %b_qp, i64 %b_thr)
  ret i32 %rc_b

do_serve:
  %ok_s = icmp sge i32 %argc, 7
  br i1 %ok_s, label %run_serve, label %show_usage

run_serve:
  %s_port = call i64 @arg_i64(i32 %argc, ptr %argv, i32 2, i64 9000)
  %s_in   = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %s_w    = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 1920)
  %s_h    = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 1080)
  %s_fps  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 6, i64 30)
  %s_qp   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 8)
  %s_thr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 8, i64 0)
  %s_pcm  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 9)
  %s_sr   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 10, i64 0)
  %s_ch   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 11, i64 0)
  %s_mc   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 12, i64 1)
  %rc_s = call i32 @aaa_serve(i64 %s_port, ptr %s_in, i64 %s_w, i64 %s_h, i64 %s_fps, i64 %s_qp, i64 %s_thr, ptr %s_pcm, i64 %s_sr, i64 %s_ch, i64 %s_mc)
  ret i32 %rc_s

do_client:
  %ok_c = icmp sge i32 %argc, 5
  br i1 %ok_c, label %run_client, label %show_usage

run_client:
  %c_host = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %c_port = call i64 @arg_i64(i32 %argc, ptr %argv, i32 3, i64 9000)
  %c_out  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 4)
  %c_thr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 0)
  %c_pcm  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 6)
  %rc_c = call i32 @aaa_client(ptr %c_host, i64 %c_port, ptr %c_out, i64 %c_thr, ptr %c_pcm)
  ret i32 %rc_c
}
