; Adaptive Audio-visual Autoencoder (AAA9) — CLI Driver (Pure LLVM IR)
; Architecture-agnostic entrypoint for encode, encode-cbr, decode, bench, train, serve, client.

declare i32 @aaa_encode_file(ptr, ptr, i64, i64, i64, i64, i64, ptr, i64, i64)
declare i32 @aaa_encode_cbr_file(ptr, ptr, i64, i64, i64, i64, i64, ptr, i64, i64, i64)
declare i32 @aaa_decode_file(ptr, ptr, i64, ptr)
declare i32 @aaa_bench_file(ptr, i64, i64, i64, i64, i64)
declare i32 @aaa_train_file(ptr, i64, i64, i64, ptr, ptr, i64, i64)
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
@.cmd_train  = private unnamed_addr constant [6 x i8] c"train\00"
@.cmd_serve  = private unnamed_addr constant [6 x i8] c"serve\00"
@.cmd_client = private unnamed_addr constant [7 x i8] c"client\00"
@.dash       = private unnamed_addr constant [2 x i8] c"-\00"

@.usage = private unnamed_addr constant [472 x i8] c"Adaptive Audio-visual Autoencoder (AAA9) - Pure LLVM IR + MLIR Neural Codec\0AUsage:\0A  aaa encode     <in.yuv> <out.aaa> <w> <h> <fps> [qp=8] [thr=0] [in.pcm] [sr=0] [ch=0]\0A  aaa encode-cbr <in.yuv> <out.aaa> <w> <h> <fps> <kbps> [thr=0] [in.pcm] [sr=0] [ch=0]\0A  aaa decode     <in.aaa> <out.yuv> [thr=0] [out.pcm]\0A  aaa bench      <in.yuv> <w> <h> <frames> [qp=8] [thr=0]\0A  aaa train      <in.yuv> <w> <h> <steps> <out_w.bin> [in.pcm] [sr=0] [ch=0]\0A  aaa serve/client ...\0A\00"

define private i64 @arg_i64(i32 %argc, ptr %argv, i32 %idx, i64 %def) {
entry:
  %has = icmp sgt i32 %argc, %idx
  br i1 %has, label %parse, label %ret_def
parse:
  %idx64 = sext i32 %idx to i64
  %ap = getelementptr inbounds ptr, ptr %argv, i64 %idx64
  %s  = load ptr, ptr %ap, align 8
  %v  = call i64 @strtol(ptr %s, ptr null, i32 10)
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
  %s  = load ptr, ptr %ap, align 8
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
  %sig = call ptr @signal(i32 13, ptr inttoptr (i64 1 to ptr))
  %has_cmd = icmp sge i32 %argc, 2
  br i1 %has_cmd, label %dispatch, label %show_usage
show_usage:
  %pu = call i32 (ptr, ...) @printf(ptr @.usage)
  ret i32 1

dispatch:
  %p1  = getelementptr inbounds ptr, ptr %argv, i64 1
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
  br i1 %is_b, label %do_bench, label %chk_train

chk_train:
  %c_t = call i32 @strcmp(ptr %cmd, ptr @.cmd_train)
  %is_t = icmp eq i32 %c_t, 0
  br i1 %is_t, label %do_train, label %chk_serve

chk_serve:
  %c_s = call i32 @strcmp(ptr %cmd, ptr @.cmd_serve)
  %is_s = icmp eq i32 %c_s, 0
  br i1 %is_s, label %do_serve, label %chk_client

chk_client:
  %c_c = call i32 @strcmp(ptr %cmd, ptr @.cmd_client)
  %is_c = icmp eq i32 %c_c, 0
  br i1 %is_c, label %do_client, label %show_usage

do_encode:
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
  %er    = call i32 @aaa_encode_file(ptr %e_in, ptr %e_out, i64 %e_w, i64 %e_h, i64 %e_fps, i64 %e_qp, i64 %e_thr, ptr %e_pcm, i64 %e_sr, i64 %e_ch)
  ret i32 %er

do_enccbr:
  %c_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %c_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %c_w   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 1920)
  %c_h   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 1080)
  %c_fps = call i64 @arg_i64(i32 %argc, ptr %argv, i32 6, i64 30)
  %c_kb  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 1000)
  %c_thr = call i64 @arg_i64(i32 %argc, ptr %argv, i32 8, i64 0)
  %c_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 9)
  %c_sr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 10, i64 0)
  %c_ch  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 11, i64 0)
  %cr    = call i32 @aaa_encode_cbr_file(ptr %c_in, ptr %c_out, i64 %c_w, i64 %c_h, i64 %c_fps, i64 %c_kb, i64 %c_thr, ptr %c_pcm, i64 %c_sr, i64 %c_ch, i64 1)
  ret i32 %cr

do_decode:
  %d_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %d_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %d_thr = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 0)
  %d_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 5)
  %dr    = call i32 @aaa_decode_file(ptr %d_in, ptr %d_out, i64 %d_thr, ptr %d_pcm)
  ret i32 %dr

do_bench:
  %b_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %b_w   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 3, i64 3840)
  %b_h   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 2160)
  %b_fr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 60)
  %b_qp  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 6, i64 32)
  %b_thr = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 0)
  %br    = call i32 @aaa_bench_file(ptr %b_in, i64 %b_w, i64 %b_h, i64 %b_fr, i64 %b_qp, i64 %b_thr)
  ret i32 %br

do_train:
  %t_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %t_w   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 3, i64 1920)
  %t_h   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 1080)
  %t_st  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 100)
  %t_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 6)
  %t_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 7)
  %t_sr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 8, i64 0)
  %t_ch  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 9, i64 0)
  %tr    = call i32 @aaa_train_file(ptr %t_in, i64 %t_w, i64 %t_h, i64 %t_st, ptr %t_out, ptr %t_pcm, i64 %t_sr, i64 %t_ch)
  ret i32 %tr

do_serve:
  %s_prt = call i64 @arg_i64(i32 %argc, ptr %argv, i32 2, i64 19888)
  %s_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %s_w   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 4, i64 1920)
  %s_h   = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 1080)
  %s_fps = call i64 @arg_i64(i32 %argc, ptr %argv, i32 6, i64 30)
  %s_qp  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 12)
  %s_thr = call i64 @arg_i64(i32 %argc, ptr %argv, i32 8, i64 0)
  %s_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 9)
  %s_sr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 10, i64 0)
  %s_ch  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 11, i64 0)
  %s_mc  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 12, i64 1)
  %sr_r  = call i32 @aaa_serve(i64 %s_prt, ptr %s_in, i64 %s_w, i64 %s_h, i64 %s_fps, i64 %s_qp, i64 %s_thr, ptr %s_pcm, i64 %s_sr, i64 %s_ch, i64 %s_mc)
  ret i32 %sr_r

do_client:
  %l_hst = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %l_prt = call i64 @arg_i64(i32 %argc, ptr %argv, i32 3, i64 19888)
  %l_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 4)
  %l_thr = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 0)
  %l_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 6)
  %lr_r  = call i32 @aaa_client(ptr %l_hst, i64 %l_prt, ptr %l_out, i64 %l_thr, ptr %l_pcm)
  ret i32 %lr_r
}
