; Adaptive Audio-visual Autoencoder (AAA12) — CLI Driver (Pure LLVM IR)
; Architecture-agnostic entrypoint for encode, encode-cbr, decode, bench, train, serve, client.

declare i32 @aaa_encode_file(ptr, ptr, i64, i64, i64, i64, i64, ptr, i64, i64)
declare i32 @aaa_encode_cbr_file(ptr, ptr, i64, i64, i64, i64, i64, ptr, i64, i64, i64)
declare i32 @aaa_decode_file(ptr, ptr, i64, ptr, i64, i64, i64, i64)
@.width = private constant [8 x i8] c"--width\00"
@.height = private constant [9 x i8] c"--height\00"
@.fps = private constant [6 x i8] c"--fps\00"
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

@.usage = private unnamed_addr constant [508 x i8] c"Adaptive Audio-visual Autoencoder (AAA12) - Pure LLVM IR + MLIR Neural Codec\0AUsage:\0A  aaa encode     <in.gbr> <out.aaa> <w> <h> <fps> [qp=8] [thr=0] [in.pcm] [sr=0] [ch=0]\0A  aaa encode-cbr <in.gbr> <out.aaa> <w> <h> <fps> <kbps> [thr=0] [in.pcm] [sr=0] [ch=0]\0A  aaa decode     <in.aaa> <out.gbr> [thr=0] [out.pcm] [--width W] [--height H] [--fps F]\0A  aaa bench      <in.gbr> <w> <h> <frames> [qp=8] [thr=0]\0A  aaa train      <in.gbr> <w> <h> <steps> <out_w.bin> [in.pcm] [sr=0] [ch=0]\0A  aaa serve/client ...\0A\00"

@.bad_rate = private constant [50 x i8] c"Invalid bitrate. Expected positive decimal kbps.\0A\00"
; Accept only nonempty ASCII decimal in the signed 64 bit domain.
; A negative result is never a valid parsed value.
define private i64 @decimal_arg(i32 %argc, ptr %argv, i32 %index, i64 %missing) {
entry:
  %present = icmp sgt i32 %argc, %index
  br i1 %present, label %read, label %absent
absent:
  ret i64 %missing
read:
  %slot = getelementptr ptr, ptr %argv, i32 %index
  %s = load ptr, ptr %slot
  br label %digit
digit:
  %p = phi ptr [ %s, %read ], [ %next, %advance ]
  %v = phi i64 [ 0, %read ], [ %value, %advance ]
  %byte = load i8, ptr %p
  %d = sub i8 %byte, 48
  %numeric = icmp ult i8 %d, 10
  %wide = zext i8 %d to i64
  %limit = sub i64 9223372036854775807, %wide
  %bound = udiv i64 %limit, 10
  %fits = icmp ule i64 %v, %bound
  %ok = and i1 %fits, %numeric
  br i1 %ok, label %advance, label %error
advance:
  %tens = mul i64 %v, 10
  %value = add i64 %tens, %wide
  %next = getelementptr i8, ptr %p, i64 1
  %ch = load i8, ptr %next
  %done = icmp eq i8 %ch, 0
  br i1 %done, label %return, label %digit
return:
  ret i64 %value
error:
  ret i64 -1
}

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

@.bad_threads = private constant [60 x i8] c"Invalid thread count. Use 0 for automatic or 1 through 16.\0A\00"

@.bad_pcm = private constant [112 x i8] c"Invalid PCM layout. Supply native sample rate and 1 or 2 channels, at most 4096 sample frames per video frame.\0A\00"
define private i1 @valid_pcm(ptr %path, i64 %hz, i64 %ch, i64 %fps) {
entry:
  %fps_index = sub i64 %fps, 1
  %sane = icmp ult i64 %fps_index, 1000
  %absent = icmp eq ptr %path, null
  %bits = or i64 %hz, %ch
  %none = icmp eq i64 %bits, 0
  %index = sub i64 %ch, 1
  %channels = icmp ult i64 %index, 2
  %capacity = mul i64 %fps, 4096
  %lower = icmp uge i64 %hz, %fps
  %upper = icmp ule i64 %hz, %capacity
  %range = and i1 %lower, %upper
  %present = and i1 %range, %channels
  %layout = select i1 %absent, i1 %none, i1 %present
  %valid = and i1 %sane, %layout
  ret i1 %valid
}

@.bad_dimensions = private constant [77 x i8] c"Invalid native dimensions. Both must be multiples of 8 from 8 through 8192.\0A\00"
; Use the same grid and axis limits as the AA12 decoder before any products.
define private i1 @valid_dimensions(i64 %w, i64 %h) {
  %x = sub i64 %w, 1
  %y = sub i64 %h, 1
  %a = icmp ult i64 %x, 8192
  %b = icmp ult i64 %y, 8192
  %bounds = and i1 %a, %b
  %combined = or i64 %w, %h
  %bits = and i64 %combined, 7
  %grid = icmp eq i64 %bits, 0
  %valid = and i1 %bounds, %grid
  ret i1 %valid
}

declare i32 @aaa_packets(ptr)
@.cmd_packets = private constant [8 x i8] c"packets\00"
@.packet_help = private constant [62 x i8] c"Use aaa packets <input.aaa> to audit complete joint packets.\0A\00"
declare i32 @aaa_inspect(ptr)
@.cmd_inspect = private constant [8 x i8] c"inspect\00"
@.inspect_help = private constant [61 x i8] c"Use aaa inspect <input.aaa> to identify the embedded model.\0A\00"
@.cmd_layout = private constant [7 x i8] c"layout\00"
@.layout = private constant [115 x i8] c"Native RGB gbrp, unsigned 8 bit, no padding. Green offset 0, blue offset %lld, red offset %lld, frame bytes %lld.\0A\00"
@.layout_help = private constant [80 x i8] c"Use aaa layout <width> <height> for native gbrp plane offsets and frame bytes.\0A\00"
@modes_cmd = private constant [13 x i8] c"decode-modes\00"
@modes_help = private constant [61 x i8] c"Use aaa decode-modes for native and display output options.\0A\00"
@modes_text = private constant [356 x i8] c"AA12 decode modes\0Anative\09default\09planar RGB (G B R), source size and frame cadence\0Adisplay\09--width W --height H\09even dimensions from 2 to 8192, omitted axes keep source values\0Acadence\09--fps N or N/D\09positive rate up to 1000 fps, denominator up to 1000000\0Apcm\09optional output after thread count\09signed 16 bit native samples, independent of display options\0A\00"
@status_help = private constant [120 x i8] c"Exit codes\0A0  Completed\0A1  Usage or operation failed\0A2  Invalid dimensions, thread count, PCM layout or target bitrate\0A\00"
define i32 @main(i32 %argc, ptr %argv) {
entry:
  %sig = call ptr @signal(i32 13, ptr inttoptr (i64 1 to ptr))
  %has_cmd = icmp sge i32 %argc, 2
  br i1 %has_cmd, label %dispatch, label %show_usage
show_usage:
  %pu = call i32 (ptr, ...) @printf(ptr @.usage)
  call i32 (ptr, ...) @printf(ptr @.layout_help)
  call i32 (ptr, ...) @printf(ptr @.inspect_help)
  call i32 (ptr, ...) @printf(ptr @.packet_help)
  call i32 (ptr, ...) @printf(ptr @modes_help)
  call i32 (ptr, ...) @printf(ptr @status_help)
  ret i32 1

size_error:
  call i32 (ptr, ...) @printf(ptr @.bad_dimensions)
  ret i32 2
pcm_error:
  call i32 (ptr, ...) @printf(ptr @.bad_pcm)
  ret i32 2
thread_error:
  call i32 (ptr, ...) @printf(ptr @.bad_threads)
  ret i32 2

dispatch:
  %p1  = getelementptr inbounds ptr, ptr %argv, i64 1
  %cmd = load ptr, ptr %p1, align 8
  %mode_cmp = call i32 @strcmp(ptr %cmd, ptr @modes_cmd)
  %is_mode = icmp eq i32 %mode_cmp, 0
  br i1 %is_mode, label %mode_args, label %inspect_dispatch
mode_args:
  %no_paths = icmp eq i32 %argc, 2
  br i1 %no_paths, label %modes, label %show_usage
modes:
  %written = call i32 (ptr, ...) @printf(ptr @modes_text)
  %write_failed = icmp slt i32 %written, 0
  %mode_status = zext i1 %write_failed to i32
  ret i32 %mode_status
inspect_dispatch:
  %ic = call i32 @strcmp(ptr %cmd, ptr @.cmd_inspect)
  %inspect = icmp eq i32 %ic, 0
  %pc = call i32 @strcmp(ptr %cmd, ptr @.cmd_packets)
  %packets = icmp eq i32 %pc, 0
  %examine = or i1 %inspect, %packets
  br i1 %examine, label %inspect_arg, label %layout_cmp_block
inspect_arg:
  %file = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %file_ok = icmp ne ptr %file, null
  %three = icmp eq i32 %argc, 3
  %can_inspect = and i1 %three, %file_ok
  br i1 %can_inspect, label %inspect_read, label %show_usage
inspect_read:
  br i1 %packets, label %packet_read, label %inspect_model
packet_read:
  %packet_status = call i32 @aaa_packets(ptr %file)
  ret i32 %packet_status
inspect_model:
  %status = call i32 @aaa_inspect(ptr %file)
  ret i32 %status
layout_cmp_block:
  %layout_cmp = call i32 @strcmp(ptr %cmd, ptr @.cmd_layout)
  %layout_cmd = icmp eq i32 %layout_cmp, 0
  br i1 %layout_cmd, label %layout_args, label %check_encode
layout_args:
  %lw = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 2, i64 0)
  %lh = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 3, i64 0)
  %grid = call i1 @valid_dimensions(i64 %lw, i64 %lh)
  %arity = icmp eq i32 %argc, 4
  %valid = and i1 %arity, %grid
  br i1 %valid, label %layout_print, label %size_error
layout_print:
  %blue = mul i64 %lw, %lh
  %red = mul i64 %blue, 2
  %stride = mul i64 %blue, 3
  call i32 (ptr, ...) @printf(ptr @.layout, i64 %blue, i64 %red, i64 %stride)
  ret i32 0
check_encode:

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
  %e_w   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 4, i64 1920)
  %e_h   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 5, i64 1080)
  %e_size = call i1 @valid_dimensions(i64 %e_w, i64 %e_h)
  br i1 %e_size, label %e_dims, label %size_error
e_dims:
  %e_fps = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 6, i64 30)
  %e_qp  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 8)
  %e_thr = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 8, i64 0)
  %e_valid = icmp ule i64 %e_thr, 16
  br i1 %e_valid, label %e_parsed, label %thread_error
e_parsed:
  %e_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 9)
  %e_sr  = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 10, i64 0)
  %e_ch  = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 11, i64 0)
  %e_layout = call i1 @valid_pcm(ptr %e_pcm, i64 %e_sr, i64 %e_ch, i64 %e_fps)
  br i1 %e_layout, label %e_ready, label %pcm_error
e_ready:
  %er    = call i32 @aaa_encode_file(ptr %e_in, ptr %e_out, i64 %e_w, i64 %e_h, i64 %e_fps, i64 %e_qp, i64 %e_thr, ptr %e_pcm, i64 %e_sr, i64 %e_ch)
  ret i32 %er

do_enccbr:
  %c_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %c_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %c_w   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 4, i64 1920)
  %c_h   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 5, i64 1080)
  %c_size = call i1 @valid_dimensions(i64 %c_w, i64 %c_h)
  br i1 %c_size, label %c_dims, label %size_error
c_dims:
  %c_fps = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 6, i64 30)
  %c_kb = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 7, i64 -1)
  %rate_valid = icmp sgt i64 %c_kb, 0
  br i1 %rate_valid, label %c_options, label %rate_error
rate_error:
  call i32 (ptr, ...) @printf(ptr @.bad_rate)
  ret i32 2
c_options:
  %c_thr = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 8, i64 0)
  %c_valid = icmp ule i64 %c_thr, 16
  br i1 %c_valid, label %c_parsed, label %thread_error
c_parsed:
  %c_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 9)
  %c_sr  = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 10, i64 0)
  %c_ch  = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 11, i64 0)
  %c_layout = call i1 @valid_pcm(ptr %c_pcm, i64 %c_sr, i64 %c_ch, i64 %c_fps)
  br i1 %c_layout, label %c_ready, label %pcm_error
c_ready:
  %cr    = call i32 @aaa_encode_cbr_file(ptr %c_in, ptr %c_out, i64 %c_w, i64 %c_h, i64 %c_fps, i64 %c_kb, i64 %c_thr, ptr %c_pcm, i64 %c_sr, i64 %c_ch, i64 1)
  ret i32 %cr

do_decode:
  %stop = alloca ptr
  %d_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %d_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %di = icmp ne ptr %d_in, null
  %do = icmp ne ptr %d_out, null
  %paths = and i1 %di, %do
  br i1 %paths, label %args, label %show_usage
args:
  %idx = phi i32 [ 4, %do_decode ], [ %next, %value ], [ %one, %thread ], [ %one, %pcm ]
  %threads = phi i64 [ 0, %do_decode ], [ %threads, %value ], [ %nthreads, %thread ], [ %threads, %pcm ]
  %audio = phi ptr [ null, %do_decode ], [ %audio, %value ], [ null, %thread ], [ %path, %pcm ]
  %width = phi i64 [ 0, %do_decode ], [ %new_width, %value ], [ 0, %thread ], [ 0, %pcm ]
  %height = phi i64 [ 0, %do_decode ], [ %new_height, %value ], [ 0, %thread ], [ 0, %pcm ]
  %denominator = phi i64 [ 1, %do_decode ], [ %new_den, %value ], [ 1, %thread ], [ 1, %pcm ]
  %fps = phi i64 [ 0, %do_decode ], [ %new_fps, %value ], [ 0, %thread ], [ 0, %pcm ]
  %end = icmp sge i32 %idx, %argc
  br i1 %end, label %decode, label %flag
flag:
  %argp = getelementptr ptr, ptr %argv, i32 %idx
  %arg = load ptr, ptr %argp
  %one = add i32 %idx, 1
  %cmp_width = call i32 @strcmp(ptr %arg, ptr @.width)
  %is_width = icmp eq i32 %cmp_width, 0
  %cmp_height = call i32 @strcmp(ptr %arg, ptr @.height)
  %is_height = icmp eq i32 %cmp_height, 0
  %cmp_fps = call i32 @strcmp(ptr %arg, ptr @.fps)
  %is_fps = icmp eq i32 %cmp_fps, 0
  %dim = or i1 %is_width, %is_height
  %named = or i1 %dim, %is_fps
  br i1 %named, label %number, label %pos
pos:
  switch i32 %idx, label %show_usage [ i32 4, label %thread i32 5, label %pcm ]
thread:
  %nthreads = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 %idx, i64 0)
  %thread_ok = icmp ule i64 %nthreads, 16
  br i1 %thread_ok, label %args, label %thread_error
pcm:
  %path = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 5)
  br label %args
number:
  %present = icmp slt i32 %one, %argc
  br i1 %present, label %integer, label %show_usage
integer:
  %np = getelementptr ptr, ptr %argv, i32 %one
  %str = load ptr, ptr %np
  %num = call i64 @strtol(ptr %str, ptr %stop, i32 10)
  %positive = icmp sgt i64 %num, 0
  %rest = load ptr, ptr %stop
  %char = load i8, ptr %rest
  %slash = icmp eq i8 %char, 47
  %ratio = and i1 %is_fps, %slash
  br i1 %ratio, label %rational, label %check
rational:
  %rhs = getelementptr i8, ptr %rest, i64 1
  %div = call i64 @strtol(ptr %rhs, ptr %stop, i32 10)
  br label %check
check:
  %den = phi i64 [ 1, %integer ], [ %div, %rational ]
  %tail = load ptr, ptr %stop
  %after = load i8, ptr %tail
  %clean = icmp eq i8 %after, 0
  %denidx = sub i64 %den, 1
  %den_ok = icmp ult i64 %denidx, 1000000
  %valid_num = and i1 %positive, %clean
  %valid_arg = and i1 %valid_num, %den_ok
  br i1 %valid_arg, label %value, label %show_usage
value:
  %new_den = select i1 %is_fps, i64 %den, i64 %denominator
  %new_width = select i1 %is_width, i64 %num, i64 %width
  %new_height = select i1 %is_height, i64 %num, i64 %height
  %new_fps = select i1 %is_fps, i64 %num, i64 %fps
  %next = add i32 %idx, 2
  br label %args
decode:
  %dr = call i32 @aaa_decode_file(ptr %d_in, ptr %d_out, i64 %threads, ptr %audio, i64 %width, i64 %height, i64 %fps, i64 %denominator)
  ret i32 %dr

do_bench:
  %b_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %b_w   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 3, i64 3840)
  %b_h   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 4, i64 2160)
  %b_size = call i1 @valid_dimensions(i64 %b_w, i64 %b_h)
  br i1 %b_size, label %b_dims, label %size_error
b_dims:
  %b_fr  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 60)
  %b_qp  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 6, i64 32)
  %b_thr = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 7, i64 0)
  %b_valid = icmp ule i64 %b_thr, 16
  br i1 %b_valid, label %b_parsed, label %thread_error
b_parsed:
  %br    = call i32 @aaa_bench_file(ptr %b_in, i64 %b_w, i64 %b_h, i64 %b_fr, i64 %b_qp, i64 %b_thr)
  ret i32 %br

do_train:
  %t_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %t_w   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 3, i64 1920)
  %t_h   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 4, i64 1080)
  %t_size = call i1 @valid_dimensions(i64 %t_w, i64 %t_h)
  br i1 %t_size, label %t_dims, label %size_error
t_dims:
  %t_st  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 5, i64 100)
  %t_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 6)
  %t_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 7)
  %t_sr  = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 8, i64 0)
  %t_ch  = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 9, i64 0)
  %t_layout = call i1 @valid_pcm(ptr %t_pcm, i64 %t_sr, i64 %t_ch, i64 30)
  br i1 %t_layout, label %t_ready, label %pcm_error
t_ready:
  %tr    = call i32 @aaa_train_file(ptr %t_in, i64 %t_w, i64 %t_h, i64 %t_st, ptr %t_out, ptr %t_pcm, i64 %t_sr, i64 %t_ch)
  ret i32 %tr

do_serve:
  %s_prt = call i64 @arg_i64(i32 %argc, ptr %argv, i32 2, i64 19888)
  %s_in  = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 3)
  %s_w   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 4, i64 1920)
  %s_h   = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 5, i64 1080)
  %s_size = call i1 @valid_dimensions(i64 %s_w, i64 %s_h)
  br i1 %s_size, label %s_dims, label %size_error
s_dims:
  %s_fps = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 6, i64 30)
  %s_qp  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 7, i64 12)
  %s_thr = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 8, i64 0)
  %s_valid = icmp ule i64 %s_thr, 16
  br i1 %s_valid, label %s_parsed, label %thread_error
s_parsed:
  %s_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 9)
  %s_sr  = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 10, i64 0)
  %s_ch  = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 11, i64 0)
  %s_layout = call i1 @valid_pcm(ptr %s_pcm, i64 %s_sr, i64 %s_ch, i64 %s_fps)
  br i1 %s_layout, label %s_ready, label %pcm_error
s_ready:
  %s_mc  = call i64 @arg_i64(i32 %argc, ptr %argv, i32 12, i64 1)
  %sr_r  = call i32 @aaa_serve(i64 %s_prt, ptr %s_in, i64 %s_w, i64 %s_h, i64 %s_fps, i64 %s_qp, i64 %s_thr, ptr %s_pcm, i64 %s_sr, i64 %s_ch, i64 %s_mc)
  ret i32 %sr_r

do_client:
  %l_hst = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 2)
  %l_prt = call i64 @arg_i64(i32 %argc, ptr %argv, i32 3, i64 19888)
  %l_out = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 4)
  %l_thr = call i64 @decimal_arg(i32 %argc, ptr %argv, i32 5, i64 0)
  %l_valid = icmp ule i64 %l_thr, 16
  br i1 %l_valid, label %l_parsed, label %thread_error
l_parsed:
  %l_pcm = call ptr @arg_str_opt(i32 %argc, ptr %argv, i32 6)
  %lr_r  = call i32 @aaa_client(ptr %l_hst, i64 %l_prt, ptr %l_out, i64 %l_thr, ptr %l_pcm)
  ret i32 %lr_r
}
