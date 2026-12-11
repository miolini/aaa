; Adaptive Audio-visual Autoencoder (AAA) — Pure LLVM IR Unit Test for MLIR Video & Nash Kernels
; Completely architecture-agnostic (no target triple).

declare void @aaa_video_downsample_2x2(ptr, ptr, i64, i64, i64, i64)
declare void @aaa_video_tnrn_upsample(ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa_video_tnrn_adapt_weights(ptr, ptr, ptr, i64, i64)
declare void @aaa_video_me_mc_rowstrip(ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa_video_mc_only_rowstrip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_video_neural_enhance(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_video_encode_strip(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_video_decode_strip(ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare i64  @aaa_nash_encoder_step(ptr, ptr, i64)
declare void @aaa_nash_decoder_step(ptr)

declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)

@.fmt_res = private unnamed_addr constant [96 x i8] c"Video MLIR test: diff_enc_dec=%lld mse_rec=%lld w=(%d,%d,%d) mv_err=%lld nash_qp=%lld gap=%.4f\0A\00"
@.fmt_pass = private unnamed_addr constant [26 x i8] c"AAA video MLIR test PASS\0A\00"
@.fmt_fail = private unnamed_addr constant [26 x i8] c"AAA video MLIR test FAIL\0A\00"

define i32 @main() {
entry:
  ; Test 64x64 synthetic gradient + texture image
  %src   = call ptr @calloc(i64 4096, i64 1)
  %lat   = call ptr @calloc(i64 1024, i64 1)
  %pred  = call ptr @calloc(i64 4096, i64 1)
  %rec_e = call ptr @calloc(i64 4096, i64 1)
  %rec_d = call ptr @calloc(i64 4096, i64 1)
  %enh   = call ptr @calloc(i64 4096, i64 1)
  %qbuf  = call ptr @calloc(i64 4096, i64 2)
  %skip  = call ptr @calloc(i64 256, i64 1)
  %mvbuf = call ptr @calloc(i64 32, i64 1)
  %src2  = call ptr @calloc(i64 4096, i64 1)
  %pred2 = call ptr @calloc(i64 4096, i64 1)
  %pred3 = call ptr @calloc(i64 4096, i64 1)

  %weights = alloca [16 x i16], align 16
  %w0p = getelementptr inbounds [16 x i16], ptr %weights, i64 0, i64 0
  %w1p = getelementptr inbounds [16 x i16], ptr %weights, i64 0, i64 1
  %w2p = getelementptr inbounds [16 x i16], ptr %weights, i64 0, i64 2
  %w3p = getelementptr inbounds [16 x i16], ptr %weights, i64 0, i64 3
  store i16 56, ptr %w0p, align 2
  store i16 14, ptr %w1p, align 2
  store i16 8,  ptr %w2p, align 2
  store i16 48, ptr %w3p, align 2

  ; Fill 64x64 image: src[y,x] = clamp(2*x + 2*y + ((x^y)&15), 0, 255)
  br label %fill_y

fill_y:
  %y = phi i64 [ 0, %entry ], [ %y_next, %fill_y_end ]
  br label %fill_x

fill_x:
  %x = phi i64 [ 0, %fill_y ], [ %x_next, %fill_x ]
  %row = mul i64 %y, 64
  %idx = add i64 %row, %x
  %x2 = mul i64 %x, 2
  %y2 = mul i64 %y, 2
  %xy = add i64 %x2, %y2
  %xr = xor i64 %x, %y
  %tx = and i64 %xr, 15
  %v0 = add i64 %xy, %tx
  %v1 = and i64 %v0, 255
  %vb = trunc i64 %v1 to i8
  %sp = getelementptr inbounds i8, ptr %src, i64 %idx
  store i8 %vb, ptr %sp, align 1

  ; Shifted copy src2 for motion estimation test: shifted by (+3, +2)
  %sx = add i64 %x, 3
  %sy = add i64 %y, 2
  %sx_c = icmp slt i64 %sx, 64
  %sx_v = select i1 %sx_c, i64 %sx, i64 63
  %sy_c = icmp slt i64 %sy, 64
  %sy_v = select i1 %sy_c, i64 %sy, i64 63
  %s2_x2 = mul i64 %sx_v, 2
  %s2_y2 = mul i64 %sy_v, 2
  %s2_xy = add i64 %s2_x2, %s2_y2
  %s2_xr = xor i64 %sx_v, %sy_v
  %s2_tx = and i64 %s2_xr, 15
  %s2_v0 = add i64 %s2_xy, %s2_tx
  %s2_v1 = and i64 %s2_v0, 255
  %s2_vb = trunc i64 %s2_v1 to i8
  %s2p = getelementptr inbounds i8, ptr %src2, i64 %idx
  store i8 %s2_vb, ptr %s2p, align 1

  %x_next = add i64 %x, 1
  %xc = icmp slt i64 %x_next, 64
  br i1 %xc, label %fill_x, label %fill_y_end

fill_y_end:
  %y_next = add i64 %y, 1
  %yc = icmp slt i64 %y_next, 64
  br i1 %yc, label %fill_y, label %run_kernels

run_kernels:
  ; 1. Downsample -> Adapt Weights -> TNRN Upsample
  call void @aaa_video_downsample_2x2(ptr %src, ptr %lat, i64 64, i64 64, i64 0, i64 32)
  call void @aaa_video_tnrn_adapt_weights(ptr %src, ptr %lat, ptr %weights, i64 64, i64 64)
  call void @aaa_video_tnrn_upsample(ptr %lat, ptr %pred, ptr %weights, i64 64, i64 64, i64 0, i64 32)

  ; 2. 4x4 Orthonormal DCT Encode & Client Decode (QP = 6)
  call void @aaa_video_encode_strip(ptr %src, ptr %pred, ptr %rec_e, ptr %qbuf, ptr %skip, i64 64, i64 64, i64 6, i64 0, i64 16)
  call void @aaa_video_decode_strip(ptr %pred, ptr %rec_d, ptr %qbuf, ptr %skip, i64 64, i64 64, i64 6, i64 0, i64 16)

  ; 3. Neural Post-Enhancement
  call void @aaa_video_neural_enhance(ptr %rec_d, ptr %enh, i64 64, i64 64, i64 4, i64 4, i64 0, i64 64)

  ; 4. Motion Estimation & Client MC parity
  call void @aaa_video_me_mc_rowstrip(ptr %src2, ptr %src, ptr %pred2, ptr %mvbuf, i64 64, i64 64, i64 0, i64 4)
  call void @aaa_video_mc_only_rowstrip(ptr %src, ptr %pred3, ptr %mvbuf, i64 64, i64 64, i64 0, i64 0, i64 4)

  ; Check bit-exactness between rec_e and rec_d, MSE vs src, and bit-exactness between pred2 and pred3
  br label %chk_loop

chk_loop:
  %i = phi i64 [ 0, %run_kernels ], [ %i_next, %chk_loop ]
  %diff_acc = phi i64 [ 0, %run_kernels ], [ %diff_next, %chk_loop ]
  %mse_acc  = phi i64 [ 0, %run_kernels ], [ %mse_next, %chk_loop ]
  %mv_acc   = phi i64 [ 0, %run_kernels ], [ %mv_next, %chk_loop ]

  %pe = getelementptr inbounds i8, ptr %rec_e, i64 %i
  %pd = getelementptr inbounds i8, ptr %rec_d, i64 %i
  %ps = getelementptr inbounds i8, ptr %src, i64 %i
  %pm2 = getelementptr inbounds i8, ptr %pred2, i64 %i
  %pm3 = getelementptr inbounds i8, ptr %pred3, i64 %i

  %be = load i8, ptr %pe, align 1
  %bd = load i8, ptr %pd, align 1
  %bs = load i8, ptr %ps, align 1
  %bm2 = load i8, ptr %pm2, align 1
  %bm3 = load i8, ptr %pm3, align 1

  %ve = zext i8 %be to i64
  %vd = zext i8 %bd to i64
  %vs = zext i8 %bs to i64
  %vm2 = zext i8 %bm2 to i64
  %vm3 = zext i8 %bm3 to i64

  %de = sub i64 %ve, %vd
  %de2 = mul i64 %de, %de
  %diff_next = add i64 %diff_acc, %de2

  %se = sub i64 %vs, %ve
  %se2 = mul i64 %se, %se
  %mse_next = add i64 %mse_acc, %se2

  %me = sub i64 %vm2, %vm3
  %me2 = mul i64 %me, %me
  %mv_next = add i64 %mv_acc, %me2

  %i_next = add i64 %i, 1
  %ic = icmp slt i64 %i_next, 4096
  br i1 %ic, label %chk_loop, label %run_nash

run_nash:
  ; 5. Multi-client Nash equilibrium convergence test (K=3 heterogeneous clients over 20 rounds)
  %nstate = alloca [16 x float], align 16
  %cfb    = alloca [1024 x float], align 16
  %dstate = alloca [16 x float], align 16

  %ns0 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 0
  %ns1 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 1
  %ns2 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 2
  %ns3 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 3
  %ns4 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 4
  %ns5 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 5
  %ns6 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 6
  %ns7 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 7
  store float 12.0, ptr %ns0, align 4  ; initial QP
  store float 1.5,  ptr %ns1, align 4  ; lambda
  store float 0.15, ptr %ns2, align 4  ; target bpp
  store float 0.18, ptr %ns3, align 4  ; observed bpp
  store float 0.40, ptr %ns4, align 4  ; psnr proxy
  store float 0.22, ptr %ns5, align 4  ; encoder load 22% (<= 30%)
  store float 0.0,  ptr %ns6, align 4  ; nash gap
  store float 0.0,  ptr %ns7, align 4  ; step count

  ; Client 0: prefers QP=8, load=0.18
  %c00 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 0
  %c01 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 1
  %c02 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 2
  %c03 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 3
  store float 8.0,  ptr %c00, align 4
  store float 0.18, ptr %c01, align 4
  store float 0.20, ptr %c02, align 4
  store float 1.0,  ptr %c03, align 4

  ; Client 1: prefers QP=10, load=0.25
  %c10 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 4
  %c11 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 5
  %c12 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 6
  %c13 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 7
  store float 10.0, ptr %c10, align 4
  store float 0.25, ptr %c11, align 4
  store float 0.10, ptr %c12, align 4
  store float 1.0,  ptr %c13, align 4

  ; Client 2: constrained load=0.31 (>30% -> pushes QP slightly higher)
  %c20 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 8
  %c21 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 9
  %c22 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 10
  %c23 = getelementptr inbounds [1024 x float], ptr %cfb, i64 0, i64 11
  store float 11.0, ptr %c20, align 4
  store float 0.31, ptr %c21, align 4
  store float 0.05, ptr %c22, align 4
  store float 1.0,  ptr %c23, align 4

  br label %nash_loop

nash_loop:
  %r = phi i64 [ 0, %run_nash ], [ %r_next, %nash_loop ]
  %qp_out = call i64 @aaa_nash_encoder_step(ptr %nstate, ptr %cfb, i64 3)
  ; Also test decoder self-adaptation
  %ds0 = getelementptr inbounds [16 x float], ptr %dstate, i64 0, i64 0
  %ds1 = getelementptr inbounds [16 x float], ptr %dstate, i64 0, i64 1
  %ds2 = getelementptr inbounds [16 x float], ptr %dstate, i64 0, i64 2
  %qpf = sitofp i64 %qp_out to float
  store float %qpf, ptr %ds0, align 4
  store float 0.15, ptr %ds1, align 4
  store float 0.20, ptr %ds2, align 4
  call void @aaa_nash_decoder_step(ptr %dstate)

  %r_next = add i64 %r, 1
  %rc = icmp slt i64 %r_next, 20
  br i1 %rc, label %nash_loop, label %report

report:
  %mse_avg = sdiv i64 %mse_next, 4096
  %w0v = load i16, ptr %w0p, align 2
  %w1v = load i16, ptr %w1p, align 2
  %w2v = load i16, ptr %w2p, align 2
  %w0i = sext i16 %w0v to i32
  %w1i = sext i16 %w1v to i32
  %w2i = sext i16 %w2v to i32
  %gapf = load float, ptr %ns6, align 4
  %gapd = fpext float %gapf to double

  call i32 (ptr, ...) @printf(ptr @.fmt_res, i64 %diff_next, i64 %mse_avg, i32 %w0i, i32 %w1i, i32 %w2i, i64 %mv_next, i64 %qp_out, double %gapd)

  call void @free(ptr %src)
  call void @free(ptr %lat)
  call void @free(ptr %pred)
  call void @free(ptr %rec_e)
  call void @free(ptr %rec_d)
  call void @free(ptr %enh)
  call void @free(ptr %qbuf)
  call void @free(ptr %skip)
  call void @free(ptr %mvbuf)
  call void @free(ptr %src2)
  call void @free(ptr %pred2)
  call void @free(ptr %pred3)

  %ok1 = icmp eq i64 %diff_next, 0
  %ok2 = icmp eq i64 %mv_next, 0
  %ok3 = icmp slt i64 %mse_avg, 12
  %ok12 = and i1 %ok1, %ok2
  %ok = and i1 %ok12, %ok3
  br i1 %ok, label %pass, label %fail

pass:
  call i32 (ptr, ...) @printf(ptr @.fmt_pass)
  ret i32 0

fail:
  call i32 (ptr, ...) @printf(ptr @.fmt_fail)
  ret i32 1
}
