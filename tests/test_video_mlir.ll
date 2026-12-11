; Adaptive Audio-visual Autoencoder (AAA) — Pure LLVM IR Unit Test for End-to-End Neural Video AE & Online Stiefel Adaptation
; Architecture-agnostic (no target triple).

declare void @aaa_neural_ae_init_weights(ptr)
declare void @aaa_neural_ae_adapt_weights(ptr, ptr, i64, i64)
declare void @aaa_neural_video_encode_strip(ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_neural_video_decode_strip(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_neural_synth_cnn(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_nash_encoder_step(ptr, ptr, i64)
declare void @aaa_nash_decoder_step(ptr)

declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)

@.fmt_res  = private unnamed_addr constant [90 x i8] c"Neural AE test: diff_enc_dec=%lld mse_i=%lld mse_p=%lld w1=(%d,%d) nash_qp=%lld gap=%.4f\0A\00"
@.fmt_pass = private unnamed_addr constant [31 x i8] c"AAA neural video AE test PASS\0A\00"
@.fmt_fail = private unnamed_addr constant [31 x i8] c"AAA neural video AE test FAIL\0A\00"

define i32 @main() {
entry:
  %src1  = call ptr @calloc(i64 4096, i64 1)
  %src2  = call ptr @calloc(i64 4096, i64 1)
  %rec_e = call ptr @calloc(i64 4096, i64 1)
  %rec_d = call ptr @calloc(i64 4096, i64 1)
  %rec2e = call ptr @calloc(i64 4096, i64 1)
  %rec2d = call ptr @calloc(i64 4096, i64 1)
  %enh   = call ptr @calloc(i64 4096, i64 1)
  %qbuf  = call ptr @calloc(i64 4096, i64 2)
  %skip  = call ptr @calloc(i64 64, i64 1)
  %ae_w  = call ptr @calloc(i64 256, i64 2)

  ; Generate 64x64 test frames (frame 1 & slightly shifted frame 2)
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
  %p1 = getelementptr inbounds i8, ptr %src1, i64 %idx
  store i8 %vb, ptr %p1, align 1

  %v2 = add i64 %v0, 3
  %v3 = and i64 %v2, 255
  %vb2 = trunc i64 %v3 to i8
  %p2 = getelementptr inbounds i8, ptr %src2, i64 %idx
  store i8 %vb2, ptr %p2, align 1

  %x_next = add i64 %x, 1
  %xc = icmp slt i64 %x_next, 64
  br i1 %xc, label %fill_x, label %fill_y_end

fill_y_end:
  %y_next = add i64 %y, 1
  %yc = icmp slt i64 %y_next, 64
  br i1 %yc, label %fill_y, label %run

run:
  ; 1. Init neural autoencoder weights + Online Oja-Hebbian Stiefel adaptation on frame 1!
  call void @aaa_neural_ae_init_weights(ptr %ae_w)
  call void @aaa_neural_ae_adapt_weights(ptr %src1, ptr %ae_w, i64 64, i64 64)

  ; 2. Intra neural autoencoder encode & decode (QP=8)
  call void @aaa_neural_video_encode_strip(ptr %src1, ptr %src1, ptr %rec_e, ptr %ae_w, ptr %qbuf, ptr %skip, i64 64, i64 64, i64 8, i64 0, i64 0, i64 8)
  call void @aaa_neural_video_decode_strip(ptr %src1, ptr %rec_d, ptr %ae_w, ptr %qbuf, ptr %skip, i64 64, i64 64, i64 8, i64 0, i64 0, i64 8)

  ; 3. Temporal neural latent residual encode & decode (frame 2 conditioned on frame 1, NO ME/MC!)
  call void @aaa_neural_video_encode_strip(ptr %src2, ptr %rec_e, ptr %rec2e, ptr %ae_w, ptr %qbuf, ptr %skip, i64 64, i64 64, i64 8, i64 1, i64 0, i64 8)
  call void @aaa_neural_video_decode_strip(ptr %rec_d, ptr %rec2d, ptr %ae_w, ptr %qbuf, ptr %skip, i64 64, i64 64, i64 8, i64 1, i64 0, i64 8)

  ; 4. Client post-synthesis 3x3 CNN
  call void @aaa_neural_synth_cnn(ptr %rec2d, ptr %enh, i64 64, i64 64, i64 3, i64 3, i64 0, i64 64)

  br label %chk

chk:
  %i = phi i64 [ 0, %run ], [ %i_next, %chk ]
  %diff = phi i64 [ 0, %run ], [ %diff_n, %chk ]
  %mse1 = phi i64 [ 0, %run ], [ %mse1_n, %chk ]
  %mse2 = phi i64 [ 0, %run ], [ %mse2_n, %chk ]

  %ps1 = getelementptr inbounds i8, ptr %src1,  i64 %i
  %ps2 = getelementptr inbounds i8, ptr %src2,  i64 %i
  %pe1 = getelementptr inbounds i8, ptr %rec_e, i64 %i
  %pd1 = getelementptr inbounds i8, ptr %rec_d, i64 %i
  %pe2 = getelementptr inbounds i8, ptr %rec2e, i64 %i
  %pd2 = getelementptr inbounds i8, ptr %rec2d, i64 %i

  %bs1 = load i8, ptr %ps1, align 1
  %bs2 = load i8, ptr %ps2, align 1
  %be1 = load i8, ptr %pe1, align 1
  %bd1 = load i8, ptr %pd1, align 1
  %be2 = load i8, ptr %pe2, align 1
  %bd2 = load i8, ptr %pd2, align 1

  %vs1 = zext i8 %bs1 to i64
  %vs2 = zext i8 %bs2 to i64
  %ve1 = zext i8 %be1 to i64
  %vd1 = zext i8 %bd1 to i64
  %ve2 = zext i8 %be2 to i64
  %vd2 = zext i8 %bd2 to i64

  %d1 = sub i64 %ve1, %vd1
  %d2 = sub i64 %ve2, %vd2
  %d1sq = mul i64 %d1, %d1
  %d2sq = mul i64 %d2, %d2
  %ds = add i64 %d1sq, %d2sq
  %diff_n = add i64 %diff, %ds

  %e1 = sub i64 %vs1, %ve1
  %e1sq = mul i64 %e1, %e1
  %mse1_n = add i64 %mse1, %e1sq

  %e2 = sub i64 %vs2, %ve2
  %e2sq = mul i64 %e2, %e2
  %mse2_n = add i64 %mse2, %e2sq

  %i_next = add i64 %i, 1
  %ic = icmp slt i64 %i_next, 4096
  br i1 %ic, label %chk, label %nash

nash:
  %nstate = alloca [16 x float], align 16
  %cfb = alloca [1024 x float], align 16
  %ns0 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 0
  %ns1 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 1
  %ns2 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 2
  %ns3 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 3
  %ns5 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 5
  %ns6 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 6
  %ns7 = getelementptr inbounds [16 x float], ptr %nstate, i64 0, i64 7
  store float 14.0, ptr %ns0, align 4
  store float 1.5,  ptr %ns1, align 4
  store float 0.08, ptr %ns2, align 4
  store float 0.09, ptr %ns3, align 4
  store float 0.20, ptr %ns5, align 4
  store float 0.0,  ptr %ns6, align 4
  store float 0.0,  ptr %ns7, align 4
  %qp_out = call i64 @aaa_nash_encoder_step(ptr %nstate, ptr %cfb, i64 0)

  %m1 = sdiv i64 %mse1_n, 4096
  %m2 = sdiv i64 %mse2_n, 4096
  %wp8 = getelementptr inbounds i16, ptr %ae_w, i64 8
  %wp9 = getelementptr inbounds i16, ptr %ae_w, i64 9
  %w8v = load i16, ptr %wp8, align 2
  %w9v = load i16, ptr %wp9, align 2
  %w8i = sext i16 %w8v to i32
  %w9i = sext i16 %w9v to i32
  %gf = load float, ptr %ns6, align 4
  %gd = fpext float %gf to double

  call i32 (ptr, ...) @printf(ptr @.fmt_res, i64 %diff_n, i64 %m1, i64 %m2, i32 %w8i, i32 %w9i, i64 %qp_out, double %gd)

  call void @free(ptr %src1)
  call void @free(ptr %src2)
  call void @free(ptr %rec_e)
  call void @free(ptr %rec_d)
  call void @free(ptr %rec2e)
  call void @free(ptr %rec2d)
  call void @free(ptr %enh)
  call void @free(ptr %qbuf)
  call void @free(ptr %skip)
  call void @free(ptr %ae_w)

  %ok1 = icmp eq i64 %diff_n, 0
  %ok2 = icmp slt i64 %m1, 8
  %ok3 = icmp slt i64 %m2, 8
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
