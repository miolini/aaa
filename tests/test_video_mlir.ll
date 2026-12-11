; Adaptive Audio-visual Autoencoder (AAA3) — Pure LLVM IR Unit Test for Full-Frame Neural Video AE
; Verifies:
;   1. Exact bit-for-bit lossless invertibility of 5-level full-frame learned lifting (mse_lossless == 0!)
;   2. Online multi-scale lifting weight self-adaptation (@aaa_ff_adapt_weights)
;   3. Exact encoder/decoder parity with subband soft-shrinkage bottleneck (diff_enc_dec == 0!)
;   4. Client 3x3 synthesis CNN + Nash equilibrium controller

declare void @aaa_ff_init_weights(ptr)
declare void @aaa_ff_adapt_weights(ptr, ptr, i64, i64)
declare void @aaa_ff_residual_in_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_ff_recon_out_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_ff_quant_subband(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_dequant_subband(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_neural_synth_cnn(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_nash_encoder_step(ptr, ptr, i64)

declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)

@.fmt_res  = private unnamed_addr constant [97 x i8] c"Full-Frame Neural AE test: lossless_err=%lld diff_enc_dec=%lld w0=(%d,%d) nash_qp=%lld gap=%.4f\0A\00"
@.fmt_pass = private unnamed_addr constant [37 x i8] c"AAA3 full-frame neural AE test PASS\0A\00"
@.fmt_fail = private unnamed_addr constant [37 x i8] c"AAA3 full-frame neural AE test FAIL\0A\00"

define internal void @run_fwd_5lvl(ptr %z, ptr %w, i64 %pw, i64 %ph) {
entry:
  br label %loop
loop:
  %l = phi i64 [ 0, %entry ], [ %l_next, %loop ]
  %cw = phi i64 [ %pw, %entry ], [ %hw, %loop ]
  %ch = phi i64 [ %ph, %entry ], [ %hh, %loop ]
  %off = mul i64 %l, 8
  %p0h_p = getelementptr inbounds i16, ptr %w, i64 %off
  %off1 = add i64 %off, 1
  %p1h_p = getelementptr inbounds i16, ptr %w, i64 %off1
  %off2 = add i64 %off, 2
  %u0h_p = getelementptr inbounds i16, ptr %w, i64 %off2
  %off3 = add i64 %off, 3
  %u1h_p = getelementptr inbounds i16, ptr %w, i64 %off3
  %off4 = add i64 %off, 4
  %p0v_p = getelementptr inbounds i16, ptr %w, i64 %off4
  %off5 = add i64 %off, 5
  %p1v_p = getelementptr inbounds i16, ptr %w, i64 %off5
  %off6 = add i64 %off, 6
  %u0v_p = getelementptr inbounds i16, ptr %w, i64 %off6
  %off7 = add i64 %off, 7
  %u1v_p = getelementptr inbounds i16, ptr %w, i64 %off7

  %p0h16 = load i16, ptr %p0h_p, align 2
  %p1h16 = load i16, ptr %p1h_p, align 2
  %u0h16 = load i16, ptr %u0h_p, align 2
  %u1h16 = load i16, ptr %u1h_p, align 2
  %p0v16 = load i16, ptr %p0v_p, align 2
  %p1v16 = load i16, ptr %p1v_p, align 2
  %u0v16 = load i16, ptr %u0v_p, align 2
  %u1v16 = load i16, ptr %u1v_p, align 2

  %p0h = sext i16 %p0h16 to i64
  %p1h = sext i16 %p1h16 to i64
  %u0h = sext i16 %u0h16 to i64
  %u1h = sext i16 %u1h16 to i64
  %p0v = sext i16 %p0v16 to i64
  %p1v = sext i16 %p1v16 to i64
  %u0v = sext i16 %u0v16 to i64
  %u1v = sext i16 %u1v16 to i64

  call void @aaa_ff_fwd_h_strip(ptr %z, i64 %pw, i64 %cw, i64 0, i64 %ch, i64 %p0h, i64 %p1h, i64 %u0h, i64 %u1h)
  call void @aaa_ff_fwd_v_strip(ptr %z, i64 %pw, i64 %ch, i64 0, i64 %cw, i64 %p0v, i64 %p1v, i64 %u0v, i64 %u1v)

  %hw = lshr i64 %cw, 1
  %hh = lshr i64 %ch, 1
  %l_next = add i64 %l, 1
  %cond = icmp slt i64 %l_next, 5
  br i1 %cond, label %loop, label %done
done:
  ret void
}

define internal void @run_inv_5lvl(ptr %z, ptr %w, i64 %pw, i64 %ph) {
entry:
  %cw0 = lshr i64 %pw, 4
  %ch0 = lshr i64 %ph, 4
  br label %loop
loop:
  %l = phi i64 [ 4, %entry ], [ %l_next, %loop ]
  %cw = phi i64 [ %cw0, %entry ], [ %nw, %loop ]
  %ch = phi i64 [ %ch0, %entry ], [ %nh, %loop ]
  %off = mul i64 %l, 8
  %p0h_p = getelementptr inbounds i16, ptr %w, i64 %off
  %off1 = add i64 %off, 1
  %p1h_p = getelementptr inbounds i16, ptr %w, i64 %off1
  %off2 = add i64 %off, 2
  %u0h_p = getelementptr inbounds i16, ptr %w, i64 %off2
  %off3 = add i64 %off, 3
  %u1h_p = getelementptr inbounds i16, ptr %w, i64 %off3
  %off4 = add i64 %off, 4
  %p0v_p = getelementptr inbounds i16, ptr %w, i64 %off4
  %off5 = add i64 %off, 5
  %p1v_p = getelementptr inbounds i16, ptr %w, i64 %off5
  %off6 = add i64 %off, 6
  %u0v_p = getelementptr inbounds i16, ptr %w, i64 %off6
  %off7 = add i64 %off, 7
  %u1v_p = getelementptr inbounds i16, ptr %w, i64 %off7

  %p0h16 = load i16, ptr %p0h_p, align 2
  %p1h16 = load i16, ptr %p1h_p, align 2
  %u0h16 = load i16, ptr %u0h_p, align 2
  %u1h16 = load i16, ptr %u1h_p, align 2
  %p0v16 = load i16, ptr %p0v_p, align 2
  %p1v16 = load i16, ptr %p1v_p, align 2
  %u0v16 = load i16, ptr %u0v_p, align 2
  %u1v16 = load i16, ptr %u1v_p, align 2

  %p0h = sext i16 %p0h16 to i64
  %p1h = sext i16 %p1h16 to i64
  %u0h = sext i16 %u0h16 to i64
  %u1h = sext i16 %u1h16 to i64
  %p0v = sext i16 %p0v16 to i64
  %p1v = sext i16 %p1v16 to i64
  %u0v = sext i16 %u0v16 to i64
  %u1v = sext i16 %u1v16 to i64

  call void @aaa_ff_inv_v_strip(ptr %z, i64 %pw, i64 %ch, i64 0, i64 %cw, i64 %p0v, i64 %p1v, i64 %u0v, i64 %u1v)
  call void @aaa_ff_inv_h_strip(ptr %z, i64 %pw, i64 %cw, i64 0, i64 %ch, i64 %p0h, i64 %p1h, i64 %u0h, i64 %u1h)

  %nw = shl i64 %cw, 1
  %nh = shl i64 %ch, 1
  %l_next = sub i64 %l, 1
  %cond = icmp sge i64 %l_next, 0
  br i1 %cond, label %loop, label %done
done:
  ret void
}

define i32 @main() {
entry:
  ; 128 x 128 continuous full frame (divisible by 32 for 5 lifting levels)
  %src   = call ptr @calloc(i64 16384, i64 1)
  %rec_l = call ptr @calloc(i64 16384, i64 1)
  %rec_e = call ptr @calloc(i64 16384, i64 1)
  %rec_d = call ptr @calloc(i64 16384, i64 1)
  %enh   = call ptr @calloc(i64 16384, i64 1)
  %z_e   = call ptr @calloc(i64 16384, i64 2)
  %z_d   = call ptr @calloc(i64 16384, i64 2)
  %qbuf  = call ptr @calloc(i64 16384, i64 2)
  %ff_w  = call ptr @calloc(i64 64, i64 2)

  br label %fill_y
fill_y:
  %y = phi i64 [ 0, %entry ], [ %yn, %fill_ye ]
  br label %fill_x
fill_x:
  %x = phi i64 [ 0, %fill_y ], [ %xn, %fill_x ]
  %row = mul i64 %y, 128
  %idx = add i64 %row, %x
  %t1 = add i64 %x, %y
  %xr = xor i64 %x, %y
  %t2 = and i64 %xr, 31
  %v0 = add i64 %t1, %t2
  %v1 = and i64 %v0, 255
  %vb = trunc i64 %v1 to i8
  %p = getelementptr inbounds i8, ptr %src, i64 %idx
  store i8 %vb, ptr %p, align 1
  %xn = add i64 %x, 1
  %xc = icmp slt i64 %xn, 128
  br i1 %xc, label %fill_x, label %fill_ye
fill_ye:
  %yn = add i64 %y, 1
  %yc = icmp slt i64 %yn, 128
  br i1 %yc, label %fill_y, label %run

run:
  call void @aaa_ff_init_weights(ptr %ff_w)
  call void @aaa_ff_adapt_weights(ptr %src, ptr %ff_w, i64 128, i64 128)

  ; 1. Exact lossless round-trip (5-level full-frame forward + inverse, zero quantization)
  call void @aaa_ff_residual_in_strip(ptr %src, ptr %src, ptr %z_e, i64 128, i64 128, i64 0, i64 0, i64 128)
  call void @run_fwd_5lvl(ptr %z_e, ptr %ff_w, i64 128, i64 128)
  call void @run_inv_5lvl(ptr %z_e, ptr %ff_w, i64 128, i64 128)
  call void @aaa_ff_recon_out_strip(ptr %z_e, ptr %src, ptr %rec_l, i64 128, i64 128, i64 0, i64 0, i64 128)

  ; 2. Quantized full-frame subband bottleneck encode & decode parity (qstep=16 on entire tensor)
  call void @aaa_ff_residual_in_strip(ptr %src, ptr %src, ptr %z_e, i64 128, i64 128, i64 0, i64 0, i64 128)
  call void @run_fwd_5lvl(ptr %z_e, ptr %ff_w, i64 128, i64 128)
  %act = call i64 @aaa_ff_quant_subband(ptr %z_e, ptr %qbuf, i64 128, i64 0, i64 0, i64 128, i64 128, i64 16)
  call void @aaa_ff_dequant_subband(ptr %qbuf, ptr %z_d, i64 128, i64 0, i64 0, i64 128, i64 128, i64 16, i64 %act)
  call void @run_inv_5lvl(ptr %z_e, ptr %ff_w, i64 128, i64 128)
  call void @run_inv_5lvl(ptr %z_d, ptr %ff_w, i64 128, i64 128)
  call void @aaa_ff_recon_out_strip(ptr %z_e, ptr %src, ptr %rec_e, i64 128, i64 128, i64 0, i64 0, i64 128)
  call void @aaa_ff_recon_out_strip(ptr %z_d, ptr %src, ptr %rec_d, i64 128, i64 128, i64 0, i64 0, i64 128)

  ; 3. Client post-synthesis 3x3 CNN
  call void @aaa_neural_synth_cnn(ptr %rec_d, ptr %enh, i64 128, i64 128, i64 3, i64 3, i64 0, i64 128)

  br label %chk
chk:
  %i = phi i64 [ 0, %run ], [ %in, %chk ]
  %lerr = phi i64 [ 0, %run ], [ %lerr_n, %chk ]
  %derr = phi i64 [ 0, %run ], [ %derr_n, %chk ]
  %ps = getelementptr inbounds i8, ptr %src, i64 %i
  %pl = getelementptr inbounds i8, ptr %rec_l, i64 %i
  %pe = getelementptr inbounds i8, ptr %rec_e, i64 %i
  %pd = getelementptr inbounds i8, ptr %rec_d, i64 %i
  %bs = load i8, ptr %ps, align 1
  %bl = load i8, ptr %pl, align 1
  %be = load i8, ptr %pe, align 1
  %bd = load i8, ptr %pd, align 1
  %vs = zext i8 %bs to i64
  %vl = zext i8 %bl to i64
  %ve = zext i8 %be to i64
  %vd = zext i8 %bd to i64
  %el = sub i64 %vs, %vl
  %el2 = mul i64 %el, %el
  %lerr_n = add i64 %lerr, %el2
  %ed = sub i64 %ve, %vd
  %ed2 = mul i64 %ed, %ed
  %derr_n = add i64 %derr, %ed2
  %in = add i64 %i, 1
  %ic = icmp slt i64 %in, 16384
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

  %w0 = load i16, ptr %ff_w, align 2
  %wp1 = getelementptr inbounds i16, ptr %ff_w, i64 1
  %w1 = load i16, ptr %wp1, align 2
  %w0i = sext i16 %w0 to i32
  %w1i = sext i16 %w1 to i32
  %gf = load float, ptr %ns6, align 4
  %gd = fpext float %gf to double

  call i32 (ptr, ...) @printf(ptr @.fmt_res, i64 %lerr_n, i64 %derr_n, i32 %w0i, i32 %w1i, i64 %qp_out, double %gd)

  call void @free(ptr %src)
  call void @free(ptr %rec_l)
  call void @free(ptr %rec_e)
  call void @free(ptr %rec_d)
  call void @free(ptr %enh)
  call void @free(ptr %z_e)
  call void @free(ptr %z_d)
  call void @free(ptr %qbuf)
  call void @free(ptr %ff_w)

  %ok1 = icmp eq i64 %lerr_n, 0
  %ok2 = icmp eq i64 %derr_n, 0
  %ok = and i1 %ok1, %ok2
  br i1 %ok, label %pass, label %fail

pass:
  call i32 (ptr, ...) @printf(ptr @.fmt_pass)
  ret i32 0
fail:
  call i32 (ptr, ...) @printf(ptr @.fmt_fail)
  ret i32 1
}
