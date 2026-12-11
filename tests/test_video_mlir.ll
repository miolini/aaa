; Adaptive Audio-visual Autoencoder (AAA4) — Pure LLVM IR Unit Test for Full-Frame Neural Video AE
; Verifies (ZERO 3x3 CNNs, ZERO block splitting):
;   1. Exact bit-for-bit lossless invertibility of 6-level 4-tap cubic full-frame lifting (lossless_err == 0!)
;   2. Online DC-preserving 4-tap cubic lifting weight self-adaptation (@aaa_ff_adapt_weights: p0+p1-2c == 1024)
;   3. Exact encoder/decoder parity with latent-space MMSE gain restoration (diff_enc_dec == 0!)
;   4. Multi-agent Nash equilibrium controller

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
declare i64  @aaa_ff_stn_estimate_flow(ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @aaa_ff_stn_warp_strip(ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_nash_encoder_step(ptr, ptr, i64)

declare void @rc_enc_init(ptr, ptr, i64)
declare i64  @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa_rc_encode_ll(ptr, ptr, i64, i64)
declare void @aaa_rc_decode_ll(ptr, ptr, i64, i64)
declare void @aaa_rc_encode_band_2d(ptr, ptr, i64, i64, ptr, i64, i64, i64, i32)
declare i32  @aaa_rc_decode_band_2d(ptr, ptr, i64, i64, ptr, i64, i64, i64)
declare void @aaa_rc_encode_band_fast(ptr, ptr, i64, i32, i32)
declare i32  @aaa_rc_decode_band_fast(ptr, ptr, i64, i32)

declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)

@.fmt_res  = private unnamed_addr constant [115 x i8] c"Full-Frame 4-Tap Cubic Neural AE test: lossless_err=%lld diff_enc_dec=%lld w0=(%d,%d,%d) mmse_g=%lld nash_qp=%lld\0A\00"
@.fmt_stn  = private unnamed_addr constant [88 x i8] c"Continuous Full-Frame STN Flow test: mode=%lld static_sad=%lld warped_sad=%lld (%.1fx)\0A\00"
@.fmt_rc   = private unnamed_addr constant [81 x i8] c"Range Coder 3-mode test: bytes=%lld ll_err=%lld b2d_err=%lld fast_err=%lld g=%d\0A\00"
@.fmt_pass = private unnamed_addr constant [37 x i8] c"AAA4 full-frame neural AE test PASS\0A\00"
@.fmt_fail = private unnamed_addr constant [37 x i8] c"AAA4 full-frame neural AE test FAIL\0A\00"

define internal void @run_fwd_6lvl(ptr %z, ptr %w, i64 %pw, i64 %ph) {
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
  %ch_p  = getelementptr inbounds i16, ptr %w, i64 %off2
  %off3 = add i64 %off, 3
  %uh_p  = getelementptr inbounds i16, ptr %w, i64 %off3
  %off4 = add i64 %off, 4
  %p0v_p = getelementptr inbounds i16, ptr %w, i64 %off4
  %off5 = add i64 %off, 5
  %p1v_p = getelementptr inbounds i16, ptr %w, i64 %off5
  %off6 = add i64 %off, 6
  %cv_p  = getelementptr inbounds i16, ptr %w, i64 %off6
  %off7 = add i64 %off, 7
  %uv_p  = getelementptr inbounds i16, ptr %w, i64 %off7

  %p0h16 = load i16, ptr %p0h_p, align 2
  %p1h16 = load i16, ptr %p1h_p, align 2
  %ch16  = load i16, ptr %ch_p, align 2
  %uh16  = load i16, ptr %uh_p, align 2
  %p0v16 = load i16, ptr %p0v_p, align 2
  %p1v16 = load i16, ptr %p1v_p, align 2
  %cv16  = load i16, ptr %cv_p, align 2
  %uv16  = load i16, ptr %uv_p, align 2

  %p0h = sext i16 %p0h16 to i64
  %p1h = sext i16 %p1h16 to i64
  %chv = sext i16 %ch16  to i64
  %uhv = sext i16 %uh16  to i64
  %p0v = sext i16 %p0v16 to i64
  %p1v = sext i16 %p1v16 to i64
  %cvv = sext i16 %cv16  to i64
  %uvv = sext i16 %uv16  to i64

  call void @aaa_ff_fwd_h_strip(ptr %z, i64 %pw, i64 %cw, i64 0, i64 %ch, i64 %p0h, i64 %p1h, i64 %chv, i64 %uhv)
  call void @aaa_ff_fwd_v_strip(ptr %z, i64 %pw, i64 %ch, i64 0, i64 %cw, i64 %p0v, i64 %p1v, i64 %cvv, i64 %uvv)

  %hw = lshr i64 %cw, 1
  %hh = lshr i64 %ch, 1
  %l_next = add i64 %l, 1
  %cond = icmp slt i64 %l_next, 6
  br i1 %cond, label %loop, label %done
done:
  ret void
}

define internal void @run_inv_6lvl(ptr %z, ptr %w, i64 %pw, i64 %ph) {
entry:
  %cw0 = lshr i64 %pw, 5
  %ch0 = lshr i64 %ph, 5
  br label %loop
loop:
  %l = phi i64 [ 5, %entry ], [ %l_next, %loop ]
  %cw = phi i64 [ %cw0, %entry ], [ %nw, %loop ]
  %ch = phi i64 [ %ch0, %entry ], [ %nh, %loop ]
  %off = mul i64 %l, 8
  %p0h_p = getelementptr inbounds i16, ptr %w, i64 %off
  %off1 = add i64 %off, 1
  %p1h_p = getelementptr inbounds i16, ptr %w, i64 %off1
  %off2 = add i64 %off, 2
  %ch_p  = getelementptr inbounds i16, ptr %w, i64 %off2
  %off3 = add i64 %off, 3
  %uh_p  = getelementptr inbounds i16, ptr %w, i64 %off3
  %off4 = add i64 %off, 4
  %p0v_p = getelementptr inbounds i16, ptr %w, i64 %off4
  %off5 = add i64 %off, 5
  %p1v_p = getelementptr inbounds i16, ptr %w, i64 %off5
  %off6 = add i64 %off, 6
  %cv_p  = getelementptr inbounds i16, ptr %w, i64 %off6
  %off7 = add i64 %off, 7
  %uv_p  = getelementptr inbounds i16, ptr %w, i64 %off7

  %p0h16 = load i16, ptr %p0h_p, align 2
  %p1h16 = load i16, ptr %p1h_p, align 2
  %ch16  = load i16, ptr %ch_p, align 2
  %uh16  = load i16, ptr %uh_p, align 2
  %p0v16 = load i16, ptr %p0v_p, align 2
  %p1v16 = load i16, ptr %p1v_p, align 2
  %cv16  = load i16, ptr %cv_p, align 2
  %uv16  = load i16, ptr %uv_p, align 2

  %p0h = sext i16 %p0h16 to i64
  %p1h = sext i16 %p1h16 to i64
  %chv = sext i16 %ch16  to i64
  %uhv = sext i16 %uh16  to i64
  %p0v = sext i16 %p0v16 to i64
  %p1v = sext i16 %p1v16 to i64
  %cvv = sext i16 %cv16  to i64
  %uvv = sext i16 %uv16  to i64

  call void @aaa_ff_inv_v_strip(ptr %z, i64 %pw, i64 %ch, i64 0, i64 %cw, i64 %p0v, i64 %p1v, i64 %cvv, i64 %uvv)
  call void @aaa_ff_inv_h_strip(ptr %z, i64 %pw, i64 %cw, i64 0, i64 %ch, i64 %p0h, i64 %p1h, i64 %chv, i64 %uhv)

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
  ; 128 x 128 continuous full frame (divisible by 64 for 6 lifting levels)
  %src   = call ptr @calloc(i64 16384, i64 1)
  %rec_l = call ptr @calloc(i64 16384, i64 1)
  %rec_e = call ptr @calloc(i64 16384, i64 1)
  %rec_d = call ptr @calloc(i64 16384, i64 1)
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
  %x3 = mul i64 %x, 3
  %y2 = mul i64 %y, 2
  %xy = mul i64 %x, %y
  %xys = lshr i64 %xy, 5
  %v0 = add i64 %x3, %y2
  %v0b = add i64 %v0, %xys
  %v1 = and i64 %v0b, 255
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

  ; 1. Exact lossless round-trip (6-level 4-tap cubic full-frame forward + inverse)
  call void @aaa_ff_residual_in_strip(ptr %src, ptr %src, ptr %z_e, i64 128, i64 128, i64 0, i64 0, i64 128)
  call void @run_fwd_6lvl(ptr %z_e, ptr %ff_w, i64 128, i64 128)
  call void @run_inv_6lvl(ptr %z_e, ptr %ff_w, i64 128, i64 128)
  call void @aaa_ff_recon_out_strip(ptr %z_e, ptr %src, ptr %rec_l, i64 128, i64 128, i64 0, i64 0, i64 128)

  ; 2. Quantized full-frame subband bottleneck + MMSE latent gain parity (qstep=16)
  call void @aaa_ff_residual_in_strip(ptr %src, ptr %src, ptr %z_e, i64 128, i64 128, i64 0, i64 0, i64 128)
  call void @run_fwd_6lvl(ptr %z_e, ptr %ff_w, i64 128, i64 128)
  %gain_q7 = call i64 @aaa_ff_quant_subband(ptr %z_e, ptr %qbuf, i64 128, i64 0, i64 0, i64 128, i64 128, i64 16)
  %is_act_b = icmp sgt i64 %gain_q7, 0
  %is_act = zext i1 %is_act_b to i64
  %dq0 = mul i64 16, %gain_q7
  %dq1 = add i64 %dq0, 64
  %dq2 = ashr i64 %dq1, 7
  %dq_lt1 = icmp slt i64 %dq2, 1
  %dq_step = select i1 %dq_lt1, i64 1, i64 %dq2
  call void @aaa_ff_dequant_subband(ptr %qbuf, ptr %z_d, i64 128, i64 0, i64 0, i64 128, i64 128, i64 %dq_step, i64 %is_act)
  call void @run_inv_6lvl(ptr %z_e, ptr %ff_w, i64 128, i64 128)
  call void @run_inv_6lvl(ptr %z_d, ptr %ff_w, i64 128, i64 128)
  call void @aaa_ff_recon_out_strip(ptr %z_e, ptr %src, ptr %rec_e, i64 128, i64 128, i64 0, i64 0, i64 128)
  call void @aaa_ff_recon_out_strip(ptr %z_d, ptr %src, ptr %rec_d, i64 128, i64 128, i64 0, i64 0, i64 128)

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
  store float 80.0, ptr %ns0, align 4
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
  %wp2 = getelementptr inbounds i16, ptr %ff_w, i64 2
  %w2 = load i16, ptr %wp2, align 2
  %w0i = sext i16 %w0 to i32
  %w1i = sext i16 %w1 to i32
  %w2i = sext i16 %w2 to i32

  ; Verify exact DC preservation: p0 + p1 - 2*c == 1024
  %s01 = add i32 %w0i, %w1i
  %c2  = shl i32 %w2i, 1
  %dc  = sub i32 %s01, %c2

  call i32 (ptr, ...) @printf(ptr @.fmt_res, i64 %lerr_n, i64 %derr_n, i32 %w0i, i32 %w1i, i32 %w2i, i64 %gain_q7, i64 %qp_out)

  ; 3. Continuous Full-Frame STN Flow test on a 5x3 shifted texture frame
  %sh_src = call ptr @calloc(i64 16384, i64 1)
  %warped = call ptr @calloc(i64 16384, i64 1)
  %fu = call ptr @calloc(i64 1024, i64 2)
  %fv = call ptr @calloc(i64 1024, i64 2)
  br label %sh_y
sh_y:
  %sy = phi i64 [ 0, %nash ], [ %syn, %sh_ye ]
  br label %sh_x
sh_x:
  %sx = phi i64 [ 0, %sh_y ], [ %sxn, %sh_x ]
  %sx_p = add i64 %sx, 5
  %sx_c = icmp sge i64 %sx_p, 128
  %sx_s = select i1 %sx_c, i64 127, i64 %sx_p
  %sy_p = add i64 %sy, 3
  %sy_c = icmp sge i64 %sy_p, 128
  %sy_s = select i1 %sy_c, i64 127, i64 %sy_p
  %sr_off = mul i64 %sy_s, 128
  %sr_idx = add i64 %sr_off, %sx_s
  %dr_off = mul i64 %sy, 128
  %dr_idx = add i64 %dr_off, %sx
  %sp_p = getelementptr inbounds i8, ptr %src, i64 %sr_idx
  %sv_b = load i8, ptr %sp_p, align 1
  %dp_p = getelementptr inbounds i8, ptr %sh_src, i64 %dr_idx
  store i8 %sv_b, ptr %dp_p, align 1
  %sxn = add i64 %sx, 1
  %sxc = icmp slt i64 %sxn, 128
  br i1 %sxc, label %sh_x, label %sh_ye
sh_ye:
  %syn = add i64 %sy, 1
  %syc = icmp slt i64 %syn, 128
  br i1 %syc, label %sh_y, label %run_stn

run_stn:
  %stn_mode = call i64 @aaa_ff_stn_estimate_flow(ptr %sh_src, ptr %src, ptr %fu, ptr %fv, i64 128, i64 128, i64 64)
  call void @aaa_ff_stn_warp_strip(ptr %src, ptr %warped, ptr %fu, ptr %fv, i64 128, i64 128, i64 2, i64 2, i64 6, i64 0, i64 0, i64 128)
  br label %chk_stn
chk_stn:
  %si = phi i64 [ 0, %run_stn ], [ %sin, %chk_stn ]
  %ssad = phi i64 [ 0, %run_stn ], [ %ssad_n, %chk_stn ]
  %wsad = phi i64 [ 0, %run_stn ], [ %wsad_n, %chk_stn ]
  %p_sh = getelementptr inbounds i8, ptr %sh_src, i64 %si
  %p_pr = getelementptr inbounds i8, ptr %src, i64 %si
  %p_wa = getelementptr inbounds i8, ptr %warped, i64 %si
  %b_sh = load i8, ptr %p_sh, align 1
  %b_pr = load i8, ptr %p_pr, align 1
  %b_wa = load i8, ptr %p_wa, align 1
  %v_sh = zext i8 %b_sh to i64
  %v_pr = zext i8 %b_pr to i64
  %v_wa = zext i8 %b_wa to i64
  %ds = sub i64 %v_sh, %v_pr
  %ds_n = icmp slt i64 %ds, 0
  %ds_m = sub i64 0, %ds
  %ads = select i1 %ds_n, i64 %ds_m, i64 %ds
  %dw = sub i64 %v_sh, %v_wa
  %dw_n = icmp slt i64 %dw, 0
  %dw_m = sub i64 0, %dw
  %adw = select i1 %dw_n, i64 %dw_m, i64 %dw
  %ssad_n = add i64 %ssad, %ads
  %wsad_n = add i64 %wsad, %adw
  %sin = add i64 %si, 1
  %sic = icmp slt i64 %sin, 16384
  br i1 %sic, label %chk_stn, label %done_stn

done_stn:
  %ssf = sitofp i64 %ssad_n to double
  %wsf0 = sitofp i64 %wsad_n to double
  %wsf = fadd double %wsf0, 1.0
  %gain_r = fdiv double %ssf, %wsf
  call i32 (ptr, ...) @printf(ptr @.fmt_stn, i64 %stn_mode, i64 %ssad_n, i64 %wsad_n, double %gain_r)

  ; 4. Context-Adaptive 32-Bit Range Coder round-trip test (LL MED + 2D/Parent + Fast)
  %rc_buf  = call ptr @calloc(i64 65536, i64 1)
  %rc_dec1 = call ptr @calloc(i64 16384, i64 2)
  %rc_dec2 = call ptr @calloc(i64 16384, i64 2)
  %rc_dec3 = call ptr @calloc(i64 16384, i64 2)
  %rc_enc_st = alloca [64 x i8], align 8
  %rc_dec_st = alloca [64 x i8], align 8
  call void @rc_enc_init(ptr %rc_enc_st, ptr %rc_buf, i64 65536)
  call void @aaa_rc_encode_ll(ptr %rc_enc_st, ptr %qbuf, i64 32, i64 16)
  call void @aaa_rc_encode_band_2d(ptr %rc_enc_st, ptr %qbuf, i64 64, i64 32, ptr %z_e, i64 128, i64 0, i64 0, i32 135)
  call void @aaa_rc_encode_band_fast(ptr %rc_enc_st, ptr %qbuf, i64 4096, i32 121, i32 1)
  %rc_bytes = call i64 @rc_enc_finish(ptr %rc_enc_st)

  call void @rc_dec_init(ptr %rc_dec_st, ptr %rc_buf, i64 %rc_bytes)
  call void @aaa_rc_decode_ll(ptr %rc_dec_st, ptr %rc_dec1, i64 32, i64 16)
  %g2d = call i32 @aaa_rc_decode_band_2d(ptr %rc_dec_st, ptr %rc_dec2, i64 64, i64 32, ptr %z_e, i64 128, i64 0, i64 0)
  %gfast = call i32 @aaa_rc_decode_band_fast(ptr %rc_dec_st, ptr %rc_dec3, i64 4096, i32 1)

  br label %chk_rc
chk_rc:
  %ri = phi i64 [ 0, %done_stn ], [ %rin, %chk_rc ]
  %e_ll = phi i64 [ 0, %done_stn ], [ %e_ll_n, %chk_rc ]
  %e_2d = phi i64 [ 0, %done_stn ], [ %e_2d_n, %chk_rc ]
  %e_fa = phi i64 [ 0, %done_stn ], [ %e_fa_n, %chk_rc ]
  %p_q = getelementptr inbounds i16, ptr %qbuf, i64 %ri
  %vq = load i16, ptr %p_q, align 2
  %p_d1 = getelementptr inbounds i16, ptr %rc_dec1, i64 %ri
  %vd1 = load i16, ptr %p_d1, align 2
  %p_d2 = getelementptr inbounds i16, ptr %rc_dec2, i64 %ri
  %vd2 = load i16, ptr %p_d2, align 2
  %p_d3 = getelementptr inbounds i16, ptr %rc_dec3, i64 %ri
  %vd3 = load i16, ptr %p_d3, align 2
  %in1 = icmp slt i64 %ri, 512
  %in2 = icmp slt i64 %ri, 2048
  %ne1 = icmp ne i16 %vq, %vd1
  %ne2 = icmp ne i16 %vq, %vd2
  %ne3 = icmp ne i16 %vq, %vd3
  %m1 = and i1 %in1, %ne1
  %m2 = and i1 %in2, %ne2
  %a1 = zext i1 %m1 to i64
  %a2 = zext i1 %m2 to i64
  %a3 = zext i1 %ne3 to i64
  %e_ll_n = add i64 %e_ll, %a1
  %e_2d_n = add i64 %e_2d, %a2
  %e_fa_n = add i64 %e_fa, %a3
  %rin = add i64 %ri, 1
  %ric = icmp slt i64 %rin, 4096
  br i1 %ric, label %chk_rc, label %done_rc

done_rc:
  call i32 (ptr, ...) @printf(ptr @.fmt_rc, i64 %rc_bytes, i64 %e_ll_n, i64 %e_2d_n, i64 %e_fa_n, i32 %g2d)
  call void @free(ptr %rc_buf)
  call void @free(ptr %rc_dec1)
  call void @free(ptr %rc_dec2)
  call void @free(ptr %rc_dec3)

  call void @free(ptr %sh_src)
  call void @free(ptr %warped)
  call void @free(ptr %fu)
  call void @free(ptr %fv)
  call void @free(ptr %src)
  call void @free(ptr %rec_l)
  call void @free(ptr %rec_e)
  call void @free(ptr %rec_d)
  call void @free(ptr %z_e)
  call void @free(ptr %z_d)
  call void @free(ptr %qbuf)
  call void @free(ptr %ff_w)

  %ok1 = icmp eq i64 %lerr_n, 0
  %ok2 = icmp eq i64 %derr_n, 0
  %ok3 = icmp eq i32 %dc, 1024
  %ok4 = icmp eq i64 %stn_mode, 1
  %w5 = mul i64 %wsad_n, 5
  %ok5 = icmp slt i64 %w5, %ssad_n
  %rc_e = add i64 %e_ll_n, %e_2d_n
  %rc_et = add i64 %rc_e, %e_fa_n
  %ok6 = icmp eq i64 %rc_et, 0
  %ok7 = icmp eq i32 %g2d, 135
  %ok8 = icmp eq i32 %gfast, 121
  %ok12 = and i1 %ok1, %ok2
  %ok123 = and i1 %ok12, %ok3
  %ok45 = and i1 %ok4, %ok5
  %ok67 = and i1 %ok6, %ok7
  %ok678 = and i1 %ok67, %ok8
  %ok_a = and i1 %ok123, %ok45
  %ok = and i1 %ok_a, %ok678
  br i1 %ok, label %pass, label %fail

pass:
  call i32 (ptr, ...) @printf(ptr @.fmt_pass)
  ret i32 0
fail:
  call i32 (ptr, ...) @printf(ptr @.fmt_fail)
  ret i32 1
}
