; Adaptive Audio-visual Autoencoder (AAA4) — Pure Direct Full-Frame Joint Neural Codec (Pure LLVM IR)
;
; ZERO 3x3 CNNs, ZERO block splitting, ZERO resizing, ZERO audio resampling, ZERO hybrid classical tools:
;   - Full-Frame 6/7-Level 4-Tap Cubic Learned Convolutional Lifting Video AE (Y: 6-7 lvls, UV: 5-6 lvls)
;   - Online DC-Preserving Multi-Scale 4-Tap Cubic Weight Self-Adaptation (@aaa_ff_adapt_weights)
;   - Latent-Space Per-Subband MMSE Optimal Gain Restoration (removes shrinkage bias & ringing, ZERO 3x3 CNN!)
;   - Pure Full-Frame Continuous Bilinear Neural Spatial Transformer (STN) Optical Flow (Y + U + V jointly!)
;   - 2D-Neighbor + Parent-Subband Context-Adaptive 32-Bit Range Coder + 64-bit word-skip Fine Range Coder
;   - Full-Frame 6-Level 1D Joint Audio Autoencoder (@aaa_ff_audio_encode/decode_joint) with Range-coded bands
;   - Multi-Agent Nash Equilibrium Controller over an unknown dynamic list of decoder instances

; External pure MLIR full-frame neural kernels
declare void @aaa_ff_init_weights(ptr)
declare void @aaa_ff_adapt_weights(ptr, ptr, i64, i64)
declare void @aaa_ff_residual_in_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_ff_recon_out_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_v_p1(ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_v_p2(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_v_p1(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_v_p2(ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_ff_quant_subband(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_dequant_subband(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_ff_latent_gate_quant_subband(ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_latent_dequant_fuse_subband(ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_ff_latent_cross_gate_quant(ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_latent_cross_dequant_fuse(ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_ff_stn_estimate_flow(ptr, ptr, ptr, ptr, i64, i64, i64)
declare i64  @aaa_ff_stn_stage_a(ptr, ptr, ptr, ptr, i64, i64, i64, ptr)
declare void @aaa_ff_stn_stage_b_strip(ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare i64  @aaa_ff_stn_stage_c(ptr, ptr, ptr, ptr, i64, i64, i64, ptr)
declare void @aaa_ff_stn_warp_strip(ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_nash_encoder_step(ptr, ptr, i64)
declare void @aaa_nash_decoder_step(ptr)

declare void @aaa_av_adapt_audio_weights(ptr, ptr, i64, i64)
declare void @aaa_av_init_audio_weights(ptr)
declare void @aaa_av_extract_video_ctx_ff(ptr, ptr, i64, i64, i64, i64, ptr)
declare i64  @aaa_av_audio_band_qstep(i64, i64)
declare void @aaa_av_audio_fwd_full(ptr, ptr, ptr, i64, i64)
declare void @aaa_av_audio_inv_full(ptr, ptr, ptr, i64, i64)
declare i64  @aaa_av_audio_band_quant(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, ptr)
declare void @aaa_av_audio_band_dequant(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_av_audio_finalize_ctx_lms(ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @aaa_av_a2v_shift_ll(ptr, i64, i64, i64, ptr, ptr, i64, i64)
declare void @aaa_av_a2v_lms_update(ptr, ptr, i64, i64, i64, ptr, ptr, i64, i64)

; External LLVM IR 32-bit Context-Adaptive Range Coder & threadpool
%RangeEnc = type { ptr, i64, i64, i64, i32, i8, i64 }
%RangeDec = type { ptr, i64, i64, i32, i32 }

declare void @rc_enc_init(ptr, ptr, i64)
declare i64  @rc_enc_finish(ptr)
declare void @rc_enc_bypass(ptr, i32)
declare void @rc_dec_init(ptr, ptr, i64)
declare i32  @rc_dec_bypass(ptr)
declare void @rc_enc_alpha(ptr, i32)
declare i32  @rc_dec_alpha(ptr)
declare void @aaa_rc_encode_ll(ptr, ptr, i64, i64)
declare void @aaa_rc_decode_ll(ptr, ptr, i64, i64)
declare void @aaa_rc_encode_band_2d(ptr, ptr, i64, i64, ptr, i64, i64, i64, i32)
declare i32  @aaa_rc_decode_band_2d(ptr, ptr, i64, i64, ptr, i64, i64, i64)
declare void @aaa_rc_encode_band_fast(ptr, ptr, i64, i32, i32)
declare i32  @aaa_rc_decode_band_fast(ptr, ptr, i64, i32)
declare void @rc_enc_a_alpha(ptr, i32)
declare i32  @rc_dec_a_alpha(ptr)
declare i32  @aaa_checksum32(ptr, i64)

declare ptr    @aaa_tp_create(i64)
declare void   @aaa_tp_run(ptr, ptr, ptr)
declare void   @aaa_tp_destroy(ptr)
declare double @aaa_now_sec()
declare double @aaa_cpu_sec()
declare i64    @aaa_hw_cores()
declare i64    @aaa_default_threads()

; Standard C library I/O & memory
declare ptr  @calloc(i64, i64)
declare ptr  @malloc(i64)
declare void @free(ptr)
declare ptr  @memcpy(ptr, ptr, i64)
declare ptr  @memset(ptr, i32, i64)
declare ptr  @fopen(ptr, ptr)
declare i64  @fread(ptr, i64, i64, ptr)
declare i64  @fwrite(ptr, i64, i64, ptr)
declare i32  @fclose(ptr)
declare i32  @printf(ptr, ...)

; Stream Header (32 bytes): magic = "AAA4" (0x34414141 = 876691777)
%AaaStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }

; Frame Header (48 bytes, exact natural alignment — shared with net.ll & wasm_decoder.ll)
%AaaFrameHdr = type {
  i32,        ; 0 (0):  magic "AAAF" (0x46414141 = 1178681665)
  i32,        ; 1 (4):  frame_idx
  i8,         ; 2 (8):  frame_type (0=Intra Keyframe w/ 112B 7-lvl cubic weights, 1=Inter)
  i8,         ; 3 (9):  active_grp_mask (6-bit mask of non-empty video subband groups)
  i16,        ; 4 (10): qp_y  (1 .. 8192)
  i16,        ; 5 (12): qp_uv (1 .. 16384)
  [3 x i16],  ; 6 (14): telemetry summary [w0_p0h, ctx_v[0], ctx_a[0]]
  i32,        ; 7 (20): video_bytes
  i32,        ; 8 (24): audio_frames
  i16,        ; 9 (28): audio_qa
  i16,        ; 10 (30): flags (bit 0 = joint audio active, bit 1 = continuous STN flow active)
  i32,        ; 11 (32): audio_bytes
  i32,        ; 12 (36): checksum32
  i32,        ; 13 (40): nash_gap_milli
  i32         ; 14 (44): total_payload_bytes
}

; Full-Frame Joint Audio-Visual Autoencoder Session Context (fields 0..50 ABI-locked with net.ll!)
%AaaCtx = type {
  i64,          ; 0: w (native)
  i64,          ; 1: h (native)
  i64,          ; 2: pad_w (mult of 64)
  i64,          ; 3: pad_h (mult of 64)
  i64,          ; 4: uv_w  (pad_w / 2, mult of 32)
  i64,          ; 5: uv_h  (pad_h / 2, mult of 32)
  i64,          ; 6: fps
  i64,          ; 7: sample_rate (native)
  i64,          ; 8: channels (native)
  i64,          ; 9: gop_size
  i64,          ; 10: num_threads
  ptr,          ; 11: ThreadPool*
  ptr, ptr, ptr, ; 12,13,14: src_y, src_u, src_v
  ptr, ptr, ptr, ; 15,16,17: rec_y, rec_u, rec_v
  ptr, ptr, ptr, ; 18,19,20: prev_y, prev_u, prev_v
  ptr,           ; 21: warp_y (continuous STN warped Y reference)
  ptr, ptr, ptr, ; 22,23,24: z_y, z_u, z_v (full-frame i16 lifting tensors)
  ptr, ptr, ptr, ; 25,26,27: q_y, q_u, q_v (band quantization scratch buffers)
  [6 x ptr],     ; 28: grp_bufs (6 balanced subband groups: HL0, LH0, HH0, Y-coarse, U, V)
  [6 x i64],     ; 29: grp_lens
  i64,           ; 30: grp_cap
  i64,           ; 31: cur_frame_type (0=I, 1=Inter)
  i64,           ; 32: cur_qp_y
  i64,           ; 33: cur_qp_uv
  i64,           ; 34: cur_active_mask
  [64 x i16],    ; 35: ff_weights (7 levels x 8 Q10 4-tap cubic weights)
  [256 x i16],   ; 36: aud_weights (6 levels x 4 lifting + W_v2a[64])
  [16 x i32],    ; 37: ctx_v (shared 8-dim visual context from LL)
  [16 x i32],    ; 38: ctx_a (shared 8-dim acoustic salience context)
  ptr,           ; 39: dec_video_payload
  [6 x i64],     ; 40: dec_grp_offs
  [16 x float],  ; 41: nash_enc_state
  [16 x float],  ; 42: nash_dec_state
  i64,           ; 43: dec_lvl_skip (Nash client latent bandwidth adaptation)
  i64,           ; 44: dec_lat_gain (Nash client latent gain Q7)
  ptr, ptr, ptr, ; 45,46,47: aud_in, aud_res, aud_rec (i16)
  i64,           ; 48: aud_cap_samples
  ptr,           ; 49: pkt_buf
  i64,           ; 50: pkt_cap
  [1024 x i16],  ; 51: flow_u (continuous STN flow lattice U in Q2 pixels)
  i64,           ; 52: stn_mode (0=static, 1=continuous STN warp)
  [64 x i8],     ; 53: aud_band_flags
  ptr,           ; 54: par_z
  i64,           ; 55: par_stride
  i64,           ; 56: par_cur_w
  i64,           ; 57: par_cur_h
  i64,           ; 58: par_p0
  i64,           ; 59: par_p1
  i64,           ; 60: par_cc
  i64,           ; 61: par_u
  ptr,           ; 62: par_tmp
  ptr, ptr,      ; 63,64: warp_u, warp_v (continuous STN warped chroma references)
  i64, i64,      ; 65,66: num_lvls_y (6 or 7), num_lvls_uv (5 or 6)
  i64, i64, i64, ; 67,68,69: stn_fw, stn_fh, stn_shift
  [1024 x i16],  ; 70: flow_v (continuous STN flow lattice V in Q1 pixels)
  ptr,           ; 71: stn_buf (scratch for Range-coded STN flow)
  i64,           ; 72: stn_bytes
  ptr, ptr, ptr, ; 73,74,75: z_prev_y, z_prev_u, z_prev_v (persistent recurrent neural latents!)
  ptr,           ; 76: prev_src_y (previous clean source Y for zero-D_phi encoder STN estimation!)
  [16 x i64],    ; 77: stn_stats (shared Stage A -> B -> C + [13]=av_core_ready, [14]=g3_done, [15]=slot)
  ptr,           ; 78: za_cur  (8192 x i32 = 32KB unified audio 4-tap cubic lifting latents)
  ptr,           ; 79: za_prev (8192 x i32 = 32KB recurrent audio latents for Wiener gating)
  i64,           ; 80: cur_aud_frames
  i64            ; 81: cur_aud_qa (unified joint A/V audio qstep)
}

@.mode_rb = private unnamed_addr constant [3 x i8] c"rb\00"
@.mode_wb = private unnamed_addr constant [3 x i8] c"wb\00"
@.grp_order = private unnamed_addr constant [6 x i64] [i64 3, i64 4, i64 5, i64 0, i64 1, i64 2]
@.fmt_enc_done = private unnamed_addr constant [115 x i8] c"AAA6 encode: %lld frames (%lldx%lld @ %lldfps) | %.2f FPS | %.2f Mbps (%.1fx) | CPU load: %.1f%% | Nash gap: %.4f\0A\00"
@.fmt_dec_done = private unnamed_addr constant [91 x i8] c"AAA6 decode: %lld frames (%lldx%lld) | %.2f FPS | CPU load: %.1f%% | FF w0=(%d,%d) v2a=%d\0A\00"
@.fmt_bench = private unnamed_addr constant [122 x i8] c"AAA6 bench (%lldx%lld, %lld frames, %lld thr): ENC %.2f FPS (CPU %.1f%%) | DEC %.2f FPS (CPU %.1f%%) | %.2f Mbps (%.1fx)\0A\00"
@.fmt_err_open = private unnamed_addr constant [33 x i8] c"AAA6 ERROR: failed to open file\0A\00"
@.fmt_err_hdr  = private unnamed_addr constant [37 x i8] c"AAA6 ERROR: invalid AAA6 stream hdr\0A\00"
@.fmt_cbr_done = private unnamed_addr constant [122 x i8] c"AAA6 CBR: %lld frames (%lldx%lld @ %lldfps) | target %lldk -> actual %.1f kbps (%.1fx) | %.1f FPS | CPU %.1f%% | qp=%lld\0A\00"

define void @put_u32(ptr %p, i32 %v) {
entry:
  store i32 %v, ptr %p, align 1
  ret void
}

define i32 @get_u32(ptr %p) {
entry:
  %v = load i32, ptr %p, align 1
  ret i32 %v
}

; Exact L2-Norm + Perceptual CSF Multi-Scale Subband Quantization Step (AAA5)
; Protects Luma LL (<= 128) while letting Chroma LL scale to <= 384; gentle CSF weighting
; trims invisible L0 noise (1.25x) and boosts VMAF-critical L2..L6 detail (0.94x).
define i64 @aaa_ff_band_qstep(i64 %qp, i64 %lvl, i64 %num_lvls, i64 %is_hh, i64 %is_ll, i64 %is_uv) {
entry:
  %qf = shl i64 %qp, 2
  %ll_b = icmp ne i64 %is_ll, 0
  br i1 %ll_b, label %do_ll, label %do_detail

do_ll:
  %q_ll0 = ashr i64 %qf, %num_lvls
  %ll_hi = icmp sgt i64 %q_ll0, 128
  %q_ll = select i1 %ll_hi, i64 128, i64 %q_ll0
  br label %clamp

do_detail:
  %base0 = ashr i64 %qf, %lvl
  %base_lt1 = icmp slt i64 %base0, 1
  %base = select i1 %base_lt1, i64 1, i64 %base0
  %is_l0 = icmp eq i64 %lvl, 0
  %is_l1 = icmp eq i64 %lvl, 1
  %m_l0 = mul i64 %base, 17
  %m_l1 = mul i64 %base, 16
  %m_lo = mul i64 %base, 15
  %m1 = select i1 %is_l1, i64 %m_l1, i64 %m_lo
  %m2 = select i1 %is_l0, i64 %m_l0, i64 %m1
  %csf0 = ashr i64 %m2, 4
  %csf_lt1 = icmp slt i64 %csf0, 1
  %csf = select i1 %csf_lt1, i64 1, i64 %csf0
  %hh_b = icmp ne i64 %is_hh, 0
  %b12 = mul i64 %csf, 12
  %bhh = ashr i64 %b12, 3
  %q_det = select i1 %hh_b, i64 %bhh, i64 %csf
  br label %clamp

clamp:
  %qr = phi i64 [ %q_ll, %do_ll ], [ %q_det, %do_detail ]
  %lt1 = icmp slt i64 %qr, 1
  %c1 = select i1 %lt1, i64 1, i64 %qr
  %gt16k = icmp sgt i64 %c1, 16384
  %c2 = select i1 %gt16k, i64 16384, i64 %c1
  ret i64 %c2
}

; Exact matching MMSE latent dequantization step from (qs, gain_q7)
define internal i64 @ff_calc_dq_step(i64 %qs, i32 %gain_q7) alwaysinline {
entry:
  %g64 = zext i32 %gain_q7 to i64
  %m = mul i64 %qs, %g64
  %r = add i64 %m, 64
  %d = ashr i64 %r, 7
  %lt1 = icmp slt i64 %d, 1
  %out = select i1 %lt1, i64 1, i64 %d
  ret i64 %out
}

; Coarse-to-Fine Full-Frame Subband Range Encoder (LL + levels [lvl_end-1 .. lvl_start])
; Direct Latent-Space Per-Subband Wiener Context Gating (alpha_q4 in [0..16]) + MMSE gain_q7!
; Returns 1 if any subband in this group is active or alpha != default, else 0 (whole-group dead skip!).
define internal i32 @ff_enc_band_range(
    ptr %rc, ptr %z, ptr %z_ref, ptr %q_scr, i64 %pw, i64 %ph,
    i64 %num_lvls, i64 %lvl_start, i64 %lvl_end, i64 %inc_ll, i64 %qp, i32 %is_intra, i64 %is_uv) {
entry:
  %intra64 = zext i32 %is_intra to i64
  %intra_b = icmp ne i32 %is_intra, 0
  %def_a32 = select i1 %intra_b, i32 0, i32 16
  %do_ll = icmp ne i64 %inc_ll, 0
  br i1 %do_ll, label %enc_ll, label %loop_init

enc_ll:
  %llw = lshr i64 %pw, %num_lvls
  %llh = lshr i64 %ph, %num_lvls
  %qs_ll = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %num_lvls, i64 %num_lvls, i64 0, i64 1, i64 %is_uv)
  %neg_qs_ll = sub i64 0, %qs_ll
  %pk_ll = call i64 @aaa_ff_latent_gate_quant_subband(ptr %z, ptr %z_ref, ptr %q_scr, i64 %pw, i64 0, i64 0, i64 %llw, i64 %llh, i64 %neg_qs_ll, i64 %intra64)
  %a_ll64 = lshr i64 %pk_ll, 8
  %a_ll32 = trunc i64 %a_ll64 to i32
  %g_ll64 = and i64 %pk_ll, 255
  %g_ll = trunc i64 %g_ll64 to i32
  %ll_g_nz = icmp sgt i32 %g_ll, 0
  %ll_a_ch = icmp ne i32 %a_ll32, %def_a32
  %ll_need_b = or i1 %ll_g_nz, %ll_a_ch
  %ll_any = zext i1 %ll_need_b to i32
  br i1 %intra_b, label %ll_intra, label %ll_inter

ll_intra:
  %ll_act = icmp sgt i32 %g_ll, 0
  %ll_bit = zext i1 %ll_act to i32
  call void @rc_enc_bypass(ptr %rc, i32 %ll_bit)
  br i1 %ll_act, label %ll_intra_go, label %loop_init
ll_intra_go:
  call void @aaa_rc_encode_ll(ptr %rc, ptr %q_scr, i64 %llw, i64 %llh)
  br label %loop_init

ll_inter:
  call void @rc_enc_alpha(ptr %rc, i32 %a_ll32)
  call void @aaa_rc_encode_band_2d(ptr %rc, ptr %q_scr, i64 %llw, i64 %llh, ptr null, i64 0, i64 0, i64 0, i32 %g_ll)
  br label %loop_init

loop_init:
  %any0 = phi i32 [ 0, %entry ], [ %ll_any, %ll_intra ], [ %ll_any, %ll_intra_go ], [ %ll_any, %ll_inter ]
  %l0 = sub i64 %lvl_end, 1
  br label %loop

loop:
  %l = phi i64 [ %l0, %loop_init ], [ %l_next, %lvl_done ]
  %any_acc = phi i32 [ %any0, %loop_init ], [ %any_l, %lvl_done ]
  %more = icmp sge i64 %l, %lvl_start
  br i1 %more, label %loop_body, label %done

loop_body:
  %sh = add i64 %l, 1
  %bw_s = lshr i64 %pw, %sh
  %bh_s = lshr i64 %ph, %sh
  %area = mul i64 %bw_s, %bh_s
  %qs = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 0, i64 0, i64 %is_uv)
  %qs_hh = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 1, i64 0, i64 %is_uv)

  %use_2d = icmp sle i64 %area, 36864
  %lp1 = add i64 %l, 1
  %has_par = icmp slt i64 %lp1, %num_lvls
  %z_par = select i1 %has_par, ptr %z, ptr null
  %pbw = lshr i64 %bw_s, 1
  %pbh = lshr i64 %bh_s, 1
  %ll_shift = sub i64 %num_lvls, %sh

  ; HL (x0=bw_s, y0=0)
  %pk_hl = call i64 @aaa_ff_latent_cross_gate_quant(ptr %z, ptr %z_ref, ptr %q_scr, i64 %pw, i64 %bw_s, i64 0, i64 %bw_s, i64 %bh_s, i64 %pbw, i64 0, i64 %ll_shift, i64 %qs, i64 %intra64)
  %a_hl64 = lshr i64 %pk_hl, 8
  %a_hl32 = trunc i64 %a_hl64 to i32
  %g_hl64 = and i64 %pk_hl, 255
  %g_hl = trunc i64 %g_hl64 to i32
  %hl_gn = icmp sgt i32 %g_hl, 0
  %hl_ac = icmp ne i32 %a_hl32, %def_a32
  %hl_nb = or i1 %hl_gn, %hl_ac
  %hl_n32 = zext i1 %hl_nb to i32
  %any1 = or i32 %any_acc, %hl_n32
  br i1 %intra_b, label %hl_code, label %hl_alpha
hl_alpha:
  call void @rc_enc_alpha(ptr %rc, i32 %a_hl32)
  br label %hl_code
hl_code:
  br i1 %use_2d, label %hl_2d, label %hl_fast
hl_2d:
  call void @aaa_rc_encode_band_2d(ptr %rc, ptr %q_scr, i64 %bw_s, i64 %bh_s, ptr %z_par, i64 %pw, i64 %pbw, i64 0, i32 %g_hl)
  br label %do_lh
hl_fast:
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %q_scr, i64 %area, i32 %g_hl, i32 1)
  br label %do_lh

do_lh:
  ; LH (x0=0, y0=bh_s)
  %pk_lh = call i64 @aaa_ff_latent_cross_gate_quant(ptr %z, ptr %z_ref, ptr %q_scr, i64 %pw, i64 0, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 0, i64 %pbh, i64 %ll_shift, i64 %qs, i64 %intra64)
  %a_lh64 = lshr i64 %pk_lh, 8
  %a_lh32 = trunc i64 %a_lh64 to i32
  %g_lh64 = and i64 %pk_lh, 255
  %g_lh = trunc i64 %g_lh64 to i32
  %lh_gn = icmp sgt i32 %g_lh, 0
  %lh_ac = icmp ne i32 %a_lh32, %def_a32
  %lh_nb = or i1 %lh_gn, %lh_ac
  %lh_n32 = zext i1 %lh_nb to i32
  %any2 = or i32 %any1, %lh_n32
  br i1 %intra_b, label %lh_code, label %lh_alpha
lh_alpha:
  call void @rc_enc_alpha(ptr %rc, i32 %a_lh32)
  br label %lh_code
lh_code:
  br i1 %use_2d, label %lh_2d, label %lh_fast
lh_2d:
  call void @aaa_rc_encode_band_2d(ptr %rc, ptr %q_scr, i64 %bw_s, i64 %bh_s, ptr %z_par, i64 %pw, i64 0, i64 %pbh, i32 %g_lh)
  br label %do_hh
lh_fast:
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %q_scr, i64 %area, i32 %g_lh, i32 1)
  br label %do_hh

do_hh:
  ; HH (x0=bw_s, y0=bh_s)
  %pk_hh = call i64 @aaa_ff_latent_cross_gate_quant(ptr %z, ptr %z_ref, ptr %q_scr, i64 %pw, i64 %bw_s, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %pbw, i64 %pbh, i64 %ll_shift, i64 %qs_hh, i64 %intra64)
  %a_hh64 = lshr i64 %pk_hh, 8
  %a_hh32 = trunc i64 %a_hh64 to i32
  %g_hh64 = and i64 %pk_hh, 255
  %g_hh = trunc i64 %g_hh64 to i32
  %hh_gn = icmp sgt i32 %g_hh, 0
  %hh_ac = icmp ne i32 %a_hh32, %def_a32
  %hh_nb = or i1 %hh_gn, %hh_ac
  %hh_n32 = zext i1 %hh_nb to i32
  %any_l = or i32 %any2, %hh_n32
  br i1 %intra_b, label %hh_code, label %hh_alpha
hh_alpha:
  call void @rc_enc_alpha(ptr %rc, i32 %a_hh32)
  br label %hh_code
hh_code:
  br i1 %use_2d, label %hh_2d, label %hh_fast
hh_2d:
  call void @aaa_rc_encode_band_2d(ptr %rc, ptr %q_scr, i64 %bw_s, i64 %bh_s, ptr %z_par, i64 %pw, i64 %pbw, i64 %pbh, i32 %g_hh)
  br label %lvl_done
hh_fast:
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %q_scr, i64 %area, i32 %g_hh, i32 1)
  br label %lvl_done

lvl_done:
  %l_next = sub i64 %l, 1
  br label %loop

done:
  ret i32 %any_acc
}

; Exact Mirror Coarse-to-Fine Full-Frame Subband Range Decoder (with Wiener Latent Context Fusion!)
define internal void @ff_dec_band_range(
    ptr %rc, ptr %z, ptr %z_ref, ptr %q_scr, i64 %pw, i64 %ph,
    i64 %num_lvls, i64 %lvl_start, i64 %lvl_end, i64 %inc_ll, i64 %qp, i32 %is_intra, i64 %is_uv) {
entry:
  %intra_b = icmp ne i32 %is_intra, 0
  %do_ll = icmp ne i64 %inc_ll, 0
  br i1 %do_ll, label %dec_ll, label %loop_init

dec_ll:
  %llw = lshr i64 %pw, %num_lvls
  %llh = lshr i64 %ph, %num_lvls
  %qs_ll = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %num_lvls, i64 %num_lvls, i64 0, i64 1, i64 %is_uv)
  br i1 %intra_b, label %ll_intra, label %ll_inter

ll_intra:
  %ll_bit = call i32 @rc_dec_bypass(ptr %rc)
  %ll_act = icmp ne i32 %ll_bit, 0
  br i1 %ll_act, label %ll_intra_go, label %ll_intra_skip
ll_intra_go:
  call void @aaa_rc_decode_ll(ptr %rc, ptr %q_scr, i64 %llw, i64 %llh)
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 0, i64 0, i64 %llw, i64 %llh, i64 %qs_ll, i64 1)
  br label %loop_init
ll_intra_skip:
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 0, i64 0, i64 %llw, i64 %llh, i64 %qs_ll, i64 0)
  br label %loop_init

ll_inter:
  %a_ll32 = call i32 @rc_dec_alpha(ptr %rc)
  %a_ll64 = zext i32 %a_ll32 to i64
  %g_ll = call i32 @aaa_rc_decode_band_2d(ptr %rc, ptr %q_scr, i64 %llw, i64 %llh, ptr null, i64 0, i64 0, i64 0)
  %act_ll_b = icmp sgt i32 %g_ll, 0
  %act_ll = zext i1 %act_ll_b to i64
  %dq_ll = call i64 @ff_calc_dq_step(i64 %qs_ll, i32 %g_ll)
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %q_scr, ptr %z_ref, ptr %z, i64 %pw, i64 0, i64 0, i64 %llw, i64 %llh, i64 %dq_ll, i64 %a_ll64, i64 %act_ll)
  br label %loop_init

loop_init:
  %l0 = sub i64 %lvl_end, 1
  br label %loop

loop:
  %l = phi i64 [ %l0, %loop_init ], [ %l_next, %lvl_done ]
  %more = icmp sge i64 %l, %lvl_start
  br i1 %more, label %loop_body, label %done

loop_body:
  %sh = add i64 %l, 1
  %bw_s = lshr i64 %pw, %sh
  %bh_s = lshr i64 %ph, %sh
  %area = mul i64 %bw_s, %bh_s
  %qs = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 0, i64 0, i64 %is_uv)
  %qs_hh = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 1, i64 0, i64 %is_uv)

  %use_2d = icmp sle i64 %area, 36864
  %lp1 = add i64 %l, 1
  %has_par = icmp slt i64 %lp1, %num_lvls
  %z_par = select i1 %has_par, ptr %z, ptr null
  %pbw = lshr i64 %bw_s, 1
  %pbh = lshr i64 %bh_s, 1
  %ll_sh0 = sub i64 %num_lvls, %sh
  %ll_shift = select i1 %intra_b, i64 -1, i64 %ll_sh0

  ; HL
  br i1 %intra_b, label %hl_a0, label %hl_ad
hl_ad:
  %a_hl_d = call i32 @rc_dec_alpha(ptr %rc)
  %a_hl_64 = zext i32 %a_hl_d to i64
  br label %hl_dec
hl_a0:
  br label %hl_dec
hl_dec:
  %a_hl = phi i64 [ 0, %hl_a0 ], [ %a_hl_64, %hl_ad ]
  br i1 %use_2d, label %hl_2d, label %hl_fast
hl_2d:
  %g_hl_2d = call i32 @aaa_rc_decode_band_2d(ptr %rc, ptr %q_scr, i64 %bw_s, i64 %bh_s, ptr %z_par, i64 %pw, i64 %pbw, i64 0)
  br label %hl_dq
hl_fast:
  %g_hl_fa = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %q_scr, i64 %area, i32 1)
  br label %hl_dq
hl_dq:
  %g_hl = phi i32 [ %g_hl_2d, %hl_2d ], [ %g_hl_fa, %hl_fast ]
  %ahl_b = icmp sgt i32 %g_hl, 0
  %ahl = zext i1 %ahl_b to i64
  %dq_hl = call i64 @ff_calc_dq_step(i64 %qs, i32 %g_hl)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %q_scr, ptr %z_ref, ptr %z, i64 %pw, i64 %bw_s, i64 0, i64 %bw_s, i64 %bh_s, i64 %pbw, i64 0, i64 %ll_shift, i64 %dq_hl, i64 %a_hl, i64 %ahl)

  ; LH
  br i1 %intra_b, label %lh_a0, label %lh_ad
lh_ad:
  %a_lh_d = call i32 @rc_dec_alpha(ptr %rc)
  %a_lh_64 = zext i32 %a_lh_d to i64
  br label %lh_dec
lh_a0:
  br label %lh_dec
lh_dec:
  %a_lh = phi i64 [ 0, %lh_a0 ], [ %a_lh_64, %lh_ad ]
  br i1 %use_2d, label %lh_2d, label %lh_fast
lh_2d:
  %g_lh_2d = call i32 @aaa_rc_decode_band_2d(ptr %rc, ptr %q_scr, i64 %bw_s, i64 %bh_s, ptr %z_par, i64 %pw, i64 0, i64 %pbh)
  br label %lh_dq
lh_fast:
  %g_lh_fa = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %q_scr, i64 %area, i32 1)
  br label %lh_dq
lh_dq:
  %g_lh = phi i32 [ %g_lh_2d, %lh_2d ], [ %g_lh_fa, %lh_fast ]
  %alh_b = icmp sgt i32 %g_lh, 0
  %alh = zext i1 %alh_b to i64
  %dq_lh = call i64 @ff_calc_dq_step(i64 %qs, i32 %g_lh)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %q_scr, ptr %z_ref, ptr %z, i64 %pw, i64 0, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 0, i64 %pbh, i64 %ll_shift, i64 %dq_lh, i64 %a_lh, i64 %alh)

  ; HH
  br i1 %intra_b, label %hh_a0, label %hh_ad
hh_ad:
  %a_hh_d = call i32 @rc_dec_alpha(ptr %rc)
  %a_hh_64 = zext i32 %a_hh_d to i64
  br label %hh_dec
hh_a0:
  br label %hh_dec
hh_dec:
  %a_hh = phi i64 [ 0, %hh_a0 ], [ %a_hh_64, %hh_ad ]
  br i1 %use_2d, label %hh_2d, label %hh_fast
hh_2d:
  %g_hh_2d = call i32 @aaa_rc_decode_band_2d(ptr %rc, ptr %q_scr, i64 %bw_s, i64 %bh_s, ptr %z_par, i64 %pw, i64 %pbw, i64 %pbh)
  br label %hh_dq
hh_fast:
  %g_hh_fa = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %q_scr, i64 %area, i32 1)
  br label %hh_dq
hh_dq:
  %g_hh = phi i32 [ %g_hh_2d, %hh_2d ], [ %g_hh_fa, %hh_fast ]
  %ahh_b = icmp sgt i32 %g_hh, 0
  %ahh = zext i1 %ahh_b to i64
  %dq_hh = call i64 @ff_calc_dq_step(i64 %qs_hh, i32 %g_hh)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %q_scr, ptr %z_ref, ptr %z, i64 %pw, i64 %bw_s, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %pbw, i64 %pbh, i64 %ll_shift, i64 %dq_hh, i64 %a_hh, i64 %ahh)
  br label %lvl_done

lvl_done:
  %l_next = sub i64 %l, 1
  br label %loop

done:
  ret void
}

; ---------------------------------------------------------------------------
; ThreadPool Workers (Zero Spatial Block Seams, Zero 3x3 CNNs!)
; ---------------------------------------------------------------------------
define internal void @w_ff_stn_warp(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p63 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 63
  %p64 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 64
  %p67 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 67
  %p68 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 68
  %p69 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 69
  %fu  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51, i64 0
  %fv  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 70, i64 0

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %py = load ptr, ptr %p18, align 8
  %pu = load ptr, ptr %p19, align 8
  %pv = load ptr, ptr %p20, align 8
  %wy = load ptr, ptr %p21, align 8
  %wu = load ptr, ptr %p63, align 8
  %wv = load ptr, ptr %p64, align 8
  %fw = load i64, ptr %p67, align 8
  %fh = load i64, ptr %p68, align 8
  %sh = load i64, ptr %p69, align 8
  %sh_uv = sub i64 %sh, 1

  %t1 = add i64 %tid, 1
  %ys0 = mul i64 %tid, %ph
  %ys = sdiv i64 %ys0, %nt
  %ye0 = mul i64 %t1, %ph
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_ff_stn_warp_strip(ptr %py, ptr %wy, ptr %fu, ptr %fv, i64 %pw, i64 %ph, i64 %fw, i64 %fh, i64 %sh, i64 0, i64 %ys, i64 %ye)

  %uys0 = mul i64 %tid, %uh
  %uys = sdiv i64 %uys0, %nt
  %uye0 = mul i64 %t1, %uh
  %uye = sdiv i64 %uye0, %nt
  call void @aaa_ff_stn_warp_strip(ptr %pu, ptr %wu, ptr %fu, ptr %fv, i64 %uw, i64 %uh, i64 %fw, i64 %fh, i64 %sh_uv, i64 1, i64 %uys, i64 %uye)
  call void @aaa_ff_stn_warp_strip(ptr %pv, ptr %wv, ptr %fu, ptr %fv, i64 %uw, i64 %uh, i64 %fw, i64 %fh, i64 %sh_uv, i64 1, i64 %uys, i64 %uye)
  ret void
}

define internal void @w_ff_res_in(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8

  %t1 = add i64 %tid, 1
  %ys0 = mul i64 %tid, %ph
  %ys = sdiv i64 %ys0, %nt
  %ye0 = mul i64 %t1, %ph
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_ff_residual_in_strip(ptr %sy, ptr %sy, ptr %zy, i64 %pw, i64 %ph, i64 0, i64 %ys, i64 %ye)

  %uys0 = mul i64 %tid, %uh
  %uys = sdiv i64 %uys0, %nt
  %uye0 = mul i64 %t1, %uh
  %uye = sdiv i64 %uye0, %nt
  call void @aaa_ff_residual_in_strip(ptr %su, ptr %su, ptr %zu, i64 %uw, i64 %uh, i64 0, i64 %uys, i64 %uye)
  call void @aaa_ff_residual_in_strip(ptr %sv, ptr %sv, ptr %zv, i64 %uw, i64 %uh, i64 0, i64 %uys, i64 %uye)
  ret void
}

define internal void @w_ff_warp_in(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p63 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 63
  %p64 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 64
  %p73 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %wy = load ptr, ptr %p21, align 8
  %wu = load ptr, ptr %p63, align 8
  %wv = load ptr, ptr %p64, align 8
  %zpy = load ptr, ptr %p73, align 8
  %zpu = load ptr, ptr %p74, align 8
  %zpv = load ptr, ptr %p75, align 8

  %t1 = add i64 %tid, 1
  %ys0 = mul i64 %tid, %ph
  %ys = sdiv i64 %ys0, %nt
  %ye0 = mul i64 %t1, %ph
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_ff_residual_in_strip(ptr %wy, ptr %wy, ptr %zpy, i64 %pw, i64 %ph, i64 0, i64 %ys, i64 %ye)

  %uys0 = mul i64 %tid, %uh
  %uys = sdiv i64 %uys0, %nt
  %uye0 = mul i64 %t1, %uh
  %uye = sdiv i64 %uye0, %nt
  call void @aaa_ff_residual_in_strip(ptr %wu, ptr %wu, ptr %zpu, i64 %uw, i64 %uh, i64 0, i64 %uys, i64 %uye)
  call void @aaa_ff_residual_in_strip(ptr %wv, ptr %wv, ptr %zpv, i64 %uw, i64 %uh, i64 0, i64 %uys, i64 %uye)
  ret void
}

; Parallel STN Stage B row-strip solver (splits fh across threads)
define internal void @w_ff_stn_stage_b(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p68 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 68
  %p76 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 76
  %p77_5 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 5
  %pw  = load i64, ptr %p2, align 8
  %ph  = load i64, ptr %p3, align 8
  %sy  = load ptr, ptr %p12, align 8
  %fh  = load i64, ptr %p68, align 8
  %psy = load ptr, ptr %p76, align 8
  %lam = load i64, ptr %p77_5, align 8
  %fu  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51, i64 0
  %fv  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 70, i64 0
  %t1  = add i64 %tid, 1
  %gs0 = mul i64 %tid, %fh
  %gs  = sdiv i64 %gs0, %nt
  %ge0 = mul i64 %t1, %fh
  %ge  = sdiv i64 %ge0, %nt
  %has = icmp slt i64 %gs, %ge
  br i1 %has, label %run, label %done
run:
  call void @aaa_ff_stn_stage_b_strip(ptr %sy, ptr %psy, ptr %fu, ptr %fv, i64 %pw, i64 %ph, i64 %gs, i64 %ge, i64 %lam)
  br label %done
done:
  ret void
}

define internal void @w_ff_save_zprev(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p73 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %zpy = load ptr, ptr %p73, align 8
  %zpu = load ptr, ptr %p74, align 8
  %zpv = load ptr, ptr %p75, align 8

  %t1 = add i64 %tid, 1
  %ys0 = mul i64 %tid, %ph
  %ys  = sdiv i64 %ys0, %nt
  %ye0 = mul i64 %t1, %ph
  %ye  = sdiv i64 %ye0, %nt
  %yn  = sub i64 %ye, %ys
  %yoff = mul i64 %ys, %pw
  %ycnt = mul i64 %yn, %pw
  %ybytes = shl i64 %ycnt, 1
  %syp = getelementptr inbounds i16, ptr %zy, i64 %yoff
  %dyp = getelementptr inbounds i16, ptr %zpy, i64 %yoff
  call ptr @memcpy(ptr %dyp, ptr %syp, i64 %ybytes)

  %uys0 = mul i64 %tid, %uh
  %uys  = sdiv i64 %uys0, %nt
  %uye0 = mul i64 %t1, %uh
  %uye  = sdiv i64 %uye0, %nt
  %uyn  = sub i64 %uye, %uys
  %uoff = mul i64 %uys, %uw
  %ucnt = mul i64 %uyn, %uw
  %ubytes = shl i64 %ucnt, 1
  %sup = getelementptr inbounds i16, ptr %zu, i64 %uoff
  %dup = getelementptr inbounds i16, ptr %zpu, i64 %uoff
  call ptr @memcpy(ptr %dup, ptr %sup, i64 %ubytes)
  %svp = getelementptr inbounds i16, ptr %zv, i64 %uoff
  %dvp = getelementptr inbounds i16, ptr %zpv, i64 %uoff
  call ptr @memcpy(ptr %dvp, ptr %svp, i64 %ubytes)
  ret void
}

; Parallel copy z_prev -> z_cur (for lazy bit-exact D_phi synthesis ONLY when STN fires on encoder!)
define internal void @w_ff_load_zprev(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p73 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %zpy = load ptr, ptr %p73, align 8
  %zpu = load ptr, ptr %p74, align 8
  %zpv = load ptr, ptr %p75, align 8

  %t1 = add i64 %tid, 1
  %ys0 = mul i64 %tid, %ph
  %ys  = sdiv i64 %ys0, %nt
  %ye0 = mul i64 %t1, %ph
  %ye  = sdiv i64 %ye0, %nt
  %yn  = sub i64 %ye, %ys
  %yoff = mul i64 %ys, %pw
  %ycnt = mul i64 %yn, %pw
  %ybytes = shl i64 %ycnt, 1
  %syp = getelementptr inbounds i16, ptr %zpy, i64 %yoff
  %dyp = getelementptr inbounds i16, ptr %zy, i64 %yoff
  call ptr @memcpy(ptr %dyp, ptr %syp, i64 %ybytes)

  %uys0 = mul i64 %tid, %uh
  %uys  = sdiv i64 %uys0, %nt
  %uye0 = mul i64 %t1, %uh
  %uye  = sdiv i64 %uye0, %nt
  %uyn  = sub i64 %uye, %uys
  %uoff = mul i64 %uys, %uw
  %ucnt = mul i64 %uyn, %uw
  %ubytes = shl i64 %ucnt, 1
  %sup = getelementptr inbounds i16, ptr %zpu, i64 %uoff
  %dup = getelementptr inbounds i16, ptr %zu, i64 %uoff
  call ptr @memcpy(ptr %dup, ptr %sup, i64 %ubytes)
  %svp = getelementptr inbounds i16, ptr %zpv, i64 %uoff
  %dvp = getelementptr inbounds i16, ptr %zv, i64 %uoff
  call ptr @memcpy(ptr %dvp, ptr %svp, i64 %ubytes)
  ret void
}

define internal void @w_ff_rec_out(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %ry = load ptr, ptr %p15, align 8
  %ru = load ptr, ptr %p16, align 8
  %rv = load ptr, ptr %p17, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8

  %t1 = add i64 %tid, 1
  %ys0 = mul i64 %tid, %ph
  %ys = sdiv i64 %ys0, %nt
  %ye0 = mul i64 %t1, %ph
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_ff_recon_out_strip(ptr %zy, ptr %ry, ptr %ry, i64 %pw, i64 %ph, i64 0, i64 %ys, i64 %ye)

  %uys0 = mul i64 %tid, %uh
  %uys = sdiv i64 %uys0, %nt
  %uye0 = mul i64 %t1, %uh
  %uye = sdiv i64 %uye0, %nt
  call void @aaa_ff_recon_out_strip(ptr %zu, ptr %ru, ptr %ru, i64 %uw, i64 %uh, i64 0, i64 %uys, i64 %uye)
  call void @aaa_ff_recon_out_strip(ptr %zv, ptr %rv, ptr %rv, i64 %uw, i64 %uh, i64 0, i64 %uys, i64 %uye)
  ret void
}

define internal void @w_ff_fwd_h(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p58 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 58
  %p59 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 59
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %z  = load ptr, ptr %p54, align 8
  %st = load i64, ptr %p55, align 8
  %cw = load i64, ptr %p56, align 8
  %ch = load i64, ptr %p57, align 8
  %p0 = load i64, ptr %p58, align 8
  %p1 = load i64, ptr %p59, align 8
  %u0 = load i64, ptr %p60, align 8
  %u1 = load i64, ptr %p61, align 8
  %ys0 = mul i64 %tid, %ch
  %ys = sdiv i64 %ys0, %nt
  %t1 = add i64 %tid, 1
  %ye0 = mul i64 %t1, %ch
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_ff_fwd_h_strip(ptr %z, i64 %st, i64 %cw, i64 %ys, i64 %ye, i64 %p0, i64 %p1, i64 %u0, i64 %u1)
  ret void
}

define internal void @w_ff_fwd_v(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p58 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 58
  %p59 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 59
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %z  = load ptr, ptr %p54, align 8
  %st = load i64, ptr %p55, align 8
  %cw = load i64, ptr %p56, align 8
  %ch = load i64, ptr %p57, align 8
  %p0 = load i64, ptr %p58, align 8
  %p1 = load i64, ptr %p59, align 8
  %u0 = load i64, ptr %p60, align 8
  %u1 = load i64, ptr %p61, align 8
  ; Align column strip boundaries to 8 for full SIMD8 column processing!
  %c8 = lshr i64 %cw, 3
  %xs0 = mul i64 %tid, %c8
  %xs1 = sdiv i64 %xs0, %nt
  %xs = shl i64 %xs1, 3
  %t1 = add i64 %tid, 1
  %xe0 = mul i64 %t1, %c8
  %xe1 = sdiv i64 %xe0, %nt
  %xe_r = shl i64 %xe1, 3
  %is_last = icmp eq i64 %t1, %nt
  %xe = select i1 %is_last, i64 %cw, i64 %xe_r
  call void @aaa_ff_fwd_v_strip(ptr %z, i64 %st, i64 %ch, i64 %xs, i64 %xe, i64 %p0, i64 %p1, i64 %u0, i64 %u1)
  ret void
}

define internal void @w_ff_inv_v(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p58 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 58
  %p59 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 59
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %z  = load ptr, ptr %p54, align 8
  %st = load i64, ptr %p55, align 8
  %cw = load i64, ptr %p56, align 8
  %ch = load i64, ptr %p57, align 8
  %p0 = load i64, ptr %p58, align 8
  %p1 = load i64, ptr %p59, align 8
  %u0 = load i64, ptr %p60, align 8
  %u1 = load i64, ptr %p61, align 8
  %c8 = lshr i64 %cw, 3
  %xs0 = mul i64 %tid, %c8
  %xs1 = sdiv i64 %xs0, %nt
  %xs = shl i64 %xs1, 3
  %t1 = add i64 %tid, 1
  %xe0 = mul i64 %t1, %c8
  %xe1 = sdiv i64 %xe0, %nt
  %xe_r = shl i64 %xe1, 3
  %is_last = icmp eq i64 %t1, %nt
  %xe = select i1 %is_last, i64 %cw, i64 %xe_r
  call void @aaa_ff_inv_v_strip(ptr %z, i64 %st, i64 %ch, i64 %xs, i64 %xe, i64 %p0, i64 %p1, i64 %u0, i64 %u1)
  ret void
}

define internal void @w_ff_inv_h(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p58 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 58
  %p59 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 59
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %z  = load ptr, ptr %p54, align 8
  %st = load i64, ptr %p55, align 8
  %cw = load i64, ptr %p56, align 8
  %ch = load i64, ptr %p57, align 8
  %p0 = load i64, ptr %p58, align 8
  %p1 = load i64, ptr %p59, align 8
  %u0 = load i64, ptr %p60, align 8
  %u1 = load i64, ptr %p61, align 8
  %ys0 = mul i64 %tid, %ch
  %ys = sdiv i64 %ys0, %nt
  %t1 = add i64 %tid, 1
  %ye0 = mul i64 %t1, %ch
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_ff_inv_h_strip(ptr %z, i64 %st, i64 %cw, i64 %ys, i64 %ye, i64 %p0, i64 %p1, i64 %u0, i64 %u1)
  ret void
}

define internal void @w_ff_fwd_v_p1(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p58 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 58
  %p59 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 59
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  %z   = load ptr, ptr %p54, align 8
  %tmp = load ptr, ptr %p62, align 8
  %st  = load i64, ptr %p55, align 8
  %cw  = load i64, ptr %p56, align 8
  %ch  = load i64, ptr %p57, align 8
  %p0  = load i64, ptr %p58, align 8
  %p1  = load i64, ptr %p59, align 8
  %cc  = load i64, ptr %p60, align 8
  %m   = lshr i64 %ch, 1
  %is0 = mul i64 %tid, %m
  %is  = sdiv i64 %is0, %nt
  %t1  = add i64 %tid, 1
  %ie0 = mul i64 %t1, %m
  %ie  = sdiv i64 %ie0, %nt
  call void @aaa_ff_fwd_v_p1(ptr %z, ptr %tmp, i64 %st, i64 %cw, i64 %ch, i64 %is, i64 %ie, i64 %p0, i64 %p1, i64 %cc)
  ret void
}

define internal void @w_ff_fwd_v_p2(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  %z   = load ptr, ptr %p54, align 8
  %tmp = load ptr, ptr %p62, align 8
  %st  = load i64, ptr %p55, align 8
  %cw  = load i64, ptr %p56, align 8
  %ch  = load i64, ptr %p57, align 8
  %uu  = load i64, ptr %p61, align 8
  %m   = lshr i64 %ch, 1
  %is0 = mul i64 %tid, %m
  %is  = sdiv i64 %is0, %nt
  %t1  = add i64 %tid, 1
  %ie0 = mul i64 %t1, %m
  %ie  = sdiv i64 %ie0, %nt
  call void @aaa_ff_fwd_v_p2(ptr %z, ptr %tmp, i64 %st, i64 %cw, i64 %ch, i64 %is, i64 %ie, i64 %uu)
  ret void
}

define internal void @w_ff_inv_v_p1(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  %z   = load ptr, ptr %p54, align 8
  %tmp = load ptr, ptr %p62, align 8
  %st  = load i64, ptr %p55, align 8
  %cw  = load i64, ptr %p56, align 8
  %ch  = load i64, ptr %p57, align 8
  %uu  = load i64, ptr %p61, align 8
  %m   = lshr i64 %ch, 1
  %is0 = mul i64 %tid, %m
  %is  = sdiv i64 %is0, %nt
  %t1  = add i64 %tid, 1
  %ie0 = mul i64 %t1, %m
  %ie  = sdiv i64 %ie0, %nt
  call void @aaa_ff_inv_v_p1(ptr %z, ptr %tmp, i64 %st, i64 %cw, i64 %ch, i64 %is, i64 %ie, i64 %uu)
  ret void
}

define internal void @w_ff_inv_v_p2(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p58 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 58
  %p59 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 59
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  %z   = load ptr, ptr %p54, align 8
  %tmp = load ptr, ptr %p62, align 8
  %st  = load i64, ptr %p55, align 8
  %cw  = load i64, ptr %p56, align 8
  %ch  = load i64, ptr %p57, align 8
  %p0  = load i64, ptr %p58, align 8
  %p1  = load i64, ptr %p59, align 8
  %cc  = load i64, ptr %p60, align 8
  %m   = lshr i64 %ch, 1
  %is0 = mul i64 %tid, %m
  %is  = sdiv i64 %is0, %nt
  %t1  = add i64 %tid, 1
  %ie0 = mul i64 %t1, %m
  %ie  = sdiv i64 %ie0, %nt
  call void @aaa_ff_inv_v_p2(ptr %z, ptr %tmp, i64 %st, i64 %cw, i64 %ch, i64 %is, i64 %ie, i64 %p0, i64 %p1, i64 %cc)
  ret void
}

; Dispatch full-frame multi-level lifting FORWARD for a single plane (row-streaming Level 0 + L2-hot L1..4)
define internal void @ff_plane_fwd(ptr %ctx, ptr %z_slot, ptr %tmp_slot, i64 %pw, i64 %ph, i64 %num_lvls) {
entry:
  %p10 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11
  %nt = load i64, ptr %p10, align 8
  %tp = load ptr, ptr %p11, align 8
  %w_arr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p58 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 58
  %p59 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 59
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  store i64 %pw, ptr %p55, align 8
  br label %loop

loop:
  %l = phi i64 [ 0, %entry ], [ %l_next, %lvl_done ]
  %cw = phi i64 [ %pw, %entry ], [ %hw, %lvl_done ]
  %ch = phi i64 [ %ph, %entry ], [ %hh, %lvl_done ]
  %more = icmp slt i64 %l, %num_lvls
  br i1 %more, label %body, label %done

body:
  %z = load ptr, ptr %z_slot, align 8
  %tmp = load ptr, ptr %tmp_slot, align 8
  store ptr %z, ptr %p54, align 8
  store ptr %tmp, ptr %p62, align 8

  %wb = mul i64 %l, 8
  %i1 = add i64 %wb, 1
  %i2 = add i64 %wb, 2
  %i3 = add i64 %wb, 3
  %i4 = add i64 %wb, 4
  %i5 = add i64 %wb, 5
  %i6 = add i64 %wb, 6
  %i7 = add i64 %wb, 7
  %wp0 = getelementptr inbounds i16, ptr %w_arr, i64 %wb
  %wp1 = getelementptr inbounds i16, ptr %w_arr, i64 %i1
  %wp2 = getelementptr inbounds i16, ptr %w_arr, i64 %i2
  %wp3 = getelementptr inbounds i16, ptr %w_arr, i64 %i3
  %wp4 = getelementptr inbounds i16, ptr %w_arr, i64 %i4
  %wp5 = getelementptr inbounds i16, ptr %w_arr, i64 %i5
  %wp6 = getelementptr inbounds i16, ptr %w_arr, i64 %i6
  %wp7 = getelementptr inbounds i16, ptr %w_arr, i64 %i7
  %p0h16 = load i16, ptr %wp0, align 2
  %p1h16 = load i16, ptr %wp1, align 2
  %u0h16 = load i16, ptr %wp2, align 2
  %u1h16 = load i16, ptr %wp3, align 2
  %p0v16 = load i16, ptr %wp4, align 2
  %p1v16 = load i16, ptr %wp5, align 2
  %u0v16 = load i16, ptr %wp6, align 2
  %u1v16 = load i16, ptr %wp7, align 2
  %p0h = sext i16 %p0h16 to i64
  %p1h = sext i16 %p1h16 to i64
  %u0h = sext i16 %u0h16 to i64
  %u1h = sext i16 %u1h16 to i64
  %p0v = sext i16 %p0v16 to i64
  %p1v = sext i16 %p1v16 to i64
  %u0v = sext i16 %u0v16 to i64
  %u1v = sext i16 %u1v16 to i64

  %is_l0 = icmp eq i64 %l, 0
  br i1 %is_l0, label %do_l0_stream, label %chk_par

do_l0_stream:
  store i64 %cw, ptr %p56, align 8
  store i64 %ch, ptr %p57, align 8
  store i64 %p0h, ptr %p58, align 8
  store i64 %p1h, ptr %p59, align 8
  store i64 %u0h, ptr %p60, align 8
  store i64 %u1h, ptr %p61, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_fwd_h, ptr %ctx)
  store i64 %p0v, ptr %p58, align 8
  store i64 %p1v, ptr %p59, align 8
  store i64 %u0v, ptr %p60, align 8
  store i64 %u1v, ptr %p61, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_fwd_v_p1, ptr %ctx)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_fwd_v_p2, ptr %ctx)
  ; Zero-copy pointer swap z <-> tmp!
  store ptr %tmp, ptr %z_slot, align 8
  store ptr %z, ptr %tmp_slot, align 8
  br label %lvl_done

chk_par:
  %big_w = icmp sge i64 %cw, 512
  %big_h = icmp sge i64 %ch, 256
  %gt1 = icmp sgt i64 %nt, 1
  %use_par1 = and i1 %big_w, %big_h
  %use_par = and i1 %use_par1, %gt1
  br i1 %use_par, label %do_par, label %do_seq

do_par:
  store i64 %cw, ptr %p56, align 8
  store i64 %ch, ptr %p57, align 8
  store i64 %p0h, ptr %p58, align 8
  store i64 %p1h, ptr %p59, align 8
  store i64 %u0h, ptr %p60, align 8
  store i64 %u1h, ptr %p61, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_fwd_h, ptr %ctx)
  store i64 %p0v, ptr %p58, align 8
  store i64 %p1v, ptr %p59, align 8
  store i64 %u0v, ptr %p60, align 8
  store i64 %u1v, ptr %p61, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_fwd_v, ptr %ctx)
  br label %lvl_done

do_seq:
  call void @aaa_ff_fwd_h_strip(ptr %z, i64 %pw, i64 %cw, i64 0, i64 %ch, i64 %p0h, i64 %p1h, i64 %u0h, i64 %u1h)
  call void @aaa_ff_fwd_v_strip(ptr %z, i64 %pw, i64 %ch, i64 0, i64 %cw, i64 %p0v, i64 %p1v, i64 %u0v, i64 %u1v)
  br label %lvl_done

lvl_done:
  %hw = lshr i64 %cw, 1
  %hh = lshr i64 %ch, 1
  %l_next = add i64 %l, 1
  br label %loop

done:
  ret void
}

; Dispatch full-frame multi-level lifting INVERSE for a single plane (row-streaming Level 0!)
define internal void @ff_plane_inv(ptr %ctx, ptr %z_slot, ptr %tmp_slot, i64 %pw, i64 %ph, i64 %num_lvls) {
entry:
  %p10 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11
  %nt = load i64, ptr %p10, align 8
  %tp = load ptr, ptr %p11, align 8
  %w_arr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p58 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 58
  %p59 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 59
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  store i64 %pw, ptr %p55, align 8
  %l0 = sub i64 %num_lvls, 1
  %cw0 = lshr i64 %pw, %l0
  %ch0 = lshr i64 %ph, %l0
  br label %loop

loop:
  %l = phi i64 [ %l0, %entry ], [ %l_next, %lvl_done ]
  %cw = phi i64 [ %cw0, %entry ], [ %nw, %lvl_done ]
  %ch = phi i64 [ %ch0, %entry ], [ %nh, %lvl_done ]
  %more = icmp sge i64 %l, 0
  br i1 %more, label %body, label %done

body:
  %z = load ptr, ptr %z_slot, align 8
  %tmp = load ptr, ptr %tmp_slot, align 8
  store ptr %z, ptr %p54, align 8
  store ptr %tmp, ptr %p62, align 8

  %wb = mul i64 %l, 8
  %i1 = add i64 %wb, 1
  %i2 = add i64 %wb, 2
  %i3 = add i64 %wb, 3
  %i4 = add i64 %wb, 4
  %i5 = add i64 %wb, 5
  %i6 = add i64 %wb, 6
  %i7 = add i64 %wb, 7
  %wp0 = getelementptr inbounds i16, ptr %w_arr, i64 %wb
  %wp1 = getelementptr inbounds i16, ptr %w_arr, i64 %i1
  %wp2 = getelementptr inbounds i16, ptr %w_arr, i64 %i2
  %wp3 = getelementptr inbounds i16, ptr %w_arr, i64 %i3
  %wp4 = getelementptr inbounds i16, ptr %w_arr, i64 %i4
  %wp5 = getelementptr inbounds i16, ptr %w_arr, i64 %i5
  %wp6 = getelementptr inbounds i16, ptr %w_arr, i64 %i6
  %wp7 = getelementptr inbounds i16, ptr %w_arr, i64 %i7
  %p0h16 = load i16, ptr %wp0, align 2
  %p1h16 = load i16, ptr %wp1, align 2
  %u0h16 = load i16, ptr %wp2, align 2
  %u1h16 = load i16, ptr %wp3, align 2
  %p0v16 = load i16, ptr %wp4, align 2
  %p1v16 = load i16, ptr %wp5, align 2
  %u0v16 = load i16, ptr %wp6, align 2
  %u1v16 = load i16, ptr %wp7, align 2
  %p0h = sext i16 %p0h16 to i64
  %p1h = sext i16 %p1h16 to i64
  %u0h = sext i16 %u0h16 to i64
  %u1h = sext i16 %u1h16 to i64
  %p0v = sext i16 %p0v16 to i64
  %p1v = sext i16 %p1v16 to i64
  %u0v = sext i16 %u0v16 to i64
  %u1v = sext i16 %u1v16 to i64

  %is_l0 = icmp eq i64 %l, 0
  br i1 %is_l0, label %do_l0_stream, label %chk_par

do_l0_stream:
  store i64 %cw, ptr %p56, align 8
  store i64 %ch, ptr %p57, align 8
  store i64 %p0v, ptr %p58, align 8
  store i64 %p1v, ptr %p59, align 8
  store i64 %u0v, ptr %p60, align 8
  store i64 %u1v, ptr %p61, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_inv_v_p1, ptr %ctx)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_inv_v_p2, ptr %ctx)
  ; Zero-copy pointer swap z <-> tmp, then run inv_h on new z (= old tmp)!
  store ptr %tmp, ptr %z_slot, align 8
  store ptr %z, ptr %tmp_slot, align 8
  store ptr %tmp, ptr %p54, align 8
  store i64 %p0h, ptr %p58, align 8
  store i64 %p1h, ptr %p59, align 8
  store i64 %u0h, ptr %p60, align 8
  store i64 %u1h, ptr %p61, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_inv_h, ptr %ctx)
  br label %lvl_done

chk_par:
  %big_w = icmp sge i64 %cw, 512
  %big_h = icmp sge i64 %ch, 256
  %gt1 = icmp sgt i64 %nt, 1
  %use_par1 = and i1 %big_w, %big_h
  %use_par = and i1 %use_par1, %gt1
  br i1 %use_par, label %do_par, label %do_seq

do_par:
  store i64 %cw, ptr %p56, align 8
  store i64 %ch, ptr %p57, align 8
  store i64 %p0v, ptr %p58, align 8
  store i64 %p1v, ptr %p59, align 8
  store i64 %u0v, ptr %p60, align 8
  store i64 %u1v, ptr %p61, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_inv_v, ptr %ctx)
  store i64 %p0h, ptr %p58, align 8
  store i64 %p1h, ptr %p59, align 8
  store i64 %u0h, ptr %p60, align 8
  store i64 %u1h, ptr %p61, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_inv_h, ptr %ctx)
  br label %lvl_done

do_seq:
  call void @aaa_ff_inv_v_strip(ptr %z, i64 %pw, i64 %ch, i64 0, i64 %cw, i64 %p0v, i64 %p1v, i64 %u0v, i64 %u1v)
  call void @aaa_ff_inv_h_strip(ptr %z, i64 %pw, i64 %cw, i64 0, i64 %ch, i64 %p0h, i64 %p1h, i64 %u0h, i64 %u1h)
  br label %lvl_done

lvl_done:
  %nw = shl i64 %cw, 1
  %nh = shl i64 %ch, 1
  %l_next = sub i64 %l, 1
  br label %loop

done:
  ret void
}

; Unified Joint A/V Core Audio Encoder (called inside Group 3 Range Coder right after LL_Y!)
define internal i32 @av_enc_audio_core(ptr %rc, ptr %ctx, i32 %is_intra) {
entry:
  %p8  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 8
  %p80 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 80
  %p81 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 81
  %ch  = load i64, ptr %p8, align 8
  %af  = load i64, ptr %p80, align 8
  %aqa = load i64, ptr %p81, align 8
  %has_af = icmp sgt i64 %af, 0
  %has_ch = icmp sgt i64 %ch, 0
  %do_a   = and i1 %has_af, %has_ch
  br i1 %do_a, label %run_aud, label %no_aud

no_aud:
  ret i32 0

run_aud:
  %p45 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46
  %p78 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 78
  %p79 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 79
  %ain     = load ptr, ptr %p45, align 8
  %ares    = load ptr, ptr %p46, align 8
  %za_cur  = load ptr, ptr %p78, align 8
  %za_prev = load ptr, ptr %p79, align 8
  %au_w  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  %ctx_v = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 0
  %ctx_a = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 0
  %intra_b = icmp ne i32 %is_intra, 0
  %intra64 = zext i32 %is_intra to i64
  %a_slot  = alloca i64, align 8

  call void @aaa_av_audio_fwd_full(ptr %ain, ptr %za_cur, ptr %au_w, i64 %af, i64 %ch)

  %nf_c = icmp sgt i64 %af, 4096
  %nf   = select i1 %nf_c, i64 4096, i64 %af
  %np0  = add i64 %nf, 63
  %np1  = udiv i64 %np0, 64
  %np   = mul i64 %np1, 64
  %m6   = udiv i64 %np, 64
  br label %ch_loop

ch_loop:
  %c = phi i64 [ 0, %run_aud ], [ %c_next, %ch_done ]
  %cmore = icmp slt i64 %c, %ch
  br i1 %cmore, label %b_init, label %fin_aud

b_init:
  br label %b_loop

b_loop:
  %b = phi i64 [ 0, %b_init ], [ %b_next, %b_done ]
  %is0 = icmp eq i64 %b, 0
  %bm1 = sub i64 %b, 1
  %sh  = select i1 %is0, i64 0, i64 %bm1
  %blen = shl i64 %m6, %sh
  %boff = select i1 %is0, i64 0, i64 %blen
  %qsb = call i64 @aaa_av_audio_band_qstep(i64 %aqa, i64 %b)
  %gb64 = call i64 @aaa_av_audio_band_quant(ptr %za_cur, ptr %za_prev, ptr %ares, ptr %au_w, ptr %ctx_v, i64 %c, i64 %b, i64 %boff, i64 %blen, i64 %qsb, i64 %intra64, ptr %a_slot)
  br i1 %intra_b, label %b_code, label %b_alpha

b_alpha:
  %al64 = load i64, ptr %a_slot, align 8
  %al32 = trunc i64 %al64 to i32
  call void @rc_enc_a_alpha(ptr %rc, i32 %al32)
  br label %b_code

b_code:
  %gb32 = trunc i64 %gb64 to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %ares, i64 %blen, i32 %gb32, i32 1)
  br label %b_done

b_done:
  %b_next = add i64 %b, 1
  %bmore  = icmp slt i64 %b_next, 7
  br i1 %bmore, label %b_loop, label %ch_done

ch_done:
  %c_next = add i64 %c, 1
  br label %ch_loop

fin_aud:
  call void @aaa_av_audio_finalize_ctx_lms(ptr %za_cur, ptr %za_prev, ptr %au_w, ptr %ctx_v, ptr %ctx_a, i64 %af, i64 %ch)
  ret i32 1
}

; Unified Joint A/V Core Audio Decoder (bit-exact mirror inside Group 3 Range Coder!)
define internal void @av_dec_audio_core(ptr %rc, ptr %ctx, i32 %is_intra) {
entry:
  %p8  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 8
  %p80 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 80
  %p81 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 81
  %ch  = load i64, ptr %p8, align 8
  %af  = load i64, ptr %p80, align 8
  %aqa = load i64, ptr %p81, align 8
  %has_af = icmp sgt i64 %af, 0
  %has_ch = icmp sgt i64 %ch, 0
  %do_a   = and i1 %has_af, %has_ch
  br i1 %do_a, label %run_aud, label %no_aud

no_aud:
  ret void

run_aud:
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46
  %p47 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47
  %p78 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 78
  %p79 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 79
  %ares    = load ptr, ptr %p46, align 8
  %arec    = load ptr, ptr %p47, align 8
  %za_cur  = load ptr, ptr %p78, align 8
  %za_prev = load ptr, ptr %p79, align 8
  %au_w  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  %ctx_v = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 0
  %ctx_a = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 0
  %intra_b = icmp ne i32 %is_intra, 0

  %nf_c = icmp sgt i64 %af, 4096
  %nf   = select i1 %nf_c, i64 4096, i64 %af
  %np0  = add i64 %nf, 63
  %np1  = udiv i64 %np0, 64
  %np   = mul i64 %np1, 64
  %m6   = udiv i64 %np, 64
  br label %ch_loop

ch_loop:
  %c = phi i64 [ 0, %run_aud ], [ %c_next, %ch_done ]
  %cmore = icmp slt i64 %c, %ch
  br i1 %cmore, label %b_init, label %fin_aud

b_init:
  br label %b_loop

b_loop:
  %b = phi i64 [ 0, %b_init ], [ %b_next, %b_done ]
  %is0 = icmp eq i64 %b, 0
  %bm1 = sub i64 %b, 1
  %sh  = select i1 %is0, i64 0, i64 %bm1
  %blen = shl i64 %m6, %sh
  %boff = select i1 %is0, i64 0, i64 %blen
  %qsb = call i64 @aaa_av_audio_band_qstep(i64 %aqa, i64 %b)
  br i1 %intra_b, label %b_a0, label %b_ad

b_ad:
  %al32 = call i32 @rc_dec_a_alpha(ptr %rc)
  %al64 = zext i32 %al32 to i64
  br label %b_go

b_a0:
  br label %b_go

b_go:
  %alpha_a = phi i64 [ 0, %b_a0 ], [ %al64, %b_ad ]
  %gb32 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %ares, i64 %blen, i32 1)
  %gb64 = zext i32 %gb32 to i64
  call void @aaa_av_audio_band_dequant(ptr %ares, ptr %za_prev, ptr %za_cur, ptr %au_w, ptr %ctx_v, i64 %c, i64 %b, i64 %boff, i64 %blen, i64 %qsb, i64 %alpha_a, i64 %gb64)
  br label %b_done

b_done:
  %b_next = add i64 %b, 1
  %bmore  = icmp slt i64 %b_next, 7
  br i1 %bmore, label %b_loop, label %ch_done

ch_done:
  %c_next = add i64 %c, 1
  br label %ch_loop

fin_aud:
  call void @aaa_av_audio_finalize_ctx_lms(ptr %za_cur, ptr %za_prev, ptr %au_w, ptr %ctx_v, ptr %ctx_a, i64 %af, i64 %ch)
  call void @aaa_av_audio_inv_full(ptr %za_cur, ptr %arec, ptr %au_w, i64 %af, i64 %ch)
  ret void
}

; 6-way subband-parallel Joint A/V Range encode worker (1-phase w/ av_core_ready & g3_done sync)
define internal void @w_ff_enc_groups(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %p30 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 30
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %p65 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 65
  %p66 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 66
  %p73 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %zpy = load ptr, ptr %p73, align 8
  %zpu = load ptr, ptr %p74, align 8
  %zpv = load ptr, ptr %p75, align 8
  %qy = load ptr, ptr %p25, align 8
  %qu = load ptr, ptr %p26, align 8
  %qv = load ptr, ptr %p27, align 8
  %gcap = load i64, ptr %p30, align 8
  %ft = load i64, ptr %p31, align 8
  %qp_y = load i64, ptr %p32, align 8
  %qp_uv = load i64, ptr %p33, align 8
  %ly = load i64, ptr %p65, align 8
  %luv = load i64, ptr %p66, align 8
  %is_i = icmp eq i64 %ft, 0
  %is_i32 = zext i1 %is_i to i32
  %is_i64 = zext i1 %is_i to i64
  %def_a = select i1 %is_i, i64 0, i64 16

  %y_area_q0 = mul i64 %pw, %ph
  %y_area_q = lshr i64 %y_area_q0, 2
  %y_a2 = shl i64 %y_area_q, 1
  %y_a3 = add i64 %y_a2, %y_area_q
  %qy_lh1 = getelementptr inbounds i16, ptr %qy, i64 %y_area_q
  %qy_hh1 = getelementptr inbounds i16, ptr %qy, i64 %y_a2
  %qy_rest = getelementptr inbounds i16, ptr %qy, i64 %y_a3
  %hb_w = lshr i64 %pw, 1
  %hb_h = lshr i64 %ph, 1
  %hb1_w = lshr i64 %pw, 2
  %hb1_h = lshr i64 %ph, 2
  %hb2_w = lshr i64 %pw, 3
  %hb2_h = lshr i64 %ph, 3
  %lsh_1 = sub i64 %ly, 2
  %lsh_0 = sub i64 %ly, 1
  %y_area_q1 = lshr i64 %y_area_q, 2
  %rc = alloca %RangeEnc, align 8
  %p_avrd = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 13
  %p_g3d  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 14
  %p_slot = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 15
  %au_w_e  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  %ctx_v_e = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 0
  %ctx_a_e = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 0
  %p80_e   = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 80
  %af_e    = load i64, ptr %p80_e, align 8
  %has_aud_e = icmp sgt i64 %af_e, 0
  %llw_y_e = lshr i64 %pw, %ly
  %llh_y_e = lshr i64 %ph, %ly
  %llw_u_e = lshr i64 %uw, %luv
  %llh_u_e = lshr i64 %uh, %luv
  br label %gloop

gloop:
  %slot = atomicrmw add ptr %p_slot, i64 1 monotonic, align 8
  %ok = icmp slt i64 %slot, 6
  br i1 %ok, label %g_body, label %done

g_body:
  %ord_p = getelementptr inbounds [6 x i64], ptr @.grp_order, i64 0, i64 %slot
  %g = load i64, ptr %ord_p, align 8
  %gbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 28, i64 %g
  %gbuf = load ptr, ptr %gbp, align 8
  %need_g3 = icmp slt i64 %g, 3
  br i1 %need_g3, label %wait_g3, label %chk_wait_av
wait_g3:
  %g3v = load atomic i64, ptr %p_g3d acquire, align 8
  %g3ok = icmp ne i64 %g3v, 0
  br i1 %g3ok, label %g_dispatch, label %wait_g3
chk_wait_av:
  %gt3_e = icmp sgt i64 %g, 3
  %need_av = and i1 %gt3_e, %has_aud_e
  br i1 %need_av, label %wait_av, label %g_dispatch
wait_av:
  %avv = load atomic i64, ptr %p_avrd acquire, align 8
  %avok = icmp ne i64 %avv, 0
  br i1 %avok, label %g_dispatch, label %wait_av
g_dispatch:
  switch i64 %g, label %g_latch [
    i64 0, label %do_g0
    i64 1, label %do_g1
    i64 2, label %do_g2
    i64 3, label %do_g3
    i64 4, label %do_g4
    i64 5, label %do_g5
  ]

do_g0:
  %qs0_1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 1, i64 %ly, i64 0, i64 0, i64 0)
  %qs0_0 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 %ly, i64 0, i64 0, i64 0)
  %pk0_1 = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy, i64 %pw, i64 %hb1_w, i64 0, i64 %hb1_w, i64 %hb1_h, i64 %hb2_w, i64 0, i64 %lsh_1, i64 %qs0_1, i64 %is_i64)
  %a0_1  = lshr i64 %pk0_1, 8
  %g0_1  = and i64 %pk0_1, 255
  %n0_1a = icmp sgt i64 %g0_1, 0
  %n0_1b = icmp ne i64 %a0_1, %def_a
  %g0_1_need = or i1 %n0_1a, %n0_1b
  br i1 %g0_1_need, label %g0_both, label %g0_chk0
g0_both:
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  br i1 %is_i, label %g0_b_c1, label %g0_b_a1
g0_b_a1:
  %a0_1_32 = trunc i64 %a0_1 to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a0_1_32)
  br label %g0_b_c1
g0_b_c1:
  %g0_1_32 = trunc i64 %g0_1 to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy, i64 %y_area_q1, i32 %g0_1_32, i32 1)
  %pk0_0b = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy, i64 %pw, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 %hb1_w, i64 0, i64 %lsh_0, i64 %qs0_0, i64 %is_i64)
  %a0_0b  = lshr i64 %pk0_0b, 8
  %g0_0b  = and i64 %pk0_0b, 255
  br i1 %is_i, label %g0_b_c0, label %g0_b_a0
g0_b_a0:
  %a0_0b_32 = trunc i64 %a0_0b to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a0_0b_32)
  br label %g0_b_c0
g0_b_c0:
  %g0_0b_32 = trunc i64 %g0_0b to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy, i64 %y_area_q, i32 %g0_0b_32, i32 1)
  br label %g_fin
g0_chk0:
  %pk0_0 = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy, i64 %pw, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 %hb1_w, i64 0, i64 %lsh_0, i64 %qs0_0, i64 %is_i64)
  %a0_0  = lshr i64 %pk0_0, 8
  %g0_0  = and i64 %pk0_0, 255
  %n0_0a = icmp sgt i64 %g0_0, 0
  %n0_0b = icmp ne i64 %a0_0, %def_a
  %g0_0_need = or i1 %n0_0a, %n0_0b
  br i1 %g0_0_need, label %g0_only0, label %g_zero
g0_only0:
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  br i1 %is_i, label %g0_o_c1, label %g0_o_a1
g0_o_a1:
  call void @rc_enc_alpha(ptr %rc, i32 16)
  br label %g0_o_c1
g0_o_c1:
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy, i64 %y_area_q1, i32 0, i32 1)
  br i1 %is_i, label %g0_o_c0, label %g0_o_a0
g0_o_a0:
  %a0_0_32 = trunc i64 %a0_0 to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a0_0_32)
  br label %g0_o_c0
g0_o_c0:
  %g0_0_32 = trunc i64 %g0_0 to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy, i64 %y_area_q, i32 %g0_0_32, i32 1)
  br label %g_fin

do_g1:
  %qs1_1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 1, i64 %ly, i64 0, i64 0, i64 0)
  %qs1_0 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 %ly, i64 0, i64 0, i64 0)
  %pk1_1 = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy_lh1, i64 %pw, i64 0, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 0, i64 %hb2_h, i64 %lsh_1, i64 %qs1_1, i64 %is_i64)
  %a1_1  = lshr i64 %pk1_1, 8
  %g1_1  = and i64 %pk1_1, 255
  %n1_1a = icmp sgt i64 %g1_1, 0
  %n1_1b = icmp ne i64 %a1_1, %def_a
  %g1_1_need = or i1 %n1_1a, %n1_1b
  br i1 %g1_1_need, label %g1_both, label %g1_chk0
g1_both:
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  br i1 %is_i, label %g1_b_c1, label %g1_b_a1
g1_b_a1:
  %a1_1_32 = trunc i64 %a1_1 to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a1_1_32)
  br label %g1_b_c1
g1_b_c1:
  %g1_1_32 = trunc i64 %g1_1 to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy_lh1, i64 %y_area_q1, i32 %g1_1_32, i32 1)
  %pk1_0b = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy_lh1, i64 %pw, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 0, i64 %hb1_h, i64 %lsh_0, i64 %qs1_0, i64 %is_i64)
  %a1_0b  = lshr i64 %pk1_0b, 8
  %g1_0b  = and i64 %pk1_0b, 255
  br i1 %is_i, label %g1_b_c0, label %g1_b_a0
g1_b_a0:
  %a1_0b_32 = trunc i64 %a1_0b to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a1_0b_32)
  br label %g1_b_c0
g1_b_c0:
  %g1_0b_32 = trunc i64 %g1_0b to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy_lh1, i64 %y_area_q, i32 %g1_0b_32, i32 1)
  br label %g_fin
g1_chk0:
  %pk1_0 = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy_lh1, i64 %pw, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 0, i64 %hb1_h, i64 %lsh_0, i64 %qs1_0, i64 %is_i64)
  %a1_0  = lshr i64 %pk1_0, 8
  %g1_0  = and i64 %pk1_0, 255
  %n1_0a = icmp sgt i64 %g1_0, 0
  %n1_0b = icmp ne i64 %a1_0, %def_a
  %g1_0_need = or i1 %n1_0a, %n1_0b
  br i1 %g1_0_need, label %g1_only0, label %g_zero
g1_only0:
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  br i1 %is_i, label %g1_o_c1, label %g1_o_a1
g1_o_a1:
  call void @rc_enc_alpha(ptr %rc, i32 16)
  br label %g1_o_c1
g1_o_c1:
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy_lh1, i64 %y_area_q1, i32 0, i32 1)
  br i1 %is_i, label %g1_o_c0, label %g1_o_a0
g1_o_a0:
  %a1_0_32 = trunc i64 %a1_0 to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a1_0_32)
  br label %g1_o_c0
g1_o_c0:
  %g1_0_32 = trunc i64 %g1_0 to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy_lh1, i64 %y_area_q, i32 %g1_0_32, i32 1)
  br label %g_fin

do_g2:
  %qs2_1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 1, i64 %ly, i64 1, i64 0, i64 0)
  %qs2_0 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 %ly, i64 1, i64 0, i64 0)
  %pk2_1 = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy_hh1, i64 %pw, i64 %hb1_w, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 %hb2_w, i64 %hb2_h, i64 %lsh_1, i64 %qs2_1, i64 %is_i64)
  %a2_1  = lshr i64 %pk2_1, 8
  %g2_1  = and i64 %pk2_1, 255
  %n2_1a = icmp sgt i64 %g2_1, 0
  %n2_1b = icmp ne i64 %a2_1, %def_a
  %g2_1_need = or i1 %n2_1a, %n2_1b
  br i1 %g2_1_need, label %g2_both, label %g2_chk0
g2_both:
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  br i1 %is_i, label %g2_b_c1, label %g2_b_a1
g2_b_a1:
  %a2_1_32 = trunc i64 %a2_1 to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a2_1_32)
  br label %g2_b_c1
g2_b_c1:
  %g2_1_32 = trunc i64 %g2_1 to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy_hh1, i64 %y_area_q1, i32 %g2_1_32, i32 1)
  %pk2_0b = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy_hh1, i64 %pw, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %hb1_w, i64 %hb1_h, i64 %lsh_0, i64 %qs2_0, i64 %is_i64)
  %a2_0b  = lshr i64 %pk2_0b, 8
  %g2_0b  = and i64 %pk2_0b, 255
  br i1 %is_i, label %g2_b_c0, label %g2_b_a0
g2_b_a0:
  %a2_0b_32 = trunc i64 %a2_0b to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a2_0b_32)
  br label %g2_b_c0
g2_b_c0:
  %g2_0b_32 = trunc i64 %g2_0b to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy_hh1, i64 %y_area_q, i32 %g2_0b_32, i32 1)
  br label %g_fin
g2_chk0:
  %pk2_0 = call i64 @aaa_ff_latent_cross_gate_quant(ptr %zy, ptr %zpy, ptr %qy_hh1, i64 %pw, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %hb1_w, i64 %hb1_h, i64 %lsh_0, i64 %qs2_0, i64 %is_i64)
  %a2_0  = lshr i64 %pk2_0, 8
  %g2_0  = and i64 %pk2_0, 255
  %n2_0a = icmp sgt i64 %g2_0, 0
  %n2_0b = icmp ne i64 %a2_0, %def_a
  %g2_0_need = or i1 %n2_0a, %n2_0b
  br i1 %g2_0_need, label %g2_only0, label %g_zero
g2_only0:
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  br i1 %is_i, label %g2_o_c1, label %g2_o_a1
g2_o_a1:
  call void @rc_enc_alpha(ptr %rc, i32 16)
  br label %g2_o_c1
g2_o_c1:
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy_hh1, i64 %y_area_q1, i32 0, i32 1)
  br i1 %is_i, label %g2_o_c0, label %g2_o_a0
g2_o_a0:
  %a2_0_32 = trunc i64 %a2_0 to i32
  call void @rc_enc_alpha(ptr %rc, i32 %a2_0_32)
  br label %g2_o_c0
g2_o_c0:
  %g2_0_32 = trunc i64 %g2_0 to i32
  call void @aaa_rc_encode_band_fast(ptr %rc, ptr %qy_hh1, i64 %y_area_q, i32 %g2_0_32, i32 1)
  br label %g_fin

do_g3:
  ; Unified Joint A/V Core: LL_Y -> h_V(t) -> V->A Audio Z_A -> h_A(t) -> Y coarse L(ly-1)..L2!
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  %a3_ll = call i32 @ff_enc_band_range(ptr %rc, ptr %zy, ptr %zpy, ptr %qy_rest, i64 %pw, i64 %ph, i64 %ly, i64 %ly, i64 %ly, i64 1, i64 %qp_y, i32 %is_i32, i64 0)
  call void @aaa_av_extract_video_ctx_ff(ptr %zy, ptr %zpy, i64 %pw, i64 %llw_y_e, i64 %llh_y_e, i64 %is_i64, ptr %ctx_v_e)
  %a3_aud = call i32 @av_enc_audio_core(ptr %rc, ptr %ctx, i32 %is_i32)
  store atomic i64 1, ptr %p_avrd release, align 8
  %a3_det = call i32 @ff_enc_band_range(ptr %rc, ptr %zy, ptr %zpy, ptr %qy_rest, i64 %pw, i64 %ph, i64 %ly, i64 2, i64 %ly, i64 0, i64 %qp_y, i32 %is_i32, i64 0)
  store atomic i64 1, ptr %p_g3d release, align 8
  %a3_0 = or i32 %a3_ll, %a3_aud
  %a3   = or i32 %a3_0, %a3_det
  %a3_nz = icmp ne i32 %a3, 0
  br i1 %a3_nz, label %g_fin, label %g_zero

do_g4:
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  br i1 %has_aud_e, label %g4_a2v_sub, label %g4_run
g4_a2v_sub:
  call void @aaa_av_a2v_shift_ll(ptr %zu, i64 %uw, i64 %llw_u_e, i64 %llh_u_e, ptr %au_w_e, ptr %ctx_a_e, i64 0, i64 1)
  br label %g4_run
g4_run:
  %a4 = call i32 @ff_enc_band_range(ptr %rc, ptr %zu, ptr %zpu, ptr %qu, i64 %uw, i64 %uh, i64 %luv, i64 0, i64 %luv, i64 1, i64 %qp_uv, i32 %is_i32, i64 1)
  br i1 %has_aud_e, label %g4_a2v_add, label %g4_chk
g4_a2v_add:
  call void @aaa_av_a2v_shift_ll(ptr %zu, i64 %uw, i64 %llw_u_e, i64 %llh_u_e, ptr %au_w_e, ptr %ctx_a_e, i64 0, i64 -1)
  call void @aaa_av_a2v_lms_update(ptr %zu, ptr %zpu, i64 %uw, i64 %llw_u_e, i64 %llh_u_e, ptr %au_w_e, ptr %ctx_a_e, i64 0, i64 %is_i64)
  br label %g4_chk
g4_chk:
  %a4_nz = icmp ne i32 %a4, 0
  br i1 %a4_nz, label %g_fin, label %g_zero

do_g5:
  call void @rc_enc_init(ptr %rc, ptr %gbuf, i64 %gcap)
  br i1 %has_aud_e, label %g5_a2v_sub, label %g5_run
g5_a2v_sub:
  call void @aaa_av_a2v_shift_ll(ptr %zv, i64 %uw, i64 %llw_u_e, i64 %llh_u_e, ptr %au_w_e, ptr %ctx_a_e, i64 1, i64 1)
  br label %g5_run
g5_run:
  %a5 = call i32 @ff_enc_band_range(ptr %rc, ptr %zv, ptr %zpv, ptr %qv, i64 %uw, i64 %uh, i64 %luv, i64 0, i64 %luv, i64 1, i64 %qp_uv, i32 %is_i32, i64 1)
  br i1 %has_aud_e, label %g5_a2v_add, label %g5_chk
g5_a2v_add:
  call void @aaa_av_a2v_shift_ll(ptr %zv, i64 %uw, i64 %llw_u_e, i64 %llh_u_e, ptr %au_w_e, ptr %ctx_a_e, i64 1, i64 -1)
  call void @aaa_av_a2v_lms_update(ptr %zv, ptr %zpv, i64 %uw, i64 %llw_u_e, i64 %llh_u_e, ptr %au_w_e, ptr %ctx_a_e, i64 1, i64 %is_i64)
  br label %g5_chk
g5_chk:
  %a5_nz = icmp ne i32 %a5, 0
  br i1 %a5_nz, label %g_fin, label %g_zero

g_zero:
  %glp_z = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %g
  store i64 0, ptr %glp_z, align 8
  br label %g_latch

g_fin:
  %glen = call i64 @rc_enc_finish(ptr %rc)
  %glp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %g
  store i64 %glen, ptr %glp, align 8
  br label %g_latch

g_latch:
  br label %gloop

done:
  ret void
}

; 6-way subband-parallel Range decode + Wiener latent context fusion worker
define internal void @w_ff_dec_groups(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %p39 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 39
  %p65 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 65
  %p66 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 66
  %p73 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %zpy = load ptr, ptr %p73, align 8
  %zpu = load ptr, ptr %p74, align 8
  %zpv = load ptr, ptr %p75, align 8
  %qy = load ptr, ptr %p25, align 8
  %qu = load ptr, ptr %p26, align 8
  %qv = load ptr, ptr %p27, align 8
  %ft = load i64, ptr %p31, align 8
  %qp_y = load i64, ptr %p32, align 8
  %qp_uv = load i64, ptr %p33, align 8
  %pay = load ptr, ptr %p39, align 8
  %ly = load i64, ptr %p65, align 8
  %luv = load i64, ptr %p66, align 8
  %is_i = icmp eq i64 %ft, 0
  %is_i32 = zext i1 %is_i to i32
  %is_i64 = zext i1 %is_i to i64
  %def_a = select i1 %is_i, i64 0, i64 16

  %y_area_q0 = mul i64 %pw, %ph
  %y_area_q = lshr i64 %y_area_q0, 2
  %y_a2 = shl i64 %y_area_q, 1
  %y_a3 = add i64 %y_a2, %y_area_q
  %qy_lh1 = getelementptr inbounds i16, ptr %qy, i64 %y_area_q
  %qy_hh1 = getelementptr inbounds i16, ptr %qy, i64 %y_a2
  %qy_rest = getelementptr inbounds i16, ptr %qy, i64 %y_a3
  %hb_w = lshr i64 %pw, 1
  %hb_h = lshr i64 %ph, 1
  %hb1_w = lshr i64 %pw, 2
  %hb1_h = lshr i64 %ph, 2
  %hb2_w = lshr i64 %pw, 3
  %hb2_h = lshr i64 %ph, 3
  %lsh_1r = sub i64 %ly, 2
  %lsh_0r = sub i64 %ly, 1
  %lsh_1 = select i1 %is_i, i64 -1, i64 %lsh_1r
  %lsh_0 = select i1 %is_i, i64 -1, i64 %lsh_0r
  %y_area_q1 = lshr i64 %y_area_q, 2
  %rc = alloca %RangeDec, align 8
  %p_avrd = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 13
  %p_g3d  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 14
  %p_slot = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 15
  %au_w_d  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  %ctx_v_d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 0
  %ctx_a_d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 0
  %p80_d   = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 80
  %af_d    = load i64, ptr %p80_d, align 8
  %has_aud_d = icmp sgt i64 %af_d, 0
  %llw_y_d = lshr i64 %pw, %ly
  %llh_y_d = lshr i64 %ph, %ly
  %llw_u_d = lshr i64 %uw, %luv
  %llh_u_d = lshr i64 %uh, %luv
  br label %gloop

gloop:
  %slot = atomicrmw add ptr %p_slot, i64 1 monotonic, align 8
  %ok = icmp slt i64 %slot, 6
  br i1 %ok, label %g_body, label %done

g_body:
  %ord_p = getelementptr inbounds [6 x i64], ptr @.grp_order, i64 0, i64 %slot
  %g = load i64, ptr %ord_p, align 8
  %gop = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 40, i64 %g
  %glp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %g
  %goff = load i64, ptr %gop, align 8
  %glen = load i64, ptr %glp, align 8
  %gptr = getelementptr inbounds i8, ptr %pay, i64 %goff
  %has_g = icmp sgt i64 %glen, 0
  %need_g3 = icmp slt i64 %g, 3
  br i1 %need_g3, label %wait_g3, label %chk_wait_av
wait_g3:
  %g3v = load atomic i64, ptr %p_g3d acquire, align 8
  %g3ok = icmp ne i64 %g3v, 0
  br i1 %g3ok, label %g_dispatch, label %wait_g3
chk_wait_av:
  %gt3_d = icmp sgt i64 %g, 3
  %need_av = and i1 %gt3_d, %has_aud_d
  br i1 %need_av, label %wait_av, label %g_dispatch
wait_av:
  %avv = load atomic i64, ptr %p_avrd acquire, align 8
  %avok = icmp ne i64 %avv, 0
  br i1 %avok, label %g_dispatch, label %wait_av
g_dispatch:
  switch i64 %g, label %g_latch [
    i64 0, label %do_g0
    i64 1, label %do_g1
    i64 2, label %do_g2
    i64 3, label %do_g3
    i64 4, label %do_g4
    i64 5, label %do_g5
  ]

do_g0:
  br i1 %has_g, label %g0_dec, label %g0_z
g0_dec:
  call void @rc_dec_init(ptr %rc, ptr %gptr, i64 %glen)
  %qs0_1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 1, i64 %ly, i64 0, i64 0, i64 0)
  br i1 %is_i, label %g0_d1_a0, label %g0_d1_ad
g0_d1_ad:
  %da0_1r = call i32 @rc_dec_alpha(ptr %rc)
  %da0_1x = zext i32 %da0_1r to i64
  br label %g0_d1_go
g0_d1_a0:
  br label %g0_d1_go
g0_d1_go:
  %da0_1 = phi i64 [ 0, %g0_d1_a0 ], [ %da0_1x, %g0_d1_ad ]
  %g0_1_32 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qy, i64 %y_area_q1, i32 1)
  %a0_1_b = icmp sgt i32 %g0_1_32, 0
  %a0_1 = zext i1 %a0_1_b to i64
  %dq0_1 = call i64 @ff_calc_dq_step(i64 %qs0_1, i32 %g0_1_32)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qy, ptr %zpy, ptr %zy, i64 %pw, i64 %hb1_w, i64 0, i64 %hb1_w, i64 %hb1_h, i64 %hb2_w, i64 0, i64 %lsh_1, i64 %dq0_1, i64 %da0_1, i64 %a0_1)
  %qs0 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 %ly, i64 0, i64 0, i64 0)
  br i1 %is_i, label %g0_d0_a0, label %g0_d0_ad
g0_d0_ad:
  %da0_0r = call i32 @rc_dec_alpha(ptr %rc)
  %da0_0x = zext i32 %da0_0r to i64
  br label %g0_d0_go
g0_d0_a0:
  br label %g0_d0_go
g0_d0_go:
  %da0_0 = phi i64 [ 0, %g0_d0_a0 ], [ %da0_0x, %g0_d0_ad ]
  %g0_32 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qy, i64 %y_area_q, i32 1)
  %a0_b = icmp sgt i32 %g0_32, 0
  %a0 = zext i1 %a0_b to i64
  %dq0 = call i64 @ff_calc_dq_step(i64 %qs0, i32 %g0_32)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qy, ptr %zpy, ptr %zy, i64 %pw, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 %hb1_w, i64 0, i64 %lsh_0, i64 %dq0, i64 %da0_0, i64 %a0)
  br label %g_latch
g0_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qy, ptr %zpy, ptr %zy, i64 %pw, i64 %hb1_w, i64 0, i64 %hb1_w, i64 %hb1_h, i64 1, i64 %def_a, i64 0)
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qy, ptr %zpy, ptr %zy, i64 %pw, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 1, i64 %def_a, i64 0)
  br label %g_latch

do_g1:
  br i1 %has_g, label %g1_dec, label %g1_z
g1_dec:
  call void @rc_dec_init(ptr %rc, ptr %gptr, i64 %glen)
  %qs1_1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 1, i64 %ly, i64 0, i64 0, i64 0)
  br i1 %is_i, label %g1_d1_a0, label %g1_d1_ad
g1_d1_ad:
  %da1_1r = call i32 @rc_dec_alpha(ptr %rc)
  %da1_1x = zext i32 %da1_1r to i64
  br label %g1_d1_go
g1_d1_a0:
  br label %g1_d1_go
g1_d1_go:
  %da1_1 = phi i64 [ 0, %g1_d1_a0 ], [ %da1_1x, %g1_d1_ad ]
  %g1_1_32 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qy_lh1, i64 %y_area_q1, i32 1)
  %a1_1_b = icmp sgt i32 %g1_1_32, 0
  %a1_1 = zext i1 %a1_1_b to i64
  %dq1_1 = call i64 @ff_calc_dq_step(i64 %qs1_1, i32 %g1_1_32)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qy_lh1, ptr %zpy, ptr %zy, i64 %pw, i64 0, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 0, i64 %hb2_h, i64 %lsh_1, i64 %dq1_1, i64 %da1_1, i64 %a1_1)
  %qs1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 %ly, i64 0, i64 0, i64 0)
  br i1 %is_i, label %g1_d0_a0, label %g1_d0_ad
g1_d0_ad:
  %da1_0r = call i32 @rc_dec_alpha(ptr %rc)
  %da1_0x = zext i32 %da1_0r to i64
  br label %g1_d0_go
g1_d0_a0:
  br label %g1_d0_go
g1_d0_go:
  %da1_0 = phi i64 [ 0, %g1_d0_a0 ], [ %da1_0x, %g1_d0_ad ]
  %g1_32 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qy_lh1, i64 %y_area_q, i32 1)
  %a1_b = icmp sgt i32 %g1_32, 0
  %a1 = zext i1 %a1_b to i64
  %dq1 = call i64 @ff_calc_dq_step(i64 %qs1, i32 %g1_32)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qy_lh1, ptr %zpy, ptr %zy, i64 %pw, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 0, i64 %hb1_h, i64 %lsh_0, i64 %dq1, i64 %da1_0, i64 %a1)
  br label %g_latch
g1_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qy_lh1, ptr %zpy, ptr %zy, i64 %pw, i64 0, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 1, i64 %def_a, i64 0)
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qy_lh1, ptr %zpy, ptr %zy, i64 %pw, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 1, i64 %def_a, i64 0)
  br label %g_latch

do_g2:
  br i1 %has_g, label %g2_dec, label %g2_z
g2_dec:
  call void @rc_dec_init(ptr %rc, ptr %gptr, i64 %glen)
  %qs2_1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 1, i64 %ly, i64 1, i64 0, i64 0)
  br i1 %is_i, label %g2_d1_a0, label %g2_d1_ad
g2_d1_ad:
  %da2_1r = call i32 @rc_dec_alpha(ptr %rc)
  %da2_1x = zext i32 %da2_1r to i64
  br label %g2_d1_go
g2_d1_a0:
  br label %g2_d1_go
g2_d1_go:
  %da2_1 = phi i64 [ 0, %g2_d1_a0 ], [ %da2_1x, %g2_d1_ad ]
  %g2_1_32 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qy_hh1, i64 %y_area_q1, i32 1)
  %a2_1_b = icmp sgt i32 %g2_1_32, 0
  %a2_1 = zext i1 %a2_1_b to i64
  %dq2_1 = call i64 @ff_calc_dq_step(i64 %qs2_1, i32 %g2_1_32)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qy_hh1, ptr %zpy, ptr %zy, i64 %pw, i64 %hb1_w, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 %hb2_w, i64 %hb2_h, i64 %lsh_1, i64 %dq2_1, i64 %da2_1, i64 %a2_1)
  %qs2 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 %ly, i64 1, i64 0, i64 0)
  br i1 %is_i, label %g2_d0_a0, label %g2_d0_ad
g2_d0_ad:
  %da2_0r = call i32 @rc_dec_alpha(ptr %rc)
  %da2_0x = zext i32 %da2_0r to i64
  br label %g2_d0_go
g2_d0_a0:
  br label %g2_d0_go
g2_d0_go:
  %da2_0 = phi i64 [ 0, %g2_d0_a0 ], [ %da2_0x, %g2_d0_ad ]
  %g2_32 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qy_hh1, i64 %y_area_q, i32 1)
  %a2_b = icmp sgt i32 %g2_32, 0
  %a2 = zext i1 %a2_b to i64
  %dq2 = call i64 @ff_calc_dq_step(i64 %qs2, i32 %g2_32)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qy_hh1, ptr %zpy, ptr %zy, i64 %pw, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %hb1_w, i64 %hb1_h, i64 %lsh_0, i64 %dq2, i64 %da2_0, i64 %a2)
  br label %g_latch
g2_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qy_hh1, ptr %zpy, ptr %zy, i64 %pw, i64 %hb1_w, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 1, i64 %def_a, i64 0)
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qy_hh1, ptr %zpy, ptr %zy, i64 %pw, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 1, i64 %def_a, i64 0)
  br label %g_latch

do_g3:
  br i1 %has_g, label %g3_dec, label %g3_z
g3_dec:
  call void @rc_dec_init(ptr %rc, ptr %gptr, i64 %glen)
  call void @ff_dec_band_range(ptr %rc, ptr %zy, ptr %zpy, ptr %qy_rest, i64 %pw, i64 %ph, i64 %ly, i64 %ly, i64 %ly, i64 1, i64 %qp_y, i32 %is_i32, i64 0)
  call void @aaa_av_extract_video_ctx_ff(ptr %zy, ptr %zpy, i64 %pw, i64 %llw_y_d, i64 %llh_y_d, i64 %is_i64, ptr %ctx_v_d)
  call void @av_dec_audio_core(ptr %rc, ptr %ctx, i32 %is_i32)
  store atomic i64 1, ptr %p_avrd release, align 8
  call void @ff_dec_band_range(ptr %rc, ptr %zy, ptr %zpy, ptr %qy_rest, i64 %pw, i64 %ph, i64 %ly, i64 2, i64 %ly, i64 0, i64 %qp_y, i32 %is_i32, i64 0)
  store atomic i64 1, ptr %p_g3d release, align 8
  br label %g_latch
g3_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qy_rest, ptr %zpy, ptr %zy, i64 %pw, i64 0, i64 0, i64 %hb1_w, i64 %hb1_h, i64 1, i64 %def_a, i64 0)
  call void @aaa_av_extract_video_ctx_ff(ptr %zy, ptr %zpy, i64 %pw, i64 %llw_y_d, i64 %llh_y_d, i64 %is_i64, ptr %ctx_v_d)
  store atomic i64 1, ptr %p_avrd release, align 8
  store atomic i64 1, ptr %p_g3d release, align 8
  br label %g_latch

do_g4:
  br i1 %has_g, label %g4_dec, label %g4_z
g4_dec:
  call void @rc_dec_init(ptr %rc, ptr %gptr, i64 %glen)
  call void @ff_dec_band_range(ptr %rc, ptr %zu, ptr %zpu, ptr %qu, i64 %uw, i64 %uh, i64 %luv, i64 0, i64 %luv, i64 1, i64 %qp_uv, i32 %is_i32, i64 1)
  br label %g4_post
g4_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qu, ptr %zpu, ptr %zu, i64 %uw, i64 0, i64 0, i64 %uw, i64 %uh, i64 1, i64 %def_a, i64 0)
  br label %g4_post
g4_post:
  br i1 %has_aud_d, label %g4_a2v_d, label %g_latch
g4_a2v_d:
  call void @aaa_av_a2v_shift_ll(ptr %zu, i64 %uw, i64 %llw_u_d, i64 %llh_u_d, ptr %au_w_d, ptr %ctx_a_d, i64 0, i64 -1)
  call void @aaa_av_a2v_lms_update(ptr %zu, ptr %zpu, i64 %uw, i64 %llw_u_d, i64 %llh_u_d, ptr %au_w_d, ptr %ctx_a_d, i64 0, i64 %is_i64)
  br label %g_latch

do_g5:
  br i1 %has_g, label %g5_dec, label %g5_z
g5_dec:
  call void @rc_dec_init(ptr %rc, ptr %gptr, i64 %glen)
  call void @ff_dec_band_range(ptr %rc, ptr %zv, ptr %zpv, ptr %qv, i64 %uw, i64 %uh, i64 %luv, i64 0, i64 %luv, i64 1, i64 %qp_uv, i32 %is_i32, i64 1)
  br label %g5_post
g5_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qv, ptr %zpv, ptr %zv, i64 %uw, i64 0, i64 0, i64 %uw, i64 %uh, i64 1, i64 %def_a, i64 0)
  br label %g5_post
g5_post:
  br i1 %has_aud_d, label %g5_a2v_d, label %g_latch
g5_a2v_d:
  call void @aaa_av_a2v_shift_ll(ptr %zv, i64 %uw, i64 %llw_u_d, i64 %llh_u_d, ptr %au_w_d, ptr %ctx_a_d, i64 1, i64 -1)
  call void @aaa_av_a2v_lms_update(ptr %zv, ptr %zpv, i64 %uw, i64 %llw_u_d, i64 %llh_u_d, ptr %au_w_d, ptr %ctx_a_d, i64 1, i64 %is_i64)
  br label %g_latch

g_latch:
  br label %gloop

done:
  ret void
}

; ---------------------------------------------------------------------------
; Create & Destroy Full-Frame Joint A/V Codec Context
; ---------------------------------------------------------------------------
define ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads_in) {
entry:
  %sz_p = getelementptr %AaaCtx, ptr null, i32 1
  %sz = ptrtoint ptr %sz_p to i64
  %ctx = call ptr @calloc(i64 1, i64 %sz)

  ; Pad internally to mult of 64 (6-7 Y lifting levels, 5-6 UV lifting levels) — ZERO resizing!
  %w63 = add i64 %w, 63
  %pad_w = and i64 %w63, -64
  %h63 = add i64 %h, 63
  %pad_h = and i64 %h63, -64
  %uv_w = lshr i64 %pad_w, 1
  %uv_h = lshr i64 %pad_h, 1

  %use_def = icmp sle i64 %threads_in, 0
  %def_t = call i64 @aaa_default_threads()
  %nt0 = select i1 %use_def, i64 %def_t, i64 %threads_in
  %gt16 = icmp sgt i64 %nt0, 16
  %nt = select i1 %gt16, i64 16, i64 %nt0

  %p0  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 0
  %p1  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 1
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p6  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 6
  %p7  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 7
  %p8  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 8
  %p9  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 9
  %p10 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11

  store i64 %w, ptr %p0, align 8
  store i64 %h, ptr %p1, align 8
  store i64 %pad_w, ptr %p2, align 8
  store i64 %pad_h, ptr %p3, align 8
  store i64 %uv_w, ptr %p4, align 8
  store i64 %uv_h, ptr %p5, align 8
  store i64 %fps, ptr %p6, align 8
  store i64 %sr, ptr %p7, align 8
  store i64 %ch, ptr %p8, align 8
  store i64 %gop, ptr %p9, align 8
  store i64 %nt, ptr %p10, align 8
  %tp = call ptr @aaa_tp_create(i64 %nt)
  store ptr %tp, ptr %p11, align 8

  %y_sz0 = mul i64 %pad_w, %pad_h
  %y_sz  = add i64 %y_sz0, 128
  %uv_sz0 = mul i64 %uv_w, %uv_h
  %uv_sz  = add i64 %uv_sz0, 128

  %sy = call ptr @calloc(i64 %y_sz, i64 1)
  %su = call ptr @calloc(i64 %uv_sz, i64 1)
  %sv = call ptr @calloc(i64 %uv_sz, i64 1)
  %ry = call ptr @calloc(i64 %y_sz, i64 1)
  %ru = call ptr @calloc(i64 %uv_sz, i64 1)
  %rv = call ptr @calloc(i64 %uv_sz, i64 1)
  %py = call ptr @calloc(i64 %y_sz, i64 1)
  %pu = call ptr @calloc(i64 %uv_sz, i64 1)
  %pv = call ptr @calloc(i64 %uv_sz, i64 1)
  %ey = call ptr @calloc(i64 %y_sz, i64 1)
  %wu = call ptr @calloc(i64 %uv_sz, i64 1)
  %wv = call ptr @calloc(i64 %uv_sz, i64 1)
  %sbuf = call ptr @malloc(i64 8192)

  ; Dynamic multi-scale lifting depth & continuous STN lattice (4K: 7/6 lvls, 1080p: 6/5 lvls -> 30x17 LL & STN!)
  %m128_w = and i64 %pad_w, 127
  %m128_h = and i64 %pad_h, 127
  %ok_w128 = icmp eq i64 %m128_w, 0
  %ok_h128 = icmp eq i64 %m128_h, 0
  %ge_w256 = icmp sge i64 %pad_w, 256
  %ge_h256 = icmp sge i64 %pad_h, 256
  %d1 = and i1 %ok_w128, %ok_h128
  %d2 = and i1 %ge_w256, %ge_h256
  %is_7lvl = and i1 %d1, %d2
  %ly = select i1 %is_7lvl, i64 7, i64 6
  %luv = sub i64 %ly, 1

  %is_4k_s = icmp sge i64 %pad_w, 2560
  %stn_sh = select i1 %is_4k_s, i64 7, i64 6
  %stn_fw = lshr i64 %pad_w, %stn_sh
  %stn_fh = lshr i64 %pad_h, %stn_sh

  %p63 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 63
  %p64 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 64
  %p65 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 65
  %p66 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 66
  %p67 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 67
  %p68 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 68
  %p69 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 69
  %p71 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 71
  store ptr %wu, ptr %p63, align 8
  store ptr %wv, ptr %p64, align 8
  store i64 %ly, ptr %p65, align 8
  store i64 %luv, ptr %p66, align 8
  store i64 %stn_fw, ptr %p67, align 8
  store i64 %stn_fh, ptr %p68, align 8
  store i64 %stn_sh, ptr %p69, align 8
  store ptr %sbuf, ptr %p71, align 8

  ; Full-frame lifting tensors (i16) + full-size scratch + persistent recurrent latents (z_prev)
  %zy  = call ptr @calloc(i64 %y_sz, i64 2)
  %zu  = call ptr @calloc(i64 %uv_sz, i64 2)
  %zv  = call ptr @calloc(i64 %uv_sz, i64 2)
  %qy  = call ptr @calloc(i64 %y_sz, i64 2)
  %qu  = call ptr @calloc(i64 %uv_sz, i64 2)
  %qv  = call ptr @calloc(i64 %uv_sz, i64 2)
  %zpy = call ptr @calloc(i64 %y_sz, i64 2)
  %zpu = call ptr @calloc(i64 %uv_sz, i64 2)
  %zpv = call ptr @calloc(i64 %uv_sz, i64 2)
  %psy = call ptr @calloc(i64 %y_sz, i64 1)
  %p73 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75
  %p76 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 76
  store ptr %zpy, ptr %p73, align 8
  store ptr %zpu, ptr %p74, align 8
  store ptr %zpv, ptr %p75, align 8
  store ptr %psy, ptr %p76, align 8

  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27

  store ptr %sy, ptr %p12, align 8
  store ptr %su, ptr %p13, align 8
  store ptr %sv, ptr %p14, align 8
  store ptr %ry, ptr %p15, align 8
  store ptr %ru, ptr %p16, align 8
  store ptr %rv, ptr %p17, align 8
  store ptr %py, ptr %p18, align 8
  store ptr %pu, ptr %p19, align 8
  store ptr %pv, ptr %p20, align 8
  store ptr %ey, ptr %p21, align 8
  store ptr %zy, ptr %p22, align 8
  store ptr %zu, ptr %p23, align 8
  store ptr %zv, ptr %p24, align 8
  store ptr %qy, ptr %p25, align 8
  store ptr %qu, ptr %p26, align 8
  store ptr %qv, ptr %p27, align 8

  ; Allocate 6 balanced subband group buffers
  %gcap0 = shl i64 %y_sz0, 1
  %gcap = add i64 %gcap0, 65536
  %p30 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 30
  store i64 %gcap, ptr %p30, align 8
  br label %alloc_grp

alloc_grp:
  %gi = phi i64 [ 0, %entry ], [ %gi_next, %alloc_grp ]
  %gb = call ptr @malloc(i64 %gcap)
  %gp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 28, i64 %gi
  store ptr %gb, ptr %gp, align 8
  %gi_next = add i64 %gi, 1
  %gmore = icmp slt i64 %gi_next, 6
  br i1 %gmore, label %alloc_grp, label %alloc_rest

alloc_rest:
  ; Initialize unified full-frame 4-tap cubic video + audio lifting weights & bidirectional W_v2a/W_a2v
  %ff_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  call void @aaa_ff_init_weights(ptr %ff_w)
  %au_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  call void @aaa_av_init_audio_weights(ptr %au_w)

  ; Audio buffers + unified 4-tap cubic recurrent audio latent tensors (2 ch x 4096 i32)
  %acap = add i64 32768, 0
  %ain  = call ptr @calloc(i64 %acap, i64 2)
  %ares = call ptr @calloc(i64 %acap, i64 2)
  %arec = call ptr @calloc(i64 %acap, i64 2)
  %zac  = call ptr @calloc(i64 8192, i64 4)
  %zap  = call ptr @calloc(i64 8192, i64 4)
  %p45 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46
  %p47 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47
  %p48 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48
  %p78 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 78
  %p79 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 79
  store ptr %ain, ptr %p45, align 8
  store ptr %ares, ptr %p46, align 8
  store ptr %arec, ptr %p47, align 8
  store i64 %acap, ptr %p48, align 8
  store ptr %zac, ptr %p78, align 8
  store ptr %zap, ptr %p79, align 8

  ; Packet buffer (up to 4 * y_sz0 + 256 KB)
  %pcap0 = shl i64 %y_sz0, 2
  %pcap  = add i64 %pcap0, 262144
  %pkt   = call ptr @malloc(i64 %pcap)
  %p49 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49
  %p50 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 50
  store ptr %pkt, ptr %p49, align 8
  store i64 %pcap, ptr %p50, align 8

  ; Default Nash encoder state
  %ns0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 0
  %ns1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 1
  %ns2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 2
  store float 12.0, ptr %ns0, align 4
  store float 1.5,  ptr %ns1, align 4
  store float 0.08, ptr %ns2, align 4

  ret ptr %ctx
}

define void @aaa_ctx_destroy(ptr %ctx) {
entry:
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11
  %tp = load ptr, ptr %p11, align 8
  call void @aaa_tp_destroy(ptr %tp)

  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %p45 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46
  %p47 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47
  %p49 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49
  %p63 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 63
  %p64 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 64
  %p71 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 71
  %p73 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75
  %p76 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 76
  %p78 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 78
  %p79 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 79

  %v12 = load ptr, ptr %p12, align 8
  %v13 = load ptr, ptr %p13, align 8
  %v14 = load ptr, ptr %p14, align 8
  %v15 = load ptr, ptr %p15, align 8
  %v16 = load ptr, ptr %p16, align 8
  %v17 = load ptr, ptr %p17, align 8
  %v18 = load ptr, ptr %p18, align 8
  %v19 = load ptr, ptr %p19, align 8
  %v20 = load ptr, ptr %p20, align 8
  %v21 = load ptr, ptr %p21, align 8
  %v22 = load ptr, ptr %p22, align 8
  %v23 = load ptr, ptr %p23, align 8
  %v24 = load ptr, ptr %p24, align 8
  %v25 = load ptr, ptr %p25, align 8
  %v26 = load ptr, ptr %p26, align 8
  %v27 = load ptr, ptr %p27, align 8
  %v45 = load ptr, ptr %p45, align 8
  %v46 = load ptr, ptr %p46, align 8
  %v47 = load ptr, ptr %p47, align 8
  %v49 = load ptr, ptr %p49, align 8
  %v63 = load ptr, ptr %p63, align 8
  %v64 = load ptr, ptr %p64, align 8
  %v71 = load ptr, ptr %p71, align 8
  %v73 = load ptr, ptr %p73, align 8
  %v74 = load ptr, ptr %p74, align 8
  %v75 = load ptr, ptr %p75, align 8
  %v76 = load ptr, ptr %p76, align 8
  %v78 = load ptr, ptr %p78, align 8
  %v79 = load ptr, ptr %p79, align 8

  call void @free(ptr %v12)
  call void @free(ptr %v13)
  call void @free(ptr %v14)
  call void @free(ptr %v15)
  call void @free(ptr %v16)
  call void @free(ptr %v17)
  call void @free(ptr %v18)
  call void @free(ptr %v19)
  call void @free(ptr %v20)
  call void @free(ptr %v21)
  call void @free(ptr %v22)
  call void @free(ptr %v23)
  call void @free(ptr %v24)
  call void @free(ptr %v25)
  call void @free(ptr %v26)
  call void @free(ptr %v27)
  call void @free(ptr %v45)
  call void @free(ptr %v46)
  call void @free(ptr %v47)
  call void @free(ptr %v49)
  call void @free(ptr %v63)
  call void @free(ptr %v64)
  call void @free(ptr %v71)
  call void @free(ptr %v73)
  call void @free(ptr %v74)
  call void @free(ptr %v75)
  call void @free(ptr %v76)
  call void @free(ptr %v78)
  call void @free(ptr %v79)
  br label %free_grp

free_grp:
  %gi = phi i64 [ 0, %entry ], [ %gi_next, %free_grp ]
  %gp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 28, i64 %gi
  %gb = load ptr, ptr %gp, align 8
  call void @free(ptr %gb)
  %gi_next = add i64 %gi, 1
  %gmore = icmp slt i64 %gi_next, 6
  br i1 %gmore, label %free_grp, label %done

done:
  call void @free(ptr %ctx)
  ret void
}

; Swap rec <-> prev pointers
define void @aaa_ctx_swap_ref(ptr %ctx) {
entry:
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %ry = load ptr, ptr %p15, align 8
  %ru = load ptr, ptr %p16, align 8
  %rv = load ptr, ptr %p17, align 8
  %py = load ptr, ptr %p18, align 8
  %pu = load ptr, ptr %p19, align 8
  %pv = load ptr, ptr %p20, align 8
  store ptr %py, ptr %p15, align 8
  store ptr %pu, ptr %p16, align 8
  store ptr %pv, ptr %p17, align 8
  store ptr %ry, ptr %p18, align 8
  store ptr %ru, ptr %p19, align 8
  store ptr %rv, ptr %p20, align 8
  ret void
}

; Load raw YUV420p plane from memory with edge-replicated right/bottom padding
define internal void @copy_plane_in(ptr %dst, ptr %src, i64 %w, i64 %h, i64 %pw, i64 %ph) {
entry:
  %exact_w = icmp eq i64 %w, %pw
  br i1 %exact_w, label %fast_bulk, label %rloop

fast_bulk:
  %tot_b = mul i64 %w, %h
  call ptr @memcpy(ptr %dst, ptr %src, i64 %tot_b)
  br label %pad_bot

rloop:
  %y = phi i64 [ 0, %entry ], [ %y_next, %r_end ]
  %rmore = icmp slt i64 %y, %h
  br i1 %rmore, label %r_body, label %pad_bot

r_body:
  %doff = mul i64 %y, %pw
  %soff = mul i64 %y, %w
  %dp = getelementptr inbounds i8, ptr %dst, i64 %doff
  %sp = getelementptr inbounds i8, ptr %src, i64 %soff
  call ptr @memcpy(ptr %dp, ptr %sp, i64 %w)
  %need_r = icmp slt i64 %w, %pw
  br i1 %need_r, label %pad_r, label %r_end

pad_r:
  %wm1 = sub i64 %w, 1
  %lp = getelementptr inbounds i8, ptr %dp, i64 %wm1
  %lv = load i8, ptr %lp, align 1
  %lv32 = zext i8 %lv to i32
  %rp = getelementptr inbounds i8, ptr %dp, i64 %w
  %rlen = sub i64 %pw, %w
  call ptr @memset(ptr %rp, i32 %lv32, i64 %rlen)
  br label %r_end

r_end:
  %y_next = add i64 %y, 1
  br label %rloop

pad_bot:
  %hm1 = sub i64 %h, 1
  %lo_off = mul i64 %hm1, %pw
  %last_row = getelementptr inbounds i8, ptr %dst, i64 %lo_off
  br label %bloop

bloop:
  %by = phi i64 [ %h, %pad_bot ], [ %by_next, %b_body ]
  %bmore = icmp slt i64 %by, %ph
  br i1 %bmore, label %b_body, label %done

b_body:
  %boff = mul i64 %by, %pw
  %bp = getelementptr inbounds i8, ptr %dst, i64 %boff
  call ptr @memcpy(ptr %bp, ptr %last_row, i64 %pw)
  %by_next = add i64 %by, 1
  br label %bloop

done:
  ret void
}

define void @aaa_ctx_load_yuv_mem(ptr %ctx, ptr %raw) {
entry:
  %p0  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 0
  %p1  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 1
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14

  %w  = load i64, ptr %p0, align 8
  %h  = load i64, ptr %p1, align 8
  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8

  %w2 = lshr i64 %w, 1
  %h2 = lshr i64 %h, 1
  %y_raw = mul i64 %w, %h
  %u_raw = mul i64 %w2, %h2
  %raw_u = getelementptr inbounds i8, ptr %raw, i64 %y_raw
  %v_off = add i64 %y_raw, %u_raw
  %raw_v = getelementptr inbounds i8, ptr %raw, i64 %v_off

  call void @copy_plane_in(ptr %sy, ptr %raw, i64 %w, i64 %h, i64 %pw, i64 %ph)
  call void @copy_plane_in(ptr %su, ptr %raw_u, i64 %w2, i64 %h2, i64 %uw, i64 %uh)
  call void @copy_plane_in(ptr %sv, ptr %raw_v, i64 %w2, i64 %h2, i64 %uw, i64 %uh)
  ret void
}

define internal i32 @read_plane_file(ptr %dst, ptr %fp, i64 %w, i64 %h, i64 %pw, i64 %ph) {
entry:
  br label %rloop

rloop:
  %y = phi i64 [ 0, %entry ], [ %y_next, %r_end ]
  %rmore = icmp slt i64 %y, %h
  br i1 %rmore, label %r_body, label %pad_bot

r_body:
  %doff = mul i64 %y, %pw
  %dp = getelementptr inbounds i8, ptr %dst, i64 %doff
  %got = call i64 @fread(ptr %dp, i64 1, i64 %w, ptr %fp)
  %ok = icmp eq i64 %got, %w
  br i1 %ok, label %chk_r, label %eof

eof:
  ret i32 0

chk_r:
  %need_r = icmp slt i64 %w, %pw
  br i1 %need_r, label %pad_r, label %r_end

pad_r:
  %wm1 = sub i64 %w, 1
  %lp = getelementptr inbounds i8, ptr %dp, i64 %wm1
  %lv = load i8, ptr %lp, align 1
  %lv32 = zext i8 %lv to i32
  %rp = getelementptr inbounds i8, ptr %dp, i64 %w
  %rlen = sub i64 %pw, %w
  call ptr @memset(ptr %rp, i32 %lv32, i64 %rlen)
  br label %r_end

r_end:
  %y_next = add i64 %y, 1
  br label %rloop

pad_bot:
  %hm1 = sub i64 %h, 1
  %lo_off = mul i64 %hm1, %pw
  %last_row = getelementptr inbounds i8, ptr %dst, i64 %lo_off
  br label %bloop

bloop:
  %by = phi i64 [ %h, %pad_bot ], [ %by_next, %b_body ]
  %bmore = icmp slt i64 %by, %ph
  br i1 %bmore, label %b_body, label %ok_ret

b_body:
  %boff = mul i64 %by, %pw
  %bp = getelementptr inbounds i8, ptr %dst, i64 %boff
  call ptr @memcpy(ptr %bp, ptr %last_row, i64 %pw)
  %by_next = add i64 %by, 1
  br label %bloop

ok_ret:
  ret i32 1
}

define i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %fp) {
entry:
  %p0  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 0
  %p1  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 1
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %w  = load i64, ptr %p0, align 8
  %h  = load i64, ptr %p1, align 8
  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8
  %w2 = lshr i64 %w, 1
  %h2 = lshr i64 %h, 1

  %ok1 = call i32 @read_plane_file(ptr %sy, ptr %fp, i64 %w, i64 %h, i64 %pw, i64 %ph)
  %b1 = icmp ne i32 %ok1, 0
  br i1 %b1, label %ru, label %fail
ru:
  %ok2 = call i32 @read_plane_file(ptr %su, ptr %fp, i64 %w2, i64 %h2, i64 %uw, i64 %uh)
  %b2 = icmp ne i32 %ok2, 0
  br i1 %b2, label %rv, label %fail
rv:
  %ok3 = call i32 @read_plane_file(ptr %sv, ptr %fp, i64 %w2, i64 %h2, i64 %uw, i64 %uh)
  ret i32 %ok3
fail:
  ret i32 0
}

define internal void @write_plane_file(ptr %src, ptr %fp, i64 %w, i64 %h, i64 %pw) {
entry:
  br label %rloop
rloop:
  %y = phi i64 [ 0, %entry ], [ %y_next, %r_body ]
  %more = icmp slt i64 %y, %h
  br i1 %more, label %r_body, label %done
r_body:
  %off = mul i64 %y, %pw
  %sp = getelementptr inbounds i8, ptr %src, i64 %off
  call i64 @fwrite(ptr %sp, i64 1, i64 %w, ptr %fp)
  %y_next = add i64 %y, 1
  br label %rloop
done:
  ret void
}

define void @aaa_ctx_write_yuv_file(ptr %ctx, ptr %fp) {
entry:
  %p0  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 0
  %p1  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 1
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 17
  %w  = load i64, ptr %p0, align 8
  %h  = load i64, ptr %p1, align 8
  %pw = load i64, ptr %p2, align 8
  %uw = load i64, ptr %p4, align 8
  %ry = load ptr, ptr %p15, align 8
  %ru = load ptr, ptr %p16, align 8
  %rv = load ptr, ptr %p17, align 8
  %w2 = lshr i64 %w, 1
  %h2 = lshr i64 %h, 1
  call void @write_plane_file(ptr %ry, ptr %fp, i64 %w, i64 %h, i64 %pw)
  call void @write_plane_file(ptr %ru, ptr %fp, i64 %w2, i64 %h2, i64 %uw)
  call void @write_plane_file(ptr %rv, ptr %fp, i64 %w2, i64 %h2, i64 %uw)
  ret void
}

; ---------------------------------------------------------------------------
; Full-Frame Joint Multimodal Audio-Visual Frame Encoder (AAA4)
; frame_type: 0 = forced Intra keyframe, 1 = forced Inter, 2 = auto Inter or Scene-Cut Keyframe
; ---------------------------------------------------------------------------
define i64 @aaa_encode_frame(
    ptr %ctx, ptr %hdr_out, i64 %frame_idx, i64 %frame_type_in,
    i64 %qp_in, i64 %aud_frames, i64 %aud_qa) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p8  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 8
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %p34 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 34
  %p49 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49
  %p50 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 50
  %p52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52
  %p65 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 65
  %p66 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 66
  %p67 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 67
  %p68 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 68
  %p71 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 71
  %p72 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 72

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %ch = load i64, ptr %p8, align 8
  %tp = load ptr, ptr %p11, align 8
  %sy = load ptr, ptr %p12, align 8
  %py = load ptr, ptr %p18, align 8
  %pkt = load ptr, ptr %p49, align 8
  %pcap = load i64, ptr %p50, align 8
  %ly = load i64, ptr %p65, align 8
  %luv = load i64, ptr %p66, align 8
  %stn_fw = load i64, ptr %p67, align 8
  %stn_fh = load i64, ptr %p68, align 8
  %sbuf = load ptr, ptr %p71, align 8

  %ff_w   = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  %au_w   = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  %ctx_v  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 0
  %ctx_a  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 0
  %flow_u = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51, i64 0
  %flow_v = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 70, i64 0
  %aud_fl = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 53, i64 0

  ; Cross-Modal Audio->Video Salience Gate (ctx_a[15] = total audio onset 0..255)
  %ca15_p = getelementptr inbounds i32, ptr %ctx_a, i64 15
  %aud_delta = load i32, ptr %ca15_p, align 4
  %onset = icmp sgt i32 %aud_delta, 48
  %qp_low = icmp slt i64 %qp_in, 64
  %do_sharp = and i1 %onset, %qp_low
  %qp_m1 = sub i64 %qp_in, 1
  %qp_adj = select i1 %do_sharp, i64 %qp_m1, i64 %qp_in

  %lt1 = icmp slt i64 %qp_adj, 1
  %qy0 = select i1 %lt1, i64 1, i64 %qp_adj
  %gt8k = icmp sgt i64 %qy0, 8192
  %qp_y = select i1 %gt8k, i64 8192, i64 %qy0
  %quv0 = mul i64 %qp_y, 3
  %quv1 = ashr i64 %quv0, 1
  %gt16k = icmp sgt i64 %quv1, 16384
  %qp_uv = select i1 %gt16k, i64 16384, i64 %quv1

  store i64 %qp_y, ptr %p32, align 8
  store i64 %qp_uv, ptr %p33, align 8

  ; Unified Energy-Coupled Joint Audio-Visual R-D Quantizer:
  ;   qa = clamp(qp_y * (mean(|ain|) + 256) / 896, 20, 6144)
  ; Maintains constant audio SNR/video-QP Lagrange balance across quiet & loud content!
  %has_aud_in1 = icmp sgt i64 %aud_frames, 0
  %has_aud_in2 = icmp sgt i64 %ch, 0
  %has_aud_in  = and i1 %has_aud_in1, %has_aud_in2
  %af_eff = select i1 %has_aud_in, i64 %aud_frames, i64 0
  %auto_qa0 = icmp sle i64 %aud_qa, 0
  %do_auto_qa = and i1 %auto_qa0, %has_aud_in
  br i1 %do_auto_qa, label %calc_aud_l1, label %use_fixed_qa

calc_aud_l1:
  %p45_q = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %ain_q = load ptr, ptr %p45_q, align 8
  %ns_q  = mul i64 %af_eff, %ch
  br label %l1_loop

l1_loop:
  %l1_i   = phi i64 [ 0, %calc_aud_l1 ], [ %l1_in, %l1_loop ]
  %l1_acc = phi i64 [ 0, %calc_aud_l1 ], [ %l1_an, %l1_loop ]
  %l1_p   = getelementptr inbounds i16, ptr %ain_q, i64 %l1_i
  %l1_v16 = load i16, ptr %l1_p, align 2
  %l1_v64 = sext i16 %l1_v16 to i64
  %l1_neg = icmp slt i64 %l1_v64, 0
  %l1_nv  = sub i64 0, %l1_v64
  %l1_abs = select i1 %l1_neg, i64 %l1_nv, i64 %l1_v64
  %l1_an  = add i64 %l1_acc, %l1_abs
  %l1_in  = add i64 %l1_i, 1
  %l1_ok  = icmp slt i64 %l1_in, %ns_q
  br i1 %l1_ok, label %l1_loop, label %l1_done

l1_done:
  %l1_mean = sdiv i64 %l1_an, %ns_q
  %l1_off  = add i64 %l1_mean, 384
  %qpy_sq  = mul i64 %qp_y, %qp_y
  %qa_num  = mul i64 %qpy_sq, %l1_off
  %qa_j1   = sdiv i64 %qa_num, 983040
  %qa_lo   = icmp slt i64 %qa_j1, 16
  %qa_j2   = select i1 %qa_lo, i64 16, i64 %qa_j1
  %qa_hi   = icmp sgt i64 %qa_j2, 8192
  %qa_auto = select i1 %qa_hi, i64 8192, i64 %qa_j2
  br label %qa_ready

use_fixed_qa:
  %qa_fix = select i1 %auto_qa0, i64 16, i64 %aud_qa
  br label %qa_ready

qa_ready:
  %qa_eff = phi i64 [ %qa_auto, %l1_done ], [ %qa_fix, %use_fixed_qa ]
  %p80_e = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 80
  %p81_e = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 81
  store i64 %af_eff, ptr %p80_e, align 8
  store i64 %qa_eff, ptr %p81_e, align 8

  %is_key_in = icmp eq i64 %frame_type_in, 0
  br i1 %is_key_in, label %adapt_key, label %adapt_inter

adapt_inter:
  %p76_e = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 76
  %psy_e = load ptr, ptr %p76_e, align 8
  %stn_st = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 0
  %sa_need = call i64 @aaa_ff_stn_stage_a(ptr %sy, ptr %psy_e, ptr %flow_u, ptr %flow_v, i64 %pw, i64 %ph, i64 %qp_y, ptr %stn_st)
  %sa_go = icmp ne i64 %sa_need, 0
  br i1 %sa_go, label %stn_par_bc, label %no_stn

stn_par_bc:
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_stn_stage_b, ptr %ctx)
  %stn_res = call i64 @aaa_ff_stn_stage_c(ptr %sy, ptr %psy_e, ptr %flow_u, ptr %flow_v, i64 %pw, i64 %ph, i64 %qp_y, ptr %stn_st)
  %is_sc = icmp eq i64 %stn_res, 2
  %allow_sc = icmp eq i64 %frame_type_in, 2
  %do_sc_key = and i1 %is_sc, %allow_sc
  br i1 %do_sc_key, label %adapt_key, label %check_stn

check_stn:
  store i64 1, ptr %p31, align 8
  %use_stn = icmp eq i64 %stn_res, 1
  br i1 %use_stn, label %do_stn_warp, label %no_stn

do_stn_warp:
  store i64 1, ptr %p52, align 8
  ; Lazy bit-exact D_phi synthesis of prev_y/u/v from z_prev ONLY when STN warp fires!
  %p25_s = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26_s = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27_s = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_load_zprev, ptr %ctx)
  call void @ff_plane_inv(ptr %ctx, ptr %p22, ptr %p25_s, i64 %pw, i64 %ph, i64 %ly)
  call void @ff_plane_inv(ptr %ctx, ptr %p23, ptr %p26_s, i64 %uw, i64 %uh, i64 %luv)
  call void @ff_plane_inv(ptr %ctx, ptr %p24, ptr %p27_s, i64 %uw, i64 %uh, i64 %luv)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_rec_out, ptr %ctx)
  call void @aaa_ctx_swap_ref(ptr %ctx)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_stn_warp, ptr %ctx)
  %rc_stn = alloca %RangeEnc, align 8
  call void @rc_enc_init(ptr %rc_stn, ptr %sbuf, i64 8192)
  call void @aaa_rc_encode_ll(ptr %rc_stn, ptr %flow_u, i64 %stn_fw, i64 %stn_fh)
  call void @aaa_rc_encode_ll(ptr %rc_stn, ptr %flow_v, i64 %stn_fw, i64 %stn_fh)
  %sb = call i64 @rc_enc_finish(ptr %rc_stn)
  store i64 %sb, ptr %p72, align 8
  br label %run_video_fwd

no_stn:
  store i64 1, ptr %p31, align 8
  store i64 0, ptr %p52, align 8
  store i64 0, ptr %p72, align 8
  br label %run_video_fwd

adapt_key:
  store i64 0, ptr %p31, align 8
  call void @aaa_ff_adapt_weights(ptr %sy, ptr %ff_w, i64 %pw, i64 %ph)
  br i1 %has_aud_in, label %adapt_key_aud, label %adapt_key_done
adapt_key_aud:
  %p45_ak = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %ain_ak = load ptr, ptr %p45_ak, align 8
  call void @aaa_av_adapt_audio_weights(ptr %ain_ak, ptr %au_w, i64 %af_eff, i64 %ch)
  br label %adapt_key_done
adapt_key_done:
  store i64 0, ptr %p52, align 8
  store i64 0, ptr %p72, align 8
  br label %run_video_fwd

run_video_fwd:
  %frame_type = load i64, ptr %p31, align 8
  %is_key = icmp eq i64 %frame_type, 0
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %p73e = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74e = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75e = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75
  %cur_stn_f = load i64, ptr %p52, align 8
  %need_w_fwd = icmp ne i64 %cur_stn_f, 0
  br i1 %need_w_fwd, label %enc_warp_fwd, label %enc_cur_fwd

enc_warp_fwd:
  ; Transform continuous STN-warped reference pixels -> Z_ref in z_prev (100% bit-exact with decoder!)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_warp_in, ptr %ctx)
  call void @ff_plane_fwd(ptr %ctx, ptr %p73e, ptr %p25, i64 %pw, i64 %ph, i64 %ly)
  call void @ff_plane_fwd(ptr %ctx, ptr %p74e, ptr %p26, i64 %uw, i64 %uh, i64 %luv)
  call void @ff_plane_fwd(ptr %ctx, ptr %p75e, ptr %p27, i64 %uw, i64 %uh, i64 %luv)
  br label %enc_cur_fwd

enc_cur_fwd:
  ; 1. Full-frame centered Q2 entry + 6/7-level 4-tap cubic learned lifting forward -> Z_cur
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_res_in, ptr %ctx)
  call void @ff_plane_fwd(ptr %ctx, ptr %p22, ptr %p25, i64 %pw, i64 %ph, i64 %ly)
  call void @ff_plane_fwd(ptr %ctx, ptr %p23, ptr %p26, i64 %uw, i64 %uh, i64 %luv)
  call void @ff_plane_fwd(ptr %ctx, ptr %p24, ptr %p27, i64 %uw, i64 %uh, i64 %luv)
  ; 2. 6-way subband-parallel Joint A/V Core + cross-scale latent gate + Range Coder (1-phase w/ av_core_ready & g3_done sync)
  %p_eavrd = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 13
  %p_eg3d  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 14
  %p_eslot = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 15
  store i64 0, ptr %p_eavrd, align 8
  store i64 0, ptr %p_eg3d, align 8
  store i64 0, ptr %p_eslot, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_enc_groups, ptr %ctx)
  ; 3. Zero-copy recurrent latent & prev_src_y swap (saves 32.5 MB memcpy per 4K frame!)
  %zy_cur = load ptr, ptr %p22, align 8
  %zu_cur = load ptr, ptr %p23, align 8
  %zv_cur = load ptr, ptr %p24, align 8
  %zpy_old = load ptr, ptr %p73e, align 8
  %zpu_old = load ptr, ptr %p74e, align 8
  %zpv_old = load ptr, ptr %p75e, align 8
  store ptr %zpy_old, ptr %p22, align 8
  store ptr %zpu_old, ptr %p23, align 8
  store ptr %zpv_old, ptr %p24, align 8
  store ptr %zy_cur,  ptr %p73e, align 8
  store ptr %zu_cur,  ptr %p74e, align 8
  store ptr %zv_cur,  ptr %p75e, align 8
  %p76_sw = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 76
  %psy_old = load ptr, ptr %p76_sw, align 8
  store ptr %psy_old, ptr %p12, align 8
  store ptr %sy,      ptr %p76_sw, align 8

  ; 4. Pack unified Joint A/V payload (Group 3 already fuses LL_Y + Z_A + Y_coarse!)
  %cur_stn = load i64, ptr %p52, align 8
  %stn_b = load i64, ptr %p72, align 8
  br i1 %is_key, label %pack_key_w, label %chk_pack_stn

pack_key_w:
  call ptr @memcpy(ptr %pkt, ptr %ff_w, i64 112)
  br i1 %has_aud_in, label %pack_key_aw, label %calc_mask
pack_key_aw:
  %pkt_aw = getelementptr inbounds i8, ptr %pkt, i64 112
  call ptr @memcpy(ptr %pkt_aw, ptr %au_w, i64 48)
  br label %calc_mask

chk_pack_stn:
  %pack_stn = icmp ne i64 %cur_stn, 0
  br i1 %pack_stn, label %do_pack_stn, label %pack_no_w

do_pack_stn:
  %sb32 = trunc i64 %stn_b to i32
  call void @put_u32(ptr %pkt, i32 %sb32)
  %sdst = getelementptr inbounds i8, ptr %pkt, i64 4
  call ptr @memcpy(ptr %sdst, ptr %sbuf, i64 %stn_b)
  %w_off_stn = add i64 %stn_b, 4
  br label %calc_mask

pack_no_w:
  br label %calc_mask

calc_mask:
  %w_off = phi i64 [ 112, %pack_key_w ], [ 160, %pack_key_aw ], [ %w_off_stn, %do_pack_stn ], [ 0, %pack_no_w ]
  br label %mask_loop

mask_loop:
  %mi = phi i64 [ 0, %calc_mask ], [ %mi_n, %mask_loop ]
  %amask = phi i64 [ 0, %calc_mask ], [ %amask_n, %mask_loop ]
  %acnt = phi i64 [ 0, %calc_mask ], [ %acnt_n, %mask_loop ]
  %mlp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %mi
  %mlen = load i64, ptr %mlp, align 8
  %m_act = icmp sgt i64 %mlen, 0
  %mbit = shl i64 1, %mi
  %am_set = or i64 %amask, %mbit
  %amask_n = select i1 %m_act, i64 %am_set, i64 %amask
  %ac_p1 = add i64 %acnt, 1
  %acnt_n = select i1 %m_act, i64 %ac_p1, i64 %acnt
  %mi_n = add i64 %mi, 1
  %mmore = icmp slt i64 %mi_n, 6
  br i1 %mmore, label %mask_loop, label %pack_tbl

pack_tbl:
  store i64 %amask_n, ptr %p34, align 8
  %tbl_bytes = shl i64 %acnt_n, 2
  %data_start = add i64 %w_off, %tbl_bytes
  br label %pack_g

pack_g:
  %gi = phi i64 [ 0, %pack_tbl ], [ %gi_next, %pack_g_next ]
  %ti_off = phi i64 [ %w_off, %pack_tbl ], [ %ti_off_n, %pack_g_next ]
  %cur_off = phi i64 [ %data_start, %pack_tbl ], [ %next_off, %pack_g_next ]
  %gbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 28, i64 %gi
  %glp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %gi
  %glen = load i64, ptr %glp, align 8
  %g_nz = icmp sgt i64 %glen, 0
  br i1 %g_nz, label %pack_g_copy, label %pack_g_next

pack_g_copy:
  %gbuf = load ptr, ptr %gbp, align 8
  %tp_len = getelementptr inbounds i8, ptr %pkt, i64 %ti_off
  %glen32 = trunc i64 %glen to i32
  call void @put_u32(ptr %tp_len, i32 %glen32)
  %dst_g = getelementptr inbounds i8, ptr %pkt, i64 %cur_off
  call ptr @memcpy(ptr %dst_g, ptr %gbuf, i64 %glen)
  %ti_inc = add i64 %ti_off, 4
  %co_inc = add i64 %cur_off, %glen
  br label %pack_g_next

pack_g_next:
  %ti_off_n = phi i64 [ %ti_inc, %pack_g_copy ], [ %ti_off, %pack_g ]
  %next_off = phi i64 [ %co_inc, %pack_g_copy ], [ %cur_off, %pack_g ]
  %gi_next = add i64 %gi, 1
  %gmore = icmp slt i64 %gi_next, 6
  br i1 %gmore, label %pack_g, label %enc_audio_chk

enc_audio_chk:
  %total_bytes = phi i64 [ %next_off, %pack_g_next ]
  %joint_flag = select i1 %has_aud_in, i16 1, i16 0
  %cksum = call i32 @aaa_checksum32(ptr %pkt, i64 %total_bytes)

  %h0  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 0
  %h1  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 1
  %h2  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 2
  %h3  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 3
  %h4  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 4
  %h5  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 5
  %h7  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 7
  %h8  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 8
  %h9  = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 9
  %h10 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 10
  %h11 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 11
  %h12 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 12
  %h13 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 13
  %h14 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 14

  store i32 1178681665, ptr %h0, align 4  ; "AAAF"
  %fidx32 = trunc i64 %frame_idx to i32
  %ft8    = trunc i64 %frame_type to i8
  %am8    = trunc i64 %amask_n to i8
  %qy16   = trunc i64 %qp_y to i16
  %qp_uv_f = load i64, ptr %p33, align 8
  %quv16  = trunc i64 %qp_uv_f to i16
  store i32 %fidx32, ptr %h1, align 4
  store i8 %ft8, ptr %h2, align 1
  store i8 %am8, ptr %h3, align 1
  store i16 %qy16, ptr %h4, align 2
  store i16 %quv16, ptr %h5, align 2

  %hw0 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 6, i64 0
  %hw1 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 6, i64 1
  %hw2 = getelementptr inbounds %AaaFrameHdr, ptr %hdr_out, i32 0, i32 6, i64 2
  %wv0 = load i16, ptr %ff_w, align 2
  %cv0 = load i32, ptr %ctx_v, align 4
  %ca0 = load i32, ptr %ctx_a, align 4
  %cv0_16 = trunc i32 %cv0 to i16
  %ca0_16 = trunc i32 %ca0 to i16
  store i16 %wv0, ptr %hw0, align 2
  store i16 %cv0_16, ptr %hw1, align 2
  store i16 %ca0_16, ptr %hw2, align 2

  %vb32 = trunc i64 %total_bytes to i32
  %af32 = trunc i64 %af_eff to i32
  %aq16 = trunc i64 %qa_eff to i16
  %tb32 = trunc i64 %total_bytes to i32

  %stn_nz = icmp ne i64 %cur_stn, 0
  %stn_fl = select i1 %stn_nz, i16 2, i16 0
  %hdr_flags = or i16 %joint_flag, %stn_fl

  store i32 %vb32, ptr %h7, align 4
  store i32 %af32, ptr %h8, align 4
  store i16 %aq16, ptr %h9, align 2
  store i16 %hdr_flags, ptr %h10, align 2
  store i32 0, ptr %h11, align 4
  store i32 %cksum, ptr %h12, align 4

  %ng_p = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 6
  %ng_f = load float, ptr %ng_p, align 4
  %ng_m = fmul float %ng_f, 1000.0
  %ng_i = fptosi float %ng_m to i32
  store i32 %ng_i, ptr %h13, align 4
  store i32 %tb32, ptr %h14, align 4
  ret i64 %total_bytes
}

; ---------------------------------------------------------------------------
; Full-Frame Joint Multimodal Audio-Visual Client Decoder (AAA4, ZERO 3x3 CNN!)
; ---------------------------------------------------------------------------
define i32 @aaa_decode_frame(ptr %ctx, ptr %hdr, ptr %payload, float %cur_dec_load) {
entry:
  %h0  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 0
  %h2  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 2
  %h3  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 3
  %h4  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 4
  %h5  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 5
  %h7  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 7
  %h8  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 8
  %h9  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 9
  %h10 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 10
  %h11 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 11
  %h12 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 12
  %h14 = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 14

  %magic = load i32, ptr %h0, align 4
  %ok_m = icmp eq i32 %magic, 1178681665
  br i1 %ok_m, label %verify_ck, label %bad_pkt

verify_ck:
  %tot32 = load i32, ptr %h14, align 4
  %tot64 = zext i32 %tot32 to i64
  %exp_ck = load i32, ptr %h12, align 4
  %got_ck = call i32 @aaa_checksum32(ptr %payload, i64 %tot64)
  %ok_ck = icmp eq i32 %exp_ck, %got_ck
  br i1 %ok_ck, label %setup, label %bad_pkt

bad_pkt:
  ret i32 -1

setup:
  %ft8   = load i8, ptr %h2, align 1
  %am8   = load i8, ptr %h3, align 1
  %qy16  = load i16, ptr %h4, align 2
  %quv16 = load i16, ptr %h5, align 2
  %ft    = zext i8 %ft8 to i64
  %amask = zext i8 %am8 to i64
  %qp_y  = zext i16 %qy16 to i64
  %qp_uv = zext i16 %quv16 to i64

  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p8  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 8
  %p11 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 11
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p32 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 32
  %p33 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 33
  %p34 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 34
  %p39 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 39
  %p52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52
  %p65 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 65
  %p66 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 66
  %p67 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 67
  %p68 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 68

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %tp = load ptr, ptr %p11, align 8
  %ly = load i64, ptr %p65, align 8
  %luv = load i64, ptr %p66, align 8
  %stn_fw = load i64, ptr %p67, align 8
  %stn_fh = load i64, ptr %p68, align 8

  store i64 %ft, ptr %p31, align 8
  store i64 %qp_y, ptr %p32, align 8
  store i64 %qp_uv, ptr %p33, align 8
  store i64 %amask, ptr %p34, align 8
  store ptr %payload, ptr %p39, align 8

  %af32_d = load i32, ptr %h8, align 4
  %aq16_d = load i16, ptr %h9, align 2
  %fl16_d = load i16, ptr %h10, align 2
  %af_d64 = zext i32 %af32_d to i64
  %aq_d64 = zext i16 %aq16_d to i64
  %has_a_fl = and i16 %fl16_d, 1
  %has_aud_d = icmp ne i16 %has_a_fl, 0
  %af_d_eff = select i1 %has_aud_d, i64 %af_d64, i64 0
  %p80_d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 80
  %p81_d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 81
  store i64 %af_d_eff, ptr %p80_d, align 8
  store i64 %aq_d64, ptr %p81_d, align 8

  %ff_w   = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  %au_w_d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  %flow_u = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51, i64 0
  %flow_v = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 70, i64 0
  %is_key = icmp eq i64 %ft, 0
  br i1 %is_key, label %load_weights, label %chk_dec_stn

load_weights:
  call ptr @memcpy(ptr %ff_w, ptr %payload, i64 112)
  store i64 0, ptr %p52, align 8
  br i1 %has_aud_d, label %load_key_aw, label %cnt_mask
load_key_aw:
  %pay_aw = getelementptr inbounds i8, ptr %payload, i64 112
  call ptr @memcpy(ptr %au_w_d, ptr %pay_aw, i64 48)
  br label %cnt_mask

chk_dec_stn:
  %has_stn_b = and i16 %fl16_d, 2
  %has_stn = icmp ne i16 %has_stn_b, 0
  br i1 %has_stn, label %load_stn, label %no_load_w

load_stn:
  store i64 1, ptr %p52, align 8
  %sl32 = call i32 @get_u32(ptr %payload)
  %sl64 = zext i32 %sl32 to i64
  %sptr = getelementptr inbounds i8, ptr %payload, i64 4
  %rc_stn = alloca %RangeDec, align 8
  call void @rc_dec_init(ptr %rc_stn, ptr %sptr, i64 %sl64)
  call void @aaa_rc_decode_ll(ptr %rc_stn, ptr %flow_u, i64 %stn_fw, i64 %stn_fh)
  call void @aaa_rc_decode_ll(ptr %rc_stn, ptr %flow_v, i64 %stn_fw, i64 %stn_fh)
  %w_off_s = add i64 %sl64, 4
  br label %cnt_mask

no_load_w:
  store i64 0, ptr %p52, align 8
  br label %cnt_mask

cnt_mask:
  %w_off = phi i64 [ 112, %load_weights ], [ 160, %load_key_aw ], [ %w_off_s, %load_stn ], [ 0, %no_load_w ]
  br label %cm_loop

cm_loop:
  %ci = phi i64 [ 0, %cnt_mask ], [ %ci_n, %cm_loop ]
  %ac = phi i64 [ 0, %cnt_mask ], [ %ac_n, %cm_loop ]
  %cb = shl i64 1, %ci
  %ca = and i64 %amask, %cb
  %cnz = icmp ne i64 %ca, 0
  %acp = add i64 %ac, 1
  %ac_n = select i1 %cnz, i64 %acp, i64 %ac
  %ci_n = add i64 %ci, 1
  %cmore = icmp slt i64 %ci_n, 6
  br i1 %cmore, label %cm_loop, label %build_offs

build_offs:
  %tbl_sz = shl i64 %ac_n, 2
  %data_start = add i64 %w_off, %tbl_sz
  br label %off_loop

off_loop:
  %gi = phi i64 [ 0, %build_offs ], [ %gi_next, %off_next ]
  %ti = phi i64 [ %w_off, %build_offs ], [ %ti_next, %off_next ]
  %cur_o = phi i64 [ %data_start, %build_offs ], [ %next_o, %off_next ]
  %gop = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 40, i64 %gi
  %glp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %gi
  %gbit = shl i64 1, %gi
  %gact = and i64 %amask, %gbit
  %is_ga = icmp ne i64 %gact, 0
  br i1 %is_ga, label %off_act, label %off_zero

off_act:
  store i64 %cur_o, ptr %gop, align 8
  %tp_len = getelementptr inbounds i8, ptr %payload, i64 %ti
  %gl32 = call i32 @get_u32(ptr %tp_len)
  %gl64 = zext i32 %gl32 to i64
  store i64 %gl64, ptr %glp, align 8
  %ti_a = add i64 %ti, 4
  %co_a = add i64 %cur_o, %gl64
  br label %off_next

off_zero:
  store i64 0, ptr %gop, align 8
  store i64 0, ptr %glp, align 8
  br label %off_next

off_next:
  %ti_next = phi i64 [ %ti_a, %off_act ], [ %ti, %off_zero ]
  %next_o  = phi i64 [ %co_a, %off_act ], [ %cur_o, %off_zero ]
  %gi_next = add i64 %gi, 1
  %gmore = icmp slt i64 %gi_next, 6
  br i1 %gmore, label %off_loop, label %dispatch_video

dispatch_video:
  %p25d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  %p73d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 73
  %p74d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 74
  %p75d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 75

  ; 1. Optional continuous full-frame bilinear STN warp + forward lifting -> Z_ref in z_prev!
  %sm_now = load i64, ptr %p52, align 8
  %do_stn = icmp ne i64 %sm_now, 0
  br i1 %do_stn, label %run_stn_dec, label %run_dec_groups

run_stn_dec:
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_stn_warp, ptr %ctx)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_warp_in, ptr %ctx)
  call void @ff_plane_fwd(ptr %ctx, ptr %p73d, ptr %p25d, i64 %pw, i64 %ph, i64 %ly)
  call void @ff_plane_fwd(ptr %ctx, ptr %p74d, ptr %p26d, i64 %uw, i64 %uh, i64 %luv)
  call void @ff_plane_fwd(ptr %ctx, ptr %p75d, ptr %p27d, i64 %uw, i64 %uh, i64 %luv)
  br label %run_dec_groups

run_dec_groups:
  ; 2. 6-way subband-parallel Joint A/V Core decode (fuses LL_Y + Z_A + Y_coarse + A->V Chroma + L1/L0!)
  %p_davrd = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 13
  %p_dg3d  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 14
  %p_dslot = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 77, i64 15
  store i64 0, ptr %p_davrd, align 8
  store i64 0, ptr %p_dg3d, align 8
  store i64 0, ptr %p_dslot, align 8
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_dec_groups, ptr %ctx)

  ; 3. Save exact reconstructed recurrent latent Z_hat -> z_prev in parallel BEFORE inverse lifting!
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_save_zprev, ptr %ctx)

  ; 4. Exact full-frame 6/7-level 4-tap cubic inverse lifting + pixel reconstruction
  call void @ff_plane_inv(ptr %ctx, ptr %p22, ptr %p25d, i64 %pw, i64 %ph, i64 %ly)
  call void @ff_plane_inv(ptr %ctx, ptr %p23, ptr %p26d, i64 %uw, i64 %uh, i64 %luv)
  call void @ff_plane_inv(ptr %ctx, ptr %p24, ptr %p27d, i64 %uw, i64 %uh, i64 %luv)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_rec_out, ptr %ctx)

  ; 5. Client-local Nash equilibrium self-adaptation (full-frame latent state + Nash beacon, ZERO 3x3 CNN!)
  %ds0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42, i64 0
  %ds1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42, i64 1
  %ds2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42, i64 2
  %ds3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42, i64 3
  %ds4 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 42, i64 4
  %qpf = sitofp i64 %qp_y to float
  store float %qpf, ptr %ds0, align 4
  store float 0.06, ptr %ds1, align 4
  store float %cur_dec_load, ptr %ds2, align 4
  call void @aaa_nash_decoder_step(ptr %ds0)

  %ls_f = load float, ptr %ds3, align 4
  %lg_f = load float, ptr %ds4, align 4
  %ls_i = fptosi float %ls_f to i64
  %lg_i = fptosi float %lg_f to i64
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43
  %p44 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 44
  store i64 %ls_i, ptr %p43, align 8
  store i64 %lg_i, ptr %p44, align 8
  ret i32 0
}

; ---------------------------------------------------------------------------
; Offline File Encoder: YUV420p (+ native PCM16) -> .aaa (AAA3)
; ---------------------------------------------------------------------------
define i32 @aaa_encode_file(
    ptr %in_yuv_path, ptr %out_aaa_path, i64 %w, i64 %h, i64 %fps,
    i64 %init_qp, i64 %threads, ptr %in_pcm_path, i64 %sr, i64 %ch) {
entry:
  %f_in = call ptr @fopen(ptr %in_yuv_path, ptr @.mode_rb)
  %ok_in = icmp ne ptr %f_in, null
  br i1 %ok_in, label %open_out, label %err_open

open_out:
  %f_out = call ptr @fopen(ptr %out_aaa_path, ptr @.mode_wb)
  %ok_out = icmp ne ptr %f_out, null
  br i1 %ok_out, label %open_pcm_chk, label %err_out

err_open:
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

err_out:
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

open_pcm_chk:
  %has_pcm_path = icmp ne ptr %in_pcm_path, null
  br i1 %has_pcm_path, label %do_open_pcm, label %no_pcm

do_open_pcm:
  %fp_pcm = call ptr @fopen(ptr %in_pcm_path, ptr @.mode_rb)
  br label %start_codec

no_pcm:
  br label %start_codec

start_codec:
  %f_pcm = phi ptr [ %fp_pcm, %do_open_pcm ], [ null, %no_pcm ]
  %gop = mul i64 %fps, 2
  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads)

  %shdr = alloca %AaaStreamHdr, align 4
  %s0 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 0
  %s1 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 1
  %s2 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 2
  %s3 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 3
  %s4 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 4
  %s5 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 5
  %s6 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 6
  %s7 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 7
  store i32 910246209, ptr %s0, align 4 ; "AAA6"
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
  store i32 6, ptr %s7, align 4
  call i64 @fwrite(ptr %shdr, i64 1, i64 32, ptr %f_out)

  %ns0 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 0
  %ns2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 2
  %ns3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 3
  %ns5 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 5
  %ns6 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 6
  %iqpf = sitofp i64 %init_qp to float
  store float %iqpf, ptr %ns0, align 4
  %tbpp = fdiv float 1.2, %iqpf
  store float %tbpp, ptr %ns2, align 4

  %fhdr = alloca %AaaFrameHdr, align 4
  %dummy_fb = alloca [16 x float], align 16
  %p45 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %p49 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49
  %ain = load ptr, ptr %p45, align 8
  %pkt = load ptr, ptr %p49, align 8

  %aud_per_frame = sdiv i64 %sr, %fps
  %pixels_per_frame = mul i64 %w, %h
  %pixels_f = sitofp i64 %pixels_per_frame to float
  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double

  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %frame_loop

frame_loop:
  %fidx = phi i64 [ 0, %start_codec ], [ %fidx_next, %frame_done ]
  %tot_bytes = phi i64 [ 32, %start_codec ], [ %tot_bytes_next, %frame_done ]
  %cur_qp = phi i64 [ %init_qp, %start_codec ], [ %next_qp, %frame_done ]

  %got_yuv = call i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %f_in)
  %has_frame = icmp ne i32 %got_yuv, 0
  br i1 %has_frame, label %read_aud_chk, label %done_all

read_aud_chk:
  %has_af = icmp ne ptr %f_pcm, null
  %want_af = icmp sgt i64 %aud_per_frame, 0
  %do_af = and i1 %has_af, %want_af
  br i1 %do_af, label %read_aud, label %no_aud_frame

read_aud:
  %samps_want = mul i64 %aud_per_frame, %ch
  %bytes_want = shl i64 %samps_want, 1
  %got_ab = call i64 @fread(ptr %ain, i64 1, i64 %bytes_want, ptr %f_pcm)
  %got_samps = lshr i64 %got_ab, 1
  %got_af = sdiv i64 %got_samps, %ch
  br label %do_enc

no_aud_frame:
  br label %do_enc

do_enc:
  %af_this = phi i64 [ %got_af, %read_aud ], [ 0, %no_aud_frame ]
  %mod_gop = srem i64 %fidx, %gop
  %is_key = icmp eq i64 %mod_gop, 0
  %ftype = select i1 %is_key, i64 0, i64 1

  %pbytes = call i64 @aaa_encode_frame(ptr %ctx, ptr %fhdr, i64 %fidx, i64 %ftype, i64 %cur_qp, i64 %af_this, i64 24)
  call i64 @fwrite(ptr %fhdr, i64 1, i64 48, ptr %f_out)
  call i64 @fwrite(ptr %pkt, i64 1, i64 %pbytes, ptr %f_out)

  %bits_f = sitofp i64 %pbytes to float
  %bits8 = fmul float %bits_f, 8.0
  %bpp = fdiv float %bits8, %pixels_f
  store float %bpp, ptr %ns3, align 4
  %tn = call double @aaa_now_sec()
  %cn = call double @aaa_cpu_sec()
  %dw = fsub double %tn, %t0
  %dc = fsub double %cn, %c0
  %dw_s = fadd double %dw, 1.000000e-06
  %ld_d0 = fdiv double %dc, %dw_s
  %ld_d  = fdiv double %ld_d0, %hw_cores_d
  %ld_f  = fptrunc double %ld_d to float
  store float %ld_f, ptr %ns5, align 4

  %nash_qp_raw = call i64 @aaa_nash_encoder_step(ptr %ns0, ptr %dummy_fb, i64 0)
  %min_q = sub i64 %init_qp, 2
  %min_q2 = icmp slt i64 %min_q, 2
  %min_q3 = select i1 %min_q2, i64 2, i64 %min_q
  %max_q = add i64 %init_qp, 2
  %c_lo = icmp slt i64 %nash_qp_raw, %min_q3
  %q_c1 = select i1 %c_lo, i64 %min_q3, i64 %nash_qp_raw
  %c_hi = icmp sgt i64 %q_c1, %max_q
  %next_qp = select i1 %c_hi, i64 %max_q, i64 %q_c1
  br label %frame_done

frame_done:
  %pkt_tot = add i64 %pbytes, 48
  %tot_bytes_next = add i64 %tot_bytes, %pkt_tot
  %fidx_next = add i64 %fidx, 1
  br label %frame_loop

done_all:
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  %wall = fsub double %t1, %t0
  %cpu  = fsub double %c1, %c0
  %wall_s = fadd double %wall, 1.000000e-09
  %nf_d = sitofp i64 %fidx to double
  %fps_meas = fdiv double %nf_d, %wall_s
  %fps_d = sitofp i64 %fps to double
  %dur_s = fdiv double %nf_d, %fps_d
  %dur_safe = fadd double %dur_s, 1.000000e-09
  %tb_d = sitofp i64 %tot_bytes to double
  %bits_tot = fmul double %tb_d, 8.0
  %mbps = fdiv double %bits_tot, %dur_safe
  %mbps_m = fdiv double %mbps, 1.000000e+06
  %raw_per_f0 = mul i64 %pixels_per_frame, 3
  %raw_per_f  = lshr i64 %raw_per_f0, 1
  %raw_tot = mul i64 %raw_per_f, %fidx
  %raw_d = sitofp i64 %raw_tot to double
  %tb_safe = fadd double %tb_d, 1.0
  %ratio = fdiv double %raw_d, %tb_safe
  %ld0 = fdiv double %cpu, %wall_s
  %ld1 = fdiv double %ld0, %hw_cores_d
  %load_pct = fmul double %ld1, 100.0
  %gap_f = load float, ptr %ns6, align 4
  %gap_d = fpext float %gap_f to double

  call i32 (ptr, ...) @printf(ptr @.fmt_enc_done, i64 %fidx, i64 %w, i64 %h, i64 %fps, double %fps_meas, double %mbps_m, double %ratio, double %load_pct, double %gap_d)

  call void @aaa_ctx_destroy(ptr %ctx)
  call i32 @fclose(ptr %f_in)
  call i32 @fclose(ptr %f_out)
  %has_fpcm = icmp ne ptr %f_pcm, null
  br i1 %has_fpcm, label %close_pcm, label %ret_ok
close_pcm:
  call i32 @fclose(ptr %f_pcm)
  br label %ret_ok
ret_ok:
  ret i32 0
}

; ---------------------------------------------------------------------------
; Offline File Decoder: .aaa (AAA3) -> YUV420p (+ native PCM16)
; ---------------------------------------------------------------------------
define i32 @aaa_decode_file(ptr %in_aaa_path, ptr %out_yuv_path, i64 %threads, ptr %out_pcm_path) {
entry:
  %f_in = call ptr @fopen(ptr %in_aaa_path, ptr @.mode_rb)
  %ok_in = icmp ne ptr %f_in, null
  br i1 %ok_in, label %read_shdr, label %err_open

err_open:
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

read_shdr:
  %shdr = alloca %AaaStreamHdr, align 4
  %got_s = call i64 @fread(ptr %shdr, i64 1, i64 32, ptr %f_in)
  %ok_s = icmp eq i64 %got_s, 32
  br i1 %ok_s, label %chk_magic, label %err_hdr

chk_magic:
  %s0 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 0
  %magic = load i32, ptr %s0, align 4
  %ok_m = icmp eq i32 %magic, 910246209 ; "AAA6"
  br i1 %ok_m, label %open_out, label %err_hdr

err_hdr:
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_err_hdr)
  ret i32 1

open_out:
  %f_out = call ptr @fopen(ptr %out_yuv_path, ptr @.mode_wb)
  %ok_o = icmp ne ptr %f_out, null
  br i1 %ok_o, label %open_pcm_chk, label %err_o

err_o:
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

open_pcm_chk:
  %has_p = icmp ne ptr %out_pcm_path, null
  br i1 %has_p, label %open_pcm, label %no_pcm

open_pcm:
  %fp_p = call ptr @fopen(ptr %out_pcm_path, ptr @.mode_wb)
  br label %start_dec

no_pcm:
  br label %start_dec

start_dec:
  %f_pcm = phi ptr [ %fp_p, %open_pcm ], [ null, %no_pcm ]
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
  %fhdr = alloca %AaaFrameHdr, align 4
  %p47 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47
  %p49 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49
  %arec = load ptr, ptr %p47, align 8
  %pkt  = load ptr, ptr %p49, align 8

  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double
  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %dec_loop

dec_loop:
  %fidx = phi i64 [ 0, %start_dec ], [ %fidx_next, %frame_done ]
  %got_h = call i64 @fread(ptr %fhdr, i64 1, i64 48, ptr %f_in)
  %ok_h = icmp eq i64 %got_h, 48
  br i1 %ok_h, label %read_pay, label %done_all

read_pay:
  %h8  = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 8
  %h14 = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 14
  %tot32 = load i32, ptr %h14, align 4
  %tot64 = zext i32 %tot32 to i64
  %got_p = call i64 @fread(ptr %pkt, i64 1, i64 %tot64, ptr %f_in)
  %ok_p = icmp eq i64 %got_p, %tot64
  br i1 %ok_p, label %do_dec, label %done_all

do_dec:
  %tn = call double @aaa_now_sec()
  %cn = call double @aaa_cpu_sec()
  %dw = fsub double %tn, %t0
  %dc = fsub double %cn, %c0
  %dw_s = fadd double %dw, 1.000000e-06
  %ld0 = fdiv double %dc, %dw_s
  %ld1 = fdiv double %ld0, %hw_cores_d
  %ld_f = fptrunc double %ld1 to float

  %rc = call i32 @aaa_decode_frame(ptr %ctx, ptr %fhdr, ptr %pkt, float %ld_f)
  %ok_d = icmp eq i32 %rc, 0
  br i1 %ok_d, label %write_out, label %done_all

write_out:
  call void @aaa_ctx_write_yuv_file(ptr %ctx, ptr %f_out)
  call void @aaa_ctx_swap_ref(ptr %ctx)

  %af32 = load i32, ptr %h8, align 4
  %af = zext i32 %af32 to i64
  %has_p_out = icmp ne ptr %f_pcm, null
  %has_af = icmp sgt i64 %af, 0
  %write_a = and i1 %has_p_out, %has_af
  br i1 %write_a, label %do_w_aud, label %frame_done

do_w_aud:
  %ns = mul i64 %af, %ch
  %nb = shl i64 %ns, 1
  call i64 @fwrite(ptr %arec, i64 1, i64 %nb, ptr %f_pcm)
  br label %frame_done

frame_done:
  %fidx_next = add i64 %fidx, 1
  br label %dec_loop

done_all:
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  %wall = fsub double %t1, %t0
  %cpu  = fsub double %c1, %c0
  %wall_s = fadd double %wall, 1.000000e-09
  %nf_d = sitofp i64 %fidx to double
  %fps_meas = fdiv double %nf_d, %wall_s
  %dld0 = fdiv double %cpu, %wall_s
  %dld1 = fdiv double %dld0, %hw_cores_d
  %load_pct = fmul double %dld1, 100.0

  %ff_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  %ff_w1 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 1
  %wv0 = load i16, ptr %ff_w, align 2
  %wv1 = load i16, ptr %ff_w1, align 2
  %w0i = sext i16 %wv0 to i32
  %w1i = sext i16 %wv1 to i32
  %v2a_p = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 32
  %v2a16 = load i16, ptr %v2a_p, align 2
  %v2ai = sext i16 %v2a16 to i32

  call i32 (ptr, ...) @printf(ptr @.fmt_dec_done, i64 %fidx, i64 %w, i64 %h, double %fps_meas, double %load_pct, i32 %w0i, i32 %w1i, i32 %v2ai)

  call void @aaa_ctx_destroy(ptr %ctx)
  call i32 @fclose(ptr %f_in)
  call i32 @fclose(ptr %f_out)
  %has_fpcm = icmp ne ptr %f_pcm, null
  br i1 %has_fpcm, label %close_pcm, label %ret_ok
close_pcm:
  call i32 @fclose(ptr %f_pcm)
  br label %ret_ok
ret_ok:
  ret i32 0
}

; ---------------------------------------------------------------------------
; Zero-Disk-I/O In-Memory 4K 120FPS & CPU-Load Benchmark
; ---------------------------------------------------------------------------
define i32 @aaa_bench_file(ptr %in_yuv_path, i64 %w, i64 %h, i64 %max_frames, i64 %qp, i64 %threads) {
entry:
  %f_in = call ptr @fopen(ptr %in_yuv_path, ptr @.mode_rb)
  %ok_in = icmp ne ptr %f_in, null
  br i1 %ok_in, label %load_raw, label %err_open

err_open:
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

load_raw:
  %px = mul i64 %w, %h
  %fb0 = mul i64 %px, 3
  %fbytes = lshr i64 %fb0, 1
  %raw_sz = mul i64 %fbytes, %max_frames
  %raw_all = call ptr @malloc(i64 %raw_sz)
  %got_bytes = call i64 @fread(ptr %raw_all, i64 1, i64 %raw_sz, ptr %f_in)
  call i32 @fclose(ptr %f_in)
  %nframes = sdiv i64 %got_bytes, %fbytes
  %has_f = icmp sgt i64 %nframes, 0
  br i1 %has_f, label %prep, label %err_f

err_f:
  call void @free(ptr %raw_all)
  ret i32 1

prep:
  %ctx_e = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 30, i64 0, i64 0, i64 60, i64 %threads)
  %ctx_d = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 30, i64 0, i64 0, i64 60, i64 %threads)
  %p10 = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 10
  %actual_thr = load i64, ptr %p10, align 8

  %hdrs = call ptr @calloc(i64 %nframes, i64 48)
  %pkts = call ptr @calloc(i64 %nframes, i64 8)
  %arena_sz = mul i64 %nframes, 4194304
  %arena = call ptr @malloc(i64 %arena_sz)

  %p49e = getelementptr inbounds %AaaCtx, ptr %ctx_e, i32 0, i32 49
  %pkt_e = load ptr, ptr %p49e, align 8

  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double

  %et0 = call double @aaa_now_sec()
  %ec0 = call double @aaa_cpu_sec()
  br label %enc_loop

enc_loop:
  %ei = phi i64 [ 0, %prep ], [ %ei_next, %enc_loop ]
  %aoff = phi i64 [ 0, %prep ], [ %aoff_next, %enc_loop ]
  %enc_bytes = phi i64 [ 0, %prep ], [ %enc_bytes_next, %enc_loop ]
  %roff = mul i64 %ei, %fbytes
  %rptr = getelementptr inbounds i8, ptr %raw_all, i64 %roff
  call void @aaa_ctx_load_yuv_mem(ptr %ctx_e, ptr %rptr)
  %mod60 = srem i64 %ei, 60
  %is_k = icmp eq i64 %mod60, 0
  %ft = select i1 %is_k, i64 0, i64 1
  %hp = getelementptr inbounds %AaaFrameHdr, ptr %hdrs, i64 %ei
  %pb = call i64 @aaa_encode_frame(ptr %ctx_e, ptr %hp, i64 %ei, i64 %ft, i64 %qp, i64 0, i64 0)
  %ap = getelementptr inbounds i8, ptr %arena, i64 %aoff
  call ptr @memcpy(ptr %ap, ptr %pkt_e, i64 %pb)
  %pp = getelementptr inbounds ptr, ptr %pkts, i64 %ei
  store ptr %ap, ptr %pp, align 8
  %aoff_next = add i64 %aoff, %pb
  %enc_bytes_next = add i64 %enc_bytes, %pb
  %ei_next = add i64 %ei, 1
  %emore = icmp slt i64 %ei_next, %nframes
  br i1 %emore, label %enc_loop, label %enc_done

enc_done:
  %et1 = call double @aaa_now_sec()
  %ec1 = call double @aaa_cpu_sec()
  %ewall = fsub double %et1, %et0
  %ecpu  = fsub double %ec1, %ec0
  %ewall_s = fadd double %ewall, 1.000000e-09
  %nf_d = sitofp i64 %nframes to double
  %enc_fps = fdiv double %nf_d, %ewall_s
  %eld0 = fdiv double %ecpu, %ewall_s
  %eld1 = fdiv double %eld0, %hw_cores_d
  %enc_load = fmul double %eld1, 100.0

  %dt0 = call double @aaa_now_sec()
  %dc0 = call double @aaa_cpu_sec()
  br label %dec_loop

dec_loop:
  %di = phi i64 [ 0, %enc_done ], [ %di_next, %dec_loop ]
  %dhp = getelementptr inbounds %AaaFrameHdr, ptr %hdrs, i64 %di
  %dpp = getelementptr inbounds ptr, ptr %pkts, i64 %di
  %dpkt = load ptr, ptr %dpp, align 8
  call i32 @aaa_decode_frame(ptr %ctx_d, ptr %dhp, ptr %dpkt, float 0.15)
  call void @aaa_ctx_swap_ref(ptr %ctx_d)
  %di_next = add i64 %di, 1
  %dmore = icmp slt i64 %di_next, %nframes
  br i1 %dmore, label %dec_loop, label %dec_done

dec_done:
  %dt1 = call double @aaa_now_sec()
  %dc1 = call double @aaa_cpu_sec()
  %dwall = fsub double %dt1, %dt0
  %dcpu  = fsub double %dc1, %dc0
  %dwall_s = fadd double %dwall, 1.000000e-09
  %dec_fps = fdiv double %nf_d, %dwall_s
  %dld0 = fdiv double %dcpu, %dwall_s
  %dld1 = fdiv double %dld0, %hw_cores_d
  %dec_load = fmul double %dld1, 100.0

  %dur30 = fdiv double %nf_d, 30.0
  %eb_d = sitofp i64 %enc_bytes_next to double
  %bits = fmul double %eb_d, 8.0
  %mbps = fdiv double %bits, %dur30
  %mbps_m = fdiv double %mbps, 1.000000e+06
  %raw_tot = mul i64 %fbytes, %nframes
  %raw_d = sitofp i64 %raw_tot to double
  %ratio = fdiv double %raw_d, %eb_d

  call i32 (ptr, ...) @printf(ptr @.fmt_bench, i64 %w, i64 %h, i64 %nframes, i64 %actual_thr, double %enc_fps, double %enc_load, double %dec_fps, double %dec_load, double %mbps_m, double %ratio)

  call void @free(ptr %arena)
  call void @free(ptr %pkts)
  call void @free(ptr %hdrs)
  call void @free(ptr %raw_all)
  call void @aaa_ctx_destroy(ptr %ctx_e)
  call void @aaa_ctx_destroy(ptr %ctx_d)
  ret i32 0
}

; ---------------------------------------------------------------------------
; True CBR Full-Frame Native-Resolution Native-Audio Encoder (Leaky-Bucket VBV)
; Dynamically adapts BOTH video qp [2..4096] AND audio qa [8..8192] so native
; 4K/1080p video + native 44.1/48 kHz audio hit 100k, 250k, 3000K, 10000K CBR!
; ---------------------------------------------------------------------------
define i32 @aaa_encode_cbr_file(
    ptr %in_yuv_path, ptr %out_aaa_path, i64 %w, i64 %h, i64 %fps,
    i64 %target_kbps, i64 %threads, ptr %in_pcm_path, i64 %sr, i64 %ch, i64 %aud_qa_in) {
entry:
  %f_in = call ptr @fopen(ptr %in_yuv_path, ptr @.mode_rb)
  %ok_in = icmp ne ptr %f_in, null
  br i1 %ok_in, label %open_out, label %err_open

err_open:
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

open_out:
  %f_out = call ptr @fopen(ptr %out_aaa_path, ptr @.mode_wb)
  %ok_out = icmp ne ptr %f_out, null
  br i1 %ok_out, label %open_pcm_chk, label %err_out

err_out:
  call i32 @fclose(ptr %f_in)
  call i32 (ptr, ...) @printf(ptr @.fmt_err_open)
  ret i32 1

open_pcm_chk:
  %has_pcm = icmp ne ptr %in_pcm_path, null
  br i1 %has_pcm, label %do_open_pcm, label %no_pcm

do_open_pcm:
  %fp_pcm = call ptr @fopen(ptr %in_pcm_path, ptr @.mode_rb)
  br label %start_codec

no_pcm:
  br label %start_codec

start_codec:
  %f_pcm = phi ptr [ %fp_pcm, %do_open_pcm ], [ null, %no_pcm ]
  %low_br = icmp sle i64 %target_kbps, 500
  %gop_mul = select i1 %low_br, i64 12, i64 3
  %gop = mul i64 %fps, %gop_mul
  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads)

  %auto_aqa = icmp sle i64 %aud_qa_in, 0

  ; Write 32-byte AAA4 stream header
  %shdr = alloca %AaaStreamHdr, align 4
  %s0 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 0
  %s1 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 1
  %s2 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 2
  %s3 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 3
  %s4 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 4
  %s5 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 5
  %s6 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 6
  %s7 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 7
  store i32 910246209, ptr %s0, align 4 ; "AAA6"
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
  store i32 6, ptr %s7, align 4
  call i64 @fwrite(ptr %shdr, i64 1, i64 32, ptr %f_out)

  %fhdr = alloca %AaaFrameHdr, align 4
  %p45 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %p49 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 49
  %ain = load ptr, ptr %p45, align 8
  %pkt = load ptr, ptr %p49, align 8

  %aud_per_frame = sdiv i64 %sr, %fps
  %pixels_per_frame = mul i64 %w, %h
  %pixels_d = sitofp i64 %pixels_per_frame to double
  %fps_d = sitofp i64 %fps to double
  %tk_d = sitofp i64 %target_kbps to double
  %tbps = fmul double %tk_d, 1000.0
  %tgt_bpf = fdiv double %tbps, %fps_d
  %vbv_cap = fmul double %tgt_bpf, 20.0
  %vbv_min = fsub double 0.0, %vbv_cap
  %vbv_max = fmul double %tgt_bpf, 35.0

  ; Unified Joint Audio-Visual CBR Keyframe Bit Target (ONE shared A/V budget — NO arbitrary fixed audio split!)
  %av_bpf0 = fsub double %tgt_bpf, 384.0
  %vb_lo = fcmp olt double %av_bpf0, 400.0
  %vid_bpf = select i1 %vb_lo, double 400.0, double %av_bpf0
  %gop_d = sitofp i64 %gop to double
  %gop_vid_bits = fmul double %vid_bpf, %gop_d
  %k_frac = select i1 %low_br, double 0.068, double 0.09
  %k_bits = fmul double %gop_vid_bits, %k_frac
  %tgt_key_bytes = fdiv double %k_bits, 8.0

  ; Initial unified Joint A/V QP estimate from target bpp
  %bpp_t = fdiv double %tgt_bpf, %pixels_d
  %bpp_s = fadd double %bpp_t, 0.0020
  %iq0 = fdiv double 3.2, %bpp_s
  %iq_lo = fcmp olt double %iq0, 3.0
  %iq1 = select i1 %iq_lo, double 3.0, double %iq0
  %iq_hi = fcmp ogt double %iq1, 1400.0
  %init_qp_d = select i1 %iq_hi, double 1400.0, double %iq1

  ; Stack backup slots for zero-drift keyframe QP refinement (W_v2a+W_a2v[224 x i16] + ctx_a[16 x i32])
  %sav_avw = alloca [224 x i16], align 16
  %sav_ca  = alloca [16 x i32], align 16
  %p12_cbr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p76_cbr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 76
  %avw_ptr = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 32
  %ca_ptr  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 0

  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double
  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %frame_loop

frame_loop:
  %fidx = phi i64 [ 0, %start_codec ], [ %fidx_next, %frame_done ]
  %tot_bytes = phi i64 [ 32, %start_codec ], [ %tot_bytes_next, %frame_done ]
  %qp_d = phi double [ %init_qp_d, %start_codec ], [ %qp_d_next, %frame_done ]
  %vbv = phi double [ 0.0, %start_codec ], [ %vbv_next, %frame_done ]
  %gop_debt = phi double [ 0.0, %start_codec ], [ %gop_debt_next, %frame_done ]
  %amort_pf = phi double [ 0.0, %start_codec ], [ %amort_pf_next, %frame_done ]

  %got_yuv = call i32 @aaa_ctx_read_yuv_file(ptr %ctx, ptr %f_in)
  %has_frame = icmp ne i32 %got_yuv, 0
  br i1 %has_frame, label %read_aud_chk, label %done_all

read_aud_chk:
  %has_af = icmp ne ptr %f_pcm, null
  %want_af = icmp sgt i64 %aud_per_frame, 0
  %do_af = and i1 %has_af, %want_af
  br i1 %do_af, label %read_aud, label %no_aud_frame

read_aud:
  %samps_want = mul i64 %aud_per_frame, %ch
  %bytes_want = shl i64 %samps_want, 1
  %got_ab = call i64 @fread(ptr %ain, i64 1, i64 %bytes_want, ptr %f_pcm)
  %got_samps = lshr i64 %got_ab, 1
  %got_af = sdiv i64 %got_samps, %ch
  br label %do_enc

no_aud_frame:
  br label %do_enc

do_enc:
  %af_this = phi i64 [ %got_af, %read_aud ], [ 0, %no_aud_frame ]
  %mod_gop = srem i64 %fidx, %gop
  %is_key = icmp eq i64 %mod_gop, 0
  %ftype = select i1 %is_key, i64 0, i64 2

  %mod4 = and i64 %fidx, 3
  %is_ref_inter = icmp eq i64 %mod4, 0
  %qp_k0 = fmul double %qp_d, 0.35
  %qp_r0 = fmul double %qp_d, 0.78
  %qp_n0 = fmul double %qp_d, 1.07
  %qp_i0 = select i1 %is_ref_inter, double %qp_r0, double %qp_n0
  %qp_raw = select i1 %is_key, double %qp_k0, double %qp_i0
  %qp_lo_b = fcmp olt double %qp_raw, 1.0
  %qp_c1 = select i1 %qp_lo_b, double 1.0, double %qp_raw
  %qp_hi_b = fcmp ogt double %qp_c1, 8192.0
  %qp_use_d = select i1 %qp_hi_b, double 8192.0, double %qp_c1
  %qp_rnd = fadd double %qp_use_d, 0.5
  %cur_qp = fptosi double %qp_rnd to i64

  %cur_aqa = select i1 %auto_aqa, i64 0, i64 %aud_qa_in

  br i1 %is_key, label %key_refine_prep, label %enc_inter_once

key_refine_prep:
  call ptr @memcpy(ptr %sav_avw, ptr %avw_ptr, i64 448)
  call ptr @memcpy(ptr %sav_ca,  ptr %ca_ptr,  i64 64)
  br label %key_try

key_try:
  %kt_pass = phi i64 [ 0, %key_refine_prep ], [ %kt_pass_n, %key_retry ]
  %kt_qp   = phi i64 [ %cur_qp, %key_refine_prep ], [ %kt_qp_n, %key_retry ]
  %kt_pb = call i64 @aaa_encode_frame(ptr %ctx, ptr %fhdr, i64 %fidx, i64 0, i64 %kt_qp, i64 %af_this, i64 %cur_aqa)
  %kt_can = icmp slt i64 %kt_pass, 2
  br i1 %kt_can, label %key_chk_sz, label %key_accept

key_chk_sz:
  %h7_kv = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 7
  %kv32 = load i32, ptr %h7_kv, align 4
  %kv64 = zext i32 %kv32 to i64
  %kv_d = sitofp i64 %kv64 to double
  %k_lo_t = fmul double %tgt_key_bytes, 0.82
  %k_hi_t = fmul double %tgt_key_bytes, 1.22
  %too_sm = fcmp olt double %kv_d, %k_lo_t
  %too_bg = fcmp ogt double %kv_d, %k_hi_t
  %can_dn = icmp sgt i64 %kt_qp, 1
  %can_up = icmp slt i64 %kt_qp, 4096
  %r_sm = and i1 %too_sm, %can_dn
  %r_bg = and i1 %too_bg, %can_up
  %need_r = or i1 %r_sm, %r_bg
  br i1 %need_r, label %key_retry, label %key_accept

key_retry:
  call ptr @memcpy(ptr %avw_ptr, ptr %sav_avw, i64 448)
  call ptr @memcpy(ptr %ca_ptr,  ptr %sav_ca,  i64 64)
  %sw_sy  = load ptr, ptr %p12_cbr, align 8
  %sw_psy = load ptr, ptr %p76_cbr, align 8
  store ptr %sw_psy, ptr %p12_cbr, align 8
  store ptr %sw_sy,  ptr %p76_cbr, align 8
  %kv_safe = fadd double %kv_d, 100.0
  %k_rat0 = fdiv double %kv_safe, %tgt_key_bytes
  %kr_lo = fcmp olt double %k_rat0, 0.14
  %k_rat1 = select i1 %kr_lo, double 0.14, double %k_rat0
  %kr_hi = fcmp ogt double %k_rat1, 5.0
  %k_rat = select i1 %kr_hi, double 5.0, double %k_rat1
  %kt_qpd = sitofp i64 %kt_qp to double
  %nq0 = fmul double %kt_qpd, %k_rat
  %nq_lo = fcmp olt double %nq0, 1.0
  %nq1 = select i1 %nq_lo, double 1.0, double %nq0
  %nq_hi = fcmp ogt double %nq1, 4096.0
  %nq2 = select i1 %nq_hi, double 4096.0, double %nq1
  %nq_r = fadd double %nq2, 0.5
  %kt_qp_n = fptosi double %nq_r to i64
  %kt_pass_n = add i64 %kt_pass, 1
  br label %key_try

key_accept:
  br label %write_pkt

enc_inter_once:
  %ip_pb = call i64 @aaa_encode_frame(ptr %ctx, ptr %fhdr, i64 %fidx, i64 %ftype, i64 %cur_qp, i64 %af_this, i64 %cur_aqa)
  br label %write_pkt

write_pkt:
  %pbytes = phi i64 [ %kt_pb, %key_accept ], [ %ip_pb, %enc_inter_once ]
  call i64 @fwrite(ptr %fhdr, i64 1, i64 48, ptr %f_out)
  call i64 @fwrite(ptr %pkt, i64 1, i64 %pbytes, ptr %f_out)

  %pkt_tot = add i64 %pbytes, 48
  %fbytes_d = sitofp i64 %pkt_tot to double
  %fbits = fmul double %fbytes_d, 8.0

  %h2_ft = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 2
  %act_ft8 = load i8, ptr %h2_ft, align 1
  %was_key = icmp eq i8 %act_ft8, 0

  %key_exc0 = fsub double %fbits, %tgt_bpf
  %ke_pos = fcmp ogt double %key_exc0, 0.0
  %key_exc = select i1 %ke_pos, double %key_exc0, double 0.0
  %rem_f0 = sub i64 %gop, %mod_gop
  %rem_f1 = sub i64 %rem_f0, 1
  %rem_lt16 = icmp slt i64 %rem_f1, 16
  %rem_f = select i1 %rem_lt16, i64 16, i64 %rem_f1
  %rem_fd = sitofp i64 %rem_f to double

  %debt_k = fadd double %gop_debt, %key_exc
  %amort_k = fdiv double %debt_k, %rem_fd

  %has_debt = fcmp ogt double %gop_debt, 0.0
  %pay_d0 = select i1 %has_debt, double %amort_pf, double 0.0
  %pay_gt = fcmp ogt double %pay_d0, %gop_debt
  %pay_d = select i1 %pay_gt, double %gop_debt, double %pay_d0
  %debt_i = fsub double %gop_debt, %pay_d

  %gop_debt_next = select i1 %was_key, double %debt_k, double %debt_i
  %amort_pf_next = select i1 %was_key, double %amort_k, double %amort_pf

  %tgt_eff0 = fsub double %tgt_bpf, %pay_d
  %te_floor = fmul double %tgt_bpf, 0.50
  %te_lo = fcmp olt double %tgt_eff0, %te_floor
  %tgt_eff = select i1 %te_lo, double %te_floor, double %tgt_eff0

  %delta_b_i = fsub double %fbits, %tgt_eff
  %delta_b = select i1 %was_key, double 0.0, double %delta_b_i
  %vbv0 = fadd double %vbv, %delta_b
  %v_lo = fcmp olt double %vbv0, %vbv_min
  %vbv1 = select i1 %v_lo, double %vbv_min, double %vbv0
  %v_hi = fcmp ogt double %vbv1, %vbv_max
  %vbv_next = select i1 %v_hi, double %vbv_max, double %vbv1

  ; Unified Joint A/V Multiplicative PI QP controller [1 .. 8192]
  %ie0 = fdiv double %delta_b, %tgt_eff
  %ie_lo = fcmp olt double %ie0, -0.5
  %ie1 = select i1 %ie_lo, double -0.5, double %ie0
  %ie_hi = fcmp ogt double %ie1, 0.8
  %ie2 = select i1 %ie_hi, double 0.8, double %ie1
  %ie_eff = select i1 %was_key, double 0.0, double %ie2

  %fr0 = fdiv double %vbv_next, %vbv_cap
  %fr_lo = fcmp olt double %fr0, -0.8
  %fr1 = select i1 %fr_lo, double -0.8, double %fr0
  %fr_hi = fcmp ogt double %fr1, 1.4
  %fr2 = select i1 %fr_hi, double 1.4, double %fr1

  %t1_p = fmul double %ie_eff, 0.16
  %t2_i = fmul double %fr2, 0.28
  %adj0 = fadd double %t1_p, %t2_i
  %mult0 = fadd double 1.0, %adj0
  %m_lo = fcmp olt double %mult0, 0.82
  %mult1 = select i1 %m_lo, double 0.82, double %mult0
  %m_hi = fcmp ogt double %mult1, 1.28
  %mult_i = select i1 %m_hi, double 1.28, double %mult1
  %mult = select i1 %was_key, double 1.0, double %mult_i

  %qn0 = fmul double %qp_d, %mult
  %q_lo = fcmp olt double %qn0, 1.0
  %qn1 = select i1 %q_lo, double 1.0, double %qn0
  %q_hi = fcmp ogt double %qn1, 8192.0
  %qp_d_next = select i1 %q_hi, double 8192.0, double %qn1
  br label %frame_done

frame_done:
  %tot_bytes_next = add i64 %tot_bytes, %pkt_tot
  %fidx_next = add i64 %fidx, 1
  br label %frame_loop

done_all:
  %t1 = call double @aaa_now_sec()
  %c1 = call double @aaa_cpu_sec()
  %wall = fsub double %t1, %t0
  %cpu  = fsub double %c1, %c0
  %wall_s = fadd double %wall, 1.000000e-09
  %nf_d = sitofp i64 %fidx to double
  %fps_meas = fdiv double %nf_d, %wall_s
  %dur_s = fdiv double %nf_d, %fps_d
  %dur_safe = fadd double %dur_s, 1.000000e-09
  %tb_d = sitofp i64 %tot_bytes to double
  %bits_tot = fmul double %tb_d, 8.0
  %bps = fdiv double %bits_tot, %dur_safe
  %kbps = fdiv double %bps, 1000.0

  %raw_pf0 = mul i64 %pixels_per_frame, 3
  %raw_pf  = lshr i64 %raw_pf0, 1
  %raw_tot = mul i64 %raw_pf, %fidx
  %raw_d = sitofp i64 %raw_tot to double
  %tb_safe = fadd double %tb_d, 1.0
  %ratio = fdiv double %raw_d, %tb_safe

  %ld0 = fdiv double %cpu, %wall_s
  %ld1 = fdiv double %ld0, %hw_cores_d
  %load_pct = fmul double %ld1, 100.0
  %final_qp = fptosi double %qp_d to i64

  call i32 (ptr, ...) @printf(ptr @.fmt_cbr_done, i64 %fidx, i64 %w, i64 %h, i64 %fps, i64 %target_kbps, double %kbps, double %ratio, double %fps_meas, double %load_pct, i64 %final_qp)

  call void @aaa_ctx_destroy(ptr %ctx)
  call i32 @fclose(ptr %f_in)
  call i32 @fclose(ptr %f_out)
  %has_fpcm_close = icmp ne ptr %f_pcm, null
  br i1 %has_fpcm_close, label %close_pcm, label %ret_ok

close_pcm:
  call i32 @fclose(ptr %f_pcm)
  br label %ret_ok

ret_ok:
  ret i32 0
}
