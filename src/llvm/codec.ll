; Adaptive Audio-visual Autoencoder (AAA3) — True End-to-End Full-Frame Joint Neural Codec (Pure LLVM IR)
;
; ZERO block splitting, ZERO resizing, ZERO audio resampling, ZERO hybrid classical tools (no DCT/ME/MC/MVs):
;   - Full-Frame 5-Level Learned Convolutional Lifting Video Autoencoder (Y: 5 lvls, UV: 4 lvls)
;   - Online Multi-Scale Lifting Weight Self-Adaptation (@aaa_ff_adapt_weights)
;   - Full-Frame Dilated 3x3 Temporal Convolutional Layer (@aaa_neural_temp_adapt / predict)
;   - Subband-Parallel Continuous Sparse Entropy Coding (4 independent band groups, zero spatial seams!)
;   - Full-Frame 6-Level 1D Joint Audio Autoencoder (@aaa_ff_audio_encode/decode_joint) with shared
;     cross-modal Video LL5 <-> Audio A6 bridge (W_v2a LMS + acoustic salience gate)
;   - Self-Adapting Client 3x3 Post-Synthesis Residual CNN + Multi-Agent Nash Equilibrium Controller

; External pure MLIR full-frame neural kernels
declare void @aaa_ff_init_weights(ptr)
declare void @aaa_ff_adapt_weights(ptr, ptr, i64, i64)
declare void @aaa_ff_residual_in_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_ff_recon_out_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_v_p1(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_v_p2(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_v_p1(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_v_p2(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_ff_quant_subband(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_dequant_subband(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_neural_temp_adapt(ptr, ptr, i64, i64, ptr)
declare void @aaa_neural_temp_predict_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_neural_synth_cnn(ptr, ptr, i64, i64, i64, i64, i64, i64)
declare i64  @aaa_nash_encoder_step(ptr, ptr, i64)
declare void @aaa_nash_decoder_step(ptr)

declare void @aaa_av_extract_video_ctx_ff(ptr, i64, i64, i64, ptr)
declare void @aaa_ff_audio_init_weights(ptr)
declare void @aaa_ff_audio_encode_joint(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @aaa_ff_audio_decode_joint(ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)

; External LLVM IR bitstream & threadpool
%BitWriter = type { ptr, i64, i64, i32, i64 }
%BitReader = type { ptr, i64, i64, i32, i64 }

declare void @bw_init(ptr, ptr, i64)
declare i64  @bw_finish(ptr)
declare void @br_init(ptr, ptr, i64)
declare void @aaa_ff_encode_band_bw(ptr, ptr, i64, i32, i32)
declare i32  @aaa_ff_decode_band_br(ptr, ptr, i64, i32)
declare i64  @aaa_entropy_encode_audio_ff(ptr, ptr, i64, i64, ptr, i64)
declare void @aaa_entropy_decode_audio_ff(ptr, i64, ptr, ptr, i64, i64)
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

; Stream Header (32 bytes): magic = "AAA3" (0x33414141 = 859914561)
%AaaStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }

; Frame Header (48 bytes, exact natural alignment, i16 qp_y/qp_uv up to 4096/8192)
%AaaFrameHdr = type {
  i32,        ; 0 (0):  magic "AAAF" (0x46414141 = 1178681665)
  i32,        ; 1 (4):  frame_idx
  i8,         ; 2 (8):  frame_type (0=Intra Keyframe w/ 80B adapted lifting weights, 1=Temporal)
  i8,         ; 3 (9):  num_groups (always 4)
  i16,        ; 4 (10): qp_y  (2 .. 4096)
  i16,        ; 5 (12): qp_uv (2 .. 8192)
  [3 x i16],  ; 6 (14): telemetry summary [w0_p0h, ctx_v[0], ctx_a[0]]
  i32,        ; 7 (20): video_bytes
  i32,        ; 8 (24): audio_frames
  i16,        ; 9 (28): audio_qa
  i16,        ; 10 (30): flags (bit 0 = joint audio active, bits 1..3 = temporal dilation d)
  i32,        ; 11 (32): audio_bytes
  i32,        ; 12 (36): checksum32
  i32,        ; 13 (40): nash_gap_milli
  i32         ; 14 (44): total_payload_bytes
}

; Full-Frame Joint Audio-Visual Autoencoder Session Context
%AaaCtx = type {
  i64,          ; 0: w (native)
  i64,          ; 1: h (native)
  i64,          ; 2: pad_w (mult of 32)
  i64,          ; 3: pad_h (mult of 32)
  i64,          ; 4: uv_w  (pad_w / 2, mult of 16)
  i64,          ; 5: uv_h  (pad_h / 2, mult of 16)
  i64,          ; 6: fps
  i64,          ; 7: sample_rate (native)
  i64,          ; 8: channels (native)
  i64,          ; 9: gop_size
  i64,          ; 10: num_threads
  ptr,          ; 11: ThreadPool*
  ptr, ptr, ptr, ; 12,13,14: src_y, src_u, src_v
  ptr, ptr, ptr, ; 15,16,17: rec_y, rec_u, rec_v
  ptr, ptr, ptr, ; 18,19,20: prev_y, prev_u, prev_v
  ptr,           ; 21: enh_y (client post-synth CNN output & temporal conv pred scratch)
  ptr, ptr, ptr, ; 22,23,24: z_y, z_u, z_v (full-frame i16 lifting tensors)
  ptr, ptr, ptr, ; 25,26,27: q_y, q_u, q_v (band quantization scratch buffers)
  [6 x ptr],     ; 28: grp_bufs (6 balanced subband groups: HL1, LH1, HH1, Y-L2..5+LL5, U, V)
  [6 x i64],     ; 29: grp_lens
  i64,           ; 30: grp_cap
  i64,           ; 31: cur_frame_type (0=I, 1=Inter)
  i64,           ; 32: cur_qp_y
  i64,           ; 33: cur_qp_uv
  i64,           ; 34: cur_num_groups (always 6)
  [64 x i16],    ; 35: ff_weights (5 levels x 8 Q10 weights)
  [256 x i16],   ; 36: aud_weights (6 levels x 4 lifting + W_v2a[64])
  [16 x i32],    ; 37: ctx_v (shared 8-dim visual context from LL5)
  [16 x i32],    ; 38: ctx_a (shared 8-dim acoustic salience context)
  ptr,           ; 39: dec_video_payload
  [6 x i64],     ; 40: dec_grp_offs
  [16 x float],  ; 41: nash_enc_state
  [16 x float],  ; 42: nash_dec_state
  i64,           ; 43: dec_tau
  i64,           ; 44: dec_strength
  ptr, ptr, ptr, ; 45,46,47: aud_in, aud_res, aud_rec (i16)
  i64,           ; 48: aud_cap_samples
  ptr,           ; 49: pkt_buf
  i64,           ; 50: pkt_cap
  [16 x i16],    ; 51: temp_w (dilated 3x3 temporal conv)
  i64,           ; 52: temp_d
  [64 x i8],     ; 53: aud_band_flags
  ptr,           ; 54: par_z
  i64,           ; 55: par_stride
  i64,           ; 56: par_cur_w
  i64,           ; 57: par_cur_h
  i64,           ; 58: par_p0
  i64,           ; 59: par_p1
  i64,           ; 60: par_u0
  i64,           ; 61: par_u1
  ptr            ; 62: par_tmp
}

@.mode_rb = private unnamed_addr constant [3 x i8] c"rb\00"
@.mode_wb = private unnamed_addr constant [3 x i8] c"wb\00"
@.fmt_enc_done = private unnamed_addr constant [115 x i8] c"AAA3 encode: %lld frames (%lldx%lld @ %lldfps) | %.2f FPS | %.2f Mbps (%.1fx) | CPU load: %.1f%% | Nash gap: %.4f\0A\00"
@.fmt_dec_done = private unnamed_addr constant [91 x i8] c"AAA3 decode: %lld frames (%lldx%lld) | %.2f FPS | CPU load: %.1f%% | FF w0=(%d,%d) v2a=%d\0A\00"
@.fmt_bench = private unnamed_addr constant [122 x i8] c"AAA3 bench (%lldx%lld, %lld frames, %lld thr): ENC %.2f FPS (CPU %.1f%%) | DEC %.2f FPS (CPU %.1f%%) | %.2f Mbps (%.1fx)\0A\00"
@.fmt_err_open = private unnamed_addr constant [33 x i8] c"AAA3 ERROR: failed to open file\0A\00"
@.fmt_err_hdr  = private unnamed_addr constant [37 x i8] c"AAA3 ERROR: invalid AAA3 stream hdr\0A\00"
@.fmt_cbr_done = private unnamed_addr constant [122 x i8] c"AAA3 CBR: %lld frames (%lldx%lld @ %lldfps) | target %lldk -> actual %.1f kbps (%.1fx) | %.1f FPS | CPU %.1f%% | qp=%lld\0A\00"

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

; Perceptual level-scaled subband quantization step (unified for Y 5-lvl and UV 4-lvl)
; Protects coarse LL (<= 128) so 100k/250k native 4K never collapses to flat gray,
; and shifts extra precision into perceptual mid/coarse bands (L3..L5) for higher VMAF!
define i64 @aaa_ff_band_qstep(i64 %qp, i64 %lvl, i64 %num_lvls, i64 %is_hh, i64 %is_ll) {
entry:
  %ll_b = icmp ne i64 %is_ll, 0
  br i1 %ll_b, label %do_ll, label %do_detail

do_ll:
  %q_ll0 = ashr i64 %qp, 4
  %ll_hi = icmp sgt i64 %q_ll0, 384
  %q_ll = select i1 %ll_hi, i64 384, i64 %q_ll0
  br label %clamp

do_detail:
  %d5 = sub i64 5, %num_lvls
  %eff = add i64 %lvl, %d5
  %is0 = icmp eq i64 %eff, 0
  %is1 = icmp eq i64 %eff, 1
  %is2 = icmp eq i64 %eff, 2
  %is3 = icmp eq i64 %eff, 3
  %b0 = mul i64 %qp, 3
  %q3 = mul i64 %qp, 3
  %b1 = ashr i64 %q3, 1
  %q2 = shl i64 %qp, 1
  %b2 = sdiv i64 %q2, 3
  %b3 = sdiv i64 %qp, 3
  %b4 = sdiv i64 %qp, 6
  %s3 = select i1 %is3, i64 %b3, i64 %b4
  %s2 = select i1 %is2, i64 %b2, i64 %s3
  %s1 = select i1 %is1, i64 %b1, i64 %s2
  %base = select i1 %is0, i64 %b0, i64 %s1
  %hh_b = icmp ne i64 %is_hh, 0
  %b3x = mul i64 %base, 3
  %bhh = ashr i64 %b3x, 1
  %q_det = select i1 %hh_b, i64 %bhh, i64 %base
  br label %clamp

clamp:
  %qr = phi i64 [ %q_ll, %do_ll ], [ %q_det, %do_detail ]
  %lt2 = icmp slt i64 %qr, 2
  %c1 = select i1 %lt2, i64 2, i64 %qr
  %gt16k = icmp sgt i64 %c1, 16384
  %c2 = select i1 %gt16k, i64 16384, i64 %c1
  ret i64 %c2
}

; Encode a contiguous range of full-frame subbands [lvl_start .. lvl_end) + optional LL into BitWriter
define internal void @ff_enc_band_range(
    ptr %bw, ptr %z, ptr %q_scr, i64 %pw, i64 %ph,
    i64 %num_lvls, i64 %lvl_start, i64 %lvl_end, i64 %inc_ll, i64 %qp, i32 %is_intra) {
entry:
  br label %loop

loop:
  %l = phi i64 [ %lvl_start, %entry ], [ %l_next, %loop_body ]
  %more = icmp slt i64 %l, %lvl_end
  br i1 %more, label %loop_body, label %chk_ll

loop_body:
  %sh = add i64 %l, 1
  %bw_s = lshr i64 %pw, %sh
  %bh_s = lshr i64 %ph, %sh
  %area = mul i64 %bw_s, %bh_s

  %qs = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 0, i64 0)
  %qs_hh = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 1, i64 0)

  ; HL (x0=bw_s, y0=0)
  %act_hl = call i64 @aaa_ff_quant_subband(ptr %z, ptr %q_scr, i64 %pw, i64 %bw_s, i64 0, i64 %bw_s, i64 %bh_s, i64 %qs)
  %act_hl32 = trunc i64 %act_hl to i32
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %q_scr, i64 %area, i32 %act_hl32, i32 0)

  ; LH (x0=0, y0=bh_s)
  %act_lh = call i64 @aaa_ff_quant_subband(ptr %z, ptr %q_scr, i64 %pw, i64 0, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %qs)
  %act_lh32 = trunc i64 %act_lh to i32
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %q_scr, i64 %area, i32 %act_lh32, i32 0)

  ; HH (x0=bw_s, y0=bh_s)
  %act_hh = call i64 @aaa_ff_quant_subband(ptr %z, ptr %q_scr, i64 %pw, i64 %bw_s, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %qs_hh)
  %act_hh32 = trunc i64 %act_hh to i32
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %q_scr, i64 %area, i32 %act_hh32, i32 0)

  %l_next = add i64 %l, 1
  br label %loop

chk_ll:
  %do_ll = icmp ne i64 %inc_ll, 0
  br i1 %do_ll, label %enc_ll, label %done

enc_ll:
  %llw = lshr i64 %pw, %num_lvls
  %llh = lshr i64 %ph, %num_lvls
  %ll_area = mul i64 %llw, %llh
  %qs_ll = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %num_lvls, i64 %num_lvls, i64 0, i64 1)
  %act_ll = call i64 @aaa_ff_quant_subband(ptr %z, ptr %q_scr, i64 %pw, i64 0, i64 0, i64 %llw, i64 %llh, i64 %qs_ll)
  %act_ll32 = trunc i64 %act_ll to i32
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %q_scr, i64 %ll_area, i32 %act_ll32, i32 %is_intra)
  br label %done

done:
  ret void
}

; Exact mirror decoder for a contiguous range of full-frame subbands
define internal void @ff_dec_band_range(
    ptr %br, ptr %z, ptr %q_scr, i64 %pw, i64 %ph,
    i64 %num_lvls, i64 %lvl_start, i64 %lvl_end, i64 %inc_ll, i64 %qp, i32 %is_intra) {
entry:
  br label %loop

loop:
  %l = phi i64 [ %lvl_start, %entry ], [ %l_next, %loop_body ]
  %more = icmp slt i64 %l, %lvl_end
  br i1 %more, label %loop_body, label %chk_ll

loop_body:
  %sh = add i64 %l, 1
  %bw_s = lshr i64 %pw, %sh
  %bh_s = lshr i64 %ph, %sh
  %area = mul i64 %bw_s, %bh_s

  %qs = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 0, i64 0)
  %qs_hh = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 1, i64 0)

  ; HL
  %act_hl32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_scr, i64 %area, i32 0)
  %act_hl = zext i32 %act_hl32 to i64
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 %bw_s, i64 0, i64 %bw_s, i64 %bh_s, i64 %qs, i64 %act_hl)

  ; LH
  %act_lh32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_scr, i64 %area, i32 0)
  %act_lh = zext i32 %act_lh32 to i64
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 0, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %qs, i64 %act_lh)

  ; HH
  %act_hh32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_scr, i64 %area, i32 0)
  %act_hh = zext i32 %act_hh32 to i64
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 %bw_s, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %qs_hh, i64 %act_hh)

  %l_next = add i64 %l, 1
  br label %loop

chk_ll:
  %do_ll = icmp ne i64 %inc_ll, 0
  br i1 %do_ll, label %dec_ll, label %done

dec_ll:
  %llw = lshr i64 %pw, %num_lvls
  %llh = lshr i64 %ph, %num_lvls
  %ll_area = mul i64 %llw, %llh
  %qs_ll = call i64 @aaa_ff_band_qstep(i64 %qp, i64 %num_lvls, i64 %num_lvls, i64 0, i64 1)
  %act_ll32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %q_scr, i64 %ll_area, i32 %is_intra)
  %act_ll = zext i32 %act_ll32 to i64
  call void @aaa_ff_dequant_subband(ptr %q_scr, ptr %z, i64 %pw, i64 0, i64 0, i64 %llw, i64 %llh, i64 %qs_ll, i64 %act_ll)
  br label %done

done:
  ret void
}

; ---------------------------------------------------------------------------
; ThreadPool Workers (Zero Spatial Block Seams!)
; ---------------------------------------------------------------------------
define internal void @w_ff_temp_pred(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %tw = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51, i64 0
  %p52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52
  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %prev_y = load ptr, ptr %p18, align 8
  %enh_y = load ptr, ptr %p21, align 8
  %td = load i64, ptr %p52, align 8
  %ys0 = mul i64 %tid, %ph
  %ys = sdiv i64 %ys0, %nt
  %t1 = add i64 %tid, 1
  %ye0 = mul i64 %t1, %ph
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_neural_temp_predict_strip(ptr %prev_y, ptr %enh_y, ptr %tw, i64 %pw, i64 %ph, i64 %td, i64 %ys, i64 %ye)
  ret void
}

define internal void @w_ff_res_in(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
  %p12 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 14
  %p18 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 24
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %sy = load ptr, ptr %p12, align 8
  %su = load ptr, ptr %p13, align 8
  %sv = load ptr, ptr %p14, align 8
  %py = load ptr, ptr %p18, align 8
  %pu = load ptr, ptr %p19, align 8
  %pv = load ptr, ptr %p20, align 8
  %ey = load ptr, ptr %p21, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %ft = load i64, ptr %p31, align 8
  %td = load i64, ptr %p52, align 8
  %use_tc = icmp ne i64 %td, 0
  %base_y = select i1 %use_tc, ptr %ey, ptr %py

  %t1 = add i64 %tid, 1
  %ys0 = mul i64 %tid, %ph
  %ys = sdiv i64 %ys0, %nt
  %ye0 = mul i64 %t1, %ph
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_ff_residual_in_strip(ptr %sy, ptr %base_y, ptr %zy, i64 %pw, i64 %ph, i64 %ft, i64 %ys, i64 %ye)

  %uys0 = mul i64 %tid, %uh
  %uys = sdiv i64 %uys0, %nt
  %uye0 = mul i64 %t1, %uh
  %uye = sdiv i64 %uye0, %nt
  call void @aaa_ff_residual_in_strip(ptr %su, ptr %pu, ptr %zu, i64 %uw, i64 %uh, i64 %ft, i64 %uys, i64 %uye)
  call void @aaa_ff_residual_in_strip(ptr %sv, ptr %pv, ptr %zv, i64 %uw, i64 %uh, i64 %ft, i64 %uys, i64 %uye)
  ret void
}

define internal void @w_ff_rec_out(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p4 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 4
  %p5 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 5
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
  %p31 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 31
  %p52 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 52

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %ry = load ptr, ptr %p15, align 8
  %ru = load ptr, ptr %p16, align 8
  %rv = load ptr, ptr %p17, align 8
  %py = load ptr, ptr %p18, align 8
  %pu = load ptr, ptr %p19, align 8
  %pv = load ptr, ptr %p20, align 8
  %ey = load ptr, ptr %p21, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %ft = load i64, ptr %p31, align 8
  %td = load i64, ptr %p52, align 8
  %use_tc = icmp ne i64 %td, 0
  %base_y = select i1 %use_tc, ptr %ey, ptr %py

  %t1 = add i64 %tid, 1
  %ys0 = mul i64 %tid, %ph
  %ys = sdiv i64 %ys0, %nt
  %ye0 = mul i64 %t1, %ph
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_ff_recon_out_strip(ptr %zy, ptr %base_y, ptr %ry, i64 %pw, i64 %ph, i64 %ft, i64 %ys, i64 %ye)

  %uys0 = mul i64 %tid, %uh
  %uys = sdiv i64 %uys0, %nt
  %uye0 = mul i64 %t1, %uh
  %uye = sdiv i64 %uye0, %nt
  call void @aaa_ff_recon_out_strip(ptr %zu, ptr %pu, ptr %ru, i64 %uw, i64 %uh, i64 %ft, i64 %uys, i64 %uye)
  call void @aaa_ff_recon_out_strip(ptr %zv, ptr %pv, ptr %rv, i64 %uw, i64 %uh, i64 %ft, i64 %uys, i64 %uye)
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
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  %z   = load ptr, ptr %p54, align 8
  %tmp = load ptr, ptr %p62, align 8
  %st  = load i64, ptr %p55, align 8
  %cw  = load i64, ptr %p56, align 8
  %ch  = load i64, ptr %p57, align 8
  %p0  = load i64, ptr %p58, align 8
  %p1  = load i64, ptr %p59, align 8
  %m   = lshr i64 %ch, 1
  %is0 = mul i64 %tid, %m
  %is  = sdiv i64 %is0, %nt
  %t1  = add i64 %tid, 1
  %ie0 = mul i64 %t1, %m
  %ie  = sdiv i64 %ie0, %nt
  call void @aaa_ff_fwd_v_p1(ptr %z, ptr %tmp, i64 %st, i64 %cw, i64 %ch, i64 %is, i64 %ie, i64 %p0, i64 %p1)
  ret void
}

define internal void @w_ff_fwd_v_p2(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  %z   = load ptr, ptr %p54, align 8
  %tmp = load ptr, ptr %p62, align 8
  %st  = load i64, ptr %p55, align 8
  %cw  = load i64, ptr %p56, align 8
  %ch  = load i64, ptr %p57, align 8
  %u0  = load i64, ptr %p60, align 8
  %u1  = load i64, ptr %p61, align 8
  %m   = lshr i64 %ch, 1
  %is0 = mul i64 %tid, %m
  %is  = sdiv i64 %is0, %nt
  %t1  = add i64 %tid, 1
  %ie0 = mul i64 %t1, %m
  %ie  = sdiv i64 %ie0, %nt
  call void @aaa_ff_fwd_v_p2(ptr %z, ptr %tmp, i64 %st, i64 %cw, i64 %ch, i64 %is, i64 %ie, i64 %u0, i64 %u1)
  ret void
}

define internal void @w_ff_inv_v_p1(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p54 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 54
  %p55 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 55
  %p56 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 56
  %p57 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 57
  %p60 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 60
  %p61 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 61
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  %z   = load ptr, ptr %p54, align 8
  %tmp = load ptr, ptr %p62, align 8
  %st  = load i64, ptr %p55, align 8
  %cw  = load i64, ptr %p56, align 8
  %ch  = load i64, ptr %p57, align 8
  %u0  = load i64, ptr %p60, align 8
  %u1  = load i64, ptr %p61, align 8
  %m   = lshr i64 %ch, 1
  %is0 = mul i64 %tid, %m
  %is  = sdiv i64 %is0, %nt
  %t1  = add i64 %tid, 1
  %ie0 = mul i64 %t1, %m
  %ie  = sdiv i64 %ie0, %nt
  call void @aaa_ff_inv_v_p1(ptr %z, ptr %tmp, i64 %st, i64 %cw, i64 %ch, i64 %is, i64 %ie, i64 %u0, i64 %u1)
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
  %p62 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 62
  %z   = load ptr, ptr %p54, align 8
  %tmp = load ptr, ptr %p62, align 8
  %st  = load i64, ptr %p55, align 8
  %cw  = load i64, ptr %p56, align 8
  %ch  = load i64, ptr %p57, align 8
  %p0  = load i64, ptr %p58, align 8
  %p1  = load i64, ptr %p59, align 8
  %m   = lshr i64 %ch, 1
  %is0 = mul i64 %tid, %m
  %is  = sdiv i64 %is0, %nt
  %t1  = add i64 %tid, 1
  %ie0 = mul i64 %t1, %m
  %ie  = sdiv i64 %ie0, %nt
  call void @aaa_ff_inv_v_p2(ptr %z, ptr %tmp, i64 %st, i64 %cw, i64 %ch, i64 %is, i64 %ie, i64 %p0, i64 %p1)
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

; 4-way subband-parallel quantize + entropy encode worker (ZERO spatial slices!)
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

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %qy = load ptr, ptr %p25, align 8
  %qu = load ptr, ptr %p26, align 8
  %qv = load ptr, ptr %p27, align 8
  %gcap = load i64, ptr %p30, align 8
  %ft = load i64, ptr %p31, align 8
  %qp_y = load i64, ptr %p32, align 8
  %qp_uv = load i64, ptr %p33, align 8
  %is_i = icmp eq i64 %ft, 0
  %is_i32 = zext i1 %is_i to i32

  %y_area_q0 = mul i64 %pw, %ph
  %y_area_q = lshr i64 %y_area_q0, 2
  %y_a2 = shl i64 %y_area_q, 1
  %y_a3 = add i64 %y_a2, %y_area_q
  %qy_lh1 = getelementptr inbounds i16, ptr %qy, i64 %y_area_q
  %qy_hh1 = getelementptr inbounds i16, ptr %qy, i64 %y_a2
  %qy_rest = getelementptr inbounds i16, ptr %qy, i64 %y_a3
  %hb_w = lshr i64 %pw, 1
  %hb_h = lshr i64 %ph, 1
  %bw = alloca %BitWriter, align 8
  br label %gloop

gloop:
  %g = phi i64 [ %tid, %entry ], [ %g_next, %g_latch ]
  %ok = icmp slt i64 %g, 6
  br i1 %ok, label %g_body, label %done

g_body:
  %gbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 28, i64 %g
  %gbuf = load ptr, ptr %gbp, align 8
  call void @bw_init(ptr %bw, ptr %gbuf, i64 %gcap)
  switch i64 %g, label %g_latch [
    i64 0, label %do_g0
    i64 1, label %do_g1
    i64 2, label %do_g2
    i64 3, label %do_g3
    i64 4, label %do_g4
    i64 5, label %do_g5
  ]

do_g0:
  %qs0 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 5, i64 0, i64 0)
  %a0 = call i64 @aaa_ff_quant_subband(ptr %zy, ptr %qy, i64 %pw, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 %qs0)
  %a0_32 = trunc i64 %a0 to i32
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %qy, i64 %y_area_q, i32 %a0_32, i32 0)
  br label %g_fin

do_g1:
  %qs1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 5, i64 0, i64 0)
  %a1 = call i64 @aaa_ff_quant_subband(ptr %zy, ptr %qy_lh1, i64 %pw, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %qs1)
  %a1_32 = trunc i64 %a1 to i32
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %qy_lh1, i64 %y_area_q, i32 %a1_32, i32 0)
  br label %g_fin

do_g2:
  %qs2 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 5, i64 1, i64 0)
  %a2 = call i64 @aaa_ff_quant_subband(ptr %zy, ptr %qy_hh1, i64 %pw, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %qs2)
  %a2_32 = trunc i64 %a2 to i32
  call void @aaa_ff_encode_band_bw(ptr %bw, ptr %qy_hh1, i64 %y_area_q, i32 %a2_32, i32 0)
  br label %g_fin

do_g3:
  call void @ff_enc_band_range(ptr %bw, ptr %zy, ptr %qy_rest, i64 %pw, i64 %ph, i64 5, i64 1, i64 5, i64 1, i64 %qp_y, i32 %is_i32)
  br label %g_fin

do_g4:
  call void @ff_enc_band_range(ptr %bw, ptr %zu, ptr %qu, i64 %uw, i64 %uh, i64 4, i64 0, i64 4, i64 1, i64 %qp_uv, i32 %is_i32)
  br label %g_fin

do_g5:
  call void @ff_enc_band_range(ptr %bw, ptr %zv, ptr %qv, i64 %uw, i64 %uh, i64 4, i64 0, i64 4, i64 1, i64 %qp_uv, i32 %is_i32)
  br label %g_fin

g_fin:
  %glen = call i64 @bw_finish(ptr %bw)
  %glp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %g
  store i64 %glen, ptr %glp, align 8
  br label %g_latch

g_latch:
  %g_next = add i64 %g, %nt
  br label %gloop

done:
  ret void
}

; 4-way subband-parallel entropy decode + dequantize worker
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

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %qy = load ptr, ptr %p25, align 8
  %qu = load ptr, ptr %p26, align 8
  %qv = load ptr, ptr %p27, align 8
  %ft = load i64, ptr %p31, align 8
  %qp_y = load i64, ptr %p32, align 8
  %qp_uv = load i64, ptr %p33, align 8
  %pay = load ptr, ptr %p39, align 8
  %is_i = icmp eq i64 %ft, 0
  %is_i32 = zext i1 %is_i to i32

  %y_area_q0 = mul i64 %pw, %ph
  %y_area_q = lshr i64 %y_area_q0, 2
  %y_a2 = shl i64 %y_area_q, 1
  %y_a3 = add i64 %y_a2, %y_area_q
  %qy_lh1 = getelementptr inbounds i16, ptr %qy, i64 %y_area_q
  %qy_hh1 = getelementptr inbounds i16, ptr %qy, i64 %y_a2
  %qy_rest = getelementptr inbounds i16, ptr %qy, i64 %y_a3
  %hb_w = lshr i64 %pw, 1
  %hb_h = lshr i64 %ph, 1
  %br = alloca %BitReader, align 8
  br label %gloop

gloop:
  %g = phi i64 [ %tid, %entry ], [ %g_next, %g_latch ]
  %ok = icmp slt i64 %g, 6
  br i1 %ok, label %g_body, label %done

g_body:
  %gop = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 40, i64 %g
  %glp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %g
  %goff = load i64, ptr %gop, align 8
  %glen = load i64, ptr %glp, align 8
  %gptr = getelementptr inbounds i8, ptr %pay, i64 %goff
  call void @br_init(ptr %br, ptr %gptr, i64 %glen)
  switch i64 %g, label %g_latch [
    i64 0, label %do_g0
    i64 1, label %do_g1
    i64 2, label %do_g2
    i64 3, label %do_g3
    i64 4, label %do_g4
    i64 5, label %do_g5
  ]

do_g0:
  %qs0 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 5, i64 0, i64 0)
  %a0_32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %qy, i64 %y_area_q, i32 0)
  %a0 = zext i32 %a0_32 to i64
  call void @aaa_ff_dequant_subband(ptr %qy, ptr %zy, i64 %pw, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 %qs0, i64 %a0)
  br label %g_latch

do_g1:
  %qs1 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 5, i64 0, i64 0)
  %a1_32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %qy_lh1, i64 %y_area_q, i32 0)
  %a1 = zext i32 %a1_32 to i64
  call void @aaa_ff_dequant_subband(ptr %qy_lh1, ptr %zy, i64 %pw, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %qs1, i64 %a1)
  br label %g_latch

do_g2:
  %qs2 = call i64 @aaa_ff_band_qstep(i64 %qp_y, i64 0, i64 5, i64 1, i64 0)
  %a2_32 = call i32 @aaa_ff_decode_band_br(ptr %br, ptr %qy_hh1, i64 %y_area_q, i32 0)
  %a2 = zext i32 %a2_32 to i64
  call void @aaa_ff_dequant_subband(ptr %qy_hh1, ptr %zy, i64 %pw, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %qs2, i64 %a2)
  br label %g_latch

do_g3:
  call void @ff_dec_band_range(ptr %br, ptr %zy, ptr %qy_rest, i64 %pw, i64 %ph, i64 5, i64 1, i64 5, i64 1, i64 %qp_y, i32 %is_i32)
  br label %g_latch

do_g4:
  call void @ff_dec_band_range(ptr %br, ptr %zu, ptr %qu, i64 %uw, i64 %uh, i64 4, i64 0, i64 4, i64 1, i64 %qp_uv, i32 %is_i32)
  br label %g_latch

do_g5:
  call void @ff_dec_band_range(ptr %br, ptr %zv, ptr %qv, i64 %uw, i64 %uh, i64 4, i64 0, i64 4, i64 1, i64 %qp_uv, i32 %is_i32)
  br label %g_latch

g_latch:
  %g_next = add i64 %g, %nt
  br label %gloop

done:
  ret void
}

; Client post-synthesis 3x3 CNN worker
define internal void @w_neural_cnn(i64 %tid, i64 %nt, ptr %ctx) {
entry:
  %p2  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 3
  %p15 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 15
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43
  %p44 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 44
  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %ry = load ptr, ptr %p15, align 8
  %ey = load ptr, ptr %p21, align 8
  %tau = load i64, ptr %p43, align 8
  %str = load i64, ptr %p44, align 8
  %ys0 = mul i64 %tid, %ph
  %ys = sdiv i64 %ys0, %nt
  %t1 = add i64 %tid, 1
  %ye0 = mul i64 %t1, %ph
  %ye = sdiv i64 %ye0, %nt
  call void @aaa_neural_synth_cnn(ptr %ry, ptr %ey, i64 %pw, i64 %ph, i64 %tau, i64 %str, i64 %ys, i64 %ye)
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

  ; Pad internally to mult of 32 (5 Y lifting levels, 4 UV lifting levels) — ZERO resizing!
  %w31 = add i64 %w, 31
  %pad_w = and i64 %w31, -32
  %h31 = add i64 %h, 31
  %pad_h = and i64 %h31, -32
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

  ; Full-frame lifting tensors (i16) + full-size scratch buffers (zero-copy swap on Level 0!)
  %zy = call ptr @calloc(i64 %y_sz, i64 2)
  %zu = call ptr @calloc(i64 %uv_sz, i64 2)
  %zv = call ptr @calloc(i64 %uv_sz, i64 2)
  %qy = call ptr @calloc(i64 %y_sz, i64 2)
  %qu = call ptr @calloc(i64 %uv_sz, i64 2)
  %qv = call ptr @calloc(i64 %uv_sz, i64 2)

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
  ; Initialize full-frame video lifting weights & 6-level audio lifting weights + W_v2a
  %ff_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  call void @aaa_ff_init_weights(ptr %ff_w)
  %au_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  call void @aaa_ff_audio_init_weights(ptr %au_w)

  ; Audio buffers (up to 4096 frames x 8 ch = 32768 i16 samples)
  %acap = add i64 32768, 0
  %ain  = call ptr @calloc(i64 %acap, i64 2)
  %ares = call ptr @calloc(i64 %acap, i64 2)
  %arec = call ptr @calloc(i64 %acap, i64 2)
  %p45 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46
  %p47 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47
  %p48 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 48
  store ptr %ain, ptr %p45, align 8
  store ptr %ares, ptr %p46, align 8
  store ptr %arec, ptr %p47, align 8
  store i64 %acap, ptr %p48, align 8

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
  br label %rloop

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
  %p21 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 21
  %p44 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 44
  %w  = load i64, ptr %p0, align 8
  %h  = load i64, ptr %p1, align 8
  %pw = load i64, ptr %p2, align 8
  %uw = load i64, ptr %p4, align 8
  %ry = load ptr, ptr %p15, align 8
  %ru = load ptr, ptr %p16, align 8
  %rv = load ptr, ptr %p17, align 8
  %ey = load ptr, ptr %p21, align 8
  %str = load i64, ptr %p44, align 8
  %use_enh = icmp sgt i64 %str, 0
  %out_y = select i1 %use_enh, ptr %ey, ptr %ry
  %w2 = lshr i64 %w, 1
  %h2 = lshr i64 %h, 1
  call void @write_plane_file(ptr %out_y, ptr %fp, i64 %w, i64 %h, i64 %pw)
  call void @write_plane_file(ptr %ru, ptr %fp, i64 %w2, i64 %h2, i64 %uw)
  call void @write_plane_file(ptr %rv, ptr %fp, i64 %w2, i64 %h2, i64 %uw)
  ret void
}

; ---------------------------------------------------------------------------
; Full-Frame Joint Multimodal Audio-Visual Frame Encoder (AAA3)
; ---------------------------------------------------------------------------
define i64 @aaa_encode_frame(
    ptr %ctx, ptr %hdr_out, i64 %frame_idx, i64 %frame_type,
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

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %ch = load i64, ptr %p8, align 8
  %tp = load ptr, ptr %p11, align 8
  %sy = load ptr, ptr %p12, align 8
  %py = load ptr, ptr %p18, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8
  %pkt = load ptr, ptr %p49, align 8
  %pcap = load i64, ptr %p50, align 8

  %ff_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  %au_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  %ctx_v = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 0
  %ctx_a = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 0
  %temp_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51, i64 0
  %aud_fl = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 53, i64 0

  ; Cross-Modal Audio->Video Salience Gate (audio onset sharpens visual QP slightly)
  %ca1_p = getelementptr inbounds i32, ptr %ctx_a, i64 1
  %aud_delta = load i32, ptr %ca1_p, align 4
  %onset = icmp sgt i32 %aud_delta, 1600
  %qp_low = icmp slt i64 %qp_in, 64
  %do_sharp = and i1 %onset, %qp_low
  %qp_m1 = sub i64 %qp_in, 1
  %qp_adj = select i1 %do_sharp, i64 %qp_m1, i64 %qp_in

  %lt2 = icmp slt i64 %qp_adj, 2
  %qy0 = select i1 %lt2, i64 2, i64 %qp_adj
  %gt4k = icmp sgt i64 %qy0, 6144
  %qp_y = select i1 %gt4k, i64 6144, i64 %qy0
  %quv0 = mul i64 %qp_y, 3
  %quv1 = ashr i64 %quv0, 1
  %gt8k = icmp sgt i64 %quv1, 12288
  %qp_uv = select i1 %gt8k, i64 12288, i64 %quv1

  store i64 %frame_type, ptr %p31, align 8
  store i64 %qp_y, ptr %p32, align 8
  store i64 %qp_uv, ptr %p33, align 8
  store i64 6, ptr %p34, align 8

  %is_key = icmp eq i64 %frame_type, 0
  br i1 %is_key, label %adapt_key, label %adapt_inter

adapt_key:
  call void @aaa_ff_adapt_weights(ptr %sy, ptr %ff_w, i64 %pw, i64 %ph)
  store i64 0, ptr %p52, align 8
  br label %run_video_fwd

adapt_inter:
  %td = call i64 @aaa_neural_temp_adapt(ptr %sy, ptr %py, i64 %pw, i64 %ph, ptr %temp_w)
  store i64 %td, ptr %p52, align 8
  %has_tc = icmp ne i64 %td, 0
  br i1 %has_tc, label %do_tc_pred, label %run_video_fwd

do_tc_pred:
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_temp_pred, ptr %ctx)
  br label %run_video_fwd

run_video_fwd:
  %p25 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  ; 1. Full-frame Q2 residual entry (parallel strips)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_res_in, ptr %ctx)
  ; 2. Full-frame continuous multi-level learned lifting forward (row-streaming L0 + L2-hot L1..4)
  call void @ff_plane_fwd(ptr %ctx, ptr %p22, ptr %p25, i64 %pw, i64 %ph, i64 5)
  call void @ff_plane_fwd(ptr %ctx, ptr %p23, ptr %p26, i64 %uw, i64 %uh, i64 4)
  call void @ff_plane_fwd(ptr %ctx, ptr %p24, ptr %p27, i64 %uw, i64 %uh, i64 4)
  ; 3. 6-way subband-parallel perceptual quantize + sparse entropy encode
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_enc_groups, ptr %ctx)
  ; 4. Extract 8-dim shared visual context e_V from quantized/dequantized Y LL5 (reload zy after swap!)
  %zy_cur = load ptr, ptr %p22, align 8
  %llw_y = lshr i64 %pw, 5
  %llh_y = lshr i64 %ph, 5
  call void @aaa_av_extract_video_ctx_ff(ptr %zy_cur, i64 %pw, i64 %llw_y, i64 %llh_y, ptr %ctx_v)
  ; 5. Exact inverse full-frame lifting + pixel recon (maintains 0-drift encoder reference!)
  call void @ff_plane_inv(ptr %ctx, ptr %p22, ptr %p25, i64 %pw, i64 %ph, i64 5)
  call void @ff_plane_inv(ptr %ctx, ptr %p23, ptr %p26, i64 %uw, i64 %uh, i64 4)
  call void @ff_plane_inv(ptr %ctx, ptr %p24, ptr %p27, i64 %uw, i64 %uh, i64 4)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_rec_out, ptr %ctx)

  ; 6. Pack video payload: [optional 80B ff_w OR 20B temp_w] + [4 x u32 group lens] + [groups 0..3]
  %cur_td = load i64, ptr %p52, align 8
  br i1 %is_key, label %pack_key_w, label %chk_pack_tc

pack_key_w:
  call ptr @memcpy(ptr %pkt, ptr %ff_w, i64 80)
  br label %pack_tbl

chk_pack_tc:
  %pack_tc = icmp ne i64 %cur_td, 0
  br i1 %pack_tc, label %do_pack_tc, label %pack_no_w

do_pack_tc:
  call ptr @memcpy(ptr %pkt, ptr %temp_w, i64 20)
  br label %pack_tbl

pack_no_w:
  br label %pack_tbl

pack_tbl:
  %w_off = phi i64 [ 80, %pack_key_w ], [ 20, %do_pack_tc ], [ 0, %pack_no_w ]
  %data_start = add i64 %w_off, 24
  br label %pack_g

pack_g:
  %gi = phi i64 [ 0, %pack_tbl ], [ %gi_next, %pack_g ]
  %cur_off = phi i64 [ %data_start, %pack_tbl ], [ %next_off, %pack_g ]
  %gbp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 28, i64 %gi
  %glp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %gi
  %gbuf = load ptr, ptr %gbp, align 8
  %glen = load i64, ptr %glp, align 8
  %to0 = shl i64 %gi, 2
  %to = add i64 %w_off, %to0
  %tp_len = getelementptr inbounds i8, ptr %pkt, i64 %to
  %glen32 = trunc i64 %glen to i32
  call void @put_u32(ptr %tp_len, i32 %glen32)
  %dst_g = getelementptr inbounds i8, ptr %pkt, i64 %cur_off
  call ptr @memcpy(ptr %dst_g, ptr %gbuf, i64 %glen)
  %next_off = add i64 %cur_off, %glen
  %gi_next = add i64 %gi, 1
  %gmore = icmp slt i64 %gi_next, 6
  br i1 %gmore, label %pack_g, label %enc_audio_chk

enc_audio_chk:
  %video_bytes = phi i64 [ %next_off, %pack_g ]
  %has_aud = icmp sgt i64 %aud_frames, 0
  %has_ch  = icmp sgt i64 %ch, 0
  %do_aud  = and i1 %has_aud, %has_ch
  br i1 %do_aud, label %do_enc_aud, label %no_aud

do_enc_aud:
  %p45 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 45
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46
  %p47 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47
  %ain  = load ptr, ptr %p45, align 8
  %ares = load ptr, ptr %p46, align 8
  %arec = load ptr, ptr %p47, align 8

  call void @aaa_ff_audio_encode_joint(ptr %ain, ptr %ares, ptr %arec, ptr %aud_fl, ptr %au_w, ptr %ctx_v, ptr %ctx_a, i64 %aud_frames, i64 %ch, i64 %aud_qa)
  %aud_dst = getelementptr inbounds i8, ptr %pkt, i64 %video_bytes
  %aud_cap = sub i64 %pcap, %video_bytes
  %ab = call i64 @aaa_entropy_encode_audio_ff(ptr %ares, ptr %aud_fl, i64 %aud_frames, i64 %ch, ptr %aud_dst, i64 %aud_cap)
  br label %finish_hdr

no_aud:
  br label %finish_hdr

finish_hdr:
  %aud_bytes = phi i64 [ %ab, %do_enc_aud ], [ 0, %no_aud ]
  %joint_flag = phi i16 [ 1, %do_enc_aud ], [ 0, %no_aud ]
  %total_bytes = add i64 %video_bytes, %aud_bytes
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
  %qy16   = trunc i64 %qp_y to i16
  %quv16  = trunc i64 %qp_uv to i16
  store i32 %fidx32, ptr %h1, align 4
  store i8 %ft8, ptr %h2, align 1
  store i8 6, ptr %h3, align 1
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

  %vb32 = trunc i64 %video_bytes to i32
  %af32 = trunc i64 %aud_frames to i32
  %aq16 = trunc i64 %aud_qa to i16
  %ab32 = trunc i64 %aud_bytes to i32
  %tb32 = trunc i64 %total_bytes to i32

  %is_d1 = icmp eq i64 %cur_td, 1
  %is_d2 = icmp eq i64 %cur_td, 2
  %is_d4 = icmp eq i64 %cur_td, 4
  %is_d8 = icmp eq i64 %cur_td, 8
  %dc0 = select i1 %is_d8, i16 8, i16 0
  %dc1 = select i1 %is_d4, i16 6, i16 %dc0
  %dc2 = select i1 %is_d2, i16 4, i16 %dc1
  %dc3 = select i1 %is_d1, i16 2, i16 %dc2
  %hdr_flags = or i16 %joint_flag, %dc3

  store i32 %vb32, ptr %h7, align 4
  store i32 %af32, ptr %h8, align 4
  store i16 %aq16, ptr %h9, align 2
  store i16 %hdr_flags, ptr %h10, align 2
  store i32 %ab32, ptr %h11, align 4
  store i32 %cksum, ptr %h12, align 4

  %ng_p = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 41, i64 6
  %ng_f = load float, ptr %ng_p, align 4
  %ng_m = fmul float %ng_f, 1000.0
  %ng_i = fptosi float %ng_m to i32
  store i32 %ng_i, ptr %h13, align 4
  store i32 %tb32, ptr %h14, align 4

  call void @aaa_ctx_swap_ref(ptr %ctx)
  ret i64 %total_bytes
}

; ---------------------------------------------------------------------------
; Full-Frame Joint Multimodal Audio-Visual Client Decoder (AAA3)
; ---------------------------------------------------------------------------
define i32 @aaa_decode_frame(ptr %ctx, ptr %hdr, ptr %payload, float %cur_dec_load) {
entry:
  %h0  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 0
  %h2  = getelementptr inbounds %AaaFrameHdr, ptr %hdr, i32 0, i32 2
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
  %qy16  = load i16, ptr %h4, align 2
  %quv16 = load i16, ptr %h5, align 2
  %ft    = zext i8 %ft8 to i64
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

  %pw = load i64, ptr %p2, align 8
  %ph = load i64, ptr %p3, align 8
  %uw = load i64, ptr %p4, align 8
  %uh = load i64, ptr %p5, align 8
  %tp = load ptr, ptr %p11, align 8
  %zy = load ptr, ptr %p22, align 8
  %zu = load ptr, ptr %p23, align 8
  %zv = load ptr, ptr %p24, align 8

  store i64 %ft, ptr %p31, align 8
  store i64 %qp_y, ptr %p32, align 8
  store i64 %qp_uv, ptr %p33, align 8
  store i64 6, ptr %p34, align 8
  store ptr %payload, ptr %p39, align 8

  %ff_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 35, i64 0
  %temp_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 51, i64 0
  %is_key = icmp eq i64 %ft, 0
  br i1 %is_key, label %load_weights, label %chk_dec_tc

load_weights:
  call ptr @memcpy(ptr %ff_w, ptr %payload, i64 80)
  store i64 0, ptr %p52, align 8
  br label %build_offs

chk_dec_tc:
  %fl16 = load i16, ptr %h10, align 2
  %fl_sh = lshr i16 %fl16, 1
  %dcode = and i16 %fl_sh, 7
  %has_d = icmp ne i16 %dcode, 0
  br i1 %has_d, label %load_tc_w, label %no_load_w

load_tc_w:
  %dc_1 = icmp eq i16 %dcode, 1
  %dc_2 = icmp eq i16 %dcode, 2
  %dc_3 = icmp eq i16 %dcode, 3
  %td_48 = select i1 %dc_3, i64 4, i64 8
  %td_248 = select i1 %dc_2, i64 2, i64 %td_48
  %td_dec = select i1 %dc_1, i64 1, i64 %td_248
  store i64 %td_dec, ptr %p52, align 8
  call ptr @memcpy(ptr %temp_w, ptr %payload, i64 20)
  br label %build_offs

no_load_w:
  store i64 0, ptr %p52, align 8
  br label %build_offs

build_offs:
  %w_off = phi i64 [ 80, %load_weights ], [ 20, %load_tc_w ], [ 0, %no_load_w ]
  %data_start = add i64 %w_off, 24
  br label %off_loop

off_loop:
  %gi = phi i64 [ 0, %build_offs ], [ %gi_next, %off_loop ]
  %cur_o = phi i64 [ %data_start, %build_offs ], [ %next_o, %off_loop ]
  %gop = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 40, i64 %gi
  %glp = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 29, i64 %gi
  store i64 %cur_o, ptr %gop, align 8
  %to0 = shl i64 %gi, 2
  %to = add i64 %w_off, %to0
  %tp_len = getelementptr inbounds i8, ptr %payload, i64 %to
  %gl32 = call i32 @get_u32(ptr %tp_len)
  %gl64 = zext i32 %gl32 to i64
  store i64 %gl64, ptr %glp, align 8
  %next_o = add i64 %cur_o, %gl64
  %gi_next = add i64 %gi, 1
  %gmore = icmp slt i64 %gi_next, 6
  br i1 %gmore, label %off_loop, label %dispatch_video

dispatch_video:
  ; 1. 4-way subband-parallel entropy decode + dequantize
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_dec_groups, ptr %ctx)

  ; 2. Extract identical 8-dim visual context e_V from Y LL5 BEFORE inverse lifting!
  %ctx_v = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 37, i64 0
  %llw_y = lshr i64 %pw, 5
  %llh_y = lshr i64 %ph, 5
  call void @aaa_av_extract_video_ctx_ff(ptr %zy, i64 %pw, i64 %llw_y, i64 %llh_y, ptr %ctx_v)

  ; 3. Optional temporal dilated conv prediction into enh_y
  %td_now = load i64, ptr %p52, align 8
  %do_tc = icmp ne i64 %td_now, 0
  br i1 %do_tc, label %run_tc_dec, label %run_inv

run_tc_dec:
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_temp_pred, ptr %ctx)
  br label %run_inv

run_inv:
  %p25d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 25
  %p26d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 26
  %p27d = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 27
  ; 4. Exact full-frame inverse lifting + pixel reconstruction (row-streaming L0!)
  call void @ff_plane_inv(ptr %ctx, ptr %p22, ptr %p25d, i64 %pw, i64 %ph, i64 5)
  call void @ff_plane_inv(ptr %ctx, ptr %p23, ptr %p26d, i64 %uw, i64 %uh, i64 4)
  call void @ff_plane_inv(ptr %ctx, ptr %p24, ptr %p27d, i64 %uw, i64 %uh, i64 4)
  call void @aaa_tp_run(ptr %tp, ptr @w_ff_rec_out, ptr %ctx)

  ; 5. Client-local Nash self-adaptation of 3x3 post-synthesis residual CNN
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

  %tau_f = load float, ptr %ds3, align 4
  %str_f = load float, ptr %ds4, align 4
  %tau_i = fptosi float %tau_f to i64
  %str_i = fptosi float %str_f to i64
  %p43 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 43
  %p44 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 44
  store i64 %tau_i, ptr %p43, align 8
  store i64 %str_i, ptr %p44, align 8

  %do_enh = icmp sgt i64 %str_i, 0
  br i1 %do_enh, label %run_enh, label %dec_audio

run_enh:
  call void @aaa_tp_run(ptr %tp, ptr @w_neural_cnn, ptr %ctx)
  br label %dec_audio

dec_audio:
  %af32 = load i32, ptr %h8, align 4
  %af = zext i32 %af32 to i64
  %has_aud = icmp sgt i64 %af, 0
  br i1 %has_aud, label %do_dec_aud, label %finish_frame

do_dec_aud:
  %ch = load i64, ptr %p8, align 8
  %au_w = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 0
  %ctx_a = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 38, i64 0
  %aud_fl = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 53, i64 0
  %p46 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 46
  %p47 = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 47

  %vb32 = load i32, ptr %h7, align 4
  %vb = zext i32 %vb32 to i64
  %ab32 = load i32, ptr %h11, align 4
  %ab = zext i32 %ab32 to i64
  %aq16 = load i16, ptr %h9, align 2
  %aqa = zext i16 %aq16 to i64
  %ares = load ptr, ptr %p46, align 8
  %arec = load ptr, ptr %p47, align 8

  %aud_src = getelementptr inbounds i8, ptr %payload, i64 %vb
  call void @aaa_entropy_decode_audio_ff(ptr %aud_src, i64 %ab, ptr %ares, ptr %aud_fl, i64 %af, i64 %ch)
  call void @aaa_ff_audio_decode_joint(ptr %ares, ptr %arec, ptr %aud_fl, ptr %au_w, ptr %ctx_v, ptr %ctx_a, i64 %af, i64 %ch, i64 %aqa)
  br label %finish_frame

finish_frame:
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
  store i32 859914561, ptr %s0, align 4 ; "AAA3"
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
  store i32 3, ptr %s7, align 4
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
  %ok_m = icmp eq i32 %magic, 859914561 ; "AAA3"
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
  %v2a_p = getelementptr inbounds %AaaCtx, ptr %ctx, i32 0, i32 36, i64 128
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
  %gop_mul = select i1 %low_br, i64 5, i64 3
  %gop = mul i64 %fps, %gop_mul
  %ctx = call ptr @aaa_ctx_create(i64 %w, i64 %h, i64 %fps, i64 %sr, i64 %ch, i64 %gop, i64 %threads)

  %auto_aqa = icmp sle i64 %aud_qa_in, 0

  ; Write 32-byte AAA3 stream header
  %shdr = alloca %AaaStreamHdr, align 4
  %s0 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 0
  %s1 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 1
  %s2 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 2
  %s3 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 3
  %s4 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 4
  %s5 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 5
  %s6 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 6
  %s7 = getelementptr inbounds %AaaStreamHdr, ptr %shdr, i32 0, i32 7
  store i32 859914561, ptr %s0, align 4 ; "AAA3"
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
  store i32 3, ptr %s7, align 4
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
  %vbv_cap = fmul double %tgt_bpf, 14.0
  %vbv_min = fsub double 0.0, %vbv_cap
  %vbv_max = fmul double %vbv_cap, 2.5

  ; Target audio bits per frame (20% of total bitrate, clamped to [18 kbps .. 256 kbps])
  %a_frac = fmul double %tbps, 0.20
  %a_lo = fcmp olt double %a_frac, 18000.0
  %a_b1 = select i1 %a_lo, double 18000.0, double %a_frac
  %a_hi = fcmp ogt double %a_b1, 256000.0
  %a_bps = select i1 %a_hi, double 256000.0, double %a_b1
  %aud_tgt_bpf = fdiv double %a_bps, %fps_d

  ; Initial video QP estimate from target bpp (covers 100k 4K .. 10000K 1080p)
  %bpp_t = fdiv double %tgt_bpf, %pixels_d
  %bpp_s = fadd double %bpp_t, 0.0025
  %iq0 = fdiv double 5.0, %bpp_s
  %iq_lo = fcmp olt double %iq0, 6.0
  %iq1 = select i1 %iq_lo, double 6.0, double %iq0
  %iq_hi = fcmp ogt double %iq1, 1800.0
  %init_qp_d = select i1 %iq_hi, double 1800.0, double %iq1

  ; Initial audio qa estimate
  %aqa_fixed = sitofp i64 %aud_qa_in to double
  %aqa_auto0 = fdiv double 1.2e+07, %a_bps
  %aqa_lo = fcmp olt double %aqa_auto0, 12.0
  %aqa_auto1 = select i1 %aqa_lo, double 12.0, double %aqa_auto0
  %aqa_hi = fcmp ogt double %aqa_auto1, 2048.0
  %aqa_auto = select i1 %aqa_hi, double 2048.0, double %aqa_auto1
  %init_aqa_d = select i1 %auto_aqa, double %aqa_auto, double %aqa_fixed

  %hw_cores = call i64 @aaa_hw_cores()
  %hw_cores_d = sitofp i64 %hw_cores to double
  %t0 = call double @aaa_now_sec()
  %c0 = call double @aaa_cpu_sec()
  br label %frame_loop

frame_loop:
  %fidx = phi i64 [ 0, %start_codec ], [ %fidx_next, %frame_done ]
  %tot_bytes = phi i64 [ 32, %start_codec ], [ %tot_bytes_next, %frame_done ]
  %qp_d = phi double [ %init_qp_d, %start_codec ], [ %qp_d_next, %frame_done ]
  %aqa_d = phi double [ %init_aqa_d, %start_codec ], [ %aqa_d_next, %frame_done ]
  %vbv = phi double [ 0.0, %start_codec ], [ %vbv_next, %frame_done ]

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

  ; Slight keyframe QP damping (+20%) so full-res keyframes stay smoothly inside VBV
  %qp_k0 = fmul double %qp_d, 1.20
  %qp_k_hi = fcmp ogt double %qp_k0, 6144.0
  %qp_k = select i1 %qp_k_hi, double 6144.0, double %qp_k0
  %qp_use_d = select i1 %is_key, double %qp_k, double %qp_d
  %qp_rnd = fadd double %qp_use_d, 0.5
  %cur_qp = fptosi double %qp_rnd to i64

  %aqa_rnd = fadd double %aqa_d, 0.5
  %cur_aqa = fptosi double %aqa_rnd to i64

  %pbytes = call i64 @aaa_encode_frame(ptr %ctx, ptr %fhdr, i64 %fidx, i64 %ftype, i64 %cur_qp, i64 %af_this, i64 %cur_aqa)
  call i64 @fwrite(ptr %fhdr, i64 1, i64 48, ptr %f_out)
  call i64 @fwrite(ptr %pkt, i64 1, i64 %pbytes, ptr %f_out)

  %pkt_tot = add i64 %pbytes, 48
  %fbytes_d = sitofp i64 %pkt_tot to double
  %fbits = fmul double %fbytes_d, 8.0

  ; Leaky-bucket VBV update
  %delta_b = fsub double %fbits, %tgt_bpf
  %vbv0 = fadd double %vbv, %delta_b
  %v_lo = fcmp olt double %vbv0, %vbv_min
  %vbv1 = select i1 %v_lo, double %vbv_min, double %vbv0
  %v_hi = fcmp ogt double %vbv1, %vbv_max
  %vbv_next = select i1 %v_hi, double %vbv_max, double %vbv1

  ; Multiplicative PI video QP controller [2 .. 4096]
  %ie0 = fdiv double %delta_b, %tgt_bpf
  %ie_lo = fcmp olt double %ie0, -0.5
  %ie1 = select i1 %ie_lo, double -0.5, double %ie0
  %ie_hi = fcmp ogt double %ie1, 0.8
  %ie2 = select i1 %ie_hi, double 0.8, double %ie1
  %ie_eff = select i1 %is_key, double 0.0, double %ie2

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
  %mult = select i1 %m_hi, double 1.28, double %mult1

  %qn0 = fmul double %qp_d, %mult
  %q_lo = fcmp olt double %qn0, 2.0
  %qn1 = select i1 %q_lo, double 2.0, double %qn0
  %q_hi = fcmp ogt double %qn1, 6144.0
  %qp_d_next = select i1 %q_hi, double 6144.0, double %qn1

  ; Dynamic audio qa feedback (when auto_aqa and audio present)
  %has_a_this = icmp sgt i64 %af_this, 0
  %do_a_ctrl = and i1 %auto_aqa, %has_a_this
  br i1 %do_a_ctrl, label %upd_aqa, label %keep_aqa

upd_aqa:
  %h11 = getelementptr inbounds %AaaFrameHdr, ptr %fhdr, i32 0, i32 11
  %ab32 = load i32, ptr %h11, align 4
  %ab64 = zext i32 %ab32 to i64
  %ab_d = sitofp i64 %ab64 to double
  %abits = fmul double %ab_d, 8.0
  %a_err0 = fsub double %abits, %aud_tgt_bpf
  %a_err = fdiv double %a_err0, %aud_tgt_bpf
  %a_adj = fmul double %a_err, 0.18
  %am0 = fadd double 1.0, %a_adj
  %am_lo = fcmp olt double %am0, 0.85
  %am1 = select i1 %am_lo, double 0.85, double %am0
  %am_hi = fcmp ogt double %am1, 1.22
  %am = select i1 %am_hi, double 1.22, double %am1
  %an0 = fmul double %aqa_d, %am
  %an_lo = fcmp olt double %an0, 8.0
  %an1 = select i1 %an_lo, double 8.0, double %an0
  %an_hi = fcmp ogt double %an1, 8192.0
  %aqa_upd = select i1 %an_hi, double 8192.0, double %an1
  br label %frame_done

keep_aqa:
  br label %frame_done

frame_done:
  %aqa_d_next = phi double [ %aqa_upd, %upd_aqa ], [ %aqa_d, %keep_aqa ]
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
