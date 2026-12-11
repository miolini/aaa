; Adaptive Audio-visual Autoencoder (AAA4) — Freestanding Pure LLVM IR WebAssembly Full-Frame Decoder
;
; Zero libc, zero C/C++/Rust, zero 3x3 CNNs, zero external WASM imports!
; Links directly with pure MLIR full-frame 4-tap cubic lifting, continuous STN optical flow,
; 6-level 1D joint audio AE, and pure LLVM IR 32-bit Context-Adaptive Range Coder
; into site/aaa_decoder.wasm (wasm32 + SIMD128).
; GPU rendering (WebGPU -> WebGL2 -> WebGL) consumes decoded native-res Y/U/V planes directly from WASM memory.

declare i32 @llvm.wasm.memory.size.i32(i32)
declare i32 @llvm.wasm.memory.grow.i32(i32, i32)

; External pure MLIR full-frame neural decoder kernels (ZERO 3x3 CNNs!)
declare void @aaa_ff_init_weights(ptr)
declare void @aaa_ff_residual_in_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_fwd_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_v_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_inv_h_strip(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_dequant_subband(ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_latent_dequant_fuse_subband(ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_latent_cross_dequant_fuse(ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ff_recon_out_strip(ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @aaa_ff_stn_warp_strip(ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_av_init_audio_weights(ptr)
declare void @aaa_av_extract_video_ctx_ff(ptr, ptr, i64, i64, i64, i64, ptr)
declare i64  @aaa_av_audio_band_qstep(i64, i64)
declare void @aaa_av_audio_inv_full(ptr, ptr, ptr, i64, i64)
declare void @aaa_av_audio_band_dequant(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_av_audio_finalize_ctx_lms(ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @aaa_av_a2v_shift_ll(ptr, i64, i64, i64, ptr, ptr, i64, i64)
declare void @aaa_av_a2v_lms_update(ptr, ptr, i64, i64, i64, ptr, ptr, i64, i64)

; External LLVM IR 32-bit Context-Adaptive Range Coder primitives
%RangeDec = type { ptr, i64, i64, i32, i32 }
declare void @rc_dec_init(ptr, ptr, i64)
declare i32  @rc_dec_bypass(ptr)
declare i32  @rc_dec_alpha(ptr)
declare i32  @rc_dec_a_alpha(ptr)
declare void @aaa_rc_decode_ll(ptr, ptr, i64, i64)
declare i32  @aaa_rc_decode_band_2d(ptr, ptr, i64, i64, ptr, i64, i64, i64)
declare i32  @aaa_rc_decode_band_fast(ptr, ptr, i64, i32)
declare i32  @aaa_checksum32(ptr, i64)

@__heap_base = external global i8
@wasm_heap_ptr = internal global i32 0

; AAA4 Stream Header (32 bytes) & Frame Header (48 bytes)
%WasmStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }
%WasmFrameHdr = type {
  i32, i32, i8, i8, i16, i16, [3 x i16],
  i32, i32, i16, i16, i32, i32, i32, i32
}

%WasmCtx = type {
  i32,          ; 0: w (native)
  i32,          ; 1: h (native)
  i32,          ; 2: pad_w (mult of 64)
  i32,          ; 3: pad_h (mult of 64)
  i32,          ; 4: uv_w  (pad_w / 2)
  i32,          ; 5: uv_h  (pad_h / 2)
  i32,          ; 6: fps
  i32,          ; 7: sr (native)
  i32,          ; 8: ch (native)
  i32,          ; 9: gop
  ptr,          ; 10: stream_buf
  i32,          ; 11: stream_len
  i32,          ; 12: cursor
  i32,          ; 13: frame_idx
  i32,          ; 14: total_frames
  ptr, ptr, ptr,; 15,16,17: rec_y, rec_u, rec_v
  ptr, ptr, ptr,; 18,19,20: prev_y, prev_u, prev_v
  ptr,          ; 21: warp_y (continuous STN warped Y buffer)
  ptr, ptr, ptr,; 22,23,24: out_y, out_u, out_v (just-decoded frame pointers for WebGPU/WebGL)
  ptr,          ; 25: z_buf (shared i16 lifting buffer: pad_w * pad_h)
  ptr,          ; 26: q_scr (shared i16 band scratch: (pad_w/2)*(pad_h/2))
  ptr, ptr,     ; 27,28: aud_res, aud_rec (i16)
  [64 x i16],   ; 29: ff_weights (7 levels x 8 Q10 4-tap cubic weights)
  [256 x i16],  ; 30: aud_weights
  [16 x i32],   ; 31: ctx_v
  [16 x i32],   ; 32: ctx_a
  [1024 x i16], ; 33: flow_u (continuous STN flow lattice U)
  [64 x i8],    ; 34: aud_band_flags
  [6 x i32],    ; 35: grp_offs
  [6 x i32],    ; 36: grp_lens
  i32,          ; 37: last_aud_frames
  i32,          ; 38: last_qp
  i32,          ; 39: last_stn_mode
  i32,          ; 40: last_frame_bytes
  i32,          ; 41: last_frame_type
  ptr, ptr,     ; 42,43: warp_u, warp_v (continuous STN warped chroma)
  i32, i32,     ; 44,45: num_lvls_y (6 or 7), num_lvls_uv (5 or 6)
  i32, i32, i32,; 46,47,48: stn_fw, stn_fh, stn_shift
  [1024 x i16], ; 49: flow_v (continuous STN flow lattice V)
  ptr, ptr, ptr,; 50,51,52: z_prev_y, z_prev_u, z_prev_v (persistent recurrent neural latents!)
  ptr, ptr      ; 53,54: za_cur, za_prev (8192 x i32 = 32KB unified audio latents!)
}

; ---------------------------------------------------------------------------
; Freestanding Memory Helpers (no libc imports)
; ---------------------------------------------------------------------------
define private void @w_memcpy(ptr %dst, ptr %src, i32 %n) {
entry:
  %z = icmp sle i32 %n, 0
  br i1 %z, label %done, label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i32 %i
  %dp = getelementptr inbounds i8, ptr %dst, i32 %i
  %v = load i8, ptr %sp, align 1
  store i8 %v, ptr %dp, align 1
  %inext = add i32 %i, 1
  %more = icmp slt i32 %inext, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

define private void @w_memset(ptr %dst, i8 %val, i32 %n) {
entry:
  %z = icmp sle i32 %n, 0
  br i1 %z, label %done, label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %dp = getelementptr inbounds i8, ptr %dst, i32 %i
  store i8 %val, ptr %dp, align 1
  %inext = add i32 %i, 1
  %more = icmp slt i32 %inext, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

define void @aaa_wasm_reset_heap() {
entry:
  %hb = ptrtoint ptr @__heap_base to i32
  %hb1 = add i32 %hb, 15
  %hb_al = and i32 %hb1, -16
  store i32 %hb_al, ptr @wasm_heap_ptr, align 4
  ret void
}

define i32 @aaa_wasm_alloc(i32 %bytes) {
entry:
  %cur0 = load i32, ptr @wasm_heap_ptr, align 4
  %is_init = icmp eq i32 %cur0, 0
  br i1 %is_init, label %init_hp, label %have_hp
init_hp:
  %hb = ptrtoint ptr @__heap_base to i32
  %hb1 = add i32 %hb, 15
  %hb_al = and i32 %hb1, -16
  br label %have_hp
have_hp:
  %cur = phi i32 [ %cur0, %entry ], [ %hb_al, %init_hp ]
  %b1 = add i32 %bytes, 15
  %bal = and i32 %b1, -16
  %next = add i32 %cur, %bal
  %pages = call i32 @llvm.wasm.memory.size.i32(i32 0)
  %mem_bytes = shl i32 %pages, 16
  %need_grow = icmp ugt i32 %next, %mem_bytes
  br i1 %need_grow, label %do_grow, label %commit
do_grow:
  %diff = sub i32 %next, %mem_bytes
  %diff_p = add i32 %diff, 65535
  %add_pages = lshr i32 %diff_p, 16
  %prev_p = call i32 @llvm.wasm.memory.grow.i32(i32 0, i32 %add_pages)
  %fail = icmp eq i32 %prev_p, -1
  br i1 %fail, label %oom, label %commit
oom:
  ret i32 0
commit:
  store i32 %next, ptr @wasm_heap_ptr, align 4
  %p = inttoptr i32 %cur to ptr
  call void @w_memset(ptr %p, i8 0, i32 %bal)
  ret i32 %cur
}

define private i32 @w_get_u32(ptr %p) {
entry:
  %v = load i32, ptr %p, align 1
  ret i32 %v
}

; Exact match to codec.ll @aaa_ff_band_qstep (Perceptual CSF + Luma/Chroma LL caps)
define private i64 @w_band_qstep(i64 %qp, i64 %lvl, i64 %num_lvls, i64 %is_hh, i64 %is_ll, i64 %is_uv) {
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

define private i64 @w_calc_dq_step(i64 %qs, i32 %gain_q7) alwaysinline {
entry:
  %g64 = zext i32 %gain_q7 to i64
  %m = mul i64 %qs, %g64
  %r = add i64 %m, 64
  %d = ashr i64 %r, 7
  %lt1 = icmp slt i64 %d, 1
  %out = select i1 %lt1, i64 1, i64 %d
  ret i64 %out
}

; Exact match to codec.ll @ff_dec_band_range (with Wiener Latent Temporal Context Fusion!)
define private void @w_dec_band_range(
    ptr %rc, ptr %z, ptr %z_ref, ptr %q_scr, i64 %pw, i64 %ph,
    i64 %num_lvls, i64 %lvl_start, i64 %lvl_end, i64 %inc_ll, i64 %qp, i32 %is_intra, i64 %is_uv) {
entry:
  %intra_b = icmp ne i32 %is_intra, 0
  %do_ll = icmp ne i64 %inc_ll, 0
  br i1 %do_ll, label %dec_ll, label %loop_init

dec_ll:
  %llw = lshr i64 %pw, %num_lvls
  %llh = lshr i64 %ph, %num_lvls
  %qs_ll = call i64 @w_band_qstep(i64 %qp, i64 %num_lvls, i64 %num_lvls, i64 0, i64 1, i64 %is_uv)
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
  %dq_ll = call i64 @w_calc_dq_step(i64 %qs_ll, i32 %g_ll)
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
  %qs = call i64 @w_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 0, i64 0, i64 %is_uv)
  %qs_hh = call i64 @w_band_qstep(i64 %qp, i64 %l, i64 %num_lvls, i64 1, i64 0, i64 %is_uv)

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
  %dq_hl = call i64 @w_calc_dq_step(i64 %qs, i32 %g_hl)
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
  %dq_lh = call i64 @w_calc_dq_step(i64 %qs, i32 %g_lh)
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
  %dq_hh = call i64 @w_calc_dq_step(i64 %qs_hh, i32 %g_hh)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %q_scr, ptr %z_ref, ptr %z, i64 %pw, i64 %bw_s, i64 %bh_s, i64 %bw_s, i64 %bh_s, i64 %pbw, i64 %pbh, i64 %ll_shift, i64 %dq_hh, i64 %a_hh, i64 %ahh)
  br label %lvl_done

lvl_done:
  %l_next = sub i64 %l, 1
  br label %loop

done:
  ret void
}

define private void @w_plane_fwd(ptr %z, ptr %ff_w, i64 %pw, i64 %ph, i64 %num_lvls) {
entry:
  br label %loop
loop:
  %l  = phi i64 [ 0, %entry ], [ %l_next, %body ]
  %cw = phi i64 [ %pw, %entry ], [ %hw, %body ]
  %ch = phi i64 [ %ph, %entry ], [ %hh, %body ]
  %more = icmp slt i64 %l, %num_lvls
  br i1 %more, label %body, label %done
body:
  %wb = mul i64 %l, 8
  %i1 = add i64 %wb, 1
  %i2 = add i64 %wb, 2
  %i3 = add i64 %wb, 3
  %i4 = add i64 %wb, 4
  %i5 = add i64 %wb, 5
  %i6 = add i64 %wb, 6
  %i7 = add i64 %wb, 7
  %wp0 = getelementptr inbounds i16, ptr %ff_w, i64 %wb
  %wp1 = getelementptr inbounds i16, ptr %ff_w, i64 %i1
  %wp2 = getelementptr inbounds i16, ptr %ff_w, i64 %i2
  %wp3 = getelementptr inbounds i16, ptr %ff_w, i64 %i3
  %wp4 = getelementptr inbounds i16, ptr %ff_w, i64 %i4
  %wp5 = getelementptr inbounds i16, ptr %ff_w, i64 %i5
  %wp6 = getelementptr inbounds i16, ptr %ff_w, i64 %i6
  %wp7 = getelementptr inbounds i16, ptr %ff_w, i64 %i7
  %p0h16 = load i16, ptr %wp0, align 2
  %p1h16 = load i16, ptr %wp1, align 2
  %ch16  = load i16, ptr %wp2, align 2
  %uh16  = load i16, ptr %wp3, align 2
  %p0v16 = load i16, ptr %wp4, align 2
  %p1v16 = load i16, ptr %wp5, align 2
  %cv16  = load i16, ptr %wp6, align 2
  %uv16  = load i16, ptr %wp7, align 2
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
  br label %loop
done:
  ret void
}

define private void @w_plane_inv(ptr %z, ptr %ff_w, i64 %pw, i64 %ph, i64 %num_lvls) {
entry:
  %l0 = sub i64 %num_lvls, 1
  %cw0 = lshr i64 %pw, %l0
  %ch0 = lshr i64 %ph, %l0
  br label %loop
loop:
  %l = phi i64 [ %l0, %entry ], [ %l_next, %body ]
  %cw = phi i64 [ %cw0, %entry ], [ %nw, %body ]
  %ch = phi i64 [ %ch0, %entry ], [ %nh, %body ]
  %more = icmp sge i64 %l, 0
  br i1 %more, label %body, label %done
body:
  %wb = mul i64 %l, 8
  %i1 = add i64 %wb, 1
  %i2 = add i64 %wb, 2
  %i3 = add i64 %wb, 3
  %i4 = add i64 %wb, 4
  %i5 = add i64 %wb, 5
  %i6 = add i64 %wb, 6
  %i7 = add i64 %wb, 7
  %wp0 = getelementptr inbounds i16, ptr %ff_w, i64 %wb
  %wp1 = getelementptr inbounds i16, ptr %ff_w, i64 %i1
  %wp2 = getelementptr inbounds i16, ptr %ff_w, i64 %i2
  %wp3 = getelementptr inbounds i16, ptr %ff_w, i64 %i3
  %wp4 = getelementptr inbounds i16, ptr %ff_w, i64 %i4
  %wp5 = getelementptr inbounds i16, ptr %ff_w, i64 %i5
  %wp6 = getelementptr inbounds i16, ptr %ff_w, i64 %i6
  %wp7 = getelementptr inbounds i16, ptr %ff_w, i64 %i7
  %p0h16 = load i16, ptr %wp0, align 2
  %p1h16 = load i16, ptr %wp1, align 2
  %ch16  = load i16, ptr %wp2, align 2
  %uh16  = load i16, ptr %wp3, align 2
  %p0v16 = load i16, ptr %wp4, align 2
  %p1v16 = load i16, ptr %wp5, align 2
  %cv16  = load i16, ptr %wp6, align 2
  %uv16  = load i16, ptr %wp7, align 2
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
  br label %loop
done:
  ret void
}

; ---------------------------------------------------------------------------
; Export: Initialize Decoder from AAA4 Stream Buffer in WASM Linear Memory
; ---------------------------------------------------------------------------
define i32 @aaa_wasm_init(i32 %stream_ptr_i32, i32 %stream_len) {
entry:
  %ok_len = icmp sge i32 %stream_len, 32
  br i1 %ok_len, label %chk_hdr, label %fail
fail:
  ret i32 0

chk_hdr:
  %sbuf = inttoptr i32 %stream_ptr_i32 to ptr
  %s0 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 0
  %magic = load i32, ptr %s0, align 1
  %ok_m = icmp eq i32 %magic, 910246209 ; "AAA6"
  br i1 %ok_m, label %alloc_ctx, label %fail

alloc_ctx:
  %s1 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 1
  %s2 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 2
  %s3 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 3
  %s4 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 4
  %s5 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 5
  %s6 = getelementptr inbounds %WasmStreamHdr, ptr %sbuf, i32 0, i32 6

  %w   = load i32, ptr %s1, align 1
  %h   = load i32, ptr %s2, align 1
  %fps = load i32, ptr %s3, align 1
  %sr  = load i32, ptr %s4, align 1
  %ch  = load i32, ptr %s5, align 1
  %gop = load i32, ptr %s6, align 1

  %pw0 = add i32 %w, 63
  %pw  = and i32 %pw0, -64
  %ph0 = add i32 %h, 63
  %ph  = and i32 %ph0, -64
  %uvw = lshr i32 %pw, 1
  %uvh = lshr i32 %ph, 1

  %m128_w = and i32 %pw, 127
  %m128_h = and i32 %ph, 127
  %ok_w128 = icmp eq i32 %m128_w, 0
  %ok_h128 = icmp eq i32 %m128_h, 0
  %ge_w256 = icmp sge i32 %pw, 256
  %ge_h256 = icmp sge i32 %ph, 256
  %d1 = and i1 %ok_w128, %ok_h128
  %d2 = and i1 %ge_w256, %ge_h256
  %is_7 = and i1 %d1, %d2
  %ly = select i1 %is_7, i32 7, i32 6
  %luv = sub i32 %ly, 1

  %is_4k = icmp sge i32 %pw, 2560
  %stn_sh = select i1 %is_4k, i32 7, i32 6
  %stn_fw = lshr i32 %pw, %stn_sh
  %stn_fh = lshr i32 %ph, %stn_sh

  %ctx_sz_p = getelementptr %WasmCtx, ptr null, i32 1
  %ctx_sz = ptrtoint ptr %ctx_sz_p to i32
  %ctx_i = call i32 @aaa_wasm_alloc(i32 %ctx_sz)
  %ok_c = icmp ne i32 %ctx_i, 0
  br i1 %ok_c, label %init_fields, label %fail

init_fields:
  %ctx = inttoptr i32 %ctx_i to ptr
  %p0  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 0
  %p1  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 1
  %p2  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 5
  %p6  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 6
  %p7  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 7
  %p8  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 8
  %p9  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 9
  %p10 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 11
  %p12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13
  %p14 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 14
  %p44 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 44
  %p45 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 45
  %p46 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 46
  %p47 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 47
  %p48 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 48
  store i32 %w, ptr %p0, align 4
  store i32 %h, ptr %p1, align 4
  store i32 %pw, ptr %p2, align 4
  store i32 %ph, ptr %p3, align 4
  store i32 %uvw, ptr %p4, align 4
  store i32 %uvh, ptr %p5, align 4
  store i32 %fps, ptr %p6, align 4
  store i32 %sr, ptr %p7, align 4
  store i32 %ch, ptr %p8, align 4
  store i32 %gop, ptr %p9, align 4
  store ptr %sbuf, ptr %p10, align 4
  store i32 %stream_len, ptr %p11, align 4
  store i32 32, ptr %p12, align 4
  store i32 0, ptr %p13, align 4
  store i32 %ly, ptr %p44, align 4
  store i32 %luv, ptr %p45, align 4
  store i32 %stn_fw, ptr %p46, align 4
  store i32 %stn_fh, ptr %p47, align 4
  store i32 %stn_sh, ptr %p48, align 4

  br label %cnt_loop

cnt_loop:
  %coff = phi i32 [ 32, %init_fields ], [ %coff_next, %cnt_step ]
  %nf   = phi i32 [ 0, %init_fields ], [ %nf_next, %cnt_step ]
  %c_end = add i32 %coff, 48
  %has_fh = icmp sle i32 %c_end, %stream_len
  br i1 %has_fh, label %cnt_chk, label %cnt_done

cnt_chk:
  %fhp = getelementptr inbounds i8, ptr %sbuf, i32 %coff
  %fm = load i32, ptr %fhp, align 1
  %ok_fm = icmp eq i32 %fm, 1178681665 ; "AAAF"
  br i1 %ok_fm, label %cnt_step, label %cnt_done

cnt_step:
  %pl_p = getelementptr inbounds %WasmFrameHdr, ptr %fhp, i32 0, i32 14
  %plen = load i32, ptr %pl_p, align 1
  %coff_next = add i32 %c_end, %plen
  %nf_next = add i32 %nf, 1
  %ok_pl = icmp sle i32 %coff_next, %stream_len
  br i1 %ok_pl, label %cnt_loop, label %cnt_done

cnt_done:
  %nf_fin = phi i32 [ %nf, %cnt_loop ], [ %nf, %cnt_chk ], [ %nf, %cnt_step ]
  store i32 %nf_fin, ptr %p14, align 4

  %ysz  = mul i32 %pw, %ph
  %uvsz = mul i32 %uvw, %uvh
  %zb_b = shl i32 %ysz, 1
  %zuv_b = shl i32 %uvsz, 1
  %qs_b = lshr i32 %zb_b, 2

  %ry_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %ru_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %rv_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %py_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %pu_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %pv_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %wy_i   = call i32 @aaa_wasm_alloc(i32 %ysz)
  %wu_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %wv_i   = call i32 @aaa_wasm_alloc(i32 %uvsz)
  %zb_i   = call i32 @aaa_wasm_alloc(i32 %zb_b)
  %qs_i   = call i32 @aaa_wasm_alloc(i32 %qs_b)
  %zpy_i  = call i32 @aaa_wasm_alloc(i32 %zb_b)
  %zpu_i  = call i32 @aaa_wasm_alloc(i32 %zuv_b)
  %zpv_i  = call i32 @aaa_wasm_alloc(i32 %zuv_b)
  %ares_i = call i32 @aaa_wasm_alloc(i32 65536)
  %arec_i = call i32 @aaa_wasm_alloc(i32 65536)
  %zac_i  = call i32 @aaa_wasm_alloc(i32 32768)
  %zap_i  = call i32 @aaa_wasm_alloc(i32 32768)

  %ry   = inttoptr i32 %ry_i to ptr
  %ru   = inttoptr i32 %ru_i to ptr
  %rv   = inttoptr i32 %rv_i to ptr
  %py   = inttoptr i32 %py_i to ptr
  %pu   = inttoptr i32 %pu_i to ptr
  %pv   = inttoptr i32 %pv_i to ptr
  %wy   = inttoptr i32 %wy_i to ptr
  %wu   = inttoptr i32 %wu_i to ptr
  %wv   = inttoptr i32 %wv_i to ptr
  %zb   = inttoptr i32 %zb_i to ptr
  %qs   = inttoptr i32 %qs_i to ptr
  %zpy  = inttoptr i32 %zpy_i to ptr
  %zpu  = inttoptr i32 %zpu_i to ptr
  %zpv  = inttoptr i32 %zpv_i to ptr
  %ares = inttoptr i32 %ares_i to ptr
  %arec = inttoptr i32 %arec_i to ptr
  %zac  = inttoptr i32 %zac_i to ptr
  %zap  = inttoptr i32 %zap_i to ptr

  call void @w_memset(ptr %zac, i8 0, i32 32768)
  call void @w_memset(ptr %zap, i8 0, i32 32768)

  call void @w_memset(ptr %ry, i8 128, i32 %ysz)
  call void @w_memset(ptr %ru, i8 128, i32 %uvsz)
  call void @w_memset(ptr %rv, i8 128, i32 %uvsz)
  call void @w_memset(ptr %py, i8 128, i32 %ysz)
  call void @w_memset(ptr %pu, i8 128, i32 %uvsz)
  call void @w_memset(ptr %pv, i8 128, i32 %uvsz)

  %p15 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 21
  %p22 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 24
  %p25 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 26
  %p27 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 27
  %p28 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 28
  %p42 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 43

  store ptr %ry, ptr %p15, align 4
  store ptr %ru, ptr %p16, align 4
  store ptr %rv, ptr %p17, align 4
  store ptr %py, ptr %p18, align 4
  store ptr %pu, ptr %p19, align 4
  store ptr %pv, ptr %p20, align 4
  store ptr %wy, ptr %p21, align 4
  store ptr %ry, ptr %p22, align 4
  store ptr %ru, ptr %p23, align 4
  store ptr %rv, ptr %p24, align 4
  store ptr %zb, ptr %p25, align 4
  store ptr %qs, ptr %p26, align 4
  store ptr %ares, ptr %p27, align 4
  store ptr %arec, ptr %p28, align 4
  store ptr %wu, ptr %p42, align 4
  store ptr %wv, ptr %p43, align 4
  %p50 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 50
  %p51 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 51
  %p52 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 52
  %p53 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 53
  %p54 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 54
  store ptr %zpy, ptr %p50, align 4
  store ptr %zpu, ptr %p51, align 4
  store ptr %zpv, ptr %p52, align 4
  store ptr %zac, ptr %p53, align 4
  store ptr %zap, ptr %p54, align 4

  %ff_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 0
  %au_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 0
  call void @aaa_ff_init_weights(ptr %ff_w)
  call void @aaa_av_init_audio_weights(ptr %au_w)
  ret i32 %ctx_i
}

; ---------------------------------------------------------------------------
; Export: Rewind Stream to Frame 0 for Seamless Looping
; ---------------------------------------------------------------------------
define void @aaa_wasm_rewind(i32 %ctx_i32) {
entry:
  %ctx = inttoptr i32 %ctx_i32 to ptr
  %p12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13
  store i32 32, ptr %p12, align 4
  store i32 0, ptr %p13, align 4
  %ff_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 0
  %au_w = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 0
  %ca_p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 32, i32 0
  %p53  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 53
  %p54  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 54
  %zac  = load ptr, ptr %p53, align 4
  %zap  = load ptr, ptr %p54, align 4
  call void @w_memset(ptr %ca_p, i8 0, i32 64)
  call void @w_memset(ptr %zac,  i8 0, i32 32768)
  call void @w_memset(ptr %zap,  i8 0, i32 32768)
  call void @aaa_ff_init_weights(ptr %ff_w)
  call void @aaa_av_init_audio_weights(ptr %au_w)
  ret void
}

; Internal helper: Unified Joint A/V Core Audio Decoder (mirrors codec.ll bit-for-bit!)
define private void @w_dec_audio_core(ptr %rc, ptr %ctx, i64 %af, i64 %aqa, i32 %is_intra) {
entry:
  %p8   = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 8
  %ch32 = load i32, ptr %p8, align 4
  %ch   = zext i32 %ch32 to i64
  %h1 = icmp sgt i64 %af, 0
  %h2 = icmp sgt i64 %ch, 0
  %do_a = and i1 %h1, %h2
  br i1 %do_a, label %run_aud, label %no_aud
no_aud:
  ret void
run_aud:
  %p27 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 27
  %p28 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 28
  %p53 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 53
  %p54 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 54
  %ares    = load ptr, ptr %p27, align 4
  %arec    = load ptr, ptr %p28, align 4
  %za_cur  = load ptr, ptr %p53, align 4
  %za_prev = load ptr, ptr %p54, align 4
  %au_w  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 0
  %ctx_v = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 31, i32 0
  %ctx_a = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 32, i32 0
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

; ---------------------------------------------------------------------------
; Export: Decode Next Full-Frame Joint Audio-Visual Frame (1=ok, 0=EOF, -1=err)
; ---------------------------------------------------------------------------
define i32 @aaa_wasm_decode_next(i32 %ctx_i32) {
entry:
  %ctx = inttoptr i32 %ctx_i32 to ptr
  %p10 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 10
  %p11 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 11
  %p12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 12
  %p13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13

  %sbuf = load ptr, ptr %p10, align 4
  %slen = load i32, ptr %p11, align 4
  %cur  = load i32, ptr %p12, align 4
  %fidx = load i32, ptr %p13, align 4

  %hdr_end = add i32 %cur, 48
  %has_hdr = icmp sle i32 %hdr_end, %slen
  br i1 %has_hdr, label %check_magic, label %ret_eof

ret_eof:
  ret i32 0
ret_err:
  ret i32 -1

check_magic:
  %hdr = getelementptr inbounds i8, ptr %sbuf, i32 %cur
  %h0  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 0
  %h2  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 2
  %h3  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 3
  %h4  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 4
  %h5  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 5
  %h7  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 7
  %h8  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 8
  %h9  = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 9
  %h10 = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 10
  %h11 = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 11
  %h12 = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 12
  %h14 = getelementptr inbounds %WasmFrameHdr, ptr %hdr, i32 0, i32 14

  %magic = load i32, ptr %h0, align 1
  %ok_m = icmp eq i32 %magic, 1178681665
  br i1 %ok_m, label %check_pl, label %ret_err

check_pl:
  %tot_pl = load i32, ptr %h14, align 1
  %pl_end = add i32 %hdr_end, %tot_pl
  %ok_end = icmp sle i32 %pl_end, %slen
  br i1 %ok_end, label %verify_ck, label %ret_eof

verify_ck:
  %payload = getelementptr inbounds i8, ptr %sbuf, i32 %hdr_end
  %tot64 = zext i32 %tot_pl to i64
  %exp_ck = load i32, ptr %h12, align 1
  %got_ck = call i32 @aaa_checksum32(ptr %payload, i64 %tot64)
  %ok_ck = icmp eq i32 %exp_ck, %got_ck
  br i1 %ok_ck, label %decode_body, label %ret_err

decode_body:
  %ft8   = load i8, ptr %h2, align 1
  %am8   = load i8, ptr %h3, align 1
  %qy16  = load i16, ptr %h4, align 1
  %quv16 = load i16, ptr %h5, align 1
  %ft32  = zext i8 %ft8 to i32
  %amask = zext i8 %am8 to i32
  %qy32  = zext i16 %qy16 to i32
  %quv32 = zext i16 %quv16 to i32
  %ft64  = zext i32 %ft32 to i64
  %qy64  = zext i32 %qy32 to i64
  %quv64 = zext i32 %quv32 to i64

  %p44 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 44
  %p45 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 45
  %p46 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 46
  %p47 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 47
  %p48 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 48
  %ly32     = load i32, ptr %p44, align 4
  %luv32    = load i32, ptr %p45, align 4
  %stn_fw32 = load i32, ptr %p46, align 4
  %stn_fh32 = load i32, ptr %p47, align 4
  %stn_sh32 = load i32, ptr %p48, align 4
  %ly     = zext i32 %ly32 to i64
  %luv    = zext i32 %luv32 to i64
  %stn_fw = zext i32 %stn_fw32 to i64
  %stn_fh = zext i32 %stn_fh32 to i64
  %stn_sh = zext i32 %stn_sh32 to i64

  %ff_w   = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 0
  %au_w   = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 0
  %ctx_v  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 31, i32 0
  %ctx_a  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 32, i32 0
  %flow_u = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 33, i32 0
  %flow_v = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 49, i32 0
  %rc = alloca %RangeDec, align 8

  %af32 = load i32, ptr %h8, align 1
  %aq16 = load i16, ptr %h9, align 1
  %fl16 = load i16, ptr %h10, align 1
  %has_a_b = and i16 %fl16, 1
  %has_aud = icmp ne i16 %has_a_b, 0
  %af32_eff = select i1 %has_aud, i32 %af32, i32 0
  %af64 = zext i32 %af32_eff to i64
  %aq64 = zext i16 %aq16 to i64

  %is_key = icmp eq i32 %ft32, 0
  br i1 %is_key, label %load_key_w, label %chk_stn

load_key_w:
  call void @w_memcpy(ptr %ff_w, ptr %payload, i32 112)
  br i1 %has_aud, label %load_key_aw, label %cnt_mask
load_key_aw:
  %pay_aw = getelementptr inbounds i8, ptr %payload, i32 112
  call void @w_memcpy(ptr %au_w, ptr %pay_aw, i32 48)
  br label %cnt_mask

chk_stn:
  %has_stn_b = and i16 %fl16, 2
  %has_stn = icmp ne i16 %has_stn_b, 0
  br i1 %has_stn, label %load_stn, label %no_w

load_stn:
  %sl32 = call i32 @w_get_u32(ptr %payload)
  %sl64 = zext i32 %sl32 to i64
  %sptr = getelementptr inbounds i8, ptr %payload, i32 4
  call void @rc_dec_init(ptr %rc, ptr %sptr, i64 %sl64)
  call void @aaa_rc_decode_ll(ptr %rc, ptr %flow_u, i64 %stn_fw, i64 %stn_fh)
  call void @aaa_rc_decode_ll(ptr %rc, ptr %flow_v, i64 %stn_fw, i64 %stn_fh)
  %wo_s = add i32 %sl32, 4
  br label %cnt_mask

no_w:
  br label %cnt_mask

cnt_mask:
  %w_off    = phi i32 [ 112, %load_key_w ], [ 160, %load_key_aw ], [ %wo_s, %load_stn ], [ 0, %no_w ]
  %stn_mode = phi i32 [ 0, %load_key_w ],   [ 0, %load_key_aw ],   [ 1, %load_stn ],     [ 0, %no_w ]
  br label %cm_loop

cm_loop:
  %ci = phi i32 [ 0, %cnt_mask ], [ %ci_n, %cm_loop ]
  %ac = phi i32 [ 0, %cnt_mask ], [ %ac_n, %cm_loop ]
  %cb = shl i32 1, %ci
  %ca = and i32 %amask, %cb
  %cnz = icmp ne i32 %ca, 0
  %acp = add i32 %ac, 1
  %ac_n = select i1 %cnz, i32 %acp, i32 %ac
  %ci_n = add i32 %ci, 1
  %cmore = icmp slt i32 %ci_n, 6
  br i1 %cmore, label %cm_loop, label %build_offs

build_offs:
  %tbl_sz = shl i32 %ac_n, 2
  %data_start = add i32 %w_off, %tbl_sz
  br label %off_loop

off_loop:
  %gi = phi i32 [ 0, %build_offs ], [ %gi_next, %off_next ]
  %ti = phi i32 [ %w_off, %build_offs ], [ %ti_next, %off_next ]
  %co = phi i32 [ %data_start, %build_offs ], [ %co_next, %off_next ]
  %op = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 %gi
  %lp = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 %gi
  %gbit = shl i32 1, %gi
  %gact = and i32 %amask, %gbit
  %is_ga = icmp ne i32 %gact, 0
  br i1 %is_ga, label %off_act, label %off_zero

off_act:
  store i32 %co, ptr %op, align 4
  %tp_p = getelementptr inbounds i8, ptr %payload, i32 %ti
  %glen = call i32 @w_get_u32(ptr %tp_p)
  store i32 %glen, ptr %lp, align 4
  %ti_a = add i32 %ti, 4
  %co_a = add i32 %co, %glen
  br label %off_next

off_zero:
  store i32 0, ptr %op, align 4
  store i32 0, ptr %lp, align 4
  br label %off_next

off_next:
  %ti_next = phi i32 [ %ti_a, %off_act ], [ %ti, %off_zero ]
  %co_next = phi i32 [ %co_a, %off_act ], [ %co, %off_zero ]
  %gi_next = add i32 %gi, 1
  %gmore = icmp slt i32 %gi_next, 6
  br i1 %gmore, label %off_loop, label %dec_planes

dec_planes:
  %p2  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 2
  %p3  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 3
  %p4  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 4
  %p5  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 5
  %p15 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 15
  %p16 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 16
  %p17 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 17
  %p18 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 18
  %p19 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 19
  %p20 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 20
  %p21 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 21
  %p25 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 25
  %p26 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 26
  %p42 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 42
  %p43 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 43

  %pw   = load i32, ptr %p2, align 4
  %ph   = load i32, ptr %p3, align 4
  %uvw  = load i32, ptr %p4, align 4
  %uvh  = load i32, ptr %p5, align 4
  %ry   = load ptr, ptr %p15, align 4
  %ru   = load ptr, ptr %p16, align 4
  %rv   = load ptr, ptr %p17, align 4
  %py   = load ptr, ptr %p18, align 4
  %pu   = load ptr, ptr %p19, align 4
  %pv   = load ptr, ptr %p20, align 4
  %wy   = load ptr, ptr %p21, align 4
  %wu   = load ptr, ptr %p42, align 4
  %wv   = load ptr, ptr %p43, align 4
  %zb   = load ptr, ptr %p25, align 4
  %qscr = load ptr, ptr %p26, align 4

  %pw64  = zext i32 %pw to i64
  %ph64  = zext i32 %ph to i64
  %uvw64 = zext i32 %uvw to i64
  %uvh64 = zext i32 %uvh to i64
  %is_intra = zext i1 %is_key to i32
  %def_a = select i1 %is_key, i64 0, i64 16
  %p50 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 50
  %p51 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 51
  %p52 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 52
  %zpy = load ptr, ptr %p50, align 4
  %zpu = load ptr, ptr %p51, align 4
  %zpv = load ptr, ptr %p52, align 4

  ; --- Optional continuous bilinear STN warp + forward lifting -> Z_ref in z_prev ---
  %use_stn = icmp ne i32 %stn_mode, 0
  br i1 %use_stn, label %do_stn_warp, label %after_stn

do_stn_warp:
  %stn_sh_uv = sub i64 %stn_sh, 1
  call void @aaa_ff_stn_warp_strip(ptr %py, ptr %wy, ptr %flow_u, ptr %flow_v, i64 %pw64, i64 %ph64, i64 %stn_fw, i64 %stn_fh, i64 %stn_sh, i64 0, i64 0, i64 %ph64)
  call void @aaa_ff_stn_warp_strip(ptr %pu, ptr %wu, ptr %flow_u, ptr %flow_v, i64 %uvw64, i64 %uvh64, i64 %stn_fw, i64 %stn_fh, i64 %stn_sh_uv, i64 1, i64 0, i64 %uvh64)
  call void @aaa_ff_stn_warp_strip(ptr %pv, ptr %wv, ptr %flow_u, ptr %flow_v, i64 %uvw64, i64 %uvh64, i64 %stn_fw, i64 %stn_fh, i64 %stn_sh_uv, i64 1, i64 0, i64 %uvh64)
  call void @aaa_ff_residual_in_strip(ptr %wy, ptr %wy, ptr %zpy, i64 %pw64, i64 %ph64, i64 0, i64 0, i64 %ph64)
  call void @w_plane_fwd(ptr %zpy, ptr %ff_w, i64 %pw64, i64 %ph64, i64 %ly)
  call void @aaa_ff_residual_in_strip(ptr %wu, ptr %wu, ptr %zpu, i64 %uvw64, i64 %uvh64, i64 0, i64 0, i64 %uvh64)
  call void @w_plane_fwd(ptr %zpu, ptr %ff_w, i64 %uvw64, i64 %uvh64, i64 %luv)
  call void @aaa_ff_residual_in_strip(ptr %wv, ptr %wv, ptr %zpv, i64 %uvw64, i64 %uvh64, i64 0, i64 0, i64 %uvh64)
  call void @w_plane_fwd(ptr %zpv, ptr %ff_w, i64 %uvw64, i64 %uvh64, i64 %luv)
  br label %after_stn

after_stn:
  ; --- Plane Y: Group 3 FIRST (LL + L(ly-1)..L2), then Groups 0..2 (L1+L0 HL/LH/HH) ---
  %hb_w = lshr i64 %pw64, 1
  %hb_h = lshr i64 %ph64, 1
  %hb1_w = lshr i64 %pw64, 2
  %hb1_h = lshr i64 %ph64, 2
  %hb2_w = lshr i64 %pw64, 3
  %hb2_h = lshr i64 %ph64, 3
  %lsh_1r = sub i64 %ly, 2
  %lsh_0r = sub i64 %ly, 1
  %lsh_1 = select i1 %is_key, i64 -1, i64 %lsh_1r
  %lsh_0 = select i1 %is_key, i64 -1, i64 %lsh_0r
  %y_area_q = mul i64 %hb_w, %hb_h
  %y_area_q1 = lshr i64 %y_area_q, 2
  %qs_hl1 = call i64 @w_band_qstep(i64 %qy64, i64 1, i64 %ly, i64 0, i64 0, i64 0)
  %qs_hh1 = call i64 @w_band_qstep(i64 %qy64, i64 1, i64 %ly, i64 1, i64 0, i64 0)
  %qs_hl0 = call i64 @w_band_qstep(i64 %qy64, i64 0, i64 %ly, i64 0, i64 0, i64 0)
  %qs_hh0 = call i64 @w_band_qstep(i64 %qy64, i64 0, i64 %ly, i64 1, i64 0, i64 0)

  ; Group 3 (Joint A/V Core): LL_Y -> h_V(t) -> V->A Audio Z_A -> h_A(t) -> Y coarse L(ly-1)..L2!
  %is_intra64 = zext i1 %is_key to i64
  %llw_y = lshr i64 %pw64, %ly
  %llh_y = lshr i64 %ph64, %ly
  %llw_u = lshr i64 %uvw64, %luv
  %llh_u = lshr i64 %uvh64, %luv
  %o3p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 3
  %l3p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 3
  %o3  = load i32, ptr %o3p, align 4
  %l3  = load i32, ptr %l3p, align 4
  %has_g3 = icmp sgt i32 %l3, 0
  br i1 %has_g3, label %g3_dec, label %g3_z
g3_dec:
  %l3_64 = zext i32 %l3 to i64
  %g3p = getelementptr inbounds i8, ptr %payload, i32 %o3
  call void @rc_dec_init(ptr %rc, ptr %g3p, i64 %l3_64)
  call void @w_dec_band_range(ptr %rc, ptr %zb, ptr %zpy, ptr %qscr, i64 %pw64, i64 %ph64, i64 %ly, i64 %ly, i64 %ly, i64 1, i64 %qy64, i32 %is_intra, i64 0)
  call void @aaa_av_extract_video_ctx_ff(ptr %zb, ptr %zpy, i64 %pw64, i64 %llw_y, i64 %llh_y, i64 %is_intra64, ptr %ctx_v)
  call void @w_dec_audio_core(ptr %rc, ptr %ctx, i64 %af64, i64 %aq64, i32 %is_intra)
  call void @w_dec_band_range(ptr %rc, ptr %zb, ptr %zpy, ptr %qscr, i64 %pw64, i64 %ph64, i64 %ly, i64 2, i64 %ly, i64 0, i64 %qy64, i32 %is_intra, i64 0)
  br label %do_g0
g3_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 0, i64 0, i64 %hb1_w, i64 %hb1_h, i64 1, i64 %def_a, i64 0)
  call void @aaa_av_extract_video_ctx_ff(ptr %zb, ptr %zpy, i64 %pw64, i64 %llw_y, i64 %llh_y, i64 %is_intra64, ptr %ctx_v)
  br label %do_g0

do_g0:
  ; Group 0: HL1 + HL0
  %o0p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 0
  %l0p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 0
  %o0  = load i32, ptr %o0p, align 4
  %l0  = load i32, ptr %l0p, align 4
  %has_g0 = icmp sgt i32 %l0, 0
  br i1 %has_g0, label %g0_dec, label %g0_z
g0_dec:
  %l0_64 = zext i32 %l0 to i64
  %g0p = getelementptr inbounds i8, ptr %payload, i32 %o0
  call void @rc_dec_init(ptr %rc, ptr %g0p, i64 %l0_64)
  br i1 %is_key, label %g0_d1_a0, label %g0_d1_ad
g0_d1_ad:
  %da0_1r = call i32 @rc_dec_alpha(ptr %rc)
  %da0_1x = zext i32 %da0_1r to i64
  br label %g0_d1_go
g0_d1_a0:
  br label %g0_d1_go
g0_d1_go:
  %da0_1 = phi i64 [ 0, %g0_d1_a0 ], [ %da0_1x, %g0_d1_ad ]
  %g0_1_q7 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qscr, i64 %y_area_q1, i32 1)
  %a0_1_b = icmp sgt i32 %g0_1_q7, 0
  %a0_1 = zext i1 %a0_1_b to i64
  %dq0_1 = call i64 @w_calc_dq_step(i64 %qs_hl1, i32 %g0_1_q7)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 %hb1_w, i64 0, i64 %hb1_w, i64 %hb1_h, i64 %hb2_w, i64 0, i64 %lsh_1, i64 %dq0_1, i64 %da0_1, i64 %a0_1)
  br i1 %is_key, label %g0_d0_a0, label %g0_d0_ad
g0_d0_ad:
  %da0_0r = call i32 @rc_dec_alpha(ptr %rc)
  %da0_0x = zext i32 %da0_0r to i64
  br label %g0_d0_go
g0_d0_a0:
  br label %g0_d0_go
g0_d0_go:
  %da0_0 = phi i64 [ 0, %g0_d0_a0 ], [ %da0_0x, %g0_d0_ad ]
  %g0_q7 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qscr, i64 %y_area_q, i32 1)
  %a0_b = icmp sgt i32 %g0_q7, 0
  %a0 = zext i1 %a0_b to i64
  %dq0 = call i64 @w_calc_dq_step(i64 %qs_hl0, i32 %g0_q7)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 %hb1_w, i64 0, i64 %lsh_0, i64 %dq0, i64 %da0_0, i64 %a0)
  br label %do_g1
g0_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 %hb1_w, i64 0, i64 %hb1_w, i64 %hb1_h, i64 1, i64 %def_a, i64 0)
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 %hb_w, i64 0, i64 %hb_w, i64 %hb_h, i64 1, i64 %def_a, i64 0)
  br label %do_g1

do_g1:
  %o1p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 1
  %l1p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 1
  %o1  = load i32, ptr %o1p, align 4
  %l1  = load i32, ptr %l1p, align 4
  %has_g1 = icmp sgt i32 %l1, 0
  br i1 %has_g1, label %g1_dec, label %g1_z
g1_dec:
  %l1_64 = zext i32 %l1 to i64
  %g1p = getelementptr inbounds i8, ptr %payload, i32 %o1
  call void @rc_dec_init(ptr %rc, ptr %g1p, i64 %l1_64)
  br i1 %is_key, label %g1_d1_a0, label %g1_d1_ad
g1_d1_ad:
  %da1_1r = call i32 @rc_dec_alpha(ptr %rc)
  %da1_1x = zext i32 %da1_1r to i64
  br label %g1_d1_go
g1_d1_a0:
  br label %g1_d1_go
g1_d1_go:
  %da1_1 = phi i64 [ 0, %g1_d1_a0 ], [ %da1_1x, %g1_d1_ad ]
  %g1_1_q7 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qscr, i64 %y_area_q1, i32 1)
  %a1_1_b = icmp sgt i32 %g1_1_q7, 0
  %a1_1 = zext i1 %a1_1_b to i64
  %dq1_1 = call i64 @w_calc_dq_step(i64 %qs_hl1, i32 %g1_1_q7)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 0, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 0, i64 %hb2_h, i64 %lsh_1, i64 %dq1_1, i64 %da1_1, i64 %a1_1)
  br i1 %is_key, label %g1_d0_a0, label %g1_d0_ad
g1_d0_ad:
  %da1_0r = call i32 @rc_dec_alpha(ptr %rc)
  %da1_0x = zext i32 %da1_0r to i64
  br label %g1_d0_go
g1_d0_a0:
  br label %g1_d0_go
g1_d0_go:
  %da1_0 = phi i64 [ 0, %g1_d0_a0 ], [ %da1_0x, %g1_d0_ad ]
  %g1_q7 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qscr, i64 %y_area_q, i32 1)
  %a1_b = icmp sgt i32 %g1_q7, 0
  %a1 = zext i1 %a1_b to i64
  %dq1 = call i64 @w_calc_dq_step(i64 %qs_hl0, i32 %g1_q7)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 0, i64 %hb1_h, i64 %lsh_0, i64 %dq1, i64 %da1_0, i64 %a1)
  br label %do_g2
g1_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 0, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 1, i64 %def_a, i64 0)
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 0, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 1, i64 %def_a, i64 0)
  br label %do_g2

do_g2:
  %o2p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 2
  %l2p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 2
  %o2  = load i32, ptr %o2p, align 4
  %l2  = load i32, ptr %l2p, align 4
  %has_g2 = icmp sgt i32 %l2, 0
  br i1 %has_g2, label %g2_dec, label %g2_z
g2_dec:
  %l2_64 = zext i32 %l2 to i64
  %g2p = getelementptr inbounds i8, ptr %payload, i32 %o2
  call void @rc_dec_init(ptr %rc, ptr %g2p, i64 %l2_64)
  br i1 %is_key, label %g2_d1_a0, label %g2_d1_ad
g2_d1_ad:
  %da2_1r = call i32 @rc_dec_alpha(ptr %rc)
  %da2_1x = zext i32 %da2_1r to i64
  br label %g2_d1_go
g2_d1_a0:
  br label %g2_d1_go
g2_d1_go:
  %da2_1 = phi i64 [ 0, %g2_d1_a0 ], [ %da2_1x, %g2_d1_ad ]
  %g2_1_q7 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qscr, i64 %y_area_q1, i32 1)
  %a2_1_b = icmp sgt i32 %g2_1_q7, 0
  %a2_1 = zext i1 %a2_1_b to i64
  %dq2_1 = call i64 @w_calc_dq_step(i64 %qs_hh1, i32 %g2_1_q7)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 %hb1_w, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 %hb2_w, i64 %hb2_h, i64 %lsh_1, i64 %dq2_1, i64 %da2_1, i64 %a2_1)
  br i1 %is_key, label %g2_d0_a0, label %g2_d0_ad
g2_d0_ad:
  %da2_0r = call i32 @rc_dec_alpha(ptr %rc)
  %da2_0x = zext i32 %da2_0r to i64
  br label %g2_d0_go
g2_d0_a0:
  br label %g2_d0_go
g2_d0_go:
  %da2_0 = phi i64 [ 0, %g2_d0_a0 ], [ %da2_0x, %g2_d0_ad ]
  %g2_q7 = call i32 @aaa_rc_decode_band_fast(ptr %rc, ptr %qscr, i64 %y_area_q, i32 1)
  %a2_b = icmp sgt i32 %g2_q7, 0
  %a2 = zext i1 %a2_b to i64
  %dq2 = call i64 @w_calc_dq_step(i64 %qs_hh0, i32 %g2_q7)
  call void @aaa_ff_latent_cross_dequant_fuse(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 %hb1_w, i64 %hb1_h, i64 %lsh_0, i64 %dq2, i64 %da2_0, i64 %a2)
  br label %y_groups_done
g2_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 %hb1_w, i64 %hb1_h, i64 %hb1_w, i64 %hb1_h, i64 1, i64 %def_a, i64 0)
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpy, ptr %zb, i64 %pw64, i64 %hb_w, i64 %hb_h, i64 %hb_w, i64 %hb_h, i64 1, i64 %def_a, i64 0)
  br label %y_groups_done
y_groups_done:

  ; Save exact reconstructed Y latent -> z_prev_y BEFORE inverse lifting!
  %yb_z0 = mul i32 %pw, %ph
  %yb_z  = shl i32 %yb_z0, 1
  call void @w_memcpy(ptr %zpy, ptr %zb, i32 %yb_z)

  call void @w_plane_inv(ptr %zb, ptr %ff_w, i64 %pw64, i64 %ph64, i64 %ly)
  call void @aaa_ff_recon_out_strip(ptr %zb, ptr %ry, ptr %ry, i64 %pw64, i64 %ph64, i64 0, i64 0, i64 %ph64)

  ; --- Plane U: Group 4 (with A->V reversible coupling from current-frame h_A(t)!) ---
  %o4p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 4
  %l4p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 4
  %o4  = load i32, ptr %o4p, align 4
  %l4  = load i32, ptr %l4p, align 4
  %has_g4 = icmp sgt i32 %l4, 0
  br i1 %has_g4, label %g4_dec, label %g4_z
g4_dec:
  %l4_64 = zext i32 %l4 to i64
  %g4p = getelementptr inbounds i8, ptr %payload, i32 %o4
  call void @rc_dec_init(ptr %rc, ptr %g4p, i64 %l4_64)
  call void @w_dec_band_range(ptr %rc, ptr %zb, ptr %zpu, ptr %qscr, i64 %uvw64, i64 %uvh64, i64 %luv, i64 0, i64 %luv, i64 1, i64 %quv64, i32 %is_intra, i64 1)
  br label %g4_post
g4_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpu, ptr %zb, i64 %uvw64, i64 0, i64 0, i64 %uvw64, i64 %uvh64, i64 1, i64 %def_a, i64 0)
  br label %g4_post
g4_post:
  br i1 %has_aud, label %g4_a2v, label %g4_done
g4_a2v:
  call void @aaa_av_a2v_shift_ll(ptr %zb, i64 %uvw64, i64 %llw_u, i64 %llh_u, ptr %au_w, ptr %ctx_a, i64 0, i64 -1)
  call void @aaa_av_a2v_lms_update(ptr %zb, ptr %zpu, i64 %uvw64, i64 %llw_u, i64 %llh_u, ptr %au_w, ptr %ctx_a, i64 0, i64 %is_intra64)
  br label %g4_done
g4_done:
  %uvb_z0 = mul i32 %uvw, %uvh
  %uvb_z  = shl i32 %uvb_z0, 1
  call void @w_memcpy(ptr %zpu, ptr %zb, i32 %uvb_z)
  call void @w_plane_inv(ptr %zb, ptr %ff_w, i64 %uvw64, i64 %uvh64, i64 %luv)
  call void @aaa_ff_recon_out_strip(ptr %zb, ptr %ru, ptr %ru, i64 %uvw64, i64 %uvh64, i64 0, i64 0, i64 %uvh64)

  ; --- Plane V: Group 5 (with A->V reversible coupling from current-frame h_A(t)!) ---
  %o5p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 35, i32 5
  %l5p = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 36, i32 5
  %o5  = load i32, ptr %o5p, align 4
  %l5  = load i32, ptr %l5p, align 4
  %has_g5 = icmp sgt i32 %l5, 0
  br i1 %has_g5, label %g5_dec, label %g5_z
g5_dec:
  %l5_64 = zext i32 %l5 to i64
  %g5p = getelementptr inbounds i8, ptr %payload, i32 %o5
  call void @rc_dec_init(ptr %rc, ptr %g5p, i64 %l5_64)
  call void @w_dec_band_range(ptr %rc, ptr %zb, ptr %zpv, ptr %qscr, i64 %uvw64, i64 %uvh64, i64 %luv, i64 0, i64 %luv, i64 1, i64 %quv64, i32 %is_intra, i64 1)
  br label %g5_post
g5_z:
  call void @aaa_ff_latent_dequant_fuse_subband(ptr %qscr, ptr %zpv, ptr %zb, i64 %uvw64, i64 0, i64 0, i64 %uvw64, i64 %uvh64, i64 1, i64 %def_a, i64 0)
  br label %g5_post
g5_post:
  br i1 %has_aud, label %g5_a2v, label %g5_done
g5_a2v:
  call void @aaa_av_a2v_shift_ll(ptr %zb, i64 %uvw64, i64 %llw_u, i64 %llh_u, ptr %au_w, ptr %ctx_a, i64 1, i64 -1)
  call void @aaa_av_a2v_lms_update(ptr %zb, ptr %zpv, i64 %uvw64, i64 %llw_u, i64 %llh_u, ptr %au_w, ptr %ctx_a, i64 1, i64 %is_intra64)
  br label %g5_done
g5_done:
  call void @w_memcpy(ptr %zpv, ptr %zb, i32 %uvb_z)
  call void @w_plane_inv(ptr %zb, ptr %ff_w, i64 %uvw64, i64 %uvh64, i64 %luv)
  call void @aaa_ff_recon_out_strip(ptr %zb, ptr %rv, ptr %rv, i64 %uvw64, i64 %uvh64, i64 0, i64 0, i64 %uvh64)
  br label %finish

finish:
  ; Expose just-decoded buffers (ry/ru/rv) via out_y/u/v, then swap rec <-> prev!
  %p22 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 22
  %p23 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 23
  %p24 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 24
  store ptr %ry, ptr %p22, align 4
  store ptr %ru, ptr %p23, align 4
  store ptr %rv, ptr %p24, align 4
  store ptr %py, ptr %p15, align 4
  store ptr %pu, ptr %p16, align 4
  store ptr %pv, ptr %p17, align 4
  store ptr %ry, ptr %p18, align 4
  store ptr %ru, ptr %p19, align 4
  store ptr %rv, ptr %p20, align 4

  store i32 %pl_end, ptr %p12, align 4
  %fidx1 = add i32 %fidx, 1
  store i32 %fidx1, ptr %p13, align 4
  %p37 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 37
  %p38 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 38
  %p39 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 39
  %p40 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 40
  %p41 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 41
  %fbytes_tot = add i32 %tot_pl, 48
  store i32 %af32, ptr %p37, align 4
  store i32 %qy32, ptr %p38, align 4
  store i32 %stn_mode, ptr %p39, align 4
  store i32 %fbytes_tot, ptr %p40, align 4
  store i32 %ft32, ptr %p41, align 4
  ret i32 1
}

; ---------------------------------------------------------------------------
; Export: Query Decoder Info & Live Neural Telemetry (exact 0..22 field API)
; ---------------------------------------------------------------------------
define i32 @aaa_wasm_get_info(i32 %ctx_i32, i32 %field) {
entry:
  %ctx = inttoptr i32 %ctx_i32 to ptr
  switch i32 %field, label %ret_z [
    i32 0,  label %f0
    i32 1,  label %f1
    i32 2,  label %f2
    i32 3,  label %f3
    i32 4,  label %f4
    i32 5,  label %f5
    i32 6,  label %f6
    i32 7,  label %f7
    i32 8,  label %f8
    i32 9,  label %f9
    i32 10, label %f10
    i32 11, label %f11
    i32 12, label %f12
    i32 13, label %f13
    i32 14, label %f14
    i32 15, label %f15
    i32 16, label %f16
    i32 17, label %f17
    i32 18, label %f18
    i32 19, label %f19
    i32 20, label %f20
    i32 21, label %f21
    i32 22, label %f22
  ]
f0:  %g0  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 0
     %v0  = load i32, ptr %g0, align 4
     ret i32 %v0
f1:  %g1  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 1
     %v1  = load i32, ptr %g1, align 4
     ret i32 %v1
f2:  %g2  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 2
     %v2  = load i32, ptr %g2, align 4
     ret i32 %v2
f3:  %g3  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 3
     %v3  = load i32, ptr %g3, align 4
     ret i32 %v3
f4:  %g4  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 4
     %v4  = load i32, ptr %g4, align 4
     ret i32 %v4
f5:  %g5  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 5
     %v5  = load i32, ptr %g5, align 4
     ret i32 %v5
f6:  %g6  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 6
     %v6  = load i32, ptr %g6, align 4
     ret i32 %v6
f7:  %g7  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 7
     %v7  = load i32, ptr %g7, align 4
     ret i32 %v7
f8:  %g8  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 8
     %v8  = load i32, ptr %g8, align 4
     ret i32 %v8
f9:  %g9  = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 22
     %p9  = load ptr, ptr %g9, align 4
     %v9  = ptrtoint ptr %p9 to i32
     ret i32 %v9
f10: %g10 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 23
     %p10 = load ptr, ptr %g10, align 4
     %v10 = ptrtoint ptr %p10 to i32
     ret i32 %v10
f11: %g11 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 24
     %p11 = load ptr, ptr %g11, align 4
     %v11 = ptrtoint ptr %p11 to i32
     ret i32 %v11
f12: %g12 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 28
     %p12 = load ptr, ptr %g12, align 4
     %v12 = ptrtoint ptr %p12 to i32
     ret i32 %v12
f13: %g13 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 37
     %v13 = load i32, ptr %g13, align 4
     ret i32 %v13
f14: %g14 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 38
     %v14 = load i32, ptr %g14, align 4
     ret i32 %v14
f15: %g15 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 0
     %w15 = load i16, ptr %g15, align 2
     %v15 = sext i16 %w15 to i32
     ret i32 %v15
f16: %g16 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 29, i32 1
     %w16 = load i16, ptr %g16, align 2
     %v16 = sext i16 %w16 to i32
     ret i32 %v16
f17: %g17 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 30, i32 32
     %w17 = load i16, ptr %g17, align 2
     %v17 = sext i16 %w17 to i32
     ret i32 %v17
f18: %g18 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 39
     %v18 = load i32, ptr %g18, align 4
     ret i32 %v18
f19: %g19 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 40
     %v19 = load i32, ptr %g19, align 4
     ret i32 %v19
f20: %g20 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 13
     %v20 = load i32, ptr %g20, align 4
     ret i32 %v20
f21: %g21 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 14
     %v21 = load i32, ptr %g21, align 4
     ret i32 %v21
f22: %g22 = getelementptr inbounds %WasmCtx, ptr %ctx, i32 0, i32 41
     %v22 = load i32, ptr %g22, align 4
     ret i32 %v22
ret_z:
  ret i32 0
}
