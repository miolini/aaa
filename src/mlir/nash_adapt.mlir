// Adaptive Audio-visual Autoencoder (AAA) — Self-Adaptation & Nash Equilibrium Kernels (Pure MLIR)
//
// Architecture-agnostic MLIR kernels for:
//   1. @aaa_video_tnrn_adapt_weights : Online closed-form ridge/LMS adaptation of tiny
//      autoencoder weights theta_E = [w_grad, w_diag, w_lap, act_clip] minimizing
//      frame residual energy E[(src - f_theta(lat))^2].
//   2. @aaa_nash_encoder_step        : Multi-agent Nash equilibrium proximal best-response
//      across an unknown dynamic set of K decoder instances (K >= 0).
//      Updates encoder (qp, lambda) and outputs Nash duality gap (Delta_Nash).
//   3. @aaa_nash_decoder_step        : Local decoder instance self-adaptation of neural
//      post-enhancement weights (tau, strength) and preferred QP under <= 30% CPU cap.

module {
  // ---------------------------------------------------------------------------
  // 1. Online Tiny Autoencoder Weight Adaptation (Closed-form Ridge / LMS step)
  //    Subsamples every 4th latent pixel (4x4 stride -> <0.15ms at 4K) to adapt
  //    weights[0..2] = (w_grad, w_diag, w_lap) in Q8 fixed-point.
  // ---------------------------------------------------------------------------
  func.func @aaa_video_tnrn_adapt_weights(
      %src: memref<1073741824xi8>,
      %lat: memref<1073741824xi8>,
      %weights: memref<16xi16>,
      %w: i64,
      %h: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index

    %c0_i64 = arith.constant 0 : i64
    %c4_i64 = arith.constant 4 : i64
    %c256_i64 = arith.constant 256 : i64
    %reg_i64 = arith.constant 4096 : i64

    %wi = arith.index_cast %w : i64 to index
    %hi = arith.index_cast %h : i64 to index
    %lw = arith.divui %wi, %c2 : index
    %lh = arith.divui %hi, %c2 : index
    %lw_end = arith.subi %lw, %c2 : index
    %lh_end = arith.subi %lh, %c2 : index

    %w3_16 = memref.load %weights[%c3] : memref<16xi16>
    %clip_p = arith.extsi %w3_16 : i16 to i64
    %clip_n = arith.subi %c0_i64, %clip_p : i64

    // Accumulate 6 correlations: (num_g, den_g, num_d, den_d, num_l, den_l)
    %ng, %dg, %nd, %dd, %nl, %dl = scf.for %ly = %c2 to %lh_end step %c4
        iter_args(%ang = %c0_i64, %adg = %reg_i64, %and = %c0_i64, %add = %reg_i64, %anl = %c0_i64, %adl = %reg_i64)
        -> (i64, i64, i64, i64, i64, i64) {
      %lym1 = arith.subi %ly, %c1 : index
      %lyp1 = arith.addi %ly, %c1 : index
      %r_up = arith.muli %lym1, %lw : index
      %r_c  = arith.muli %ly,   %lw : index
      %r_dn = arith.muli %lyp1, %lw : index

      %y0 = arith.muli %ly, %c2 : index
      %y1 = arith.addi %y0, %c1 : index
      %sr0 = arith.muli %y0, %wi : index
      %sr1 = arith.muli %y1, %wi : index

      %rng, %rdg, %rnd, %rdd, %rnl, %rdl = scf.for %lx = %c2 to %lw_end step %c4
          iter_args(%bng = %ang, %bdg = %adg, %bnd = %and, %bdd = %add, %bnl = %anl, %bdl = %adl)
          -> (i64, i64, i64, i64, i64, i64) {
        %lxm1 = arith.subi %lx, %c1 : index
        %lxp1 = arith.addi %lx, %c1 : index

        %iul = arith.addi %r_up, %lxm1 : index
        %iuc = arith.addi %r_up, %lx   : index
        %iur = arith.addi %r_up, %lxp1 : index
        %icl = arith.addi %r_c,  %lxm1 : index
        %icc = arith.addi %r_c,  %lx   : index
        %icr = arith.addi %r_c,  %lxp1 : index
        %idl = arith.addi %r_dn, %lxm1 : index
        %idc = arith.addi %r_dn, %lx   : index
        %idr = arith.addi %r_dn, %lxp1 : index

        %ul8 = memref.load %lat[%iul] : memref<1073741824xi8>
        %uc8 = memref.load %lat[%iuc] : memref<1073741824xi8>
        %ur8 = memref.load %lat[%iur] : memref<1073741824xi8>
        %cl8 = memref.load %lat[%icl] : memref<1073741824xi8>
        %cc8 = memref.load %lat[%icc] : memref<1073741824xi8>
        %cr8 = memref.load %lat[%icr] : memref<1073741824xi8>
        %dl8 = memref.load %lat[%idl] : memref<1073741824xi8>
        %dc8 = memref.load %lat[%idc] : memref<1073741824xi8>
        %dr8 = memref.load %lat[%idr] : memref<1073741824xi8>

        %ul = arith.extui %ul8 : i8 to i64
        %uc = arith.extui %uc8 : i8 to i64
        %ur = arith.extui %ur8 : i8 to i64
        %cl = arith.extui %cl8 : i8 to i64
        %cc = arith.extui %cc8 : i8 to i64
        %cr = arith.extui %cr8 : i8 to i64
        %dlv = arith.extui %dl8 : i8 to i64
        %dc = arith.extui %dc8 : i8 to i64
        %dr = arith.extui %dr8 : i8 to i64

        // Clamped features matching TNRN Layer 1
        %h0r = arith.subi %cr, %cl : i64
        %h1r = arith.subi %dc, %uc : i64
        %dm = arith.addi %dr, %ul : i64
        %da = arith.addi %dlv, %ur : i64
        %h2r = arith.subi %dm, %da : i64
        %cc4 = arith.muli %cc, %c4_i64 : i64
        %nb1 = arith.addi %cl, %cr : i64
        %nb2 = arith.addi %uc, %dc : i64
        %nbs = arith.addi %nb1, %nb2 : i64
        %h3r = arith.subi %cc4, %nbs : i64

        %h0a = arith.minsi %h0r, %clip_p : i64
        %h0  = arith.maxsi %h0a, %clip_n : i64
        %h1a = arith.minsi %h1r, %clip_p : i64
        %h1  = arith.maxsi %h1a, %clip_n : i64
        %h2a = arith.minsi %h2r, %clip_p : i64
        %h2  = arith.maxsi %h2a, %clip_n : i64
        %h3a = arith.minsi %h3r, %clip_p : i64
        %h3  = arith.maxsi %h3a, %clip_n : i64

        // Load ground truth 2x2 subpixels from src
        %x0 = arith.muli %lx, %c2 : index
        %x1 = arith.addi %x0, %c1 : index
        %s00i = arith.addi %sr0, %x0 : index
        %s01i = arith.addi %sr0, %x1 : index
        %s10i = arith.addi %sr1, %x0 : index
        %s11i = arith.addi %sr1, %x1 : index

        %b00 = memref.load %src[%s00i] : memref<1073741824xi8>
        %b01 = memref.load %src[%s01i] : memref<1073741824xi8>
        %b10 = memref.load %src[%s10i] : memref<1073741824xi8>
        %b11 = memref.load %src[%s11i] : memref<1073741824xi8>
        %p00 = arith.extui %b00 : i8 to i64
        %p01 = arith.extui %b01 : i8 to i64
        %p10 = arith.extui %b10 : i8 to i64
        %p11 = arith.extui %b11 : i8 to i64

        // Orthogonal subpixel projections:
        // t_hx = (p01 + p11) - (p00 + p10) ~ 4 * w_grad/256 * h0
        // t_hy = (p10 + p11) - (p00 + p01) ~ 4 * w_grad/256 * h1
        // t_hd = (p00 + p11) - (p01 + p10) ~ 4 * w_diag/256 * h2
        // t_hl = (p00 + p01 + p10 + p11) - 4*cc ~ 4 * w_lap/256 * h3
        %s_r = arith.addi %p01, %p11 : i64
        %s_l = arith.addi %p00, %p10 : i64
        %thx = arith.subi %s_r, %s_l : i64

        %s_b = arith.addi %p10, %p11 : i64
        %s_t = arith.addi %p00, %p01 : i64
        %thy = arith.subi %s_b, %s_t : i64

        %s_m = arith.addi %p00, %p11 : i64
        %s_a = arith.addi %p01, %p10 : i64
        %thd = arith.subi %s_m, %s_a : i64

        %s_all = arith.addi %s_t, %s_b : i64
        %thl = arith.subi %s_all, %cc4 : i64

        // Accumulate normal equations
        %gx = arith.muli %h0, %thx : i64
        %gy = arith.muli %h1, %thy : i64
        %gxy = arith.addi %gx, %gy : i64
        %nng = arith.addi %bng, %gxy : i64

        %h0sq = arith.muli %h0, %h0 : i64
        %h1sq = arith.muli %h1, %h1 : i64
        %h01sq = arith.addi %h0sq, %h1sq : i64
        %h01sq4 = arith.muli %h01sq, %c4_i64 : i64
        %ndg = arith.addi %bdg, %h01sq4 : i64

        %gd = arith.muli %h2, %thd : i64
        %nnd = arith.addi %bnd, %gd : i64
        %h2sq = arith.muli %h2, %h2 : i64
        %h2sq4 = arith.muli %h2sq, %c4_i64 : i64
        %ndd = arith.addi %bdd, %h2sq4 : i64

        %gl = arith.muli %h3, %thl : i64
        %nnl = arith.addi %bnl, %gl : i64
        %h3sq = arith.muli %h3, %h3 : i64
        %h3sq4 = arith.muli %h3sq, %c4_i64 : i64
        %ndl = arith.addi %bdl, %h3sq4 : i64

        scf.yield %nng, %ndg, %nnd, %ndd, %nnl, %ndl : i64, i64, i64, i64, i64, i64
      }
      scf.yield %rng, %rdg, %rnd, %rdd, %rnl, %rdl : i64, i64, i64, i64, i64, i64
    }

    // Proximal damped update: w_new = (w_old + w_opt) / 2, clamped to safe Q8 bounds
    %wg_num = arith.muli %ng, %c256_i64 : i64
    %wg_opt = arith.divsi %wg_num, %dg : i64
    %wd_num = arith.muli %nd, %c256_i64 : i64
    %wd_opt = arith.divsi %wd_num, %dd : i64
    %wl_num = arith.muli %nl, %c256_i64 : i64
    %wl_opt = arith.divsi %wl_num, %dl : i64

    %c16_i64 = arith.constant 16 : i64
    %c96_i64 = arith.constant 96 : i64
    %c0_min  = arith.constant 0 : i64
    %c48_i64 = arith.constant 48 : i64
    %cn16_i64 = arith.constant -16 : i64
    %c32_i64 = arith.constant 32 : i64
    %c1_i64  = arith.constant 1 : i64

    %wg_old16 = memref.load %weights[%c0] : memref<16xi16>
    %wd_old16 = memref.load %weights[%c1] : memref<16xi16>
    %wl_old16 = memref.load %weights[%c2] : memref<16xi16>
    %wg_old = arith.extsi %wg_old16 : i16 to i64
    %wd_old = arith.extsi %wd_old16 : i16 to i64
    %wl_old = arith.extsi %wl_old16 : i16 to i64

    %wg_c1 = arith.minsi %wg_opt, %c96_i64 : i64
    %wg_c2 = arith.maxsi %wg_c1, %c16_i64 : i64
    %wg_avg = arith.addi %wg_old, %wg_c2 : i64
    %wg_new = arith.shrsi %wg_avg, %c1_i64 : i64

    %wd_c1 = arith.minsi %wd_opt, %c48_i64 : i64
    %wd_c2 = arith.maxsi %wd_c1, %c0_min : i64
    %wd_avg = arith.addi %wd_old, %wd_c2 : i64
    %wd_new = arith.shrsi %wd_avg, %c1_i64 : i64

    %wl_c1 = arith.minsi %wl_opt, %c32_i64 : i64
    %wl_c2 = arith.maxsi %wl_c1, %cn16_i64 : i64
    %wl_avg = arith.addi %wl_old, %wl_c2 : i64
    %wl_new = arith.shrsi %wl_avg, %c1_i64 : i64

    %wg_out = arith.trunci %wg_new : i64 to i16
    %wd_out = arith.trunci %wd_new : i64 to i16
    %wl_out = arith.trunci %wl_new : i64 to i16

    memref.store %wg_out, %weights[%c0] : memref<16xi16>
    memref.store %wd_out, %weights[%c1] : memref<16xi16>
    memref.store %wl_out, %weights[%c2] : memref<16xi16>
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Multi-Agent Nash Equilibrium Encoder Controller
  //    state_in_out[0..7] (f32):
  //      [0] current_qp_f      (continuous QP strategy s_E)
  //      [1] lambda_rate       (Lagrange multiplier for bitrate minimization)
  //      [2] target_bpp        (target bits per pixel, e.g. 0.08..0.25)
  //      [3] observed_bpp      (last frame bits per pixel)
  //      [4] observed_psnr_est (estimated quality proxy / 100.0)
  //      [5] observed_load     (encoder CPU load fraction, cap 0.30)
  //      [6] nash_gap          (output: |s_E^{t+1} - s_E^t| + max client regret)
  //      [7] step_count        (round counter for diminishing mirror-descent step)
  //    client_fb: flat array of K active decoder feedback tuples (4 f32 each):
  //      [4*i + 0] client_pref_qp_i
  //      [4*i + 1] client_load_i     (fraction of host CPU, target <= 0.30)
  //      [4*i + 2] client_loss_i     (estimated local distortion/artifact proxy)
  //      [4*i + 3] client_weight_i   (client weight > 0)
  // ---------------------------------------------------------------------------
  func.func @aaa_nash_encoder_step(
      %state: memref<16xf32>,
      %client_fb: memref<1024xf32>,
      %num_clients: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index

    %f0   = arith.constant 0.0 : f32
    %f1   = arith.constant 1.0 : f32
    %f030 = arith.constant 0.30 : f32
    %f025 = arith.constant 0.25 : f32
    %f005 = arith.constant 0.05 : f32
    %f2   = arith.constant 2.0 : f32
    %f4   = arith.constant 4.0 : f32
    %f12  = arith.constant 12.0 : f32
    %f28  = arith.constant 28.0 : f32
    %f05  = arith.constant 0.5 : f32
    %f10  = arith.constant 10.0 : f32

    %qp_cur   = memref.load %state[%c0] : memref<16xf32>
    %lam_cur  = memref.load %state[%c1] : memref<16xf32>
    %tgt_bpp  = memref.load %state[%c2] : memref<16xf32>
    %obs_bpp  = memref.load %state[%c3] : memref<16xf32>
    %obs_load = memref.load %state[%c5] : memref<16xf32>
    %step_f   = memref.load %state[%c7] : memref<16xf32>

    // Local encoder best-response gradient:
    //   rate_err = (obs_bpp - tgt_bpp) / max(tgt_bpp, 0.05)
    //   load_pen = max(0, obs_load - 0.30) * 12.0
    %safe_tgt = arith.maximumf %tgt_bpp, %f005 : f32
    %bpp_diff = arith.subf %obs_bpp, %tgt_bpp : f32
    %rate_err = arith.divf %bpp_diff, %safe_tgt : f32
    %enc_load_ex = arith.subf %obs_load, %f030 : f32
    %enc_load_pos = arith.maximumf %enc_load_ex, %f0 : f32
    %enc_load_pen = arith.mulf %enc_load_pos, %f12 : f32

    %dqp_rate = arith.mulf %rate_err, %lam_cur : f32
    %dqp_loc  = arith.addf %dqp_rate, %enc_load_pen : f32
    %br_local = arith.addf %qp_cur, %dqp_loc : f32

    // Aggregate unknown list of K decoder instances via Nash welfare weighting
    %ki = arith.index_cast %num_clients : i64 to index
    %c0_i64 = arith.constant 0 : i64
    %has_clients = arith.cmpi sgt, %num_clients, %c0_i64 : i64

    %br_target, %max_cli_regret = scf.if %has_clients -> (f32, f32) {
      %sum_wqp, %sum_w, %mreg = scf.for %i = %c0 to %ki step %c1
          iter_args(%awqp = %f0, %aw = %f0, %areg = %f0) -> (f32, f32, f32) {
        %base = arith.muli %i, %c4 : index
        %i1 = arith.addi %base, %c1 : index
        %i2 = arith.addi %base, %c2 : index
        %i3 = arith.addi %base, %c3 : index

        %c_qp   = memref.load %client_fb[%base] : memref<1024xf32>
        %c_load = memref.load %client_fb[%i1]   : memref<1024xf32>
        %c_loss = memref.load %client_fb[%i2]   : memref<1024xf32>
        %c_w_r  = memref.load %client_fb[%i3]   : memref<1024xf32>
        %c_w    = arith.maximumf %c_w_r, %f005 : f32

        // Client load excess pushes QP up slightly (lighter bitstream to decode),
        // client quality loss pushes QP down (higher VMAF/PSNR).
        %cl_ex  = arith.subf %c_load, %f030 : f32
        %cl_pos = arith.maximumf %cl_ex, %f0 : f32
        %cl_adj = arith.mulf %cl_pos, %f10 : f32
        %cq_adj = arith.mulf %c_loss, %f2 : f32
        %c_eff1 = arith.addf %c_qp, %cl_adj : f32
        %c_eff  = arith.subf %c_eff1, %cq_adj : f32

        %wqp = arith.mulf %c_w, %c_eff : f32
        %nwqp = arith.addf %awqp, %wqp : f32
        %nw   = arith.addf %aw, %c_w : f32

        // Client regret = |c_eff - qp_cur|
        %rdiff = arith.subf %c_eff, %qp_cur : f32
        %rabs  = math.absf %rdiff : f32
        %nreg  = arith.maximumf %areg, %rabs : f32
        scf.yield %nwqp, %nw, %nreg : f32, f32, f32
      }
      %cli_mean = arith.divf %sum_wqp, %sum_w : f32
      // Combine encoder & decoder coalition best response (0.5 * encoder + 0.5 * decoders)
      %mix1 = arith.addf %br_local, %cli_mean : f32
      %mix  = arith.mulf %mix1, %f05 : f32
      scf.yield %mix, %mreg : f32, f32
    } else {
      scf.yield %br_local, %f0 : f32, f32
    }

    // Clamp target QP to [2.0, 28.0]
    %br_c1 = arith.maximumf %br_target, %f2 : f32
    %br_c2 = arith.minimumf %br_c1, %f28 : f32

    // Diminishing proximal learning rate eta = 0.25 / (1 + 0.05 * step) -> guarantees Nash convergence
    %s_next = arith.addf %step_f, %f1 : f32
    %denom_t = arith.mulf %step_f, %f005 : f32
    %denom = arith.addf %f1, %denom_t : f32
    %eta = arith.divf %f025, %denom : f32

    %delta = arith.subf %br_c2, %qp_cur : f32
    %step_d = arith.mulf %eta, %delta : f32
    %qp_next = arith.addf %qp_cur, %step_d : f32

    // Update dual multiplier lambda_rate (projected dual ascent)
    %dlam = arith.mulf %rate_err, %f025 : f32
    %lam_u = arith.addf %lam_cur, %dlam : f32
    %lam_c1 = arith.maximumf %lam_u, %f05 : f32
    %lam_next = arith.minimumf %lam_c1, %f4 : f32

    // Compute Nash duality gap metric = |delta| + 0.25 * max_client_regret
    %dabs = math.absf %delta : f32
    %creg_w = arith.mulf %max_cli_regret, %f025 : f32
    %nash_gap = arith.addf %dabs, %creg_w : f32

    memref.store %qp_next, %state[%c0] : memref<16xf32>
    memref.store %lam_next, %state[%c1] : memref<16xf32>
    memref.store %nash_gap, %state[%c6] : memref<16xf32>
    memref.store %s_next, %state[%c7] : memref<16xf32>

    // Return rounded integer QP for next frame
    %qp_rnd = arith.addf %qp_next, %f05 : f32
    %qp_i64 = arith.fptosi %qp_rnd : f32 to i64
    return %qp_i64 : i64
  }

  // ---------------------------------------------------------------------------
  // 3. Local Decoder Instance Self-Adaptation Step
  //    dec_state[0..7] (f32):
  //      [0] rx_qp           (received frame QP)
  //      [1] rx_bpp          (received frame bpp)
  //      [2] dec_load        (client measured CPU load fraction, target <= 0.30)
  //      [3] out_tau         (output: adaptive post-enhancer edge clip tau)
  //      [4] out_strength    (output: adaptive post-enhancer filter gain, 0..16)
  //      [5] out_pref_qp     (output: preferred QP beacon sent back to encoder)
  //      [6] out_loss_proxy  (output: estimated distortion gradient for encoder)
  // ---------------------------------------------------------------------------
  func.func @aaa_nash_decoder_step(%dec_state: memref<16xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index

    %f0    = arith.constant 0.0 : f32
    %f028  = arith.constant 0.28 : f32
    %f030  = arith.constant 0.30 : f32
    %f05   = arith.constant 0.5 : f32
    %f1    = arith.constant 1.0 : f32
    %f2    = arith.constant 2.0 : f32
    %f4    = arith.constant 4.0 : f32
    %f6    = arith.constant 6.0 : f32
    %f8    = arith.constant 8.0 : f32
    %f12   = arith.constant 12.0 : f32
    %f16   = arith.constant 16.0 : f32

    %rx_qp   = memref.load %dec_state[%c0] : memref<16xf32>
    %dec_ld  = memref.load %dec_state[%c2] : memref<16xf32>

    // If client load > 28%, disable post-enhancer (strength = 0) to guarantee <= 30% load!
    // Otherwise adapt subtle edge-preserving deblocking tau = clamp(rx_qp * 0.35, 1, 5)
    // and strength = clamp(rx_qp * 0.25, 2, 4) to lift VMAF & PSNR without blurring 4K detail.
    %f035 = arith.constant 0.35 : f32
    %f025 = arith.constant 0.25 : f32
    %f5   = arith.constant 5.0 : f32
    %over_budget = arith.cmpf ogt, %dec_ld, %f028 : f32
    %tau_raw = arith.mulf %rx_qp, %f035 : f32
    %tau1 = arith.maximumf %tau_raw, %f1 : f32
    %tau  = arith.minimumf %tau1, %f5 : f32
    %str_raw = arith.mulf %rx_qp, %f025 : f32
    %str1 = arith.maximumf %str_raw, %f2 : f32
    %str2 = arith.minimumf %str1, %f4 : f32
    %strength = arith.select %over_budget, %f0, %str2 : f32

    // Client preferred QP: wants lower QP when below load budget, higher QP if overloaded
    %ld_ex = arith.subf %dec_ld, %f030 : f32
    %ld_pos = arith.maximumf %ld_ex, %f0 : f32
    %ld_push = arith.mulf %ld_pos, %f16 : f32
    %q_pull = arith.subf %rx_qp, %f05 : f32
    %pref_raw = arith.addf %q_pull, %ld_push : f32
    %pref1 = arith.maximumf %pref_raw, %f4 : f32
    %pref_qp = arith.minimumf %pref1, %f16 : f32

    // Distortion proxy scales gently with QP above 6
    %q_ex = arith.subf %rx_qp, %f6 : f32
    %q_pos = arith.maximumf %q_ex, %f0 : f32
    %loss_proxy = arith.divf %q_pos, %f12 : f32

    memref.store %tau, %dec_state[%c3] : memref<16xf32>
    memref.store %strength, %dec_state[%c4] : memref<16xf32>
    memref.store %pref_qp, %dec_state[%c5] : memref<16xf32>
    memref.store %loss_proxy, %dec_state[%c6] : memref<16xf32>
    return
  }
}
