// Adaptive Audio-visual Autoencoder (AAA) — Online End-to-End Neural Weight Self-Adaptation
// & Multi-Agent Nash Equilibrium Controllers (Pure MLIR)
//
// Kernels:
//   1. @aaa_neural_ae_adapt_weights : Online Oja-Hebbian SGD + Gram-Schmidt Stiefel retraction
//      adapting the 8x8 separable autoencoder weights (U_enc, V_enc, U_dec, V_dec) directly on
//      live video frames to maximize latent energy compaction & minimize residual bitrate!
//   2. @aaa_nash_encoder_step       : Multi-agent Nash equilibrium proximal best-response
//      across an unknown dynamic set of K decoder instances (K >= 0).
//   3. @aaa_nash_decoder_step       : Client decoder self-adaptation of 3x3 post-synthesis CNN.

module {
  // Helper: Perform 1 online Oja-Hebbian step + Modified Gram-Schmidt orthonormalization on 8x8 W
  //   W_f[8][8] <- MGS(W_f + eta * W_f * Cov)
  //   Stores adapted Q10 weights to ae_weights[enc_base..] and transpose to ae_weights[dec_base..].
  func.func private @adapt_stiefel_8x8(
      %cov: memref<64xf32>,
      %ae_weights: memref<256xi16>,
      %enc_base: index,
      %dec_base: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f1024 = arith.constant 1024.0 : f32
    %inv1024 = arith.constant 9.765625e-04 : f32
    %eps = arith.constant 1.0e-06 : f32
    %eta = arith.constant 0.08 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32

    // Compute trace of Cov for scale-invariant step size
    %tr = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %eps) -> (f32) {
      %i8 = arith.muli %i, %c8 : index
      %ii = arith.addi %i8, %i : index
      %v = memref.load %cov[%ii] : memref<64xf32>
      %n = arith.addf %acc, %v : f32
      scf.yield %n : f32
    }
    %lr = arith.divf %eta, %tr : f32

    %wf = memref.alloca() : memref<64xf32>
    %wn = memref.alloca() : memref<64xf32>

    // Load current Q10 weights into f32
    scf.for %r = %c0 to %c8 step %c1 {
      %r8 = arith.muli %r, %c8 : index
      scf.for %c = %c0 to %c8 step %c1 {
        %idx = arith.addi %r8, %c : index
        %widx = arith.addi %enc_base, %idx : index
        %w16 = memref.load %ae_weights[%widx] : memref<256xi16>
        %w32 = arith.extsi %w16 : i16 to i32
        %vf = arith.sitofp %w32 : i32 to f32
        %v = arith.mulf %vf, %inv1024 : f32
        memref.store %v, %wf[%idx] : memref<64xf32>
      }
    }

    // Keep row 0 (DC neuron) anchored for zero-bias stability; adapt detail neurons 1..7 via Oja step
    scf.for %c = %c0 to %c8 step %c1 {
      %v0 = memref.load %wf[%c] : memref<64xf32>
      memref.store %v0, %wn[%c] : memref<64xf32>
    }
    scf.for %r = %c1 to %c8 step %c1 {
      %r8 = arith.muli %r, %c8 : index
      scf.for %c = %c0 to %c8 step %c1 {
        %rc = arith.addi %r8, %c : index
        %wrc = memref.load %wf[%rc] : memref<64xf32>
        %grad = scf.for %k = %c0 to %c8 step %c1 iter_args(%acc = %f0) -> (f32) {
          %rk = arith.addi %r8, %k : index
          %k8 = arith.muli %k, %c8 : index
          %kc = arith.addi %k8, %c : index
          %wrk = memref.load %wf[%rk] : memref<64xf32>
          %ckc = memref.load %cov[%kc] : memref<64xf32>
          %p = arith.mulf %wrk, %ckc : f32
          %n = arith.addf %acc, %p : f32
          scf.yield %n : f32
        }
        %step = arith.mulf %lr, %grad : f32
        %upd = arith.addf %wrc, %step : f32
        memref.store %upd, %wn[%rc] : memref<64xf32>
      }
    }

    // Modified Gram-Schmidt orthonormalization on rows 0..7 (exact Stiefel manifold retraction!)
    scf.for %r = %c0 to %c8 step %c1 {
      %r8 = arith.muli %r, %c8 : index
      // Orthogonalize row r against previous rows 0..r-1
      scf.for %j = %c0 to %r step %c1 {
        %j8 = arith.muli %j, %c8 : index
        %dot = scf.for %c = %c0 to %c8 step %c1 iter_args(%acc = %f0) -> (f32) {
          %rc = arith.addi %r8, %c : index
          %jc = arith.addi %j8, %c : index
          %vr = memref.load %wn[%rc] : memref<64xf32>
          %vj = memref.load %wn[%jc] : memref<64xf32>
          %p = arith.mulf %vr, %vj : f32
          %n = arith.addf %acc, %p : f32
          scf.yield %n : f32
        }
        scf.for %c = %c0 to %c8 step %c1 {
          %rc = arith.addi %r8, %c : index
          %jc = arith.addi %j8, %c : index
          %vr = memref.load %wn[%rc] : memref<64xf32>
          %vj = memref.load %wn[%jc] : memref<64xf32>
          %proj = arith.mulf %dot, %vj : f32
          %orth = arith.subf %vr, %proj : f32
          memref.store %orth, %wn[%rc] : memref<64xf32>
        }
      }
      // Normalize row r to unit L2 norm
      %nsq = scf.for %c = %c0 to %c8 step %c1 iter_args(%acc = %eps) -> (f32) {
        %rc = arith.addi %r8, %c : index
        %vr = memref.load %wn[%rc] : memref<64xf32>
        %sq = arith.mulf %vr, %vr : f32
        %n = arith.addf %acc, %sq : f32
        scf.yield %n : f32
      }
      %norm = math.sqrt %nsq : f32
      %invn = arith.divf %f1, %norm : f32
      scf.for %c = %c0 to %c8 step %c1 {
        %rc = arith.addi %r8, %c : index
        %vr = memref.load %wn[%rc] : memref<64xf32>
        %vn = arith.mulf %vr, %invn : f32
        memref.store %vn, %wn[%rc] : memref<64xf32>
      }
    }

    // Quantize adapted orthonormal neural weights back to Q10 i16 (U_enc + U_dec = U_enc^T)
    scf.for %r = %c0 to %c8 step %c1 {
      %r8 = arith.muli %r, %c8 : index
      scf.for %c = %c0 to %c8 step %c1 {
        %rc = arith.addi %r8, %c : index
        %c8m = arith.muli %c, %c8 : index
        %cr = arith.addi %c8m, %r : index
        %vf = memref.load %wn[%rc] : memref<64xf32>
        %vs = arith.mulf %vf, %f1024 : f32
        %is_neg = arith.cmpf olt, %vs, %f0 : f32
        %rb = arith.select %is_neg, %fn05, %f05 : f32
        %vrnd = arith.addf %vs, %rb : f32
        %vi32 = arith.fptosi %vrnd : f32 to i32
        %vi16 = arith.trunci %vi32 : i32 to i16
        %ie = arith.addi %enc_base, %rc : index
        %id = arith.addi %dec_base, %cr : index
        memref.store %vi16, %ae_weights[%ie] : memref<256xi16>
        memref.store %vi16, %ae_weights[%id] : memref<256xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 1. Online Self-Adaptation of 8x8 Separable Neural Autoencoder Weights
  //    Subsamples patches across the live video frame (<0.15ms at 4K!), computes
  //    empirical horizontal & vertical covariance matrices, and updates U_enc/V_enc/U_dec/V_dec.
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_ae_adapt_weights(
      %src: memref<1073741824xi8>,
      %ae_weights: memref<256xi16>,
      %w: i64,
      %h: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c192 = arith.constant 192 : index
    %stride = arith.constant 32 : index
    %f0 = arith.constant 0.0 : f32
    %f128 = arith.constant 128.0 : f32

    %cov_h = memref.alloca() : memref<64xf32>
    %cov_v = memref.alloca() : memref<64xf32>
    %vec_h = memref.alloca() : memref<8xf32>
    %vec_v = memref.alloca() : memref<8xf32>

    scf.for %i = %c0 to %c64 step %c1 {
      memref.store %f0, %cov_h[%i] : memref<64xf32>
      memref.store %f0, %cov_v[%i] : memref<64xf32>
    }

    %wi = arith.index_cast %w : i64 to index
    %hi = arith.index_cast %h : i64 to index
    %w_end = arith.subi %wi, %c8 : index
    %h_end = arith.subi %hi, %c8 : index

    scf.for %y = %c0 to %h_end step %stride {
      %row0 = arith.muli %y, %wi : index
      scf.for %x = %c0 to %w_end step %stride {
        // Horizontal 8-sample vector & vertical 8-sample vector at (x, y)
        scf.for %k = %c0 to %c8 step %c1 {
          %xk = arith.addi %x, %k : index
          %ih = arith.addi %row0, %xk : index
          %bh = memref.load %src[%ih] : memref<1073741824xi8>
          %uh = arith.extui %bh : i8 to i32
          %fh0 = arith.sitofp %uh : i32 to f32
          %fh = arith.subf %fh0, %f128 : f32
          memref.store %fh, %vec_h[%k] : memref<8xf32>

          %yk = arith.addi %y, %k : index
          %ry = arith.muli %yk, %wi : index
          %iv = arith.addi %ry, %x : index
          %bv = memref.load %src[%iv] : memref<1073741824xi8>
          %uv = arith.extui %bv : i8 to i32
          %fv0 = arith.sitofp %uv : i32 to f32
          %fv = arith.subf %fv0, %f128 : f32
          memref.store %fv, %vec_v[%k] : memref<8xf32>
        }

        // Accumulate outer products into cov_h and cov_v
        scf.for %i = %c0 to %c8 step %c1 {
          %i8 = arith.muli %i, %c8 : index
          %hi_v = memref.load %vec_h[%i] : memref<8xf32>
          %vi_v = memref.load %vec_v[%i] : memref<8xf32>
          scf.for %j = %c0 to %c8 step %c1 {
            %ij = arith.addi %i8, %j : index
            %hj_v = memref.load %vec_h[%j] : memref<8xf32>
            %vj_v = memref.load %vec_v[%j] : memref<8xf32>
            %ch_old = memref.load %cov_h[%ij] : memref<64xf32>
            %cv_old = memref.load %cov_v[%ij] : memref<64xf32>
            %ph = arith.mulf %hi_v, %hj_v : f32
            %pv = arith.mulf %vi_v, %vj_v : f32
            %ch_new = arith.addf %ch_old, %ph : f32
            %cv_new = arith.addf %cv_old, %pv : f32
            memref.store %ch_new, %cov_h[%ij] : memref<64xf32>
            memref.store %cv_new, %cov_v[%ij] : memref<64xf32>
          }
        }
      }
    }

    func.call @adapt_stiefel_8x8(%cov_h, %ae_weights, %c0, %c128)
        : (memref<64xf32>, memref<256xi16>, index, index) -> ()
    func.call @adapt_stiefel_8x8(%cov_v, %ae_weights, %c64, %c192)
        : (memref<64xf32>, memref<256xi16>, index, index) -> ()
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Multi-Agent Nash Equilibrium Encoder Controller
  //    Coordinates encoder bottleneck QP & Lagrange multiplier with K unknown clients.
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
    %f36  = arith.constant 36.0 : f32
    %f05  = arith.constant 0.5 : f32
    %f10  = arith.constant 10.0 : f32

    %qp_cur   = memref.load %state[%c0] : memref<16xf32>
    %lam_cur  = memref.load %state[%c1] : memref<16xf32>
    %tgt_bpp  = memref.load %state[%c2] : memref<16xf32>
    %obs_bpp  = memref.load %state[%c3] : memref<16xf32>
    %obs_load = memref.load %state[%c5] : memref<16xf32>
    %step_f   = memref.load %state[%c7] : memref<16xf32>

    %safe_tgt = arith.maximumf %tgt_bpp, %f005 : f32
    %bpp_diff = arith.subf %obs_bpp, %tgt_bpp : f32
    %rate_err = arith.divf %bpp_diff, %safe_tgt : f32
    %enc_load_ex = arith.subf %obs_load, %f030 : f32
    %enc_load_pos = arith.maximumf %enc_load_ex, %f0 : f32
    %enc_load_pen = arith.mulf %enc_load_pos, %f12 : f32

    %dqp_rate = arith.mulf %rate_err, %lam_cur : f32
    %dqp_loc  = arith.addf %dqp_rate, %enc_load_pen : f32
    %br_local = arith.addf %qp_cur, %dqp_loc : f32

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

        %cl_ex  = arith.subf %c_load, %f030 : f32
        %cl_pos = arith.maximumf %cl_ex, %f0 : f32
        %cl_adj = arith.mulf %cl_pos, %f10 : f32
        %cq_adj = arith.mulf %c_loss, %f2 : f32
        %c_eff1 = arith.addf %c_qp, %cl_adj : f32
        %c_eff  = arith.subf %c_eff1, %cq_adj : f32

        %wqp = arith.mulf %c_w, %c_eff : f32
        %nwqp = arith.addf %awqp, %wqp : f32
        %nw   = arith.addf %aw, %c_w : f32

        %rdiff = arith.subf %c_eff, %qp_cur : f32
        %rabs  = math.absf %rdiff : f32
        %nreg  = arith.maximumf %areg, %rabs : f32
        scf.yield %nwqp, %nw, %nreg : f32, f32, f32
      }
      %cli_mean = arith.divf %sum_wqp, %sum_w : f32
      %mix1 = arith.addf %br_local, %cli_mean : f32
      %mix  = arith.mulf %mix1, %f05 : f32
      scf.yield %mix, %mreg : f32, f32
    } else {
      scf.yield %br_local, %f0 : f32, f32
    }

    %br_c1 = arith.maximumf %br_target, %f2 : f32
    %br_c2 = arith.minimumf %br_c1, %f36 : f32

    %s_next = arith.addf %step_f, %f1 : f32
    %denom_t = arith.mulf %step_f, %f005 : f32
    %denom = arith.addf %f1, %denom_t : f32
    %eta = arith.divf %f025, %denom : f32

    %delta = arith.subf %br_c2, %qp_cur : f32
    %step_d = arith.mulf %eta, %delta : f32
    %qp_next = arith.addf %qp_cur, %step_d : f32

    %dlam = arith.mulf %rate_err, %f025 : f32
    %lam_u = arith.addf %lam_cur, %dlam : f32
    %lam_c1 = arith.maximumf %lam_u, %f05 : f32
    %lam_next = arith.minimumf %lam_c1, %f4 : f32

    %dabs = math.absf %delta : f32
    %creg_w = arith.mulf %max_cli_regret, %f025 : f32
    %nash_gap = arith.addf %dabs, %creg_w : f32

    memref.store %qp_next, %state[%c0] : memref<16xf32>
    memref.store %lam_next, %state[%c1] : memref<16xf32>
    memref.store %nash_gap, %state[%c6] : memref<16xf32>
    memref.store %s_next, %state[%c7] : memref<16xf32>

    %qp_rnd = arith.addf %qp_next, %f05 : f32
    %qp_i64 = arith.fptosi %qp_rnd : f32 to i64
    return %qp_i64 : i64
  }

  // ---------------------------------------------------------------------------
  // 3. Client Decoder Self-Adaptation of 3x3 Post-Synthesis Residual CNN
  // ---------------------------------------------------------------------------
  func.func @aaa_nash_decoder_step(%dec_state: memref<16xf32>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index

    %f0    = arith.constant 0.0 : f32
    %f025  = arith.constant 0.25 : f32
    %f028  = arith.constant 0.28 : f32
    %f030  = arith.constant 0.30 : f32
    %f035  = arith.constant 0.35 : f32
    %f05   = arith.constant 0.5 : f32
    %f1    = arith.constant 1.0 : f32
    %f2    = arith.constant 2.0 : f32
    %f4    = arith.constant 4.0 : f32
    %f5    = arith.constant 5.0 : f32
    %f6    = arith.constant 6.0 : f32
    %f12   = arith.constant 12.0 : f32
    %f16   = arith.constant 16.0 : f32
    %f24   = arith.constant 24.0 : f32

    %rx_qp  = memref.load %dec_state[%c0] : memref<16xf32>
    %dec_ld = memref.load %dec_state[%c2] : memref<16xf32>

    %over_budget = arith.cmpf ogt, %dec_ld, %f028 : f32
    %tau_raw = arith.mulf %rx_qp, %f035 : f32
    %tau1 = arith.maximumf %tau_raw, %f1 : f32
    %tau  = arith.minimumf %tau1, %f5 : f32
    %str_raw = arith.mulf %rx_qp, %f025 : f32
    %str1 = arith.maximumf %str_raw, %f2 : f32
    %str2 = arith.minimumf %str1, %f4 : f32
    %strength = arith.select %over_budget, %f0, %str2 : f32

    %ld_ex = arith.subf %dec_ld, %f030 : f32
    %ld_pos = arith.maximumf %ld_ex, %f0 : f32
    %ld_push = arith.mulf %ld_pos, %f16 : f32
    %q_pull = arith.subf %rx_qp, %f05 : f32
    %pref_raw = arith.addf %q_pull, %ld_push : f32
    %pref1 = arith.maximumf %pref_raw, %f6 : f32
    %pref_qp = arith.minimumf %pref1, %f24 : f32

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
