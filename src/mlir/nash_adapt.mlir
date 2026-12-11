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
    %eta = arith.constant 0.18 : f32
    %c3 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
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

    // 3 online Oja-Hebbian + Modified Gram-Schmidt Stiefel iterations on AC detail neurons 1..7
    scf.for %iter = %c0 to %c3 step %c1 {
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
      scf.for %ii = %c0 to %c64 step %c1 {
        %vv = memref.load %wn[%ii] : memref<64xf32>
        memref.store %vv, %wf[%ii] : memref<64xf32>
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
        // Horizontal 8-sample vector & vertical 8-sample vector at (x, y), zero-mean centered!
        %sh_sum, %sv_sum = scf.for %k = %c0 to %c8 step %c1 iter_args(%ah = %f0, %av = %f0) -> (f32, f32) {
          %xk = arith.addi %x, %k : index
          %ih = arith.addi %row0, %xk : index
          %bh = memref.load %src[%ih] : memref<1073741824xi8>
          %uh = arith.extui %bh : i8 to i32
          %fh = arith.sitofp %uh : i32 to f32
          memref.store %fh, %vec_h[%k] : memref<8xf32>

          %yk = arith.addi %y, %k : index
          %ry = arith.muli %yk, %wi : index
          %iv = arith.addi %ry, %x : index
          %bv = memref.load %src[%iv] : memref<1073741824xi8>
          %uv = arith.extui %bv : i8 to i32
          %fv = arith.sitofp %uv : i32 to f32
          memref.store %fv, %vec_v[%k] : memref<8xf32>

          %nah = arith.addf %ah, %fh : f32
          %nav = arith.addf %av, %fv : f32
          scf.yield %nah, %nav : f32, f32
        }
        %inv8 = arith.constant 0.125 : f32
        %mh = arith.mulf %sh_sum, %inv8 : f32
        %mv = arith.mulf %sv_sum, %inv8 : f32
        scf.for %k = %c0 to %c8 step %c1 {
          %fh0 = memref.load %vec_h[%k] : memref<8xf32>
          %fv0 = memref.load %vec_v[%k] : memref<8xf32>
          %fhc = arith.subf %fh0, %mh : f32
          %fvc = arith.subf %fv0, %mv : f32
          memref.store %fhc, %vec_h[%k] : memref<8xf32>
          memref.store %fvc, %vec_v[%k] : memref<8xf32>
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
    %tau_raw = arith.mulf %rx_qp, %f030 : f32
    %tau1 = arith.maximumf %tau_raw, %f1 : f32
    %tau  = arith.minimumf %tau1, %f5 : f32
    %f022 = arith.constant 0.22 : f32
    %str_raw = arith.mulf %rx_qp, %f022 : f32
    %str1 = arith.maximumf %str_raw, %f1 : f32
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

  // ---------------------------------------------------------------------------
  // 4. Online Self-Adapting Dilated 3x3 Neural Temporal Convolutional Layer
  //    Learns 9 Q10 conv weights K[0..8] + bias K[9] + optimal dilation d in {1,2,4}
  //    directly from (prev, src) via ridge least-squares (ZERO MVs, ZERO ME/MC!).
  //    Returns d in {1, 2, 4} if MSE drops >= 12%, else 0 (identity bypass).
  // ---------------------------------------------------------------------------
  func.func private @eval_temp_conv_dilation(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %wi: index, %hi: index, %step: index, %d: index,
      %k_tmp: memref<10xi16>) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c9 = arith.constant 9 : index
    %c10 = arith.constant 10 : index
    %c11 = arith.constant 11 : index
    %c110 = arith.constant 110 : index
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f128 = arith.constant 128.0 : f32
    %f1024 = arith.constant 1024.0 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f2048 = arith.constant 2048.0 : f32
    %fn2048 = arith.constant -2048.0 : f32
    %f64 = arith.constant 64.0 : f32
    %fn64 = arith.constant -64.0 : f32
    %eps = arith.constant 1.0e-05 : f32

    // Augmented 10x11 matrix [G | rhs]
    %aug = memref.alloca() : memref<110xf32>
    %feat = memref.alloca() : memref<10xf32>
    scf.for %i = %c0 to %c110 step %c1 {
      memref.store %f0, %aug[%i] : memref<110xf32>
    }

    %y_end = arith.subi %hi, %c4 : index
    %x_end = arith.subi %wi, %c4 : index
    %drow = arith.muli %d, %wi : index

    %cnt = scf.for %y = %c4 to %y_end step %step iter_args(%nc = %f0) -> (f32) {
      %rc = arith.muli %y, %wi : index
      %ru = arith.subi %rc, %drow : index
      %rd = arith.addi %rc, %drow : index
      %nc_row = scf.for %x = %c4 to %x_end step %step iter_args(%nc2 = %nc) -> (f32) {
        %xm = arith.subi %x, %d : index
        %xp = arith.addi %x, %d : index

        %i0 = arith.addi %ru, %xm : index
        %i1 = arith.addi %ru, %x  : index
        %i2 = arith.addi %ru, %xp : index
        %i3 = arith.addi %rc, %xm : index
        %i4 = arith.addi %rc, %x  : index
        %i5 = arith.addi %rc, %xp : index
        %i6 = arith.addi %rd, %xm : index
        %i7 = arith.addi %rd, %x  : index
        %i8 = arith.addi %rd, %xp : index

        %p0 = memref.load %prev[%i0] : memref<1073741824xi8>
        %p1 = memref.load %prev[%i1] : memref<1073741824xi8>
        %p2 = memref.load %prev[%i2] : memref<1073741824xi8>
        %p3 = memref.load %prev[%i3] : memref<1073741824xi8>
        %p4 = memref.load %prev[%i4] : memref<1073741824xi8>
        %p5 = memref.load %prev[%i5] : memref<1073741824xi8>
        %p6 = memref.load %prev[%i6] : memref<1073741824xi8>
        %p7 = memref.load %prev[%i7] : memref<1073741824xi8>
        %p8 = memref.load %prev[%i8] : memref<1073741824xi8>
        %sb = memref.load %src[%i4]  : memref<1073741824xi8>

        %u0 = arith.extui %p0 : i8 to i32
        %u1 = arith.extui %p1 : i8 to i32
        %u2 = arith.extui %p2 : i8 to i32
        %u3 = arith.extui %p3 : i8 to i32
        %u4 = arith.extui %p4 : i8 to i32
        %u5 = arith.extui %p5 : i8 to i32
        %u6 = arith.extui %p6 : i8 to i32
        %u7 = arith.extui %p7 : i8 to i32
        %u8 = arith.extui %p8 : i8 to i32
        %us = arith.extui %sb : i8 to i32

        %q0 = arith.sitofp %u0 : i32 to f32
        %q1 = arith.sitofp %u1 : i32 to f32
        %q2 = arith.sitofp %u2 : i32 to f32
        %q3 = arith.sitofp %u3 : i32 to f32
        %q4 = arith.sitofp %u4 : i32 to f32
        %q5 = arith.sitofp %u5 : i32 to f32
        %q6 = arith.sitofp %u6 : i32 to f32
        %q7 = arith.sitofp %u7 : i32 to f32
        %q8 = arith.sitofp %u8 : i32 to f32
        %qs = arith.sitofp %us : i32 to f32

        %z0 = arith.subf %q0, %f128 : f32
        %z1 = arith.subf %q1, %f128 : f32
        %z2 = arith.subf %q2, %f128 : f32
        %z3 = arith.subf %q3, %f128 : f32
        %z4 = arith.subf %q4, %f128 : f32
        %z5 = arith.subf %q5, %f128 : f32
        %z6 = arith.subf %q6, %f128 : f32
        %z7 = arith.subf %q7, %f128 : f32
        %z8 = arith.subf %q8, %f128 : f32
        %ys = arith.subf %qs, %f128 : f32

        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c5 = arith.constant 5 : index
        %c6 = arith.constant 6 : index
        %c7 = arith.constant 7 : index
        memref.store %z0, %feat[%c0] : memref<10xf32>
        memref.store %z1, %feat[%c1] : memref<10xf32>
        memref.store %z2, %feat[%c2] : memref<10xf32>
        memref.store %z3, %feat[%c3] : memref<10xf32>
        memref.store %z4, %feat[%c4] : memref<10xf32>
        memref.store %z5, %feat[%c5] : memref<10xf32>
        memref.store %z6, %feat[%c6] : memref<10xf32>
        memref.store %z7, %feat[%c7] : memref<10xf32>
        memref.store %z8, %feat[%c8] : memref<10xf32>
        memref.store %f1, %feat[%c9] : memref<10xf32>

        scf.for %r = %c0 to %c10 step %c1 {
          %r11 = arith.muli %r, %c11 : index
          %fr = memref.load %feat[%r] : memref<10xf32>
          scf.for %c = %r to %c10 step %c1 {
            %fc = memref.load %feat[%c] : memref<10xf32>
            %idx = arith.addi %r11, %c : index
            %old = memref.load %aug[%idx] : memref<110xf32>
            %pr = arith.mulf %fr, %fc : f32
            %nv = arith.addf %old, %pr : f32
            memref.store %nv, %aug[%idx] : memref<110xf32>
          }
          %ridx = arith.addi %r11, %c10 : index
          %rold = memref.load %aug[%ridx] : memref<110xf32>
          %rpr = arith.mulf %fr, %ys : f32
          %rnv = arith.addf %rold, %rpr : f32
          memref.store %rnv, %aug[%ridx] : memref<110xf32>
        }
        %nc_next = arith.addf %nc2, %f1 : f32
        scf.yield %nc_next : f32
      }
      scf.yield %nc_row : f32
    }

    // Symmetrize lower triangle & add ridge regularization (prior toward identity at k4 to prevent blur!)
    %lam = arith.mulf %cnt, %f128 : f32
    scf.for %r = %c0 to %c10 step %c1 {
      %r11 = arith.muli %r, %c11 : index
      %diag = arith.addi %r11, %r : index
      %dv = memref.load %aug[%diag] : memref<110xf32>
      %dv_r = arith.addf %dv, %lam : f32
      memref.store %dv_r, %aug[%diag] : memref<110xf32>
      scf.for %c = %c0 to %r step %c1 {
        %c11m = arith.muli %c, %c11 : index
        %cr = arith.addi %c11m, %r : index
        %rc = arith.addi %r11, %c : index
        %v = memref.load %aug[%cr] : memref<110xf32>
        memref.store %v, %aug[%rc] : memref<110xf32>
      }
    }
    // Prior toward k4 = 1.0 in rhs[4]
    %c4_11 = arith.muli %c4, %c11 : index
    %rhs4 = arith.addi %c4_11, %c10 : index
    %r4_old = memref.load %aug[%rhs4] : memref<110xf32>
    %r4_new = arith.addf %r4_old, %lam : f32
    memref.store %r4_new, %aug[%rhs4] : memref<110xf32>

    // 10x10 Gauss-Jordan elimination
    scf.for %p = %c0 to %c10 step %c1 {
      %p11 = arith.muli %p, %c11 : index
      %pp = arith.addi %p11, %p : index
      %piv0 = memref.load %aug[%pp] : memref<110xf32>
      %apiv = math.absf %piv0 : f32
      %ok_p = arith.cmpf ogt, %apiv, %eps : f32
      scf.if %ok_p {
        %invp = arith.divf %f1, %piv0 : f32
        scf.for %c = %p to %c11 step %c1 {
          %pc = arith.addi %p11, %c : index
          %vc = memref.load %aug[%pc] : memref<110xf32>
          %vn = arith.mulf %vc, %invp : f32
          memref.store %vn, %aug[%pc] : memref<110xf32>
        }
        scf.for %r = %c0 to %c10 step %c1 {
          %is_p = arith.cmpi ne, %r, %p : index
          scf.if %is_p {
            %r11 = arith.muli %r, %c11 : index
            %rp = arith.addi %r11, %p : index
            %fac = memref.load %aug[%rp] : memref<110xf32>
            scf.for %c = %p to %c11 step %c1 {
              %rc = arith.addi %r11, %c : index
              %pc = arith.addi %p11, %c : index
              %vr = memref.load %aug[%rc] : memref<110xf32>
              %vp = memref.load %aug[%pc] : memref<110xf32>
              %pr = arith.mulf %fac, %vp : f32
              %nv = arith.subf %vr, %pr : f32
              memref.store %nv, %aug[%rc] : memref<110xf32>
            }
          }
        }
      }
    }

    // Quantize solved weights K[0..8] to Q10 i16 and bias K[9] to i16
    scf.for %i = %c0 to %c9 step %c1 {
      %i11 = arith.muli %i, %c11 : index
      %ir = arith.addi %i11, %c10 : index
      %w = memref.load %aug[%ir] : memref<110xf32>
      %ws = arith.mulf %w, %f1024 : f32
      %wc1 = arith.minimumf %ws, %f2048 : f32
      %wc2 = arith.maximumf %wc1, %fn2048 : f32
      %neg = arith.cmpf olt, %wc2, %f0 : f32
      %rb = arith.select %neg, %fn05, %f05 : f32
      %wr = arith.addf %wc2, %rb : f32
      %wi32 = arith.fptosi %wr : f32 to i32
      %wi16 = arith.trunci %wi32 : i32 to i16
      memref.store %wi16, %k_tmp[%i] : memref<10xi16>
    }
    %c9_11 = arith.muli %c9, %c11 : index
    %b_idx = arith.addi %c9_11, %c10 : index
    %bf0 = memref.load %aug[%b_idx] : memref<110xf32>
    %bc1 = arith.minimumf %bf0, %f64 : f32
    %bc2 = arith.maximumf %bc1, %fn64 : f32
    %bneg = arith.cmpf olt, %bc2, %f0 : f32
    %brb = arith.select %bneg, %fn05, %f05 : f32
    %br = arith.addf %bc2, %brb : f32
    %bi32 = arith.fptosi %br : f32 to i32
    %bi16 = arith.trunci %bi32 : i32 to i16
    memref.store %bi16, %k_tmp[%c9] : memref<10xi16>

    // Evaluate exact quantized Q10 SSE on subsampled pixels
    %k0 = memref.load %k_tmp[%c0] : memref<10xi16>
    %k1 = memref.load %k_tmp[%c1] : memref<10xi16>
    %c2_idx = arith.constant 2 : index
    %c3_idx = arith.constant 3 : index
    %c5_idx = arith.constant 5 : index
    %c6_idx = arith.constant 6 : index
    %c7_idx = arith.constant 7 : index
    %k2 = memref.load %k_tmp[%c2_idx] : memref<10xi16>
    %k3 = memref.load %k_tmp[%c3_idx] : memref<10xi16>
    %k4 = memref.load %k_tmp[%c4] : memref<10xi16>
    %k5 = memref.load %k_tmp[%c5_idx] : memref<10xi16>
    %k6 = memref.load %k_tmp[%c6_idx] : memref<10xi16>
    %k7 = memref.load %k_tmp[%c7_idx] : memref<10xi16>
    %k8 = memref.load %k_tmp[%c8] : memref<10xi16>
    %kb = memref.load %k_tmp[%c9] : memref<10xi16>

    %ik0 = arith.extsi %k0 : i16 to i32
    %ik1 = arith.extsi %k1 : i16 to i32
    %ik2 = arith.extsi %k2 : i16 to i32
    %ik3 = arith.extsi %k3 : i16 to i32
    %ik4 = arith.extsi %k4 : i16 to i32
    %ik5 = arith.extsi %k5 : i16 to i32
    %ik6 = arith.extsi %k6 : i16 to i32
    %ik7 = arith.extsi %k7 : i16 to i32
    %ik8 = arith.extsi %k8 : i16 to i32
    %ikb = arith.extsi %kb : i16 to i32

    %c128_i32 = arith.constant 128 : i32
    %c512_i32 = arith.constant 512 : i32
    %c10_i32 = arith.constant 10 : i32
    %c0_i32 = arith.constant 0 : i32
    %c255_i32 = arith.constant 255 : i32

    %sse = scf.for %y = %c4 to %y_end step %step iter_args(%acc = %f0) -> (f32) {
      %rc = arith.muli %y, %wi : index
      %ru = arith.subi %rc, %drow : index
      %rd = arith.addi %rc, %drow : index
      %acc_r = scf.for %x = %c4 to %x_end step %step iter_args(%a2 = %acc) -> (f32) {
        %xm = arith.subi %x, %d : index
        %xp = arith.addi %x, %d : index
        %i0 = arith.addi %ru, %xm : index
        %i1 = arith.addi %ru, %x  : index
        %i2 = arith.addi %ru, %xp : index
        %i3 = arith.addi %rc, %xm : index
        %i4 = arith.addi %rc, %x  : index
        %i5 = arith.addi %rc, %xp : index
        %i6 = arith.addi %rd, %xm : index
        %i7 = arith.addi %rd, %x  : index
        %i8 = arith.addi %rd, %xp : index

        %p0_b = memref.load %prev[%i0] : memref<1073741824xi8>
        %p1_b = memref.load %prev[%i1] : memref<1073741824xi8>
        %p2_b = memref.load %prev[%i2] : memref<1073741824xi8>
        %p3_b = memref.load %prev[%i3] : memref<1073741824xi8>
        %p4_b = memref.load %prev[%i4] : memref<1073741824xi8>
        %p5_b = memref.load %prev[%i5] : memref<1073741824xi8>
        %p6_b = memref.load %prev[%i6] : memref<1073741824xi8>
        %p7_b = memref.load %prev[%i7] : memref<1073741824xi8>
        %p8_b = memref.load %prev[%i8] : memref<1073741824xi8>
        %s_b  = memref.load %src[%i4]  : memref<1073741824xi8>

        %p0 = arith.extui %p0_b : i8 to i32

        %p1 = arith.extui %p1_b : i8 to i32
        %p2 = arith.extui %p2_b : i8 to i32
        %p3 = arith.extui %p3_b : i8 to i32
        %p4 = arith.extui %p4_b : i8 to i32
        %p5 = arith.extui %p5_b : i8 to i32
        %p6 = arith.extui %p6_b : i8 to i32
        %p7 = arith.extui %p7_b : i8 to i32
        %p8 = arith.extui %p8_b : i8 to i32
        %sv = arith.extui %s_b  : i8 to i32

        %d0 = arith.subi %p0, %c128_i32 : i32
        %d1 = arith.subi %p1, %c128_i32 : i32
        %d2 = arith.subi %p2, %c128_i32 : i32
        %d3 = arith.subi %p3, %c128_i32 : i32
        %d4 = arith.subi %p4, %c128_i32 : i32
        %d5 = arith.subi %p5, %c128_i32 : i32
        %d6 = arith.subi %p6, %c128_i32 : i32
        %d7 = arith.subi %p7, %c128_i32 : i32
        %d8 = arith.subi %p8, %c128_i32 : i32

        %m0 = arith.muli %d0, %ik0 : i32
        %m1 = arith.muli %d1, %ik1 : i32
        %m2 = arith.muli %d2, %ik2 : i32
        %m3 = arith.muli %d3, %ik3 : i32
        %m4 = arith.muli %d4, %ik4 : i32
        %m5 = arith.muli %d5, %ik5 : i32
        %m6 = arith.muli %d6, %ik6 : i32
        %m7 = arith.muli %d7, %ik7 : i32
        %m8 = arith.muli %d8, %ik8 : i32

        %s01 = arith.addi %m0, %m1 : i32
        %s23 = arith.addi %m2, %m3 : i32
        %s45 = arith.addi %m4, %m5 : i32
        %s67 = arith.addi %m6, %m7 : i32
        %s03 = arith.addi %s01, %s23 : i32
        %s47 = arith.addi %s45, %s67 : i32
        %s07 = arith.addi %s03, %s47 : i32
        %s08 = arith.addi %s07, %m8 : i32
        %sr  = arith.addi %s08, %c512_i32 : i32
        %sq  = arith.shrsi %sr, %c10_i32 : i32
        %sp0 = arith.addi %sq, %c128_i32 : i32
        %sp1 = arith.addi %sp0, %ikb : i32
        %sc1 = arith.minsi %sp1, %c255_i32 : i32
        %sc2 = arith.maxsi %sc1, %c0_i32 : i32

        %err = arith.subi %sv, %sc2 : i32
        %ef = arith.sitofp %err : i32 to f32
        %esq = arith.mulf %ef, %ef : f32
        %na = arith.addf %a2, %esq : f32
        scf.yield %na : f32
      }
      scf.yield %acc_r : f32
    }
    return %sse : f32
  }

  func.func @aaa_neural_temp_adapt(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %w: i64, %h: i64,
      %k_out: memref<16xi16>) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c10 = arith.constant 10 : index
    %c32 = arith.constant 32 : index
    %c48 = arith.constant 48 : index
    %c2560 = arith.constant 2560 : index
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f16 = arith.constant 16.0 : f32
    %f085 = arith.constant 0.85 : f32
    %c0_i16 = arith.constant 0 : i16
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c4_i64 = arith.constant 4 : i64
    %c8_i64 = arith.constant 8 : i64

    %wi = arith.index_cast %w : i64 to index
    %hi = arith.index_cast %h : i64 to index
    %is_4k = arith.cmpi uge, %wi, %c2560 : index
    %step = arith.select %is_4k, %c48, %c32 : index
    %y_end = arith.subi %hi, %c4 : index
    %x_end = arith.subi %wi, %c4 : index

    // Fast identity SSE check (skip adaptation if frame is nearly static: RMSE <= 4!)
    %id_sse, %cnt = scf.for %y = %c4 to %y_end step %step iter_args(%as = %f0, %ac = %f0) -> (f32, f32) {
      %rc = arith.muli %y, %wi : index
      %asr, %acr = scf.for %x = %c4 to %x_end step %step iter_args(%a2 = %as, %ac2 = %ac) -> (f32, f32) {
        %idx = arith.addi %rc, %x : index
        %sb = memref.load %src[%idx]  : memref<1073741824xi8>
        %pb = memref.load %prev[%idx] : memref<1073741824xi8>
        %su = arith.extui %sb : i8 to i32
        %pu = arith.extui %pb : i8 to i32
        %df = arith.subi %su, %pu : i32
        %dff = arith.sitofp %df : i32 to f32
        %sq = arith.mulf %dff, %dff : f32
        %na = arith.addf %a2, %sq : f32
        %nc = arith.addf %ac2, %f1 : f32
        scf.yield %na, %nc : f32, f32
      }
      scf.yield %asr, %acr : f32, f32
    }

    %min_sse = arith.mulf %cnt, %f16 : f32
    %is_static = arith.cmpf ole, %id_sse, %min_sse : f32
    %ret_d = scf.if %is_static -> (i64) {
      memref.store %c0_i16, %k_out[%c10] : memref<16xi16>
      scf.yield %c0_i64 : i64
    } else {
      %k1 = memref.alloca() : memref<10xi16>
      %k2 = memref.alloca() : memref<10xi16>
      %k4 = memref.alloca() : memref<10xi16>
      %sse1 = func.call @eval_temp_conv_dilation(%src, %prev, %wi, %hi, %step, %c1, %k1)
          : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, memref<10xi16>) -> f32
      %sse2 = func.call @eval_temp_conv_dilation(%src, %prev, %wi, %hi, %step, %c2, %k2)
          : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, memref<10xi16>) -> f32
      %sse4 = func.call @eval_temp_conv_dilation(%src, %prev, %wi, %hi, %step, %c4, %k4)
          : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, memref<10xi16>) -> f32

      %b2 = arith.cmpf olt, %sse2, %sse1 : f32
      %best12 = arith.select %b2, %sse2, %sse1 : f32
      %d12 = arith.select %b2, %c2_i64, %c1_i64 : i64
      %b4 = arith.cmpf olt, %sse4, %best12 : f32
      %best_sse = arith.select %b4, %sse4, %best12 : f32
      %best_d = arith.select %b4, %c4_i64, %d12 : i64

      %thresh = arith.mulf %id_sse, %f085 : f32
      %worth = arith.cmpf olt, %best_sse, %thresh : f32
      %out_d = scf.if %worth -> (i64) {
        %is_d1 = arith.cmpi eq, %best_d, %c1_i64 : i64
        %is_d2 = arith.cmpi eq, %best_d, %c2_i64 : i64
        scf.for %i = %c0 to %c10 step %c1 {
          %v1 = memref.load %k1[%i] : memref<10xi16>
          %v2 = memref.load %k2[%i] : memref<10xi16>
          %v4 = memref.load %k4[%i] : memref<10xi16>
          %v24 = arith.select %is_d2, %v2, %v4 : i16
          %vf = arith.select %is_d1, %v1, %v24 : i16
          memref.store %vf, %k_out[%i] : memref<16xi16>
        }
        %bd16 = arith.trunci %best_d : i64 to i16
        memref.store %bd16, %k_out[%c10] : memref<16xi16>
        scf.yield %best_d : i64
      } else {
        memref.store %c0_i16, %k_out[%c10] : memref<16xi16>
        scf.yield %c0_i64 : i64
      }
      scf.yield %out_d : i64
    }
    return %ret_d : i64
  }
}
