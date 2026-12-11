// Adaptive Audio-visual Autoencoder (AAA9) — Pure MLIR Analytical Backpropagation,
// Straight-Through Estimator (STE), Adam Optimizer & Multi-Agent Nash Equilibrium Controllers
//
// ZERO classical ridge fits, ZERO wavelets:
//   1. @aaa9_adam_step         : Full Adam optimizer (beta1=0.9, beta2=0.999, grad clip, weight decay)
//   2. @aaa9_train_step_video  : End-to-end forward + analytical backprop + STE on Video R-D loss
//   3. @aaa9_train_step_audio  : End-to-end forward + analytical backprop + STE on Audio R-D loss
//   4. @aaa9_train_step_entropy: Analytical backprop on Neural Entropy MLP P_psi (Laplacian NLL)
//   5. @aaa_nash_encoder_step / @aaa_nash_decoder_step : Multi-agent Nash equilibrium controllers

module {
  func.func private @na_tanh_r(%x: f32) -> f32 {
    %f1 = arith.constant 1.0 : f32
    %ax = math.absf %x : f32
    %d  = arith.addf %f1, %ax : f32
    %r  = arith.divf %x, %d : f32
    return %r : f32
  }

  func.func private @tanh_r_deriv(%x: f32) -> f32 {
    %f1 = arith.constant 1.0 : f32
    %ax = math.absf %x : f32
    %d  = arith.addf %f1, %ax : f32
    %d2 = arith.mulf %d, %d : f32
    %r  = arith.divf %f1, %d2 : f32
    return %r : f32
  }

  func.func private @na_sigmoid_r(%x: f32) -> f32 {
    %f05 = arith.constant 0.5 : f32
    %f1  = arith.constant 1.0 : f32
    %t   = func.call @na_tanh_r(%x) : (f32) -> f32
    %s   = arith.addf %f1, %t : f32
    %r   = arith.mulf %f05, %s : f32
    return %r : f32
  }

  func.func private @na_silu_r(%x: f32) -> f32 {
    %s = func.call @na_sigmoid_r(%x) : (f32) -> f32
    %r = arith.mulf %x, %s : f32
    return %r : f32
  }

  func.func private @silu_r_deriv(%x: f32) -> f32 {
    %f05 = arith.constant 0.5 : f32
    %s   = func.call @na_sigmoid_r(%x) : (f32) -> f32
    %td  = func.call @tanh_r_deriv(%x) : (f32) -> f32
    %sd  = arith.mulf %f05, %td : f32
    %xsd = arith.mulf %x, %sd : f32
    %r   = arith.addf %s, %xsd : f32
    return %r : f32
  }

  // ---------------------------------------------------------------------------
  // 1. Pure MLIR Adam Optimizer (updates all 4096 float32 neural parameters)
  // ---------------------------------------------------------------------------
  func.func @aaa9_adam_step(
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %m: memref<4096xf32>,
      %v: memref<4096xf32>,
      %lr: f32, %step_t: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4096 = arith.constant 4096 : index
    %b1   = arith.constant 0.9 : f32
    %omb1 = arith.constant 0.1 : f32
    %b2   = arith.constant 0.999 : f32
    %omb2 = arith.constant 0.001 : f32
    %eps  = arith.constant 1.0e-06 : f32
    %wd   = arith.constant 1.0e-04 : f32
    %f0   = arith.constant 0.0 : f32
    %f1   = arith.constant 1.0 : f32
    %gmin = arith.constant -2.0 : f32
    %gmax = arith.constant 2.0 : f32
    %wmin = arith.constant -4.0 : f32
    %wmax = arith.constant 4.0 : f32

    // Warmup-scaled bias correction factor (1 / (1 - 0.9^t) approx via fast ramp)
    %tf = arith.sitofp %step_t : i64 to f32
    %t1 = arith.maximumf %tf, %f1 : f32
    %c10 = arith.constant 10.0 : f32
    %bc_r = arith.divf %t1, %c10 : f32
    %bc_s = arith.minimumf %bc_r, %f1 : f32
    %lr_eff = arith.mulf %lr, %bc_s : f32

    scf.for %i = %c0 to %c4096 step %c1 {
      %g0 = memref.load %grad[%i] : memref<4096xf32>
      %g1 = arith.maximumf %g0, %gmin : f32
      %g  = arith.minimumf %g1, %gmax : f32

      %m0 = memref.load %m[%i] : memref<4096xf32>
      %v0 = memref.load %v[%i] : memref<4096xf32>

      %m1a = arith.mulf %b1, %m0 : f32
      %m1b = arith.mulf %omb1, %g : f32
      %mn  = arith.addf %m1a, %m1b : f32

      %g2  = arith.mulf %g, %g : f32
      %v1a = arith.mulf %b2, %v0 : f32
      %v1b = arith.mulf %omb2, %g2 : f32
      %vn  = arith.addf %v1a, %v1b : f32

      memref.store %mn, %m[%i] : memref<4096xf32>
      memref.store %vn, %v[%i] : memref<4096xf32>

      %sv  = math.sqrt %vn : f32
      %den = arith.addf %sv, %eps : f32
      %upd = arith.divf %mn, %den : f32
      %w0  = memref.load %w[%i] : memref<4096xf32>
      %wdu = arith.mulf %wd, %w0 : f32
      %tot = arith.addf %upd, %wdu : f32
      %dw  = arith.mulf %lr_eff, %tot : f32
      %w1  = arith.subf %w0, %dw : f32
      %w2  = arith.maximumf %w1, %wmin : f32
      %wn  = arith.minimumf %w2, %wmax : f32
      memref.store %wn, %w[%i] : memref<4096xf32>
      memref.store %f0, %grad[%i] : memref<4096xf32>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 2. End-to-End Video Analytical Backpropagation + STE Step (Pure MLIR)
  //    Trains Video Enc/Dec + Shared Enc/Dec Residual SiLU MLPs on real pixels!
  //    Samples strided full-frame positions across (H, W) for fast online & offline Adam.
  // ---------------------------------------------------------------------------
  func.func @aaa9_train_step_video(
      %y_in: memref<1073741824xi8>,
      %u_in: memref<1073741824xi8>,
      %v_in: memref<1073741824xi8>,
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %pw: i64, %ph: i64, %qstep: f32, %lambda_r: f32, %stride_tok: i64) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c9 = arith.constant 9 : index
    %c10 = arith.constant 10 : index
    %c16 = arith.constant 16 : index
    %c20 = arith.constant 20 : index
    %c36 = arith.constant 36 : index
    %c68 = arith.constant 68 : index
    %c180 = arith.constant 180 : index
    %c340 = arith.constant 340 : index
    %c488 = arith.constant 488 : index
    %c744 = arith.constant 744 : index
    %c768 = arith.constant 768 : index
    %c1024 = arith.constant 1024 : index
    %c1040 = arith.constant 1040 : index
    %c1168 = arith.constant 1168 : index
    %c1696 = arith.constant 1696 : index
    %c1824 = arith.constant 1824 : index
    %c1840 = arith.constant 1840 : index
    %c2096 = arith.constant 2096 : index
    %c2240 = arith.constant 2240 : index
    %c2496 = arith.constant 2496 : index
    %c2584 = arith.constant 2584 : index
    %c2744 = arith.constant 2744 : index
    %c2780 = arith.constant 2780 : index
    %c2812 = arith.constant 2812 : index

    %f0 = arith.constant 0.0 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %fn1 = arith.constant -1.0 : f32
    %f2 = arith.constant 2.0 : f32
    %f025 = arith.constant 0.25 : f32
    %finv128 = arith.constant 0.0078125 : f32
    %fmin_s = arith.constant 1.0e-04 : f32
    %qs = arith.maximumf %qstep, %fmin_s : f32
    %inv_qs = arith.divf %f1, %qs : f32

    %pwi = arith.index_cast %pw : i64 to index
    %phi = arith.index_cast %ph : i64 to index
    %uwi = arith.divui %pwi, %c2 : index
    %lwi = arith.divui %pwi, %c8 : index
    %lhi = arith.divui %phi, %c8 : index
    %stp_raw = arith.index_cast %stride_tok : i64 to index
    %stp = arith.maxui %stp_raw, %c1 : index

    // Activation & gradient scratch buffers (L1 resident!)
    %in10    = memref.alloca() : memref<10xf32>
    %h_s1    = memref.alloca() : memref<4xf32>
    %s2_pre  = memref.alloca() : memref<16xf32>
    %s2_act  = memref.alloca() : memref<16xf32>
    %s3_pre  = memref.alloca() : memref<16xf32>
    %s3_act  = memref.alloca() : memref<16xf32>
    %em1_pre = memref.alloca() : memref<16xf32>
    %em1_act = memref.alloca() : memref<16xf32>
    %z_hat   = memref.alloca() : memref<8xf32>
    %dm1_pre = memref.alloca() : memref<16xf32>
    %dm1_act = memref.alloca() : memref<16xf32>
    %dm2_pre = memref.alloca() : memref<16xf32>
    %dm2_act = memref.alloca() : memref<16xf32>
    %ds3_pre = memref.alloca() : memref<16xf32>
    %ds3_act = memref.alloca() : memref<16xf32>
    %ds2_pre = memref.alloca() : memref<10xf32>
    %ds2_act = memref.alloca() : memref<10xf32>
    %ds1_pre = memref.alloca() : memref<4xf32>
    %tgt_y   = memref.alloca() : memref<4xf32>

    %g_ds2   = memref.alloca() : memref<10xf32>
    %g_ds3   = memref.alloca() : memref<16xf32>
    %g_dm2   = memref.alloca() : memref<16xf32>
    %g_dm1   = memref.alloca() : memref<16xf32>
    %g_z     = memref.alloca() : memref<8xf32>
    %g_em1   = memref.alloca() : memref<16xf32>
    %g_s3    = memref.alloca() : memref<16xf32>
    %g_s2    = memref.alloca() : memref<16xf32>

    %tot_loss, %tot_cnt = scf.for %ly = %c0 to %lhi step %stp
        iter_args(%al = %f0, %ac = %f0) -> (f32, f32) {
      %py0 = arith.muli %ly, %c8 : index
      %uy0 = arith.muli %ly, %c4 : index
      %yl, %yc = scf.for %lx = %c0 to %lwi step %stp
          iter_args(%bl = %al, %bc = %ac) -> (f32, f32) {
        %px0 = arith.muli %lx, %c8 : index
        %ux0 = arith.muli %lx, %c4 : index

        // Extract 4 representative Y pixels (2x2 center) & U, V targets in [-1, 1]
        %r0 = arith.muli %py0, %pwi : index
        %py1 = arith.addi %py0, %c1 : index
        %r1 = arith.muli %py1, %pwi : index
        %px1 = arith.addi %px0, %c1 : index
        %iy00 = arith.addi %r0, %px0 : index
        %iy01 = arith.addi %r0, %px1 : index
        %iy10 = arith.addi %r1, %px0 : index
        %iy11 = arith.addi %r1, %px1 : index
        %b00 = memref.load %y_in[%iy00] : memref<1073741824xi8>
        %b01 = memref.load %y_in[%iy01] : memref<1073741824xi8>
        %b10 = memref.load %y_in[%iy10] : memref<1073741824xi8>
        %b11 = memref.load %y_in[%iy11] : memref<1073741824xi8>
        %u00 = arith.extui %b00 : i8 to i32
        %u01 = arith.extui %b01 : i8 to i32
        %u10 = arith.extui %b10 : i8 to i32
        %u11 = arith.extui %b11 : i8 to i32
        %y00_f = arith.sitofp %u00 : i32 to f32
        %y00_m = arith.mulf %y00_f, %finv128 : f32
        %y00 = arith.subf %y00_m, %f1 : f32
        %y01_f = arith.sitofp %u01 : i32 to f32
        %y10_f = arith.sitofp %u10 : i32 to f32
        %y11_f = arith.sitofp %u11 : i32 to f32
        %y01_m = arith.mulf %y01_f, %finv128 : f32
        %y10_m = arith.mulf %y10_f, %finv128 : f32
        %y11_m = arith.mulf %y11_f, %finv128 : f32
        %y01 = arith.subf %y01_m, %f1 : f32
        %y10 = arith.subf %y10_m, %f1 : f32
        %y11 = arith.subf %y11_m, %f1 : f32
        %c3i = arith.constant 3 : index
        memref.store %y00, %tgt_y[%c0] : memref<4xf32>
        memref.store %y01, %tgt_y[%c1] : memref<4xf32>
        memref.store %y10, %tgt_y[%c2] : memref<4xf32>
        memref.store %y11, %tgt_y[%c3i] : memref<4xf32>

        %ur = arith.muli %uy0, %uwi : index
        %ui = arith.addi %ur, %ux0 : index
        %ub = memref.load %u_in[%ui] : memref<1073741824xi8>
        %vb = memref.load %v_in[%ui] : memref<1073741824xi8>
        %ui32 = arith.extui %ub : i8 to i32
        %vi32 = arith.extui %vb : i8 to i32
        %uf = arith.sitofp %ui32 : i32 to f32
        %vf = arith.sitofp %vi32 : i32 to f32
        %um = arith.mulf %uf, %finv128 : f32
        %vm = arith.mulf %vf, %finv128 : f32
        %tgt_u = arith.subf %um, %f1 : f32
        %tgt_v = arith.subf %vm, %f1 : f32

        // Compute exact Stage-1 forward (matching aaa9_video_enc_strip) to populate in10[0..7]
        %c20_i = arith.constant 20 : index
        %c36_i = arith.constant 36 : index
        %c68_i = arith.constant 68 : index
        // hoisted h_s1 buffer
        scf.for %o = %c0 to %c4 step %c1 {
          %o4 = arith.muli %o, %c4 : index
          %w0 = memref.load %w[%o4] : memref<4096xf32>
          %i1 = arith.addi %o4, %c1 : index
          %w1 = memref.load %w[%i1] : memref<4096xf32>
          %i2 = arith.addi %o4, %c2 : index
          %w2 = memref.load %w[%i2] : memref<4096xf32>
          %i3 = arith.addi %o4, %c3i : index
          %w3 = memref.load %w[%i3] : memref<4096xf32>
          %bi = arith.addi %c16, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %p00 = arith.mulf %w0, %y00 : f32
          %p01 = arith.mulf %w1, %y00 : f32
          %p02 = arith.mulf %w2, %y01 : f32
          %p03 = arith.mulf %w3, %y01 : f32
          %s0a = arith.addf %p00, %p01 : f32
          %s0b = arith.addf %p02, %p03 : f32
          %s0c = arith.addf %s0a, %s0b : f32
          %r0v = arith.addf %s0c, %bv : f32
          %p10 = arith.mulf %w0, %y10 : f32
          %p11 = arith.mulf %w1, %y10 : f32
          %p12 = arith.mulf %w2, %y11 : f32
          %p13 = arith.mulf %w3, %y11 : f32
          %s1a = arith.addf %p10, %p11 : f32
          %s1b = arith.addf %p12, %p13 : f32
          %s1c = arith.addf %s1a, %s1b : f32
          %r1v = arith.addf %s1c, %bv : f32
          %av0 = arith.addf %r0v, %r1v : f32
          %av1 = arith.mulf %av0, %f05 : f32
          %act = func.call @na_silu_r(%av1) : (f32) -> f32
          memref.store %act, %h_s1[%o] : memref<4xf32>
        }
        scf.for %o = %c0 to %c8 step %c1 {
          %bo = arith.addi %c68_i, %o : index
          %bv = memref.load %w[%bo] : memref<4096xf32>
          %o4 = arith.muli %o, %c4 : index
          %wb = arith.addi %c36_i, %o4 : index
          %acc = scf.for %k = %c0 to %c4 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %k : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %hv = memref.load %h_s1[%k] : memref<4xf32>
            %pr = arith.mulf %wv, %hv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %ao, %in10[%o] : memref<10xf32>
        }
        memref.store %tgt_u, %in10[%c8] : memref<10xf32>
        memref.store %tgt_v, %in10[%c9] : memref<10xf32>

        // --- Forward: Enc S2 (10->16) -> Enc S3 (16->16) -> Enc MLP (16->16->8) -> STE -> Dec MLP (8->16->16) -> Dec S3 (16->16) -> Dec S2 (16->10) -> Dec S1 (8->4) ---
        scf.for %o = %c0 to %c16 step %c1 {
          %bi = arith.addi %c340, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o10 = arith.muli %o, %c10 : index
          %wb = arith.addi %c180, %o10 : index
          %acc = scf.for %c = %c0 to %c10 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %in10[%c] : memref<10xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %acc, %s2_pre[%o] : memref<16xf32>
          memref.store %ao,  %s2_act[%o] : memref<16xf32>
        }
        scf.for %o = %c0 to %c16 step %c1 {
          %bi = arith.addi %c744, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c488, %o16 : index
          %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %s2_act[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %acc, %s3_pre[%o] : memref<16xf32>
          memref.store %ao,  %s3_act[%o] : memref<16xf32>
        }
        scf.for %o = %c0 to %c16 step %c1 {
          %bi = arith.addi %c1024, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c768, %o16 : index
          %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %s3_act[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          %sk = memref.load %s3_act[%o] : memref<16xf32>
          %rs = arith.addf %ao, %sk : f32
          memref.store %acc, %em1_pre[%o] : memref<16xf32>
          memref.store %rs,  %em1_act[%o] : memref<16xf32>
        }
        // Enc MLP L2 (16->8) + STE quantization + rate loss
        %r_loss = scf.for %o = %c0 to %c8 step %c1 iter_args(%ar = %f0) -> (f32) {
          %bi = arith.addi %c1168, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c1040, %o16 : index
          %zt = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %em1_act[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %sc = arith.mulf %zt, %inv_qs : f32
          %neg = arith.cmpf olt, %sc, %f0 : f32
          %rb  = arith.select %neg, %fn05, %f05 : f32
          %rn  = arith.addf %sc, %rb : f32
          %qi  = arith.fptosi %rn : f32 to i32
          %qf  = arith.sitofp %qi : i32 to f32
          %zh  = arith.mulf %qf, %qs : f32
          memref.store %zh, %z_hat[%o] : memref<8xf32>
          %az  = math.absf %zt : f32
          %nr  = arith.addf %ar, %az : f32
          scf.yield %nr : f32
        }
        // Dec MLP L1 (8->16) & L2 (16->16 + skip)
        scf.for %o = %c0 to %c16 step %c1 {
          %bi = arith.addi %c1824, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o8 = arith.muli %o, %c8 : index
          %wb = arith.addi %c1696, %o8 : index
          %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %zv = memref.load %z_hat[%c] : memref<8xf32>
            %pr = arith.mulf %wv, %zv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %acc, %dm1_pre[%o] : memref<16xf32>
          memref.store %ao,  %dm1_act[%o] : memref<16xf32>
        }
        scf.for %o = %c0 to %c16 step %c1 {
          %bi = arith.addi %c2096, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c1840, %o16 : index
          %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %dm1_act[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          %sk = memref.load %dm1_act[%o] : memref<16xf32>
          %rs = arith.addf %ao, %sk : f32
          memref.store %acc, %dm2_pre[%o] : memref<16xf32>
          memref.store %rs,  %dm2_act[%o] : memref<16xf32>
        }
        // Dec S3 (16->16 + skip)
        scf.for %o = %c0 to %c16 step %c1 {
          %bi = arith.addi %c2496, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c2240, %o16 : index
          %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %dm2_act[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          %sk = memref.load %dm2_act[%o] : memref<16xf32>
          %rs = arith.addf %ao, %sk : f32
          memref.store %acc, %ds3_pre[%o] : memref<16xf32>
          memref.store %rs,  %ds3_act[%o] : memref<16xf32>
        }
        // Dec S2 (16->10)
        scf.for %o = %c0 to %c10 step %c1 {
          %bi = arith.addi %c2744, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c2584, %o16 : index
          %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %ds3_act[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %is_uv = arith.cmpi uge, %o, %c8 : index
          %ao = scf.if %is_uv -> (f32) {
            %tv = func.call @na_tanh_r(%acc) : (f32) -> f32
            scf.yield %tv : f32
          } else {
            %sv = func.call @na_silu_r(%acc) : (f32) -> f32
            scf.yield %sv : f32
          }
          memref.store %acc, %ds2_pre[%o] : memref<10xf32>
          memref.store %ao,  %ds2_act[%o] : memref<10xf32>
        }

        // --- Backward Pass (Exact Analytical Gradients!) ---
        scf.for %c = %c0 to %c10 step %c1 { memref.store %f0, %g_ds2[%c] : memref<10xf32> }
        scf.for %c = %c0 to %c16 step %c1 {
          memref.store %f0, %g_ds3[%c] : memref<16xf32>
          memref.store %f0, %g_dm2[%c] : memref<16xf32>
          memref.store %f0, %g_dm1[%c] : memref<16xf32>
          memref.store %f0, %g_em1[%c] : memref<16xf32>
          memref.store %f0, %g_s3[%c]  : memref<16xf32>
          memref.store %f0, %g_s2[%c]  : memref<16xf32>
        }
        scf.for %c = %c0 to %c8 step %c1 { memref.store %f0, %g_z[%c] : memref<8xf32> }

        // Dec S1 (8->4) forward + Y MSE loss + backward
        %y_mse = scf.for %p = %c0 to %c4 step %c1 iter_args(%ay = %f0) -> (f32) {
          %bi = arith.addi %c2812, %p : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %p8 = arith.muli %p, %c8 : index
          %wb = arith.addi %c2780, %p8 : index
          %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %ds2_act[%c] : memref<10xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %yp = func.call @na_tanh_r(%acc) : (f32) -> f32
          %yt = memref.load %tgt_y[%p] : memref<4xf32>
          %err = arith.subf %yp, %yt : f32
          %e2  = arith.mulf %err, %err : f32
          %td  = func.call @tanh_r_deriv(%acc) : (f32) -> f32
          %dl0 = arith.mulf %f05, %err : f32 // d(0.25*err^2)/dyp = 0.5*err
          %dl  = arith.mulf %dl0, %td : f32
          // Accumulate bias & weight grads for Dec S1
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          scf.for %c = %c0 to %c8 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %ds2_act[%c] : memref<10xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_ds2[%c] : memref<10xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_ds2[%c] : memref<10xf32>
          }
          %ny = arith.addf %ay, %e2 : f32
          scf.yield %ny : f32
        }

        // Chroma U, V MSE loss + backward into g_ds2[8], g_ds2[9]
        %up = memref.load %ds2_act[%c8] : memref<10xf32>
        %vp = memref.load %ds2_act[%c9] : memref<10xf32>
        %eu = arith.subf %up, %tgt_u : f32
        %ev = arith.subf %vp, %tgt_v : f32
        %eu2 = arith.mulf %eu, %eu : f32
        %ev2 = arith.mulf %ev, %ev : f32
        memref.store %eu, %g_ds2[%c8] : memref<10xf32>
        memref.store %ev, %g_ds2[%c9] : memref<10xf32>

        // Backward Dec S2 (16->10)
        scf.for %o = %c0 to %c10 step %c1 {
          %go = memref.load %g_ds2[%o] : memref<10xf32>
          %pr = memref.load %ds2_pre[%o] : memref<10xf32>
          %is_uv = arith.cmpi uge, %o, %c8 : index
          %dv = scf.if %is_uv -> (f32) {
            %t = func.call @tanh_r_deriv(%pr) : (f32) -> f32
            scf.yield %t : f32
          } else {
            %s = func.call @silu_r_deriv(%pr) : (f32) -> f32
            scf.yield %s : f32
          }
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c2744, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c2584, %o16 : index
          scf.for %c = %c0 to %c16 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %ds3_act[%c] : memref<16xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_ds3[%c] : memref<16xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_ds3[%c] : memref<16xf32>
          }
        }

        // Backward Dec S3 (16->16 + skip)
        scf.for %o = %c0 to %c16 step %c1 {
          %go = memref.load %g_ds3[%o] : memref<16xf32>
          // Skip connection gradient directly into g_dm2[o]
          %sk0 = memref.load %g_dm2[%o] : memref<16xf32>
          %sk1 = arith.addf %sk0, %go : f32
          memref.store %sk1, %g_dm2[%o] : memref<16xf32>
          %pr = memref.load %ds3_pre[%o] : memref<16xf32>
          %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c2496, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c2240, %o16 : index
          scf.for %c = %c0 to %c16 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %dm2_act[%c] : memref<16xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_dm2[%c] : memref<16xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_dm2[%c] : memref<16xf32>
          }
        }

        // Backward Shared Dec MLP L2 (16->16 + skip)
        scf.for %o = %c0 to %c16 step %c1 {
          %go = memref.load %g_dm2[%o] : memref<16xf32>
          %sk0 = memref.load %g_dm1[%o] : memref<16xf32>
          %sk1 = arith.addf %sk0, %go : f32
          memref.store %sk1, %g_dm1[%o] : memref<16xf32>
          %pr = memref.load %dm2_pre[%o] : memref<16xf32>
          %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c2096, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c1840, %o16 : index
          scf.for %c = %c0 to %c16 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %dm1_act[%c] : memref<16xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_dm1[%c] : memref<16xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_dm1[%c] : memref<16xf32>
          }
        }

        // Backward Shared Dec MLP L1 (8->16) -> g_z[8]
        scf.for %o = %c0 to %c16 step %c1 {
          %go = memref.load %g_dm1[%o] : memref<16xf32>
          %pr = memref.load %dm1_pre[%o] : memref<16xf32>
          %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c1824, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o8 = arith.muli %o, %c8 : index
          %wb = arith.addi %c1696, %o8 : index
          scf.for %c = %c0 to %c8 step %c1 {
            %wi = arith.addi %wb, %c : index
            %zv = memref.load %z_hat[%c] : memref<8xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %zv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gz0 = memref.load %g_z[%c] : memref<8xf32>
            %dgz = arith.mulf %dl, %wv : f32
            %gz1 = arith.addf %gz0, %dgz : f32
            memref.store %gz1, %g_z[%c] : memref<8xf32>
          }
        }

        // Straight-Through Estimator (STE) + L1 rate penalty -> Backward Shared Enc MLP L2 (16->8)
        scf.for %o = %c0 to %c8 step %c1 {
          %gz0 = memref.load %g_z[%o] : memref<8xf32>
          %zhv = memref.load %z_hat[%o] : memref<8xf32>
          %neg = arith.cmpf olt, %zhv, %f0 : f32
          %sgn = arith.select %neg, %fn1, %f1 : f32
          %rp  = arith.mulf %lambda_r, %sgn : f32
          %dl  = arith.addf %gz0, %rp : f32
          %bi  = arith.addi %c1168, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb  = arith.addi %c1040, %o16 : index
          scf.for %c = %c0 to %c16 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %em1_act[%c] : memref<16xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_em1[%c] : memref<16xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_em1[%c] : memref<16xf32>
          }
        }

        // Backward Shared Enc MLP L1 (16->16 + skip)
        scf.for %o = %c0 to %c16 step %c1 {
          %go = memref.load %g_em1[%o] : memref<16xf32>
          %sk0 = memref.load %g_s3[%o] : memref<16xf32>
          %sk1 = arith.addf %sk0, %go : f32
          memref.store %sk1, %g_s3[%o] : memref<16xf32>
          %pr = memref.load %em1_pre[%o] : memref<16xf32>
          %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c1024, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c768, %o16 : index
          scf.for %c = %c0 to %c16 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %s3_act[%c] : memref<16xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_s3[%c] : memref<16xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_s3[%c] : memref<16xf32>
          }
        }

        // Backward Enc S3 (16->16) & Enc S2 (10->16)
        scf.for %o = %c0 to %c16 step %c1 {
          %go = memref.load %g_s3[%o] : memref<16xf32>
          %pr = memref.load %s3_pre[%o] : memref<16xf32>
          %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c744, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c488, %o16 : index
          scf.for %c = %c0 to %c16 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %s2_act[%c] : memref<16xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_s2[%c] : memref<16xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_s2[%c] : memref<16xf32>
          }
        }
        scf.for %o = %c0 to %c16 step %c1 {
          %go = memref.load %g_s2[%o] : memref<16xf32>
          %pr = memref.load %s2_pre[%o] : memref<16xf32>
          %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c340, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o10 = arith.muli %o, %c10 : index
          %wb = arith.addi %c180, %o10 : index
          scf.for %c = %c0 to %c10 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %in10[%c] : memref<10xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
          }
        }

        %yl0 = arith.mulf %y_mse, %f025 : f32
        %uvl = arith.addf %eu2, %ev2 : f32
        %uvh = arith.mulf %uvl, %f05 : f32
        %dl_tot = arith.addf %yl0, %uvh : f32
        %rl_s = arith.mulf %lambda_r, %r_loss : f32
        %step_l = arith.addf %dl_tot, %rl_s : f32
        %nl = arith.addf %bl, %step_l : f32
        %nc = arith.addf %bc, %f1 : f32
        scf.yield %nl, %nc : f32, f32
      }
      scf.yield %yl, %yc : f32, f32
    }

    // Normalize accumulated gradients by token count
    %cnt_safe = arith.maximumf %tot_cnt, %f1 : f32
    %inv_c = arith.divf %f1, %cnt_safe : f32
    %c4096 = arith.constant 4096 : index
    scf.for %i = %c0 to %c4096 step %c1 {
      %g = memref.load %grad[%i] : memref<4096xf32>
      %gn = arith.mulf %g, %inv_c : f32
      memref.store %gn, %grad[%i] : memref<4096xf32>
    }
    %mean_loss = arith.mulf %tot_loss, %inv_c : f32
    return %mean_loss : f32
  }

  // ---------------------------------------------------------------------------
  // 3. Analytical Backprop for Learned Neural Entropy Model P_psi (Laplacian NLL)
  //    Minimizes L = ln(2*sigma) + |q - mu| / sigma directly over quantized latents!
  // ---------------------------------------------------------------------------
  func.func @aaa9_train_step_entropy(
      %q_in: memref<1073741824xi16>,
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %n_tokens: i64, %lw: i64, %is_inter: i64) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c3968 = arith.constant 3968 : index
    %c4032 = arith.constant 4032 : index
    %c4040 = arith.constant 4040 : index
    %c4048 = arith.constant 4048 : index
    %c4056 = arith.constant 4056 : index
    %c4057 = arith.constant 4057 : index
    %c0_64 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %fn1 = arith.constant -1.0 : f32
    %f025 = arith.constant 0.25 : f32
    %f64 = arith.constant 64.0 : f32
    %f0125 = arith.constant 0.125 : f32
    %f01 = arith.constant 0.1 : f32

    %nt = arith.index_cast %n_tokens : i64 to index
    %lwi = arith.index_cast %lw : i64 to index
    %inter_f = arith.sitofp %is_inter : i64 to f32
    %ctx8 = memref.alloca() : memref<8xf32>
    %h_pre = memref.alloca() : memref<8xf32>
    %h_act = memref.alloca() : memref<8xf32>

    %tot_nll, %cnt = scf.for %t = %c0 to %nt step %c1 iter_args(%al = %f0, %ac = %f0) -> (f32, f32) {
      %z_off = arith.muli %t, %c8 : index
      %has_l = arith.cmpi ugt, %t, %c0 : index
      %has_t = arith.cmpi uge, %t, %lwi : index
      %tl, %tc = scf.for %c = %c0 to %c8 step %c1 iter_args(%bl = %al, %bc = %ac) -> (f32, f32) {
        %zi = arith.addi %z_off, %c : index
        %q16 = memref.load %q_in[%zi] : memref<1073741824xi16>
        %q32 = arith.extsi %q16 : i16 to i32
        %qf  = arith.sitofp %q32 : i32 to f32

        %ql = scf.if %has_l -> (f32) {
          %tm1 = arith.subi %t, %c1 : index
          %lo  = arith.muli %tm1, %c8 : index
          %li  = arith.addi %lo, %c : index
          %v16 = memref.load %q_in[%li] : memref<1073741824xi16>
          %v32 = arith.extsi %v16 : i16 to i32
          %vf  = arith.sitofp %v32 : i32 to f32
          scf.yield %vf : f32
        } else { scf.yield %f0 : f32 }
        %qt = scf.if %has_t -> (f32) {
          %tt  = arith.subi %t, %lwi : index
          %to  = arith.muli %tt, %c8 : index
          %ti  = arith.addi %to, %c : index
          %v16 = memref.load %q_in[%ti] : memref<1073741824xi16>
          %v32 = arith.extsi %v16 : i16 to i32
          %vf  = arith.sitofp %v32 : i32 to f32
          scf.yield %vf : f32
        } else { scf.yield %f0 : f32 }

        %ql_s = arith.mulf %ql, %f01 : f32
        %qt_s = arith.mulf %qt, %f01 : f32
        %aql  = math.absf %ql_s : f32
        %aqt  = math.absf %qt_s : f32
        %ci32 = arith.index_cast %c : index to i32
        %cf   = arith.sitofp %ci32 : i32 to f32
        %cn   = arith.mulf %cf, %f0125 : f32
        %c2i = arith.constant 2 : index
        %c3i = arith.constant 3 : index
        %c4i = arith.constant 4 : index
        %c5i = arith.constant 5 : index
        %c6i = arith.constant 6 : index
        %c7i = arith.constant 7 : index
        memref.store %ql_s, %ctx8[%c0] : memref<8xf32>
        memref.store %qt_s, %ctx8[%c1] : memref<8xf32>
        memref.store %aql,  %ctx8[%c2i] : memref<8xf32>
        memref.store %aqt,  %ctx8[%c3i] : memref<8xf32>
        memref.store %f0,   %ctx8[%c4i] : memref<8xf32>
        memref.store %f0,   %ctx8[%c5i] : memref<8xf32>
        memref.store %cn,   %ctx8[%c6i] : memref<8xf32>
        memref.store %inter_f, %ctx8[%c7i] : memref<8xf32>

        // Forward P_psi (8 -> 8 -> SiLU -> 2)
        scf.for %o = %c0 to %c8 step %c1 {
          %bi = arith.addi %c4032, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o8 = arith.muli %o, %c8 : index
          %wb = arith.addi %c3968, %o8 : index
          %acc = scf.for %j = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %j : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %ctx8[%j] : memref<8xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %acc, %h_pre[%o] : memref<8xf32>
          memref.store %ao,  %h_act[%o] : memref<8xf32>
        }
        %bmu = memref.load %w[%c4056] : memref<4096xf32>
        %bsg = memref.load %w[%c4057] : memref<4096xf32>
        %mu, %sr = scf.for %j = %c0 to %c8 step %c1 iter_args(%sm = %bmu, %ss = %bsg) -> (f32, f32) {
          %hv = memref.load %h_act[%j] : memref<8xf32>
          %im = arith.addi %c4040, %j : index
          %is = arith.addi %c4048, %j : index
          %wm = memref.load %w[%im] : memref<4096xf32>
          %ws = memref.load %w[%is] : memref<4096xf32>
          %pm = arith.mulf %wm, %hv : f32
          %ps = arith.mulf %ws, %hv : f32
          %nm = arith.addf %sm, %pm : f32
          %ns = arith.addf %ss, %ps : f32
          scf.yield %nm, %ns : f32, f32
        }
        %sr1 = arith.addf %sr, %f1 : f32
        %sp  = func.call @na_silu_r(%sr1) : (f32) -> f32
        %sg0 = arith.addf %f025, %sp : f32
        %sg1 = arith.maximumf %sg0, %f025 : f32
        %sig = arith.minimumf %sg1, %f64 : f32

        // Exact Laplacian NLL gradients: dL/dmu = -sign(q - mu)/sig, dL/dsig = (1/sig) - |q - mu|/sig^2
        %diff = arith.subf %qf, %mu : f32
        %adif = math.absf %diff : f32
        %dneg = arith.cmpf olt, %diff, %f0 : f32
        %dsgn = arith.select %dneg, %fn1, %f1 : f32
        %inv_s = arith.divf %f1, %sig : f32
        %n_dsgn = arith.subf %f0, %dsgn : f32
        %g_mu = arith.mulf %n_dsgn, %inv_s : f32

        %ad_s = arith.mulf %adif, %inv_s : f32
        %om_r = arith.subf %f1, %ad_s : f32
        %g_sig = arith.mulf %om_r, %inv_s : f32
        %dsp  = func.call @silu_r_deriv(%sr1) : (f32) -> f32
        %g_sr = arith.mulf %g_sig, %dsp : f32

        // Accumulate W2/b2 & W1/b1 gradients for P_psi
        %gbm0 = memref.load %grad[%c4056] : memref<4096xf32>
        %gbm1 = arith.addf %gbm0, %g_mu : f32
        memref.store %gbm1, %grad[%c4056] : memref<4096xf32>
        %gbs0 = memref.load %grad[%c4057] : memref<4096xf32>
        %gbs1 = arith.addf %gbs0, %g_sr : f32
        memref.store %gbs1, %grad[%c4057] : memref<4096xf32>

        scf.for %j = %c0 to %c8 step %c1 {
          %hv = memref.load %h_act[%j] : memref<8xf32>
          %im = arith.addi %c4040, %j : index
          %is = arith.addi %c4048, %j : index
          %gwm0 = memref.load %grad[%im] : memref<4096xf32>
          %dwm  = arith.mulf %g_mu, %hv : f32
          %gwm1 = arith.addf %gwm0, %dwm : f32
          memref.store %gwm1, %grad[%im] : memref<4096xf32>
          %gws0 = memref.load %grad[%is] : memref<4096xf32>
          %dws  = arith.mulf %g_sr, %hv : f32
          %gws1 = arith.addf %gws0, %dws : f32
          memref.store %gws1, %grad[%is] : memref<4096xf32>

          %wm = memref.load %w[%im] : memref<4096xf32>
          %ws = memref.load %w[%is] : memref<4096xf32>
          %gh0 = arith.mulf %g_mu, %wm : f32
          %gh1 = arith.mulf %g_sr, %ws : f32
          %gh  = arith.addf %gh0, %gh1 : f32
          %hp  = memref.load %h_pre[%j] : memref<8xf32>
          %dh  = func.call @silu_r_deriv(%hp) : (f32) -> f32
          %dl  = arith.mulf %gh, %dh : f32
          %bj  = arith.addi %c4032, %j : index
          %gb0 = memref.load %grad[%bj] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bj] : memref<4096xf32>
          %j8 = arith.muli %j, %c8 : index
          %wb = arith.addi %c3968, %j8 : index
          scf.for %k = %c0 to %c8 step %c1 {
            %wi = arith.addi %wb, %k : index
            %iv = memref.load %ctx8[%k] : memref<8xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
          }
        }

        // Approximate NLL score = sig + |q - mu| / sig (monotone proxy for bits)
        %nll_p = arith.addf %sig, %ad_s : f32
        %nl = arith.addf %bl, %nll_p : f32
        %nc = arith.addf %bc, %f1 : f32
        scf.yield %nl, %nc : f32, f32
      }
      scf.yield %tl, %tc : f32, f32
    }

    %cs = arith.maximumf %cnt, %f1 : f32
    %inv_c = arith.divf %f1, %cs : f32
    %c90 = arith.constant 90 : index
    scf.for %i = %c0 to %c90 step %c1 {
      %idx = arith.addi %c3968, %i : index
      %g = memref.load %grad[%idx] : memref<4096xf32>
      %gn = arith.mulf %g, %inv_c : f32
      memref.store %gn, %grad[%idx] : memref<4096xf32>
    }
    %mean_nll = arith.mulf %tot_nll, %inv_c : f32
    return %mean_nll : f32
  }

  // ---------------------------------------------------------------------------
  // 3b. End-to-End Audio Autoencoder Backpropagation + STE + Shared MLP Training
  //     Trains Audio Enc S1/S2 + Shared Enc MLP + Shared Dec MLP + Audio Dec S2/S1!
  // ---------------------------------------------------------------------------
  func.func @aaa9_train_step_audio(
      %pcm_in: memref<1073741824xi16>,
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %n_frames: i64, %ch: i64,
      %qstep: f32, %lambda_r: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c768 = arith.constant 768 : index
    %c1024 = arith.constant 1024 : index
    %c1040 = arith.constant 1040 : index
    %c1168 = arith.constant 1168 : index
    %c1696 = arith.constant 1696 : index
    %c1824 = arith.constant 1824 : index
    %c1840 = arith.constant 1840 : index
    %c2096 = arith.constant 2096 : index
    %c2880 = arith.constant 2880 : index
    %c2912 = arith.constant 2912 : index
    %c2920 = arith.constant 2920 : index
    %c3048 = arith.constant 3048 : index
    %c3264 = arith.constant 3264 : index
    %c3392 = arith.constant 3392 : index
    %c3400 = arith.constant 3400 : index
    %c3432 = arith.constant 3432 : index

    %f0 = arith.constant 0.0 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %fn1 = arith.constant -1.0 : f32
    %finv32k = arith.constant 3.0517578125e-05 : f32
    %fmin_s = arith.constant 1.0e-04 : f32
    %qs = arith.maximumf %qstep, %fmin_s : f32
    %inv_qs = arith.divf %f1, %qs : f32

    %nf = arith.index_cast %n_frames : i64 to index
    %chi = arith.index_cast %ch : i64 to index
    %is_st = arith.cmpi uge, %chi, %c2 : index
    %n_tok = arith.divui %nf, %c8 : index
    %nfm1 = arith.subi %nf, %c1 : index

    %in4     = memref.alloca() : memref<4xf32>
    %s1_pre  = memref.alloca() : memref<8xf32>
    %s1_act  = memref.alloca() : memref<8xf32>
    %s2_pre  = memref.alloca() : memref<16xf32>
    %s2_act  = memref.alloca() : memref<16xf32>
    %em1_pre = memref.alloca() : memref<16xf32>
    %em1_act = memref.alloca() : memref<16xf32>
    %z_hat   = memref.alloca() : memref<8xf32>
    %dm1_pre = memref.alloca() : memref<16xf32>
    %dm1_act = memref.alloca() : memref<16xf32>
    %dm2_pre = memref.alloca() : memref<16xf32>
    %dm2_act = memref.alloca() : memref<16xf32>
    %ds2_pre = memref.alloca() : memref<8xf32>
    %ds2_act = memref.alloca() : memref<8xf32>

    %g_ds2 = memref.alloca() : memref<8xf32>
    %g_dm2 = memref.alloca() : memref<16xf32>
    %g_dm1 = memref.alloca() : memref<16xf32>
    %g_z   = memref.alloca() : memref<8xf32>
    %g_em1 = memref.alloca() : memref<16xf32>
    %g_s2  = memref.alloca() : memref<16xf32>
    %g_s1  = memref.alloca() : memref<8xf32>

    %tot_loss, %tot_cnt = scf.for %t = %c0 to %n_tok step %c1
        iter_args(%al = %f0, %ac = %f0) -> (f32, f32) {
      %i0_r = arith.muli %t, %c8 : index
      %i1_r = arith.addi %i0_r, %c1 : index
      %i0 = arith.minui %i0_r, %nfm1 : index
      %i1 = arith.minui %i1_r, %nfm1 : index
      %idx0 = arith.muli %i0, %chi : index
      %idx1 = arith.muli %i1, %chi : index
      %l0s = memref.load %pcm_in[%idx0] : memref<1073741824xi16>
      %l1s = memref.load %pcm_in[%idx1] : memref<1073741824xi16>
      %r0s = scf.if %is_st -> (i16) {
        %ri = arith.addi %idx0, %c1 : index
        %rv = memref.load %pcm_in[%ri] : memref<1073741824xi16>
        scf.yield %rv : i16
      } else { scf.yield %l0s : i16 }
      %r1s = scf.if %is_st -> (i16) {
        %ri = arith.addi %idx1, %c1 : index
        %rv = memref.load %pcm_in[%ri] : memref<1073741824xi16>
        scf.yield %rv : i16
      } else { scf.yield %l1s : i16 }
      %l0i = arith.extsi %l0s : i16 to i32
      %l1i = arith.extsi %l1s : i16 to i32
      %r0i = arith.extsi %r0s : i16 to i32
      %r1i = arith.extsi %r1s : i16 to i32
      %l0f = arith.sitofp %l0i : i32 to f32
      %l1f = arith.sitofp %l1i : i32 to f32
      %r0f = arith.sitofp %r0i : i32 to f32
      %r1f = arith.sitofp %r1i : i32 to f32
      %x0 = arith.mulf %l0f, %finv32k : f32
      %x1 = arith.mulf %l1f, %finv32k : f32
      %x2 = arith.mulf %r0f, %finv32k : f32
      %x3 = arith.mulf %r1f, %finv32k : f32
      memref.store %x0, %in4[%c0] : memref<4xf32>
      memref.store %x1, %in4[%c1] : memref<4xf32>
      memref.store %x2, %in4[%c2] : memref<4xf32>
      memref.store %x3, %in4[%c3] : memref<4xf32>

      // Forward: Audio Enc S1 (4->8)
      scf.for %o = %c0 to %c8 step %c1 {
        %bi = arith.addi %c2912, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o4 = arith.muli %o, %c4 : index
        %wb = arith.addi %c2880, %o4 : index
        %acc = scf.for %c = %c0 to %c4 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %in4[%c] : memref<4xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @na_silu_r(%acc) : (f32) -> f32
        memref.store %acc, %s1_pre[%o] : memref<8xf32>
        memref.store %ao,  %s1_act[%o] : memref<8xf32>
      }
      // Audio Enc S2 (8->16)
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c3048, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o8 = arith.muli %o, %c8 : index
        %wb = arith.addi %c2920, %o8 : index
        %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %s1_act[%c] : memref<8xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @na_silu_r(%acc) : (f32) -> f32
        memref.store %acc, %s2_pre[%o] : memref<16xf32>
        memref.store %ao,  %s2_act[%o] : memref<16xf32>
      }
      // Shared Enc MLP L1 (16->16 + skip)
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c1024, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c768, %o16 : index
        %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %s2_act[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @na_silu_r(%acc) : (f32) -> f32
        %sk = memref.load %s2_act[%o] : memref<16xf32>
        %rs = arith.addf %ao, %sk : f32
        memref.store %acc, %em1_pre[%o] : memref<16xf32>
        memref.store %rs,  %em1_act[%o] : memref<16xf32>
      }
      // Shared Enc MLP L2 (16->8) + STE
      %r_loss = scf.for %o = %c0 to %c8 step %c1 iter_args(%ar = %f0) -> (f32) {
        %bi = arith.addi %c1168, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c1040, %o16 : index
        %zt = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %em1_act[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %sc = arith.mulf %zt, %inv_qs : f32
        %neg = arith.cmpf olt, %sc, %f0 : f32
        %rb  = arith.select %neg, %fn05, %f05 : f32
        %rn  = arith.addf %sc, %rb : f32
        %qi  = arith.fptosi %rn : f32 to i32
        %qf  = arith.sitofp %qi : i32 to f32
        %zh  = arith.mulf %qf, %qs : f32
        memref.store %zh, %z_hat[%o] : memref<8xf32>
        %az  = math.absf %zt : f32
        %nr  = arith.addf %ar, %az : f32
        scf.yield %nr : f32
      }
      // Shared Dec MLP L1 (8->16) & L2 (16->16 + skip)
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c1824, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o8 = arith.muli %o, %c8 : index
        %wb = arith.addi %c1696, %o8 : index
        %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %zv = memref.load %z_hat[%c] : memref<8xf32>
          %pr = arith.mulf %wv, %zv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @na_silu_r(%acc) : (f32) -> f32
        memref.store %acc, %dm1_pre[%o] : memref<16xf32>
        memref.store %ao,  %dm1_act[%o] : memref<16xf32>
      }
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c2096, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c1840, %o16 : index
        %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %dm1_act[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @na_silu_r(%acc) : (f32) -> f32
        %sk = memref.load %dm1_act[%o] : memref<16xf32>
        %rs = arith.addf %ao, %sk : f32
        memref.store %acc, %dm2_pre[%o] : memref<16xf32>
        memref.store %rs,  %dm2_act[%o] : memref<16xf32>
      }
      // Audio Dec S2 (16->8)
      scf.for %o = %c0 to %c8 step %c1 {
        %bi = arith.addi %c3392, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c3264, %o16 : index
        %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %dm2_act[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @na_silu_r(%acc) : (f32) -> f32
        memref.store %acc, %ds2_pre[%o] : memref<8xf32>
        memref.store %ao,  %ds2_act[%o] : memref<8xf32>
      }

      // Zero per-token backward buffers
      scf.for %c = %c0 to %c8 step %c1 {
        memref.store %f0, %g_ds2[%c] : memref<8xf32>
        memref.store %f0, %g_z[%c]   : memref<8xf32>
        memref.store %f0, %g_s1[%c]  : memref<8xf32>
      }
      scf.for %c = %c0 to %c16 step %c1 {
        memref.store %f0, %g_dm2[%c] : memref<16xf32>
        memref.store %f0, %g_dm1[%c] : memref<16xf32>
        memref.store %f0, %g_em1[%c] : memref<16xf32>
        memref.store %f0, %g_s2[%c]  : memref<16xf32>
      }

      // Audio Dec S1 (8->4) forward + MSE loss + backward
      %a_mse = scf.for %p = %c0 to %c4 step %c1 iter_args(%am = %f0) -> (f32) {
        %bi = arith.addi %c3432, %p : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %p8 = arith.muli %p, %c8 : index
        %wb = arith.addi %c3400, %p8 : index
        %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %ds2_act[%c] : memref<8xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ap = func.call @na_tanh_r(%acc) : (f32) -> f32
        %at = memref.load %in4[%p] : memref<4xf32>
        %err = arith.subf %ap, %at : f32
        %e2  = arith.mulf %err, %err : f32
        %td  = func.call @tanh_r_deriv(%acc) : (f32) -> f32
        %dl0 = arith.mulf %f05, %err : f32
        %dl  = arith.mulf %dl0, %td : f32
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        scf.for %c = %c0 to %c8 step %c1 {
          %wi = arith.addi %wb, %c : index
          %iv = memref.load %ds2_act[%c] : memref<8xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
          %wv  = memref.load %w[%wi] : memref<4096xf32>
          %gi0 = memref.load %g_ds2[%c] : memref<8xf32>
          %dgi = arith.mulf %dl, %wv : f32
          %gi1 = arith.addf %gi0, %dgi : f32
          memref.store %gi1, %g_ds2[%c] : memref<8xf32>
        }
        %nm = arith.addf %am, %e2 : f32
        scf.yield %nm : f32
      }

      // Backward Audio Dec S2 (16->8)
      scf.for %o = %c0 to %c8 step %c1 {
        %go = memref.load %g_ds2[%o] : memref<8xf32>
        %pr = memref.load %ds2_pre[%o] : memref<8xf32>
        %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
        %dl = arith.mulf %go, %dv : f32
        %bi = arith.addi %c3392, %o : index
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c3264, %o16 : index
        scf.for %c = %c0 to %c16 step %c1 {
          %wi = arith.addi %wb, %c : index
          %iv = memref.load %dm2_act[%c] : memref<16xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
          %wv  = memref.load %w[%wi] : memref<4096xf32>
          %gi0 = memref.load %g_dm2[%c] : memref<16xf32>
          %dgi = arith.mulf %dl, %wv : f32
          %gi1 = arith.addf %gi0, %dgi : f32
          memref.store %gi1, %g_dm2[%c] : memref<16xf32>
        }
      }

      // Backward Shared Dec MLP L2 (16->16 + skip)
      scf.for %o = %c0 to %c16 step %c1 {
        %go = memref.load %g_dm2[%o] : memref<16xf32>
        %sk0 = memref.load %g_dm1[%o] : memref<16xf32>
        %sk1 = arith.addf %sk0, %go : f32
        memref.store %sk1, %g_dm1[%o] : memref<16xf32>
        %pr = memref.load %dm2_pre[%o] : memref<16xf32>
        %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
        %dl = arith.mulf %go, %dv : f32
        %bi = arith.addi %c2096, %o : index
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c1840, %o16 : index
        scf.for %c = %c0 to %c16 step %c1 {
          %wi = arith.addi %wb, %c : index
          %iv = memref.load %dm1_act[%c] : memref<16xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
          %wv  = memref.load %w[%wi] : memref<4096xf32>
          %gi0 = memref.load %g_dm1[%c] : memref<16xf32>
          %dgi = arith.mulf %dl, %wv : f32
          %gi1 = arith.addf %gi0, %dgi : f32
          memref.store %gi1, %g_dm1[%c] : memref<16xf32>
        }
      }

      // Backward Shared Dec MLP L1 (8->16)
      scf.for %o = %c0 to %c16 step %c1 {
        %go = memref.load %g_dm1[%o] : memref<16xf32>
        %pr = memref.load %dm1_pre[%o] : memref<16xf32>
        %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
        %dl = arith.mulf %go, %dv : f32
        %bi = arith.addi %c1824, %o : index
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        %o8 = arith.muli %o, %c8 : index
        %wb = arith.addi %c1696, %o8 : index
        scf.for %c = %c0 to %c8 step %c1 {
          %wi = arith.addi %wb, %c : index
          %zv = memref.load %z_hat[%c] : memref<8xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %zv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
          %wv  = memref.load %w[%wi] : memref<4096xf32>
          %gi0 = memref.load %g_z[%c] : memref<8xf32>
          %dgi = arith.mulf %dl, %wv : f32
          %gi1 = arith.addf %gi0, %dgi : f32
          memref.store %gi1, %g_z[%c] : memref<8xf32>
        }
      }

      // Backward STE + Shared Enc MLP L2 (16->8)
      scf.for %o = %c0 to %c8 step %c1 {
        %gz0 = memref.load %g_z[%o] : memref<8xf32>
        %zh  = memref.load %z_hat[%o] : memref<8xf32>
        %zneg = arith.cmpf olt, %zh, %f0 : f32
        %zsgn = arith.select %zneg, %fn1, %f1 : f32
        %rpen = arith.mulf %lambda_r, %zsgn : f32
        %dl   = arith.addf %gz0, %rpen : f32
        %bi = arith.addi %c1168, %o : index
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c1040, %o16 : index
        scf.for %c = %c0 to %c16 step %c1 {
          %wi = arith.addi %wb, %c : index
          %iv = memref.load %em1_act[%c] : memref<16xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
          %wv  = memref.load %w[%wi] : memref<4096xf32>
          %gi0 = memref.load %g_em1[%c] : memref<16xf32>
          %dgi = arith.mulf %dl, %wv : f32
          %gi1 = arith.addf %gi0, %dgi : f32
          memref.store %gi1, %g_em1[%c] : memref<16xf32>
        }
      }

      // Backward Shared Enc MLP L1 (16->16 + skip)
      scf.for %o = %c0 to %c16 step %c1 {
        %go = memref.load %g_em1[%o] : memref<16xf32>
        %sk0 = memref.load %g_s2[%o] : memref<16xf32>
        %sk1 = arith.addf %sk0, %go : f32
        memref.store %sk1, %g_s2[%o] : memref<16xf32>
        %pr = memref.load %em1_pre[%o] : memref<16xf32>
        %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
        %dl = arith.mulf %go, %dv : f32
        %bi = arith.addi %c1024, %o : index
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c768, %o16 : index
        scf.for %c = %c0 to %c16 step %c1 {
          %wi = arith.addi %wb, %c : index
          %iv = memref.load %s2_act[%c] : memref<16xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
          %wv  = memref.load %w[%wi] : memref<4096xf32>
          %gi0 = memref.load %g_s2[%c] : memref<16xf32>
          %dgi = arith.mulf %dl, %wv : f32
          %gi1 = arith.addf %gi0, %dgi : f32
          memref.store %gi1, %g_s2[%c] : memref<16xf32>
        }
      }

      // Backward Audio Enc S2 (8->16)
      scf.for %o = %c0 to %c16 step %c1 {
        %go = memref.load %g_s2[%o] : memref<16xf32>
        %pr = memref.load %s2_pre[%o] : memref<16xf32>
        %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
        %dl = arith.mulf %go, %dv : f32
        %bi = arith.addi %c3048, %o : index
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        %o8 = arith.muli %o, %c8 : index
        %wb = arith.addi %c2920, %o8 : index
        scf.for %c = %c0 to %c8 step %c1 {
          %wi = arith.addi %wb, %c : index
          %iv = memref.load %s1_act[%c] : memref<8xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
          %wv  = memref.load %w[%wi] : memref<4096xf32>
          %gi0 = memref.load %g_s1[%c] : memref<8xf32>
          %dgi = arith.mulf %dl, %wv : f32
          %gi1 = arith.addf %gi0, %dgi : f32
          memref.store %gi1, %g_s1[%c] : memref<8xf32>
        }
      }

      // Backward Audio Enc S1 (4->8)
      scf.for %o = %c0 to %c8 step %c1 {
        %go = memref.load %g_s1[%o] : memref<8xf32>
        %pr = memref.load %s1_pre[%o] : memref<8xf32>
        %dv = func.call @silu_r_deriv(%pr) : (f32) -> f32
        %dl = arith.mulf %go, %dv : f32
        %bi = arith.addi %c2912, %o : index
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        %o4 = arith.muli %o, %c4 : index
        %wb = arith.addi %c2880, %o4 : index
        scf.for %c = %c0 to %c4 step %c1 {
          %wi = arith.addi %wb, %c : index
          %iv = memref.load %in4[%c] : memref<4xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
        }
      }

      %r_sc = arith.mulf %lambda_r, %r_loss : f32
      %tl   = arith.addf %a_mse, %r_sc : f32
      %nl   = arith.addf %al, %tl : f32
      %nc   = arith.addf %ac, %f1 : f32
      scf.yield %nl, %nc : f32, f32
    }

    // Normalize audio gradients by token count
    %cs = arith.maximumf %tot_cnt, %f1 : f32
    %inv_c = arith.divf %f1, %cs : f32
    %c4096 = arith.constant 4096 : index
    scf.for %i = %c0 to %c4096 step %c1 {
      %g = memref.load %grad[%i] : memref<4096xf32>
      %gn = arith.mulf %g, %inv_c : f32
      memref.store %gn, %grad[%i] : memref<4096xf32>
    }
    %mean_l = arith.mulf %tot_loss, %inv_c : f32
    return %mean_l : f32
  }

  // ---------------------------------------------------------------------------
  // 4. Multi-Agent Nash Equilibrium Encoder & Decoder Controllers
  //    Serves an unknown dynamic list of K >= 0 concurrent decoder instances!
  // ---------------------------------------------------------------------------
  func.func @aaa_nash_encoder_step(
      %state: memref<16xf32>,
      %client_pref_qp: memref<1024xf32>,
      %client_load: memref<1024xf32>,
      %num_clients: i64,
      %enc_load: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c0_64 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f030 = arith.constant 0.30 : f32
    %f035 = arith.constant 0.35 : f32
    %f065 = arith.constant 0.65 : f32
    %f10 = arith.constant 10.0 : f32
    %f256 = arith.constant 256.0 : f32
    %f200 = arith.constant 200.0 : f32

    %qp_cur = memref.load %state[%c0] : memref<16xf32>
    %has_c  = arith.cmpi sgt, %num_clients, %c0_64 : i64
    %nc_idx = arith.index_cast %num_clients : i64 to index

    %br_qp = scf.if %has_c -> (f32) {
      %sum_q, %max_l = scf.for %i = %c0 to %nc_idx step %c1 iter_args(%sq = %f0, %ml = %f0) -> (f32, f32) {
        %cq = memref.load %client_pref_qp[%i] : memref<1024xf32>
        %cl = memref.load %client_load[%i] : memref<1024xf32>
        %nsq = arith.addf %sq, %cq : f32
        %nml = arith.maximumf %ml, %cl : f32
        scf.yield %nsq, %nml : f32, f32
      }
      %ncf = arith.sitofp %num_clients : i64 to f32
      %avg_q = arith.divf %sum_q, %ncf : f32
      %peak_l = arith.maximumf %max_l, %enc_load : f32
      %ov = arith.subf %peak_l, %f030 : f32
      %ovp = arith.maximumf %ov, %f0 : f32
      %pen = arith.mulf %ovp, %f200 : f32
      %q1 = arith.addf %avg_q, %pen : f32
      scf.yield %q1 : f32
    } else {
      %ov = arith.subf %enc_load, %f030 : f32
      %ovp = arith.maximumf %ov, %f0 : f32
      %pen = arith.mulf %ovp, %f200 : f32
      %q1 = arith.addf %qp_cur, %pen : f32
      scf.yield %q1 : f32
    }

    %t0 = arith.mulf %f065, %qp_cur : f32
    %t1 = arith.mulf %f035, %br_qp : f32
    %q_next0 = arith.addf %t0, %t1 : f32
    %q_next1 = arith.maximumf %q_next0, %f10 : f32
    %q_next  = arith.minimumf %q_next1, %f256 : f32
    %diff = arith.subf %q_next, %qp_cur : f32
    %gap  = math.absf %diff : f32

    memref.store %q_next, %state[%c0] : memref<16xf32>
    memref.store %gap,    %state[%c3] : memref<16xf32>
    return %gap : f32
  }

  func.func @aaa_nash_decoder_step(%dstate: memref<16xf32>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %f0 = arith.constant 0.0 : f32
    %f030 = arith.constant 0.30 : f32
    %f10 = arith.constant 10.0 : f32
    %f256 = arith.constant 256.0 : f32
    %f150 = arith.constant 150.0 : f32
    %f128 = arith.constant 128.0 : f32

    %qp = memref.load %dstate[%c0] : memref<16xf32>
    %ld = memref.load %dstate[%c2] : memref<16xf32>
    %ov = arith.subf %ld, %f030 : f32
    %ovp = arith.maximumf %ov, %f0 : f32
    %adj = arith.mulf %ovp, %f150 : f32
    %pq0 = arith.addf %qp, %adj : f32
    %pq1 = arith.maximumf %pq0, %f10 : f32
    %pq  = arith.minimumf %pq1, %f256 : f32
    memref.store %pq,   %dstate[%c3] : memref<16xf32>
    memref.store %f128, %dstate[%c4] : memref<16xf32>
    return
  }
}
