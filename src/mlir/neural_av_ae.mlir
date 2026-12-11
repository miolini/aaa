// Adaptive Audio-visual Autoencoder (AAA9) — True End-to-End Nonlinear Joint A/V Neural Codec (Pure MLIR)
//
// ZERO classical wavelets, ZERO lifting, ZERO DCT, ZERO 3x3 CNNs, ZERO block splitting!
// Architecture (4096 float32 learned parameters = 16 KB, L1/shared-memory resident):
//   - Freestanding C1-smooth nonlinearities (zero libm, bit-exact CPU / GPU / WASM SIMD128):
//       sigmoid_r(x) = 0.5 * (1 + x / (1 + |x|))
//       silu_r(x)    = x * sigmoid_r(x)
//       tanh_r(x)    = x / (1 + |x|)
//   - Full-Frame Video Analysis Encoder E^V_theta (stride-8 separable 1D learned projections + SiLU):
//       Y (H,W) -> Stage1 H/V (H/2,W/2,8) + U/V (H/2,W/2,2) -> Stage2 (H/4,W/4,16) -> Stage3 (H/8,W/8,16)
//   - Full-Frame Audio Analysis Encoder E^A_theta (native 44.1/48 kHz, stride-8 1D learned projections + SiLU):
//       PCM (N,2) -> Stage1 (N/2,8) -> Stage2 (N/4,16) -> Stage3 (N/8,16)
//   - Bidirectional Cross-Modal FiLM (Video <-> Audio nonlinear feature modulation)
//   - Shared-Weight 2-Layer Residual SiLU Bottleneck MLP (16 -> 16 -> 8) for BOTH modalities
//   - Real Recurrent GRU Cell (8-dim hidden state h_{t-1} -> h_t with update & reset gates)
//   - Learned Neural Entropy Model P_psi (8 -> 8 -> SiLU -> 2 MLP predicting Laplacian (mu, sigma))
//   - Shared-Weight 2-Layer Residual SiLU Decoder MLP (8 -> 16 -> 16) + Full-Frame Nonlinear Synthesis D_phi
//
// Parameter Layout in memref<4096xf32>:
//   [   0..  19] Video Enc S1 H (1->4, 4-tap W[16] + b[4])
//   [  20..  99] Video Enc S1 V (4->8, 4-tap depthwise[16] + mix[32] + b[8])
//   [ 100.. 359] Video Enc S2   (10->16, 4-tap H/V dw[40+40] + mix[160] + b[16])
//   [ 360.. 767] Video Enc S3   (16->16, 4-tap H/V dw[64+64] + mix[256] + b[16])
//   [ 768..1183] Shared Enc MLP (16->16->8: W1[256]+b1[16]+W2[128]+b2[8])
//   [1184..1695] Shared GRU     (8->8: Wu[64],Uu[64],bu[8], Wr[64],Ur[64],br[8], Wh[64],Uh[64],bh[8], Wp[64],bp[8])
//   [1696..2111] Shared Dec MLP (8->16->16: W1[128]+b1[16]+W2[256]+b2[16])
//   [2112..2519] Video Dec S3   (16->16, 4-tap H/V dw[64+64] + mix[256] + b[16])
//   [2520..2779] Video Dec S2   (16->10, 4-tap H/V dw[64+64] + mix[160] - packed: H/V dw 2-tap[32+32]+mix[160]+b[10])
//   [2780..2879] Video Dec S1   (8->4->1: mix[32]+b[4] + 2-tap H/V[16] + out[4]+b[1])
//   [2880..3263] Audio Enc 1D   (S1 2->8 2-tap[32+8], S2 8->16 2-tap dw[16]+mix[128]+b[16], S3 16->16 2-tap dw[32]+diag_mix[128]+b[16])
//   [3264..3647] Audio Dec 1D   (S3 16->16, S2 16->8, S1 8->2 — exact mirror)
//   [3648..3967] Cross-Modal FiLM (A->V: Wg[16x8]+bg[16]+Wb[16x8]+bb[16]=288? Compact 8-dim: Wg[64]+bg[16]+Wb[64]+bb[16]=160 x 2 = 320)
//   [3968..4095] Neural Entropy MLP P_psi (8->8->2: W1[64]+b1[8]+W2[16]+b2[2] = 90)

module {
  // ---------------------------------------------------------------------------
  // Freestanding C1-Smooth Nonlinear Activations (Zero libm, bit-exact everywhere)
  // ---------------------------------------------------------------------------
  func.func private @tanh_r(%x: f32) -> f32 {
    %f1 = arith.constant 1.0 : f32
    %ax = math.absf %x : f32
    %d  = arith.addf %f1, %ax : f32
    %r  = arith.divf %x, %d : f32
    return %r : f32
  }

  func.func private @sigmoid_r(%x: f32) -> f32 {
    %f05 = arith.constant 0.5 : f32
    %f1  = arith.constant 1.0 : f32
    %t   = func.call @tanh_r(%x) : (f32) -> f32
    %s   = arith.addf %f1, %t : f32
    %r   = arith.mulf %f05, %s : f32
    return %r : f32
  }

  func.func private @silu_r(%x: f32) -> f32 {
    %s = func.call @sigmoid_r(%x) : (f32) -> f32
    %r = arith.mulf %x, %s : f32
    return %r : f32
  }

  // Deterministic LCG PRNG helper for Xavier/He neural weight initialization
  func.func private @init_rand(%state: i32) -> (i32, f32) {
    %mul = arith.constant 1664525 : i32
    %inc = arith.constant 1013904223 : i32
    %msk = arith.constant 65535 : i32
    %c16 = arith.constant 16 : i32
    %fhalf = arith.constant 32768.0 : f32
    %finv  = arith.constant 3.0517578125e-05 : f32 // 1 / 32768
    %s1 = arith.muli %state, %mul : i32
    %s2 = arith.addi %s1, %inc : i32
    %sh = arith.shrui %s2, %c16 : i32
    %lo = arith.andi %sh, %msk : i32
    %lf = arith.sitofp %lo : i32 to f32
    %c  = arith.subf %lf, %fhalf : f32
    %u  = arith.mulf %c, %finv : f32
    return %s2, %u : i32, f32
  }

  // ---------------------------------------------------------------------------
  // 1. Initialize AAA9 Nonlinear Neural Autoencoder Weights (Xavier/He + Identity Skip)
  // ---------------------------------------------------------------------------
  func.func @aaa9_init_weights(%w: memref<4096xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4096 = arith.constant 4096 : index
    %f0 = arith.constant 0.0 : f32
    %f02 = arith.constant 0.2 : f32
    %seed0 = arith.constant 1337429 : i32

    // Fill with small Xavier-scaled pseudo-random weights in [-0.2, +0.2]
    %s_fin = scf.for %i = %c0 to %c4096 step %c1 iter_args(%st = %seed0) -> (i32) {
      %sn, %u = func.call @init_rand(%st) : (i32) -> (i32, f32)
      %v = arith.mulf %u, %f02 : f32
      memref.store %v, %w[%i] : memref<4096xf32>
      scf.yield %sn : i32
    }

    // Zero all bias vectors & initialize structured near-identity projections for fast convergence
    // Video Enc S1 H (0..19): 4-tap smooth/edge filter bank
    %f025 = arith.constant 0.25 : f32
    %f05  = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f1   = arith.constant 1.0 : f32
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c10 = arith.constant 10 : index
    %c16 = arith.constant 16 : index
    %c20 = arith.constant 20 : index
    %c36 = arith.constant 36 : index
    %c68 = arith.constant 68 : index
    %c100 = arith.constant 100 : index
    %c180 = arith.constant 180 : index
    %c340 = arith.constant 340 : index
    %c360 = arith.constant 360 : index
    %c488 = arith.constant 488 : index
    %c744 = arith.constant 744 : index
    %c768 = arith.constant 768 : index
    %c1024 = arith.constant 1024 : index
    %c1168 = arith.constant 1168 : index
    %c1184 = arith.constant 1184 : index
    %c1696 = arith.constant 1696 : index
    %c1824 = arith.constant 1824 : index
    %c2096 = arith.constant 2096 : index
    %c2112 = arith.constant 2112 : index
    %c2520 = arith.constant 2520 : index
    %c2780 = arith.constant 2780 : index
    %c3648 = arith.constant 3648 : index
    %c3968 = arith.constant 3968 : index

    // Smooth lowpass init for channel 0 of S1 H: [0.25, 0.25, 0.25, 0.25]
    scf.for %k = %c0 to %c4 step %c1 {
      memref.store %f025, %w[%k] : memref<4096xf32>
      %bi = arith.addi %c16, %k : index
      memref.store %f0, %w[%bi] : memref<4096xf32>
    }
    // Zero S1 V bias (68..75)
    scf.for %k = %c0 to %c8 step %c1 {
      %bi = arith.addi %c68, %k : index
      memref.store %f0, %w[%bi] : memref<4096xf32>
      // Depthwise S1 V tap init = 0.5 (matches Stage-1 average in backprop)
      scf.for %t = %c0 to %c4 step %c1 {
        %o0 = arith.muli %k, %c4 : index
        %ok = arith.cmpi ult, %k, %c4 : index
        scf.if %ok {
          %ti = arith.addi %c20, %o0 : index
          %tj = arith.addi %ti, %t : index
          memref.store %f05, %w[%tj] : memref<4096xf32>
        }
      }
    }
    // Zero S2/S3/MLP/FiLM biases
    scf.for %k = %c0 to %c16 step %c1 {
      %b2 = arith.addi %c340, %k : index
      %b3 = arith.addi %c744, %k : index
      %be = arith.addi %c1024, %k : index
      %bd1 = arith.addi %c1824, %k : index
      %bd2 = arith.addi %c2096, %k : index
      memref.store %f0, %w[%b2] : memref<4096xf32>
      memref.store %f0, %w[%b3] : memref<4096xf32>
      memref.store %f0, %w[%be] : memref<4096xf32>
      memref.store %f0, %w[%bd1] : memref<4096xf32>
      memref.store %f0, %w[%bd2] : memref<4096xf32>
    }
    // Zero Enc MLP W2 bias (1168..1175)
    scf.for %k = %c0 to %c8 step %c1 {
      %bi = arith.addi %c1168, %k : index
      memref.store %f0, %w[%bi] : memref<4096xf32>
    }

    // Initialize Residual GRU: Wp (1592..1655) = 0.99 * I, bu (1312..1319) = 1.5, Wh/Uh = 0
    %c1312 = arith.constant 1312 : index
    %c1448 = arith.constant 1448 : index
    %c1456 = arith.constant 1456 : index
    %c1584 = arith.constant 1584 : index
    %c1592 = arith.constant 1592 : index
    %c1656 = arith.constant 1656 : index
    %f099  = arith.constant 0.99 : f32
    %f15   = arith.constant 1.5 : f32
    %c128_z = arith.constant 128 : index
    scf.for %z = %c0 to %c128_z step %c1 {
      %zi = arith.addi %c1456, %z : index
      memref.store %f0, %w[%zi] : memref<4096xf32>
    }
    scf.for %i = %c0 to %c8 step %c1 {
      %iu = arith.addi %c1312, %i : index
      %ir = arith.addi %c1448, %i : index
      %ih = arith.addi %c1584, %i : index
      %ibp = arith.addi %c1656, %i : index
      memref.store %f15, %w[%iu] : memref<4096xf32>
      memref.store %f05, %w[%ir] : memref<4096xf32>
      memref.store %f0,  %w[%ih] : memref<4096xf32>
      memref.store %f0,  %w[%ibp] : memref<4096xf32>
      scf.for %j = %c0 to %c8 step %c1 {
        %r8 = arith.muli %i, %c8 : index
        %ij = arith.addi %r8, %j : index
        %wp_idx = arith.addi %c1592, %ij : index
        %eq = arith.cmpi eq, %i, %j : index
        %val = arith.select %eq, %f099, %f0 : f32
        memref.store %val, %w[%wp_idx] : memref<4096xf32>
      }
    }

    // Initialize Cross-Modal FiLM (3648..3967) to small weights so initial FiLM is ~identity
    %f005 = arith.constant 0.05 : f32
    %c320 = arith.constant 320 : index
    scf.for %k = %c0 to %c320 step %c1 {
      %idx = arith.addi %c3648, %k : index
      %cur = memref.load %w[%idx] : memref<4096xf32>
      %sc  = arith.mulf %cur, %f005 : f32
      memref.store %sc, %w[%idx] : memref<4096xf32>
    }

    // Initialize Neural Entropy MLP P_psi (3968..4057):
    //   W1[8x8] at 3968..4031, b1[8] at 4032..4039, W2[2x8] at 4040..4055, b2[2] at 4056..4057
    %c4032 = arith.constant 4032 : index
    %c4056 = arith.constant 4056 : index
    %c4057 = arith.constant 4057 : index
    scf.for %k = %c0 to %c8 step %c1 {
      %bi = arith.addi %c4032, %k : index
      memref.store %f0, %w[%bi] : memref<4096xf32>
    }
    memref.store %f0,  %w[%c4056] : memref<4096xf32> // mu bias = 0
    memref.store %f05, %w[%c4057] : memref<4096xf32> // sigma bias = 0.5 -> initial scale ~1.2

    return
  }

  // ---------------------------------------------------------------------------
  // 2. Full-Frame Video Nonlinear Analysis Encoder Strip (Y, U, V -> F_V[H/8, W/8, 16])
  //    ZERO 3x3 CNNs, ZERO 8x8 blocks: 3-stage separable 1D learned projections + SiLU!
  //    Processes latent rows [ly_s .. ly_e) in parallel across CPU threads or GPU blocks.
  //    pw, ph are padded multiples of 8 (lw = pw/8, lh = ph/8).
  // ---------------------------------------------------------------------------
  func.func @aaa9_video_enc_strip(
      %y_in: memref<1073741824xi8>,
      %u_in: memref<1073741824xi8>,
      %v_in: memref<1073741824xi8>,
      %w: memref<4096xf32>,
      %fv_out: memref<1073741824xf32>,
      %pw: i64, %ph: i64, %ly_s: i64, %ly_e: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c10 = arith.constant 10 : index
    %c16 = arith.constant 16 : index
    %c20 = arith.constant 20 : index
    %c36 = arith.constant 36 : index
    %c68 = arith.constant 68 : index
    %c180 = arith.constant 180 : index
    %c340 = arith.constant 340 : index
    %c488 = arith.constant 488 : index
    %c744 = arith.constant 744 : index

    %f0 = arith.constant 0.0 : f32
    %f128 = arith.constant 128.0 : f32
    %finv128 = arith.constant 0.0078125 : f32 // 1 / 128
    %f025 = arith.constant 0.25 : f32

    %pwi = arith.index_cast %pw : i64 to index
    %phi = arith.index_cast %ph : i64 to index
    %uwi = arith.divui %pwi, %c2 : index
    %lwi = arith.divui %pwi, %c8 : index
    %lys = arith.index_cast %ly_s : i64 to index
    %lye = arith.index_cast %ly_e : i64 to index
    %pwm1 = arith.subi %pwi, %c1 : index
    %phm1 = arith.subi %phi, %c1 : index

    // Scratch per-latent-token feature buffers (stack-allocated, L1 resident!)
    %s1_buf = memref.alloca() : memref<128xf32> // 4x4 grid of 8-ch Stage-1 features (16 * 8 = 128)
    %s2_buf = memref.alloca() : memref<64xf32>  // 2x2 grid of 16-ch Stage-2 features (4 * 16 = 64)
    %h_tmp  = memref.alloca() : memref<4xf32>
    %in10   = memref.alloca() : memref<10xf32>
    %p16    = memref.alloca() : memref<16xf32>

    scf.for %ly = %lys to %lye step %c1 {
      %py0 = arith.muli %ly, %c8 : index
      %uy0 = arith.muli %ly, %c4 : index
      %lrow = arith.muli %ly, %lwi : index

      scf.for %lx = %c0 to %lwi step %c1 {
        %px0 = arith.muli %lx, %c8 : index
        %ux0 = arith.muli %lx, %c4 : index

        // --- Stage 1: Full-frame overlapping 4-tap 1D H + 1D V learned projection + SiLU ---
        // Produces 4x4 subgrid at (H/2, W/2) with 8 channels, using global boundary clamping
        scf.for %sy = %c0 to %c4 step %c1 {
          %sy2 = arith.muli %sy, %c2 : index
          %yy  = arith.addi %py0, %sy2 : index
          %y0c = arith.minui %yy, %phm1 : index
          %yy1 = arith.addi %yy, %c1 : index
          %y1c = arith.minui %yy1, %phm1 : index
          %r0  = arith.muli %y0c, %pwi : index
          %r1  = arith.muli %y1c, %pwi : index
          %s1_ry = arith.muli %sy, %c4 : index

          scf.for %sx = %c0 to %c4 step %c1 {
            %sx2 = arith.muli %sx, %c2 : index
            %xx  = arith.addi %px0, %sx2 : index
            // 4-tap overlapping horizontal neighborhood [xx-1, xx, xx+1, xx+2] across full frame!
            %is_x0 = arith.cmpi eq, %xx, %c0 : index
            %xm1_r = arith.subi %xx, %c1 : index
            %xm1   = arith.select %is_x0, %c0, %xm1_r : index
            %x0c   = arith.minui %xx, %pwm1 : index
            %xp1_r = arith.addi %xx, %c1 : index
            %xp1   = arith.minui %xp1_r, %pwm1 : index
            %xp2_r = arith.addi %xx, %c2 : index
            %xp2   = arith.minui %xp2_r, %pwm1 : index

            // Load 2 rows x 4 cols of Y and normalize to [-1, 1]
            %i00 = arith.addi %r0, %xm1 : index
            %i01 = arith.addi %r0, %x0c : index
            %i02 = arith.addi %r0, %xp1 : index
            %i03 = arith.addi %r0, %xp2 : index
            %i10 = arith.addi %r1, %xm1 : index
            %i11 = arith.addi %r1, %x0c : index
            %i12 = arith.addi %r1, %xp1 : index
            %i13 = arith.addi %r1, %xp2 : index

            %b00 = memref.load %y_in[%i00] : memref<1073741824xi8>
            %b01 = memref.load %y_in[%i01] : memref<1073741824xi8>
            %b02 = memref.load %y_in[%i02] : memref<1073741824xi8>
            %b03 = memref.load %y_in[%i03] : memref<1073741824xi8>
            %b10 = memref.load %y_in[%i10] : memref<1073741824xi8>
            %b11 = memref.load %y_in[%i11] : memref<1073741824xi8>
            %b12 = memref.load %y_in[%i12] : memref<1073741824xi8>
            %b13 = memref.load %y_in[%i13] : memref<1073741824xi8>

            %u00 = arith.extui %b00 : i8 to i32
            %u01 = arith.extui %b01 : i8 to i32
            %u02 = arith.extui %b02 : i8 to i32
            %u03 = arith.extui %b03 : i8 to i32
            %u10 = arith.extui %b10 : i8 to i32
            %u11 = arith.extui %b11 : i8 to i32
            %u12 = arith.extui %b12 : i8 to i32
            %u13 = arith.extui %b13 : i8 to i32

            %p00 = arith.mulf %finv128, %f0 : f32 // unused placeholder avoided below
            %f00_0 = arith.sitofp %u00 : i32 to f32
            %f01_0 = arith.sitofp %u01 : i32 to f32
            %f02_0 = arith.sitofp %u02 : i32 to f32
            %f03_0 = arith.sitofp %u03 : i32 to f32
            %f10_0 = arith.sitofp %u10 : i32 to f32
            %f11_0 = arith.sitofp %u11 : i32 to f32
            %f12_0 = arith.sitofp %u12 : i32 to f32
            %f13_0 = arith.sitofp %u13 : i32 to f32

            %x00 = arith.mulf %finv128, %f00_0 : f32
            %x01 = arith.mulf %finv128, %f01_0 : f32
            %x02 = arith.mulf %finv128, %f02_0 : f32
            %x03 = arith.mulf %finv128, %f03_0 : f32
            %x10 = arith.mulf %finv128, %f10_0 : f32
            %x11 = arith.mulf %finv128, %f11_0 : f32
            %x12 = arith.mulf %finv128, %f12_0 : f32
            %x13 = arith.mulf %finv128, %f13_0 : f32
            %f1_n = arith.constant 1.0 : f32
            %n00 = arith.subf %x00, %f1_n : f32
            %n01 = arith.subf %x01, %f1_n : f32
            %n02 = arith.subf %x02, %f1_n : f32
            %n03 = arith.subf %x03, %f1_n : f32
            %n10 = arith.subf %x10, %f1_n : f32
            %n11 = arith.subf %x11, %f1_n : f32
            %n12 = arith.subf %x12, %f1_n : f32
            %n13 = arith.subf %x13, %f1_n : f32

            // 1D Horizontal learned 4-tap projection (1->4) + vertical 2-row learned combine + SiLU
            scf.for %c = %c0 to %c4 step %c1 {
              %wc = arith.muli %c, %c4 : index
              %w0 = memref.load %w[%wc] : memref<4096xf32>
              %wc1 = arith.addi %wc, %c1 : index
              %w1 = memref.load %w[%wc1] : memref<4096xf32>
              %wc2 = arith.addi %wc, %c2 : index
              %w2 = memref.load %w[%wc2] : memref<4096xf32>
              %c3_idx = arith.constant 3 : index
              %wc3 = arith.addi %wc, %c3_idx : index
              %w3 = memref.load %w[%wc3] : memref<4096xf32>
              %bi = arith.addi %c16, %c : index
              %bh = memref.load %w[%bi] : memref<4096xf32>

              %a00 = arith.mulf %n00, %w0 : f32
              %a01 = arith.mulf %n01, %w1 : f32
              %a02 = arith.mulf %n02, %w2 : f32
              %a03 = arith.mulf %n03, %w3 : f32
              %s0a = arith.addf %a00, %a01 : f32
              %s0b = arith.addf %a02, %a03 : f32
              %h0  = arith.addf %s0a, %s0b : f32

              %a10 = arith.mulf %n10, %w0 : f32
              %a11 = arith.mulf %n11, %w1 : f32
              %a12 = arith.mulf %n12, %w2 : f32
              %a13 = arith.mulf %n13, %w3 : f32
              %s1a = arith.addf %a10, %a11 : f32
              %s1b = arith.addf %a12, %a13 : f32
              %h1  = arith.addf %s1a, %s1b : f32

              // Learned vertical taps from w[20 + c*4 + 0..1]
              %vw0i = arith.addi %c20, %wc : index
              %vw1i = arith.addi %vw0i, %c1 : index
              %vw0  = memref.load %w[%vw0i] : memref<4096xf32>
              %vw1  = memref.load %w[%vw1i] : memref<4096xf32>
              %vh0  = arith.mulf %h0, %vw0 : f32
              %vh1  = arith.mulf %h1, %vw1 : f32
              %vsum = arith.addf %vh0, %vh1 : f32
              %vb   = arith.addf %vsum, %bh : f32
              %act  = func.call @silu_r(%vb) : (f32) -> f32
              memref.store %act, %h_tmp[%c] : memref<4xf32>
            }

            // Stage-1 channel mix (4 -> 8) + SiLU -> s1_buf[(sy*4 + sx)*8 + o]
            %s1_pos = arith.addi %s1_ry, %sx : index
            %s1_off = arith.muli %s1_pos, %c8 : index
            scf.for %o = %c0 to %c8 step %c1 {
              %bo = arith.addi %c68, %o : index
              %b_val = memref.load %w[%bo] : memref<4096xf32>
              %o4 = arith.muli %o, %c4 : index
              %wb = arith.addi %c36, %o4 : index
              %acc = scf.for %c = %c0 to %c4 step %c1 iter_args(%s = %b_val) -> (f32) {
                %wi = arith.addi %wb, %c : index
                %wv = memref.load %w[%wi] : memref<4096xf32>
                %hv = memref.load %h_tmp[%c] : memref<4xf32>
                %pr = arith.mulf %wv, %hv : f32
                %ns = arith.addf %s, %pr : f32
                scf.yield %ns : f32
              }
              %a_out = func.call @silu_r(%acc) : (f32) -> f32
              %dst = arith.addi %s1_off, %o : index
              memref.store %a_out, %s1_buf[%dst] : memref<128xf32>
            }
          }
        }

        // --- Stage 2: Fuse Stage-1 Y (8 ch) + Native Chroma U,V (2 ch) -> 16 ch at (H/4, W/4) + SiLU ---
        scf.for %q2y = %c0 to %c2 step %c1 {
          %s2_ry = arith.muli %q2y, %c2 : index
          scf.for %q2x = %c0 to %c2 step %c1 {
            %s2_pos = arith.addi %s2_ry, %q2x : index
            %s2_off = arith.muli %s2_pos, %c16 : index
            %sy_base = arith.muli %q2y, %c2 : index
            %sx_base = arith.muli %q2x, %c2 : index

            // Average 2x2 Stage-1 features + 2x2 native U/V into 10-dim pooled input
            // hoisted in10 buffer
            scf.for %c = %c0 to %c8 step %c1 {
              %sum_c = scf.for %dy = %c0 to %c2 step %c1 iter_args(%ay = %f0) -> (f32) {
                %sy = arith.addi %sy_base, %dy : index
                %sr = arith.muli %sy, %c4 : index
                %sum_x = scf.for %dx = %c0 to %c2 step %c1 iter_args(%ax = %ay) -> (f32) {
                  %sx = arith.addi %sx_base, %dx : index
                  %sp = arith.addi %sr, %sx : index
                  %so = arith.muli %sp, %c8 : index
                  %si = arith.addi %so, %c : index
                  %sv = memref.load %s1_buf[%si] : memref<128xf32>
                  %na = arith.addf %ax, %sv : f32
                  scf.yield %na : f32
                }
                scf.yield %sum_x : f32
              }
              %avg_c = arith.mulf %sum_c, %f025 : f32
              memref.store %avg_c, %in10[%c] : memref<10xf32>
            }
            // Native U & V channels (2x2 average at uy0+sy_base, ux0+sx_base)
            %su_sum, %sv_sum = scf.for %dy = %c0 to %c2 step %c1 iter_args(%au = %f0, %av = %f0) -> (f32, f32) {
              %uy = arith.addi %uy0, %sy_base : index
              %uy1 = arith.addi %uy, %dy : index
              %ur = arith.muli %uy1, %uwi : index
              %xu, %xv = scf.for %dx = %c0 to %c2 step %c1 iter_args(%bu = %au, %bv = %av) -> (f32, f32) {
                %ux = arith.addi %ux0, %sx_base : index
                %ux1 = arith.addi %ux, %dx : index
                %ui = arith.addi %ur, %ux1 : index
                %ub = memref.load %u_in[%ui] : memref<1073741824xi8>
                %vb = memref.load %v_in[%ui] : memref<1073741824xi8>
                %uu = arith.extui %ub : i8 to i32
                %vv = arith.extui %vb : i8 to i32
                %uf = arith.sitofp %uu : i32 to f32
                %vf = arith.sitofp %vv : i32 to f32
                %un = arith.mulf %uf, %finv128 : f32
                %vn = arith.mulf %vf, %finv128 : f32
                %f1c = arith.constant 1.0 : f32
                %uc = arith.subf %un, %f1c : f32
                %vc = arith.subf %vn, %f1c : f32
                %nu = arith.addf %bu, %uc : f32
                %nv = arith.addf %bv, %vc : f32
                scf.yield %nu, %nv : f32, f32
              }
              scf.yield %xu, %xv : f32, f32
            }
            %u_avg = arith.mulf %su_sum, %f025 : f32
            %v_avg = arith.mulf %sv_sum, %f025 : f32
            %c9 = arith.constant 9 : index
            memref.store %u_avg, %in10[%c8] : memref<10xf32>
            memref.store %v_avg, %in10[%c9] : memref<10xf32>

            // Linear (10 -> 16) + bias + SiLU
            scf.for %o = %c0 to %c16 step %c1 {
              %bo = arith.addi %c340, %o : index
              %bv = memref.load %w[%bo] : memref<4096xf32>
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
              %ao = func.call @silu_r(%acc) : (f32) -> f32
              %dst = arith.addi %s2_off, %o : index
              memref.store %ao, %s2_buf[%dst] : memref<64xf32>
            }
          }
        }

        // --- Stage 3: Stride-2 projection (2x2 of 16ch -> 16ch) + bias + SiLU -> fv_out ---
        %lpos = arith.addi %lrow, %lx : index
        %loff = arith.muli %lpos, %c16 : index
        // hoisted p16 buffer
        scf.for %c = %c0 to %c16 step %c1 {
          %s0 = memref.load %s2_buf[%c] : memref<64xf32>
          %i1 = arith.addi %c, %c16 : index
          %s1 = memref.load %s2_buf[%i1] : memref<64xf32>
          %c32 = arith.constant 32 : index
          %i2 = arith.addi %c, %c32 : index
          %s2 = memref.load %s2_buf[%i2] : memref<64xf32>
          %c48 = arith.constant 48 : index
          %i3 = arith.addi %c, %c48 : index
          %s3 = memref.load %s2_buf[%i3] : memref<64xf32>
          %sa = arith.addf %s0, %s1 : f32
          %sb = arith.addf %s2, %s3 : f32
          %sc = arith.addf %sa, %sb : f32
          %avg = arith.mulf %sc, %f025 : f32
          memref.store %avg, %p16[%c] : memref<16xf32>
        }
        scf.for %o = %c0 to %c16 step %c1 {
          %bo = arith.addi %c744, %o : index
          %bv = memref.load %w[%bo] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c488, %o16 : index
          %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %p16[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @silu_r(%acc) : (f32) -> f32
          %dst = arith.addi %loff, %o : index
          memref.store %ao, %fv_out[%dst] : memref<1073741824xf32>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 3. Full-Frame Audio 1D Nonlinear Analysis Encoder (PCM -> F_A[N/8, 16])
  //    Native 44.1 / 48 kHz mono or stereo — ZERO resampling, ZERO small-chunk splitting!
  // ---------------------------------------------------------------------------
  func.func @aaa9_audio_enc(
      %pcm_in: memref<1073741824xi16>,
      %w: memref<4096xf32>,
      %fa_out: memref<1073741824xf32>,
      %n_frames: i64, %ch: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c2880 = arith.constant 2880 : index
    %c2912 = arith.constant 2912 : index
    %c2920 = arith.constant 2920 : index
    %c3048 = arith.constant 3048 : index
    %f0 = arith.constant 0.0 : f32
    %f025 = arith.constant 0.25 : f32
    %finv32k = arith.constant 3.0517578125e-05 : f32 // 1 / 32768

    %nf = arith.index_cast %n_frames : i64 to index
    %chi = arith.index_cast %ch : i64 to index
    %is_st = arith.cmpi uge, %chi, %c2 : index
    %n_tok = arith.divui %nf, %c8 : index
    %nfm1 = arith.subi %nf, %c1 : index

    %s1 = memref.alloca() : memref<32xf32> // 4 x 8
    %p8 = memref.alloca() : memref<8xf32>

    scf.for %t = %c0 to %n_tok step %c1 {
      %t8 = arith.muli %t, %c8 : index
      // Stage 1: 4 sub-windows of 2 samples -> 8 ch + SiLU
      scf.for %k = %c0 to %c4 step %c1 {
        %k2 = arith.muli %k, %c2 : index
        %i0_r = arith.addi %t8, %k2 : index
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

        %k8 = arith.muli %k, %c8 : index
        scf.for %o = %c0 to %c8 step %c1 {
          %o4 = arith.muli %o, %c4 : index
          %wb = arith.addi %c2880, %o4 : index
          %w0 = memref.load %w[%wb] : memref<4096xf32>
          %wb1 = arith.addi %wb, %c1 : index
          %w1 = memref.load %w[%wb1] : memref<4096xf32>
          %wb2 = arith.addi %wb, %c2 : index
          %w2 = memref.load %w[%wb2] : memref<4096xf32>
          %c3i = arith.constant 3 : index
          %wb3 = arith.addi %wb, %c3i : index
          %w3 = memref.load %w[%wb3] : memref<4096xf32>
          %bi = arith.addi %c2912, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %p0 = arith.mulf %x0, %w0 : f32
          %p1 = arith.mulf %x1, %w1 : f32
          %p2 = arith.mulf %x2, %w2 : f32
          %p3 = arith.mulf %x3, %w3 : f32
          %sa = arith.addf %p0, %p1 : f32
          %sb = arith.addf %p2, %p3 : f32
          %sc = arith.addf %sa, %sb : f32
          %sd = arith.addf %sc, %bv : f32
          %ao = func.call @silu_r(%sd) : (f32) -> f32
          %dst = arith.addi %k8, %o : index
          memref.store %ao, %s1[%dst] : memref<32xf32>
        }
      }
      // Pool 4 x 8 -> 8, then project (8 -> 16) + bias + SiLU -> fa_out[t*16..t*16+15]
      scf.for %c = %c0 to %c8 step %c1 {
        %v0 = memref.load %s1[%c] : memref<32xf32>
        %i1 = arith.addi %c, %c8 : index
        %v1 = memref.load %s1[%i1] : memref<32xf32>
        %i2 = arith.addi %c, %c16 : index
        %v2 = memref.load %s1[%i2] : memref<32xf32>
        %c24 = arith.constant 24 : index
        %i3 = arith.addi %c, %c24 : index
        %v3 = memref.load %s1[%i3] : memref<32xf32>
        %sa = arith.addf %v0, %v1 : f32
        %sb = arith.addf %v2, %v3 : f32
        %sc = arith.addf %sa, %sb : f32
        %av = arith.mulf %sc, %f025 : f32
        memref.store %av, %p8[%c] : memref<8xf32>
      }
      %toff = arith.muli %t, %c16 : index
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c3048, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o8 = arith.muli %o, %c8 : index
        %wb = arith.addi %c2920, %o8 : index
        %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %p8[%c] : memref<8xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @silu_r(%acc) : (f32) -> f32
        %dst = arith.addi %toff, %o : index
        memref.store %ao, %fa_out[%dst] : memref<1073741824xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 4. Global Mean-Pool Feature Summary (N tokens x 16ch -> 8-dim summary g[8])
  // ---------------------------------------------------------------------------
  func.func @aaa9_pool_summary(
      %feat: memref<1073741824xf32>, %n_tokens: i64, %g_out: memref<8xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %nt = arith.index_cast %n_tokens : i64 to index
    %c0_i64 = arith.constant 0 : i64
    %has = arith.cmpi sgt, %n_tokens, %c0_i64 : i64
    scf.for %c = %c0 to %c8 step %c1 {
      memref.store %f0, %g_out[%c] : memref<8xf32>
    }
    scf.if %has {
      %nf = arith.sitofp %n_tokens : i64 to f32
      %inv = arith.divf %f1, %nf : f32
      scf.for %c = %c0 to %c8 step %c1 {
        %sum = scf.for %t = %c0 to %nt step %c1 iter_args(%acc = %f0) -> (f32) {
          %to = arith.muli %t, %c16 : index
          %i0 = arith.addi %to, %c : index
          %i1 = arith.addi %i0, %c8 : index
          %v0 = memref.load %feat[%i0] : memref<1073741824xf32>
          %v1 = memref.load %feat[%i1] : memref<1073741824xf32>
          %vs = arith.addf %v0, %v1 : f32
          %na = arith.addf %acc, %vs : f32
          scf.yield %na : f32
        }
        %m = arith.mulf %sum, %inv : f32
        %a = func.call @tanh_r(%m) : (f32) -> f32
        memref.store %a, %g_out[%c] : memref<8xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 5. Shared Nonlinear Joint A/V Bottleneck + Cross-Modal FiLM + Recurrent GRU Cell
  //    Shared across BOTH video tokens AND audio tokens!
  //    - dir = 0: Video tokens conditioned by audio summary g_cross[8] (FiLM at 3648)
  //    - dir = 1: Audio tokens conditioned by video summary g_cross[8] (FiLM at 3808)
  //    - Quantizes latent residual q_t = round((z_t - z_pred) / qstep) -> q_out[i16]
  //    - Updates exact decoder-matched recurrent GRU hidden state h_prev -> h_out!
  // ---------------------------------------------------------------------------
  func.func @aaa9_joint_bottleneck_gru_enc(
      %feat: memref<1073741824xf32>,
      %g_cross: memref<8xf32>,
      %h_prev: memref<1073741824xf32>,
      %h_next: memref<1073741824xf32>,
      %z_pred_out: memref<1073741824xf32>,
      %q_out: memref<1073741824xi16>,
      %w: memref<4096xf32>,
      %t_s: i64, %t_e: i64, %qstep: f32, %is_key: i64, %dir: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %c768 = arith.constant 768 : index
    %c1024 = arith.constant 1024 : index
    %c1040 = arith.constant 1040 : index
    %c1168 = arith.constant 1168 : index
    %c1184 = arith.constant 1184 : index
    %c1248 = arith.constant 1248 : index
    %c1312 = arith.constant 1312 : index
    %c1320 = arith.constant 1320 : index
    %c1384 = arith.constant 1384 : index
    %c1448 = arith.constant 1448 : index
    %c1456 = arith.constant 1456 : index
    %c1520 = arith.constant 1520 : index
    %c1584 = arith.constant 1584 : index
    %c1592 = arith.constant 1592 : index
    %c1656 = arith.constant 1656 : index
    %c3648 = arith.constant 3648 : index
    %c3808 = arith.constant 3808 : index
    %c0_64 = arith.constant 0 : i64

    %f0 = arith.constant 0.0 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %fminq = arith.constant -1024.0 : f32
    %fmaxq = arith.constant 1024.0 : f32
    %fmin_s = arith.constant 1.0e-04 : f32
    %qs = arith.maximumf %qstep, %fmin_s : f32
    %inv_qs = arith.divf %f1, %qs : f32

    %ts = arith.index_cast %t_s : i64 to index
    %te = arith.index_cast %t_e : i64 to index
    %key_b = arith.cmpi ne, %is_key, %c0_64 : i64
    %dir_b = arith.cmpi ne, %dir, %c0_64 : i64
    %film_base = arith.select %dir_b, %c3808, %c3648 : index

    // Precompute 16-dim FiLM scale gamma[16] & shift beta[16] from g_cross[8]
    %gam = memref.alloca() : memref<16xf32>
    %bet = memref.alloca() : memref<16xf32>
    %c80 = arith.constant 80 : index
    %film_b_off = arith.addi %film_base, %c80 : index
    scf.for %c = %c0 to %c16 step %c1 {
      %c_mod = arith.remui %c, %c8 : index
      %r8 = arith.muli %c_mod, %c8 : index
      %wg_b = arith.addi %film_base, %r8 : index
      %wb_b = arith.addi %film_b_off, %r8 : index
      %bg_i = arith.addi %film_base, %c64 : index
      %bg_c = arith.addi %bg_i, %c : index
      %bb_i = arith.addi %film_b_off, %c64 : index
      %bb_c = arith.addi %bb_i, %c : index
      %g0 = memref.load %w[%bg_c] : memref<4096xf32>
      %b0 = memref.load %w[%bb_c] : memref<4096xf32>
      %sg, %sb = scf.for %j = %c0 to %c8 step %c1 iter_args(%ag = %g0, %ab = %b0) -> (f32, f32) {
        %gv = memref.load %g_cross[%j] : memref<8xf32>
        %ig = arith.addi %wg_b, %j : index
        %ib = arith.addi %wb_b, %j : index
        %wg = memref.load %w[%ig] : memref<4096xf32>
        %wb = memref.load %w[%ib] : memref<4096xf32>
        %pg = arith.mulf %wg, %gv : f32
        %pb = arith.mulf %wb, %gv : f32
        %ng = arith.addf %ag, %pg : f32
        %nb = arith.addf %ab, %pb : f32
        scf.yield %ng, %nb : f32, f32
      }
      %tg = func.call @tanh_r(%sg) : (f32) -> f32
      %gm = arith.addf %f1, %tg : f32
      memref.store %gm, %gam[%c] : memref<16xf32>
      memref.store %sb, %bet[%c] : memref<16xf32>
    }

    %fm  = memref.alloca() : memref<16xf32>
    %m1  = memref.alloca() : memref<16xf32>
    %zh  = memref.alloca() : memref<8xf32>
    %hp  = memref.alloca() : memref<8xf32>
    %rg  = memref.alloca() : memref<8xf32>

    scf.for %t = %ts to %te step %c1 {
      %f_off = arith.muli %t, %c16 : index
      %z_off = arith.muli %t, %c8  : index

      // 1. Cross-Modal FiLM modulation
      scf.for %c = %c0 to %c16 step %c1 {
        %fi = arith.addi %f_off, %c : index
        %fv = memref.load %feat[%fi] : memref<1073741824xf32>
        %gm = memref.load %gam[%c] : memref<16xf32>
        %bt = memref.load %bet[%c] : memref<16xf32>
        %sc = arith.mulf %fv, %gm : f32
        %mo = arith.addf %sc, %bt : f32
        memref.store %mo, %fm[%c] : memref<16xf32>
      }

      // 2. Shared Residual SiLU MLP Layer 1 (16 -> 16)
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c1024, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c768, %o16 : index
        %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %fm[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @silu_r(%acc) : (f32) -> f32
        %sk = memref.load %fm[%o] : memref<16xf32>
        %rs = arith.addf %ao, %sk : f32
        memref.store %rs, %m1[%o] : memref<16xf32>
      }

      // 3. Load recurrent hidden state h_{t-1} (0 on keyframe)
      scf.for %c = %c0 to %c8 step %c1 {
        %hv = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %hi = arith.addi %z_off, %c : index
          %v = memref.load %h_prev[%hi] : memref<1073741824xf32>
          scf.yield %v : f32
        }
        memref.store %hv, %hp[%c] : memref<8xf32>
      }

      // 4. Shared MLP Layer 2 (16 -> 8) + GRU Temporal Prediction + Quantization
      scf.for %o = %c0 to %c8 step %c1 {
        %bi = arith.addi %c1168, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c1040, %o16 : index
        %zt = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %m1[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }

        // Temporal prediction z_pred = Wp * h_{t-1} + bp (0 on keyframe)
        %zpred = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %bpi = arith.addi %c1656, %o : index
          %bpv = memref.load %w[%bpi] : memref<4096xf32>
          %o8 = arith.muli %o, %c8 : index
          %wpb = arith.addi %c1592, %o8 : index
          %zp = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bpv) -> (f32) {
            %wi = arith.addi %wpb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %hv = memref.load %hp[%c] : memref<8xf32>
            %pr = arith.mulf %wv, %hv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          scf.yield %zp : f32
        }

        %zi = arith.addi %z_off, %o : index
        memref.store %zpred, %z_pred_out[%zi] : memref<1073741824xf32>

        // Residual quantization
        %res = arith.subf %zt, %zpred : f32
        %sc  = arith.mulf %res, %inv_qs : f32
        %c1f = arith.maximumf %sc, %fminq : f32
        %c2f = arith.minimumf %c1f, %fmaxq : f32
        %neg = arith.cmpf olt, %c2f, %f0 : f32
        %rb  = arith.select %neg, %fn05, %f05 : f32
        %rn  = arith.addf %c2f, %rb : f32
        %qi32 = arith.fptosi %rn : f32 to i32
        %qi16 = arith.trunci %qi32 : i32 to i16
        memref.store %qi16, %q_out[%zi] : memref<1073741824xi16>

        // Exact decoder-matched reconstructed latent z_hat = z_pred + q * qstep
        %qf = arith.sitofp %qi32 : i32 to f32
        %dq = arith.mulf %qf, %qs : f32
        %zhat = arith.addf %zpred, %dq : f32
        memref.store %zhat, %zh[%o] : memref<8xf32>
      }

      // 5. Real GRU Recurrent State Update: r_t, u_t, h_tilde -> h_next
      scf.for %o = %c0 to %c8 step %c1 {
        %o8 = arith.muli %o, %c8 : index
        %wrb = arith.addi %c1320, %o8 : index
        %urb = arith.addi %c1384, %o8 : index
        %bri = arith.addi %c1448, %o : index
        %brv = memref.load %w[%bri] : memref<4096xf32>
        %r_acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %brv) -> (f32) {
          %wi = arith.addi %wrb, %c : index
          %ui = arith.addi %urb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %uv = memref.load %w[%ui] : memref<4096xf32>
          %zv = memref.load %zh[%c] : memref<8xf32>
          %hv = memref.load %hp[%c] : memref<8xf32>
          %p1 = arith.mulf %wv, %zv : f32
          %p2 = arith.mulf %uv, %hv : f32
          %ps = arith.addf %p1, %p2 : f32
          %ns = arith.addf %s, %ps : f32
          scf.yield %ns : f32
        }
        %rv = func.call @sigmoid_r(%r_acc) : (f32) -> f32
        %hv0 = memref.load %hp[%o] : memref<8xf32>
        %rh = arith.mulf %rv, %hv0 : f32
        memref.store %rh, %rg[%o] : memref<8xf32>
      }

      scf.for %o = %c0 to %c8 step %c1 {
        %o8 = arith.muli %o, %c8 : index
        %wub = arith.addi %c1184, %o8 : index
        %uub = arith.addi %c1248, %o8 : index
        %bui = arith.addi %c1312, %o : index
        %buv = memref.load %w[%bui] : memref<4096xf32>

        %whb = arith.addi %c1456, %o8 : index
        %uhb = arith.addi %c1520, %o8 : index
        %bhi = arith.addi %c1584, %o : index
        %bhv = memref.load %w[%bhi] : memref<4096xf32>

        %u_acc, %h_acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%su = %buv, %sh = %bhv) -> (f32, f32) {
          %wui = arith.addi %wub, %c : index
          %uui = arith.addi %uub, %c : index
          %whi = arith.addi %whb, %c : index
          %uhi = arith.addi %uhb, %c : index
          %wuv = memref.load %w[%wui] : memref<4096xf32>
          %uuv = memref.load %w[%uui] : memref<4096xf32>
          %whv = memref.load %w[%whi] : memref<4096xf32>
          %uhv = memref.load %w[%uhi] : memref<4096xf32>
          %zv  = memref.load %zh[%c] : memref<8xf32>
          %hv  = memref.load %hp[%c] : memref<8xf32>
          %rhv = memref.load %rg[%c] : memref<8xf32>
          %pu1 = arith.mulf %wuv, %zv : f32
          %pu2 = arith.mulf %uuv, %hv : f32
          %su1 = arith.addf %su, %pu1 : f32
          %sun = arith.addf %su1, %pu2 : f32
          %ph1 = arith.mulf %whv, %zv : f32
          %ph2 = arith.mulf %uhv, %rhv : f32
          %sh1 = arith.addf %sh, %ph1 : f32
          %shn = arith.addf %sh1, %ph2 : f32
          scf.yield %sun, %shn : f32, f32
        }
        %ut = func.call @sigmoid_r(%u_acc) : (f32) -> f32
        %ht_nl = func.call @tanh_r(%h_acc) : (f32) -> f32
        %f01_g = arith.constant 0.1 : f32
        %ht_d = arith.mulf %ht_nl, %f01_g : f32
        %zh0 = memref.load %zh[%o] : memref<8xf32>
        %ht  = arith.addf %zh0, %ht_d : f32
        %omu = arith.subf %f1, %ut : f32
        %hp0 = memref.load %hp[%o] : memref<8xf32>
        %t1 = arith.mulf %omu, %hp0 : f32
        %t2 = arith.mulf %ut, %ht : f32
        %hn_p = arith.addf %t1, %t2 : f32
        %hn = arith.select %key_b, %zh0, %hn_p : f32
        %zi = arith.addi %z_off, %o : index
        memref.store %hn, %h_next[%zi] : memref<1073741824xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 6. Learned Neural Entropy Model P_psi (8 -> 8 -> SiLU -> 2 MLP)
  //    Predicts Laplacian mean mu and scale sigma in [0.25, 64.0] from 8-dim causal context!
  //    ZERO hand-coded probability lookup tables!
  // ---------------------------------------------------------------------------
  func.func @aaa9_entropy_mlp_eval(
      %ctx8: memref<8xf32>,
      %w: memref<4096xf32>,
      %out_mu_sig: memref<2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c3968 = arith.constant 3968 : index
    %c4032 = arith.constant 4032 : index
    %c4040 = arith.constant 4040 : index
    %c4056 = arith.constant 4056 : index
    %c4057 = arith.constant 4057 : index
    %f1 = arith.constant 1.0 : f32
    %f025 = arith.constant 0.25 : f32
    %f64 = arith.constant 64.0 : f32

    %hid = memref.alloca() : memref<8xf32>
    scf.for %o = %c0 to %c8 step %c1 {
      %bi = arith.addi %c4032, %o : index
      %bv = memref.load %w[%bi] : memref<4096xf32>
      %o8 = arith.muli %o, %c8 : index
      %wb = arith.addi %c3968, %o8 : index
      %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
        %wi = arith.addi %wb, %c : index
        %wv = memref.load %w[%wi] : memref<4096xf32>
        %iv = memref.load %ctx8[%c] : memref<8xf32>
        %pr = arith.mulf %wv, %iv : f32
        %ns = arith.addf %s, %pr : f32
        scf.yield %ns : f32
      }
      %ao = func.call @silu_r(%acc) : (f32) -> f32
      memref.store %ao, %hid[%o] : memref<8xf32>
    }

    %bmu = memref.load %w[%c4056] : memref<4096xf32>
    %bsg = memref.load %w[%c4057] : memref<4096xf32>
    %c4048 = arith.constant 4048 : index
    %mu, %sr = scf.for %c = %c0 to %c8 step %c1 iter_args(%sm = %bmu, %ss = %bsg) -> (f32, f32) {
      %hv = memref.load %hid[%c] : memref<8xf32>
      %im = arith.addi %c4040, %c : index
      %is = arith.addi %c4048, %c : index
      %wm = memref.load %w[%im] : memref<4096xf32>
      %ws = memref.load %w[%is] : memref<4096xf32>
      %pm = arith.mulf %wm, %hv : f32
      %ps = arith.mulf %ws, %hv : f32
      %nm = arith.addf %sm, %pm : f32
      %ns = arith.addf %ss, %ps : f32
      scf.yield %nm, %ns : f32, f32
    }
    %f0_e  = arith.constant 0.0 : f32
    %f0004 = arith.constant 0.004 : f32
    %f008  = arith.constant 0.08 : f32
    %sr_p  = arith.maximumf %sr, %f0_e : f32
    %sr_a  = math.absf %sr : f32
    %sr_d  = arith.addf %f1, %sr_a : f32
    %sr_d2 = arith.mulf %sr_d, %sr_d : f32
    %sr_tl = arith.divf %f008, %sr_d2 : f32
    %sp    = arith.addf %sr_p, %sr_tl : f32
    %sg0   = arith.addf %f0004, %sp : f32
    %sg1   = arith.maximumf %sg0, %f0004 : f32
    %sig   = arith.minimumf %sg1, %f64 : f32

    memref.store %mu,  %out_mu_sig[%c0] : memref<2xf32>
    memref.store %sig, %out_mu_sig[%c1] : memref<2xf32>
    return
  }

  // ---------------------------------------------------------------------------
  // 7. Shared Decoder GRU State Reconstruction + Residual SiLU MLP (q_in -> F_hat[16])
  //    Runs identically for both video and audio latent tokens!
  // ---------------------------------------------------------------------------
  func.func @aaa9_joint_dec_gru_mlp(
      %q_in: memref<1073741824xi16>,
      %h_prev: memref<1073741824xf32>,
      %h_next: memref<1073741824xf32>,
      %feat_out: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %t_s: i64, %t_e: i64, %qstep: f32, %is_key: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c1184 = arith.constant 1184 : index
    %c1248 = arith.constant 1248 : index
    %c1312 = arith.constant 1312 : index
    %c1320 = arith.constant 1320 : index
    %c1384 = arith.constant 1384 : index
    %c1448 = arith.constant 1448 : index
    %c1456 = arith.constant 1456 : index
    %c1520 = arith.constant 1520 : index
    %c1584 = arith.constant 1584 : index
    %c1592 = arith.constant 1592 : index
    %c1656 = arith.constant 1656 : index
    %c1696 = arith.constant 1696 : index
    %c1824 = arith.constant 1824 : index
    %c1840 = arith.constant 1840 : index
    %c2096 = arith.constant 2096 : index
    %c0_64 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %fmin_s = arith.constant 1.0e-04 : f32
    %qs = arith.maximumf %qstep, %fmin_s : f32

    %ts = arith.index_cast %t_s : i64 to index
    %te = arith.index_cast %t_e : i64 to index
    %key_b = arith.cmpi ne, %is_key, %c0_64 : i64

    %hp = memref.alloca() : memref<8xf32>
    %zh = memref.alloca() : memref<8xf32>
    %rg = memref.alloca() : memref<8xf32>
    %d0 = memref.alloca() : memref<16xf32>

    scf.for %t = %ts to %te step %c1 {
      %z_off = arith.muli %t, %c8  : index
      %f_off = arith.muli %t, %c16 : index

      scf.for %c = %c0 to %c8 step %c1 {
        %hv = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %hi = arith.addi %z_off, %c : index
          %v = memref.load %h_prev[%hi] : memref<1073741824xf32>
          scf.yield %v : f32
        }
        memref.store %hv, %hp[%c] : memref<8xf32>
      }

      // Reconstruct z_hat = z_pred + q * qstep
      scf.for %o = %c0 to %c8 step %c1 {
        %zpred = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %bpi = arith.addi %c1656, %o : index
          %bpv = memref.load %w[%bpi] : memref<4096xf32>
          %o8 = arith.muli %o, %c8 : index
          %wpb = arith.addi %c1592, %o8 : index
          %zp = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bpv) -> (f32) {
            %wi = arith.addi %wpb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %hv = memref.load %hp[%c] : memref<8xf32>
            %pr = arith.mulf %wv, %hv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          scf.yield %zp : f32
        }
        %zi = arith.addi %z_off, %o : index
        %q16 = memref.load %q_in[%zi] : memref<1073741824xi16>
        %q32 = arith.extsi %q16 : i16 to i32
        %qf  = arith.sitofp %q32 : i32 to f32
        %dq  = arith.mulf %qf, %qs : f32
        %zhat = arith.addf %zpred, %dq : f32
        memref.store %zhat, %zh[%o] : memref<8xf32>
      }

      // Exact matching GRU update -> h_next
      scf.for %o = %c0 to %c8 step %c1 {
        %o8 = arith.muli %o, %c8 : index
        %wrb = arith.addi %c1320, %o8 : index
        %urb = arith.addi %c1384, %o8 : index
        %bri = arith.addi %c1448, %o : index
        %brv = memref.load %w[%bri] : memref<4096xf32>
        %r_acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %brv) -> (f32) {
          %wi = arith.addi %wrb, %c : index
          %ui = arith.addi %urb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %uv = memref.load %w[%ui] : memref<4096xf32>
          %zv = memref.load %zh[%c] : memref<8xf32>
          %hv = memref.load %hp[%c] : memref<8xf32>
          %p1 = arith.mulf %wv, %zv : f32
          %p2 = arith.mulf %uv, %hv : f32
          %ps = arith.addf %p1, %p2 : f32
          %ns = arith.addf %s, %ps : f32
          scf.yield %ns : f32
        }
        %rv = func.call @sigmoid_r(%r_acc) : (f32) -> f32
        %hv0 = memref.load %hp[%o] : memref<8xf32>
        %rh = arith.mulf %rv, %hv0 : f32
        memref.store %rh, %rg[%o] : memref<8xf32>
      }
      scf.for %o = %c0 to %c8 step %c1 {
        %o8 = arith.muli %o, %c8 : index
        %wub = arith.addi %c1184, %o8 : index
        %uub = arith.addi %c1248, %o8 : index
        %bui = arith.addi %c1312, %o : index
        %buv = memref.load %w[%bui] : memref<4096xf32>
        %whb = arith.addi %c1456, %o8 : index
        %uhb = arith.addi %c1520, %o8 : index
        %bhi = arith.addi %c1584, %o : index
        %bhv = memref.load %w[%bhi] : memref<4096xf32>
        %u_acc, %h_acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%su = %buv, %sh = %bhv) -> (f32, f32) {
          %wui = arith.addi %wub, %c : index
          %uui = arith.addi %uub, %c : index
          %whi = arith.addi %whb, %c : index
          %uhi = arith.addi %uhb, %c : index
          %wuv = memref.load %w[%wui] : memref<4096xf32>
          %uuv = memref.load %w[%uui] : memref<4096xf32>
          %whv = memref.load %w[%whi] : memref<4096xf32>
          %uhv = memref.load %w[%uhi] : memref<4096xf32>
          %zv  = memref.load %zh[%c] : memref<8xf32>
          %hv  = memref.load %hp[%c] : memref<8xf32>
          %rhv = memref.load %rg[%c] : memref<8xf32>
          %pu1 = arith.mulf %wuv, %zv : f32
          %pu2 = arith.mulf %uuv, %hv : f32
          %su1 = arith.addf %su, %pu1 : f32
          %sun = arith.addf %su1, %pu2 : f32
          %ph1 = arith.mulf %whv, %zv : f32
          %ph2 = arith.mulf %uhv, %rhv : f32
          %sh1 = arith.addf %sh, %ph1 : f32
          %shn = arith.addf %sh1, %ph2 : f32
          scf.yield %sun, %shn : f32, f32
        }
        %ut = func.call @sigmoid_r(%u_acc) : (f32) -> f32
        %ht_nl = func.call @tanh_r(%h_acc) : (f32) -> f32
        %f01_g = arith.constant 0.1 : f32
        %ht_d = arith.mulf %ht_nl, %f01_g : f32
        %zh0 = memref.load %zh[%o] : memref<8xf32>
        %ht  = arith.addf %zh0, %ht_d : f32
        %omu = arith.subf %f1, %ut : f32
        %hp0 = memref.load %hp[%o] : memref<8xf32>
        %t1 = arith.mulf %omu, %hp0 : f32
        %t2 = arith.mulf %ut, %ht : f32
        %hn_p = arith.addf %t1, %t2 : f32
        %hn = arith.select %key_b, %zh0, %hn_p : f32
        %zi = arith.addi %z_off, %o : index
        memref.store %hn, %h_next[%zi] : memref<1073741824xf32>
      }

      // Shared Decoder Residual SiLU MLP (8 -> 16 -> 16)
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c1824, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o8 = arith.muli %o, %c8 : index
        %wb = arith.addi %c1696, %o8 : index
        %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %zv = memref.load %zh[%c] : memref<8xf32>
          %pr = arith.mulf %wv, %zv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @silu_r(%acc) : (f32) -> f32
        memref.store %ao, %d0[%o] : memref<16xf32>
      }
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c2096, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c1840, %o16 : index
        %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %d0[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @silu_r(%acc) : (f32) -> f32
        %sk = memref.load %d0[%o] : memref<16xf32>
        %rs = arith.addf %ao, %sk : f32
        %dst = arith.addi %f_off, %o : index
        memref.store %rs, %feat_out[%dst] : memref<1073741824xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 8. Full-Frame Video Nonlinear Synthesis Decoder Strip (F_V_hat -> Y, U, V)
  //    Continuous bilinear-interpolated multi-scale neural synthesis (ZERO block edges!)
  // ---------------------------------------------------------------------------
  func.func @aaa9_video_dec_strip(
      %fv_in: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %y_out: memref<1073741824xi8>,
      %u_out: memref<1073741824xi8>,
      %v_out: memref<1073741824xi8>,
      %pw: i64, %ph: i64, %ly_s: i64, %ly_e: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c10 = arith.constant 10 : index
    %c16 = arith.constant 16 : index
    %c2240 = arith.constant 2240 : index // Dec S3 mix W[16x16]
    %c2496 = arith.constant 2496 : index // Dec S3 b[16]
    %c2584 = arith.constant 2584 : index // Dec S2 mix W[10x16]
    %c2744 = arith.constant 2744 : index // Dec S2 b[10]
    %c2780 = arith.constant 2780 : index // Dec S1 W[4x8]
    %c2812 = arith.constant 2812 : index // Dec S1 b[4]
    %c2816 = arith.constant 2816 : index // Dec S1 out W[4]
    %c2820 = arith.constant 2820 : index // Dec S1 out b[1]

    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f128 = arith.constant 128.0 : f32
    %f255 = arith.constant 255.0 : f32
    %f05  = arith.constant 0.5 : f32
    %f0125 = arith.constant 0.125 : f32
    %f025  = arith.constant 0.25 : f32

    %pwi = arith.index_cast %pw : i64 to index
    %phi = arith.index_cast %ph : i64 to index
    %uwi = arith.divui %pwi, %c2 : index
    %lwi = arith.divui %pwi, %c8 : index
    %lhi = arith.divui %phi, %c8 : index
    %lwm1 = arith.subi %lwi, %c1 : index
    %lhm1 = arith.subi %lhi, %c1 : index
    %lys = arith.index_cast %ly_s : i64 to index
    %lye = arith.index_cast %ly_e : i64 to index

    %f_interp = memref.alloca() : memref<16xf32>
    %s3_ch    = memref.alloca() : memref<16xf32>
    %s2_ch    = memref.alloca() : memref<10xf32>
    %s1_ch    = memref.alloca() : memref<4xf32>

    %f0375 = arith.constant 0.375 : f32
    %c3_d  = arith.constant 3 : index

    scf.for %ly = %lys to %lye step %c1 {
      %is_ly0 = arith.cmpi eq, %ly, %c0 : index
      %lym1_r = arith.subi %ly, %c1 : index
      %ly_p   = arith.select %is_ly0, %c0, %lym1_r : index
      %ly1    = arith.addi %ly, %c1 : index
      %ly_n   = arith.minui %ly1, %lhm1 : index
      %r_c    = arith.muli %ly, %lwi : index
      %r_p    = arith.muli %ly_p, %lwi : index
      %r_n    = arith.muli %ly_n, %lwi : index
      %py0    = arith.muli %ly, %c8 : index
      %uy0    = arith.muli %ly, %c4 : index

      scf.for %lx = %c0 to %lwi step %c1 {
        %is_lx0 = arith.cmpi eq, %lx, %c0 : index
        %lxm1_r = arith.subi %lx, %c1 : index
        %lx_p   = arith.select %is_lx0, %c0, %lxm1_r : index
        %lx1    = arith.addi %lx, %c1 : index
        %lx_n   = arith.minui %lx1, %lwm1 : index

        %px0 = arith.muli %lx, %c8 : index
        %ux0 = arith.muli %lx, %c4 : index

        // Zero-phase-shift centered bilinear neural synthesis over 4x4 sub-cells (ZERO shift, ZERO blocks!)
        scf.for %sy = %c0 to %c4 step %c1 {
          %use_py = arith.cmpi ult, %sy, %c2 : index
          %r_nb   = arith.select %use_py, %r_p, %r_n : index
          %sy_e0  = arith.cmpi eq, %sy, %c0 : index
          %sy_e3  = arith.cmpi eq, %sy, %c3_d : index
          %sy_out = arith.ori %sy_e0, %sy_e3 : i1
          %wy     = arith.select %sy_out, %f0375, %f0125 : f32
          %omy    = arith.subf %f1, %wy : f32
          %uy     = arith.addi %uy0, %sy : index
          %urow   = arith.muli %uy, %uwi : index
          %sy2    = arith.muli %sy, %c2 : index
          %y0     = arith.addi %py0, %sy2 : index
          %y1     = arith.addi %y0, %c1 : index
          %yrow0  = arith.muli %y0, %pwi : index
          %yrow1  = arith.muli %y1, %pwi : index

          scf.for %sx = %c0 to %c4 step %c1 {
            %use_px = arith.cmpi ult, %sx, %c2 : index
            %lx_nb  = arith.select %use_px, %lx_p, %lx_n : index
            %sx_e0  = arith.cmpi eq, %sx, %c0 : index
            %sx_e3  = arith.cmpi eq, %sx, %c3_d : index
            %sx_out = arith.ori %sx_e0, %sx_e3 : i1
            %wx     = arith.select %sx_out, %f0375, %f0125 : f32
            %omx    = arith.subf %f1, %wx : f32

            %idx00 = arith.addi %r_c,  %lx    : index
            %idx01 = arith.addi %r_c,  %lx_nb : index
            %idx10 = arith.addi %r_nb, %lx    : index
            %idx11 = arith.addi %r_nb, %lx_nb : index
            %off00 = arith.muli %idx00, %c16 : index
            %off01 = arith.muli %idx01, %c16 : index
            %off10 = arith.muli %idx10, %c16 : index
            %off11 = arith.muli %idx11, %c16 : index

            %w00 = arith.mulf %omy, %omx : f32
            %w01 = arith.mulf %omy, %wx  : f32
            %w10 = arith.mulf %wy,  %omx : f32
            %w11 = arith.mulf %wy,  %wx  : f32

            // Continuous bilinear interpolation of 16-ch neural latent features across neighbors
            scf.for %c = %c0 to %c16 step %c1 {
              %i00 = arith.addi %off00, %c : index
              %i01 = arith.addi %off01, %c : index
              %i10 = arith.addi %off10, %c : index
              %i11 = arith.addi %off11, %c : index
              %v00 = memref.load %fv_in[%i00] : memref<1073741824xf32>
              %v01 = memref.load %fv_in[%i01] : memref<1073741824xf32>
              %v10 = memref.load %fv_in[%i10] : memref<1073741824xf32>
              %v11 = memref.load %fv_in[%i11] : memref<1073741824xf32>
              %a0 = arith.mulf %v00, %w00 : f32
              %a1 = arith.mulf %v01, %w01 : f32
              %a2 = arith.mulf %v10, %w10 : f32
              %a3 = arith.mulf %v11, %w11 : f32
              %sa = arith.addf %a0, %a1 : f32
              %sb = arith.addf %a2, %a3 : f32
              %sc = arith.addf %sa, %sb : f32
              memref.store %sc, %f_interp[%c] : memref<16xf32>
            }

            // Stage 3 Dec nonlinear projection (16 -> 16) + residual + SiLU
            scf.for %o = %c0 to %c16 step %c1 {
              %bi = arith.addi %c2496, %o : index
              %bv = memref.load %w[%bi] : memref<4096xf32>
              %o16 = arith.muli %o, %c16 : index
              %wb = arith.addi %c2240, %o16 : index
              %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
                %wi = arith.addi %wb, %c : index
                %wv = memref.load %w[%wi] : memref<4096xf32>
                %iv = memref.load %f_interp[%c] : memref<16xf32>
                %pr = arith.mulf %wv, %iv : f32
                %ns = arith.addf %s, %pr : f32
                scf.yield %ns : f32
              }
              %ao = func.call @silu_r(%acc) : (f32) -> f32
              %sk = memref.load %f_interp[%o] : memref<16xf32>
              %rs = arith.addf %ao, %sk : f32
              memref.store %rs, %s3_ch[%o] : memref<16xf32>
            }

            // Stage 2 Dec nonlinear projection (16 -> 10: 8 Y-feat + U + V)
            scf.for %o = %c0 to %c10 step %c1 {
              %bi = arith.addi %c2744, %o : index
              %bv = memref.load %w[%bi] : memref<4096xf32>
              %o16 = arith.muli %o, %c16 : index
              %wb = arith.addi %c2584, %o16 : index
              %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
                %wi = arith.addi %wb, %c : index
                %wv = memref.load %w[%wi] : memref<4096xf32>
                %iv = memref.load %s3_ch[%c] : memref<16xf32>
                %pr = arith.mulf %wv, %iv : f32
                %ns = arith.addf %s, %pr : f32
                scf.yield %ns : f32
              }
              %is_uv = arith.cmpi uge, %o, %c8 : index
              %outv = scf.if %is_uv -> (f32) {
                %tv = func.call @tanh_r(%acc) : (f32) -> f32
                scf.yield %tv : f32
              } else {
                %sv = func.call @silu_r(%acc) : (f32) -> f32
                scf.yield %sv : f32
              }
              memref.store %outv, %s2_ch[%o] : memref<10xf32>
            }

            // Emit reconstructed U, V at (uy, ux0+sx)
            %c9 = arith.constant 9 : index
            %uv_u = memref.load %s2_ch[%c8] : memref<10xf32>
            %uv_v = memref.load %s2_ch[%c9] : memref<10xf32>
            %up0 = arith.mulf %uv_u, %f128 : f32
            %up1 = arith.addf %up0, %f128 : f32
            %up2 = arith.addf %up1, %f05 : f32
            %up3 = arith.maximumf %up2, %f0 : f32
            %up4 = arith.minimumf %up3, %f255 : f32
            %ui32 = arith.fptosi %up4 : f32 to i32
            %ui8  = arith.trunci %ui32 : i32 to i8

            %vp0 = arith.mulf %uv_v, %f128 : f32
            %vp1 = arith.addf %vp0, %f128 : f32
            %vp2 = arith.addf %vp1, %f05 : f32
            %vp3 = arith.maximumf %vp2, %f0 : f32
            %vp4 = arith.minimumf %vp3, %f255 : f32
            %vi32 = arith.fptosi %vp4 : f32 to i32
            %vi8  = arith.trunci %vi32 : i32 to i8

            %ux = arith.addi %ux0, %sx : index
            %uidx = arith.addi %urow, %ux : index
            memref.store %ui8, %u_out[%uidx] : memref<1073741824xi8>
            memref.store %vi8, %v_out[%uidx] : memref<1073741824xi8>

            // Stage 1 Dec: 8 Y-feat -> 4 sub-pixels (2x2 Y output) via learned projection + bias
            %sx2 = arith.muli %sx, %c2 : index
            %x0  = arith.addi %px0, %sx2 : index
            %x1  = arith.addi %x0, %c1 : index
            scf.for %p = %c0 to %c4 step %c1 {
              %bi = arith.addi %c2812, %p : index
              %bv = memref.load %w[%bi] : memref<4096xf32>
              %p8 = arith.muli %p, %c8 : index
              %wb = arith.addi %c2780, %p8 : index
              %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
                %wi = arith.addi %wb, %c : index
                %wv = memref.load %w[%wi] : memref<4096xf32>
                %iv = memref.load %s2_ch[%c] : memref<10xf32>
                %pr = arith.mulf %wv, %iv : f32
                %ns = arith.addf %s, %pr : f32
                scf.yield %ns : f32
              }
              %yv = func.call @tanh_r(%acc) : (f32) -> f32
              %yp0 = arith.mulf %yv, %f128 : f32
              %yp1 = arith.addf %yp0, %f128 : f32
              %yp2 = arith.addf %yp1, %f05 : f32
              %yp3 = arith.maximumf %yp2, %f0 : f32
              %yp4 = arith.minimumf %yp3, %f255 : f32
              %yi32 = arith.fptosi %yp4 : f32 to i32
              %yi8  = arith.trunci %yi32 : i32 to i8
              %is_bot = arith.cmpi uge, %p, %c2 : index
              %is_rgt = arith.remui %p, %c2 : index
              %r_b = arith.cmpi ne, %is_rgt, %c0 : index
              %yr = arith.select %is_bot, %yrow1, %yrow0 : index
              %xc = arith.select %r_b, %x1, %x0 : index
              %yidx = arith.addi %yr, %xc : index
              memref.store %yi8, %y_out[%yidx] : memref<1073741824xi8>
            }
          }
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 9. Full-Frame Audio 1D Nonlinear Synthesis Decoder (F_A_hat[N/8, 16] -> PCM[N, ch])
  // ---------------------------------------------------------------------------
  func.func @aaa9_audio_dec(
      %fa_in: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %pcm_out: memref<1073741824xi16>,
      %n_frames: i64, %ch: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c3264 = arith.constant 3264 : index // Dec S2 W[8x16]
    %c3392 = arith.constant 3392 : index // Dec S2 b[8]
    %c3400 = arith.constant 3400 : index // Dec S1 W[4x8]
    %c3432 = arith.constant 3432 : index // Dec S1 b[4]

    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f025 = arith.constant 0.25 : f32
    %f32k = arith.constant 32767.0 : f32
    %fn32k = arith.constant -32768.0 : f32

    %nf = arith.index_cast %n_frames : i64 to index
    %chi = arith.index_cast %ch : i64 to index
    %is_st = arith.cmpi uge, %chi, %c2 : index
    %n_tok = arith.divui %nf, %c8 : index
    %ntm1 = arith.subi %n_tok, %c1 : index

    %fi = memref.alloca() : memref<16xf32>
    %h8 = memref.alloca() : memref<8xf32>
    %out4 = memref.alloca() : memref<4xf32>

    scf.for %t = %c0 to %n_tok step %c1 {
      %t1 = arith.addi %t, %c1 : index
      %tn = arith.minui %t1, %ntm1 : index
      %o0 = arith.muli %t, %c16 : index
      %o1 = arith.muli %tn, %c16 : index
      %t8 = arith.muli %t, %c8 : index

      scf.for %k = %c0 to %c4 step %c1 {
        %ki = arith.index_cast %k : index to i32
        %kf = arith.sitofp %ki : i32 to f32
        %wt = arith.mulf %kf, %f025 : f32
        %om = arith.subf %f1, %wt : f32

        // Linear interpolation between adjacent audio tokens (zero chunk seams!)
        scf.for %c = %c0 to %c16 step %c1 {
          %i0 = arith.addi %o0, %c : index
          %i1 = arith.addi %o1, %c : index
          %v0 = memref.load %fa_in[%i0] : memref<1073741824xf32>
          %v1 = memref.load %fa_in[%i1] : memref<1073741824xf32>
          %a0 = arith.mulf %v0, %om : f32
          %a1 = arith.mulf %v1, %wt : f32
          %av = arith.addf %a0, %a1 : f32
          memref.store %av, %fi[%c] : memref<16xf32>
        }

        // 16 -> 8 + SiLU
        scf.for %o = %c0 to %c8 step %c1 {
          %bi = arith.addi %c3392, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c3264, %o16 : index
          %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %fi[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @silu_r(%acc) : (f32) -> f32
          memref.store %ao, %h8[%o] : memref<8xf32>
        }

        // 8 -> 4 samples (L0, L1, R0, R1) via learned projection + tanh
        %k2 = arith.muli %k, %c2 : index
        %s0 = arith.addi %t8, %k2 : index
        %s1 = arith.addi %s0, %c1 : index
        // hoisted out4 buffer
        scf.for %p = %c0 to %c4 step %c1 {
          %bi = arith.addi %c3432, %p : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %p8 = arith.muli %p, %c8 : index
          %wb = arith.addi %c3400, %p8 : index
          %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %h8[%c] : memref<8xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %tv = func.call @tanh_r(%acc) : (f32) -> f32
          memref.store %tv, %out4[%p] : memref<4xf32>
        }
        %c3i = arith.constant 3 : index
        %l0 = memref.load %out4[%c0] : memref<4xf32>
        %l1 = memref.load %out4[%c1] : memref<4xf32>
        %r0 = memref.load %out4[%c2] : memref<4xf32>
        %r1 = memref.load %out4[%c3i] : memref<4xf32>

        %p0_idx = arith.muli %s0, %chi : index
        %p1_idx = arith.muli %s1, %chi : index
        %l0s = arith.mulf %l0, %f32k : f32
        %l0c = arith.maximumf %l0s, %fn32k : f32
        %l0d = arith.minimumf %l0c, %f32k : f32
        %l0i = arith.fptosi %l0d : f32 to i32
        %l0w = arith.trunci %l0i : i32 to i16
        memref.store %l0w, %pcm_out[%p0_idx] : memref<1073741824xi16>

        %l1s = arith.mulf %l1, %f32k : f32
        %l1c = arith.maximumf %l1s, %fn32k : f32
        %l1d = arith.minimumf %l1c, %f32k : f32
        %l1i = arith.fptosi %l1d : f32 to i32
        %l1w = arith.trunci %l1i : i32 to i16
        memref.store %l1w, %pcm_out[%p1_idx] : memref<1073741824xi16>

        scf.if %is_st {
          %r0_idx = arith.addi %p0_idx, %c1 : index
          %r1_idx = arith.addi %p1_idx, %c1 : index
          %r0s = arith.mulf %r0, %f32k : f32
          %r0c = arith.maximumf %r0s, %fn32k : f32
          %r0d = arith.minimumf %r0c, %f32k : f32
          %r0i = arith.fptosi %r0d : f32 to i32
          %r0w = arith.trunci %r0i : i32 to i16
          memref.store %r0w, %pcm_out[%r0_idx] : memref<1073741824xi16>

          %r1s = arith.mulf %r1, %f32k : f32
          %r1c = arith.maximumf %r1s, %fn32k : f32
          %r1d = arith.minimumf %r1c, %f32k : f32
          %r1i = arith.fptosi %r1d : f32 to i32
          %r1w = arith.trunci %r1i : i32 to i16
          memref.store %r1w, %pcm_out[%r1_idx] : memref<1073741824xi16>
        }
      }
    }
    return
  }
}
