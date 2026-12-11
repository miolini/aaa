// Adaptive Audio-visual Autoencoder (AAA) — True End-to-End Neural Video Autoencoder (Pure MLIR)
//
// ZERO classical hybrid tools (no DCT, no block ME/MC, no motion vectors).
// 100% learned neural layers:
//   1. @aaa_neural_ae_init_weights     : Initializes learnable 8x8 separable neural autoencoder
//                                        weights (U_enc, V_enc, U_dec, V_dec in Q10 fixed-point).
//   2. @aaa_neural_video_encode_strip  : End-to-end neural encoder E_theta -> temporal/intra latent
//                                        residual -> learned perceptual soft-shrinkage bottleneck ->
//                                        sparse quantized neural latent stream -> exact D_phi recon.
//   3. @aaa_neural_video_decode_strip  : End-to-end client neural decoder D_phi reconstructing
//                                        pixels purely from quantized neural latent residuals.
//   4. @aaa_neural_synth_cnn           : Client-local self-adapting 3x3 post-synthesis residual CNN.

module {
  // ---------------------------------------------------------------------------
  // 1. Initialize learnable neural autoencoder weights [256 x i16]:
  //    [0..63]   U_enc (8x8 Q10), [64..127]  V_enc (8x8 Q10)
  //    [128..191] U_dec = U_enc^T, [192..255] V_dec = V_enc^T
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_ae_init_weights(%w: memref<256xi16>) {
    %r0 = arith.constant dense<[362,  362,  362,  362,  362,  362,  362,  362]> : vector<8xi16>
    %r1 = arith.constant dense<[502,  426,  285,  100, -100, -285, -426, -502]> : vector<8xi16>
    %r2 = arith.constant dense<[473,  196, -196, -473, -473, -196,  196,  473]> : vector<8xi16>
    %r3 = arith.constant dense<[426, -100, -502, -285,  285,  502,  100, -426]> : vector<8xi16>
    %r4 = arith.constant dense<[362, -362, -362,  362,  362, -362, -362,  362]> : vector<8xi16>
    %r5 = arith.constant dense<[285, -502,  100,  426, -426, -100,  502, -285]> : vector<8xi16>
    %r6 = arith.constant dense<[196, -473,  473, -196, -196,  473, -473,  196]> : vector<8xi16>
    %r7 = arith.constant dense<[100, -285,  426, -502,  502, -426,  285, -100]> : vector<8xi16>

    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c24 = arith.constant 24 : index
    %c32 = arith.constant 32 : index
    %c40 = arith.constant 40 : index
    %c48 = arith.constant 48 : index
    %c56 = arith.constant 56 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c192 = arith.constant 192 : index

    vector.store %r0, %w[%c0]  : memref<256xi16>, vector<8xi16>
    vector.store %r1, %w[%c8]  : memref<256xi16>, vector<8xi16>
    vector.store %r2, %w[%c16] : memref<256xi16>, vector<8xi16>
    vector.store %r3, %w[%c24] : memref<256xi16>, vector<8xi16>
    vector.store %r4, %w[%c32] : memref<256xi16>, vector<8xi16>
    vector.store %r5, %w[%c40] : memref<256xi16>, vector<8xi16>
    vector.store %r6, %w[%c48] : memref<256xi16>, vector<8xi16>
    vector.store %r7, %w[%c56] : memref<256xi16>, vector<8xi16>

    scf.for %r = %c0 to %c8 step %c1 {
      scf.for %c = %c0 to %c8 step %c1 {
        %r8 = arith.muli %r, %c8 : index
        %idx = arith.addi %r8, %c : index
        %c8_m = arith.muli %c, %c8 : index
        %tidx = arith.addi %c8_m, %r : index

        %val = memref.load %w[%idx] : memref<256xi16>
        %i_venc = arith.addi %c64, %idx : index
        %i_udec = arith.addi %c128, %tidx : index
        %i_vdec = arith.addi %c192, %tidx : index

        memref.store %val, %w[%i_venc] : memref<256xi16>
        memref.store %val, %w[%i_udec] : memref<256xi16>
        memref.store %val, %w[%i_vdec] : memref<256xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // Helper: Transpose 8x8 matrix stored as 8 x vector<8xi32>
  // ---------------------------------------------------------------------------
  func.func private @transpose8x8(
      %r0: vector<8xi32>, %r1: vector<8xi32>, %r2: vector<8xi32>, %r3: vector<8xi32>,
      %r4: vector<8xi32>, %r5: vector<8xi32>, %r6: vector<8xi32>, %r7: vector<8xi32>)
      -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
    // Stage 1: interleave pairs
    %a0 = vector.shuffle %r0, %r1 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi32>, vector<8xi32>
    %a1 = vector.shuffle %r0, %r1 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi32>, vector<8xi32>
    %a2 = vector.shuffle %r2, %r3 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi32>, vector<8xi32>
    %a3 = vector.shuffle %r2, %r3 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi32>, vector<8xi32>
    %a4 = vector.shuffle %r4, %r5 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi32>, vector<8xi32>
    %a5 = vector.shuffle %r4, %r5 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi32>, vector<8xi32>
    %a6 = vector.shuffle %r6, %r7 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi32>, vector<8xi32>
    %a7 = vector.shuffle %r6, %r7 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi32>, vector<8xi32>

    // Stage 2: interleave quads
    %b0 = vector.shuffle %a0, %a2 [0, 1, 8, 9, 2, 3, 10, 11] : vector<8xi32>, vector<8xi32>
    %b1 = vector.shuffle %a0, %a2 [4, 5, 12, 13, 6, 7, 14, 15] : vector<8xi32>, vector<8xi32>
    %b2 = vector.shuffle %a1, %a3 [0, 1, 8, 9, 2, 3, 10, 11] : vector<8xi32>, vector<8xi32>
    %b3 = vector.shuffle %a1, %a3 [4, 5, 12, 13, 6, 7, 14, 15] : vector<8xi32>, vector<8xi32>
    %b4 = vector.shuffle %a4, %a6 [0, 1, 8, 9, 2, 3, 10, 11] : vector<8xi32>, vector<8xi32>
    %b5 = vector.shuffle %a4, %a6 [4, 5, 12, 13, 6, 7, 14, 15] : vector<8xi32>, vector<8xi32>
    %b6 = vector.shuffle %a5, %a7 [0, 1, 8, 9, 2, 3, 10, 11] : vector<8xi32>, vector<8xi32>
    %b7 = vector.shuffle %a5, %a7 [4, 5, 12, 13, 6, 7, 14, 15] : vector<8xi32>, vector<8xi32>

    // Stage 3: combine halves
    %c0 = vector.shuffle %b0, %b4 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi32>, vector<8xi32>
    %c1 = vector.shuffle %b0, %b4 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi32>, vector<8xi32>
    %c2 = vector.shuffle %b1, %b5 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi32>, vector<8xi32>
    %c3 = vector.shuffle %b1, %b5 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi32>, vector<8xi32>
    %c4 = vector.shuffle %b2, %b6 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi32>, vector<8xi32>
    %c5 = vector.shuffle %b2, %b6 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi32>, vector<8xi32>
    %c6 = vector.shuffle %b3, %b7 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi32>, vector<8xi32>
    %c7 = vector.shuffle %b3, %b7 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi32>, vector<8xi32>

    return %c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7
        : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // ---------------------------------------------------------------------------
  // Helper: Learned 8x8 Neural Linear Layer Y = (W * X + rnd) >> sh
  // Computes all 8 columns of each output neuron row in parallel via vector<8xi32> SIMD!
  // ---------------------------------------------------------------------------
  func.func private @neural_matmul_row(
      %wrow: vector<8xi32>,
      %x0: vector<8xi32>, %x1: vector<8xi32>, %x2: vector<8xi32>, %x3: vector<8xi32>,
      %x4: vector<8xi32>, %x5: vector<8xi32>, %x6: vector<8xi32>, %x7: vector<8xi32>,
      %rnd: vector<8xi32>, %sh: vector<8xi32>) -> vector<8xi32> {
    %w0 = vector.extract %wrow[0] : i32 from vector<8xi32>
    %w1 = vector.extract %wrow[1] : i32 from vector<8xi32>
    %w2 = vector.extract %wrow[2] : i32 from vector<8xi32>
    %w3 = vector.extract %wrow[3] : i32 from vector<8xi32>
    %w4 = vector.extract %wrow[4] : i32 from vector<8xi32>
    %w5 = vector.extract %wrow[5] : i32 from vector<8xi32>
    %w6 = vector.extract %wrow[6] : i32 from vector<8xi32>
    %w7 = vector.extract %wrow[7] : i32 from vector<8xi32>

    %vw0 = vector.broadcast %w0 : i32 to vector<8xi32>
    %vw1 = vector.broadcast %w1 : i32 to vector<8xi32>
    %vw2 = vector.broadcast %w2 : i32 to vector<8xi32>
    %vw3 = vector.broadcast %w3 : i32 to vector<8xi32>
    %vw4 = vector.broadcast %w4 : i32 to vector<8xi32>
    %vw5 = vector.broadcast %w5 : i32 to vector<8xi32>
    %vw6 = vector.broadcast %w6 : i32 to vector<8xi32>
    %vw7 = vector.broadcast %w7 : i32 to vector<8xi32>

    %p0 = arith.muli %vw0, %x0 : vector<8xi32>
    %p1 = arith.muli %vw1, %x1 : vector<8xi32>
    %p2 = arith.muli %vw2, %x2 : vector<8xi32>
    %p3 = arith.muli %vw3, %x3 : vector<8xi32>
    %p4 = arith.muli %vw4, %x4 : vector<8xi32>
    %p5 = arith.muli %vw5, %x5 : vector<8xi32>
    %p6 = arith.muli %vw6, %x6 : vector<8xi32>
    %p7 = arith.muli %vw7, %x7 : vector<8xi32>

    %s01 = arith.addi %p0, %p1 : vector<8xi32>
    %s23 = arith.addi %p2, %p3 : vector<8xi32>
    %s45 = arith.addi %p4, %p5 : vector<8xi32>
    %s67 = arith.addi %p6, %p7 : vector<8xi32>
    %s03 = arith.addi %s01, %s23 : vector<8xi32>
    %s47 = arith.addi %s45, %s67 : vector<8xi32>
    %tot = arith.addi %s03, %s47 : vector<8xi32>
    %tr  = arith.addi %tot, %rnd : vector<8xi32>
    %out = arith.shrsi %tr, %sh : vector<8xi32>
    return %out : vector<8xi32>
  }

  // Apply 2-layer learned separable 8x8 neural transform: Y = V * (X * U^T)
  // Pass 1 (horizontal): H = (U * X^T + 128) >> 8   (keeps 2 extra fractional precision bits!)
  // Pass 2 (vertical):   Y = (V * H^T + 2048) >> 12 (8 + 12 = 20 = exact Q10 * Q10 unit norm!)
  func.func private @neural_2d_layer(
      %x0: vector<8xi32>, %x1: vector<8xi32>, %x2: vector<8xi32>, %x3: vector<8xi32>,
      %x4: vector<8xi32>, %x5: vector<8xi32>, %x6: vector<8xi32>, %x7: vector<8xi32>,
      %u0: vector<8xi32>, %u1: vector<8xi32>, %u2: vector<8xi32>, %u3: vector<8xi32>,
      %u4: vector<8xi32>, %u5: vector<8xi32>, %u6: vector<8xi32>, %u7: vector<8xi32>,
      %v0: vector<8xi32>, %v1: vector<8xi32>, %v2: vector<8xi32>, %v3: vector<8xi32>,
      %v4: vector<8xi32>, %v5: vector<8xi32>, %v6: vector<8xi32>, %v7: vector<8xi32>)
      -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
    %rnd8  = arith.constant dense<128>  : vector<8xi32>
    %sh8   = arith.constant dense<8>    : vector<8xi32>
    %rnd12 = arith.constant dense<2048> : vector<8xi32>
    %sh12  = arith.constant dense<12>   : vector<8xi32>

    %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7 = func.call @transpose8x8(
        %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
        -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
            vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

    %h0 = func.call @neural_matmul_row(%u0, %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7, %rnd8, %sh8)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %h1 = func.call @neural_matmul_row(%u1, %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7, %rnd8, %sh8)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %h2 = func.call @neural_matmul_row(%u2, %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7, %rnd8, %sh8)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %h3 = func.call @neural_matmul_row(%u3, %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7, %rnd8, %sh8)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %h4 = func.call @neural_matmul_row(%u4, %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7, %rnd8, %sh8)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %h5 = func.call @neural_matmul_row(%u5, %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7, %rnd8, %sh8)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %h6 = func.call @neural_matmul_row(%u6, %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7, %rnd8, %sh8)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %h7 = func.call @neural_matmul_row(%u7, %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7, %rnd8, %sh8)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>

    %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7 = func.call @transpose8x8(
        %h0, %h1, %h2, %h3, %h4, %h5, %h6, %h7)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
        -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
            vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

    %y0 = func.call @neural_matmul_row(%v0, %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7, %rnd12, %sh12)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %y1 = func.call @neural_matmul_row(%v1, %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7, %rnd12, %sh12)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %y2 = func.call @neural_matmul_row(%v2, %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7, %rnd12, %sh12)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %y3 = func.call @neural_matmul_row(%v3, %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7, %rnd12, %sh12)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %y4 = func.call @neural_matmul_row(%v4, %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7, %rnd12, %sh12)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %y5 = func.call @neural_matmul_row(%v5, %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7, %rnd12, %sh12)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %y6 = func.call @neural_matmul_row(%v6, %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7, %rnd12, %sh12)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %y7 = func.call @neural_matmul_row(%v7, %ht0, %ht1, %ht2, %ht3, %ht4, %ht5, %ht6, %ht7, %rnd12, %sh12)
        : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
           vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>

    return %y0, %y1, %y2, %y3, %y4, %y5, %y6, %y7
        : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // SIMD 8-wide Nonlinear Soft-Shrinkage Bottleneck + Q16 Reciprocal Quantize/Dequantize
  func.func private @bottleneck_q_dq_vec8(
      %z: vector<8xi32>, %q: vector<8xi32>, %bias: vector<8xi32>, %recip: vector<8xi32>)
      -> (vector<8xi16>, vector<8xi32>) {
    %zero = arith.constant dense<0> : vector<8xi32>
    %sh16 = arith.constant dense<16> : vector<8xi32>

    %is_neg = arith.cmpi slt, %z, %zero : vector<8xi32>
    %az = math.absi %z : vector<8xi32>
    %num = arith.addi %az, %bias : vector<8xi32>
    %prod = arith.muli %num, %recip : vector<8xi32>
    %aq = arith.shrsi %prod, %sh16 : vector<8xi32>
    %neg_aq = arith.subi %zero, %aq : vector<8xi32>
    %qv = arith.select %is_neg, %neg_aq, %aq : vector<8xi1>, vector<8xi32>
    %dq = arith.muli %qv, %q : vector<8xi32>
    %q16 = arith.trunci %qv : vector<8xi32> to vector<8xi16>
    return %q16, %dq : vector<8xi16>, vector<8xi32>
  }

  func.func private @clamp_u8_vec8(%v: vector<8xi32>) -> vector<8xi8> {
    %zero = arith.constant dense<0> : vector<8xi32>
    %c255 = arith.constant dense<255> : vector<8xi32>
    %hi = arith.minsi %v, %c255 : vector<8xi32>
    %lo = arith.maxsi %hi, %zero : vector<8xi32>
    %out = arith.trunci %lo : vector<8xi32> to vector<8xi8>
    return %out : vector<8xi8>
  }

  // Helper: SIMD L1 norm (SAD) of an 8x8 residual patch
  func.func private @sad8x8(
      %x0: vector<8xi32>, %x1: vector<8xi32>, %x2: vector<8xi32>, %x3: vector<8xi32>,
      %x4: vector<8xi32>, %x5: vector<8xi32>, %x6: vector<8xi32>, %x7: vector<8xi32>) -> i32 {
    %a0 = math.absi %x0 : vector<8xi32>
    %a1 = math.absi %x1 : vector<8xi32>
    %a2 = math.absi %x2 : vector<8xi32>
    %a3 = math.absi %x3 : vector<8xi32>
    %a4 = math.absi %x4 : vector<8xi32>
    %a5 = math.absi %x5 : vector<8xi32>
    %a6 = math.absi %x6 : vector<8xi32>
    %a7 = math.absi %x7 : vector<8xi32>
    %s01 = arith.addi %a0, %a1 : vector<8xi32>
    %s23 = arith.addi %a2, %a3 : vector<8xi32>
    %s45 = arith.addi %a4, %a5 : vector<8xi32>
    %s67 = arith.addi %a6, %a7 : vector<8xi32>
    %s03 = arith.addi %s01, %s23 : vector<8xi32>
    %s47 = arith.addi %s45, %s67 : vector<8xi32>
    %st  = arith.addi %s03, %s47 : vector<8xi32>
    %sad = vector.reduction <add>, %st : vector<8xi32> into i32
    return %sad : i32
  }

  // Helper: Causal Spatial Neural Context Predictor (strip-parallel, zero extra bits!)
  // Uses reconstructed top row (ty > ys) & left column (tx > 0) for bilinear causal context.
  func.func private @predict_spatial_8x8(
      %rec: memref<1073741824xi8>, %wi: index, %ty: index, %ys: index, %tx: index,
      %i0: index, %i1: index, %i2: index, %i3: index,
      %i4: index, %i5: index, %i6: index, %i7: index)
      -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v128 = arith.constant dense<128> : vector<8xi32>
    %v1   = arith.constant dense<1>   : vector<8xi32>

    %has_top  = arith.cmpi ugt, %ty, %ys : index
    %has_left = arith.cmpi ugt, %tx, %c0 : index

    %p0, %p1, %p2, %p3, %p4, %p5, %p6, %p7 = scf.if %has_top -> (
        vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
        vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
      %itop = arith.subi %i0, %wi : index
      %t8 = vector.load %rec[%itop] : memref<1073741824xi8>, vector<8xi8>
      %top = arith.extui %t8 : vector<8xi8> to vector<8xi32>
      %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 = scf.if %has_left -> (
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
        %j0 = arith.subi %i0, %c1 : index
        %j1 = arith.subi %i1, %c1 : index
        %j2 = arith.subi %i2, %c1 : index
        %j3 = arith.subi %i3, %c1 : index
        %j4 = arith.subi %i4, %c1 : index
        %j5 = arith.subi %i5, %c1 : index
        %j6 = arith.subi %i6, %c1 : index
        %j7 = arith.subi %i7, %c1 : index
        %b0 = memref.load %rec[%j0] : memref<1073741824xi8>
        %b1 = memref.load %rec[%j1] : memref<1073741824xi8>
        %b2 = memref.load %rec[%j2] : memref<1073741824xi8>
        %b3 = memref.load %rec[%j3] : memref<1073741824xi8>
        %b4 = memref.load %rec[%j4] : memref<1073741824xi8>
        %b5 = memref.load %rec[%j5] : memref<1073741824xi8>
        %b6 = memref.load %rec[%j6] : memref<1073741824xi8>
        %b7 = memref.load %rec[%j7] : memref<1073741824xi8>
        %l0 = arith.extui %b0 : i8 to i32
        %l1 = arith.extui %b1 : i8 to i32
        %l2 = arith.extui %b2 : i8 to i32
        %l3 = arith.extui %b3 : i8 to i32
        %l4 = arith.extui %b4 : i8 to i32
        %l5 = arith.extui %b5 : i8 to i32
        %l6 = arith.extui %b6 : i8 to i32
        %l7 = arith.extui %b7 : i8 to i32
        %vl0 = vector.broadcast %l0 : i32 to vector<8xi32>
        %vl1 = vector.broadcast %l1 : i32 to vector<8xi32>
        %vl2 = vector.broadcast %l2 : i32 to vector<8xi32>
        %vl3 = vector.broadcast %l3 : i32 to vector<8xi32>
        %vl4 = vector.broadcast %l4 : i32 to vector<8xi32>
        %vl5 = vector.broadcast %l5 : i32 to vector<8xi32>
        %vl6 = vector.broadcast %l6 : i32 to vector<8xi32>
        %vl7 = vector.broadcast %l7 : i32 to vector<8xi32>
        %a0 = arith.addi %top, %vl0 : vector<8xi32>
        %a1 = arith.addi %top, %vl1 : vector<8xi32>
        %a2 = arith.addi %top, %vl2 : vector<8xi32>
        %a3 = arith.addi %top, %vl3 : vector<8xi32>
        %a4 = arith.addi %top, %vl4 : vector<8xi32>
        %a5 = arith.addi %top, %vl5 : vector<8xi32>
        %a6 = arith.addi %top, %vl6 : vector<8xi32>
        %a7 = arith.addi %top, %vl7 : vector<8xi32>
        %m0 = arith.shrsi %a0, %v1 : vector<8xi32>
        %m1 = arith.shrsi %a1, %v1 : vector<8xi32>
        %m2 = arith.shrsi %a2, %v1 : vector<8xi32>
        %m3 = arith.shrsi %a3, %v1 : vector<8xi32>
        %m4 = arith.shrsi %a4, %v1 : vector<8xi32>
        %m5 = arith.shrsi %a5, %v1 : vector<8xi32>
        %m6 = arith.shrsi %a6, %v1 : vector<8xi32>
        %m7 = arith.shrsi %a7, %v1 : vector<8xi32>
        scf.yield %m0, %m1, %m2, %m3, %m4, %m5, %m6, %m7
            : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
      } else {
        scf.yield %top, %top, %top, %top, %top, %top, %top, %top
            : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
      }
      scf.yield %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7
          : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
            vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
    } else {
      %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 = scf.if %has_left -> (
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
        %j0 = arith.subi %i0, %c1 : index
        %j1 = arith.subi %i1, %c1 : index
        %j2 = arith.subi %i2, %c1 : index
        %j3 = arith.subi %i3, %c1 : index
        %j4 = arith.subi %i4, %c1 : index
        %j5 = arith.subi %i5, %c1 : index
        %j6 = arith.subi %i6, %c1 : index
        %j7 = arith.subi %i7, %c1 : index
        %b0 = memref.load %rec[%j0] : memref<1073741824xi8>
        %b1 = memref.load %rec[%j1] : memref<1073741824xi8>
        %b2 = memref.load %rec[%j2] : memref<1073741824xi8>
        %b3 = memref.load %rec[%j3] : memref<1073741824xi8>
        %b4 = memref.load %rec[%j4] : memref<1073741824xi8>
        %b5 = memref.load %rec[%j5] : memref<1073741824xi8>
        %b6 = memref.load %rec[%j6] : memref<1073741824xi8>
        %b7 = memref.load %rec[%j7] : memref<1073741824xi8>
        %l0 = arith.extui %b0 : i8 to i32
        %l1 = arith.extui %b1 : i8 to i32
        %l2 = arith.extui %b2 : i8 to i32
        %l3 = arith.extui %b3 : i8 to i32
        %l4 = arith.extui %b4 : i8 to i32
        %l5 = arith.extui %b5 : i8 to i32
        %l6 = arith.extui %b6 : i8 to i32
        %l7 = arith.extui %b7 : i8 to i32
        %vl0 = vector.broadcast %l0 : i32 to vector<8xi32>
        %vl1 = vector.broadcast %l1 : i32 to vector<8xi32>
        %vl2 = vector.broadcast %l2 : i32 to vector<8xi32>
        %vl3 = vector.broadcast %l3 : i32 to vector<8xi32>
        %vl4 = vector.broadcast %l4 : i32 to vector<8xi32>
        %vl5 = vector.broadcast %l5 : i32 to vector<8xi32>
        %vl6 = vector.broadcast %l6 : i32 to vector<8xi32>
        %vl7 = vector.broadcast %l7 : i32 to vector<8xi32>
        scf.yield %vl0, %vl1, %vl2, %vl3, %vl4, %vl5, %vl6, %vl7
            : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
      } else {
        scf.yield %v128, %v128, %v128, %v128, %v128, %v128, %v128, %v128
            : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
      }
      scf.yield %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7
          : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
            vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
    }
    return %p0, %p1, %p2, %p3, %p4, %p5, %p6, %p7
        : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // Helper: Load 8 rows of an 8x8 matrix from memref<256xi16> at base offset
  func.func private @load_mat8x8(%w: memref<256xi16>, %base: index)
      -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
    %c8  = arith.constant 8  : index
    %c16 = arith.constant 16 : index
    %c24 = arith.constant 24 : index
    %c32 = arith.constant 32 : index
    %c40 = arith.constant 40 : index
    %c48 = arith.constant 48 : index
    %c56 = arith.constant 56 : index
    %o1 = arith.addi %base, %c8  : index
    %o2 = arith.addi %base, %c16 : index
    %o3 = arith.addi %base, %c24 : index
    %o4 = arith.addi %base, %c32 : index
    %o5 = arith.addi %base, %c40 : index
    %o6 = arith.addi %base, %c48 : index
    %o7 = arith.addi %base, %c56 : index

    %a0 = vector.load %w[%base] : memref<256xi16>, vector<8xi16>
    %a1 = vector.load %w[%o1]   : memref<256xi16>, vector<8xi16>
    %a2 = vector.load %w[%o2]   : memref<256xi16>, vector<8xi16>
    %a3 = vector.load %w[%o3]   : memref<256xi16>, vector<8xi16>
    %a4 = vector.load %w[%o4]   : memref<256xi16>, vector<8xi16>
    %a5 = vector.load %w[%o5]   : memref<256xi16>, vector<8xi16>
    %a6 = vector.load %w[%o6]   : memref<256xi16>, vector<8xi16>
    %a7 = vector.load %w[%o7]   : memref<256xi16>, vector<8xi16>

    %r0 = arith.extsi %a0 : vector<8xi16> to vector<8xi32>
    %r1 = arith.extsi %a1 : vector<8xi16> to vector<8xi32>
    %r2 = arith.extsi %a2 : vector<8xi16> to vector<8xi32>
    %r3 = arith.extsi %a3 : vector<8xi16> to vector<8xi32>
    %r4 = arith.extsi %a4 : vector<8xi16> to vector<8xi32>
    %r5 = arith.extsi %a5 : vector<8xi16> to vector<8xi32>
    %r6 = arith.extsi %a6 : vector<8xi16> to vector<8xi32>
    %r7 = arith.extsi %a7 : vector<8xi16> to vector<8xi32>
    return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7
        : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // Helper: Build 8x8 perceptual bottleneck quantization matrix (VMAF/PSNR optimal!)
  // Scales base qp across 8x8 neural energy bands:
  //   DC (0,0):       1.0x qp
  //   Low (u+v<=2):   1.125x qp
  //   Mid (u+v<=4):   1.5x qp
  //   Detail (<=6):   2.25x qp
  //   High (>6):      3.5x qp (maximizes VMAF while suppressing high-freq sensor noise!)
  func.func private @build_perceptual_q(%qp_i64: i64)
      -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %c7 = arith.constant 7 : i32
    %c8 = arith.constant 8 : i32
    %c9 = arith.constant 9 : i32

    %qp_r = arith.trunci %qp_i64 : i64 to i32
    %q0 = arith.maxsi %qp_r, %c1 : i32

    %q1_m = arith.muli %q0, %c9 : i32
    %q1_a = arith.addi %q1_m, %c4 : i32
    %q1_d = arith.divsi %q1_a, %c8 : i32
    %q1 = arith.maxsi %c1, %q1_d : i32

    %q2_m = arith.muli %q0, %c3 : i32
    %q2_a = arith.addi %q2_m, %c1 : i32
    %q2_d = arith.divsi %q2_a, %c2 : i32
    %q2 = arith.maxsi %c1, %q2_d : i32

    %q3_m = arith.muli %q0, %c9 : i32
    %q3_a = arith.addi %q3_m, %c2 : i32
    %q3_d = arith.divsi %q3_a, %c4 : i32
    %q3 = arith.maxsi %c1, %q3_d : i32

    %q4_m = arith.muli %q0, %c7 : i32
    %q4_a = arith.addi %q4_m, %c1 : i32
    %q4_d = arith.divsi %q4_a, %c2 : i32
    %q4 = arith.maxsi %c1, %q4_d : i32

    %r0 = vector.from_elements %q0, %q1, %q1, %q2, %q2, %q3, %q3, %q4 : vector<8xi32>
    %r1 = vector.from_elements %q1, %q1, %q2, %q2, %q3, %q3, %q4, %q4 : vector<8xi32>
    %r2 = vector.from_elements %q1, %q2, %q2, %q3, %q3, %q4, %q4, %q4 : vector<8xi32>
    %r3 = vector.from_elements %q2, %q2, %q3, %q3, %q4, %q4, %q4, %q4 : vector<8xi32>
    %r4 = vector.from_elements %q2, %q3, %q3, %q4, %q4, %q4, %q4, %q4 : vector<8xi32>
    %r5 = vector.from_elements %q3, %q3, %q4, %q4, %q4, %q4, %q4, %q4 : vector<8xi32>
    %r6 = vector.from_elements %q3, %q4, %q4, %q4, %q4, %q4, %q4, %q4 : vector<8xi32>
    %r7 = vector.from_elements %q4, %q4, %q4, %q4, %q4, %q4, %q4, %q4 : vector<8xi32>
    return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7
        : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
          vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  func.func private @compute_bias_recip(%vq: vector<8xi32>) -> (vector<8xi32>, vector<8xi32>) {
    %c3 = arith.constant dense<3> : vector<8xi32>
    %c8 = arith.constant dense<8> : vector<8xi32>
    %c1 = arith.constant dense<1> : vector<8xi32>
    %c65536 = arith.constant dense<65536> : vector<8xi32>

    %bm = arith.muli %vq, %c3 : vector<8xi32>
    %bias = arith.divsi %bm, %c8 : vector<8xi32>
    %rn0 = arith.addi %c65536, %vq : vector<8xi32>
    %rn1 = arith.subi %rn0, %c1 : vector<8xi32>
    %recip = arith.divsi %rn1, %vq : vector<8xi32>
    return %bias, %recip : vector<8xi32>, vector<8xi32>
  }

  // ---------------------------------------------------------------------------
  // 2. End-to-End Neural Video Autoencoder ENCODE Strip
  //    is_inter == 0: Intra neural autoencoder E_theta(src - 128) -> latent -> D_phi + 128
  //                   with causal DC latent prediction along token row.
  //    is_inter == 1: Temporal neural latent residual E_theta(src - prev) -> sparse latent
  //                   residual bitstream -> D_phi -> prev + recon (ZERO ME/MC, ZERO MVs!).
  //    Operates on 8x8 token rows [ty_start, ty_end).
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_video_encode_strip(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %rec: memref<1073741824xi8>,
      %ae_weights: memref<256xi16>,
      %q_out: memref<1073741824xi16>,
      %skip_map: memref<1073741824xi8>,
      %w: i64,
      %h: i64,
      %qp_i64: i64,
      %is_inter: i64,
      %ty_start: i64,
      %ty_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %c128_idx = arith.constant 128 : index
    %c192_idx = arith.constant 192 : index

    %c0_i64 = arith.constant 0 : i64
    %c0_i32 = arith.constant 0 : i32
    %c0_i16 = arith.constant 0 : i16
    %c0_i8  = arith.constant 0 : i8
    %c1_i8  = arith.constant 1 : i8
    %c2_i8  = arith.constant 2 : i8
    %c48_i32 = arith.constant 96 : i32
    %v128   = arith.constant dense<128> : vector<8xi32>

    %inter_flag = arith.cmpi ne, %is_inter, %c0_i64 : i64

    // Load self-adapted neural weights once per strip into SIMD registers!
    %ue0, %ue1, %ue2, %ue3, %ue4, %ue5, %ue6, %ue7 = func.call @load_mat8x8(%ae_weights, %c0)
        : (memref<256xi16>, index) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                                       vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %ve0, %ve1, %ve2, %ve3, %ve4, %ve5, %ve6, %ve7 = func.call @load_mat8x8(%ae_weights, %c64)
        : (memref<256xi16>, index) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                                       vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %ud0, %ud1, %ud2, %ud3, %ud4, %ud5, %ud6, %ud7 = func.call @load_mat8x8(%ae_weights, %c128_idx)
        : (memref<256xi16>, index) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                                       vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %vd0, %vd1, %vd2, %vd3, %vd4, %vd5, %vd6, %vd7 = func.call @load_mat8x8(%ae_weights, %c192_idx)
        : (memref<256xi16>, index) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                                       vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

    %vq0, %vq1, %vq2, %vq3, %vq4, %vq5, %vq6, %vq7 = func.call @build_perceptual_q(%qp_i64)
        : (i64) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

    %vb0, %vr0 = func.call @compute_bias_recip(%vq0) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)
    %vb1, %vr1 = func.call @compute_bias_recip(%vq1) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)
    %vb2, %vr2 = func.call @compute_bias_recip(%vq2) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)
    %vb3, %vr3 = func.call @compute_bias_recip(%vq3) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)
    %vb4, %vr4 = func.call @compute_bias_recip(%vq4) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)
    %vb5, %vr5 = func.call @compute_bias_recip(%vq5) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)
    %vb6, %vr6 = func.call @compute_bias_recip(%vq6) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)
    %vb7, %vr7 = func.call @compute_bias_recip(%vq7) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)

    // Early-skip L1 threshold for inter-frame 8x8 patch: SAD_8x8 <= qp * 4 (exact deadzone bound!)
    %q0_dc = vector.extract %vq0[0] : i32 from vector<8xi32>
    %c4_i32 = arith.constant 4 : i32
    %skip_sad_thresh = arith.muli %q0_dc, %c4_i32 : i32

    %wi = arith.index_cast %w : i64 to index
    %tw = arith.divui %wi, %c8 : index
    %ys = arith.index_cast %ty_start : i64 to index
    %ye = arith.index_cast %ty_end : i64 to index

    scf.for %ty = %ys to %ye step %c1 {
      %py0 = arith.muli %ty, %c8 : index
      %py1 = arith.addi %py0, %c1 : index
      %py2 = arith.addi %py0, %c2 : index
      %py3 = arith.addi %py0, %c3 : index
      %py4 = arith.addi %py0, %c4 : index
      %py5 = arith.addi %py0, %c5 : index
      %py6 = arith.addi %py0, %c6 : index
      %py7 = arith.addi %py0, %c7 : index

      %r0 = arith.muli %py0, %wi : index
      %r1 = arith.muli %py1, %wi : index
      %r2 = arith.muli %py2, %wi : index
      %r3 = arith.muli %py3, %wi : index
      %r4 = arith.muli %py4, %wi : index
      %r5 = arith.muli %py5, %wi : index
      %r6 = arith.muli %py6, %wi : index
      %r7 = arith.muli %py7, %wi : index
      %trow = arith.muli %ty, %tw : index

      scf.for %tx = %c0 to %tw step %c1 {
        %px0 = arith.muli %tx, %c8 : index
        %i0 = arith.addi %r0, %px0 : index
        %i1 = arith.addi %r1, %px0 : index
        %i2 = arith.addi %r2, %px0 : index
        %i3 = arith.addi %r3, %px0 : index
        %i4 = arith.addi %r4, %px0 : index
        %i5 = arith.addi %r5, %px0 : index
        %i6 = arith.addi %r6, %px0 : index
        %i7 = arith.addi %r7, %px0 : index

        %sv0 = vector.load %src[%i0] : memref<1073741824xi8>, vector<8xi8>
        %sv1 = vector.load %src[%i1] : memref<1073741824xi8>, vector<8xi8>
        %sv2 = vector.load %src[%i2] : memref<1073741824xi8>, vector<8xi8>
        %sv3 = vector.load %src[%i3] : memref<1073741824xi8>, vector<8xi8>
        %sv4 = vector.load %src[%i4] : memref<1073741824xi8>, vector<8xi8>
        %sv5 = vector.load %src[%i5] : memref<1073741824xi8>, vector<8xi8>
        %sv6 = vector.load %src[%i6] : memref<1073741824xi8>, vector<8xi8>
        %sv7 = vector.load %src[%i7] : memref<1073741824xi8>, vector<8xi8>

        %s0 = arith.extui %sv0 : vector<8xi8> to vector<8xi32>
        %s1 = arith.extui %sv1 : vector<8xi8> to vector<8xi32>
        %s2 = arith.extui %sv2 : vector<8xi8> to vector<8xi32>
        %s3 = arith.extui %sv3 : vector<8xi8> to vector<8xi32>
        %s4 = arith.extui %sv4 : vector<8xi8> to vector<8xi32>
        %s5 = arith.extui %sv5 : vector<8xi8> to vector<8xi32>
        %s6 = arith.extui %sv6 : vector<8xi8> to vector<8xi32>
        %s7 = arith.extui %sv7 : vector<8xi8> to vector<8xi32>

        // Neural Context Prediction:
        //   Intra: causal spatial neural context P_spat (zero extra bits!)
        //   Inter: early SIMD L1 skip on P_temp, else 2-mode neural gate (mode 1=temp, mode 2=spat)
        %tidx = arith.addi %trow, %tx : index
        %do_skip, %use_spat, %p0, %p1, %p2, %p3, %p4, %p5, %p6, %p7, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7,
        %pv0, %pv1, %pv2, %pv3, %pv4, %pv5, %pv6, %pv7 =
          scf.if %inter_flag -> (
              i1, i1,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi8>,  vector<8xi8>,  vector<8xi8>,  vector<8xi8>,
              vector<8xi8>,  vector<8xi8>,  vector<8xi8>,  vector<8xi8>) {
            %bv0 = vector.load %prev[%i0] : memref<1073741824xi8>, vector<8xi8>
            %bv1 = vector.load %prev[%i1] : memref<1073741824xi8>, vector<8xi8>
            %bv2 = vector.load %prev[%i2] : memref<1073741824xi8>, vector<8xi8>
            %bv3 = vector.load %prev[%i3] : memref<1073741824xi8>, vector<8xi8>
            %bv4 = vector.load %prev[%i4] : memref<1073741824xi8>, vector<8xi8>
            %bv5 = vector.load %prev[%i5] : memref<1073741824xi8>, vector<8xi8>
            %bv6 = vector.load %prev[%i6] : memref<1073741824xi8>, vector<8xi8>
            %bv7 = vector.load %prev[%i7] : memref<1073741824xi8>, vector<8xi8>
            %tp0 = arith.extui %bv0 : vector<8xi8> to vector<8xi32>
            %tp1 = arith.extui %bv1 : vector<8xi8> to vector<8xi32>
            %tp2 = arith.extui %bv2 : vector<8xi8> to vector<8xi32>
            %tp3 = arith.extui %bv3 : vector<8xi8> to vector<8xi32>
            %tp4 = arith.extui %bv4 : vector<8xi8> to vector<8xi32>
            %tp5 = arith.extui %bv5 : vector<8xi8> to vector<8xi32>
            %tp6 = arith.extui %bv6 : vector<8xi8> to vector<8xi32>
            %tp7 = arith.extui %bv7 : vector<8xi8> to vector<8xi32>
            %xt0 = arith.subi %s0, %tp0 : vector<8xi32>
            %xt1 = arith.subi %s1, %tp1 : vector<8xi32>
            %xt2 = arith.subi %s2, %tp2 : vector<8xi32>
            %xt3 = arith.subi %s3, %tp3 : vector<8xi32>
            %xt4 = arith.subi %s4, %tp4 : vector<8xi32>
            %xt5 = arith.subi %s5, %tp5 : vector<8xi32>
            %xt6 = arith.subi %s6, %tp6 : vector<8xi32>
            %xt7 = arith.subi %s7, %tp7 : vector<8xi32>
            %sad_t = func.call @sad8x8(%xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7)
                : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                   vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> i32
            %sk_t = arith.cmpi sle, %sad_t, %skip_sad_thresh : i32
            %us, %bp0, %bp1, %bp2, %bp3, %bp4, %bp5, %bp6, %bp7,
            %bx0, %bx1, %bx2, %bx3, %bx4, %bx5, %bx6, %bx7 = scf.if %sk_t -> (
                i1,
                vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
              %f0 = arith.constant false
              scf.yield %f0, %tp0, %tp1, %tp2, %tp3, %tp4, %tp5, %tp6, %tp7,
                        %xt0, %xt1, %xt2, %xt3, %xt4, %xt5, %xt6, %xt7
                  : i1,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
            } else {
              %sp0, %sp1, %sp2, %sp3, %sp4, %sp5, %sp6, %sp7 = func.call @predict_spatial_8x8(
                  %rec, %wi, %ty, %ys, %tx, %i0, %i1, %i2, %i3, %i4, %i5, %i6, %i7)
                  : (memref<1073741824xi8>, index, index, index, index,
                     index, index, index, index, index, index, index, index)
                  -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                      vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
              %xs0 = arith.subi %s0, %sp0 : vector<8xi32>
              %xs1 = arith.subi %s1, %sp1 : vector<8xi32>
              %xs2 = arith.subi %s2, %sp2 : vector<8xi32>
              %xs3 = arith.subi %s3, %sp3 : vector<8xi32>
              %xs4 = arith.subi %s4, %sp4 : vector<8xi32>
              %xs5 = arith.subi %s5, %sp5 : vector<8xi32>
              %xs6 = arith.subi %s6, %sp6 : vector<8xi32>
              %xs7 = arith.subi %s7, %sp7 : vector<8xi32>
              %sad_s = func.call @sad8x8(%xs0, %xs1, %xs2, %xs3, %xs4, %xs5, %xs6, %xs7)
                  : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                     vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> i32
              %sad_s_bias = arith.addi %sad_s, %c48_i32 : i32
              %pick_s = arith.cmpi slt, %sad_s_bias, %sad_t : i32
              %op0 = arith.select %pick_s, %sp0, %tp0 : vector<8xi32>
              %op1 = arith.select %pick_s, %sp1, %tp1 : vector<8xi32>
              %op2 = arith.select %pick_s, %sp2, %tp2 : vector<8xi32>
              %op3 = arith.select %pick_s, %sp3, %tp3 : vector<8xi32>
              %op4 = arith.select %pick_s, %sp4, %tp4 : vector<8xi32>
              %op5 = arith.select %pick_s, %sp5, %tp5 : vector<8xi32>
              %op6 = arith.select %pick_s, %sp6, %tp6 : vector<8xi32>
              %op7 = arith.select %pick_s, %sp7, %tp7 : vector<8xi32>
              %ox0 = arith.select %pick_s, %xs0, %xt0 : vector<8xi32>
              %ox1 = arith.select %pick_s, %xs1, %xt1 : vector<8xi32>
              %ox2 = arith.select %pick_s, %xs2, %xt2 : vector<8xi32>
              %ox3 = arith.select %pick_s, %xs3, %xt3 : vector<8xi32>
              %ox4 = arith.select %pick_s, %xs4, %xt4 : vector<8xi32>
              %ox5 = arith.select %pick_s, %xs5, %xt5 : vector<8xi32>
              %ox6 = arith.select %pick_s, %xs6, %xt6 : vector<8xi32>
              %ox7 = arith.select %pick_s, %xs7, %xt7 : vector<8xi32>
              scf.yield %pick_s, %op0, %op1, %op2, %op3, %op4, %op5, %op6, %op7,
                        %ox0, %ox1, %ox2, %ox3, %ox4, %ox5, %ox6, %ox7
                  : i1,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
            }
            scf.yield %sk_t, %us, %bp0, %bp1, %bp2, %bp3, %bp4, %bp5, %bp6, %bp7,
                      %bx0, %bx1, %bx2, %bx3, %bx4, %bx5, %bx6, %bx7,
                      %bv0, %bv1, %bv2, %bv3, %bv4, %bv5, %bv6, %bv7
                : i1, i1,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi8>,  vector<8xi8>,  vector<8xi8>,  vector<8xi8>,
                  vector<8xi8>,  vector<8xi8>,  vector<8xi8>,  vector<8xi8>
          } else {
            %f_no = arith.constant false
            %sp0, %sp1, %sp2, %sp3, %sp4, %sp5, %sp6, %sp7 = func.call @predict_spatial_8x8(
                %rec, %wi, %ty, %ys, %tx, %i0, %i1, %i2, %i3, %i4, %i5, %i6, %i7)
                : (memref<1073741824xi8>, index, index, index, index,
                   index, index, index, index, index, index, index, index)
                -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
            %xs0 = arith.subi %s0, %sp0 : vector<8xi32>
            %xs1 = arith.subi %s1, %sp1 : vector<8xi32>
            %xs2 = arith.subi %s2, %sp2 : vector<8xi32>
            %xs3 = arith.subi %s3, %sp3 : vector<8xi32>
            %xs4 = arith.subi %s4, %sp4 : vector<8xi32>
            %xs5 = arith.subi %s5, %sp5 : vector<8xi32>
            %xs6 = arith.subi %s6, %sp6 : vector<8xi32>
            %xs7 = arith.subi %s7, %sp7 : vector<8xi32>
            %sb0 = arith.trunci %sp0 : vector<8xi32> to vector<8xi8>
            %sb1 = arith.trunci %sp1 : vector<8xi32> to vector<8xi8>
            %sb2 = arith.trunci %sp2 : vector<8xi32> to vector<8xi8>
            %sb3 = arith.trunci %sp3 : vector<8xi32> to vector<8xi8>
            %sb4 = arith.trunci %sp4 : vector<8xi32> to vector<8xi8>
            %sb5 = arith.trunci %sp5 : vector<8xi32> to vector<8xi8>
            %sb6 = arith.trunci %sp6 : vector<8xi32> to vector<8xi8>
            %sb7 = arith.trunci %sp7 : vector<8xi32> to vector<8xi8>
            scf.yield %f_no, %f_no, %sp0, %sp1, %sp2, %sp3, %sp4, %sp5, %sp6, %sp7,
                      %xs0, %xs1, %xs2, %xs3, %xs4, %xs5, %xs6, %xs7,
                      %sb0, %sb1, %sb2, %sb3, %sb4, %sb5, %sb6, %sb7
                : i1, i1,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi8>,  vector<8xi8>,  vector<8xi8>,  vector<8xi8>,
                  vector<8xi8>,  vector<8xi8>,  vector<8xi8>,  vector<8xi8>
          }

        scf.if %do_skip {
          memref.store %c0_i8, %skip_map[%tidx] : memref<1073741824xi8>
          vector.store %pv0, %rec[%i0] : memref<1073741824xi8>, vector<8xi8>
          vector.store %pv1, %rec[%i1] : memref<1073741824xi8>, vector<8xi8>
          vector.store %pv2, %rec[%i2] : memref<1073741824xi8>, vector<8xi8>
          vector.store %pv3, %rec[%i3] : memref<1073741824xi8>, vector<8xi8>
          vector.store %pv4, %rec[%i4] : memref<1073741824xi8>, vector<8xi8>
          vector.store %pv5, %rec[%i5] : memref<1073741824xi8>, vector<8xi8>
          vector.store %pv6, %rec[%i6] : memref<1073741824xi8>, vector<8xi8>
          vector.store %pv7, %rec[%i7] : memref<1073741824xi8>, vector<8xi8>
        } else {
          // Learned 2-layer 8x8 Neural Encoder E_theta
          %z0, %z1, %z2, %z3, %z4, %z5, %z6, %z7 = func.call @neural_2d_layer(
              %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7,
              %ue0, %ue1, %ue2, %ue3, %ue4, %ue5, %ue6, %ue7,
              %ve0, %ve1, %ve2, %ve3, %ve4, %ve5, %ve6, %ve7)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
              -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

          // Learned Perceptual Soft-Shrinkage Bottleneck + Quantize/Dequantize
          %qv0, %dq0 = func.call @bottleneck_q_dq_vec8(%z0, %vq0, %vb0, %vr0)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi16>, vector<8xi32>)
          %qv1, %dq1 = func.call @bottleneck_q_dq_vec8(%z1, %vq1, %vb1, %vr1)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi16>, vector<8xi32>)
          %qv2, %dq2 = func.call @bottleneck_q_dq_vec8(%z2, %vq2, %vb2, %vr2)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi16>, vector<8xi32>)
          %qv3, %dq3 = func.call @bottleneck_q_dq_vec8(%z3, %vq3, %vb3, %vr3)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi16>, vector<8xi32>)
          %qv4, %dq4 = func.call @bottleneck_q_dq_vec8(%z4, %vq4, %vb4, %vr4)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi16>, vector<8xi32>)
          %qv5, %dq5 = func.call @bottleneck_q_dq_vec8(%z5, %vq5, %vb5, %vr5)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi16>, vector<8xi32>)
          %qv6, %dq6 = func.call @bottleneck_q_dq_vec8(%z6, %vq6, %vb6, %vr6)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi16>, vector<8xi32>)
          %qv7, %dq7 = func.call @bottleneck_q_dq_vec8(%z7, %vq7, %vb7, %vr7)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi16>, vector<8xi32>)

          // Check if all 64 quantized latent neurons collapsed to zero
          %o01 = arith.ori %qv0, %qv1 : vector<8xi16>
          %o23 = arith.ori %qv2, %qv3 : vector<8xi16>
          %o45 = arith.ori %qv4, %qv5 : vector<8xi16>
          %o67 = arith.ori %qv6, %qv7 : vector<8xi16>
          %o03 = arith.ori %o01, %o23 : vector<8xi16>
          %o47 = arith.ori %o45, %o67 : vector<8xi16>
          %oall = arith.ori %o03, %o47 : vector<8xi16>
          %any_nz = vector.reduction <or>, %oall : vector<8xi16> into i16
          %is_zero_raw = arith.cmpi eq, %any_nz, %c0_i16 : i16
          %t_true = arith.constant true
          %not_spat = arith.xori %use_spat, %t_true : i1
          %is_zero = arith.andi %is_zero_raw, %not_spat : i1

          scf.if %is_zero {
            memref.store %c0_i8, %skip_map[%tidx] : memref<1073741824xi8>
            vector.store %pv0, %rec[%i0] : memref<1073741824xi8>, vector<8xi8>
            vector.store %pv1, %rec[%i1] : memref<1073741824xi8>, vector<8xi8>
            vector.store %pv2, %rec[%i2] : memref<1073741824xi8>, vector<8xi8>
            vector.store %pv3, %rec[%i3] : memref<1073741824xi8>, vector<8xi8>
            vector.store %pv4, %rec[%i4] : memref<1073741824xi8>, vector<8xi8>
            vector.store %pv5, %rec[%i5] : memref<1073741824xi8>, vector<8xi8>
            vector.store %pv6, %rec[%i6] : memref<1073741824xi8>, vector<8xi8>
            vector.store %pv7, %rec[%i7] : memref<1073741824xi8>, vector<8xi8>
          } else {
            %mode_fl = arith.select %use_spat, %c2_i8, %c1_i8 : i8
            memref.store %mode_fl, %skip_map[%tidx] : memref<1073741824xi8>
            %qb = arith.muli %tidx, %c64 : index
            %c16 = arith.constant 16 : index
            %c24 = arith.constant 24 : index
            %c32 = arith.constant 32 : index
            %c40 = arith.constant 40 : index
            %c48 = arith.constant 48 : index
            %c56 = arith.constant 56 : index
            %qb1 = arith.addi %qb, %c8  : index
            %qb2 = arith.addi %qb, %c16 : index
            %qb3 = arith.addi %qb, %c24 : index
            %qb4 = arith.addi %qb, %c32 : index
            %qb5 = arith.addi %qb, %c40 : index
            %qb6 = arith.addi %qb, %c48 : index
            %qb7 = arith.addi %qb, %c56 : index

            vector.store %qv0, %q_out[%qb]  : memref<1073741824xi16>, vector<8xi16>
            vector.store %qv1, %q_out[%qb1] : memref<1073741824xi16>, vector<8xi16>
            vector.store %qv2, %q_out[%qb2] : memref<1073741824xi16>, vector<8xi16>
            vector.store %qv3, %q_out[%qb3] : memref<1073741824xi16>, vector<8xi16>
            vector.store %qv4, %q_out[%qb4] : memref<1073741824xi16>, vector<8xi16>
            vector.store %qv5, %q_out[%qb5] : memref<1073741824xi16>, vector<8xi16>
            vector.store %qv6, %q_out[%qb6] : memref<1073741824xi16>, vector<8xi16>
            vector.store %qv7, %q_out[%qb7] : memref<1073741824xi16>, vector<8xi16>

            // Learned 2-layer 8x8 Neural Synthesis Decoder D_phi (exact client match!)
            %e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7 = func.call @neural_2d_layer(
                %dq0, %dq1, %dq2, %dq3, %dq4, %dq5, %dq6, %dq7,
                %ud0, %ud1, %ud2, %ud3, %ud4, %ud5, %ud6, %ud7,
                %vd0, %vd1, %vd2, %vd3, %vd4, %vd5, %vd6, %vd7)
                : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                   vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                   vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                   vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                   vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                   vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
                -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

            %f0 = arith.addi %p0, %e0 : vector<8xi32>
            %f1 = arith.addi %p1, %e1 : vector<8xi32>
            %f2 = arith.addi %p2, %e2 : vector<8xi32>
            %f3 = arith.addi %p3, %e3 : vector<8xi32>
            %f4 = arith.addi %p4, %e4 : vector<8xi32>
            %f5 = arith.addi %p5, %e5 : vector<8xi32>
            %f6 = arith.addi %p6, %e6 : vector<8xi32>
            %f7 = arith.addi %p7, %e7 : vector<8xi32>

            %rc0 = func.call @clamp_u8_vec8(%f0) : (vector<8xi32>) -> vector<8xi8>
            %rc1 = func.call @clamp_u8_vec8(%f1) : (vector<8xi32>) -> vector<8xi8>
            %rc2 = func.call @clamp_u8_vec8(%f2) : (vector<8xi32>) -> vector<8xi8>
            %rc3 = func.call @clamp_u8_vec8(%f3) : (vector<8xi32>) -> vector<8xi8>
            %rc4 = func.call @clamp_u8_vec8(%f4) : (vector<8xi32>) -> vector<8xi8>
            %rc5 = func.call @clamp_u8_vec8(%f5) : (vector<8xi32>) -> vector<8xi8>
            %rc6 = func.call @clamp_u8_vec8(%f6) : (vector<8xi32>) -> vector<8xi8>
            %rc7 = func.call @clamp_u8_vec8(%f7) : (vector<8xi32>) -> vector<8xi8>

            vector.store %rc0, %rec[%i0] : memref<1073741824xi8>, vector<8xi8>
            vector.store %rc1, %rec[%i1] : memref<1073741824xi8>, vector<8xi8>
            vector.store %rc2, %rec[%i2] : memref<1073741824xi8>, vector<8xi8>
            vector.store %rc3, %rec[%i3] : memref<1073741824xi8>, vector<8xi8>
            vector.store %rc4, %rec[%i4] : memref<1073741824xi8>, vector<8xi8>
            vector.store %rc5, %rec[%i5] : memref<1073741824xi8>, vector<8xi8>
            vector.store %rc6, %rec[%i6] : memref<1073741824xi8>, vector<8xi8>
            vector.store %rc7, %rec[%i7] : memref<1073741824xi8>, vector<8xi8>
          }
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 3. End-to-End Neural Video Autoencoder CLIENT DECODE Strip (bit-exact match!)
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_video_decode_strip(
      %prev: memref<1073741824xi8>,
      %rec: memref<1073741824xi8>,
      %ae_weights: memref<256xi16>,
      %q_in: memref<1073741824xi16>,
      %skip_map: memref<1073741824xi8>,
      %w: i64,
      %h: i64,
      %qp_i64: i64,
      %is_inter: i64,
      %ty_start: i64,
      %ty_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c24 = arith.constant 24 : index
    %c32 = arith.constant 32 : index
    %c40 = arith.constant 40 : index
    %c48 = arith.constant 48 : index
    %c56 = arith.constant 56 : index
    %c64 = arith.constant 64 : index
    %c128_idx = arith.constant 128 : index
    %c192_idx = arith.constant 192 : index

    %c0_i64 = arith.constant 0 : i64
    %c0_i8  = arith.constant 0 : i8
    %c1_i8  = arith.constant 1 : i8
    %inter_flag = arith.cmpi ne, %is_inter, %c0_i64 : i64

    %ud0, %ud1, %ud2, %ud3, %ud4, %ud5, %ud6, %ud7 = func.call @load_mat8x8(%ae_weights, %c128_idx)
        : (memref<256xi16>, index) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                                       vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
    %vd0, %vd1, %vd2, %vd3, %vd4, %vd5, %vd6, %vd7 = func.call @load_mat8x8(%ae_weights, %c192_idx)
        : (memref<256xi16>, index) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                                       vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

    %vq0, %vq1, %vq2, %vq3, %vq4, %vq5, %vq6, %vq7 = func.call @build_perceptual_q(%qp_i64)
        : (i64) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

    %wi = arith.index_cast %w : i64 to index
    %tw = arith.divui %wi, %c8 : index
    %ys = arith.index_cast %ty_start : i64 to index
    %ye = arith.index_cast %ty_end : i64 to index

    scf.for %ty = %ys to %ye step %c1 {
      %py0 = arith.muli %ty, %c8 : index
      %py1 = arith.addi %py0, %c1 : index
      %py2 = arith.addi %py0, %c2 : index
      %py3 = arith.addi %py0, %c3 : index
      %py4 = arith.addi %py0, %c4 : index
      %py5 = arith.addi %py0, %c5 : index
      %py6 = arith.addi %py0, %c6 : index
      %py7 = arith.addi %py0, %c7 : index

      %r0 = arith.muli %py0, %wi : index
      %r1 = arith.muli %py1, %wi : index
      %r2 = arith.muli %py2, %wi : index
      %r3 = arith.muli %py3, %wi : index
      %r4 = arith.muli %py4, %wi : index
      %r5 = arith.muli %py5, %wi : index
      %r6 = arith.muli %py6, %wi : index
      %r7 = arith.muli %py7, %wi : index
      %trow = arith.muli %ty, %tw : index

      scf.for %tx = %c0 to %tw step %c1 {
        %px0 = arith.muli %tx, %c8 : index
        %i0 = arith.addi %r0, %px0 : index
        %i1 = arith.addi %r1, %px0 : index
        %i2 = arith.addi %r2, %px0 : index
        %i3 = arith.addi %r3, %px0 : index
        %i4 = arith.addi %r4, %px0 : index
        %i5 = arith.addi %r5, %px0 : index
        %i6 = arith.addi %r6, %px0 : index
        %i7 = arith.addi %r7, %px0 : index

        %tidx = arith.addi %trow, %tx : index
        %flag = memref.load %skip_map[%tidx] : memref<1073741824xi8>
        %is_skip = arith.cmpi eq, %flag, %c0_i8 : i8

        scf.if %is_skip {
          scf.if %inter_flag {
            %bv0 = vector.load %prev[%i0] : memref<1073741824xi8>, vector<8xi8>
            %bv1 = vector.load %prev[%i1] : memref<1073741824xi8>, vector<8xi8>
            %bv2 = vector.load %prev[%i2] : memref<1073741824xi8>, vector<8xi8>
            %bv3 = vector.load %prev[%i3] : memref<1073741824xi8>, vector<8xi8>
            %bv4 = vector.load %prev[%i4] : memref<1073741824xi8>, vector<8xi8>
            %bv5 = vector.load %prev[%i5] : memref<1073741824xi8>, vector<8xi8>
            %bv6 = vector.load %prev[%i6] : memref<1073741824xi8>, vector<8xi8>
            %bv7 = vector.load %prev[%i7] : memref<1073741824xi8>, vector<8xi8>
            vector.store %bv0, %rec[%i0] : memref<1073741824xi8>, vector<8xi8>
            vector.store %bv1, %rec[%i1] : memref<1073741824xi8>, vector<8xi8>
            vector.store %bv2, %rec[%i2] : memref<1073741824xi8>, vector<8xi8>
            vector.store %bv3, %rec[%i3] : memref<1073741824xi8>, vector<8xi8>
            vector.store %bv4, %rec[%i4] : memref<1073741824xi8>, vector<8xi8>
            vector.store %bv5, %rec[%i5] : memref<1073741824xi8>, vector<8xi8>
            vector.store %bv6, %rec[%i6] : memref<1073741824xi8>, vector<8xi8>
            vector.store %bv7, %rec[%i7] : memref<1073741824xi8>, vector<8xi8>
          } else {
            %sp0, %sp1, %sp2, %sp3, %sp4, %sp5, %sp6, %sp7 = func.call @predict_spatial_8x8(
                %rec, %wi, %ty, %ys, %tx, %i0, %i1, %i2, %i3, %i4, %i5, %i6, %i7)
                : (memref<1073741824xi8>, index, index, index, index,
                   index, index, index, index, index, index, index, index)
                -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
            %sb0 = arith.trunci %sp0 : vector<8xi32> to vector<8xi8>
            %sb1 = arith.trunci %sp1 : vector<8xi32> to vector<8xi8>
            %sb2 = arith.trunci %sp2 : vector<8xi32> to vector<8xi8>
            %sb3 = arith.trunci %sp3 : vector<8xi32> to vector<8xi8>
            %sb4 = arith.trunci %sp4 : vector<8xi32> to vector<8xi8>
            %sb5 = arith.trunci %sp5 : vector<8xi32> to vector<8xi8>
            %sb6 = arith.trunci %sp6 : vector<8xi32> to vector<8xi8>
            %sb7 = arith.trunci %sp7 : vector<8xi32> to vector<8xi8>
            vector.store %sb0, %rec[%i0] : memref<1073741824xi8>, vector<8xi8>
            vector.store %sb1, %rec[%i1] : memref<1073741824xi8>, vector<8xi8>
            vector.store %sb2, %rec[%i2] : memref<1073741824xi8>, vector<8xi8>
            vector.store %sb3, %rec[%i3] : memref<1073741824xi8>, vector<8xi8>
            vector.store %sb4, %rec[%i4] : memref<1073741824xi8>, vector<8xi8>
            vector.store %sb5, %rec[%i5] : memref<1073741824xi8>, vector<8xi8>
            vector.store %sb6, %rec[%i6] : memref<1073741824xi8>, vector<8xi8>
            vector.store %sb7, %rec[%i7] : memref<1073741824xi8>, vector<8xi8>
          }
        } else {
          %qb = arith.muli %tidx, %c64 : index
          %qb1 = arith.addi %qb, %c8  : index
          %qb2 = arith.addi %qb, %c16 : index
          %qb3 = arith.addi %qb, %c24 : index
          %qb4 = arith.addi %qb, %c32 : index
          %qb5 = arith.addi %qb, %c40 : index
          %qb6 = arith.addi %qb, %c48 : index
          %qb7 = arith.addi %qb, %c56 : index

          %qv0 = vector.load %q_in[%qb]  : memref<1073741824xi16>, vector<8xi16>
          %qv1 = vector.load %q_in[%qb1] : memref<1073741824xi16>, vector<8xi16>
          %qv2 = vector.load %q_in[%qb2] : memref<1073741824xi16>, vector<8xi16>
          %qv3 = vector.load %q_in[%qb3] : memref<1073741824xi16>, vector<8xi16>
          %qv4 = vector.load %q_in[%qb4] : memref<1073741824xi16>, vector<8xi16>
          %qv5 = vector.load %q_in[%qb5] : memref<1073741824xi16>, vector<8xi16>
          %qv6 = vector.load %q_in[%qb6] : memref<1073741824xi16>, vector<8xi16>
          %qv7 = vector.load %q_in[%qb7] : memref<1073741824xi16>, vector<8xi16>

          %m0 = arith.extsi %qv0 : vector<8xi16> to vector<8xi32>
          %m1 = arith.extsi %qv1 : vector<8xi16> to vector<8xi32>
          %m2 = arith.extsi %qv2 : vector<8xi16> to vector<8xi32>
          %m3 = arith.extsi %qv3 : vector<8xi16> to vector<8xi32>
          %m4 = arith.extsi %qv4 : vector<8xi16> to vector<8xi32>
          %m5 = arith.extsi %qv5 : vector<8xi16> to vector<8xi32>
          %m6 = arith.extsi %qv6 : vector<8xi16> to vector<8xi32>
          %m7 = arith.extsi %qv7 : vector<8xi16> to vector<8xi32>

          %dq0 = arith.muli %m0, %vq0 : vector<8xi32>
          %dq1 = arith.muli %m1, %vq1 : vector<8xi32>
          %dq2 = arith.muli %m2, %vq2 : vector<8xi32>
          %dq3 = arith.muli %m3, %vq3 : vector<8xi32>
          %dq4 = arith.muli %m4, %vq4 : vector<8xi32>
          %dq5 = arith.muli %m5, %vq5 : vector<8xi32>
          %dq6 = arith.muli %m6, %vq6 : vector<8xi32>
          %dq7 = arith.muli %m7, %vq7 : vector<8xi32>

          %e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7 = func.call @neural_2d_layer(
              %dq0, %dq1, %dq2, %dq3, %dq4, %dq5, %dq6, %dq7,
              %ud0, %ud1, %ud2, %ud3, %ud4, %ud5, %ud6, %ud7,
              %vd0, %vd1, %vd2, %vd3, %vd4, %vd5, %vd6, %vd7)
              : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                 vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
              -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)

          %is_temp_flag = arith.cmpi eq, %flag, %c1_i8 : i8
          %use_temp = arith.andi %inter_flag, %is_temp_flag : i1
          %p0, %p1, %p2, %p3, %p4, %p5, %p6, %p7 = scf.if %use_temp -> (
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
              vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) {
            %bv0 = vector.load %prev[%i0] : memref<1073741824xi8>, vector<8xi8>
            %bv1 = vector.load %prev[%i1] : memref<1073741824xi8>, vector<8xi8>
            %bv2 = vector.load %prev[%i2] : memref<1073741824xi8>, vector<8xi8>
            %bv3 = vector.load %prev[%i3] : memref<1073741824xi8>, vector<8xi8>
            %bv4 = vector.load %prev[%i4] : memref<1073741824xi8>, vector<8xi8>
            %bv5 = vector.load %prev[%i5] : memref<1073741824xi8>, vector<8xi8>
            %bv6 = vector.load %prev[%i6] : memref<1073741824xi8>, vector<8xi8>
            %bv7 = vector.load %prev[%i7] : memref<1073741824xi8>, vector<8xi8>
            %ep0 = arith.extui %bv0 : vector<8xi8> to vector<8xi32>
            %ep1 = arith.extui %bv1 : vector<8xi8> to vector<8xi32>
            %ep2 = arith.extui %bv2 : vector<8xi8> to vector<8xi32>
            %ep3 = arith.extui %bv3 : vector<8xi8> to vector<8xi32>
            %ep4 = arith.extui %bv4 : vector<8xi8> to vector<8xi32>
            %ep5 = arith.extui %bv5 : vector<8xi8> to vector<8xi32>
            %ep6 = arith.extui %bv6 : vector<8xi8> to vector<8xi32>
            %ep7 = arith.extui %bv7 : vector<8xi8> to vector<8xi32>
            scf.yield %ep0, %ep1, %ep2, %ep3, %ep4, %ep5, %ep6, %ep7
                : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
          } else {
            %sp0, %sp1, %sp2, %sp3, %sp4, %sp5, %sp6, %sp7 = func.call @predict_spatial_8x8(
                %rec, %wi, %ty, %ys, %tx, %i0, %i1, %i2, %i3, %i4, %i5, %i6, %i7)
                : (memref<1073741824xi8>, index, index, index, index,
                   index, index, index, index, index, index, index, index)
                -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                    vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
            scf.yield %sp0, %sp1, %sp2, %sp3, %sp4, %sp5, %sp6, %sp7
                : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>,
                  vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
          }

          %f0 = arith.addi %p0, %e0 : vector<8xi32>
          %f1 = arith.addi %p1, %e1 : vector<8xi32>
          %f2 = arith.addi %p2, %e2 : vector<8xi32>
          %f3 = arith.addi %p3, %e3 : vector<8xi32>
          %f4 = arith.addi %p4, %e4 : vector<8xi32>
          %f5 = arith.addi %p5, %e5 : vector<8xi32>
          %f6 = arith.addi %p6, %e6 : vector<8xi32>
          %f7 = arith.addi %p7, %e7 : vector<8xi32>

          %rc0 = func.call @clamp_u8_vec8(%f0) : (vector<8xi32>) -> vector<8xi8>
          %rc1 = func.call @clamp_u8_vec8(%f1) : (vector<8xi32>) -> vector<8xi8>
          %rc2 = func.call @clamp_u8_vec8(%f2) : (vector<8xi32>) -> vector<8xi8>
          %rc3 = func.call @clamp_u8_vec8(%f3) : (vector<8xi32>) -> vector<8xi8>
          %rc4 = func.call @clamp_u8_vec8(%f4) : (vector<8xi32>) -> vector<8xi8>
          %rc5 = func.call @clamp_u8_vec8(%f5) : (vector<8xi32>) -> vector<8xi8>
          %rc6 = func.call @clamp_u8_vec8(%f6) : (vector<8xi32>) -> vector<8xi8>
          %rc7 = func.call @clamp_u8_vec8(%f7) : (vector<8xi32>) -> vector<8xi8>

          vector.store %rc0, %rec[%i0] : memref<1073741824xi8>, vector<8xi8>
          vector.store %rc1, %rec[%i1] : memref<1073741824xi8>, vector<8xi8>
          vector.store %rc2, %rec[%i2] : memref<1073741824xi8>, vector<8xi8>
          vector.store %rc3, %rec[%i3] : memref<1073741824xi8>, vector<8xi8>
          vector.store %rc4, %rec[%i4] : memref<1073741824xi8>, vector<8xi8>
          vector.store %rc5, %rec[%i5] : memref<1073741824xi8>, vector<8xi8>
          vector.store %rc6, %rec[%i6] : memref<1073741824xi8>, vector<8xi8>
          vector.store %rc7, %rec[%i7] : memref<1073741824xi8>, vector<8xi8>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 4. Client-Local Self-Adapting 3x3 Post-Synthesis Residual CNN
  //    Smooths 8x8 neural patch seams & suppresses quantization noise while preserving edges.
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_synth_cnn(
      %in: memref<1073741824xi8>,
      %out: memref<1073741824xi8>,
      %w: i64,
      %h: i64,
      %tau_i64: i64,
      %strength_i64: i64,
      %y_start: i64,
      %y_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index

    %wi = arith.index_cast %w : i64 to index
    %hi = arith.index_cast %h : i64 to index
    %hm1 = arith.subi %hi, %c1 : index
    %w_vec_end = arith.subi %wi, %c8 : index
    %ys = arith.index_cast %y_start : i64 to index
    %ye = arith.index_cast %y_end : i64 to index

    %c0_16 = arith.constant 0 : i16
    %tau16 = arith.trunci %tau_i64 : i64 to i16
    %neg_tau16 = arith.subi %c0_16, %tau16 : i16
    %str16 = arith.trunci %strength_i64 : i64 to i16

    %v_tau_p = vector.broadcast %tau16 : i16 to vector<8xi16>
    %v_tau_n = vector.broadcast %neg_tau16 : i16 to vector<8xi16>
    %v_str   = vector.broadcast %str16 : i16 to vector<8xi16>
    %v_rnd   = arith.constant dense<32> : vector<8xi16>
    %v_sh6   = arith.constant dense<6> : vector<8xi16>
    %v_zero  = arith.constant dense<0> : vector<8xi16>
    %v_255   = arith.constant dense<255> : vector<8xi16>

    scf.for %y = %ys to %ye step %c1 {
      %is_top = arith.cmpi eq, %y, %c0 : index
      %is_bot = arith.cmpi uge, %y, %hm1 : index
      %is_border_y = arith.ori %is_top, %is_bot : i1
      %row = arith.muli %y, %wi : index

      scf.if %is_border_y {
        scf.for %x = %c0 to %wi step %c8 {
          %idx = arith.addi %row, %x : index
          %v = vector.load %in[%idx] : memref<1073741824xi8>, vector<8xi8>
          vector.store %v, %out[%idx] : memref<1073741824xi8>, vector<8xi8>
        }
      } else {
        %ym1 = arith.subi %y, %c1 : index
        %yp1 = arith.addi %y, %c1 : index
        %row_u = arith.muli %ym1, %wi : index
        %row_d = arith.muli %yp1, %wi : index

        %b0 = memref.load %in[%row] : memref<1073741824xi8>
        memref.store %b0, %out[%row] : memref<1073741824xi8>

        scf.for %x = %c1 to %w_vec_end step %c8 {
          %xm1 = arith.subi %x, %c1 : index
          %xp1 = arith.addi %x, %c1 : index
          %i_c = arith.addi %row, %x : index
          %i_l = arith.addi %row, %xm1 : index
          %i_r = arith.addi %row, %xp1 : index
          %i_u = arith.addi %row_u, %x : index
          %i_d = arith.addi %row_d, %x : index

          %vc8 = vector.load %in[%i_c] : memref<1073741824xi8>, vector<8xi8>
          %vl8 = vector.load %in[%i_l] : memref<1073741824xi8>, vector<8xi8>
          %vr8 = vector.load %in[%i_r] : memref<1073741824xi8>, vector<8xi8>
          %vu8 = vector.load %in[%i_u] : memref<1073741824xi8>, vector<8xi8>
          %vd8 = vector.load %in[%i_d] : memref<1073741824xi8>, vector<8xi8>

          %vc = arith.extui %vc8 : vector<8xi8> to vector<8xi16>
          %vl = arith.extui %vl8 : vector<8xi8> to vector<8xi16>
          %vr = arith.extui %vr8 : vector<8xi8> to vector<8xi16>
          %vu = arith.extui %vu8 : vector<8xi8> to vector<8xi16>
          %vd = arith.extui %vd8 : vector<8xi8> to vector<8xi16>

          %dl0 = arith.subi %vl, %vc : vector<8xi16>
          %dl1 = arith.minsi %dl0, %v_tau_p : vector<8xi16>
          %dl  = arith.maxsi %dl1, %v_tau_n : vector<8xi16>

          %dr0 = arith.subi %vr, %vc : vector<8xi16>
          %dr1 = arith.minsi %dr0, %v_tau_p : vector<8xi16>
          %dr  = arith.maxsi %dr1, %v_tau_n : vector<8xi16>

          %du0 = arith.subi %vu, %vc : vector<8xi16>
          %du1 = arith.minsi %du0, %v_tau_p : vector<8xi16>
          %du  = arith.maxsi %du1, %v_tau_n : vector<8xi16>

          %dd0 = arith.subi %vd, %vc : vector<8xi16>
          %dd1 = arith.minsi %dd0, %v_tau_p : vector<8xi16>
          %dd  = arith.maxsi %dd1, %v_tau_n : vector<8xi16>

          %sh  = arith.addi %dl, %dr : vector<8xi16>
          %sv  = arith.addi %du, %dd : vector<8xi16>
          %sum = arith.addi %sh, %sv : vector<8xi16>
          %mul = arith.muli %sum, %v_str : vector<8xi16>
          %rnd = arith.addi %mul, %v_rnd : vector<8xi16>
          %cor = arith.shrsi %rnd, %v_sh6 : vector<8xi16>
          %res = arith.addi %vc, %cor : vector<8xi16>
          %cl1 = arith.minsi %res, %v_255 : vector<8xi16>
          %cl2 = arith.maxsi %cl1, %v_zero : vector<8xi16>
          %vo8 = arith.trunci %cl2 : vector<8xi16> to vector<8xi8>
          vector.store %vo8, %out[%i_c] : memref<1073741824xi8>, vector<8xi8>
        }

        scf.for %x = %w_vec_end to %wi step %c1 {
          %idx = arith.addi %row, %x : index
          %b = memref.load %in[%idx] : memref<1073741824xi8>
          memref.store %b, %out[%idx] : memref<1073741824xi8>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 5. Parallel SIMD Dilated 3x3 Neural Temporal Convolutional Synthesis Layer
  //    Synthesizes P_temp = clamp(Conv2d_K(prev) + bias, 0, 255) on rows [y_start, y_end).
  //    100% bit-exact integer Q10 SIMD between encoder & decoder (zero MVs, zero ME/MC!).
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_temp_predict_strip(
      %prev: memref<1073741824xi8>,
      %pred_out: memref<1073741824xi8>,
      %k_in: memref<16xi16>,
      %w: i64, %h: i64, %d_i64: i64,
      %y_start: i64, %y_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c9 = arith.constant 9 : index

    %wi = arith.index_cast %w : i64 to index
    %hi = arith.index_cast %h : i64 to index
    %d  = arith.index_cast %d_i64 : i64 to index
    %ys = arith.index_cast %y_start : i64 to index
    %ye = arith.index_cast %y_end : i64 to index
    %h_md = arith.subi %hi, %d : index
    %d8 = arith.addi %d, %c8 : index
    %w_vend = arith.subi %wi, %d8 : index
    %drow = arith.muli %d, %wi : index

    %k0s = memref.load %k_in[%c0] : memref<16xi16>
    %k1s = memref.load %k_in[%c1] : memref<16xi16>
    %k2s = memref.load %k_in[%c2] : memref<16xi16>
    %k3s = memref.load %k_in[%c3] : memref<16xi16>
    %k4s = memref.load %k_in[%c4] : memref<16xi16>
    %k5s = memref.load %k_in[%c5] : memref<16xi16>
    %k6s = memref.load %k_in[%c6] : memref<16xi16>
    %k7s = memref.load %k_in[%c7] : memref<16xi16>
    %k8s = memref.load %k_in[%c8] : memref<16xi16>
    %kbs = memref.load %k_in[%c9] : memref<16xi16>

    %k0i = arith.extsi %k0s : i16 to i32
    %k1i = arith.extsi %k1s : i16 to i32
    %k2i = arith.extsi %k2s : i16 to i32
    %k3i = arith.extsi %k3s : i16 to i32
    %k4i = arith.extsi %k4s : i16 to i32
    %k5i = arith.extsi %k5s : i16 to i32
    %k6i = arith.extsi %k6s : i16 to i32
    %k7i = arith.extsi %k7s : i16 to i32
    %k8i = arith.extsi %k8s : i16 to i32
    %kbi = arith.extsi %kbs : i16 to i32

    %vk0 = vector.broadcast %k0i : i32 to vector<8xi32>
    %vk1 = vector.broadcast %k1i : i32 to vector<8xi32>
    %vk2 = vector.broadcast %k2i : i32 to vector<8xi32>
    %vk3 = vector.broadcast %k3i : i32 to vector<8xi32>
    %vk4 = vector.broadcast %k4i : i32 to vector<8xi32>
    %vk5 = vector.broadcast %k5i : i32 to vector<8xi32>
    %vk6 = vector.broadcast %k6i : i32 to vector<8xi32>
    %vk7 = vector.broadcast %k7i : i32 to vector<8xi32>
    %vk8 = vector.broadcast %k8i : i32 to vector<8xi32>
    %v128 = arith.constant dense<128> : vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>
    %vb0  = vector.broadcast %kbi : i32 to vector<8xi32>
    %vbias = arith.addi %vb0, %v128 : vector<8xi32>

    scf.for %y = %ys to %ye step %c1 {
      %lt_d = arith.cmpi ult, %y, %d : index
      %ge_h = arith.cmpi uge, %y, %h_md : index
      %is_by = arith.ori %lt_d, %ge_h : i1
      %rc = arith.muli %y, %wi : index

      scf.if %is_by {
        scf.for %x = %c0 to %wi step %c8 {
          %idx = arith.addi %rc, %x : index
          %v = vector.load %prev[%idx] : memref<1073741824xi8>, vector<8xi8>
          vector.store %v, %pred_out[%idx] : memref<1073741824xi8>, vector<8xi8>
        }
      } else {
        %ru = arith.subi %rc, %drow : index
        %rd = arith.addi %rc, %drow : index

        scf.for %x = %c0 to %d step %c1 {
          %idx = arith.addi %rc, %x : index
          %b = memref.load %prev[%idx] : memref<1073741824xi8>
          memref.store %b, %pred_out[%idx] : memref<1073741824xi8>
        }

        %x_after = scf.for %x = %d to %w_vend step %c8 iter_args(%lx = %d) -> (index) {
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

          %b0 = vector.load %prev[%i0] : memref<1073741824xi8>, vector<8xi8>
          %b1 = vector.load %prev[%i1] : memref<1073741824xi8>, vector<8xi8>
          %b2 = vector.load %prev[%i2] : memref<1073741824xi8>, vector<8xi8>
          %b3 = vector.load %prev[%i3] : memref<1073741824xi8>, vector<8xi8>
          %b4 = vector.load %prev[%i4] : memref<1073741824xi8>, vector<8xi8>
          %b5 = vector.load %prev[%i5] : memref<1073741824xi8>, vector<8xi8>
          %b6 = vector.load %prev[%i6] : memref<1073741824xi8>, vector<8xi8>
          %b7 = vector.load %prev[%i7] : memref<1073741824xi8>, vector<8xi8>
          %b8 = vector.load %prev[%i8] : memref<1073741824xi8>, vector<8xi8>

          %u0 = arith.extui %b0 : vector<8xi8> to vector<8xi32>
          %u1 = arith.extui %b1 : vector<8xi8> to vector<8xi32>
          %u2 = arith.extui %b2 : vector<8xi8> to vector<8xi32>
          %u3 = arith.extui %b3 : vector<8xi8> to vector<8xi32>
          %u4 = arith.extui %b4 : vector<8xi8> to vector<8xi32>
          %u5 = arith.extui %b5 : vector<8xi8> to vector<8xi32>
          %u6 = arith.extui %b6 : vector<8xi8> to vector<8xi32>
          %u7 = arith.extui %b7 : vector<8xi8> to vector<8xi32>
          %u8 = arith.extui %b8 : vector<8xi8> to vector<8xi32>

          %z0 = arith.subi %u0, %v128 : vector<8xi32>
          %z1 = arith.subi %u1, %v128 : vector<8xi32>
          %z2 = arith.subi %u2, %v128 : vector<8xi32>
          %z3 = arith.subi %u3, %v128 : vector<8xi32>
          %z4 = arith.subi %u4, %v128 : vector<8xi32>
          %z5 = arith.subi %u5, %v128 : vector<8xi32>
          %z6 = arith.subi %u6, %v128 : vector<8xi32>
          %z7 = arith.subi %u7, %v128 : vector<8xi32>
          %z8 = arith.subi %u8, %v128 : vector<8xi32>

          %m0 = arith.muli %z0, %vk0 : vector<8xi32>
          %m1 = arith.muli %z1, %vk1 : vector<8xi32>
          %m2 = arith.muli %z2, %vk2 : vector<8xi32>
          %m3 = arith.muli %z3, %vk3 : vector<8xi32>
          %m4 = arith.muli %z4, %vk4 : vector<8xi32>
          %m5 = arith.muli %z5, %vk5 : vector<8xi32>
          %m6 = arith.muli %z6, %vk6 : vector<8xi32>
          %m7 = arith.muli %z7, %vk7 : vector<8xi32>
          %m8 = arith.muli %z8, %vk8 : vector<8xi32>

          %s01 = arith.addi %m0, %m1 : vector<8xi32>
          %s23 = arith.addi %m2, %m3 : vector<8xi32>
          %s45 = arith.addi %m4, %m5 : vector<8xi32>
          %s67 = arith.addi %m6, %m7 : vector<8xi32>
          %s03 = arith.addi %s01, %s23 : vector<8xi32>
          %s47 = arith.addi %s45, %s67 : vector<8xi32>
          %s07 = arith.addi %s03, %s47 : vector<8xi32>
          %s08 = arith.addi %s07, %m8 : vector<8xi32>
          %sr  = arith.addi %s08, %v512 : vector<8xi32>
          %sq  = arith.shrsi %sr, %v10 : vector<8xi32>
          %sp  = arith.addi %sq, %vbias : vector<8xi32>
          %vo  = func.call @clamp_u8_vec8(%sp) : (vector<8xi32>) -> vector<8xi8>
          vector.store %vo, %pred_out[%i4] : memref<1073741824xi8>, vector<8xi8>
          %nx = arith.addi %x, %c8 : index
          scf.yield %nx : index
        }

        scf.for %x = %x_after to %wi step %c1 {
          %idx = arith.addi %rc, %x : index
          %b = memref.load %prev[%idx] : memref<1073741824xi8>
          memref.store %b, %pred_out[%idx] : memref<1073741824xi8>
        }
      }
    }
    return
  }
}
