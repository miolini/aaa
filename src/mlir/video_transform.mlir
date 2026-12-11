// Adaptive Audio-visual Autoencoder (AAA) — SIMD 4x4 Orthonormal DCT-II & Perceptual Quantizer (Pure MLIR)
//
// Optimized for 4K 120 FPS @ <= 30% CPU load + High VMAF/PSNR:
//   - Architecture-agnostic 4-wide SIMD (`vector<4xi32>`, `vector<4xi8>`) compiling to NEON/AVX/RVV
//   - Zero integer divisions in inner block loop (precomputed Q16 reciprocal multiplication)
//   - Mathematical L1/SAD early-skip pre-check bypassing DCT/quant/IDCT on static/low-residual blocks
//   - VMAF/PSNR tuned perceptual frequency Q-matrix

module {
  // 4-wide SIMD 1D orthonormal DCT-II across 4 parallel lanes (vectors r0..r3)
  func.func private @dct4_vec4(
      %x0: vector<4xi32>, %x1: vector<4xi32>, %x2: vector<4xi32>, %x3: vector<4xi32>,
      %rnd: vector<4xi32>, %sh: vector<4xi32>)
      -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) {
    %c1024 = arith.constant dense<1024> : vector<4xi32>
    %c1338 = arith.constant dense<1338> : vector<4xi32>
    %c554  = arith.constant dense<554>  : vector<4xi32>

    %s03 = arith.addi %x0, %x3 : vector<4xi32>
    %s12 = arith.addi %x1, %x2 : vector<4xi32>
    %d03 = arith.subi %x0, %x3 : vector<4xi32>
    %d12 = arith.subi %x1, %x2 : vector<4xi32>

    %t0 = arith.addi %s03, %s12 : vector<4xi32>
    %t2 = arith.subi %s03, %s12 : vector<4xi32>

    %y0r = arith.muli %t0, %c1024 : vector<4xi32>
    %y0a = arith.addi %y0r, %rnd : vector<4xi32>
    %y0  = arith.shrsi %y0a, %sh : vector<4xi32>

    %y2r = arith.muli %t2, %c1024 : vector<4xi32>
    %y2a = arith.addi %y2r, %rnd : vector<4xi32>
    %y2  = arith.shrsi %y2a, %sh : vector<4xi32>

    %p1a = arith.muli %d03, %c1338 : vector<4xi32>
    %p1b = arith.muli %d12, %c554  : vector<4xi32>
    %y1r = arith.addi %p1a, %p1b : vector<4xi32>
    %y1a = arith.addi %y1r, %rnd : vector<4xi32>
    %y1  = arith.shrsi %y1a, %sh : vector<4xi32>

    %p3a = arith.muli %d03, %c554  : vector<4xi32>
    %p3b = arith.muli %d12, %c1338 : vector<4xi32>
    %y3r = arith.subi %p3a, %p3b : vector<4xi32>
    %y3a = arith.addi %y3r, %rnd : vector<4xi32>
    %y3  = arith.shrsi %y3a, %sh : vector<4xi32>

    return %y0, %y1, %y2, %y3 : vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>
  }

  // 4-wide SIMD 1D orthonormal IDCT-II across 4 parallel lanes
  func.func private @idct4_vec4(
      %y0: vector<4xi32>, %y1: vector<4xi32>, %y2: vector<4xi32>, %y3: vector<4xi32>,
      %rnd: vector<4xi32>, %sh: vector<4xi32>)
      -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) {
    %c1024 = arith.constant dense<1024> : vector<4xi32>
    %c1338 = arith.constant dense<1338> : vector<4xi32>
    %c554  = arith.constant dense<554>  : vector<4xi32>

    %e0 = arith.muli %y0, %c1024 : vector<4xi32>
    %e2 = arith.muli %y2, %c1024 : vector<4xi32>
    %even0 = arith.addi %e0, %e2 : vector<4xi32>
    %even1 = arith.subi %e0, %e2 : vector<4xi32>

    %o0a = arith.muli %y1, %c1338 : vector<4xi32>
    %o0b = arith.muli %y3, %c554  : vector<4xi32>
    %odd0 = arith.addi %o0a, %o0b : vector<4xi32>

    %o1a = arith.muli %y1, %c554  : vector<4xi32>
    %o1b = arith.muli %y3, %c1338 : vector<4xi32>
    %odd1 = arith.subi %o1a, %o1b : vector<4xi32>

    %x0r = arith.addi %even0, %odd0 : vector<4xi32>
    %x3r = arith.subi %even0, %odd0 : vector<4xi32>
    %x1r = arith.addi %even1, %odd1 : vector<4xi32>
    %x2r = arith.subi %even1, %odd1 : vector<4xi32>

    %x0a = arith.addi %x0r, %rnd : vector<4xi32>
    %x1a = arith.addi %x1r, %rnd : vector<4xi32>
    %x2a = arith.addi %x2r, %rnd : vector<4xi32>
    %x3a = arith.addi %x3r, %rnd : vector<4xi32>

    %x0 = arith.shrsi %x0a, %sh : vector<4xi32>
    %x1 = arith.shrsi %x1a, %sh : vector<4xi32>
    %x2 = arith.shrsi %x2a, %sh : vector<4xi32>
    %x3 = arith.shrsi %x3a, %sh : vector<4xi32>

    return %x0, %x1, %x2, %x3 : vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>
  }

  // 4x4 Matrix Transpose on 4 x vector<4xi32>
  func.func private @transpose4x4(
      %r0: vector<4xi32>, %r1: vector<4xi32>, %r2: vector<4xi32>, %r3: vector<4xi32>)
      -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) {
    %t0 = vector.shuffle %r0, %r1 [0, 4, 1, 5] : vector<4xi32>, vector<4xi32>
    %t1 = vector.shuffle %r0, %r1 [2, 6, 3, 7] : vector<4xi32>, vector<4xi32>
    %t2 = vector.shuffle %r2, %r3 [0, 4, 1, 5] : vector<4xi32>, vector<4xi32>
    %t3 = vector.shuffle %r2, %r3 [2, 6, 3, 7] : vector<4xi32>, vector<4xi32>

    %c0 = vector.shuffle %t0, %t2 [0, 1, 4, 5] : vector<4xi32>, vector<4xi32>
    %c1 = vector.shuffle %t0, %t2 [2, 3, 6, 7] : vector<4xi32>, vector<4xi32>
    %c2 = vector.shuffle %t1, %t3 [0, 1, 4, 5] : vector<4xi32>, vector<4xi32>
    %c3 = vector.shuffle %t1, %t3 [2, 3, 6, 7] : vector<4xi32>, vector<4xi32>
    return %c0, %c1, %c2, %c3 : vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>
  }

  // SIMD 4-wide dead-zone quantize & dequantize using precomputed Q16 reciprocal (ZERO divisions!)
  func.func private @q_dq_vec4(
      %v: vector<4xi32>, %q: vector<4xi32>, %bias: vector<4xi32>, %recip: vector<4xi32>)
      -> (vector<4xi16>, vector<4xi32>) {
    %zero = arith.constant dense<0> : vector<4xi32>
    %sh16 = arith.constant dense<16> : vector<4xi32>

    %is_neg = arith.cmpi slt, %v, %zero : vector<4xi32>
    %av = math.absi %v : vector<4xi32>
    %num = arith.addi %av, %bias : vector<4xi32>
    %prod = arith.muli %num, %recip : vector<4xi32>
    %aq = arith.shrsi %prod, %sh16 : vector<4xi32>
    %neg_aq = arith.subi %zero, %aq : vector<4xi32>
    %qv = arith.select %is_neg, %neg_aq, %aq : vector<4xi1>, vector<4xi32>
    %dq = arith.muli %qv, %q : vector<4xi32>
    %q16 = arith.trunci %qv : vector<4xi32> to vector<4xi16>
    return %q16, %dq : vector<4xi16>, vector<4xi32>
  }

  // Clamp vector<4xi32> to [0, 255] -> vector<4xi8>
  func.func private @clamp_u8_vec4(%v: vector<4xi32>) -> vector<4xi8> {
    %zero = arith.constant dense<0> : vector<4xi32>
    %c255 = arith.constant dense<255> : vector<4xi32>
    %hi = arith.minsi %v, %c255 : vector<4xi32>
    %lo = arith.maxsi %hi, %zero : vector<4xi32>
    %b = arith.trunci %lo : vector<4xi32> to vector<4xi8>
    return %b : vector<4xi8>
  }

  // ---------------------------------------------------------------------------
  // Ultra-Fast SIMD 4x4 Encode Strip (Early-Skip + SIMD DCT + Reciprocal Quant + SIMD IDCT)
  // ---------------------------------------------------------------------------
  func.func @aaa_video_encode_strip(
      %src: memref<1073741824xi8>,
      %pred: memref<1073741824xi8>,
      %rec: memref<1073741824xi8>,
      %q_out: memref<1073741824xi16>,
      %skip_map: memref<1073741824xi8>,
      %w: i64,
      %h: i64,
      %qp_i64: i64,
      %by_start: i64,
      %by_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index

    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c5_i32 = arith.constant 5 : i32
    %c7_i32 = arith.constant 7 : i32
    %c8_i32 = arith.constant 8 : i32
    %c65536 = arith.constant 65536 : i32
    %c0_i16 = arith.constant 0 : i16
    %c0_i8  = arith.constant 0 : i8
    %c1_i8  = arith.constant 1 : i8

    // VMAF/PSNR perceptual Q-matrix: fine DC/low-AC, coarser high-AC noise suppression
    %qp_raw = arith.trunci %qp_i64 : i64 to i32
    %q0 = arith.maxsi %qp_raw, %c1_i32 : i32
    %q1_m = arith.muli %q0, %c5_i32 : i32
    %q1_n = arith.addi %q1_m, %c2_i32 : i32
    %q1_d = arith.divsi %q1_n, %c4_i32 : i32
    %q1 = arith.maxsi %c1_i32, %q1_d : i32
    %q2_m = arith.muli %q0, %c7_i32 : i32
    %q2_n = arith.addi %q2_m, %c2_i32 : i32
    %q2_d = arith.divsi %q2_n, %c4_i32 : i32
    %q2 = arith.maxsi %c1_i32, %q2_d : i32
    %q3_m = arith.muli %q0, %c5_i32 : i32
    %q3_n = arith.addi %q3_m, %c1_i32 : i32
    %q3_d = arith.divsi %q3_n, %c2_i32 : i32
    %q3 = arith.maxsi %c1_i32, %q3_d : i32

    // Precompute deadzone biases (q * 3 / 8) and Q16 reciprocals ((65536 + q - 1) / q) ONCE per strip!
    %b0_m = arith.muli %q0, %c3_i32 : i32
    %b0   = arith.divsi %b0_m, %c8_i32 : i32
    %b1_m = arith.muli %q1, %c3_i32 : i32
    %b1   = arith.divsi %b1_m, %c8_i32 : i32
    %b2_m = arith.muli %q2, %c3_i32 : i32
    %b2   = arith.divsi %b2_m, %c8_i32 : i32
    %b3_m = arith.muli %q3, %c3_i32 : i32
    %b3   = arith.divsi %b3_m, %c8_i32 : i32

    %r0_n0 = arith.addi %c65536, %q0 : i32
    %r0_n  = arith.subi %r0_n0, %c1_i32 : i32
    %rec0  = arith.divsi %r0_n, %q0 : i32
    %r1_n0 = arith.addi %c65536, %q1 : i32
    %r1_n  = arith.subi %r1_n0, %c1_i32 : i32
    %rec1  = arith.divsi %r1_n, %q1 : i32
    %r2_n0 = arith.addi %c65536, %q2 : i32
    %r2_n  = arith.subi %r2_n0, %c1_i32 : i32
    %rec2  = arith.divsi %r2_n, %q2 : i32
    %r3_n0 = arith.addi %c65536, %q3 : i32
    %r3_n  = arith.subi %r3_n0, %c1_i32 : i32
    %rec3  = arith.divsi %r3_n, %q3 : i32

    // Build 4-row Q / bias / recip SIMD vectors matching matrix positions:
    // Row 0: [q0, q1, q1, q2]
    // Row 1: [q1, q1, q2, q3]
    // Row 2: [q1, q2, q3, q3]
    // Row 3: [q2, q3, q3, q3]
    %vq0 = vector.from_elements %q0, %q1, %q1, %q2 : vector<4xi32>
    %vq1 = vector.from_elements %q1, %q1, %q2, %q3 : vector<4xi32>
    %vq2 = vector.from_elements %q1, %q2, %q3, %q3 : vector<4xi32>
    %vq3 = vector.from_elements %q2, %q3, %q3, %q3 : vector<4xi32>

    %vb0 = vector.from_elements %b0, %b1, %b1, %b2 : vector<4xi32>
    %vb1 = vector.from_elements %b1, %b1, %b2, %b3 : vector<4xi32>
    %vb2 = vector.from_elements %b1, %b2, %b3, %b3 : vector<4xi32>
    %vb3 = vector.from_elements %b2, %b3, %b3, %b3 : vector<4xi32>

    %vr0 = vector.from_elements %rec0, %rec1, %rec1, %rec2 : vector<4xi32>
    %vr1 = vector.from_elements %rec1, %rec1, %rec2, %rec3 : vector<4xi32>
    %vr2 = vector.from_elements %rec1, %rec2, %rec3, %rec3 : vector<4xi32>
    %vr3 = vector.from_elements %rec2, %rec3, %rec3, %rec3 : vector<4xi32>

    // Early-skip L1 threshold: skip_sad = (q0 * 11) / 8 (exact deadzone safety margin!)
    %c11_i32 = arith.constant 11 : i32
    %sk_m = arith.muli %q0, %c11_i32 : i32
    %skip_sad_thresh = arith.divsi %sk_m, %c8_i32 : i32

    %rnd9  = arith.constant dense<256>  : vector<4xi32>
    %sh9   = arith.constant dense<9>    : vector<4xi32>
    %rnd13 = arith.constant dense<4096> : vector<4xi32>
    %sh13  = arith.constant dense<13>   : vector<4xi32>
    %vzero16 = arith.constant dense<0>  : vector<4xi16>

    %wi = arith.index_cast %w : i64 to index
    %bw = arith.divui %wi, %c4 : index
    %ys = arith.index_cast %by_start : i64 to index
    %ye = arith.index_cast %by_end : i64 to index

    scf.for %by = %ys to %ye step %c1 {
      %py0 = arith.muli %by, %c4 : index
      %py1 = arith.addi %py0, %c1 : index
      %py2 = arith.addi %py0, %c2 : index
      %py3 = arith.addi %py0, %c3 : index
      %r0 = arith.muli %py0, %wi : index
      %r1 = arith.muli %py1, %wi : index
      %r2 = arith.muli %py2, %wi : index
      %r3 = arith.muli %py3, %wi : index
      %brow = arith.muli %by, %bw : index

      scf.for %bx = %c0 to %bw step %c1 {
        %px0 = arith.muli %bx, %c4 : index
        %i0 = arith.addi %r0, %px0 : index
        %i1 = arith.addi %r1, %px0 : index
        %i2 = arith.addi %r2, %px0 : index
        %i3 = arith.addi %r3, %px0 : index

        // 4-byte SIMD loads for src & pred
        %sv0 = vector.load %src[%i0] : memref<1073741824xi8>, vector<4xi8>
        %sv1 = vector.load %src[%i1] : memref<1073741824xi8>, vector<4xi8>
        %sv2 = vector.load %src[%i2] : memref<1073741824xi8>, vector<4xi8>
        %sv3 = vector.load %src[%i3] : memref<1073741824xi8>, vector<4xi8>

        %pv0 = vector.load %pred[%i0] : memref<1073741824xi8>, vector<4xi8>
        %pv1 = vector.load %pred[%i1] : memref<1073741824xi8>, vector<4xi8>
        %pv2 = vector.load %pred[%i2] : memref<1073741824xi8>, vector<4xi8>
        %pv3 = vector.load %pred[%i3] : memref<1073741824xi8>, vector<4xi8>

        %s0 = arith.extui %sv0 : vector<4xi8> to vector<4xi32>
        %s1 = arith.extui %sv1 : vector<4xi8> to vector<4xi32>
        %s2 = arith.extui %sv2 : vector<4xi8> to vector<4xi32>
        %s3 = arith.extui %sv3 : vector<4xi8> to vector<4xi32>

        %p0 = arith.extui %pv0 : vector<4xi8> to vector<4xi32>
        %p1 = arith.extui %pv1 : vector<4xi8> to vector<4xi32>
        %p2 = arith.extui %pv2 : vector<4xi8> to vector<4xi32>
        %p3 = arith.extui %pv3 : vector<4xi8> to vector<4xi32>

        %res0 = arith.subi %s0, %p0 : vector<4xi32>
        %res1 = arith.subi %s1, %p1 : vector<4xi32>
        %res2 = arith.subi %s2, %p2 : vector<4xi32>
        %res3 = arith.subi %s3, %p3 : vector<4xi32>

        // Fast SIMD L1 SAD early-skip check (bypasses DCT/quant/IDCT on static blocks!)
        %a0 = math.absi %res0 : vector<4xi32>
        %a1 = math.absi %res1 : vector<4xi32>
        %a2 = math.absi %res2 : vector<4xi32>
        %a3 = math.absi %res3 : vector<4xi32>
        %as01 = arith.addi %a0, %a1 : vector<4xi32>
        %as23 = arith.addi %a2, %a3 : vector<4xi32>
        %asum = arith.addi %as01, %as23 : vector<4xi32>
        %sad4x4 = vector.reduction <add>, %asum : vector<4xi32> into i32

        %bidx = arith.addi %brow, %bx : index
        %early_skip = arith.cmpi sle, %sad4x4, %skip_sad_thresh : i32

        scf.if %early_skip {
          memref.store %c0_i8, %skip_map[%bidx] : memref<1073741824xi8>
          vector.store %pv0, %rec[%i0] : memref<1073741824xi8>, vector<4xi8>
          vector.store %pv1, %rec[%i1] : memref<1073741824xi8>, vector<4xi8>
          vector.store %pv2, %rec[%i2] : memref<1073741824xi8>, vector<4xi8>
          vector.store %pv3, %rec[%i3] : memref<1073741824xi8>, vector<4xi8>
        } else {
          // 2D SIMD 4x4 Orthonormal DCT-II:
          // Pass 1 (columns of transposed = rows of input)
          %tr0, %tr1, %tr2, %tr3 = func.call @transpose4x4(%res0, %res1, %res2, %res3)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
              -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
          %h0, %h1, %h2, %h3 = func.call @dct4_vec4(%tr0, %tr1, %tr2, %tr3, %rnd9, %sh9)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
              -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
          %ht0, %ht1, %ht2, %ht3 = func.call @transpose4x4(%h0, %h1, %h2, %h3)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
              -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
          // Pass 2 (columns)
          %c0v, %c1v, %c2v, %c3v = func.call @dct4_vec4(%ht0, %ht1, %ht2, %ht3, %rnd13, %sh13)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
              -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)

          // SIMD Reciprocal Quantization + Dequantization (0 divisions!)
          %qv0, %dq0 = func.call @q_dq_vec4(%c0v, %vq0, %vb0, %vr0)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi16>, vector<4xi32>)
          %qv1, %dq1 = func.call @q_dq_vec4(%c1v, %vq1, %vb1, %vr1)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi16>, vector<4xi32>)
          %qv2, %dq2 = func.call @q_dq_vec4(%c2v, %vq2, %vb2, %vr2)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi16>, vector<4xi32>)
          %qv3, %dq3 = func.call @q_dq_vec4(%c3v, %vq3, %vb3, %vr3)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi16>, vector<4xi32>)

          // Fast SIMD all-zero check
          %or01 = arith.ori %qv0, %qv1 : vector<4xi16>
          %or23 = arith.ori %qv2, %qv3 : vector<4xi16>
          %orall = arith.ori %or01, %or23 : vector<4xi16>
          %any_nz = vector.reduction <or>, %orall : vector<4xi16> into i16
          %is_zero = arith.cmpi eq, %any_nz, %c0_i16 : i16

          scf.if %is_zero {
            memref.store %c0_i8, %skip_map[%bidx] : memref<1073741824xi8>
            vector.store %pv0, %rec[%i0] : memref<1073741824xi8>, vector<4xi8>
            vector.store %pv1, %rec[%i1] : memref<1073741824xi8>, vector<4xi8>
            vector.store %pv2, %rec[%i2] : memref<1073741824xi8>, vector<4xi8>
            vector.store %pv3, %rec[%i3] : memref<1073741824xi8>, vector<4xi8>
          } else {
            memref.store %c1_i8, %skip_map[%bidx] : memref<1073741824xi8>

            // Extract & store zigzag order using 4 vector stores (shuffle to zigzag!)
            %q00 = vector.extract %qv0[0] : i16 from vector<4xi16>
            %q01 = vector.extract %qv0[1] : i16 from vector<4xi16>
            %q02 = vector.extract %qv0[2] : i16 from vector<4xi16>
            %q03 = vector.extract %qv0[3] : i16 from vector<4xi16>
            %q10 = vector.extract %qv1[0] : i16 from vector<4xi16>
            %q11 = vector.extract %qv1[1] : i16 from vector<4xi16>
            %q12 = vector.extract %qv1[2] : i16 from vector<4xi16>
            %q13 = vector.extract %qv1[3] : i16 from vector<4xi16>
            %q20 = vector.extract %qv2[0] : i16 from vector<4xi16>
            %q21 = vector.extract %qv2[1] : i16 from vector<4xi16>
            %q22 = vector.extract %qv2[2] : i16 from vector<4xi16>
            %q23 = vector.extract %qv2[3] : i16 from vector<4xi16>
            %q30 = vector.extract %qv3[0] : i16 from vector<4xi16>
            %q31 = vector.extract %qv3[1] : i16 from vector<4xi16>
            %q32 = vector.extract %qv3[2] : i16 from vector<4xi16>
            %q33 = vector.extract %qv3[3] : i16 from vector<4xi16>

            %zz0 = vector.from_elements %q00, %q01, %q10, %q20 : vector<4xi16>
            %zz1 = vector.from_elements %q11, %q02, %q03, %q12 : vector<4xi16>
            %zz2 = vector.from_elements %q21, %q30, %q31, %q22 : vector<4xi16>
            %zz3 = vector.from_elements %q13, %q23, %q32, %q33 : vector<4xi16>

            %qb = arith.muli %bidx, %c16 : index
            %c8_idx  = arith.constant 8 : index
            %c12_idx = arith.constant 12 : index
            %qb4  = arith.addi %qb, %c4 : index
            %qb8  = arith.addi %qb, %c8_idx : index
            %qb12 = arith.addi %qb, %c12_idx : index
            vector.store %zz0, %q_out[%qb]   : memref<1073741824xi16>, vector<4xi16>
            vector.store %zz1, %q_out[%qb4]  : memref<1073741824xi16>, vector<4xi16>
            vector.store %zz2, %q_out[%qb8]  : memref<1073741824xi16>, vector<4xi16>
            vector.store %zz3, %q_out[%qb12] : memref<1073741824xi16>, vector<4xi16>

            // 2D SIMD 4x4 Orthonormal IDCT-II (exact inverse!)
            %it0, %it1, %it2, %it3 = func.call @transpose4x4(%dq0, %dq1, %dq2, %dq3)
                : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
                -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
            %u0, %u1, %u2, %u3 = func.call @idct4_vec4(%it0, %it1, %it2, %it3, %rnd9, %sh9)
                : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
                -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
            %ut0, %ut1, %ut2, %ut3 = func.call @transpose4x4(%u0, %u1, %u2, %u3)
                : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
                -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
            %e0, %e1, %e2, %e3 = func.call @idct4_vec4(%ut0, %ut1, %ut2, %ut3, %rnd13, %sh13)
                : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
                -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)

            %f0 = arith.addi %p0, %e0 : vector<4xi32>
            %f1 = arith.addi %p1, %e1 : vector<4xi32>
            %f2 = arith.addi %p2, %e2 : vector<4xi32>
            %f3 = arith.addi %p3, %e3 : vector<4xi32>

            %o0 = func.call @clamp_u8_vec4(%f0) : (vector<4xi32>) -> vector<4xi8>
            %o1 = func.call @clamp_u8_vec4(%f1) : (vector<4xi32>) -> vector<4xi8>
            %o2 = func.call @clamp_u8_vec4(%f2) : (vector<4xi32>) -> vector<4xi8>
            %o3 = func.call @clamp_u8_vec4(%f3) : (vector<4xi32>) -> vector<4xi8>

            vector.store %o0, %rec[%i0] : memref<1073741824xi8>, vector<4xi8>
            vector.store %o1, %rec[%i1] : memref<1073741824xi8>, vector<4xi8>
            vector.store %o2, %rec[%i2] : memref<1073741824xi8>, vector<4xi8>
            vector.store %o3, %rec[%i3] : memref<1073741824xi8>, vector<4xi8>
          }
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // Ultra-Fast SIMD 4x4 Client Decoder Strip (bit-exact match with encoder!)
  // ---------------------------------------------------------------------------
  func.func @aaa_video_decode_strip(
      %pred: memref<1073741824xi8>,
      %rec: memref<1073741824xi8>,
      %q_in: memref<1073741824xi16>,
      %skip_map: memref<1073741824xi8>,
      %w: i64,
      %h: i64,
      %qp_i64: i64,
      %by_start: i64,
      %by_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c12 = arith.constant 12 : index
    %c16 = arith.constant 16 : index

    %c0_i8  = arith.constant 0 : i8
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c4_i32 = arith.constant 4 : i32
    %c5_i32 = arith.constant 5 : i32
    %c7_i32 = arith.constant 7 : i32

    %qp_raw = arith.trunci %qp_i64 : i64 to i32
    %q0 = arith.maxsi %qp_raw, %c1_i32 : i32
    %q1_m = arith.muli %q0, %c5_i32 : i32
    %q1_n = arith.addi %q1_m, %c2_i32 : i32
    %q1_d = arith.divsi %q1_n, %c4_i32 : i32
    %q1 = arith.maxsi %c1_i32, %q1_d : i32
    %q2_m = arith.muli %q0, %c7_i32 : i32
    %q2_n = arith.addi %q2_m, %c2_i32 : i32
    %q2_d = arith.divsi %q2_n, %c4_i32 : i32
    %q2 = arith.maxsi %c1_i32, %q2_d : i32
    %q3_m = arith.muli %q0, %c5_i32 : i32
    %q3_n = arith.addi %q3_m, %c1_i32 : i32
    %q3_d = arith.divsi %q3_n, %c2_i32 : i32
    %q3 = arith.maxsi %c1_i32, %q3_d : i32

    %vq0 = vector.from_elements %q0, %q1, %q1, %q2 : vector<4xi32>
    %vq1 = vector.from_elements %q1, %q1, %q2, %q3 : vector<4xi32>
    %vq2 = vector.from_elements %q1, %q2, %q3, %q3 : vector<4xi32>
    %vq3 = vector.from_elements %q2, %q3, %q3, %q3 : vector<4xi32>

    %rnd9  = arith.constant dense<256>  : vector<4xi32>
    %sh9   = arith.constant dense<9>    : vector<4xi32>
    %rnd13 = arith.constant dense<4096> : vector<4xi32>
    %sh13  = arith.constant dense<13>   : vector<4xi32>

    %wi = arith.index_cast %w : i64 to index
    %bw = arith.divui %wi, %c4 : index
    %ys = arith.index_cast %by_start : i64 to index
    %ye = arith.index_cast %by_end : i64 to index

    scf.for %by = %ys to %ye step %c1 {
      %py0 = arith.muli %by, %c4 : index
      %py1 = arith.addi %py0, %c1 : index
      %py2 = arith.addi %py0, %c2 : index
      %py3 = arith.addi %py0, %c3 : index
      %r0 = arith.muli %py0, %wi : index
      %r1 = arith.muli %py1, %wi : index
      %r2 = arith.muli %py2, %wi : index
      %r3 = arith.muli %py3, %wi : index
      %brow = arith.muli %by, %bw : index

      scf.for %bx = %c0 to %bw step %c1 {
        %px0 = arith.muli %bx, %c4 : index
        %i0 = arith.addi %r0, %px0 : index
        %i1 = arith.addi %r1, %px0 : index
        %i2 = arith.addi %r2, %px0 : index
        %i3 = arith.addi %r3, %px0 : index

        %bidx = arith.addi %brow, %bx : index
        %flag = memref.load %skip_map[%bidx] : memref<1073741824xi8>
        %is_skip = arith.cmpi eq, %flag, %c0_i8 : i8

        %pv0 = vector.load %pred[%i0] : memref<1073741824xi8>, vector<4xi8>
        %pv1 = vector.load %pred[%i1] : memref<1073741824xi8>, vector<4xi8>
        %pv2 = vector.load %pred[%i2] : memref<1073741824xi8>, vector<4xi8>
        %pv3 = vector.load %pred[%i3] : memref<1073741824xi8>, vector<4xi8>

        scf.if %is_skip {
          vector.store %pv0, %rec[%i0] : memref<1073741824xi8>, vector<4xi8>
          vector.store %pv1, %rec[%i1] : memref<1073741824xi8>, vector<4xi8>
          vector.store %pv2, %rec[%i2] : memref<1073741824xi8>, vector<4xi8>
          vector.store %pv3, %rec[%i3] : memref<1073741824xi8>, vector<4xi8>
        } else {
          %qb = arith.muli %bidx, %c16 : index
          %qb4  = arith.addi %qb, %c4 : index
          %qb8  = arith.addi %qb, %c8 : index
          %qb12 = arith.addi %qb, %c12 : index

          %zz0 = vector.load %q_in[%qb]   : memref<1073741824xi16>, vector<4xi16>
          %zz1 = vector.load %q_in[%qb4]  : memref<1073741824xi16>, vector<4xi16>
          %zz2 = vector.load %q_in[%qb8]  : memref<1073741824xi16>, vector<4xi16>
          %zz3 = vector.load %q_in[%qb12] : memref<1073741824xi16>, vector<4xi16>

          %z0  = vector.extract %zz0[0] : i16 from vector<4xi16>
          %z1  = vector.extract %zz0[1] : i16 from vector<4xi16>
          %z2  = vector.extract %zz0[2] : i16 from vector<4xi16>
          %z3  = vector.extract %zz0[3] : i16 from vector<4xi16>
          %z4  = vector.extract %zz1[0] : i16 from vector<4xi16>
          %z5  = vector.extract %zz1[1] : i16 from vector<4xi16>
          %z6  = vector.extract %zz1[2] : i16 from vector<4xi16>
          %z7  = vector.extract %zz1[3] : i16 from vector<4xi16>
          %z8  = vector.extract %zz2[0] : i16 from vector<4xi16>
          %z9  = vector.extract %zz2[1] : i16 from vector<4xi16>
          %z10 = vector.extract %zz2[2] : i16 from vector<4xi16>
          %z11 = vector.extract %zz2[3] : i16 from vector<4xi16>
          %z12 = vector.extract %zz3[0] : i16 from vector<4xi16>
          %z13 = vector.extract %zz3[1] : i16 from vector<4xi16>
          %z14 = vector.extract %zz3[2] : i16 from vector<4xi16>
          %z15 = vector.extract %zz3[3] : i16 from vector<4xi16>

          %m0_16 = vector.from_elements %z0, %z1, %z5,  %z6  : vector<4xi16>
          %m1_16 = vector.from_elements %z2, %z4, %z7,  %z12 : vector<4xi16>
          %m2_16 = vector.from_elements %z3, %z8, %z11, %z13 : vector<4xi16>
          %m3_16 = vector.from_elements %z9, %z10, %z14, %z15 : vector<4xi16>

          %m0 = arith.extsi %m0_16 : vector<4xi16> to vector<4xi32>
          %m1 = arith.extsi %m1_16 : vector<4xi16> to vector<4xi32>
          %m2 = arith.extsi %m2_16 : vector<4xi16> to vector<4xi32>
          %m3 = arith.extsi %m3_16 : vector<4xi16> to vector<4xi32>

          %dq0 = arith.muli %m0, %vq0 : vector<4xi32>
          %dq1 = arith.muli %m1, %vq1 : vector<4xi32>
          %dq2 = arith.muli %m2, %vq2 : vector<4xi32>
          %dq3 = arith.muli %m3, %vq3 : vector<4xi32>

          %it0, %it1, %it2, %it3 = func.call @transpose4x4(%dq0, %dq1, %dq2, %dq3)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
              -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
          %u0, %u1, %u2, %u3 = func.call @idct4_vec4(%it0, %it1, %it2, %it3, %rnd9, %sh9)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
              -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
          %ut0, %ut1, %ut2, %ut3 = func.call @transpose4x4(%u0, %u1, %u2, %u3)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
              -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
          %e0, %e1, %e2, %e3 = func.call @idct4_vec4(%ut0, %ut1, %ut2, %ut3, %rnd13, %sh13)
              : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
              -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)

          %p0 = arith.extui %pv0 : vector<4xi8> to vector<4xi32>
          %p1 = arith.extui %pv1 : vector<4xi8> to vector<4xi32>
          %p2 = arith.extui %pv2 : vector<4xi8> to vector<4xi32>
          %p3 = arith.extui %pv3 : vector<4xi8> to vector<4xi32>

          %f0 = arith.addi %p0, %e0 : vector<4xi32>
          %f1 = arith.addi %p1, %e1 : vector<4xi32>
          %f2 = arith.addi %p2, %e2 : vector<4xi32>
          %f3 = arith.addi %p3, %e3 : vector<4xi32>

          %o0 = func.call @clamp_u8_vec4(%f0) : (vector<4xi32>) -> vector<4xi8>
          %o1 = func.call @clamp_u8_vec4(%f1) : (vector<4xi32>) -> vector<4xi8>
          %o2 = func.call @clamp_u8_vec4(%f2) : (vector<4xi32>) -> vector<4xi8>
          %o3 = func.call @clamp_u8_vec4(%f3) : (vector<4xi32>) -> vector<4xi8>

          vector.store %o0, %rec[%i0] : memref<1073741824xi8>, vector<4xi8>
          vector.store %o1, %rec[%i1] : memref<1073741824xi8>, vector<4xi8>
          vector.store %o2, %rec[%i2] : memref<1073741824xi8>, vector<4xi8>
          vector.store %o3, %rec[%i3] : memref<1073741824xi8>, vector<4xi8>
        }
      }
    }
    return
  }
}
