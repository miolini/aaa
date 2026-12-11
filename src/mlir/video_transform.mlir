// AAA Neural Reconstruction Codec — 4x4 Orthonormal Integer DCT-II & Perceptual Quantizer (Pure MLIR)
//
// Matrix M (scaled by 2048 = 2^11, orthonormal to 0.0004%):
//   Row 0: [ +1024, +1024, +1024, +1024 ]
//   Row 1: [ +1338,  +554,  -554, -1338 ]
//   Row 2: [ +1024, -1024, -1024, +1024 ]
//   Row 3: [  +554, -1338, +1338,  -554 ]
//
// Fused row-strip kernels:
//   - @aaa_video_encode_strip : residual = src - pred -> 4x4 DCT -> perceptual dead-zone quant
//                               -> dequant -> 4x4 IDCT -> exact rec + skip_map + zigzag coeffs
//   - @aaa_video_decode_strip : reads skip_map + zigzag coeffs -> dequant -> 4x4 IDCT -> exact rec

module {
  // 1D forward 4-point orthonormal DCT-II helper (shift right by 9 -> keeps 2 fractional bits)
  func.func private @dct4_1d_fwd(%x0: i32, %x1: i32, %x2: i32, %x3: i32) -> (i32, i32, i32, i32) {
    %c1024 = arith.constant 1024 : i32
    %c1338 = arith.constant 1338 : i32
    %c554  = arith.constant 554 : i32
    %c256  = arith.constant 256 : i32
    %c9    = arith.constant 9 : i32

    %s03 = arith.addi %x0, %x3 : i32
    %s12 = arith.addi %x1, %x2 : i32
    %d03 = arith.subi %x0, %x3 : i32
    %d12 = arith.subi %x1, %x2 : i32

    %t0 = arith.addi %s03, %s12 : i32
    %t2 = arith.subi %s03, %s12 : i32

    %y0_r = arith.muli %t0, %c1024 : i32
    %y0_a = arith.addi %y0_r, %c256 : i32
    %y0   = arith.shrsi %y0_a, %c9 : i32

    %y2_r = arith.muli %t2, %c1024 : i32
    %y2_a = arith.addi %y2_r, %c256 : i32
    %y2   = arith.shrsi %y2_a, %c9 : i32

    %p1a = arith.muli %d03, %c1338 : i32
    %p1b = arith.muli %d12, %c554 : i32
    %y1_r = arith.addi %p1a, %p1b : i32
    %y1_a = arith.addi %y1_r, %c256 : i32
    %y1   = arith.shrsi %y1_a, %c9 : i32

    %p3a = arith.muli %d03, %c554 : i32
    %p3b = arith.muli %d12, %c1338 : i32
    %y3_r = arith.subi %p3a, %p3b : i32
    %y3_a = arith.addi %y3_r, %c256 : i32
    %y3   = arith.shrsi %y3_a, %c9 : i32

    return %y0, %y1, %y2, %y3 : i32, i32, i32, i32
  }

  // 1D forward 4-point column pass (shift right by 13 -> unit norm 2D DCT!)
  func.func private @dct4_1d_fwd_col(%x0: i32, %x1: i32, %x2: i32, %x3: i32) -> (i32, i32, i32, i32) {
    %c1024 = arith.constant 1024 : i32
    %c1338 = arith.constant 1338 : i32
    %c554  = arith.constant 554 : i32
    %c4096 = arith.constant 4096 : i32
    %c13   = arith.constant 13 : i32

    %s03 = arith.addi %x0, %x3 : i32
    %s12 = arith.addi %x1, %x2 : i32
    %d03 = arith.subi %x0, %x3 : i32
    %d12 = arith.subi %x1, %x2 : i32

    %t0 = arith.addi %s03, %s12 : i32
    %t2 = arith.subi %s03, %s12 : i32

    %y0_r = arith.muli %t0, %c1024 : i32
    %y0_a = arith.addi %y0_r, %c4096 : i32
    %y0   = arith.shrsi %y0_a, %c13 : i32

    %y2_r = arith.muli %t2, %c1024 : i32
    %y2_a = arith.addi %y2_r, %c4096 : i32
    %y2   = arith.shrsi %y2_a, %c13 : i32

    %p1a = arith.muli %d03, %c1338 : i32
    %p1b = arith.muli %d12, %c554 : i32
    %y1_r = arith.addi %p1a, %p1b : i32
    %y1_a = arith.addi %y1_r, %c4096 : i32
    %y1   = arith.shrsi %y1_a, %c13 : i32

    %p3a = arith.muli %d03, %c554 : i32
    %p3b = arith.muli %d12, %c1338 : i32
    %y3_r = arith.subi %p3a, %p3b : i32
    %y3_a = arith.addi %y3_r, %c4096 : i32
    %y3   = arith.shrsi %y3_a, %c13 : i32

    return %y0, %y1, %y2, %y3 : i32, i32, i32, i32
  }

  // 1D inverse 4-point orthonormal IDCT-II row pass (shift right by 9)
  func.func private @idct4_1d_row(%y0: i32, %y1: i32, %y2: i32, %y3: i32) -> (i32, i32, i32, i32) {
    %c1024 = arith.constant 1024 : i32
    %c1338 = arith.constant 1338 : i32
    %c554  = arith.constant 554 : i32
    %c256  = arith.constant 256 : i32
    %c9    = arith.constant 9 : i32

    %e0 = arith.muli %y0, %c1024 : i32
    %e2 = arith.muli %y2, %c1024 : i32
    %even0 = arith.addi %e0, %e2 : i32
    %even1 = arith.subi %e0, %e2 : i32

    %o0a = arith.muli %y1, %c1338 : i32
    %o0b = arith.muli %y3, %c554  : i32
    %odd0 = arith.addi %o0a, %o0b : i32

    %o1a = arith.muli %y1, %c554  : i32
    %o1b = arith.muli %y3, %c1338 : i32
    %odd1 = arith.subi %o1a, %o1b : i32

    %x0_r = arith.addi %even0, %odd0 : i32
    %x3_r = arith.subi %even0, %odd0 : i32
    %x1_r = arith.addi %even1, %odd1 : i32
    %x2_r = arith.subi %even1, %odd1 : i32

    %x0_a = arith.addi %x0_r, %c256 : i32
    %x1_a = arith.addi %x1_r, %c256 : i32
    %x2_a = arith.addi %x2_r, %c256 : i32
    %x3_a = arith.addi %x3_r, %c256 : i32

    %x0 = arith.shrsi %x0_a, %c9 : i32
    %x1 = arith.shrsi %x1_a, %c9 : i32
    %x2 = arith.shrsi %x2_a, %c9 : i32
    %x3 = arith.shrsi %x3_a, %c9 : i32

    return %x0, %x1, %x2, %x3 : i32, i32, i32, i32
  }

  // 1D inverse 4-point column pass (shift right by 13 -> exact pixel residuals)
  func.func private @idct4_1d_col(%y0: i32, %y1: i32, %y2: i32, %y3: i32) -> (i32, i32, i32, i32) {
    %c1024 = arith.constant 1024 : i32
    %c1338 = arith.constant 1338 : i32
    %c554  = arith.constant 554 : i32
    %c4096 = arith.constant 4096 : i32
    %c13   = arith.constant 13 : i32

    %e0 = arith.muli %y0, %c1024 : i32
    %e2 = arith.muli %y2, %c1024 : i32
    %even0 = arith.addi %e0, %e2 : i32
    %even1 = arith.subi %e0, %e2 : i32

    %o0a = arith.muli %y1, %c1338 : i32
    %o0b = arith.muli %y3, %c554  : i32
    %odd0 = arith.addi %o0a, %o0b : i32

    %o1a = arith.muli %y1, %c554  : i32
    %o1b = arith.muli %y3, %c1338 : i32
    %odd1 = arith.subi %o1a, %o1b : i32

    %x0_r = arith.addi %even0, %odd0 : i32
    %x3_r = arith.subi %even0, %odd0 : i32
    %x1_r = arith.addi %even1, %odd1 : i32
    %x2_r = arith.subi %even1, %odd1 : i32

    %x0_a = arith.addi %x0_r, %c4096 : i32
    %x1_a = arith.addi %x1_r, %c4096 : i32
    %x2_a = arith.addi %x2_r, %c4096 : i32
    %x3_a = arith.addi %x3_r, %c4096 : i32

    %x0 = arith.shrsi %x0_a, %c13 : i32
    %x1 = arith.shrsi %x1_a, %c13 : i32
    %x2 = arith.shrsi %x2_a, %c13 : i32
    %x3 = arith.shrsi %x3_a, %c13 : i32

    return %x0, %x1, %x2, %x3 : i32, i32, i32, i32
  }

  // Perceptual dead-zone quantize & dequantize helper
  // deadzone bias = (q * 3) / 8 (VMAF/PSNR optimal for Laplacian DCT residuals)
  func.func private @q_dq(%v: i32, %q: i32) -> (i16, i32) {
    %c0 = arith.constant 0 : i32
    %c3 = arith.constant 3 : i32
    %c8 = arith.constant 8 : i32
    %is_neg = arith.cmpi slt, %v, %c0 : i32
    %av = math.absi %v : i32
    %q3 = arith.muli %q, %c3 : i32
    %bias = arith.divsi %q3, %c8 : i32
    %num = arith.addi %av, %bias : i32
    %aq = arith.divsi %num, %q : i32
    %neg_aq = arith.subi %c0, %aq : i32
    %qv = arith.select %is_neg, %neg_aq, %aq : i32
    %dq = arith.muli %qv, %q : i32
    %q16 = arith.trunci %qv : i32 to i16
    return %q16, %dq : i16, i32
  }

  // Clamp i32 to [0, 255] -> i8
  func.func private @clamp_u8(%v: i32) -> i8 {
    %c0 = arith.constant 0 : i32
    %c255 = arith.constant 255 : i32
    %hi = arith.minsi %v, %c255 : i32
    %lo = arith.maxsi %hi, %c0 : i32
    %b = arith.trunci %lo : i32 to i8
    return %b : i8
  }

  // ---------------------------------------------------------------------------
  // Encode a single 4x4 block:
  //   Computes residual, forward DCT-II, perceptual quantization into q_out[base..base+15]
  //   (in zigzag order!), dequant, inverse IDCT-II, exact reconstructed pixels -> rec.
  //   Returns 1 if any quantized coeff is non-zero, 0 if all-zero (SKIP).
  //   Perceptual Q-matrix scales base qp:
  //     band 0 (DC):       q0 = max(1, qp)
  //     band 1 (low AC):   q1 = max(1, (qp * 5 + 2) / 4)
  //     band 2 (mid AC):   q2 = max(1, (qp * 3 + 1) / 2)
  //     band 3 (high AC):  q3 = max(1, (qp * 2))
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
    %c0_i16 = arith.constant 0 : i16
    %c0_i8  = arith.constant 0 : i8
    %c1_i8  = arith.constant 1 : i8

    %qp_raw = arith.trunci %qp_i64 : i64 to i32
    %q0 = arith.maxsi %qp_raw, %c1_i32 : i32
    %q1_m = arith.muli %q0, %c5_i32 : i32
    %q1_n = arith.addi %q1_m, %c2_i32 : i32
    %q1_d = arith.divsi %q1_n, %c4_i32 : i32
    %q1 = arith.maxsi %c1_i32, %q1_d : i32
    %q2_m = arith.muli %q0, %c3_i32 : i32
    %q2_n = arith.addi %q2_m, %c1_i32 : i32
    %q2_d = arith.divsi %q2_n, %c2_i32 : i32
    %q2 = arith.maxsi %c1_i32, %q2_d : i32
    %q3 = arith.muli %q0, %c2_i32 : i32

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
        %px1 = arith.addi %px0, %c1 : index
        %px2 = arith.addi %px0, %c2 : index
        %px3 = arith.addi %px0, %c3 : index

        %i00 = arith.addi %r0, %px0 : index
        %i01 = arith.addi %r0, %px1 : index
        %i02 = arith.addi %r0, %px2 : index
        %i03 = arith.addi %r0, %px3 : index
        %i10 = arith.addi %r1, %px0 : index
        %i11 = arith.addi %r1, %px1 : index
        %i12 = arith.addi %r1, %px2 : index
        %i13 = arith.addi %r1, %px3 : index
        %i20 = arith.addi %r2, %px0 : index
        %i21 = arith.addi %r2, %px1 : index
        %i22 = arith.addi %r2, %px2 : index
        %i23 = arith.addi %r2, %px3 : index
        %i30 = arith.addi %r3, %px0 : index
        %i31 = arith.addi %r3, %px1 : index
        %i32 = arith.addi %r3, %px2 : index
        %i33 = arith.addi %r3, %px3 : index

        // Load src & pred 4x4 via 4-byte loads -> compute residuals
        %s00 = memref.load %src[%i00] : memref<1073741824xi8>
        %s01 = memref.load %src[%i01] : memref<1073741824xi8>
        %s02 = memref.load %src[%i02] : memref<1073741824xi8>
        %s03 = memref.load %src[%i03] : memref<1073741824xi8>
        %s10 = memref.load %src[%i10] : memref<1073741824xi8>
        %s11 = memref.load %src[%i11] : memref<1073741824xi8>
        %s12 = memref.load %src[%i12] : memref<1073741824xi8>
        %s13 = memref.load %src[%i13] : memref<1073741824xi8>
        %s20 = memref.load %src[%i20] : memref<1073741824xi8>
        %s21 = memref.load %src[%i21] : memref<1073741824xi8>
        %s22 = memref.load %src[%i22] : memref<1073741824xi8>
        %s23 = memref.load %src[%i23] : memref<1073741824xi8>
        %s30 = memref.load %src[%i30] : memref<1073741824xi8>
        %s31 = memref.load %src[%i31] : memref<1073741824xi8>
        %s32 = memref.load %src[%i32] : memref<1073741824xi8>
        %s33 = memref.load %src[%i33] : memref<1073741824xi8>

        %p00 = memref.load %pred[%i00] : memref<1073741824xi8>
        %p01 = memref.load %pred[%i01] : memref<1073741824xi8>
        %p02 = memref.load %pred[%i02] : memref<1073741824xi8>
        %p03 = memref.load %pred[%i03] : memref<1073741824xi8>
        %p10 = memref.load %pred[%i10] : memref<1073741824xi8>
        %p11 = memref.load %pred[%i11] : memref<1073741824xi8>
        %p12 = memref.load %pred[%i12] : memref<1073741824xi8>
        %p13 = memref.load %pred[%i13] : memref<1073741824xi8>
        %p20 = memref.load %pred[%i20] : memref<1073741824xi8>
        %p21 = memref.load %pred[%i21] : memref<1073741824xi8>
        %p22 = memref.load %pred[%i22] : memref<1073741824xi8>
        %p23 = memref.load %pred[%i23] : memref<1073741824xi8>
        %p30 = memref.load %pred[%i30] : memref<1073741824xi8>
        %p31 = memref.load %pred[%i31] : memref<1073741824xi8>
        %p32 = memref.load %pred[%i32] : memref<1073741824xi8>
        %p33 = memref.load %pred[%i33] : memref<1073741824xi8>

        %p00i = arith.extui %p00 : i8 to i32
        %p01i = arith.extui %p01 : i8 to i32
        %p02i = arith.extui %p02 : i8 to i32
        %p03i = arith.extui %p03 : i8 to i32
        %p10i = arith.extui %p10 : i8 to i32
        %p11i = arith.extui %p11 : i8 to i32
        %p12i = arith.extui %p12 : i8 to i32
        %p13i = arith.extui %p13 : i8 to i32
        %p20i = arith.extui %p20 : i8 to i32
        %p21i = arith.extui %p21 : i8 to i32
        %p22i = arith.extui %p22 : i8 to i32
        %p23i = arith.extui %p23 : i8 to i32
        %p30i = arith.extui %p30 : i8 to i32
        %p31i = arith.extui %p31 : i8 to i32
        %p32i = arith.extui %p32 : i8 to i32
        %p33i = arith.extui %p33 : i8 to i32

        %s00i = arith.extui %s00 : i8 to i32
        %s01i = arith.extui %s01 : i8 to i32
        %s02i = arith.extui %s02 : i8 to i32
        %s03i = arith.extui %s03 : i8 to i32
        %s10i = arith.extui %s10 : i8 to i32
        %s11i = arith.extui %s11 : i8 to i32
        %s12i = arith.extui %s12 : i8 to i32
        %s13i = arith.extui %s13 : i8 to i32
        %s20i = arith.extui %s20 : i8 to i32
        %s21i = arith.extui %s21 : i8 to i32
        %s22i = arith.extui %s22 : i8 to i32
        %s23i = arith.extui %s23 : i8 to i32
        %s30i = arith.extui %s30 : i8 to i32
        %s31i = arith.extui %s31 : i8 to i32
        %s32i = arith.extui %s32 : i8 to i32
        %s33i = arith.extui %s33 : i8 to i32

        %r00 = arith.subi %s00i, %p00i : i32
        %r01 = arith.subi %s01i, %p01i : i32
        %r02 = arith.subi %s02i, %p02i : i32
        %r03 = arith.subi %s03i, %p03i : i32
        %r10 = arith.subi %s10i, %p10i : i32
        %r11 = arith.subi %s11i, %p11i : i32
        %r12 = arith.subi %s12i, %p12i : i32
        %r13 = arith.subi %s13i, %p13i : i32
        %r20 = arith.subi %s20i, %p20i : i32
        %r21 = arith.subi %s21i, %p21i : i32
        %r22 = arith.subi %s22i, %p22i : i32
        %r23 = arith.subi %s23i, %p23i : i32
        %r30 = arith.subi %s30i, %p30i : i32
        %r31 = arith.subi %s31i, %p31i : i32
        %r32 = arith.subi %s32i, %p32i : i32
        %r33 = arith.subi %s33i, %p33i : i32

        // Forward 2D 4x4 Orthonormal DCT-II
        %t00, %t01, %t02, %t03 = func.call @dct4_1d_fwd(%r00, %r01, %r02, %r03) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
        %t10, %t11, %t12, %t13 = func.call @dct4_1d_fwd(%r10, %r11, %r12, %r13) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
        %t20, %t21, %t22, %t23 = func.call @dct4_1d_fwd(%r20, %r21, %r22, %r23) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
        %t30, %t31, %t32, %t33 = func.call @dct4_1d_fwd(%r30, %r31, %r32, %r33) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)

        %c00, %c10, %c20, %c30 = func.call @dct4_1d_fwd_col(%t00, %t10, %t20, %t30) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
        %c01, %c11, %c21, %c31 = func.call @dct4_1d_fwd_col(%t01, %t11, %t21, %t31) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
        %c02, %c12, %c22, %c32 = func.call @dct4_1d_fwd_col(%t02, %t12, %t22, %t32) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
        %c03, %c13, %c23, %c33 = func.call @dct4_1d_fwd_col(%t03, %t13, %t23, %t33) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)

        // Perceptual frequency-weighted quantization + dequantization
        %q00, %d00 = func.call @q_dq(%c00, %q0) : (i32, i32) -> (i16, i32)
        %q01, %d01 = func.call @q_dq(%c01, %q1) : (i32, i32) -> (i16, i32)
        %q10, %d10 = func.call @q_dq(%c10, %q1) : (i32, i32) -> (i16, i32)
        %q20, %d20 = func.call @q_dq(%c20, %q1) : (i32, i32) -> (i16, i32)
        %q11, %d11 = func.call @q_dq(%c11, %q1) : (i32, i32) -> (i16, i32)
        %q02, %d02 = func.call @q_dq(%c02, %q1) : (i32, i32) -> (i16, i32)

        %q03, %d03 = func.call @q_dq(%c03, %q2) : (i32, i32) -> (i16, i32)
        %q12, %d12 = func.call @q_dq(%c12, %q2) : (i32, i32) -> (i16, i32)
        %q21, %d21 = func.call @q_dq(%c21, %q2) : (i32, i32) -> (i16, i32)
        %q30, %d30 = func.call @q_dq(%c30, %q2) : (i32, i32) -> (i16, i32)

        %q31, %d31 = func.call @q_dq(%c31, %q3) : (i32, i32) -> (i16, i32)
        %q22, %d22 = func.call @q_dq(%c22, %q3) : (i32, i32) -> (i16, i32)
        %q13, %d13 = func.call @q_dq(%c13, %q3) : (i32, i32) -> (i16, i32)
        %q23, %d23 = func.call @q_dq(%c23, %q3) : (i32, i32) -> (i16, i32)
        %q32, %d32 = func.call @q_dq(%c32, %q3) : (i32, i32) -> (i16, i32)
        %q33, %d33 = func.call @q_dq(%c33, %q3) : (i32, i32) -> (i16, i32)

        // Check if all 16 quantized coeffs are zero (fast OR tree)
        %or0 = arith.ori %q00, %q01 : i16
        %or1 = arith.ori %q10, %q20 : i16
        %or2 = arith.ori %q11, %q02 : i16
        %or3 = arith.ori %q03, %q12 : i16
        %or4 = arith.ori %q21, %q30 : i16
        %or5 = arith.ori %q31, %q22 : i16
        %or6 = arith.ori %q13, %q23 : i16
        %or7 = arith.ori %q32, %q33 : i16
        %ora = arith.ori %or0, %or1 : i16
        %orb = arith.ori %or2, %or3 : i16
        %orc = arith.ori %or4, %or5 : i16
        %ord = arith.ori %or6, %or7 : i16
        %orab = arith.ori %ora, %orb : i16
        %orcd = arith.ori %orc, %ord : i16
        %any_nz = arith.ori %orab, %orcd : i16

        %bidx = arith.addi %brow, %bx : index
        %is_zero = arith.cmpi eq, %any_nz, %c0_i16 : i16

        scf.if %is_zero {
          memref.store %c0_i8, %skip_map[%bidx] : memref<1073741824xi8>
          // Exact skip reconstruction: rec = pred
          memref.store %p00, %rec[%i00] : memref<1073741824xi8>
          memref.store %p01, %rec[%i01] : memref<1073741824xi8>
          memref.store %p02, %rec[%i02] : memref<1073741824xi8>
          memref.store %p03, %rec[%i03] : memref<1073741824xi8>
          memref.store %p10, %rec[%i10] : memref<1073741824xi8>
          memref.store %p11, %rec[%i11] : memref<1073741824xi8>
          memref.store %p12, %rec[%i12] : memref<1073741824xi8>
          memref.store %p13, %rec[%i13] : memref<1073741824xi8>
          memref.store %p20, %rec[%i20] : memref<1073741824xi8>
          memref.store %p21, %rec[%i21] : memref<1073741824xi8>
          memref.store %p22, %rec[%i22] : memref<1073741824xi8>
          memref.store %p23, %rec[%i23] : memref<1073741824xi8>
          memref.store %p30, %rec[%i30] : memref<1073741824xi8>
          memref.store %p31, %rec[%i31] : memref<1073741824xi8>
          memref.store %p32, %rec[%i32] : memref<1073741824xi8>
          memref.store %p33, %rec[%i33] : memref<1073741824xi8>
        } else {
          memref.store %c1_i8, %skip_map[%bidx] : memref<1073741824xi8>

          // Store quantized coeffs in zigzag order
          %qb = arith.muli %bidx, %c16 : index
          %qb1  = arith.addi %qb, %c1 : index
          %qb2  = arith.addi %qb, %c2 : index
          %qb3  = arith.addi %qb, %c3 : index
          %qb4  = arith.addi %qb, %c4 : index
          %idx5  = arith.constant 5 : index
          %idx6  = arith.constant 6 : index
          %idx7  = arith.constant 7 : index
          %idx8  = arith.constant 8 : index
          %idx9  = arith.constant 9 : index
          %idx10 = arith.constant 10 : index
          %idx11 = arith.constant 11 : index
          %idx12 = arith.constant 12 : index
          %idx13 = arith.constant 13 : index
          %idx14 = arith.constant 14 : index
          %idx15 = arith.constant 15 : index
          %qb5  = arith.addi %qb, %idx5 : index
          %qb6  = arith.addi %qb, %idx6 : index
          %qb7  = arith.addi %qb, %idx7 : index
          %qb8  = arith.addi %qb, %idx8 : index
          %qb9  = arith.addi %qb, %idx9 : index
          %qb10 = arith.addi %qb, %idx10 : index
          %qb11 = arith.addi %qb, %idx11 : index
          %qb12 = arith.addi %qb, %idx12 : index
          %qb13 = arith.addi %qb, %idx13 : index
          %qb14 = arith.addi %qb, %idx14 : index
          %qb15 = arith.addi %qb, %idx15 : index

          memref.store %q00, %q_out[%qb]   : memref<1073741824xi16>
          memref.store %q01, %q_out[%qb1]  : memref<1073741824xi16>
          memref.store %q10, %q_out[%qb2]  : memref<1073741824xi16>
          memref.store %q20, %q_out[%qb3]  : memref<1073741824xi16>
          memref.store %q11, %q_out[%qb4]  : memref<1073741824xi16>
          memref.store %q02, %q_out[%qb5]  : memref<1073741824xi16>
          memref.store %q03, %q_out[%qb6]  : memref<1073741824xi16>
          memref.store %q12, %q_out[%qb7]  : memref<1073741824xi16>
          memref.store %q21, %q_out[%qb8]  : memref<1073741824xi16>
          memref.store %q30, %q_out[%qb9]  : memref<1073741824xi16>
          memref.store %q31, %q_out[%qb10] : memref<1073741824xi16>
          memref.store %q22, %q_out[%qb11] : memref<1073741824xi16>
          memref.store %q13, %q_out[%qb12] : memref<1073741824xi16>
          memref.store %q23, %q_out[%qb13] : memref<1073741824xi16>
          memref.store %q32, %q_out[%qb14] : memref<1073741824xi16>
          memref.store %q33, %q_out[%qb15] : memref<1073741824xi16>

          // Inverse 2D 4x4 Orthonormal IDCT-II -> exact reconstructed frame
          %u00, %u01, %u02, %u03 = func.call @idct4_1d_row(%d00, %d01, %d02, %d03) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %u10, %u11, %u12, %u13 = func.call @idct4_1d_row(%d10, %d11, %d12, %d13) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %u20, %u21, %u22, %u23 = func.call @idct4_1d_row(%d20, %d21, %d22, %d23) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %u30, %u31, %u32, %u33 = func.call @idct4_1d_row(%d30, %d31, %d32, %d33) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)

          %e00, %e10, %e20, %e30 = func.call @idct4_1d_col(%u00, %u10, %u20, %u30) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %e01, %e11, %e21, %e31 = func.call @idct4_1d_col(%u01, %u11, %u21, %u31) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %e02, %e12, %e22, %e32 = func.call @idct4_1d_col(%u02, %u12, %u22, %u32) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %e03, %e13, %e23, %e33 = func.call @idct4_1d_col(%u03, %u13, %u23, %u33) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)

          %f00 = arith.addi %p00i, %e00 : i32
          %f01 = arith.addi %p01i, %e01 : i32
          %f02 = arith.addi %p02i, %e02 : i32
          %f03 = arith.addi %p03i, %e03 : i32
          %f10 = arith.addi %p10i, %e10 : i32
          %f11 = arith.addi %p11i, %e11 : i32
          %f12 = arith.addi %p12i, %e12 : i32
          %f13 = arith.addi %p13i, %e13 : i32
          %f20 = arith.addi %p20i, %e20 : i32
          %f21 = arith.addi %p21i, %e21 : i32
          %f22 = arith.addi %p22i, %e22 : i32
          %f23 = arith.addi %p23i, %e23 : i32
          %f30 = arith.addi %p30i, %e30 : i32
          %f31 = arith.addi %p31i, %e31 : i32
          %f32 = arith.addi %p32i, %e32 : i32
          %f33 = arith.addi %p33i, %e33 : i32

          %o00 = func.call @clamp_u8(%f00) : (i32) -> i8
          %o01 = func.call @clamp_u8(%f01) : (i32) -> i8
          %o02 = func.call @clamp_u8(%f02) : (i32) -> i8
          %o03 = func.call @clamp_u8(%f03) : (i32) -> i8
          %o10 = func.call @clamp_u8(%f10) : (i32) -> i8
          %o11 = func.call @clamp_u8(%f11) : (i32) -> i8
          %o12 = func.call @clamp_u8(%f12) : (i32) -> i8
          %o13 = func.call @clamp_u8(%f13) : (i32) -> i8
          %o20 = func.call @clamp_u8(%f20) : (i32) -> i8
          %o21 = func.call @clamp_u8(%f21) : (i32) -> i8
          %o22 = func.call @clamp_u8(%f22) : (i32) -> i8
          %o23 = func.call @clamp_u8(%f23) : (i32) -> i8
          %o30 = func.call @clamp_u8(%f30) : (i32) -> i8
          %o31 = func.call @clamp_u8(%f31) : (i32) -> i8
          %o32 = func.call @clamp_u8(%f32) : (i32) -> i8
          %o33 = func.call @clamp_u8(%f33) : (i32) -> i8

          memref.store %o00, %rec[%i00] : memref<1073741824xi8>
          memref.store %o01, %rec[%i01] : memref<1073741824xi8>
          memref.store %o02, %rec[%i02] : memref<1073741824xi8>
          memref.store %o03, %rec[%i03] : memref<1073741824xi8>
          memref.store %o10, %rec[%i10] : memref<1073741824xi8>
          memref.store %o11, %rec[%i11] : memref<1073741824xi8>
          memref.store %o12, %rec[%i12] : memref<1073741824xi8>
          memref.store %o13, %rec[%i13] : memref<1073741824xi8>
          memref.store %o20, %rec[%i20] : memref<1073741824xi8>
          memref.store %o21, %rec[%i21] : memref<1073741824xi8>
          memref.store %o22, %rec[%i22] : memref<1073741824xi8>
          memref.store %o23, %rec[%i23] : memref<1073741824xi8>
          memref.store %o30, %rec[%i30] : memref<1073741824xi8>
          memref.store %o31, %rec[%i31] : memref<1073741824xi8>
          memref.store %o32, %rec[%i32] : memref<1073741824xi8>
          memref.store %o33, %rec[%i33] : memref<1073741824xi8>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // Client Decoder 4x4 Strip Reconstructor (bit-exact match with encoder!)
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
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c9 = arith.constant 9 : index
    %c10 = arith.constant 10 : index
    %c11 = arith.constant 11 : index
    %c12 = arith.constant 12 : index
    %c13 = arith.constant 13 : index
    %c14 = arith.constant 14 : index
    %c15 = arith.constant 15 : index
    %c16 = arith.constant 16 : index

    %c0_i8  = arith.constant 0 : i8
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c5_i32 = arith.constant 5 : i32

    %qp_raw = arith.trunci %qp_i64 : i64 to i32
    %q0 = arith.maxsi %qp_raw, %c1_i32 : i32
    %q1_m = arith.muli %q0, %c5_i32 : i32
    %q1_n = arith.addi %q1_m, %c2_i32 : i32
    %q1_d = arith.divsi %q1_n, %c4_i32 : i32
    %q1 = arith.maxsi %c1_i32, %q1_d : i32
    %q2_m = arith.muli %q0, %c3_i32 : i32
    %q2_n = arith.addi %q2_m, %c1_i32 : i32
    %q2_d = arith.divsi %q2_n, %c2_i32 : i32
    %q2 = arith.maxsi %c1_i32, %q2_d : i32
    %q3 = arith.muli %q0, %c2_i32 : i32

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
        %px1 = arith.addi %px0, %c1 : index
        %px2 = arith.addi %px0, %c2 : index
        %px3 = arith.addi %px0, %c3 : index

        %i00 = arith.addi %r0, %px0 : index
        %i01 = arith.addi %r0, %px1 : index
        %i02 = arith.addi %r0, %px2 : index
        %i03 = arith.addi %r0, %px3 : index
        %i10 = arith.addi %r1, %px0 : index
        %i11 = arith.addi %r1, %px1 : index
        %i12 = arith.addi %r1, %px2 : index
        %i13 = arith.addi %r1, %px3 : index
        %i20 = arith.addi %r2, %px0 : index
        %i21 = arith.addi %r2, %px1 : index
        %i22 = arith.addi %r2, %px2 : index
        %i23 = arith.addi %r2, %px3 : index
        %i30 = arith.addi %r3, %px0 : index
        %i31 = arith.addi %r3, %px1 : index
        %i32 = arith.addi %r3, %px2 : index
        %i33 = arith.addi %r3, %px3 : index

        %bidx = arith.addi %brow, %bx : index
        %flag = memref.load %skip_map[%bidx] : memref<1073741824xi8>
        %is_skip = arith.cmpi eq, %flag, %c0_i8 : i8

        scf.if %is_skip {
          %v0 = vector.load %pred[%i00] : memref<1073741824xi8>, vector<4xi8>
          %v1 = vector.load %pred[%i10] : memref<1073741824xi8>, vector<4xi8>
          %v2 = vector.load %pred[%i20] : memref<1073741824xi8>, vector<4xi8>
          %v3 = vector.load %pred[%i30] : memref<1073741824xi8>, vector<4xi8>
          vector.store %v0, %rec[%i00] : memref<1073741824xi8>, vector<4xi8>
          vector.store %v1, %rec[%i10] : memref<1073741824xi8>, vector<4xi8>
          vector.store %v2, %rec[%i20] : memref<1073741824xi8>, vector<4xi8>
          vector.store %v3, %rec[%i30] : memref<1073741824xi8>, vector<4xi8>
        } else {
          %qb = arith.muli %bidx, %c16 : index
          %qb1  = arith.addi %qb, %c1 : index
          %qb2  = arith.addi %qb, %c2 : index
          %qb3  = arith.addi %qb, %c3 : index
          %qb4  = arith.addi %qb, %c4 : index
          %qb5  = arith.addi %qb, %c5 : index
          %qb6  = arith.addi %qb, %c6 : index
          %qb7  = arith.addi %qb, %c7 : index
          %qb8  = arith.addi %qb, %c8 : index
          %qb9  = arith.addi %qb, %c9 : index
          %qb10 = arith.addi %qb, %c10 : index
          %qb11 = arith.addi %qb, %c11 : index
          %qb12 = arith.addi %qb, %c12 : index
          %qb13 = arith.addi %qb, %c13 : index
          %qb14 = arith.addi %qb, %c14 : index
          %qb15 = arith.addi %qb, %c15 : index

          %z0  = memref.load %q_in[%qb]   : memref<1073741824xi16>
          %z1  = memref.load %q_in[%qb1]  : memref<1073741824xi16>
          %z2  = memref.load %q_in[%qb2]  : memref<1073741824xi16>
          %z3  = memref.load %q_in[%qb3]  : memref<1073741824xi16>
          %z4  = memref.load %q_in[%qb4]  : memref<1073741824xi16>
          %z5  = memref.load %q_in[%qb5]  : memref<1073741824xi16>
          %z6  = memref.load %q_in[%qb6]  : memref<1073741824xi16>
          %z7  = memref.load %q_in[%qb7]  : memref<1073741824xi16>
          %z8  = memref.load %q_in[%qb8]  : memref<1073741824xi16>
          %z9  = memref.load %q_in[%qb9]  : memref<1073741824xi16>
          %z10 = memref.load %q_in[%qb10] : memref<1073741824xi16>
          %z11 = memref.load %q_in[%qb11] : memref<1073741824xi16>
          %z12 = memref.load %q_in[%qb12] : memref<1073741824xi16>
          %z13 = memref.load %q_in[%qb13] : memref<1073741824xi16>
          %z14 = memref.load %q_in[%qb14] : memref<1073741824xi16>
          %z15 = memref.load %q_in[%qb15] : memref<1073741824xi16>

          %e0  = arith.extsi %z0  : i16 to i32
          %e1  = arith.extsi %z1  : i16 to i32
          %e2  = arith.extsi %z2  : i16 to i32
          %e3  = arith.extsi %z3  : i16 to i32
          %e4  = arith.extsi %z4  : i16 to i32
          %e5  = arith.extsi %z5  : i16 to i32
          %e6  = arith.extsi %z6  : i16 to i32
          %e7  = arith.extsi %z7  : i16 to i32
          %e8  = arith.extsi %z8  : i16 to i32
          %e9  = arith.extsi %z9  : i16 to i32
          %e10 = arith.extsi %z10 : i16 to i32
          %e11 = arith.extsi %z11 : i16 to i32
          %e12 = arith.extsi %z12 : i16 to i32
          %e13 = arith.extsi %z13 : i16 to i32
          %e14 = arith.extsi %z14 : i16 to i32
          %e15 = arith.extsi %z15 : i16 to i32

          // Dequantize inverse zigzag
          %d00 = arith.muli %e0,  %q0 : i32
          %d01 = arith.muli %e1,  %q1 : i32
          %d10 = arith.muli %e2,  %q1 : i32
          %d20 = arith.muli %e3,  %q1 : i32
          %d11 = arith.muli %e4,  %q1 : i32
          %d02 = arith.muli %e5,  %q1 : i32
          %d03 = arith.muli %e6,  %q2 : i32
          %d12 = arith.muli %e7,  %q2 : i32
          %d21 = arith.muli %e8,  %q2 : i32
          %d30 = arith.muli %e9,  %q2 : i32
          %d31 = arith.muli %e10, %q3 : i32
          %d22 = arith.muli %e11, %q3 : i32
          %d13 = arith.muli %e12, %q3 : i32
          %d23 = arith.muli %e13, %q3 : i32
          %d32 = arith.muli %e14, %q3 : i32
          %d33 = arith.muli %e15, %q3 : i32

          %u00, %u01, %u02, %u03 = func.call @idct4_1d_row(%d00, %d01, %d02, %d03) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %u10, %u11, %u12, %u13 = func.call @idct4_1d_row(%d10, %d11, %d12, %d13) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %u20, %u21, %u22, %u23 = func.call @idct4_1d_row(%d20, %d21, %d22, %d23) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %u30, %u31, %u32, %u33 = func.call @idct4_1d_row(%d30, %d31, %d32, %d33) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)

          %r00, %r10, %r20, %r30 = func.call @idct4_1d_col(%u00, %u10, %u20, %u30) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %r01, %r11, %r21, %r31 = func.call @idct4_1d_col(%u01, %u11, %u21, %u31) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %r02, %r12, %r22, %r32 = func.call @idct4_1d_col(%u02, %u12, %u22, %u32) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
          %r03, %r13, %r23, %r33 = func.call @idct4_1d_col(%u03, %u13, %u23, %u33) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)

          %p00 = memref.load %pred[%i00] : memref<1073741824xi8>
          %p01 = memref.load %pred[%i01] : memref<1073741824xi8>
          %p02 = memref.load %pred[%i02] : memref<1073741824xi8>
          %p03 = memref.load %pred[%i03] : memref<1073741824xi8>
          %p10 = memref.load %pred[%i10] : memref<1073741824xi8>
          %p11 = memref.load %pred[%i11] : memref<1073741824xi8>
          %p12 = memref.load %pred[%i12] : memref<1073741824xi8>
          %p13 = memref.load %pred[%i13] : memref<1073741824xi8>
          %p20 = memref.load %pred[%i20] : memref<1073741824xi8>
          %p21 = memref.load %pred[%i21] : memref<1073741824xi8>
          %p22 = memref.load %pred[%i22] : memref<1073741824xi8>
          %p23 = memref.load %pred[%i23] : memref<1073741824xi8>
          %p30 = memref.load %pred[%i30] : memref<1073741824xi8>
          %p31 = memref.load %pred[%i31] : memref<1073741824xi8>
          %p32 = memref.load %pred[%i32] : memref<1073741824xi8>
          %p33 = memref.load %pred[%i33] : memref<1073741824xi8>

          %p00i = arith.extui %p00 : i8 to i32
          %p01i = arith.extui %p01 : i8 to i32
          %p02i = arith.extui %p02 : i8 to i32
          %p03i = arith.extui %p03 : i8 to i32
          %p10i = arith.extui %p10 : i8 to i32
          %p11i = arith.extui %p11 : i8 to i32
          %p12i = arith.extui %p12 : i8 to i32
          %p13i = arith.extui %p13 : i8 to i32
          %p20i = arith.extui %p20 : i8 to i32
          %p21i = arith.extui %p21 : i8 to i32
          %p22i = arith.extui %p22 : i8 to i32
          %p23i = arith.extui %p23 : i8 to i32
          %p30i = arith.extui %p30 : i8 to i32
          %p31i = arith.extui %p31 : i8 to i32
          %p32i = arith.extui %p32 : i8 to i32
          %p33i = arith.extui %p33 : i8 to i32

          %f00 = arith.addi %p00i, %r00 : i32
          %f01 = arith.addi %p01i, %r01 : i32
          %f02 = arith.addi %p02i, %r02 : i32
          %f03 = arith.addi %p03i, %r03 : i32
          %f10 = arith.addi %p10i, %r10 : i32
          %f11 = arith.addi %p11i, %r11 : i32
          %f12 = arith.addi %p12i, %r12 : i32
          %f13 = arith.addi %p13i, %r13 : i32
          %f20 = arith.addi %p20i, %r20 : i32
          %f21 = arith.addi %p21i, %r21 : i32
          %f22 = arith.addi %p22i, %r22 : i32
          %f23 = arith.addi %p23i, %r23 : i32
          %f30 = arith.addi %p30i, %r30 : i32
          %f31 = arith.addi %p31i, %r31 : i32
          %f32 = arith.addi %p32i, %r32 : i32
          %f33 = arith.addi %p33i, %r33 : i32

          %o00 = func.call @clamp_u8(%f00) : (i32) -> i8
          %o01 = func.call @clamp_u8(%f01) : (i32) -> i8
          %o02 = func.call @clamp_u8(%f02) : (i32) -> i8
          %o03 = func.call @clamp_u8(%f03) : (i32) -> i8
          %o10 = func.call @clamp_u8(%f10) : (i32) -> i8
          %o11 = func.call @clamp_u8(%f11) : (i32) -> i8
          %o12 = func.call @clamp_u8(%f12) : (i32) -> i8
          %o13 = func.call @clamp_u8(%f13) : (i32) -> i8
          %o20 = func.call @clamp_u8(%f20) : (i32) -> i8
          %o21 = func.call @clamp_u8(%f21) : (i32) -> i8
          %o22 = func.call @clamp_u8(%f22) : (i32) -> i8
          %o23 = func.call @clamp_u8(%f23) : (i32) -> i8
          %o30 = func.call @clamp_u8(%f30) : (i32) -> i8
          %o31 = func.call @clamp_u8(%f31) : (i32) -> i8
          %o32 = func.call @clamp_u8(%f32) : (i32) -> i8
          %o33 = func.call @clamp_u8(%f33) : (i32) -> i8

          memref.store %o00, %rec[%i00] : memref<1073741824xi8>
          memref.store %o01, %rec[%i01] : memref<1073741824xi8>
          memref.store %o02, %rec[%i02] : memref<1073741824xi8>
          memref.store %o03, %rec[%i03] : memref<1073741824xi8>
          memref.store %o10, %rec[%i10] : memref<1073741824xi8>
          memref.store %o11, %rec[%i11] : memref<1073741824xi8>
          memref.store %o12, %rec[%i12] : memref<1073741824xi8>
          memref.store %o13, %rec[%i13] : memref<1073741824xi8>
          memref.store %o20, %rec[%i20] : memref<1073741824xi8>
          memref.store %o21, %rec[%i21] : memref<1073741824xi8>
          memref.store %o22, %rec[%i22] : memref<1073741824xi8>
          memref.store %o23, %rec[%i23] : memref<1073741824xi8>
          memref.store %o30, %rec[%i30] : memref<1073741824xi8>
          memref.store %o31, %rec[%i31] : memref<1073741824xi8>
          memref.store %o32, %rec[%i32] : memref<1073741824xi8>
          memref.store %o33, %rec[%i33] : memref<1073741824xi8>
        }
      }
    }
    return
  }
}
