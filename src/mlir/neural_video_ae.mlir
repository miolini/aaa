// Adaptive Audio-visual Autoencoder (AAA3) — Full-Frame Multi-Level Learned Convolutional
// Lifting Neural Video Autoencoder (Pure MLIR)
//
// ZERO block splitting! ZERO classical DCT! ZERO block ME/MC! ZERO motion vectors!
// Feeds the ENTIRE full-resolution video plane (up to 3840x2160) as one continuous 2D tensor
// through a 5-level overlapping learned convolutional lifting autoencoder (receptive field 63x63):
//   1. @aaa_ff_init_weights          : Initializes 5-level Q10 learned conv weights (p_h, u_h, p_v, u_v).
//   2. @aaa_ff_residual_in_strip     : Full-frame Q2 residual entry (src - pred) << 2.
//   3. @aaa_ff_recon_out_strip       : Full-frame Q2 synthesis exit clamp(pred + (z + 2) >> 2).
//   4. @aaa_ff_fwd_h_strip           : Full-row overlapping learned horizontal conv lifting layer.
//   5. @aaa_ff_fwd_v_strip           : Full-col 8-wide SIMD overlapping learned vertical conv layer.
//   6. @aaa_ff_inv_v_strip           : Bit-exact inverse vertical learned conv synthesis layer.
//   7. @aaa_ff_inv_h_strip           : Bit-exact inverse horizontal learned conv synthesis layer.
//   8. @aaa_ff_quant_subband         : Continuous subband perceptual soft-shrink bottleneck + active flag.
//   9. @aaa_ff_dequant_subband       : Continuous subband dequantization (or fast zero-band fill).
//  10. @aaa_neural_temp_predict_strip: Full-frame SIMD dilated 3x3 neural temporal conv layer.
//  11. @aaa_neural_synth_cnn         : Full-frame client self-adapting 3x3 post-synthesis CNN.

module {
  func.func private @clamp_u8_vec8(%v: vector<8xi32>) -> vector<8xi8> {
    %zero = arith.constant dense<0> : vector<8xi32>
    %c255 = arith.constant dense<255> : vector<8xi32>
    %hi = arith.minsi %v, %c255 : vector<8xi32>
    %lo = arith.maxsi %hi, %zero : vector<8xi32>
    %out = arith.trunci %lo : vector<8xi32> to vector<8xi8>
    return %out : vector<8xi8>
  }

  // ---------------------------------------------------------------------------
  // 1. Initialize 5-level full-frame learned convolutional lifting weights [64 x i16]
  //    Per level l in 0..4 (stride 8): [p0_h, p1_h, u0_h, u1_h, p0_v, p1_v, u0_v, u1_v] in Q10
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_init_weights(%w: memref<64xi16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c5 = arith.constant 5 : index
    %c8 = arith.constant 8 : index
    %init = arith.constant dense<[512, 512, 256, 256, 512, 512, 256, 256]> : vector<8xi16>
    scf.for %l = %c0 to %c5 step %c1 {
      %off = arith.muli %l, %c8 : index
      vector.store %init, %w[%off] : memref<64xi16>, vector<8xi16>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Full-Frame Residual Input Strip: z[y, x] = (src[y, x] - base) << 2  (Q2 precision)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_residual_in_strip(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %z: memref<1073741824xi16>,
      %w: i64, %h: i64, %is_inter: i64,
      %y_s: i64, %y_e: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i64 = arith.constant 0 : i64
    %inter = arith.cmpi ne, %is_inter, %c0_i64 : i64
    %v128 = arith.constant dense<128> : vector<8xi16>
    %v2   = arith.constant dense<2>   : vector<8xi16>

    %wi = arith.index_cast %w : i64 to index
    %ys = arith.index_cast %y_s : i64 to index
    %ye = arith.index_cast %y_e : i64 to index

    scf.for %y = %ys to %ye step %c1 {
      %row = arith.muli %y, %wi : index
      scf.if %inter {
        scf.for %x = %c0 to %wi step %c8 {
          %idx = arith.addi %row, %x : index
          %sb = vector.load %src[%idx]  : memref<1073741824xi8>, vector<8xi8>
          %pb = vector.load %prev[%idx] : memref<1073741824xi8>, vector<8xi8>
          %su = arith.extui %sb : vector<8xi8> to vector<8xi16>
          %pu = arith.extui %pb : vector<8xi8> to vector<8xi16>
          %df = arith.subi %su, %pu : vector<8xi16>
          %q2 = arith.shli %df, %v2 : vector<8xi16>
          vector.store %q2, %z[%idx] : memref<1073741824xi16>, vector<8xi16>
        }
      } else {
        scf.for %x = %c0 to %wi step %c8 {
          %idx = arith.addi %row, %x : index
          %sb = vector.load %src[%idx] : memref<1073741824xi8>, vector<8xi8>
          %su = arith.extui %sb : vector<8xi8> to vector<8xi16>
          %df = arith.subi %su, %v128 : vector<8xi16>
          %q2 = arith.shli %df, %v2 : vector<8xi16>
          vector.store %q2, %z[%idx] : memref<1073741824xi16>, vector<8xi16>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 3. Full-Frame Synthesis Output Strip: rec[y, x] = clamp_u8(base + ((z[y, x] + 2) >> 2))
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_recon_out_strip(
      %z: memref<1073741824xi16>,
      %prev: memref<1073741824xi8>,
      %rec: memref<1073741824xi8>,
      %w: i64, %h: i64, %is_inter: i64,
      %y_s: i64, %y_e: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i64 = arith.constant 0 : i64
    %inter = arith.cmpi ne, %is_inter, %c0_i64 : i64
    %v128 = arith.constant dense<128> : vector<8xi32>
    %v2   = arith.constant dense<2>   : vector<8xi32>

    %wi = arith.index_cast %w : i64 to index
    %ys = arith.index_cast %y_s : i64 to index
    %ye = arith.index_cast %y_e : i64 to index

    scf.for %y = %ys to %ye step %c1 {
      %row = arith.muli %y, %wi : index
      scf.if %inter {
        scf.for %x = %c0 to %wi step %c8 {
          %idx = arith.addi %row, %x : index
          %zv = vector.load %z[%idx] : memref<1073741824xi16>, vector<8xi16>
          %z32 = arith.extsi %zv : vector<8xi16> to vector<8xi32>
          %zr = arith.addi %z32, %v2 : vector<8xi32>
          %zs = arith.shrsi %zr, %v2 : vector<8xi32>
          %pb = vector.load %prev[%idx] : memref<1073741824xi8>, vector<8xi8>
          %p32 = arith.extui %pb : vector<8xi8> to vector<8xi32>
          %sum = arith.addi %p32, %zs : vector<8xi32>
          %out = func.call @clamp_u8_vec8(%sum) : (vector<8xi32>) -> vector<8xi8>
          vector.store %out, %rec[%idx] : memref<1073741824xi8>, vector<8xi8>
        }
      } else {
        scf.for %x = %c0 to %wi step %c8 {
          %idx = arith.addi %row, %x : index
          %zv = vector.load %z[%idx] : memref<1073741824xi16>, vector<8xi16>
          %z32 = arith.extsi %zv : vector<8xi16> to vector<8xi32>
          %zr = arith.addi %z32, %v2 : vector<8xi32>
          %zs = arith.shrsi %zr, %v2 : vector<8xi32>
          %sum = arith.addi %v128, %zs : vector<8xi32>
          %out = func.call @clamp_u8_vec8(%sum) : (vector<8xi32>) -> vector<8xi8>
          vector.store %out, %rec[%idx] : memref<1073741824xi8>, vector<8xi8>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 4. Full-Row Overlapping Learned Horizontal Convolutional Lifting Layer (Forward)
  //    Operates continuously over entire row [0 .. cur_w - 1] (ZERO block borders!).
  //    Stores coarse [0 .. cur_w/2 - 1] and detail [cur_w/2 .. cur_w - 1] in-place.
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_fwd_h_strip(
      %z: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %y_s: i64, %y_e: i64,
      %p0_i64: i64, %p1_i64: i64, %u0_i64: i64, %u1_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10  : i32

    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w  : i64 to index
    %m  = arith.divui %cw, %c2 : index
    %mm1 = arith.subi %m, %c1 : index
    %ys = arith.index_cast %y_s : i64 to index
    %ye = arith.index_cast %y_e : i64 to index

    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %u0 = arith.trunci %u0_i64 : i64 to i32
    %u1 = arith.trunci %u1_i64 : i64 to i32

    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vu0 = vector.broadcast %u0 : i32 to vector<8xi32>
    %vu1 = vector.broadcast %u1 : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    // L1 stack scratch for 1 row (supports up to 4096 width -> M <= 2048 -> 8 KB total!)
    %ev = memref.alloca() : memref<2056xi16>
    %od = memref.alloca() : memref<2056xi16>
    %dt = memref.alloca() : memref<2056xi16>

    %m_v_end = arith.subi %mm1, %c8 : index
    %has_vec = arith.cmpi uge, %mm1, %c8 : index
    %mn8 = arith.divui %m, %c8 : index
    %m8 = arith.muli %mn8, %c8 : index

    scf.for %y = %ys to %ye step %c1 {
      %row = arith.muli %y, %st : index
      // SIMD-vectorized deinterleave full row (uzp1/uzp2 on NEON, shuffle on AVX/WASM SIMD128!)
      scf.for %i = %c0 to %m8 step %c8 {
        %i2 = arith.muli %i, %c2 : index
        %ie = arith.addi %row, %i2 : index
        %v16 = vector.load %z[%ie] : memref<1073741824xi16>, vector<16xi16>
        %ve = vector.shuffle %v16, %v16 [0, 2, 4, 6, 8, 10, 12, 14] : vector<16xi16>, vector<16xi16>
        %vo = vector.shuffle %v16, %v16 [1, 3, 5, 7, 9, 11, 13, 15] : vector<16xi16>, vector<16xi16>
        vector.store %ve, %ev[%i] : memref<2056xi16>, vector<8xi16>
        vector.store %vo, %od[%i] : memref<2056xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %i2 = arith.muli %i, %c2 : index
        %i2p1 = arith.addi %i2, %c1 : index
        %ie = arith.addi %row, %i2 : index
        %io = arith.addi %row, %i2p1 : index
        %ve = memref.load %z[%ie] : memref<1073741824xi16>
        %vo = memref.load %z[%io] : memref<1073741824xi16>
        memref.store %ve, %ev[%i] : memref<2056xi16>
        memref.store %vo, %od[%i] : memref<2056xi16>
      }
      // Replicate last even sample at ev[m] so ev[i+1] is branchless for all i in [0, m)
      %ev_last = memref.load %ev[%mm1] : memref<2056xi16>
      memref.store %ev_last, %ev[%m] : memref<2056xi16>

      // Detail predict conv: d[i] = od[i] - ((p0*ev[i] + p1*ev[i+1] + 512) >> 10)
      %i_after_d = scf.if %has_vec -> (index) {
        %fin = scf.for %i = %c0 to %m_v_end step %c8 iter_args(%lx = %c0) -> (index) {
          %ip1 = arith.addi %i, %c1 : index
          %ve0 = vector.load %ev[%i]   : memref<2056xi16>, vector<8xi16>
          %ve1 = vector.load %ev[%ip1] : memref<2056xi16>, vector<8xi16>
          %vo0 = vector.load %od[%i]   : memref<2056xi16>, vector<8xi16>
          %e0 = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
          %e1 = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
          %o0 = arith.extsi %vo0 : vector<8xi16> to vector<8xi32>
          %m0 = arith.muli %e0, %vp0 : vector<8xi32>
          %m1 = arith.muli %e1, %vp1 : vector<8xi32>
          %s0 = arith.addi %m0, %m1 : vector<8xi32>
          %sr = arith.addi %s0, %v512 : vector<8xi32>
          %pr = arith.shrsi %sr, %v10 : vector<8xi32>
          %dv = arith.subi %o0, %pr : vector<8xi32>
          %d16 = arith.trunci %dv : vector<8xi32> to vector<8xi16>
          vector.store %d16, %dt[%i] : memref<2056xi16>, vector<8xi16>
          %dst_d = arith.addi %row, %m : index
          %dst_di = arith.addi %dst_d, %i : index
          vector.store %d16, %z[%dst_di] : memref<1073741824xi16>, vector<8xi16>
          %nx = arith.addi %i, %c8 : index
          scf.yield %nx : index
        }
        scf.yield %fin : index
      } else {
        scf.yield %c0 : index
      }
      scf.for %i = %i_after_d to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %e0s = memref.load %ev[%i]   : memref<2056xi16>
        %e1s = memref.load %ev[%ip1] : memref<2056xi16>
        %o0s = memref.load %od[%i]   : memref<2056xi16>
        %e0 = arith.extsi %e0s : i16 to i32
        %e1 = arith.extsi %e1s : i16 to i32
        %o0 = arith.extsi %o0s : i16 to i32
        %m0 = arith.muli %e0, %p0 : i32
        %m1 = arith.muli %e1, %p1 : i32
        %s0 = arith.addi %m0, %m1 : i32
        %sr = arith.addi %s0, %c512 : i32
        %pr = arith.shrsi %sr, %c10 : i32
        %dv = arith.subi %o0, %pr : i32
        %d16 = arith.trunci %dv : i32 to i16
        memref.store %d16, %dt[%i] : memref<2056xi16>
        %dst_d = arith.addi %row, %m : index
        %dst_di = arith.addi %dst_d, %i : index
        memref.store %d16, %z[%dst_di] : memref<1073741824xi16>
      }

      // Coarse update conv: c[i] = ev[i] + ((u0*d[i-1] + u1*d[i] + 512) >> 10)
      // Handle i = 0 (mirror d[-1] = d[0])
      %d0s = memref.load %dt[%c0] : memref<2056xi16>
      %e00s = memref.load %ev[%c0] : memref<2056xi16>
      %d0i = arith.extsi %d0s : i16 to i32
      %e00i = arith.extsi %e00s : i16 to i32
      %u01 = arith.addi %u0, %u1 : i32
      %up0 = arith.muli %d0i, %u01 : i32
      %ur0 = arith.addi %up0, %c512 : i32
      %us0 = arith.shrsi %ur0, %c10 : i32
      %c0v = arith.addi %e00i, %us0 : i32
      %c0_16 = arith.trunci %c0v : i32 to i16
      memref.store %c0_16, %z[%row] : memref<1073741824xi16>

      %i_after_u = scf.if %has_vec -> (index) {
        %fin = scf.for %i = %c1 to %m_v_end step %c8 iter_args(%lx = %c1) -> (index) {
          %im1 = arith.subi %i, %c1 : index
          %vd0 = vector.load %dt[%im1] : memref<2056xi16>, vector<8xi16>
          %vd1 = vector.load %dt[%i]   : memref<2056xi16>, vector<8xi16>
          %ve0 = vector.load %ev[%i]   : memref<2056xi16>, vector<8xi16>
          %d0 = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
          %d1 = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
          %e0 = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
          %m0 = arith.muli %d0, %vu0 : vector<8xi32>
          %m1 = arith.muli %d1, %vu1 : vector<8xi32>
          %s0 = arith.addi %m0, %m1 : vector<8xi32>
          %sr = arith.addi %s0, %v512 : vector<8xi32>
          %up = arith.shrsi %sr, %v10 : vector<8xi32>
          %cv = arith.addi %e0, %up : vector<8xi32>
          %c16 = arith.trunci %cv : vector<8xi32> to vector<8xi16>
          %dst_ci = arith.addi %row, %i : index
          vector.store %c16, %z[%dst_ci] : memref<1073741824xi16>, vector<8xi16>
          %nx = arith.addi %i, %c8 : index
          scf.yield %nx : index
        }
        scf.yield %fin : index
      } else {
        scf.yield %c1 : index
      }
      scf.for %i = %i_after_u to %m step %c1 {
        %im1 = arith.subi %i, %c1 : index
        %d0s_t = memref.load %dt[%im1] : memref<2056xi16>
        %d1s_t = memref.load %dt[%i]   : memref<2056xi16>
        %e0s_t = memref.load %ev[%i]   : memref<2056xi16>
        %d0i_t = arith.extsi %d0s_t : i16 to i32
        %d1i_t = arith.extsi %d1s_t : i16 to i32
        %e0i_t = arith.extsi %e0s_t : i16 to i32
        %m0 = arith.muli %d0i_t, %u0 : i32
        %m1 = arith.muli %d1i_t, %u1 : i32
        %s0 = arith.addi %m0, %m1 : i32
        %sr = arith.addi %s0, %c512 : i32
        %up = arith.shrsi %sr, %c10 : i32
        %cv = arith.addi %e0i_t, %up : i32
        %c16 = arith.trunci %cv : i32 to i16
        %dst_ci = arith.addi %row, %i : index
        memref.store %c16, %z[%dst_ci] : memref<1073741824xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 5. Full-Column 8-Wide SIMD Overlapping Learned Vertical Conv Lifting (Forward)
  //    Processes 8 adjacent full columns in parallel across [0 .. cur_h - 1]!
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_fwd_v_strip(
      %z: memref<1073741824xi16>,
      %stride: i64, %cur_h: i64, %x_s: i64, %x_e: i64,
      %p0_i64: i64, %p1_i64: i64, %u0_i64: i64, %u1_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10  : i32

    %st = arith.index_cast %stride : i64 to index
    %ch = arith.index_cast %cur_h  : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %mm1 = arith.subi %m, %c1 : index
    %xs = arith.index_cast %x_s : i64 to index
    %xe = arith.index_cast %x_e : i64 to index

    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %u0 = arith.trunci %u0_i64 : i64 to i32
    %u1 = arith.trunci %u1_i64 : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vu0 = vector.broadcast %u0 : i32 to vector<8xi32>
    %vu1 = vector.broadcast %u1 : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    // 8-column vertical scratch (up to cur_h = 2304 -> m <= 1152 -> 18 KB each!)
    %ev = memref.alloca() : memref<9224xi16>
    %od = memref.alloca() : memref<9224xi16>
    %dt = memref.alloca() : memref<9224xi16>

    %x_rem = arith.subi %xe, %xs : index
    %has_v8 = arith.cmpi uge, %x_rem, %c8 : index
    %x_v8_end = scf.if %has_v8 -> (index) {
      %n8 = arith.divui %x_rem, %c8 : index
      %w8 = arith.muli %n8, %c8 : index
      %e8 = arith.addi %xs, %w8 : index
      scf.yield %e8 : index
    } else {
      scf.yield %xs : index
    }

    // Main 8-wide SIMD column loop
    scf.for %x = %xs to %x_v8_end step %c8 {
      scf.for %i = %c0 to %m step %c1 {
        %y2 = arith.muli %i, %c2 : index
        %y2p1 = arith.addi %y2, %c1 : index
        %re = arith.muli %y2, %st : index
        %ro = arith.muli %y2p1, %st : index
        %ie = arith.addi %re, %x : index
        %io = arith.addi %ro, %x : index
        %ve = vector.load %z[%ie] : memref<1073741824xi16>, vector<8xi16>
        %vo = vector.load %z[%io] : memref<1073741824xi16>, vector<8xi16>
        %si = arith.muli %i, %c8 : index
        vector.store %ve, %ev[%si] : memref<9224xi16>, vector<8xi16>
        vector.store %vo, %od[%si] : memref<9224xi16>, vector<8xi16>
      }
      %slast = arith.muli %mm1, %c8 : index
      %sm = arith.muli %m, %c8 : index
      %vlast = vector.load %ev[%slast] : memref<9224xi16>, vector<8xi16>
      vector.store %vlast, %ev[%sm] : memref<9224xi16>, vector<8xi16>

      scf.for %i = %c0 to %m step %c1 {
        %si = arith.muli %i, %c8 : index
        %sip = arith.addi %si, %c8 : index
        %ve0 = vector.load %ev[%si]  : memref<9224xi16>, vector<8xi16>
        %ve1 = vector.load %ev[%sip] : memref<9224xi16>, vector<8xi16>
        %vo0 = vector.load %od[%si]  : memref<9224xi16>, vector<8xi16>
        %e0 = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %e1 = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %o0 = arith.extsi %vo0 : vector<8xi16> to vector<8xi32>
        %m0 = arith.muli %e0, %vp0 : vector<8xi32>
        %m1 = arith.muli %e1, %vp1 : vector<8xi32>
        %s0 = arith.addi %m0, %m1 : vector<8xi32>
        %sr = arith.addi %s0, %v512 : vector<8xi32>
        %pr = arith.shrsi %sr, %v10 : vector<8xi32>
        %dv = arith.subi %o0, %pr : vector<8xi32>
        %d16 = arith.trunci %dv : vector<8xi32> to vector<8xi16>
        vector.store %d16, %dt[%si] : memref<9224xi16>, vector<8xi16>
        %yd = arith.addi %m, %i : index
        %rd = arith.muli %yd, %st : index
        %id = arith.addi %rd, %x : index
        vector.store %d16, %z[%id] : memref<1073741824xi16>, vector<8xi16>
      }

      scf.for %i = %c0 to %m step %c1 {
        %si = arith.muli %i, %c8 : index
        %is0 = arith.cmpi eq, %i, %c0 : index
        %sim = scf.if %is0 -> (index) {
          scf.yield %c0 : index
        } else {
          %pm = arith.subi %si, %c8 : index
          scf.yield %pm : index
        }
        %vd0 = vector.load %dt[%sim] : memref<9224xi16>, vector<8xi16>
        %vd1 = vector.load %dt[%si]  : memref<9224xi16>, vector<8xi16>
        %ve0 = vector.load %ev[%si]  : memref<9224xi16>, vector<8xi16>
        %d0 = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %d1 = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
        %e0 = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %m0 = arith.muli %d0, %vu0 : vector<8xi32>
        %m1 = arith.muli %d1, %vu1 : vector<8xi32>
        %s0 = arith.addi %m0, %m1 : vector<8xi32>
        %sr = arith.addi %s0, %v512 : vector<8xi32>
        %up = arith.shrsi %sr, %v10 : vector<8xi32>
        %cv = arith.addi %e0, %up : vector<8xi32>
        %c16 = arith.trunci %cv : vector<8xi32> to vector<8xi16>
        %rc = arith.muli %i, %st : index
        %ic = arith.addi %rc, %x : index
        vector.store %c16, %z[%ic] : memref<1073741824xi16>, vector<8xi16>
      }
    }

    // Scalar tail columns (for coarse levels where cur_w is not divisible by 8)
    scf.for %x = %x_v8_end to %xe step %c1 {
      scf.for %i = %c0 to %m step %c1 {
        %y2 = arith.muli %i, %c2 : index
        %y2p1 = arith.addi %y2, %c1 : index
        %re = arith.muli %y2, %st : index
        %ro = arith.muli %y2p1, %st : index
        %ie = arith.addi %re, %x : index
        %io = arith.addi %ro, %x : index
        %ve = memref.load %z[%ie] : memref<1073741824xi16>
        %vo = memref.load %z[%io] : memref<1073741824xi16>
        memref.store %ve, %ev[%i] : memref<9224xi16>
        memref.store %vo, %od[%i] : memref<9224xi16>
      }
      %el = memref.load %ev[%mm1] : memref<9224xi16>
      memref.store %el, %ev[%m] : memref<9224xi16>
      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %e0s = memref.load %ev[%i]   : memref<9224xi16>
        %e1s = memref.load %ev[%ip1] : memref<9224xi16>
        %o0s = memref.load %od[%i]   : memref<9224xi16>
        %e0 = arith.extsi %e0s : i16 to i32
        %e1 = arith.extsi %e1s : i16 to i32
        %o0 = arith.extsi %o0s : i16 to i32
        %m0 = arith.muli %e0, %p0 : i32
        %m1 = arith.muli %e1, %p1 : i32
        %s0 = arith.addi %m0, %m1 : i32
        %sr = arith.addi %s0, %c512 : i32
        %pr = arith.shrsi %sr, %c10 : i32
        %dv = arith.subi %o0, %pr : i32
        %d16 = arith.trunci %dv : i32 to i16
        memref.store %d16, %dt[%i] : memref<9224xi16>
        %yd = arith.addi %m, %i : index
        %rd = arith.muli %yd, %st : index
        %id = arith.addi %rd, %x : index
        memref.store %d16, %z[%id] : memref<1073741824xi16>
      }
      scf.for %i = %c0 to %m step %c1 {
        %is0 = arith.cmpi eq, %i, %c0 : index
        %im1 = scf.if %is0 -> (index) {
          scf.yield %c0 : index
        } else {
          %pm = arith.subi %i, %c1 : index
          scf.yield %pm : index
        }
        %d0s = memref.load %dt[%im1] : memref<9224xi16>
        %d1s = memref.load %dt[%i]   : memref<9224xi16>
        %e0s = memref.load %ev[%i]   : memref<9224xi16>
        %d0 = arith.extsi %d0s : i16 to i32
        %d1 = arith.extsi %d1s : i16 to i32
        %e0 = arith.extsi %e0s : i16 to i32
        %m0 = arith.muli %d0, %u0 : i32
        %m1 = arith.muli %d1, %u1 : i32
        %s0 = arith.addi %m0, %m1 : i32
        %sr = arith.addi %s0, %c512 : i32
        %up = arith.shrsi %sr, %c10 : i32
        %cv = arith.addi %e0, %up : i32
        %c16 = arith.trunci %cv : i32 to i16
        %rc = arith.muli %i, %st : index
        %ic = arith.addi %rc, %x : index
        memref.store %c16, %z[%ic] : memref<1073741824xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 6. Full-Column 8-Wide SIMD Exact Inverse Learned Vertical Conv Lifting
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_inv_v_strip(
      %z: memref<1073741824xi16>,
      %stride: i64, %cur_h: i64, %x_s: i64, %x_e: i64,
      %p0_i64: i64, %p1_i64: i64, %u0_i64: i64, %u1_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10  : i32

    %st = arith.index_cast %stride : i64 to index
    %ch = arith.index_cast %cur_h  : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %mm1 = arith.subi %m, %c1 : index
    %xs = arith.index_cast %x_s : i64 to index
    %xe = arith.index_cast %x_e : i64 to index

    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %u0 = arith.trunci %u0_i64 : i64 to i32
    %u1 = arith.trunci %u1_i64 : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vu0 = vector.broadcast %u0 : i32 to vector<8xi32>
    %vu1 = vector.broadcast %u1 : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    %ev = memref.alloca() : memref<9224xi16>
    %dt = memref.alloca() : memref<9224xi16>

    %x_rem = arith.subi %xe, %xs : index
    %has_v8 = arith.cmpi uge, %x_rem, %c8 : index
    %x_v8_end = scf.if %has_v8 -> (index) {
      %n8 = arith.divui %x_rem, %c8 : index
      %w8 = arith.muli %n8, %c8 : index
      %e8 = arith.addi %xs, %w8 : index
      scf.yield %e8 : index
    } else {
      scf.yield %xs : index
    }

    scf.for %x = %xs to %x_v8_end step %c8 {
      // Load detail column first
      scf.for %i = %c0 to %m step %c1 {
        %yd = arith.addi %m, %i : index
        %rd = arith.muli %yd, %st : index
        %id = arith.addi %rd, %x : index
        %vd = vector.load %z[%id] : memref<1073741824xi16>, vector<8xi16>
        %si = arith.muli %i, %c8 : index
        vector.store %vd, %dt[%si] : memref<9224xi16>, vector<8xi16>
      }
      // Undo update: ev[i] = c[i] - ((u0*d[i-1] + u1*d[i] + 512) >> 10)
      scf.for %i = %c0 to %m step %c1 {
        %si = arith.muli %i, %c8 : index
        %is0 = arith.cmpi eq, %i, %c0 : index
        %sim = scf.if %is0 -> (index) {
          scf.yield %c0 : index
        } else {
          %pm = arith.subi %si, %c8 : index
          scf.yield %pm : index
        }
        %rc = arith.muli %i, %st : index
        %ic = arith.addi %rc, %x : index
        %vc0 = vector.load %z[%ic] : memref<1073741824xi16>, vector<8xi16>
        %vd0 = vector.load %dt[%sim] : memref<9224xi16>, vector<8xi16>
        %vd1 = vector.load %dt[%si]  : memref<9224xi16>, vector<8xi16>
        %c0v = arith.extsi %vc0 : vector<8xi16> to vector<8xi32>
        %d0  = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %d1  = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
        %m0 = arith.muli %d0, %vu0 : vector<8xi32>
        %m1 = arith.muli %d1, %vu1 : vector<8xi32>
        %s0 = arith.addi %m0, %m1 : vector<8xi32>
        %sr = arith.addi %s0, %v512 : vector<8xi32>
        %up = arith.shrsi %sr, %v10 : vector<8xi32>
        %e0 = arith.subi %c0v, %up : vector<8xi32>
        %e16 = arith.trunci %e0 : vector<8xi32> to vector<8xi16>
        vector.store %e16, %ev[%si] : memref<9224xi16>, vector<8xi16>
      }
      %slast = arith.muli %mm1, %c8 : index
      %sm = arith.muli %m, %c8 : index
      %vlast = vector.load %ev[%slast] : memref<9224xi16>, vector<8xi16>
      vector.store %vlast, %ev[%sm] : memref<9224xi16>, vector<8xi16>

      // Undo predict & interleave back to z[2i], z[2i+1]
      scf.for %i = %c0 to %m step %c1 {
        %si = arith.muli %i, %c8 : index
        %sip = arith.addi %si, %c8 : index
        %ve0 = vector.load %ev[%si]  : memref<9224xi16>, vector<8xi16>
        %ve1 = vector.load %ev[%sip] : memref<9224xi16>, vector<8xi16>
        %vd0 = vector.load %dt[%si]  : memref<9224xi16>, vector<8xi16>
        %e0 = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %e1 = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %d0 = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %m0 = arith.muli %e0, %vp0 : vector<8xi32>
        %m1 = arith.muli %e1, %vp1 : vector<8xi32>
        %s0 = arith.addi %m0, %m1 : vector<8xi32>
        %sr = arith.addi %s0, %v512 : vector<8xi32>
        %pr = arith.shrsi %sr, %v10 : vector<8xi32>
        %ov = arith.addi %d0, %pr : vector<8xi32>
        %o16 = arith.trunci %ov : vector<8xi32> to vector<8xi16>

        %y2 = arith.muli %i, %c2 : index
        %y2p1 = arith.addi %y2, %c1 : index
        %re = arith.muli %y2, %st : index
        %ro = arith.muli %y2p1, %st : index
        %ie = arith.addi %re, %x : index
        %io = arith.addi %ro, %x : index
        vector.store %ve0, %z[%ie] : memref<1073741824xi16>, vector<8xi16>
        vector.store %o16, %z[%io] : memref<1073741824xi16>, vector<8xi16>
      }
    }

    // Scalar tail columns
    scf.for %x = %x_v8_end to %xe step %c1 {
      scf.for %i = %c0 to %m step %c1 {
        %yd = arith.addi %m, %i : index
        %rd = arith.muli %yd, %st : index
        %id = arith.addi %rd, %x : index
        %vd = memref.load %z[%id] : memref<1073741824xi16>
        memref.store %vd, %dt[%i] : memref<9224xi16>
      }
      scf.for %i = %c0 to %m step %c1 {
        %is0 = arith.cmpi eq, %i, %c0 : index
        %im1 = scf.if %is0 -> (index) {
          scf.yield %c0 : index
        } else {
          %pm = arith.subi %i, %c1 : index
          scf.yield %pm : index
        }
        %rc = arith.muli %i, %st : index
        %ic = arith.addi %rc, %x : index
        %cs = memref.load %z[%ic] : memref<1073741824xi16>
        %d0s = memref.load %dt[%im1] : memref<9224xi16>
        %d1s = memref.load %dt[%i]   : memref<9224xi16>
        %ci = arith.extsi %cs  : i16 to i32
        %d0 = arith.extsi %d0s : i16 to i32
        %d1 = arith.extsi %d1s : i16 to i32
        %m0 = arith.muli %d0, %u0 : i32
        %m1 = arith.muli %d1, %u1 : i32
        %s0 = arith.addi %m0, %m1 : i32
        %sr = arith.addi %s0, %c512 : i32
        %up = arith.shrsi %sr, %c10 : i32
        %ev0 = arith.subi %ci, %up : i32
        %e16 = arith.trunci %ev0 : i32 to i16
        memref.store %e16, %ev[%i] : memref<9224xi16>
      }
      %el = memref.load %ev[%mm1] : memref<9224xi16>
      memref.store %el, %ev[%m] : memref<9224xi16>
      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %e0s = memref.load %ev[%i]   : memref<9224xi16>
        %e1s = memref.load %ev[%ip1] : memref<9224xi16>
        %d0s = memref.load %dt[%i]   : memref<9224xi16>
        %e0 = arith.extsi %e0s : i16 to i32
        %e1 = arith.extsi %e1s : i16 to i32
        %d0 = arith.extsi %d0s : i16 to i32
        %m0 = arith.muli %e0, %p0 : i32
        %m1 = arith.muli %e1, %p1 : i32
        %s0 = arith.addi %m0, %m1 : i32
        %sr = arith.addi %s0, %c512 : i32
        %pr = arith.shrsi %sr, %c10 : i32
        %ov = arith.addi %d0, %pr : i32
        %o16 = arith.trunci %ov : i32 to i16
        %y2 = arith.muli %i, %c2 : index
        %y2p1 = arith.addi %y2, %c1 : index
        %re = arith.muli %y2, %st : index
        %ro = arith.muli %y2p1, %st : index
        %ie = arith.addi %re, %x : index
        %io = arith.addi %ro, %x : index
        memref.store %e0s, %z[%ie] : memref<1073741824xi16>
        memref.store %o16, %z[%io] : memref<1073741824xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 7. Full-Row Exact Inverse Learned Horizontal Convolutional Lifting Layer
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_inv_h_strip(
      %z: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %y_s: i64, %y_e: i64,
      %p0_i64: i64, %p1_i64: i64, %u0_i64: i64, %u1_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10  : i32

    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w  : i64 to index
    %m  = arith.divui %cw, %c2 : index
    %mm1 = arith.subi %m, %c1 : index
    %ys = arith.index_cast %y_s : i64 to index
    %ye = arith.index_cast %y_e : i64 to index

    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %u0 = arith.trunci %u0_i64 : i64 to i32
    %u1 = arith.trunci %u1_i64 : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vu0 = vector.broadcast %u0 : i32 to vector<8xi32>
    %vu1 = vector.broadcast %u1 : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    %ev = memref.alloca() : memref<2056xi16>
    %dt = memref.alloca() : memref<2056xi16>
    %od = memref.alloca() : memref<2056xi16>

    %m_v_end = arith.subi %mm1, %c8 : index
    %has_vec = arith.cmpi uge, %mm1, %c8 : index
    %mn8 = arith.divui %m, %c8 : index
    %m8 = arith.muli %mn8, %c8 : index

    scf.for %y = %ys to %ye step %c1 {
      %row = arith.muli %y, %st : index
      %drow = arith.addi %row, %m : index
      // SIMD-vectorized copy detail half to dt[0..m-1]
      scf.for %i = %c0 to %m8 step %c8 {
        %id = arith.addi %drow, %i : index
        %vd = vector.load %z[%id] : memref<1073741824xi16>, vector<8xi16>
        vector.store %vd, %dt[%i] : memref<2056xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %id = arith.addi %drow, %i : index
        %vd = memref.load %z[%id] : memref<1073741824xi16>
        memref.store %vd, %dt[%i] : memref<2056xi16>
      }

      // Undo update: ev[0] = c[0] - (((u0+u1)*d[0] + 512) >> 10)
      %c0s = memref.load %z[%row] : memref<1073741824xi16>
      %d0s = memref.load %dt[%c0] : memref<2056xi16>
      %c0i = arith.extsi %c0s : i16 to i32
      %d0i = arith.extsi %d0s : i16 to i32
      %u01 = arith.addi %u0, %u1 : i32
      %up0 = arith.muli %d0i, %u01 : i32
      %ur0 = arith.addi %up0, %c512 : i32
      %us0 = arith.shrsi %ur0, %c10 : i32
      %e0v = arith.subi %c0i, %us0 : i32
      %e0_16 = arith.trunci %e0v : i32 to i16
      memref.store %e0_16, %ev[%c0] : memref<2056xi16>

      %i_after_u = scf.if %has_vec -> (index) {
        %fin = scf.for %i = %c1 to %m_v_end step %c8 iter_args(%lx = %c1) -> (index) {
          %im1 = arith.subi %i, %c1 : index
          %ci = arith.addi %row, %i : index
          %vc0 = vector.load %z[%ci]   : memref<1073741824xi16>, vector<8xi16>
          %vd0 = vector.load %dt[%im1] : memref<2056xi16>, vector<8xi16>
          %vd1 = vector.load %dt[%i]   : memref<2056xi16>, vector<8xi16>
          %c0v = arith.extsi %vc0 : vector<8xi16> to vector<8xi32>
          %d0  = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
          %d1  = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
          %m0 = arith.muli %d0, %vu0 : vector<8xi32>
          %m1 = arith.muli %d1, %vu1 : vector<8xi32>
          %s0 = arith.addi %m0, %m1 : vector<8xi32>
          %sr = arith.addi %s0, %v512 : vector<8xi32>
          %up = arith.shrsi %sr, %v10 : vector<8xi32>
          %ev0 = arith.subi %c0v, %up : vector<8xi32>
          %e16 = arith.trunci %ev0 : vector<8xi32> to vector<8xi16>
          vector.store %e16, %ev[%i] : memref<2056xi16>, vector<8xi16>
          %nx = arith.addi %i, %c8 : index
          scf.yield %nx : index
        }
        scf.yield %fin : index
      } else {
        scf.yield %c1 : index
      }
      scf.for %i = %i_after_u to %m step %c1 {
        %im1 = arith.subi %i, %c1 : index
        %ci = arith.addi %row, %i : index
        %cs = memref.load %z[%ci]   : memref<1073741824xi16>
        %d0s_t = memref.load %dt[%im1] : memref<2056xi16>
        %d1s_t = memref.load %dt[%i]   : memref<2056xi16>
        %ci_t = arith.extsi %cs : i16 to i32
        %d0i_t = arith.extsi %d0s_t : i16 to i32
        %d1i_t = arith.extsi %d1s_t : i16 to i32
        %m0 = arith.muli %d0i_t, %u0 : i32
        %m1 = arith.muli %d1i_t, %u1 : i32
        %s0 = arith.addi %m0, %m1 : i32
        %sr = arith.addi %s0, %c512 : i32
        %up = arith.shrsi %sr, %c10 : i32
        %ev0 = arith.subi %ci_t, %up : i32
        %e16 = arith.trunci %ev0 : i32 to i16
        memref.store %e16, %ev[%i] : memref<2056xi16>
      }
      %ev_last = memref.load %ev[%mm1] : memref<2056xi16>
      memref.store %ev_last, %ev[%m] : memref<2056xi16>

      // Undo predict: od[i] = d[i] + ((p0*ev[i] + p1*ev[i+1] + 512) >> 10)
      %i_after_p = scf.if %has_vec -> (index) {
        %fin = scf.for %i = %c0 to %m_v_end step %c8 iter_args(%lx = %c0) -> (index) {
          %ip1 = arith.addi %i, %c1 : index
          %ve0 = vector.load %ev[%i]   : memref<2056xi16>, vector<8xi16>
          %ve1 = vector.load %ev[%ip1] : memref<2056xi16>, vector<8xi16>
          %vd0 = vector.load %dt[%i]   : memref<2056xi16>, vector<8xi16>
          %e0 = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
          %e1 = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
          %d0 = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
          %m0 = arith.muli %e0, %vp0 : vector<8xi32>
          %m1 = arith.muli %e1, %vp1 : vector<8xi32>
          %s0 = arith.addi %m0, %m1 : vector<8xi32>
          %sr = arith.addi %s0, %v512 : vector<8xi32>
          %pr = arith.shrsi %sr, %v10 : vector<8xi32>
          %ov = arith.addi %d0, %pr : vector<8xi32>
          %o16 = arith.trunci %ov : vector<8xi32> to vector<8xi16>
          vector.store %o16, %od[%i] : memref<2056xi16>, vector<8xi16>
          %nx = arith.addi %i, %c8 : index
          scf.yield %nx : index
        }
        scf.yield %fin : index
      } else {
        scf.yield %c0 : index
      }
      scf.for %i = %i_after_p to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %e0s_t = memref.load %ev[%i]   : memref<2056xi16>
        %e1s_t = memref.load %ev[%ip1] : memref<2056xi16>
        %d0s_t = memref.load %dt[%i]   : memref<2056xi16>
        %e0 = arith.extsi %e0s_t : i16 to i32
        %e1 = arith.extsi %e1s_t : i16 to i32
        %d0 = arith.extsi %d0s_t : i16 to i32
        %m0 = arith.muli %e0, %p0 : i32
        %m1 = arith.muli %e1, %p1 : i32
        %s0 = arith.addi %m0, %m1 : i32
        %sr = arith.addi %s0, %c512 : i32
        %pr = arith.shrsi %sr, %c10 : i32
        %ov = arith.addi %d0, %pr : i32
        %o16 = arith.trunci %ov : i32 to i16
        memref.store %o16, %od[%i] : memref<2056xi16>
      }

      // SIMD-vectorized interleave back to full row (zip1/zip2 on NEON, shuffle on AVX/WASM!)
      scf.for %i = %c0 to %m8 step %c8 {
        %ve = vector.load %ev[%i] : memref<2056xi16>, vector<8xi16>
        %vo = vector.load %od[%i] : memref<2056xi16>, vector<8xi16>
        %vlo = vector.shuffle %ve, %vo [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi16>, vector<8xi16>
        %vhi = vector.shuffle %ve, %vo [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
        %i2 = arith.muli %i, %c2 : index
        %ie0 = arith.addi %row, %i2 : index
        %ie1 = arith.addi %ie0, %c8 : index
        vector.store %vlo, %z[%ie0] : memref<1073741824xi16>, vector<8xi16>
        vector.store %vhi, %z[%ie1] : memref<1073741824xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %i2 = arith.muli %i, %c2 : index
        %i2p1 = arith.addi %i2, %c1 : index
        %ie = arith.addi %row, %i2 : index
        %io = arith.addi %row, %i2p1 : index
        %ve = memref.load %ev[%i] : memref<2056xi16>
        %vo = memref.load %od[%i] : memref<2056xi16>
        memref.store %ve, %z[%ie] : memref<1073741824xi16>
        memref.store %vo, %z[%io] : memref<1073741824xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 8. Continuous Full-Frame Subband Perceptual Soft-Shrink Bottleneck
  //    Quantizes [y0..y0+bh) x [x0..x0+bw) -> contiguous q_out, dequantizes in-place in z.
  //    Returns 1 if any neuron is nonzero, 0 if entire subband collapsed to zero (1-bit skip!).
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_quant_subband(
      %z: memref<1073741824xi16>,
      %q_out: memref<1073741824xi16>,
      %stride: i64, %x0: i64, %y0: i64, %bw: i64, %bh: i64, %qstep_in: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c3_i32 = arith.constant 3 : i32
    %c8_i32 = arith.constant 8 : i32
    %c16_i32 = arith.constant 16 : i32
    %c65536 = arith.constant 65536 : i32
    %c0_i16 = arith.constant 0 : i16
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64

    %st = arith.index_cast %stride : i64 to index
    %xi0 = arith.index_cast %x0 : i64 to index
    %yi0 = arith.index_cast %y0 : i64 to index
    %wi  = arith.index_cast %bw : i64 to index
    %hi  = arith.index_cast %bh : i64 to index

    %qr = arith.trunci %qstep_in : i64 to i32
    %qs = arith.maxsi %qr, %c1_i32 : i32
    %bm = arith.muli %qs, %c3_i32 : i32
    %bias = arith.divsi %bm, %c8_i32 : i32
    %rn0 = arith.addi %c65536, %qs : i32
    %rn1 = arith.subi %rn0, %c1_i32 : i32
    %recip = arith.divsi %rn1, %qs : i32

    %vq = vector.broadcast %qs : i32 to vector<8xi32>
    %vb = vector.broadcast %bias : i32 to vector<8xi32>
    %vr = vector.broadcast %recip : i32 to vector<8xi32>
    %vz = arith.constant dense<0> : vector<8xi32>
    %vsh = arith.constant dense<16> : vector<8xi32>
    %vz16 = arith.constant dense<0> : vector<8xi16>

    %n8 = arith.divui %wi, %c8 : index
    %w8 = arith.muli %n8, %c8 : index

    %any_or = scf.for %dy = %c0 to %hi step %c1 iter_args(%acc_y = %c0_i16) -> (i16) {
      %y = arith.addi %yi0, %dy : index
      %zrow = arith.muli %y, %st : index
      %qrow = arith.muli %dy, %wi : index

      %vec_or = scf.for %dx = %c0 to %w8 step %c8 iter_args(%av = %vz16) -> (vector<8xi16>) {
        %zx = arith.addi %xi0, %dx : index
        %zi = arith.addi %zrow, %zx : index
        %qi = arith.addi %qrow, %dx : index
        %zv16 = vector.load %z[%zi] : memref<1073741824xi16>, vector<8xi16>
        %zv = arith.extsi %zv16 : vector<8xi16> to vector<8xi32>
        %is_n = arith.cmpi slt, %zv, %vz : vector<8xi32>
        %az = math.absi %zv : vector<8xi32>
        %num = arith.addi %az, %vb : vector<8xi32>
        %prd = arith.muli %num, %vr : vector<8xi32>
        %aq = arith.shrsi %prd, %vsh : vector<8xi32>
        %naq = arith.subi %vz, %aq : vector<8xi32>
        %qv = arith.select %is_n, %naq, %aq : vector<8xi1>, vector<8xi32>
        %dq = arith.muli %qv, %vq : vector<8xi32>
        %q16 = arith.trunci %qv : vector<8xi32> to vector<8xi16>
        %dq16 = arith.trunci %dq : vector<8xi32> to vector<8xi16>
        vector.store %q16, %q_out[%qi] : memref<1073741824xi16>, vector<8xi16>
        vector.store %dq16, %z[%zi] : memref<1073741824xi16>, vector<8xi16>
        %nav = arith.ori %av, %q16 : vector<8xi16>
        scf.yield %nav : vector<8xi16>
      }
      %rv = vector.reduction <or>, %vec_or : vector<8xi16> into i16
      %ay1 = arith.ori %acc_y, %rv : i16

      %ay2 = scf.for %dx = %w8 to %wi step %c1 iter_args(%as = %ay1) -> (i16) {
        %zx = arith.addi %xi0, %dx : index
        %zi = arith.addi %zrow, %zx : index
        %qi = arith.addi %qrow, %dx : index
        %zs16 = memref.load %z[%zi] : memref<1073741824xi16>
        %zv = arith.extsi %zs16 : i16 to i32
        %is_n = arith.cmpi slt, %zv, %c0_i32 : i32
        %az = math.absi %zv : i32
        %num = arith.addi %az, %bias : i32
        %prd = arith.muli %num, %recip : i32
        %aq = arith.shrsi %prd, %c16_i32 : i32
        %naq = arith.subi %c0_i32, %aq : i32
        %qv = arith.select %is_n, %naq, %aq : i32
        %dq = arith.muli %qv, %qs : i32
        %q16 = arith.trunci %qv : i32 to i16
        %dq16 = arith.trunci %dq : i32 to i16
        memref.store %q16, %q_out[%qi] : memref<1073741824xi16>
        memref.store %dq16, %z[%zi] : memref<1073741824xi16>
        %nas = arith.ori %as, %q16 : i16
        scf.yield %nas : i16
      }
      scf.yield %ay2 : i16
    }

    %nz = arith.cmpi ne, %any_or, %c0_i16 : i16
    %ret = arith.select %nz, %c1_i64, %c0_i64 : i64
    return %ret : i64
  }

  // ---------------------------------------------------------------------------
  // 9. Continuous Full-Frame Subband Dequantize (or Fast SIMD Zero-Fill)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_dequant_subband(
      %q_in: memref<1073741824xi16>,
      %z: memref<1073741824xi16>,
      %stride: i64, %x0: i64, %y0: i64, %bw: i64, %bh: i64, %qstep_in: i64, %is_active: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i16 = arith.constant 0 : i16
    %c0_i64 = arith.constant 0 : i64
    %vz16 = arith.constant dense<0> : vector<8xi16>

    %st = arith.index_cast %stride : i64 to index
    %xi0 = arith.index_cast %x0 : i64 to index
    %yi0 = arith.index_cast %y0 : i64 to index
    %wi  = arith.index_cast %bw : i64 to index
    %hi  = arith.index_cast %bh : i64 to index
    %n8 = arith.divui %wi, %c8 : index
    %w8 = arith.muli %n8, %c8 : index

    %act = arith.cmpi ne, %is_active, %c0_i64 : i64
    scf.if %act {
      %qr = arith.trunci %qstep_in : i64 to i32
      %qs = arith.maxsi %qr, %c1_i32 : i32
      %vq = vector.broadcast %qs : i32 to vector<8xi32>
      scf.for %dy = %c0 to %hi step %c1 {
        %y = arith.addi %yi0, %dy : index
        %zrow = arith.muli %y, %st : index
        %qrow = arith.muli %dy, %wi : index
        scf.for %dx = %c0 to %w8 step %c8 {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          %qi = arith.addi %qrow, %dx : index
          %q16 = vector.load %q_in[%qi] : memref<1073741824xi16>, vector<8xi16>
          %qv = arith.extsi %q16 : vector<8xi16> to vector<8xi32>
          %dq = arith.muli %qv, %vq : vector<8xi32>
          %dq16 = arith.trunci %dq : vector<8xi32> to vector<8xi16>
          vector.store %dq16, %z[%zi] : memref<1073741824xi16>, vector<8xi16>
        }
        scf.for %dx = %w8 to %wi step %c1 {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          %qi = arith.addi %qrow, %dx : index
          %q16 = memref.load %q_in[%qi] : memref<1073741824xi16>
          %qv = arith.extsi %q16 : i16 to i32
          %dq = arith.muli %qv, %qs : i32
          %dq16 = arith.trunci %dq : i32 to i16
          memref.store %dq16, %z[%zi] : memref<1073741824xi16>
        }
      }
    } else {
      scf.for %dy = %c0 to %hi step %c1 {
        %y = arith.addi %yi0, %dy : index
        %zrow = arith.muli %y, %st : index
        scf.for %dx = %c0 to %w8 step %c8 {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          vector.store %vz16, %z[%zi] : memref<1073741824xi16>, vector<8xi16>
        }
        scf.for %dx = %w8 to %wi step %c1 {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          memref.store %c0_i16, %z[%zi] : memref<1073741824xi16>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 10. Full-Frame Parallel SIMD Dilated 3x3 Neural Temporal Convolutional Layer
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

  // ---------------------------------------------------------------------------
  // 11. Client-Local Self-Adapting 3x3 Post-Synthesis Residual CNN
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_synth_cnn(
      %in: memref<1073741824xi8>,
      %out: memref<1073741824xi8>,
      %w: i64, %h: i64, %tau_i64: i64, %strength_i64: i64,
      %y_start: i64, %y_end: i64) {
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
  // 12. Cache-Optimal Row-Streaming 8-Wide SIMD Vertical Lifting (Zero TLB Misses!)
  //     Pass 1 (fwd): tmp[m + i, x] = z[2*i + 1, x] - ((p0*z[2*i, x] + p1*z[2*min(i+1,m-1), x] + 512) >> 10)
  //     Pass 2 (fwd): tmp[i, x]     = z[2*i, x]     + ((u0*tmp[m + max(i-1,0), x] + u1*tmp[m + i, x] + 512) >> 10)
  //     Pass 1 (inv): tmp[2*i, x]   = z[i, x]       - ((u0*z[m + max(i-1,0), x] + u1*z[m + i, x] + 512) >> 10)
  //     Pass 2 (inv): tmp[2*i+1, x] = z[m + i, x]   + ((p0*tmp[2*i, x] + p1*tmp[2*min(i+1,m-1), x] + 512) >> 10)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_fwd_v_p1(
      %z: memref<1073741824xi16>,
      %tmp: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %cur_h: i64,
      %i_s: i64, %i_e: i64, %p0_i64: i64, %p1_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w : i64 to index
    %ch = arith.index_cast %cur_h : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %mm1 = arith.subi %m, %c1 : index
    %is = arith.index_cast %i_s : i64 to index
    %ie = arith.index_cast %i_e : i64 to index
    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    scf.for %i = %is to %ie step %c1 {
      %ip1_raw = arith.addi %i, %c1 : index
      %ip1 = arith.minui %ip1_raw, %mm1 : index
      %y_e0 = arith.muli %i, %c2 : index
      %y_o0 = arith.addi %y_e0, %c1 : index
      %y_e1 = arith.muli %ip1, %c2 : index
      %y_d  = arith.addi %m, %i : index
      %r_e0 = arith.muli %y_e0, %st : index
      %r_o0 = arith.muli %y_o0, %st : index
      %r_e1 = arith.muli %y_e1, %st : index
      %r_d  = arith.muli %y_d, %st : index
      scf.for %x = %c0 to %cw step %c8 {
        %ie0 = arith.addi %r_e0, %x : index
        %io0 = arith.addi %r_o0, %x : index
        %ie1 = arith.addi %r_e1, %x : index
        %id  = arith.addi %r_d, %x : index
        %ve0 = vector.load %z[%ie0] : memref<1073741824xi16>, vector<8xi16>
        %vo0 = vector.load %z[%io0] : memref<1073741824xi16>, vector<8xi16>
        %ve1 = vector.load %z[%ie1] : memref<1073741824xi16>, vector<8xi16>
        %e0 = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %o0 = arith.extsi %vo0 : vector<8xi16> to vector<8xi32>
        %e1 = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %m0 = arith.muli %e0, %vp0 : vector<8xi32>
        %m1 = arith.muli %e1, %vp1 : vector<8xi32>
        %s0 = arith.addi %m0, %m1 : vector<8xi32>
        %sr = arith.addi %s0, %v512 : vector<8xi32>
        %pr = arith.shrsi %sr, %v10 : vector<8xi32>
        %dv = arith.subi %o0, %pr : vector<8xi32>
        %d16 = arith.trunci %dv : vector<8xi32> to vector<8xi16>
        vector.store %d16, %tmp[%id] : memref<1073741824xi16>, vector<8xi16>
      }
    }
    return
  }

  func.func @aaa_ff_fwd_v_p2(
      %z: memref<1073741824xi16>,
      %tmp: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %cur_h: i64,
      %i_s: i64, %i_e: i64, %u0_i64: i64, %u1_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w : i64 to index
    %ch = arith.index_cast %cur_h : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %is = arith.index_cast %i_s : i64 to index
    %ie = arith.index_cast %i_e : i64 to index
    %u0 = arith.trunci %u0_i64 : i64 to i32
    %u1 = arith.trunci %u1_i64 : i64 to i32
    %vu0 = vector.broadcast %u0 : i32 to vector<8xi32>
    %vu1 = vector.broadcast %u1 : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    scf.for %i = %is to %ie step %c1 {
      %is_z = arith.cmpi eq, %i, %c0 : index
      %im1_r = arith.subi %i, %c1 : index
      %im1 = arith.select %is_z, %c0, %im1_r : index
      %y_e  = arith.muli %i, %c2 : index
      %y_d0 = arith.addi %m, %im1 : index
      %y_d1 = arith.addi %m, %i : index
      %r_e  = arith.muli %y_e, %st : index
      %r_d0 = arith.muli %y_d0, %st : index
      %r_d1 = arith.muli %y_d1, %st : index
      %r_c  = arith.muli %i, %st : index
      scf.for %x = %c0 to %cw step %c8 {
        %ie0 = arith.addi %r_e, %x : index
        %id0 = arith.addi %r_d0, %x : index
        %id1 = arith.addi %r_d1, %x : index
        %ic  = arith.addi %r_c, %x : index
        %ve  = vector.load %z[%ie0]   : memref<1073741824xi16>, vector<8xi16>
        %vd0 = vector.load %tmp[%id0] : memref<1073741824xi16>, vector<8xi16>
        %vd1 = vector.load %tmp[%id1] : memref<1073741824xi16>, vector<8xi16>
        %e0 = arith.extsi %ve  : vector<8xi16> to vector<8xi32>
        %d0 = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %d1 = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
        %m0 = arith.muli %d0, %vu0 : vector<8xi32>
        %m1 = arith.muli %d1, %vu1 : vector<8xi32>
        %s0 = arith.addi %m0, %m1 : vector<8xi32>
        %sr = arith.addi %s0, %v512 : vector<8xi32>
        %up = arith.shrsi %sr, %v10 : vector<8xi32>
        %cv = arith.addi %e0, %up : vector<8xi32>
        %c16 = arith.trunci %cv : vector<8xi32> to vector<8xi16>
        vector.store %c16, %tmp[%ic] : memref<1073741824xi16>, vector<8xi16>
      }
    }
    return
  }

  func.func @aaa_ff_inv_v_p1(
      %z: memref<1073741824xi16>,
      %tmp: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %cur_h: i64,
      %i_s: i64, %i_e: i64, %u0_i64: i64, %u1_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w : i64 to index
    %ch = arith.index_cast %cur_h : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %is = arith.index_cast %i_s : i64 to index
    %ie = arith.index_cast %i_e : i64 to index
    %u0 = arith.trunci %u0_i64 : i64 to i32
    %u1 = arith.trunci %u1_i64 : i64 to i32
    %vu0 = vector.broadcast %u0 : i32 to vector<8xi32>
    %vu1 = vector.broadcast %u1 : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    scf.for %i = %is to %ie step %c1 {
      %is_z = arith.cmpi eq, %i, %c0 : index
      %im1_r = arith.subi %i, %c1 : index
      %im1 = arith.select %is_z, %c0, %im1_r : index
      %y_d0 = arith.addi %m, %im1 : index
      %y_d1 = arith.addi %m, %i : index
      %y_e  = arith.muli %i, %c2 : index
      %r_c  = arith.muli %i, %st : index
      %r_d0 = arith.muli %y_d0, %st : index
      %r_d1 = arith.muli %y_d1, %st : index
      %r_e  = arith.muli %y_e, %st : index
      scf.for %x = %c0 to %cw step %c8 {
        %ic  = arith.addi %r_c, %x : index
        %id0 = arith.addi %r_d0, %x : index
        %id1 = arith.addi %r_d1, %x : index
        %ie0 = arith.addi %r_e, %x : index
        %vc  = vector.load %z[%ic]  : memref<1073741824xi16>, vector<8xi16>
        %vd0 = vector.load %z[%id0] : memref<1073741824xi16>, vector<8xi16>
        %vd1 = vector.load %z[%id1] : memref<1073741824xi16>, vector<8xi16>
        %c32 = arith.extsi %vc  : vector<8xi16> to vector<8xi32>
        %d0  = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %d1  = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
        %m0 = arith.muli %d0, %vu0 : vector<8xi32>
        %m1 = arith.muli %d1, %vu1 : vector<8xi32>
        %s0 = arith.addi %m0, %m1 : vector<8xi32>
        %sr = arith.addi %s0, %v512 : vector<8xi32>
        %up = arith.shrsi %sr, %v10 : vector<8xi32>
        %ev = arith.subi %c32, %up : vector<8xi32>
        %e16 = arith.trunci %ev : vector<8xi32> to vector<8xi16>
        vector.store %e16, %tmp[%ie0] : memref<1073741824xi16>, vector<8xi16>
      }
    }
    return
  }

  func.func @aaa_ff_inv_v_p2(
      %z: memref<1073741824xi16>,
      %tmp: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %cur_h: i64,
      %i_s: i64, %i_e: i64, %p0_i64: i64, %p1_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w : i64 to index
    %ch = arith.index_cast %cur_h : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %mm1 = arith.subi %m, %c1 : index
    %is = arith.index_cast %i_s : i64 to index
    %ie = arith.index_cast %i_e : i64 to index
    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    scf.for %i = %is to %ie step %c1 {
      %ip1_raw = arith.addi %i, %c1 : index
      %ip1 = arith.minui %ip1_raw, %mm1 : index
      %y_e0 = arith.muli %i, %c2 : index
      %y_o0 = arith.addi %y_e0, %c1 : index
      %y_e1 = arith.muli %ip1, %c2 : index
      %y_d  = arith.addi %m, %i : index
      %r_e0 = arith.muli %y_e0, %st : index
      %r_o0 = arith.muli %y_o0, %st : index
      %r_e1 = arith.muli %y_e1, %st : index
      %r_d  = arith.muli %y_d, %st : index
      scf.for %x = %c0 to %cw step %c8 {
        %ie0 = arith.addi %r_e0, %x : index
        %io0 = arith.addi %r_o0, %x : index
        %ie1 = arith.addi %r_e1, %x : index
        %id  = arith.addi %r_d, %x : index
        %ve0 = vector.load %tmp[%ie0] : memref<1073741824xi16>, vector<8xi16>
        %ve1 = vector.load %tmp[%ie1] : memref<1073741824xi16>, vector<8xi16>
        %vd  = vector.load %z[%id]    : memref<1073741824xi16>, vector<8xi16>
        %e0 = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %e1 = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %d0 = arith.extsi %vd  : vector<8xi16> to vector<8xi32>
        %m0 = arith.muli %e0, %vp0 : vector<8xi32>
        %m1 = arith.muli %e1, %vp1 : vector<8xi32>
        %s0 = arith.addi %m0, %m1 : vector<8xi32>
        %sr = arith.addi %s0, %v512 : vector<8xi32>
        %pr = arith.shrsi %sr, %v10 : vector<8xi32>
        %ov = arith.addi %d0, %pr : vector<8xi32>
        %o16 = arith.trunci %ov : vector<8xi32> to vector<8xi16>
        vector.store %o16, %tmp[%io0] : memref<1073741824xi16>, vector<8xi16>
      }
    }
    return
  }
}
