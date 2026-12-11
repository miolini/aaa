// Adaptive Audio-visual Autoencoder (AAA4) — Pure Direct Full-Frame 6/7-Level 4-Tap Cubic Neural Video AE (Pure MLIR)
//
// ZERO block splitting, ZERO 3x3 CNNs, ZERO resizing, ZERO classical DCT/ME-MC:
//   - 6/7-Level (Y) / 5/6-Level (UV) continuous full-frame 4-tap cubic learned convolutional lifting:
//       Predict (4-tap cubic spline): d[i] = odd[i] - ((p0*e[i] + p1*e[i+1] - c*(e[i-1] + e[i+2]) + 512) >> 10)
//       Update  (2-tap symmetric):    c[i] = even[i] + ((u*(d[i-1] + d[i]) + 512) >> 10)
//     Default Q10 weights: [576, 576, 64, 256] = [-1/16, 9/16, 9/16, -1/16] cubic predict + [1/4, 1/4] update.
//     Exact bit-for-bit integer invertibility for ANY learned weights (lossless_err == 0)!
//   - SIMD vector.shuffle horizontal deinterleave/interleave + cache-optimal row-streaming vertical lifting.
//   - Perceptual soft-shrinkage subband bottleneck + Latent-Space Per-Subband MMSE Optimal Gain Restoration.

module {
  func.func private @clamp_u8_vec8(%v: vector<8xi32>) -> vector<8xi8> {
    %v0   = arith.constant dense<0>   : vector<8xi32>
    %v255 = arith.constant dense<255> : vector<8xi32>
    %c1   = arith.minsi %v, %v255 : vector<8xi32>
    %c2   = arith.maxsi %c1, %v0  : vector<8xi32>
    %r    = arith.trunci %c2 : vector<8xi32> to vector<8xi8>
    return %r : vector<8xi8>
  }

  // ---------------------------------------------------------------------------
  // 1. Initialize 7-level (+spare) 4-tap cubic learned lifting weights [64 x i16]
  //    Per level l in 0..7 (stride 8): [p0_h, p1_h, c_h, u_h, p0_v, p1_v, c_v, u_v] in Q10
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_init_weights(%w: memref<64xi16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %init = arith.constant dense<[576, 576, 64, 256, 576, 576, 64, 256]> : vector<8xi16>
    scf.for %l = %c0 to %c8 step %c1 {
      %off = arith.muli %l, %c8 : index
      vector.store %init, %w[%off] : memref<64xi16>, vector<8xi16>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Full-Frame Residual Input Strip: z[y, x] = (src[y, x] - base) << 2  (Q2)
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
  // 4. Full-Row 4-Tap Cubic Learned Horizontal Convolutional Lifting (Forward)
  //    ev_pad[1..m] holds even samples; ev_pad[0]=ev[0], ev_pad[m+1]=ev[m-1], ev_pad[m+2]=ev[m-1]
  //    dt_pad[1..m] holds detail samples; dt_pad[0]=dt[0]
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_fwd_h_strip(
      %z: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %y_s: i64, %y_e: i64,
      %p0_i64: i64, %p1_i64: i64, %cc_i64: i64, %u_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c8 = arith.constant 8 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10  : i32

    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w  : i64 to index
    %m  = arith.divui %cw, %c2 : index
    %mp1 = arith.addi %m, %c1 : index
    %mp2 = arith.addi %m, %c2 : index
    %ys = arith.index_cast %y_s : i64 to index
    %ye = arith.index_cast %y_e : i64 to index

    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %cc = arith.trunci %cc_i64 : i64 to i32
    %uu = arith.trunci %u_i64  : i64 to i32

    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vcc = vector.broadcast %cc : i32 to vector<8xi32>
    %vuu = vector.broadcast %uu : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    %ev = memref.alloca() : memref<2064xi16>
    %od = memref.alloca() : memref<2064xi16>
    %dt = memref.alloca() : memref<2064xi16>

    %mn8 = arith.divui %m, %c8 : index
    %m8  = arith.muli %mn8, %c8 : index

    scf.for %y = %ys to %ye step %c1 {
      %row = arith.muli %y, %st : index
      %drow = arith.addi %row, %m : index

      // SIMD deinterleave full row into ev[1..m] and od[0..m-1]
      scf.for %i = %c0 to %m8 step %c8 {
        %i2 = arith.muli %i, %c2 : index
        %ie = arith.addi %row, %i2 : index
        %v16 = vector.load %z[%ie] : memref<1073741824xi16>, vector<16xi16>
        %ve = vector.shuffle %v16, %v16 [0, 2, 4, 6, 8, 10, 12, 14] : vector<16xi16>, vector<16xi16>
        %vo = vector.shuffle %v16, %v16 [1, 3, 5, 7, 9, 11, 13, 15] : vector<16xi16>, vector<16xi16>
        %ip1 = arith.addi %i, %c1 : index
        vector.store %ve, %ev[%ip1] : memref<2064xi16>, vector<8xi16>
        vector.store %vo, %od[%i]   : memref<2064xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %i2 = arith.muli %i, %c2 : index
        %i2p1 = arith.addi %i2, %c1 : index
        %ie = arith.addi %row, %i2 : index
        %io = arith.addi %row, %i2p1 : index
        %ve = memref.load %z[%ie] : memref<1073741824xi16>
        %vo = memref.load %z[%io] : memref<1073741824xi16>
        %ip1 = arith.addi %i, %c1 : index
        memref.store %ve, %ev[%ip1] : memref<2064xi16>
        memref.store %vo, %od[%i]   : memref<2064xi16>
      }
      // Symmetric edge padding on ev: ev[0]=ev[1], ev[m+1]=ev[m], ev[m+2]=ev[m]
      %ev_first = memref.load %ev[%c1] : memref<2064xi16>
      %ev_last  = memref.load %ev[%m]  : memref<2064xi16>
      memref.store %ev_first, %ev[%c0]  : memref<2064xi16>
      memref.store %ev_last,  %ev[%mp1] : memref<2064xi16>
      memref.store %ev_last,  %ev[%mp2] : memref<2064xi16>

      // 4-Tap Cubic Predict: d[i] = od[i] - ((p0*ev[i+1] + p1*ev[i+2] - c*(ev[i]+ev[i+3]) + 512) >> 10)
      scf.for %i = %c0 to %m8 step %c8 {
        %ip1 = arith.addi %i, %c1 : index
        %ip2 = arith.addi %i, %c2 : index
        %ip3 = arith.addi %i, %c3 : index
        %vm1 = vector.load %ev[%i]   : memref<2064xi16>, vector<8xi16>
        %ve0 = vector.load %ev[%ip1] : memref<2064xi16>, vector<8xi16>
        %ve1 = vector.load %ev[%ip2] : memref<2064xi16>, vector<8xi16>
        %vp2 = vector.load %ev[%ip3] : memref<2064xi16>, vector<8xi16>
        %vo0 = vector.load %od[%i]   : memref<2064xi16>, vector<8xi16>
        %em1 = arith.extsi %vm1 : vector<8xi16> to vector<8xi32>
        %e0  = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %e1  = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %ep2 = arith.extsi %vp2 : vector<8xi16> to vector<8xi32>
        %o0  = arith.extsi %vo0 : vector<8xi16> to vector<8xi32>
        %m0  = arith.muli %e0, %vp0 : vector<8xi32>
        %m1  = arith.muli %e1, %vp1 : vector<8xi32>
        %s01 = arith.addi %m0, %m1  : vector<8xi32>
        %eou = arith.addi %em1, %ep2 : vector<8xi32>
        %mc  = arith.muli %eou, %vcc : vector<8xi32>
        %sm  = arith.subi %s01, %mc  : vector<8xi32>
        %sr  = arith.addi %sm, %v512 : vector<8xi32>
        %pr  = arith.shrsi %sr, %v10 : vector<8xi32>
        %dv  = arith.subi %o0, %pr   : vector<8xi32>
        %d16 = arith.trunci %dv : vector<8xi32> to vector<8xi16>
        vector.store %d16, %dt[%ip1] : memref<2064xi16>, vector<8xi16>
        %di = arith.addi %drow, %i : index
        vector.store %d16, %z[%di] : memref<1073741824xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %ip2 = arith.addi %i, %c2 : index
        %ip3 = arith.addi %i, %c3 : index
        %vm1 = memref.load %ev[%i]   : memref<2064xi16>
        %ve0 = memref.load %ev[%ip1] : memref<2064xi16>
        %ve1 = memref.load %ev[%ip2] : memref<2064xi16>
        %vp2 = memref.load %ev[%ip3] : memref<2064xi16>
        %vo0 = memref.load %od[%i]   : memref<2064xi16>
        %em1 = arith.extsi %vm1 : i16 to i32
        %e0  = arith.extsi %ve0 : i16 to i32
        %e1  = arith.extsi %ve1 : i16 to i32
        %ep2 = arith.extsi %vp2 : i16 to i32
        %o0  = arith.extsi %vo0 : i16 to i32
        %m0  = arith.muli %e0, %p0 : i32
        %m1  = arith.muli %e1, %p1 : i32
        %s01 = arith.addi %m0, %m1 : i32
        %eou = arith.addi %em1, %ep2 : i32
        %mc  = arith.muli %eou, %cc : i32
        %sm  = arith.subi %s01, %mc : i32
        %sr  = arith.addi %sm, %c512 : i32
        %pr  = arith.shrsi %sr, %c10 : i32
        %dv  = arith.subi %o0, %pr : i32
        %d16 = arith.trunci %dv : i32 to i16
        memref.store %d16, %dt[%ip1] : memref<2064xi16>
        %di = arith.addi %drow, %i : index
        memref.store %d16, %z[%di] : memref<1073741824xi16>
      }

      // Mirror dt[0] = dt[1]
      %d0_first = memref.load %dt[%c1] : memref<2064xi16>
      memref.store %d0_first, %dt[%c0] : memref<2064xi16>

      // Symmetric Update: c[i] = ev[i+1] + ((u*(dt[i] + dt[i+1]) + 512) >> 10)
      scf.for %i = %c0 to %m8 step %c8 {
        %ip1 = arith.addi %i, %c1 : index
        %vd0 = vector.load %dt[%i]   : memref<2064xi16>, vector<8xi16>
        %vd1 = vector.load %dt[%ip1] : memref<2064xi16>, vector<8xi16>
        %ve0 = vector.load %ev[%ip1] : memref<2064xi16>, vector<8xi16>
        %d0  = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %d1  = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
        %e0  = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %ds  = arith.addi %d0, %d1 : vector<8xi32>
        %mu  = arith.muli %ds, %vuu : vector<8xi32>
        %ur  = arith.addi %mu, %v512 : vector<8xi32>
        %up  = arith.shrsi %ur, %v10 : vector<8xi32>
        %cv  = arith.addi %e0, %up : vector<8xi32>
        %c16 = arith.trunci %cv : vector<8xi32> to vector<8xi16>
        %ci = arith.addi %row, %i : index
        vector.store %c16, %z[%ci] : memref<1073741824xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %vd0 = memref.load %dt[%i]   : memref<2064xi16>
        %vd1 = memref.load %dt[%ip1] : memref<2064xi16>
        %ve0 = memref.load %ev[%ip1] : memref<2064xi16>
        %d0  = arith.extsi %vd0 : i16 to i32
        %d1  = arith.extsi %vd1 : i16 to i32
        %e0  = arith.extsi %ve0 : i16 to i32
        %ds  = arith.addi %d0, %d1 : i32
        %mu  = arith.muli %ds, %uu : i32
        %ur  = arith.addi %mu, %c512 : i32
        %up  = arith.shrsi %ur, %c10 : i32
        %cv  = arith.addi %e0, %up : i32
        %c16 = arith.trunci %cv : i32 to i16
        %ci = arith.addi %row, %i : index
        memref.store %c16, %z[%ci] : memref<1073741824xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 5. Full-Column 4-Tap Cubic Learned Vertical Lifting (Forward, L1-cached SIMD8)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_fwd_v_strip(
      %z: memref<1073741824xi16>,
      %stride: i64, %cur_h: i64, %x_s: i64, %x_e: i64,
      %p0_i64: i64, %p1_i64: i64, %cc_i64: i64, %u_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c8 = arith.constant 8 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10  : i32

    %st = arith.index_cast %stride : i64 to index
    %ch = arith.index_cast %cur_h  : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %mp1 = arith.addi %m, %c1 : index
    %mp2 = arith.addi %m, %c2 : index
    %xs = arith.index_cast %x_s : i64 to index
    %xe = arith.index_cast %x_e : i64 to index

    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %cc = arith.trunci %cc_i64 : i64 to i32
    %uu = arith.trunci %u_i64  : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vcc = vector.broadcast %cc : i32 to vector<8xi32>
    %vuu = vector.broadcast %uu : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    // 8-column padded vertical scratch (up to m=1152 + 3 pad rows -> 9240 i16)
    %ev = memref.alloca() : memref<9240xi16>
    %od = memref.alloca() : memref<9240xi16>
    %dt = memref.alloca() : memref<9240xi16>

    %x_rem = arith.subi %xe, %xs : index
    %n8 = arith.divui %x_rem, %c8 : index
    %w8 = arith.muli %n8, %c8 : index
    %x_v8_end = arith.addi %xs, %w8 : index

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
        %ip1 = arith.addi %i, %c1 : index
        %si1 = arith.muli %ip1, %c8 : index
        %si0 = arith.muli %i, %c8 : index
        vector.store %ve, %ev[%si1] : memref<9240xi16>, vector<8xi16>
        vector.store %vo, %od[%si0] : memref<9240xi16>, vector<8xi16>
      }
      %sf = arith.muli %c1, %c8 : index
      %sl = arith.muli %m, %c8 : index
      %sp1 = arith.muli %mp1, %c8 : index
      %sp2 = arith.muli %mp2, %c8 : index
      %vf = vector.load %ev[%sf] : memref<9240xi16>, vector<8xi16>
      %vl = vector.load %ev[%sl] : memref<9240xi16>, vector<8xi16>
      vector.store %vf, %ev[%c0]  : memref<9240xi16>, vector<8xi16>
      vector.store %vl, %ev[%sp1] : memref<9240xi16>, vector<8xi16>
      vector.store %vl, %ev[%sp2] : memref<9240xi16>, vector<8xi16>

      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %ip2 = arith.addi %i, %c2 : index
        %ip3 = arith.addi %i, %c3 : index
        %s0 = arith.muli %i, %c8 : index
        %s1 = arith.muli %ip1, %c8 : index
        %s2 = arith.muli %ip2, %c8 : index
        %s3 = arith.muli %ip3, %c8 : index
        %vm1 = vector.load %ev[%s0] : memref<9240xi16>, vector<8xi16>
        %ve0 = vector.load %ev[%s1] : memref<9240xi16>, vector<8xi16>
        %ve1 = vector.load %ev[%s2] : memref<9240xi16>, vector<8xi16>
        %vp2 = vector.load %ev[%s3] : memref<9240xi16>, vector<8xi16>
        %vo0 = vector.load %od[%s0] : memref<9240xi16>, vector<8xi16>
        %em1 = arith.extsi %vm1 : vector<8xi16> to vector<8xi32>
        %e0  = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %e1  = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %ep2 = arith.extsi %vp2 : vector<8xi16> to vector<8xi32>
        %o0  = arith.extsi %vo0 : vector<8xi16> to vector<8xi32>
        %m0  = arith.muli %e0, %vp0 : vector<8xi32>
        %m1  = arith.muli %e1, %vp1 : vector<8xi32>
        %s01 = arith.addi %m0, %m1 : vector<8xi32>
        %eou = arith.addi %em1, %ep2 : vector<8xi32>
        %mc  = arith.muli %eou, %vcc : vector<8xi32>
        %sm  = arith.subi %s01, %mc : vector<8xi32>
        %sr  = arith.addi %sm, %v512 : vector<8xi32>
        %pr  = arith.shrsi %sr, %v10 : vector<8xi32>
        %dv  = arith.subi %o0, %pr : vector<8xi32>
        %d16 = arith.trunci %dv : vector<8xi32> to vector<8xi16>
        vector.store %d16, %dt[%s1] : memref<9240xi16>, vector<8xi16>
        %yd = arith.addi %m, %i : index
        %rd = arith.muli %yd, %st : index
        %id = arith.addi %rd, %x : index
        vector.store %d16, %z[%id] : memref<1073741824xi16>, vector<8xi16>
      }
      %df0 = vector.load %dt[%sf] : memref<9240xi16>, vector<8xi16>
      vector.store %df0, %dt[%c0] : memref<9240xi16>, vector<8xi16>

      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %s0 = arith.muli %i, %c8 : index
        %s1 = arith.muli %ip1, %c8 : index
        %vd0 = vector.load %dt[%s0] : memref<9240xi16>, vector<8xi16>
        %vd1 = vector.load %dt[%s1] : memref<9240xi16>, vector<8xi16>
        %ve0 = vector.load %ev[%s1] : memref<9240xi16>, vector<8xi16>
        %d0  = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %d1  = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
        %e0  = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %ds  = arith.addi %d0, %d1 : vector<8xi32>
        %mu  = arith.muli %ds, %vuu : vector<8xi32>
        %ur  = arith.addi %mu, %v512 : vector<8xi32>
        %up  = arith.shrsi %ur, %v10 : vector<8xi32>
        %cv  = arith.addi %e0, %up : vector<8xi32>
        %c16 = arith.trunci %cv : vector<8xi32> to vector<8xi16>
        %rc = arith.muli %i, %st : index
        %ic = arith.addi %rc, %x : index
        vector.store %c16, %z[%ic] : memref<1073741824xi16>, vector<8xi16>
      }
    }

    // Scalar tail for narrow coarse levels (cur_w < 8 or non-multiple of 8)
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
        %ip1 = arith.addi %i, %c1 : index
        memref.store %ve, %ev[%ip1] : memref<9240xi16>
        memref.store %vo, %od[%i]   : memref<9240xi16>
      }
      %vf = memref.load %ev[%c1] : memref<9240xi16>
      %vl = memref.load %ev[%m]  : memref<9240xi16>
      memref.store %vf, %ev[%c0]  : memref<9240xi16>
      memref.store %vl, %ev[%mp1] : memref<9240xi16>
      memref.store %vl, %ev[%mp2] : memref<9240xi16>

      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %ip2 = arith.addi %i, %c2 : index
        %ip3 = arith.addi %i, %c3 : index
        %vm1 = memref.load %ev[%i]   : memref<9240xi16>
        %ve0 = memref.load %ev[%ip1] : memref<9240xi16>
        %ve1 = memref.load %ev[%ip2] : memref<9240xi16>
        %vp2 = memref.load %ev[%ip3] : memref<9240xi16>
        %vo0 = memref.load %od[%i]   : memref<9240xi16>
        %em1 = arith.extsi %vm1 : i16 to i32
        %e0  = arith.extsi %ve0 : i16 to i32
        %e1  = arith.extsi %ve1 : i16 to i32
        %ep2 = arith.extsi %vp2 : i16 to i32
        %o0  = arith.extsi %vo0 : i16 to i32
        %m0  = arith.muli %e0, %p0 : i32
        %m1  = arith.muli %e1, %p1 : i32
        %s01 = arith.addi %m0, %m1 : i32
        %eou = arith.addi %em1, %ep2 : i32
        %mc  = arith.muli %eou, %cc : i32
        %sm  = arith.subi %s01, %mc : i32
        %sr  = arith.addi %sm, %c512 : i32
        %pr  = arith.shrsi %sr, %c10 : i32
        %dv  = arith.subi %o0, %pr : i32
        %d16 = arith.trunci %dv : i32 to i16
        memref.store %d16, %dt[%ip1] : memref<9240xi16>
        %yd = arith.addi %m, %i : index
        %rd = arith.muli %yd, %st : index
        %id = arith.addi %rd, %x : index
        memref.store %d16, %z[%id] : memref<1073741824xi16>
      }
      %df0 = memref.load %dt[%c1] : memref<9240xi16>
      memref.store %df0, %dt[%c0] : memref<9240xi16>

      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %vd0 = memref.load %dt[%i]   : memref<9240xi16>
        %vd1 = memref.load %dt[%ip1] : memref<9240xi16>
        %ve0 = memref.load %ev[%ip1] : memref<9240xi16>
        %d0  = arith.extsi %vd0 : i16 to i32
        %d1  = arith.extsi %vd1 : i16 to i32
        %e0  = arith.extsi %ve0 : i16 to i32
        %ds  = arith.addi %d0, %d1 : i32
        %mu  = arith.muli %ds, %uu : i32
        %ur  = arith.addi %mu, %c512 : i32
        %up  = arith.shrsi %ur, %c10 : i32
        %cv  = arith.addi %e0, %up : i32
        %c16 = arith.trunci %cv : i32 to i16
        %rc = arith.muli %i, %st : index
        %ic = arith.addi %rc, %x : index
        memref.store %c16, %z[%ic] : memref<1073741824xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 6. Full-Column 4-Tap Cubic Learned Vertical Lifting (Exact Inverse)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_inv_v_strip(
      %z: memref<1073741824xi16>,
      %stride: i64, %cur_h: i64, %x_s: i64, %x_e: i64,
      %p0_i64: i64, %p1_i64: i64, %cc_i64: i64, %u_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c8 = arith.constant 8 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10  : i32

    %st = arith.index_cast %stride : i64 to index
    %ch = arith.index_cast %cur_h  : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %mp1 = arith.addi %m, %c1 : index
    %mp2 = arith.addi %m, %c2 : index
    %xs = arith.index_cast %x_s : i64 to index
    %xe = arith.index_cast %x_e : i64 to index

    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %cc = arith.trunci %cc_i64 : i64 to i32
    %uu = arith.trunci %u_i64  : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vcc = vector.broadcast %cc : i32 to vector<8xi32>
    %vuu = vector.broadcast %uu : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    %ev = memref.alloca() : memref<9240xi16>
    %dt = memref.alloca() : memref<9240xi16>

    %x_rem = arith.subi %xe, %xs : index
    %n8 = arith.divui %x_rem, %c8 : index
    %w8 = arith.muli %n8, %c8 : index
    %x_v8_end = arith.addi %xs, %w8 : index

    scf.for %x = %xs to %x_v8_end step %c8 {
      scf.for %i = %c0 to %m step %c1 {
        %yd = arith.addi %m, %i : index
        %rd = arith.muli %yd, %st : index
        %id = arith.addi %rd, %x : index
        %vd = vector.load %z[%id] : memref<1073741824xi16>, vector<8xi16>
        %ip1 = arith.addi %i, %c1 : index
        %s1 = arith.muli %ip1, %c8 : index
        vector.store %vd, %dt[%s1] : memref<9240xi16>, vector<8xi16>
      }
      %sf = arith.muli %c1, %c8 : index
      %df0 = vector.load %dt[%sf] : memref<9240xi16>, vector<8xi16>
      vector.store %df0, %dt[%c0] : memref<9240xi16>, vector<8xi16>

      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %s0 = arith.muli %i, %c8 : index
        %s1 = arith.muli %ip1, %c8 : index
        %rc = arith.muli %i, %st : index
        %ic = arith.addi %rc, %x : index
        %vc  = vector.load %z[%ic]  : memref<1073741824xi16>, vector<8xi16>
        %vd0 = vector.load %dt[%s0] : memref<9240xi16>, vector<8xi16>
        %vd1 = vector.load %dt[%s1] : memref<9240xi16>, vector<8xi16>
        %c32 = arith.extsi %vc  : vector<8xi16> to vector<8xi32>
        %d0  = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %d1  = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
        %ds  = arith.addi %d0, %d1 : vector<8xi32>
        %mu  = arith.muli %ds, %vuu : vector<8xi32>
        %ur  = arith.addi %mu, %v512 : vector<8xi32>
        %up  = arith.shrsi %ur, %v10 : vector<8xi32>
        %evv = arith.subi %c32, %up : vector<8xi32>
        %e16 = arith.trunci %evv : vector<8xi32> to vector<8xi16>
        vector.store %e16, %ev[%s1] : memref<9240xi16>, vector<8xi16>
      }
      %sl  = arith.muli %m, %c8 : index
      %sp1 = arith.muli %mp1, %c8 : index
      %sp2 = arith.muli %mp2, %c8 : index
      %vf = vector.load %ev[%sf] : memref<9240xi16>, vector<8xi16>
      %vl = vector.load %ev[%sl] : memref<9240xi16>, vector<8xi16>
      vector.store %vf, %ev[%c0]  : memref<9240xi16>, vector<8xi16>
      vector.store %vl, %ev[%sp1] : memref<9240xi16>, vector<8xi16>
      vector.store %vl, %ev[%sp2] : memref<9240xi16>, vector<8xi16>

      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %ip2 = arith.addi %i, %c2 : index
        %ip3 = arith.addi %i, %c3 : index
        %s0 = arith.muli %i, %c8 : index
        %s1 = arith.muli %ip1, %c8 : index
        %s2 = arith.muli %ip2, %c8 : index
        %s3 = arith.muli %ip3, %c8 : index
        %vm1 = vector.load %ev[%s0] : memref<9240xi16>, vector<8xi16>
        %ve0 = vector.load %ev[%s1] : memref<9240xi16>, vector<8xi16>
        %ve1 = vector.load %ev[%s2] : memref<9240xi16>, vector<8xi16>
        %vp2 = vector.load %ev[%s3] : memref<9240xi16>, vector<8xi16>
        %vd  = vector.load %dt[%s1] : memref<9240xi16>, vector<8xi16>
        %em1 = arith.extsi %vm1 : vector<8xi16> to vector<8xi32>
        %e0  = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %e1  = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %ep2 = arith.extsi %vp2 : vector<8xi16> to vector<8xi32>
        %d0  = arith.extsi %vd  : vector<8xi16> to vector<8xi32>
        %m0  = arith.muli %e0, %vp0 : vector<8xi32>
        %m1  = arith.muli %e1, %vp1 : vector<8xi32>
        %s01 = arith.addi %m0, %m1 : vector<8xi32>
        %eou = arith.addi %em1, %ep2 : vector<8xi32>
        %mc  = arith.muli %eou, %vcc : vector<8xi32>
        %sm  = arith.subi %s01, %mc : vector<8xi32>
        %sr  = arith.addi %sm, %v512 : vector<8xi32>
        %pr  = arith.shrsi %sr, %v10 : vector<8xi32>
        %ov  = arith.addi %d0, %pr : vector<8xi32>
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

    // Scalar tail
    scf.for %x = %x_v8_end to %xe step %c1 {
      scf.for %i = %c0 to %m step %c1 {
        %yd = arith.addi %m, %i : index
        %rd = arith.muli %yd, %st : index
        %id = arith.addi %rd, %x : index
        %vd = memref.load %z[%id] : memref<1073741824xi16>
        %ip1 = arith.addi %i, %c1 : index
        memref.store %vd, %dt[%ip1] : memref<9240xi16>
      }
      %df0 = memref.load %dt[%c1] : memref<9240xi16>
      memref.store %df0, %dt[%c0] : memref<9240xi16>

      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %rc = arith.muli %i, %st : index
        %ic = arith.addi %rc, %x : index
        %vc  = memref.load %z[%ic]   : memref<1073741824xi16>
        %vd0 = memref.load %dt[%i]   : memref<9240xi16>
        %vd1 = memref.load %dt[%ip1] : memref<9240xi16>
        %c32 = arith.extsi %vc  : i16 to i32
        %d0  = arith.extsi %vd0 : i16 to i32
        %d1  = arith.extsi %vd1 : i16 to i32
        %ds  = arith.addi %d0, %d1 : i32
        %mu  = arith.muli %ds, %uu : i32
        %ur  = arith.addi %mu, %c512 : i32
        %up  = arith.shrsi %ur, %c10 : i32
        %evv = arith.subi %c32, %up : i32
        %e16 = arith.trunci %evv : i32 to i16
        memref.store %e16, %ev[%ip1] : memref<9240xi16>
      }
      %vf = memref.load %ev[%c1] : memref<9240xi16>
      %vl = memref.load %ev[%m]  : memref<9240xi16>
      memref.store %vf, %ev[%c0]  : memref<9240xi16>
      memref.store %vl, %ev[%mp1] : memref<9240xi16>
      memref.store %vl, %ev[%mp2] : memref<9240xi16>

      scf.for %i = %c0 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %ip2 = arith.addi %i, %c2 : index
        %ip3 = arith.addi %i, %c3 : index
        %vm1 = memref.load %ev[%i]   : memref<9240xi16>
        %ve0 = memref.load %ev[%ip1] : memref<9240xi16>
        %ve1 = memref.load %ev[%ip2] : memref<9240xi16>
        %vp2 = memref.load %ev[%ip3] : memref<9240xi16>
        %vd  = memref.load %dt[%ip1] : memref<9240xi16>
        %em1 = arith.extsi %vm1 : i16 to i32
        %e0  = arith.extsi %ve0 : i16 to i32
        %e1  = arith.extsi %ve1 : i16 to i32
        %ep2 = arith.extsi %vp2 : i16 to i32
        %d0  = arith.extsi %vd  : i16 to i32
        %m0  = arith.muli %e0, %p0 : i32
        %m1  = arith.muli %e1, %p1 : i32
        %s01 = arith.addi %m0, %m1 : i32
        %eou = arith.addi %em1, %ep2 : i32
        %mc  = arith.muli %eou, %cc : i32
        %sm  = arith.subi %s01, %mc : i32
        %sr  = arith.addi %sm, %c512 : i32
        %pr  = arith.shrsi %sr, %c10 : i32
        %ov  = arith.addi %d0, %pr : i32
        %o16 = arith.trunci %ov : i32 to i16
        %y2 = arith.muli %i, %c2 : index
        %y2p1 = arith.addi %y2, %c1 : index
        %re = arith.muli %y2, %st : index
        %ro = arith.muli %y2p1, %st : index
        %ie = arith.addi %re, %x : index
        %io = arith.addi %ro, %x : index
        memref.store %ve0, %z[%ie] : memref<1073741824xi16>
        memref.store %o16, %z[%io] : memref<1073741824xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 7. Full-Row 4-Tap Cubic Learned Horizontal Lifting (Exact Inverse)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_inv_h_strip(
      %z: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %y_s: i64, %y_e: i64,
      %p0_i64: i64, %p1_i64: i64, %cc_i64: i64, %u_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c8 = arith.constant 8 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10  : i32

    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w  : i64 to index
    %m  = arith.divui %cw, %c2 : index
    %mp1 = arith.addi %m, %c1 : index
    %mp2 = arith.addi %m, %c2 : index
    %ys = arith.index_cast %y_s : i64 to index
    %ye = arith.index_cast %y_e : i64 to index

    %p0 = arith.trunci %p0_i64 : i64 to i32
    %p1 = arith.trunci %p1_i64 : i64 to i32
    %cc = arith.trunci %cc_i64 : i64 to i32
    %uu = arith.trunci %u_i64  : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vcc = vector.broadcast %cc : i32 to vector<8xi32>
    %vuu = vector.broadcast %uu : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    %ev = memref.alloca() : memref<2064xi16>
    %dt = memref.alloca() : memref<2064xi16>
    %od = memref.alloca() : memref<2064xi16>

    %mn8 = arith.divui %m, %c8 : index
    %m8  = arith.muli %mn8, %c8 : index

    scf.for %y = %ys to %ye step %c1 {
      %row = arith.muli %y, %st : index
      %drow = arith.addi %row, %m : index

      // Copy detail half to dt[1..m]
      scf.for %i = %c0 to %m8 step %c8 {
        %id = arith.addi %drow, %i : index
        %ip1 = arith.addi %i, %c1 : index
        %vd = vector.load %z[%id] : memref<1073741824xi16>, vector<8xi16>
        vector.store %vd, %dt[%ip1] : memref<2064xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %id = arith.addi %drow, %i : index
        %ip1 = arith.addi %i, %c1 : index
        %vd = memref.load %z[%id] : memref<1073741824xi16>
        memref.store %vd, %dt[%ip1] : memref<2064xi16>
      }
      %d0_first = memref.load %dt[%c1] : memref<2064xi16>
      memref.store %d0_first, %dt[%c0] : memref<2064xi16>

      // Undo update: ev[i+1] = c[i] - ((u*(dt[i] + dt[i+1]) + 512) >> 10)
      scf.for %i = %c0 to %m8 step %c8 {
        %ip1 = arith.addi %i, %c1 : index
        %ci = arith.addi %row, %i : index
        %vc  = vector.load %z[%ci]   : memref<1073741824xi16>, vector<8xi16>
        %vd0 = vector.load %dt[%i]   : memref<2064xi16>, vector<8xi16>
        %vd1 = vector.load %dt[%ip1] : memref<2064xi16>, vector<8xi16>
        %c32 = arith.extsi %vc  : vector<8xi16> to vector<8xi32>
        %d0  = arith.extsi %vd0 : vector<8xi16> to vector<8xi32>
        %d1  = arith.extsi %vd1 : vector<8xi16> to vector<8xi32>
        %ds  = arith.addi %d0, %d1 : vector<8xi32>
        %mu  = arith.muli %ds, %vuu : vector<8xi32>
        %ur  = arith.addi %mu, %v512 : vector<8xi32>
        %up  = arith.shrsi %ur, %v10 : vector<8xi32>
        %evv = arith.subi %c32, %up : vector<8xi32>
        %e16 = arith.trunci %evv : vector<8xi32> to vector<8xi16>
        vector.store %e16, %ev[%ip1] : memref<2064xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %ci = arith.addi %row, %i : index
        %vc  = memref.load %z[%ci]   : memref<1073741824xi16>
        %vd0 = memref.load %dt[%i]   : memref<2064xi16>
        %vd1 = memref.load %dt[%ip1] : memref<2064xi16>
        %c32 = arith.extsi %vc  : i16 to i32
        %d0  = arith.extsi %vd0 : i16 to i32
        %d1  = arith.extsi %vd1 : i16 to i32
        %ds  = arith.addi %d0, %d1 : i32
        %mu  = arith.muli %ds, %uu : i32
        %ur  = arith.addi %mu, %c512 : i32
        %up  = arith.shrsi %ur, %c10 : i32
        %evv = arith.subi %c32, %up : i32
        %e16 = arith.trunci %evv : i32 to i16
        memref.store %e16, %ev[%ip1] : memref<2064xi16>
      }
      %ev_first = memref.load %ev[%c1] : memref<2064xi16>
      %ev_last  = memref.load %ev[%m]  : memref<2064xi16>
      memref.store %ev_first, %ev[%c0]  : memref<2064xi16>
      memref.store %ev_last,  %ev[%mp1] : memref<2064xi16>
      memref.store %ev_last,  %ev[%mp2] : memref<2064xi16>

      // Undo 4-tap cubic predict & interleave
      scf.for %i = %c0 to %m8 step %c8 {
        %ip1 = arith.addi %i, %c1 : index
        %ip2 = arith.addi %i, %c2 : index
        %ip3 = arith.addi %i, %c3 : index
        %vm1 = vector.load %ev[%i]   : memref<2064xi16>, vector<8xi16>
        %ve0 = vector.load %ev[%ip1] : memref<2064xi16>, vector<8xi16>
        %ve1 = vector.load %ev[%ip2] : memref<2064xi16>, vector<8xi16>
        %vp2 = vector.load %ev[%ip3] : memref<2064xi16>, vector<8xi16>
        %vd  = vector.load %dt[%ip1] : memref<2064xi16>, vector<8xi16>
        %em1 = arith.extsi %vm1 : vector<8xi16> to vector<8xi32>
        %e0  = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %e1  = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %ep2 = arith.extsi %vp2 : vector<8xi16> to vector<8xi32>
        %d0  = arith.extsi %vd  : vector<8xi16> to vector<8xi32>
        %m0  = arith.muli %e0, %vp0 : vector<8xi32>
        %m1  = arith.muli %e1, %vp1 : vector<8xi32>
        %s01 = arith.addi %m0, %m1 : vector<8xi32>
        %eou = arith.addi %em1, %ep2 : vector<8xi32>
        %mc  = arith.muli %eou, %vcc : vector<8xi32>
        %sm  = arith.subi %s01, %mc : vector<8xi32>
        %sr  = arith.addi %sm, %v512 : vector<8xi32>
        %pr  = arith.shrsi %sr, %v10 : vector<8xi32>
        %ov  = arith.addi %d0, %pr : vector<8xi32>
        %o16 = arith.trunci %ov : vector<8xi32> to vector<8xi16>
        %vlo = vector.shuffle %ve0, %o16 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi16>, vector<8xi16>
        %vhi = vector.shuffle %ve0, %o16 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
        %i2 = arith.muli %i, %c2 : index
        %ie0 = arith.addi %row, %i2 : index
        %ie1 = arith.addi %ie0, %c8 : index
        vector.store %vlo, %z[%ie0] : memref<1073741824xi16>, vector<8xi16>
        vector.store %vhi, %z[%ie1] : memref<1073741824xi16>, vector<8xi16>
      }
      scf.for %i = %m8 to %m step %c1 {
        %ip1 = arith.addi %i, %c1 : index
        %ip2 = arith.addi %i, %c2 : index
        %ip3 = arith.addi %i, %c3 : index
        %vm1 = memref.load %ev[%i]   : memref<2064xi16>
        %ve0 = memref.load %ev[%ip1] : memref<2064xi16>
        %ve1 = memref.load %ev[%ip2] : memref<2064xi16>
        %vp2 = memref.load %ev[%ip3] : memref<2064xi16>
        %vd  = memref.load %dt[%ip1] : memref<2064xi16>
        %em1 = arith.extsi %vm1 : i16 to i32
        %e0  = arith.extsi %ve0 : i16 to i32
        %e1  = arith.extsi %ve1 : i16 to i32
        %ep2 = arith.extsi %vp2 : i16 to i32
        %d0  = arith.extsi %vd  : i16 to i32
        %m0  = arith.muli %e0, %p0 : i32
        %m1  = arith.muli %e1, %p1 : i32
        %s01 = arith.addi %m0, %m1 : i32
        %eou = arith.addi %em1, %ep2 : i32
        %mc  = arith.muli %eou, %cc : i32
        %sm  = arith.subi %s01, %mc : i32
        %sr  = arith.addi %sm, %c512 : i32
        %pr  = arith.shrsi %sr, %c10 : i32
        %ov  = arith.addi %d0, %pr : i32
        %o16 = arith.trunci %ov : i32 to i16
        %i2 = arith.muli %i, %c2 : index
        %i2p1 = arith.addi %i2, %c1 : index
        %ie = arith.addi %row, %i2 : index
        %io = arith.addi %row, %i2p1 : index
        memref.store %ve0, %z[%ie] : memref<1073741824xi16>
        memref.store %o16, %z[%io] : memref<1073741824xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 8. Continuous Full-Frame Subband Bottleneck + Latent-Space MMSE Gain Restoration
  //    qstep_in < 0 signals nearest-integer rounding (for LL: qstep = -qstep_in, bias = qs/2).
  //    qstep_in > 0 signals perceptual deadzone (detail bands: bias = 0.30 * qs).
  //    Computes exact MMSE optimal dequantization gain g in Q7 [64..191] (128 = 1.0x)
  //    directly in the neural latent space to remove shrinkage bias & ringing (ZERO 3x3 CNN!).
  //    Returns 0 if subband is all-zero (inactive), else gain_q7 in [64..191].
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_quant_subband(
      %z: memref<1073741824xi16>,
      %q_out: memref<1073741824xi16>,
      %stride: i64, %x0: i64, %y0: i64, %bw: i64, %bh: i64, %qstep_in: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c10_i32 = arith.constant 10 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c7_i64 = arith.constant 7 : i64
    %c20_i64 = arith.constant 20 : i64
    %c64_i64 = arith.constant 64 : i64
    %c80_i64 = arith.constant 80 : i64
    %c128_i64 = arith.constant 128 : i64
    %c191_i64 = arith.constant 191 : i64
    %c1048576_i64 = arith.constant 1048576 : i64

    %st = arith.index_cast %stride : i64 to index
    %xi0 = arith.index_cast %x0 : i64 to index
    %yi0 = arith.index_cast %y0 : i64 to index
    %wi  = arith.index_cast %bw : i64 to index
    %hi  = arith.index_cast %bh : i64 to index

    %is_ll = arith.cmpi slt, %qstep_in, %c0_i64 : i64
    %neg_q = arith.subi %c0_i64, %qstep_in : i64
    %qabs64 = arith.select %is_ll, %neg_q, %qstep_in : i64
    %qr = arith.trunci %qabs64 : i64 to i32
    %qs = arith.maxsi %qr, %c1_i32 : i32
    %qs64 = arith.extsi %qs : i32 to i64
    %b_ll = arith.divsi %qs, %c2_i32 : i32
    %bm = arith.muli %qs, %c3_i32 : i32
    %b_det = arith.divsi %bm, %c10_i32 : i32
    %bias = arith.select %is_ll, %b_ll, %b_det : i32

    %rn0 = arith.addi %c1048576_i64, %qs64 : i64
    %rn1 = arith.subi %rn0, %c1_i64 : i64
    %recip64 = arith.divsi %rn1, %qs64 : i64

    %vb = vector.broadcast %bias : i32 to vector<8xi32>
    %vr = vector.broadcast %recip64 : i64 to vector<8xi64>
    %vz = arith.constant dense<0> : vector<8xi32>
    %vsh = arith.constant dense<20> : vector<8xi64>
    %vz64 = arith.constant dense<0> : vector<8xi64>

    %n8 = arith.divui %wi, %c8 : index
    %w8 = arith.muli %n8, %c8 : index

    %sum_zq, %sum_qq = scf.for %dy = %c0 to %hi step %c1
        iter_args(%azq_y = %c0_i64, %aqq_y = %c0_i64) -> (i64, i64) {
      %y = arith.addi %yi0, %dy : index
      %zrow = arith.muli %y, %st : index
      %qrow = arith.muli %dy, %wi : index

      %vzq, %vqq = scf.for %dx = %c0 to %w8 step %c8
          iter_args(%avzq = %vz64, %avqq = %vz64) -> (vector<8xi64>, vector<8xi64>) {
        %zx = arith.addi %xi0, %dx : index
        %zi = arith.addi %zrow, %zx : index
        %qi = arith.addi %qrow, %dx : index
        %zv16 = vector.load %z[%zi] : memref<1073741824xi16>, vector<8xi16>
        %zv = arith.extsi %zv16 : vector<8xi16> to vector<8xi32>
        %is_n = arith.cmpi slt, %zv, %vz : vector<8xi32>
        %az = math.absi %zv : vector<8xi32>
        %num = arith.addi %az, %vb : vector<8xi32>
        %num64 = arith.extsi %num : vector<8xi32> to vector<8xi64>
        %prd = arith.muli %num64, %vr : vector<8xi64>
        %aq64 = arith.shrsi %prd, %vsh : vector<8xi64>
        %aq = arith.trunci %aq64 : vector<8xi64> to vector<8xi32>
        %naq = arith.subi %vz, %aq : vector<8xi32>
        %qv = arith.select %is_n, %naq, %aq : vector<8xi1>, vector<8xi32>
        %q16 = arith.trunci %qv : vector<8xi32> to vector<8xi16>
        vector.store %q16, %q_out[%qi] : memref<1073741824xi16>, vector<8xi16>

        %zv64 = arith.extsi %zv : vector<8xi32> to vector<8xi64>
        %qv64 = arith.extsi %qv : vector<8xi32> to vector<8xi64>
        %pzq = arith.muli %zv64, %qv64 : vector<8xi64>
        %pqq = arith.muli %qv64, %qv64 : vector<8xi64>
        %nzq = arith.addi %avzq, %pzq : vector<8xi64>
        %nqq = arith.addi %avqq, %pqq : vector<8xi64>
        scf.yield %nzq, %nqq : vector<8xi64>, vector<8xi64>
      }
      %rzq = vector.reduction <add>, %vzq : vector<8xi64> into i64
      %rqq = vector.reduction <add>, %vqq : vector<8xi64> into i64
      %azq1 = arith.addi %azq_y, %rzq : i64
      %aqq1 = arith.addi %aqq_y, %rqq : i64

      %azq2, %aqq2 = scf.for %dx = %w8 to %wi step %c1
          iter_args(%szq = %azq1, %sqq = %aqq1) -> (i64, i64) {
        %zx = arith.addi %xi0, %dx : index
        %zi = arith.addi %zrow, %zx : index
        %qi = arith.addi %qrow, %dx : index
        %zs16 = memref.load %z[%zi] : memref<1073741824xi16>
        %zv = arith.extsi %zs16 : i16 to i32
        %is_n = arith.cmpi slt, %zv, %c0_i32 : i32
        %az = math.absi %zv : i32
        %num = arith.addi %az, %bias : i32
        %num64 = arith.extsi %num : i32 to i64
        %prd = arith.muli %num64, %recip64 : i64
        %aq64 = arith.shrsi %prd, %c20_i64 : i64
        %aq = arith.trunci %aq64 : i64 to i32
        %naq = arith.subi %c0_i32, %aq : i32
        %qv = arith.select %is_n, %naq, %aq : i32
        %q16 = arith.trunci %qv : i32 to i16
        memref.store %q16, %q_out[%qi] : memref<1073741824xi16>

        %zv64 = arith.extsi %zv : i32 to i64
        %qv64 = arith.extsi %qv : i32 to i64
        %pzq = arith.muli %zv64, %qv64 : i64
        %pqq = arith.muli %qv64, %qv64 : i64
        %nzq = arith.addi %szq, %pzq : i64
        %nqq = arith.addi %sqq, %pqq : i64
        scf.yield %nzq, %nqq : i64, i64
      }
      scf.yield %azq2, %aqq2 : i64, i64
    }

    %is_act = arith.cmpi sgt, %sum_qq, %c0_i64 : i64
    %gain_out = scf.if %is_act -> (i64) {
      %small_q = arith.cmpi sle, %qs64, %c2_i64 : i64
      %use_unity = arith.ori %is_ll, %small_q : i1
      %g_q7 = scf.if %use_unity -> (i64) {
        scf.yield %c128_i64 : i64
      } else {
        %den = arith.muli %sum_qq, %qs64 : i64
        %half = arith.shrsi %den, %c1_i64 : i64
        %num0 = arith.shli %sum_zq, %c7_i64 : i64
        %num1 = arith.addi %num0, %half : i64
        %g_raw = arith.divsi %num1, %den : i64
        %g1 = arith.maxsi %g_raw, %c80_i64 : i64
        %g2 = arith.minsi %g1, %c191_i64 : i64
        scf.yield %g2 : i64
      }
      %dq_num0 = arith.muli %qs64, %g_q7 : i64
      %dq_num1 = arith.addi %dq_num0, %c64_i64 : i64
      %dq_raw  = arith.shrsi %dq_num1, %c7_i64 : i64
      %dq_step = arith.maxsi %dq_raw, %c1_i64 : i64
      func.call @aaa_ff_dequant_subband(%q_out, %z, %stride, %x0, %y0, %bw, %bh, %dq_step, %c1_i64)
          : (memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64) -> ()
      scf.yield %g_q7 : i64
    } else {
      func.call @aaa_ff_dequant_subband(%q_out, %z, %stride, %x0, %y0, %bw, %bh, %c1_i64, %c0_i64)
          : (memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64) -> ()
      scf.yield %c0_i64 : i64
    }
    return %gain_out : i64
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
      %is_neg_q = arith.cmpi slt, %qstep_in, %c0_i64 : i64
      %nq = arith.subi %c0_i64, %qstep_in : i64
      %qa64 = arith.select %is_neg_q, %nq, %qstep_in : i64
      %qr = arith.trunci %qa64 : i64 to i32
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
  // 10. Cache-Optimal Row-Streaming 4-Tap Cubic Vertical Lifting (Zero TLB Misses!)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_fwd_v_p1(
      %z: memref<1073741824xi16>,
      %tmp: memref<1073741824xi16>,
      %stride: i64, %cur_w: i64, %cur_h: i64,
      %i_s: i64, %i_e: i64, %p0_i64: i64, %p1_i64: i64, %cc_i64: i64) {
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
    %cc = arith.trunci %cc_i64 : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vcc = vector.broadcast %cc : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    scf.for %i = %is to %ie step %c1 {
      %is_z = arith.cmpi eq, %i, %c0 : index
      %im1_r = arith.subi %i, %c1 : index
      %im1 = arith.select %is_z, %c0, %im1_r : index
      %ip1_r = arith.addi %i, %c1 : index
      %ip1 = arith.minui %ip1_r, %mm1 : index
      %ip2_r = arith.addi %i, %c2 : index
      %ip2 = arith.minui %ip2_r, %mm1 : index

      %y_m1 = arith.muli %im1, %c2 : index
      %y_e0 = arith.muli %i, %c2 : index
      %y_o0 = arith.addi %y_e0, %c1 : index
      %y_e1 = arith.muli %ip1, %c2 : index
      %y_p2 = arith.muli %ip2, %c2 : index
      %y_d  = arith.addi %m, %i : index

      %r_m1 = arith.muli %y_m1, %st : index
      %r_e0 = arith.muli %y_e0, %st : index
      %r_o0 = arith.muli %y_o0, %st : index
      %r_e1 = arith.muli %y_e1, %st : index
      %r_p2 = arith.muli %y_p2, %st : index
      %r_d  = arith.muli %y_d, %st : index

      scf.for %x = %c0 to %cw step %c8 {
        %im1_i = arith.addi %r_m1, %x : index
        %ie0 = arith.addi %r_e0, %x : index
        %io0 = arith.addi %r_o0, %x : index
        %ie1 = arith.addi %r_e1, %x : index
        %ip2_i = arith.addi %r_p2, %x : index
        %id  = arith.addi %r_d, %x : index
        %vm1 = vector.load %z[%im1_i] : memref<1073741824xi16>, vector<8xi16>
        %ve0 = vector.load %z[%ie0]   : memref<1073741824xi16>, vector<8xi16>
        %vo0 = vector.load %z[%io0]   : memref<1073741824xi16>, vector<8xi16>
        %ve1 = vector.load %z[%ie1]   : memref<1073741824xi16>, vector<8xi16>
        %vp2 = vector.load %z[%ip2_i] : memref<1073741824xi16>, vector<8xi16>
        %em1 = arith.extsi %vm1 : vector<8xi16> to vector<8xi32>
        %e0  = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %o0  = arith.extsi %vo0 : vector<8xi16> to vector<8xi32>
        %e1  = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %ep2 = arith.extsi %vp2 : vector<8xi16> to vector<8xi32>
        %m0  = arith.muli %e0, %vp0 : vector<8xi32>
        %m1  = arith.muli %e1, %vp1 : vector<8xi32>
        %s01 = arith.addi %m0, %m1 : vector<8xi32>
        %eou = arith.addi %em1, %ep2 : vector<8xi32>
        %mc  = arith.muli %eou, %vcc : vector<8xi32>
        %sm  = arith.subi %s01, %mc : vector<8xi32>
        %sr  = arith.addi %sm, %v512 : vector<8xi32>
        %pr  = arith.shrsi %sr, %v10 : vector<8xi32>
        %dv  = arith.subi %o0, %pr : vector<8xi32>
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
      %i_s: i64, %i_e: i64, %u_i64: i64) {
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
    %uu = arith.trunci %u_i64 : i64 to i32
    %vuu = vector.broadcast %uu : i32 to vector<8xi32>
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
        %ds = arith.addi %d0, %d1 : vector<8xi32>
        %mu = arith.muli %ds, %vuu : vector<8xi32>
        %sr = arith.addi %mu, %v512 : vector<8xi32>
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
      %i_s: i64, %i_e: i64, %u_i64: i64) {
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
    %uu = arith.trunci %u_i64 : i64 to i32
    %vuu = vector.broadcast %uu : i32 to vector<8xi32>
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
        %ds  = arith.addi %d0, %d1 : vector<8xi32>
        %mu  = arith.muli %ds, %vuu : vector<8xi32>
        %sr  = arith.addi %mu, %v512 : vector<8xi32>
        %up  = arith.shrsi %sr, %v10 : vector<8xi32>
        %ev  = arith.subi %c32, %up : vector<8xi32>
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
      %i_s: i64, %i_e: i64, %p0_i64: i64, %p1_i64: i64, %cc_i64: i64) {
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
    %cc = arith.trunci %cc_i64 : i64 to i32
    %vp0 = vector.broadcast %p0 : i32 to vector<8xi32>
    %vp1 = vector.broadcast %p1 : i32 to vector<8xi32>
    %vcc = vector.broadcast %cc : i32 to vector<8xi32>
    %v512 = arith.constant dense<512> : vector<8xi32>
    %v10  = arith.constant dense<10>  : vector<8xi32>

    scf.for %i = %is to %ie step %c1 {
      %is_z = arith.cmpi eq, %i, %c0 : index
      %im1_r = arith.subi %i, %c1 : index
      %im1 = arith.select %is_z, %c0, %im1_r : index
      %ip1_r = arith.addi %i, %c1 : index
      %ip1 = arith.minui %ip1_r, %mm1 : index
      %ip2_r = arith.addi %i, %c2 : index
      %ip2 = arith.minui %ip2_r, %mm1 : index

      %y_m1 = arith.muli %im1, %c2 : index
      %y_e0 = arith.muli %i, %c2 : index
      %y_o0 = arith.addi %y_e0, %c1 : index
      %y_e1 = arith.muli %ip1, %c2 : index
      %y_p2 = arith.muli %ip2, %c2 : index
      %y_d  = arith.addi %m, %i : index

      %r_m1 = arith.muli %y_m1, %st : index
      %r_e0 = arith.muli %y_e0, %st : index
      %r_o0 = arith.muli %y_o0, %st : index
      %r_e1 = arith.muli %y_e1, %st : index
      %r_p2 = arith.muli %y_p2, %st : index
      %r_d  = arith.muli %y_d, %st : index

      scf.for %x = %c0 to %cw step %c8 {
        %im1_i = arith.addi %r_m1, %x : index
        %ie0 = arith.addi %r_e0, %x : index
        %io0 = arith.addi %r_o0, %x : index
        %ie1 = arith.addi %r_e1, %x : index
        %ip2_i = arith.addi %r_p2, %x : index
        %id  = arith.addi %r_d, %x : index
        %vm1 = vector.load %tmp[%im1_i] : memref<1073741824xi16>, vector<8xi16>
        %ve0 = vector.load %tmp[%ie0]   : memref<1073741824xi16>, vector<8xi16>
        %ve1 = vector.load %tmp[%ie1]   : memref<1073741824xi16>, vector<8xi16>
        %vp2 = vector.load %tmp[%ip2_i] : memref<1073741824xi16>, vector<8xi16>
        %vd  = vector.load %z[%id]      : memref<1073741824xi16>, vector<8xi16>
        %em1 = arith.extsi %vm1 : vector<8xi16> to vector<8xi32>
        %e0  = arith.extsi %ve0 : vector<8xi16> to vector<8xi32>
        %e1  = arith.extsi %ve1 : vector<8xi16> to vector<8xi32>
        %ep2 = arith.extsi %vp2 : vector<8xi16> to vector<8xi32>
        %d0  = arith.extsi %vd  : vector<8xi16> to vector<8xi32>
        %m0  = arith.muli %e0, %vp0 : vector<8xi32>
        %m1  = arith.muli %e1, %vp1 : vector<8xi32>
        %s01 = arith.addi %m0, %m1 : vector<8xi32>
        %eou = arith.addi %em1, %ep2 : vector<8xi32>
        %mc  = arith.muli %eou, %vcc : vector<8xi32>
        %sm  = arith.subi %s01, %mc : vector<8xi32>
        %sr  = arith.addi %sm, %v512 : vector<8xi32>
        %pr  = arith.shrsi %sr, %v10 : vector<8xi32>
        %ov  = arith.addi %d0, %pr : vector<8xi32>
        %o16 = arith.trunci %ov : vector<8xi32> to vector<8xi16>
        vector.store %o16, %tmp[%io0] : memref<1073741824xi16>, vector<8xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 13. Direct Latent-Space Per-Subband Wiener Temporal Context Fusion & Dequant
  //     z_out = clamp_i16(((alpha_q4 * z_ref + 8) >> 4) + (is_active ? q_in * dq_step : 0))
  //     Fast SIMD paths for alpha=0 (intra), alpha=16 & dead (copy z_ref), and general fuse!
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_latent_dequant_fuse_subband(
      %q_in: memref<1073741824xi16>,
      %z_ref: memref<1073741824xi16>,
      %z_out: memref<1073741824xi16>,
      %stride: i64, %x0: i64, %y0: i64, %bw: i64, %bh: i64,
      %dq_step: i64, %alpha_q4: i64, %is_active: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i64 = arith.constant 0 : i64
    %c16_i64 = arith.constant 16 : i64
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %cmin_i32 = arith.constant -32768 : i32
    %cmax_i32 = arith.constant 32767 : i32

    %st = arith.index_cast %stride : i64 to index
    %xi0 = arith.index_cast %x0 : i64 to index
    %yi0 = arith.index_cast %y0 : i64 to index
    %wi  = arith.index_cast %bw : i64 to index
    %hi  = arith.index_cast %bh : i64 to index
    %n8 = arith.divui %wi, %c8 : index
    %w8 = arith.muli %n8, %c8 : index

    %a_is_0  = arith.cmpi eq, %alpha_q4, %c0_i64 : i64
    %a_is_16 = arith.cmpi eq, %alpha_q4, %c16_i64 : i64
    %act     = arith.cmpi ne, %is_active, %c0_i64 : i64

    %dq32_r = arith.trunci %dq_step : i64 to i32
    %dq32   = arith.maxsi %dq32_r, %c1_i32 : i32
    %a32    = arith.trunci %alpha_q4 : i64 to i32

    %vdq  = vector.broadcast %dq32 : i32 to vector<8xi32>
    %va   = vector.broadcast %a32 : i32 to vector<8xi32>
    %v8   = arith.constant dense<8> : vector<8xi32>
    %v4   = arith.constant dense<4> : vector<8xi32>
    %vmin = arith.constant dense<-32768> : vector<8xi32>
    %vmax = arith.constant dense<32767> : vector<8xi32>

    scf.if %a_is_0 {
      func.call @aaa_ff_dequant_subband(%q_in, %z_out, %stride, %x0, %y0, %bw, %bh, %dq_step, %is_active)
          : (memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64) -> ()
    } else {
      scf.if %act {
        scf.for %dy = %c0 to %hi step %c1 {
          %y = arith.addi %yi0, %dy : index
          %zrow = arith.muli %y, %st : index
          %qrow = arith.muli %dy, %wi : index
          scf.for %dx = %c0 to %w8 step %c8 {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %qi = arith.addi %qrow, %dx : index
            %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
            %qv16 = vector.load %q_in[%qi]  : memref<1073741824xi16>, vector<8xi16>
            %rv = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
            %qv = arith.extsi %qv16 : vector<8xi16> to vector<8xi32>
            %pm = arith.muli %rv, %va : vector<8xi32>
            %pr = arith.addi %pm, %v8 : vector<8xi32>
            %pred = arith.shrsi %pr, %v4 : vector<8xi32>
            %res = arith.muli %qv, %vdq : vector<8xi32>
            %sum = arith.addi %pred, %res : vector<8xi32>
            %c1v = arith.maxsi %sum, %vmin : vector<8xi32>
            %c2v = arith.minsi %c1v, %vmax : vector<8xi32>
            %out16 = arith.trunci %c2v : vector<8xi32> to vector<8xi16>
            vector.store %out16, %z_out[%zi] : memref<1073741824xi16>, vector<8xi16>
          }
          scf.for %dx = %w8 to %wi step %c1 {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %qi = arith.addi %qrow, %dx : index
            %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
            %qs16 = memref.load %q_in[%qi]  : memref<1073741824xi16>
            %rs = arith.extsi %rs16 : i16 to i32
            %qs = arith.extsi %qs16 : i16 to i32
            %pm = arith.muli %rs, %a32 : i32
            %pr = arith.addi %pm, %c8_i32 : i32
            %pred = arith.shrsi %pr, %c4_i32 : i32
            %res = arith.muli %qs, %dq32 : i32
            %sum = arith.addi %pred, %res : i32
            %c1s = arith.maxsi %sum, %cmin_i32 : i32
            %c2s = arith.minsi %c1s, %cmax_i32 : i32
            %out16 = arith.trunci %c2s : i32 to i16
            memref.store %out16, %z_out[%zi] : memref<1073741824xi16>
          }
        }
      } else {
        scf.if %a_is_16 {
          scf.for %dy = %c0 to %hi step %c1 {
            %y = arith.addi %yi0, %dy : index
            %zrow = arith.muli %y, %st : index
            scf.for %dx = %c0 to %w8 step %c8 {
              %zx = arith.addi %xi0, %dx : index
              %zi = arith.addi %zrow, %zx : index
              %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
              vector.store %rv16, %z_out[%zi] : memref<1073741824xi16>, vector<8xi16>
            }
            scf.for %dx = %w8 to %wi step %c1 {
              %zx = arith.addi %xi0, %dx : index
              %zi = arith.addi %zrow, %zx : index
              %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
              memref.store %rs16, %z_out[%zi] : memref<1073741824xi16>
            }
          }
        } else {
          scf.for %dy = %c0 to %hi step %c1 {
            %y = arith.addi %yi0, %dy : index
            %zrow = arith.muli %y, %st : index
            scf.for %dx = %c0 to %w8 step %c8 {
              %zx = arith.addi %xi0, %dx : index
              %zi = arith.addi %zrow, %zx : index
              %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
              %rv = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
              %pm = arith.muli %rv, %va : vector<8xi32>
              %pr = arith.addi %pm, %v8 : vector<8xi32>
              %pred = arith.shrsi %pr, %v4 : vector<8xi32>
              %out16 = arith.trunci %pred : vector<8xi32> to vector<8xi16>
              vector.store %out16, %z_out[%zi] : memref<1073741824xi16>, vector<8xi16>
            }
            scf.for %dx = %w8 to %wi step %c1 {
              %zx = arith.addi %xi0, %dx : index
              %zi = arith.addi %zrow, %zx : index
              %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
              %rs = arith.extsi %rs16 : i16 to i32
              %pm = arith.muli %rs, %a32 : i32
              %pr = arith.addi %pm, %c8_i32 : i32
              %pred = arith.shrsi %pr, %c4_i32 : i32
              %out16 = arith.trunci %pred : i32 to i16
              memref.store %out16, %z_out[%zi] : memref<1073741824xi16>
            }
          }
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 14. Direct Latent-Space Per-Subband Wiener Context Gate + Quant + MMSE Gain
  //     Finds exact MMSE temporal gate alpha_q4 in [0..16] (16 = 1.0, 0 = intra refresh),
  //     quantizes residual R = z_cur - ((alpha_q4 * z_ref + 8) >> 4),
  //     computes MMSE dequant gain_q7 in {0} U [80..191],
  //     writes exact reconstructed latent back into z_cur IN PLACE,
  //     and returns packed (alpha_q4 << 8) | gain_q7!
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_latent_gate_quant_subband(
      %z_cur: memref<1073741824xi16>,
      %z_ref: memref<1073741824xi16>,
      %q_out: memref<1073741824xi16>,
      %stride: i64, %x0: i64, %y0: i64, %bw: i64, %bh: i64,
      %qstep_in: i64, %is_intra: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c10_i32 = arith.constant 10 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c4_i64 = arith.constant 4 : i64
    %c7_i64 = arith.constant 7 : i64
    %c8_i64 = arith.constant 8 : i64
    %c15_i64 = arith.constant 15 : i64
    %c16_i64 = arith.constant 16 : i64
    %c20_i64 = arith.constant 20 : i64
    %c64_i64 = arith.constant 64 : i64
    %c80_i64 = arith.constant 80 : i64
    %c95_i64 = arith.constant 95 : i64
    %c100_i64 = arith.constant 100 : i64
    %c128_i64 = arith.constant 128 : i64
    %c191_i64 = arith.constant 191 : i64
    %c1048576_i64 = arith.constant 1048576 : i64

    %intra_b = arith.cmpi ne, %is_intra, %c0_i64 : i64
    %ret = scf.if %intra_b -> (i64) {
      %g_i = func.call @aaa_ff_quant_subband(%z_cur, %q_out, %stride, %x0, %y0, %bw, %bh, %qstep_in)
          : (memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64) -> i64
      scf.yield %g_i : i64
    } else {
      %st  = arith.index_cast %stride : i64 to index
      %xi0 = arith.index_cast %x0 : i64 to index
      %yi0 = arith.index_cast %y0 : i64 to index
      %wi  = arith.index_cast %bw : i64 to index
      %hi  = arith.index_cast %bh : i64 to index
      %n8  = arith.divui %wi, %c8 : index
      %w8  = arith.muli %n8, %c8 : index
      %vz64 = arith.constant dense<0> : vector<8xi64>
      %c2_idx = arith.constant 2 : index
      %c4_idx = arith.constant 4 : index
      %c128_idx = arith.constant 128 : index
      %c512_idx = arith.constant 512 : index
      %big_h = arith.cmpi uge, %hi, %c128_idx : index
      %huge_h = arith.cmpi uge, %hi, %c512_idx : index
      %dy_s0 = arith.select %big_h, %c2_idx, %c1 : index
      %dy_step = arith.select %huge_h, %c4_idx, %dy_s0 : index

      // Pass 1: Compute exact subband Wiener stats <Z_cur,Z_cur>, <Z_cur,Z_ref>, <Z_ref,Z_ref>
      %sum_cc, %sum_cr, %sum_rr = scf.for %dy = %c0 to %hi step %dy_step
          iter_args(%acc_y = %c0_i64, %acr_y = %c0_i64, %arr_y = %c0_i64) -> (i64, i64, i64) {
        %y = arith.addi %yi0, %dy : index
        %zrow = arith.muli %y, %st : index
        %vcc, %vcr, %vrr = scf.for %dx = %c0 to %w8 step %c8
            iter_args(%avcc = %vz64, %avcr = %vz64, %avrr = %vz64) -> (vector<8xi64>, vector<8xi64>, vector<8xi64>) {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          %cv16 = vector.load %z_cur[%zi] : memref<1073741824xi16>, vector<8xi16>
          %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
          %cv32 = arith.extsi %cv16 : vector<8xi16> to vector<8xi32>
          %rv32 = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
          %pcc32 = arith.muli %cv32, %cv32 : vector<8xi32>
          %pcr32 = arith.muli %cv32, %rv32 : vector<8xi32>
          %prr32 = arith.muli %rv32, %rv32 : vector<8xi32>
          %pcc = arith.extsi %pcc32 : vector<8xi32> to vector<8xi64>
          %pcr = arith.extsi %pcr32 : vector<8xi32> to vector<8xi64>
          %prr = arith.extsi %prr32 : vector<8xi32> to vector<8xi64>
          %ncc = arith.addi %avcc, %pcc : vector<8xi64>
          %ncr = arith.addi %avcr, %pcr : vector<8xi64>
          %nrr = arith.addi %avrr, %prr : vector<8xi64>
          scf.yield %ncc, %ncr, %nrr : vector<8xi64>, vector<8xi64>, vector<8xi64>
        }
        %rcc = vector.reduction <add>, %vcc : vector<8xi64> into i64
        %rcr = vector.reduction <add>, %vcr : vector<8xi64> into i64
        %rrr = vector.reduction <add>, %vrr : vector<8xi64> into i64
        %acc1 = arith.addi %acc_y, %rcc : i64
        %acr1 = arith.addi %acr_y, %rcr : i64
        %arr1 = arith.addi %arr_y, %rrr : i64

        %acc2, %acr2, %arr2 = scf.for %dx = %w8 to %wi step %c1
            iter_args(%scc = %acc1, %scr = %acr1, %srr = %arr1) -> (i64, i64, i64) {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          %cs16 = memref.load %z_cur[%zi] : memref<1073741824xi16>
          %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
          %cs = arith.extsi %cs16 : i16 to i64
          %rs = arith.extsi %rs16 : i16 to i64
          %pcc = arith.muli %cs, %cs : i64
          %pcr = arith.muli %cs, %rs : i64
          %prr = arith.muli %rs, %rs : i64
          %ncc = arith.addi %scc, %pcc : i64
          %ncr = arith.addi %scr, %pcr : i64
          %nrr = arith.addi %srr, %prr : i64
          scf.yield %ncc, %ncr, %nrr : i64, i64, i64
        }
        scf.yield %acc2, %acr2, %arr2 : i64, i64, i64
      }

      // RD-Safe Anti-Ratchet Wiener Gate:
      //   NEVER decay static backgrounds at high QP (alpha < 16 shrinks static regions & fades them
      //   below deadzone!). Only allow alpha < 16 when the subband is genuinely decorrelated:
      //   - On LL: only full intra reset (alpha = 0) when sse(0) < 0.50 * sse(16) (scene change).
      //   - On details: only when alpha_cand <= 10 (rho <= 0.65) AND sse(alpha) < 0.55 * sse(16).
      %is_ll = arith.cmpi slt, %qstep_in, %c0_i64 : i64
      %c50_i64 = arith.constant 50 : i64
      %c68_i64 = arith.constant 68 : i64
      %c12_i64 = arith.constant 12 : i64
      %thr_pct = arith.select %is_ll, %c50_i64, %c68_i64 : i64
      %has_ref = arith.cmpi sgt, %sum_rr, %c0_i64 : i64
      %alpha_q4 = scf.if %has_ref -> (i64) {
        %pos_cor = arith.cmpi sgt, %sum_cr, %c0_i64 : i64
        %a_cand0 = scf.if %pos_cor -> (i64) {
          %half_rr = arith.shrsi %sum_rr, %c1_i64 : i64
          %num_a0 = arith.shli %sum_cr, %c4_i64 : i64
          %num_a1 = arith.addi %num_a0, %half_rr : i64
          %araw = arith.divsi %num_a1, %sum_rr : i64
          %ac1  = arith.minsi %araw, %c16_i64 : i64
          scf.yield %ac1 : i64
        } else {
          scf.yield %c0_i64 : i64
        }
        %a_cand = arith.select %is_ll, %c0_i64, %a_cand0 : i64
        // Compare exact sse(alpha_cand) vs sse(16) in Q8 units (exact: 256*cc - 32*a*cr + a*a*rr)
        %c5_i64_a = arith.constant 5 : i64
        %c9_i64_a = arith.constant 9 : i64
        %cc256 = arith.shli %sum_cc, %c8_i64 : i64
        %cr512 = arith.shli %sum_cr, %c9_i64_a : i64
        %rr256 = arith.shli %sum_rr, %c8_i64 : i64
        %s16_0 = arith.subi %cc256, %cr512 : i64
        %sse16 = arith.addi %s16_0, %rr256 : i64

        %a2    = arith.muli %a_cand, %a_cand : i64
        %cr_m0 = arith.muli %a_cand, %sum_cr : i64
        %cr_m  = arith.shli %cr_m0, %c5_i64_a : i64
        %rr_m  = arith.muli %a2, %sum_rr : i64
        %sw0   = arith.subi %cc256, %cr_m : i64
        %ssew  = arith.addi %sw0, %rr_m : i64

        // Shift down by 8 before *100 to prevent any i64 overflow on 4K bands
        %sse16_s = arith.shrsi %sse16, %c8_i64 : i64
        %ssew_s  = arith.shrsi %ssew,  %c8_i64 : i64
        %lhs = arith.muli %ssew_s, %c100_i64 : i64
        %rhs = arith.muli %sse16_s, %thr_pct : i64
        %worth_sse = arith.cmpi slt, %lhs, %rhs : i64
        %decorr = arith.cmpi sle, %a_cand, %c12_i64 : i64
        %worth = arith.andi %worth_sse, %decorr : i1
        %afin = arith.select %worth, %a_cand, %c16_i64 : i64
        scf.yield %afin : i64
      } else {
        scf.yield %c16_i64 : i64
      }

      // Pass 2: Fused predict + quantize residual + MMSE gain
      %neg_q = arith.subi %c0_i64, %qstep_in : i64
      %qabs64 = arith.select %is_ll, %neg_q, %qstep_in : i64
      %qr = arith.trunci %qabs64 : i64 to i32
      %qs = arith.maxsi %qr, %c1_i32 : i32
      %qs64 = arith.extsi %qs : i32 to i64
      %b_ll = arith.divsi %qs, %c2_i32 : i32
      %bm = arith.muli %qs, %c3_i32 : i32
      %b_det = arith.divsi %bm, %c10_i32 : i32
      %bias = arith.select %is_ll, %b_ll, %b_det : i32

      %rn0 = arith.addi %c1048576_i64, %qs64 : i64
      %rn1 = arith.subi %rn0, %c1_i64 : i64
      %recip64 = arith.divsi %rn1, %qs64 : i64

      %a32 = arith.trunci %alpha_q4 : i64 to i32
      %va  = vector.broadcast %a32 : i32 to vector<8xi32>
      %vb  = vector.broadcast %bias : i32 to vector<8xi32>
      %vr  = vector.broadcast %recip64 : i64 to vector<8xi64>
      %vz  = arith.constant dense<0> : vector<8xi32>
      %v4  = arith.constant dense<4> : vector<8xi32>
      %v8  = arith.constant dense<8> : vector<8xi32>
      %vsh = arith.constant dense<20> : vector<8xi64>

      %c18_i64 = arith.constant 18 : i64
      %fast_u32 = arith.cmpi sge, %qs64, %c18_i64 : i64
      %rec32 = arith.trunci %recip64 : i64 to i32
      %vr32 = vector.broadcast %rec32 : i32 to vector<8xi32>
      %vsh32 = arith.constant dense<20> : vector<8xi32>

      %sum_rq, %sum_qq = scf.for %dy = %c0 to %hi step %c1
          iter_args(%arq_y = %c0_i64, %aqq_y = %c0_i64) -> (i64, i64) {
        %y = arith.addi %yi0, %dy : index
        %zrow = arith.muli %y, %st : index
        %qrow = arith.muli %dy, %wi : index

        %vrq, %vqq = scf.if %fast_u32 -> (vector<8xi64>, vector<8xi64>) {
          %vrqf, %vqqf = scf.for %dx = %c0 to %w8 step %c8
              iter_args(%avrq = %vz64, %avqq = %vz64) -> (vector<8xi64>, vector<8xi64>) {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %qi = arith.addi %qrow, %dx : index
            %cv16 = vector.load %z_cur[%zi] : memref<1073741824xi16>, vector<8xi16>
            %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
            %cv = arith.extsi %cv16 : vector<8xi16> to vector<8xi32>
            %rv = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
            %pm = arith.muli %rv, %va : vector<8xi32>
            %pr = arith.addi %pm, %v8 : vector<8xi32>
            %pred = arith.shrsi %pr, %v4 : vector<8xi32>
            %zv = arith.subi %cv, %pred : vector<8xi32>

            %is_n = arith.cmpi slt, %zv, %vz : vector<8xi32>
            %az = math.absi %zv : vector<8xi32>
            %num = arith.addi %az, %vb : vector<8xi32>
            %prd32 = arith.muli %num, %vr32 : vector<8xi32>
            %aq = arith.shrui %prd32, %vsh32 : vector<8xi32>
            %naq = arith.subi %vz, %aq : vector<8xi32>
            %qv = arith.select %is_n, %naq, %aq : vector<8xi1>, vector<8xi32>
            %q16 = arith.trunci %qv : vector<8xi32> to vector<8xi16>
            vector.store %q16, %q_out[%qi] : memref<1073741824xi16>, vector<8xi16>

            %prq32 = arith.muli %zv, %qv : vector<8xi32>
            %pqq32 = arith.muli %qv, %qv : vector<8xi32>
            %prq = arith.extsi %prq32 : vector<8xi32> to vector<8xi64>
            %pqq = arith.extsi %pqq32 : vector<8xi32> to vector<8xi64>
            %nrq = arith.addi %avrq, %prq : vector<8xi64>
            %nqq = arith.addi %avqq, %pqq : vector<8xi64>
            scf.yield %nrq, %nqq : vector<8xi64>, vector<8xi64>
          }
          scf.yield %vrqf, %vqqf : vector<8xi64>, vector<8xi64>
        } else {
          %vrqs, %vqqs = scf.for %dx = %c0 to %w8 step %c8
              iter_args(%avrq = %vz64, %avqq = %vz64) -> (vector<8xi64>, vector<8xi64>) {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %qi = arith.addi %qrow, %dx : index
            %cv16 = vector.load %z_cur[%zi] : memref<1073741824xi16>, vector<8xi16>
            %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
            %cv = arith.extsi %cv16 : vector<8xi16> to vector<8xi32>
            %rv = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
            %pm = arith.muli %rv, %va : vector<8xi32>
            %pr = arith.addi %pm, %v8 : vector<8xi32>
            %pred = arith.shrsi %pr, %v4 : vector<8xi32>
            %zv = arith.subi %cv, %pred : vector<8xi32>

            %is_n = arith.cmpi slt, %zv, %vz : vector<8xi32>
            %az = math.absi %zv : vector<8xi32>
            %num = arith.addi %az, %vb : vector<8xi32>
            %num64 = arith.extsi %num : vector<8xi32> to vector<8xi64>
            %prd = arith.muli %num64, %vr : vector<8xi64>
            %aq64 = arith.shrsi %prd, %vsh : vector<8xi64>
            %aq = arith.trunci %aq64 : vector<8xi64> to vector<8xi32>
            %naq = arith.subi %vz, %aq : vector<8xi32>
            %qv = arith.select %is_n, %naq, %aq : vector<8xi1>, vector<8xi32>
            %q16 = arith.trunci %qv : vector<8xi32> to vector<8xi16>
            vector.store %q16, %q_out[%qi] : memref<1073741824xi16>, vector<8xi16>

            %zv64 = arith.extsi %zv : vector<8xi32> to vector<8xi64>
            %qv64 = arith.extsi %qv : vector<8xi32> to vector<8xi64>
            %prq = arith.muli %zv64, %qv64 : vector<8xi64>
            %pqq = arith.muli %qv64, %qv64 : vector<8xi64>
            %nrq = arith.addi %avrq, %prq : vector<8xi64>
            %nqq = arith.addi %avqq, %pqq : vector<8xi64>
            scf.yield %nrq, %nqq : vector<8xi64>, vector<8xi64>
          }
          scf.yield %vrqs, %vqqs : vector<8xi64>, vector<8xi64>
        }
        %rrq = vector.reduction <add>, %vrq : vector<8xi64> into i64
        %rqq = vector.reduction <add>, %vqq : vector<8xi64> into i64
        %arq1 = arith.addi %arq_y, %rrq : i64
        %aqq1 = arith.addi %aqq_y, %rqq : i64

        %arq2, %aqq2 = scf.for %dx = %w8 to %wi step %c1
            iter_args(%srq = %arq1, %sqq = %aqq1) -> (i64, i64) {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          %qi = arith.addi %qrow, %dx : index
          %cs16 = memref.load %z_cur[%zi] : memref<1073741824xi16>
          %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
          %cs = arith.extsi %cs16 : i16 to i32
          %rs = arith.extsi %rs16 : i16 to i32
          %pm = arith.muli %rs, %a32 : i32
          %pr = arith.addi %pm, %c8_i32 : i32
          %pred = arith.shrsi %pr, %c4_i32 : i32
          %zv = arith.subi %cs, %pred : i32

          %is_n = arith.cmpi slt, %zv, %c0_i32 : i32
          %az = math.absi %zv : i32
          %num = arith.addi %az, %bias : i32
          %num64 = arith.extsi %num : i32 to i64
          %prd = arith.muli %num64, %recip64 : i64
          %aq64 = arith.shrsi %prd, %c20_i64 : i64
          %aq = arith.trunci %aq64 : i64 to i32
          %naq = arith.subi %c0_i32, %aq : i32
          %qv = arith.select %is_n, %naq, %aq : i32
          %q16 = arith.trunci %qv : i32 to i16
          memref.store %q16, %q_out[%qi] : memref<1073741824xi16>

          %zv64 = arith.extsi %zv : i32 to i64
          %qv64 = arith.extsi %qv : i32 to i64
          %prq = arith.muli %zv64, %qv64 : i64
          %pqq = arith.muli %qv64, %qv64 : i64
          %nrq = arith.addi %srq, %prq : i64
          %nqq = arith.addi %sqq, %pqq : i64
          scf.yield %nrq, %nqq : i64, i64
        }
        scf.yield %arq2, %aqq2 : i64, i64
      }

      %is_act = arith.cmpi sgt, %sum_qq, %c0_i64 : i64
      %gain_q7 = scf.if %is_act -> (i64) {
        %small_q = arith.cmpi sle, %qs64, %c2_i64 : i64
        %use_unity = arith.ori %is_ll, %small_q : i1
        %g_q7 = scf.if %use_unity -> (i64) {
          scf.yield %c128_i64 : i64
        } else {
          %den = arith.muli %sum_qq, %qs64 : i64
          %half = arith.shrsi %den, %c1_i64 : i64
          %num0 = arith.shli %sum_rq, %c7_i64 : i64
          %num1 = arith.addi %num0, %half : i64
          %g_raw = arith.divsi %num1, %den : i64
          %g1 = arith.maxsi %g_raw, %c80_i64 : i64
          %g2 = arith.minsi %g1, %c191_i64 : i64
          scf.yield %g2 : i64
        }
        %dq_num0 = arith.muli %qs64, %g_q7 : i64
        %dq_num1 = arith.addi %dq_num0, %c64_i64 : i64
        %dq_raw  = arith.shrsi %dq_num1, %c7_i64 : i64
        %dq_step = arith.maxsi %dq_raw, %c1_i64 : i64
        func.call @aaa_ff_latent_dequant_fuse_subband(%q_out, %z_ref, %z_cur, %stride, %x0, %y0, %bw, %bh, %dq_step, %alpha_q4, %c1_i64)
            : (memref<1073741824xi16>, memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
        scf.yield %g_q7 : i64
      } else {
        func.call @aaa_ff_latent_dequant_fuse_subband(%q_out, %z_ref, %z_cur, %stride, %x0, %y0, %bw, %bh, %c1_i64, %alpha_q4, %c0_i64)
            : (memref<1073741824xi16>, memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
        scf.yield %c0_i64 : i64
      }

      %a_sh = arith.shli %alpha_q4, %c8_i64 : i64
      %packed = arith.ori %a_sh, %gain_q7 : i64
      scf.yield %packed : i64
    }
    return %ret : i64
  }

  // ---------------------------------------------------------------------------
  // 15. Cross-Scale Spatial-Temporal Neural Latent Motion-Disocclusion Gate (DEQUANT+FUSE)
  //     ZERO 3x3 CNNs, ZERO blocks, ZERO extra bitstream fields!
  //     Uses already-reconstructed coarse ancestor change:
  //       is_mov = (z_out[LL_anc] != z_ref[LL_anc]) || (z_out[parent] != z_ref[parent])
  //     - Static pixels  (!is_mov): pred = z_ref (100% crisp, ZERO background decay!)
  //     - Moving pixels  (is_mov):  pred = (gamma_q4 * z_ref + 8) >> 4 (erases stale ghosts!)
  //     ll_shift: -1 = no parent (LL), 0 = Lmax (parent IS LL), >=1 = (num_lvls - 1 - lvl)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_latent_cross_dequant_fuse(
      %q_in: memref<1073741824xi16>,
      %z_ref: memref<1073741824xi16>,
      %z_out: memref<1073741824xi16>,
      %stride: i64, %x0: i64, %y0: i64, %bw: i64, %bh: i64,
      %px0: i64, %py0: i64, %ll_shift: i64,
      %dq_step: i64, %gamma_q4: i64, %is_active: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c16_i64 = arith.constant 16 : i64
    %c17_i64 = arith.constant 17 : i64
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %cmin_i32 = arith.constant -32768 : i32
    %cmax_i32 = arith.constant 32767 : i32

    %no_par = arith.cmpi slt, %ll_shift, %c0_i64 : i64
    %g_is_16 = arith.cmpi eq, %gamma_q4, %c16_i64 : i64
    %is_glb = arith.cmpi sge, %gamma_q4, %c17_i64 : i64
    %use_b0 = arith.ori %no_par, %g_is_16 : i1
    %use_base = arith.ori %use_b0, %is_glb : i1
    scf.if %use_base {
      %g_sub = arith.subi %gamma_q4, %c17_i64 : i64
      %a_eff = arith.select %is_glb, %g_sub, %gamma_q4 : i64
      func.call @aaa_ff_latent_dequant_fuse_subband(%q_in, %z_ref, %z_out, %stride, %x0, %y0, %bw, %bh, %dq_step, %a_eff, %is_active)
          : (memref<1073741824xi16>, memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    } else {
      %st   = arith.index_cast %stride : i64 to index
      %xi0  = arith.index_cast %x0 : i64 to index
      %yi0  = arith.index_cast %y0 : i64 to index
      %wi   = arith.index_cast %bw : i64 to index
      %hi   = arith.index_cast %bh : i64 to index
      %pxi0 = arith.index_cast %px0 : i64 to index
      %pyi0 = arith.index_cast %py0 : i64 to index
      %lsh  = arith.index_cast %ll_shift : i64 to index
      %n8   = arith.divui %wi, %c8 : index
      %w8   = arith.muli %n8, %c8 : index
      %c3_i64 = arith.constant 3 : i64
      %is_sh3p = arith.cmpi sge, %ll_shift, %c3_i64 : i64
      %is_sh0 = arith.cmpi eq, %ll_shift, %c0_i64 : i64
      %is_sh1 = arith.cmpi eq, %ll_shift, %c1_i64 : i64
      %is_sh2 = arith.cmpi eq, %ll_shift, %c2_i64 : i64
      %act = arith.cmpi ne, %is_active, %c0_i64 : i64

      %dq32_r = arith.trunci %dq_step : i64 to i32
      %dq32   = arith.maxsi %dq32_r, %c1_i32 : i32
      %g32    = arith.trunci %gamma_q4 : i64 to i32
      %vdq    = vector.broadcast %dq32 : i32 to vector<8xi32>
      %vg     = vector.broadcast %g32 : i32 to vector<8xi32>
      %v8     = arith.constant dense<8> : vector<8xi32>
      %v4     = arith.constant dense<4> : vector<8xi32>
      %vmin   = arith.constant dense<-32768> : vector<8xi32>
      %vmax   = arith.constant dense<32767> : vector<8xi32>
      %c0_v   = arith.constant dense<0> : vector<8xi32>
      %vtrue  = arith.constant dense<true> : vector<8xi1>

      scf.if %is_sh3p {
        // Fast hoisted path for L0/L1/L2 (ll_shift >= 3): 98.5% of all 4K pixels!
        scf.for %dy = %c0 to %hi step %c1 {
          %y = arith.addi %yi0, %dy : index
          %zrow = arith.muli %y, %st : index
          %qrow = arith.muli %dy, %wi : index
          %dy_h = arith.shrui %dy, %c1 : index
          %py   = arith.addi %pyi0, %dy_h : index
          %prow = arith.muli %py, %st : index
          %ly   = arith.shrui %dy, %lsh : index
          %lrow = arith.muli %ly, %st : index

          scf.for %dx = %c0 to %w8 step %c8 {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %qi = arith.addi %qrow, %dx : index
            %lx = arith.shrui %dx, %lsh : index
            %li = arith.addi %lrow, %lx : index
            %lc1 = memref.load %z_out[%li] : memref<1073741824xi16>
            %lr1 = memref.load %z_ref[%li] : memref<1073741824xi16>
            %ll_mov = arith.cmpi ne, %lc1, %lr1 : i16

            %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
            %rv = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
            %pred = scf.if %ll_mov -> (vector<8xi32>) {
              %pm = arith.muli %rv, %vg : vector<8xi32>
              %pr = arith.addi %pm, %v8 : vector<8xi32>
              %pred_m = arith.shrsi %pr, %v4 : vector<8xi32>
              scf.yield %pred_m : vector<8xi32>
            } else {
              %dx_h = arith.shrui %dx, %c1 : index
              %px = arith.addi %pxi0, %dx_h : index
              %pi = arith.addi %prow, %px : index
              %pc4 = vector.load %z_out[%pi] : memref<1073741824xi16>, vector<4xi16>
              %pr4 = vector.load %z_ref[%pi] : memref<1073741824xi16>, vector<4xi16>
              %pne4 = arith.cmpi ne, %pc4, %pr4 : vector<4xi16>
              %pne8 = vector.shuffle %pne4, %pne4 [0, 0, 1, 1, 2, 2, 3, 3] : vector<4xi1>, vector<4xi1>
              %pm = arith.muli %rv, %vg : vector<8xi32>
              %pr = arith.addi %pm, %v8 : vector<8xi32>
              %pred_m = arith.shrsi %pr, %v4 : vector<8xi32>
              %psel = arith.select %pne8, %pred_m, %rv : vector<8xi1>, vector<8xi32>
              scf.yield %psel : vector<8xi32>
            }

            %res = scf.if %act -> (vector<8xi32>) {
              %qv16 = vector.load %q_in[%qi] : memref<1073741824xi16>, vector<8xi16>
              %qv = arith.extsi %qv16 : vector<8xi16> to vector<8xi32>
              %r = arith.muli %qv, %vdq : vector<8xi32>
              scf.yield %r : vector<8xi32>
            } else {
              scf.yield %c0_v : vector<8xi32>
            }
            %sum = arith.addi %pred, %res : vector<8xi32>
            %c1v = arith.maxsi %sum, %vmin : vector<8xi32>
            %c2v = arith.minsi %c1v, %vmax : vector<8xi32>
            %out16 = arith.trunci %c2v : vector<8xi32> to vector<8xi16>
            vector.store %out16, %z_out[%zi] : memref<1073741824xi16>, vector<8xi16>
          }

          scf.for %dx = %w8 to %wi step %c1 {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %qi = arith.addi %qrow, %dx : index
            %lx = arith.shrui %dx, %lsh : index
            %li = arith.addi %lrow, %lx : index
            %lc = memref.load %z_out[%li] : memref<1073741824xi16>
            %lr = memref.load %z_ref[%li] : memref<1073741824xi16>
            %l_mov = arith.cmpi ne, %lc, %lr : i16
            %dx_h = arith.shrui %dx, %c1 : index
            %px = arith.addi %pxi0, %dx_h : index
            %pi = arith.addi %prow, %px : index
            %pc = memref.load %z_out[%pi] : memref<1073741824xi16>
            %pr = memref.load %z_ref[%pi] : memref<1073741824xi16>
            %p_mov = arith.cmpi ne, %pc, %pr : i16
            %is_mov = arith.ori %l_mov, %p_mov : i1
            %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
            %rs = arith.extsi %rs16 : i16 to i32
            %pm = arith.muli %rs, %g32 : i32
            %p_r = arith.addi %pm, %c8_i32 : i32
            %pred_m = arith.shrsi %p_r, %c4_i32 : i32
            %pred = arith.select %is_mov, %pred_m, %rs : i32
            %res = scf.if %act -> (i32) {
              %qs16 = memref.load %q_in[%qi] : memref<1073741824xi16>
              %qs = arith.extsi %qs16 : i16 to i32
              %r = arith.muli %qs, %dq32 : i32
              scf.yield %r : i32
            } else {
              %z32 = arith.constant 0 : i32
              scf.yield %z32 : i32
            }
            %sum = arith.addi %pred, %res : i32
            %c1s = arith.maxsi %sum, %cmin_i32 : i32
            %c2s = arith.minsi %c1s, %cmax_i32 : i32
            %out16 = arith.trunci %c2s : i32 to i16
            memref.store %out16, %z_out[%zi] : memref<1073741824xi16>
          }
        }
      } else {
        scf.for %dy = %c0 to %hi step %c1 {
          %y = arith.addi %yi0, %dy : index
          %zrow = arith.muli %y, %st : index
          %qrow = arith.muli %dy, %wi : index
          %dy_h = arith.shrui %dy, %c1 : index
          %py   = arith.addi %pyi0, %dy_h : index
          %prow = arith.muli %py, %st : index
          %ly   = arith.shrui %dy, %lsh : index
          %lrow = arith.muli %ly, %st : index

          scf.for %dx = %c0 to %w8 step %c8 {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %qi = arith.addi %qrow, %dx : index

            %is_mov = scf.if %is_sh0 -> (vector<8xi1>) {
              %li = arith.addi %lrow, %dx : index
              %lc = vector.load %z_out[%li] : memref<1073741824xi16>, vector<8xi16>
              %lr = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<8xi16>
              %ne = arith.cmpi ne, %lc, %lr : vector<8xi16>
              scf.yield %ne : vector<8xi1>
            } else {
              %dx_h = arith.shrui %dx, %c1 : index
              %px = arith.addi %pxi0, %dx_h : index
              %pi = arith.addi %prow, %px : index
              %pc4 = vector.load %z_out[%pi] : memref<1073741824xi16>, vector<4xi16>
              %pr4 = vector.load %z_ref[%pi] : memref<1073741824xi16>, vector<4xi16>
              %pne4 = arith.cmpi ne, %pc4, %pr4 : vector<4xi16>
              %pne8 = vector.shuffle %pne4, %pne4 [0, 0, 1, 1, 2, 2, 3, 3] : vector<4xi1>, vector<4xi1>
              %lne8 = scf.if %is_sh1 -> (vector<8xi1>) {
                %li = arith.addi %lrow, %dx_h : index
                %lc4 = vector.load %z_out[%li] : memref<1073741824xi16>, vector<4xi16>
                %lr4 = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<4xi16>
                %ne4 = arith.cmpi ne, %lc4, %lr4 : vector<4xi16>
                %ne8 = vector.shuffle %ne4, %ne4 [0, 0, 1, 1, 2, 2, 3, 3] : vector<4xi1>, vector<4xi1>
                scf.yield %ne8 : vector<8xi1>
              } else {
                %dx_q = arith.shrui %dx, %c2 : index
                %li = arith.addi %lrow, %dx_q : index
                %lc2 = vector.load %z_out[%li] : memref<1073741824xi16>, vector<2xi16>
                %lr2 = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<2xi16>
                %ne2 = arith.cmpi ne, %lc2, %lr2 : vector<2xi16>
                %ne8 = vector.shuffle %ne2, %ne2 [0, 0, 0, 0, 1, 1, 1, 1] : vector<2xi1>, vector<2xi1>
                scf.yield %ne8 : vector<8xi1>
              }
              %comb = arith.ori %pne8, %lne8 : vector<8xi1>
              scf.yield %comb : vector<8xi1>
            }

            %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
            %rv = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
            %pm = arith.muli %rv, %vg : vector<8xi32>
            %pr = arith.addi %pm, %v8 : vector<8xi32>
            %pred_m = arith.shrsi %pr, %v4 : vector<8xi32>
            %pred = arith.select %is_mov, %pred_m, %rv : vector<8xi1>, vector<8xi32>

            %res = scf.if %act -> (vector<8xi32>) {
              %qv16 = vector.load %q_in[%qi] : memref<1073741824xi16>, vector<8xi16>
              %qv = arith.extsi %qv16 : vector<8xi16> to vector<8xi32>
              %r = arith.muli %qv, %vdq : vector<8xi32>
              scf.yield %r : vector<8xi32>
            } else {
              scf.yield %c0_v : vector<8xi32>
            }
            %sum = arith.addi %pred, %res : vector<8xi32>
            %c1v = arith.maxsi %sum, %vmin : vector<8xi32>
            %c2v = arith.minsi %c1v, %vmax : vector<8xi32>
            %out16 = arith.trunci %c2v : vector<8xi32> to vector<8xi16>
            vector.store %out16, %z_out[%zi] : memref<1073741824xi16>, vector<8xi16>
          }

          scf.for %dx = %w8 to %wi step %c1 {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %qi = arith.addi %qrow, %dx : index
            %lx = arith.shrui %dx, %lsh : index
            %li = arith.addi %lrow, %lx : index
            %lc = memref.load %z_out[%li] : memref<1073741824xi16>
            %lr = memref.load %z_ref[%li] : memref<1073741824xi16>
            %l_mov = arith.cmpi ne, %lc, %lr : i16
            %is_mov = scf.if %is_sh0 -> (i1) {
              scf.yield %l_mov : i1
            } else {
              %dx_h = arith.shrui %dx, %c1 : index
              %px = arith.addi %pxi0, %dx_h : index
              %pi = arith.addi %prow, %px : index
              %pc = memref.load %z_out[%pi] : memref<1073741824xi16>
              %pr = memref.load %z_ref[%pi] : memref<1073741824xi16>
              %p_mov = arith.cmpi ne, %pc, %pr : i16
              %or_m = arith.ori %l_mov, %p_mov : i1
              scf.yield %or_m : i1
            }

            %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
            %rs = arith.extsi %rs16 : i16 to i32
            %pm = arith.muli %rs, %g32 : i32
            %p_r = arith.addi %pm, %c8_i32 : i32
            %pred_m = arith.shrsi %p_r, %c4_i32 : i32
            %pred = arith.select %is_mov, %pred_m, %rs : i32
            %res = scf.if %act -> (i32) {
              %qs16 = memref.load %q_in[%qi] : memref<1073741824xi16>
              %qs = arith.extsi %qs16 : i16 to i32
              %r = arith.muli %qs, %dq32 : i32
              scf.yield %r : i32
            } else {
              %z32 = arith.constant 0 : i32
              scf.yield %z32 : i32
            }
            %sum = arith.addi %pred, %res : i32
            %c1s = arith.maxsi %sum, %cmin_i32 : i32
            %c2s = arith.minsi %c1s, %cmax_i32 : i32
            %out16 = arith.trunci %c2s : i32 to i16
            memref.store %out16, %z_out[%zi] : memref<1073741824xi16>
          }
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 16. Cross-Scale Spatial-Temporal Neural Latent Gate + Quant + MMSE Gain (ENCODE)
  //     Computes closed-form Wiener gamma_q4 ONLY over moving pixels (LL_anc or parent changed).
  //     Static pixels keep 100% untouched Z_ref -> ZERO background decay!
  //     Moving pixels get optimal gamma_q4 (0..16) -> instant zero-bit ghost erasure!
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_latent_cross_gate_quant(
      %z_cur: memref<1073741824xi16>,
      %z_ref: memref<1073741824xi16>,
      %q_out: memref<1073741824xi16>,
      %stride: i64, %x0: i64, %y0: i64, %bw: i64, %bh: i64,
      %px0: i64, %py0: i64, %ll_shift: i64,
      %qstep_in: i64, %is_intra: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c10_i32 = arith.constant 10 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c4_i64 = arith.constant 4 : i64
    %c7_i64 = arith.constant 7 : i64
    %c8_i64 = arith.constant 8 : i64
    %c16_i64 = arith.constant 16 : i64
    %c18_i64 = arith.constant 18 : i64
    %c20_i64 = arith.constant 20 : i64
    %c64_i64 = arith.constant 64 : i64
    %c78_i64 = arith.constant 78 : i64
    %c80_i64 = arith.constant 80 : i64
    %c100_i64 = arith.constant 100 : i64
    %c128_i64 = arith.constant 128 : i64
    %c191_i64 = arith.constant 191 : i64
    %c1048576_i64 = arith.constant 1048576 : i64

    %intra_b = arith.cmpi ne, %is_intra, %c0_i64 : i64
    %no_par  = arith.cmpi slt, %ll_shift, %c0_i64 : i64
    %use_base = arith.ori %intra_b, %no_par : i1
    %ret = scf.if %use_base -> (i64) {
      %pk = func.call @aaa_ff_latent_gate_quant_subband(%z_cur, %z_ref, %q_out, %stride, %x0, %y0, %bw, %bh, %qstep_in, %is_intra)
          : (memref<1073741824xi16>, memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64) -> i64
      scf.yield %pk : i64
    } else {
      %st   = arith.index_cast %stride : i64 to index
      %xi0  = arith.index_cast %x0 : i64 to index
      %yi0  = arith.index_cast %y0 : i64 to index
      %wi   = arith.index_cast %bw : i64 to index
      %hi   = arith.index_cast %bh : i64 to index
      %pxi0 = arith.index_cast %px0 : i64 to index
      %pyi0 = arith.index_cast %py0 : i64 to index
      %lsh  = arith.index_cast %ll_shift : i64 to index
      %n8   = arith.divui %wi, %c8 : index
      %w8   = arith.muli %n8, %c8 : index
      %is_sh0 = arith.cmpi eq, %ll_shift, %c0_i64 : i64
      %is_sh1 = arith.cmpi eq, %ll_shift, %c1_i64 : i64
      %is_sh2 = arith.cmpi eq, %ll_shift, %c2_i64 : i64
      %vz32 = arith.constant dense<0> : vector<8xi32>
      %vz64 = arith.constant dense<0> : vector<8xi64>

      %c3_i64 = arith.constant 3 : i64
      %is_sh3p = arith.cmpi sge, %ll_shift, %c3_i64 : i64
      %c4_idx = arith.constant 4 : index
      %c128_idx = arith.constant 128 : index
      %c512_idx = arith.constant 512 : index
      %big_h = arith.cmpi uge, %hi, %c128_idx : index
      %huge_h = arith.cmpi uge, %hi, %c512_idx : index
      %dy_s0 = arith.select %big_h, %c2, %c1 : index
      %dy_step = arith.select %huge_h, %c8, %dy_s0 : index

      // Pass 1: Accumulate BOTH moving-pixel (m_*) AND total-subband (t_*) Wiener stats in ONE pass!
      %m_cc, %m_cr, %m_rr, %t_cc, %t_cr, %t_rr = scf.if %is_sh3p -> (i64, i64, i64, i64, i64, i64) {
        %rmc, %rmr, %rmq, %rtc, %rtr, %rtq = scf.for %dy = %c0 to %hi step %dy_step
            iter_args(%amc = %c0_i64, %amr = %c0_i64, %amq = %c0_i64,
                      %atc = %c0_i64, %atr = %c0_i64, %atq = %c0_i64) -> (i64, i64, i64, i64, i64, i64) {
          %y = arith.addi %yi0, %dy : index
          %zrow = arith.muli %y, %st : index
          %dy_h = arith.shrui %dy, %c1 : index
          %py   = arith.addi %pyi0, %dy_h : index
          %prow = arith.muli %py, %st : index
          %ly   = arith.shrui %dy, %lsh : index
          %lrow = arith.muli %ly, %st : index

          %vmc, %vmr, %vmq, %vtc, %vtr, %vtq = scf.for %dx = %c0 to %w8 step %c8
              iter_args(%b_mc = %vz64, %b_mr = %vz64, %b_mq = %vz64,
                        %b_tc = %vz64, %b_tr = %vz64, %b_tq = %vz64)
              -> (vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>) {
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %cv16 = vector.load %z_cur[%zi] : memref<1073741824xi16>, vector<8xi16>
            %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
            %cv32 = arith.extsi %cv16 : vector<8xi16> to vector<8xi32>
            %rv32 = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
            %pcc32 = arith.muli %cv32, %cv32 : vector<8xi32>
            %pcr32 = arith.muli %cv32, %rv32 : vector<8xi32>
            %prr32 = arith.muli %rv32, %rv32 : vector<8xi32>
            %pcc = arith.extsi %pcc32 : vector<8xi32> to vector<8xi64>
            %pcr = arith.extsi %pcr32 : vector<8xi32> to vector<8xi64>
            %prr = arith.extsi %prr32 : vector<8xi32> to vector<8xi64>
            %ntc = arith.addi %b_tc, %pcc : vector<8xi64>
            %ntr = arith.addi %b_tr, %pcr : vector<8xi64>
            %ntq = arith.addi %b_tq, %prr : vector<8xi64>

            %lx = arith.shrui %dx, %lsh : index
            %li = arith.addi %lrow, %lx : index
            %lc1 = memref.load %z_cur[%li] : memref<1073741824xi16>
            %lr1 = memref.load %z_ref[%li] : memref<1073741824xi16>
            %ll_mov = arith.cmpi ne, %lc1, %lr1 : i16

            %nmc, %nmr, %nmq = scf.if %ll_mov -> (vector<8xi64>, vector<8xi64>, vector<8xi64>) {
              %mc1 = arith.addi %b_mc, %pcc : vector<8xi64>
              %mr1 = arith.addi %b_mr, %pcr : vector<8xi64>
              %mq1 = arith.addi %b_mq, %prr : vector<8xi64>
              scf.yield %mc1, %mr1, %mq1 : vector<8xi64>, vector<8xi64>, vector<8xi64>
            } else {
              %dx_h = arith.shrui %dx, %c1 : index
              %px = arith.addi %pxi0, %dx_h : index
              %pi = arith.addi %prow, %px : index
              %pc4 = vector.load %z_cur[%pi] : memref<1073741824xi16>, vector<4xi16>
              %pr4 = vector.load %z_ref[%pi] : memref<1073741824xi16>, vector<4xi16>
              %pne4 = arith.cmpi ne, %pc4, %pr4 : vector<4xi16>
              %pne8 = vector.shuffle %pne4, %pne4 [0, 0, 1, 1, 2, 2, 3, 3] : vector<4xi1>, vector<4xi1>
              %mcc = arith.select %pne8, %pcc, %vz64 : vector<8xi1>, vector<8xi64>
              %mcr = arith.select %pne8, %pcr, %vz64 : vector<8xi1>, vector<8xi64>
              %mrr = arith.select %pne8, %prr, %vz64 : vector<8xi1>, vector<8xi64>
              %mc2 = arith.addi %b_mc, %mcc : vector<8xi64>
              %mr2 = arith.addi %b_mr, %mcr : vector<8xi64>
              %mq2 = arith.addi %b_mq, %mrr : vector<8xi64>
              scf.yield %mc2, %mr2, %mq2 : vector<8xi64>, vector<8xi64>, vector<8xi64>
            }
            scf.yield %nmc, %nmr, %nmq, %ntc, %ntr, %ntq : vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>
          }
          %rmc0 = vector.reduction <add>, %vmc : vector<8xi64> into i64
          %rmr0 = vector.reduction <add>, %vmr : vector<8xi64> into i64
          %rmq0 = vector.reduction <add>, %vmq : vector<8xi64> into i64
          %rtc0 = vector.reduction <add>, %vtc : vector<8xi64> into i64
          %rtr0 = vector.reduction <add>, %vtr : vector<8xi64> into i64
          %rtq0 = vector.reduction <add>, %vtq : vector<8xi64> into i64
          %amc1 = arith.addi %amc, %rmc0 : i64
          %amr1 = arith.addi %amr, %rmr0 : i64
          %amq1 = arith.addi %amq, %rmq0 : i64
          %atc1 = arith.addi %atc, %rtc0 : i64
          %atr1 = arith.addi %atr, %rtr0 : i64
          %atq1 = arith.addi %atq, %rtq0 : i64
          scf.yield %amc1, %amr1, %amq1, %atc1, %atr1, %atq1 : i64, i64, i64, i64, i64, i64
        }
        scf.yield %rmc, %rmr, %rmq, %rtc, %rtr, %rtq : i64, i64, i64, i64, i64, i64
      } else {
        %rmc, %rmr, %rmq, %rtc, %rtr, %rtq = scf.for %dy = %c0 to %hi step %dy_step
            iter_args(%amc = %c0_i64, %amr = %c0_i64, %amq = %c0_i64,
                      %atc = %c0_i64, %atr = %c0_i64, %atq = %c0_i64) -> (i64, i64, i64, i64, i64, i64) {
          %y = arith.addi %yi0, %dy : index
          %zrow = arith.muli %y, %st : index
          %dy_h = arith.shrui %dy, %c1 : index
          %py   = arith.addi %pyi0, %dy_h : index
          %prow = arith.muli %py, %st : index
          %ly   = arith.shrui %dy, %lsh : index
          %lrow = arith.muli %ly, %st : index

          %vmc, %vmr, %vmq, %vtc, %vtr, %vtq = scf.for %dx = %c0 to %w8 step %c8
              iter_args(%b_mc = %vz64, %b_mr = %vz64, %b_mq = %vz64,
                        %b_tc = %vz64, %b_tr = %vz64, %b_tq = %vz64)
              -> (vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>) {
            %is_mov = scf.if %is_sh0 -> (vector<8xi1>) {
              %li = arith.addi %lrow, %dx : index
              %lc = vector.load %z_cur[%li] : memref<1073741824xi16>, vector<8xi16>
              %lr = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<8xi16>
              %ne = arith.cmpi ne, %lc, %lr : vector<8xi16>
              scf.yield %ne : vector<8xi1>
            } else {
              %dx_h = arith.shrui %dx, %c1 : index
              %px = arith.addi %pxi0, %dx_h : index
              %pi = arith.addi %prow, %px : index
              %pc4 = vector.load %z_cur[%pi] : memref<1073741824xi16>, vector<4xi16>
              %pr4 = vector.load %z_ref[%pi] : memref<1073741824xi16>, vector<4xi16>
              %pne4 = arith.cmpi ne, %pc4, %pr4 : vector<4xi16>
              %pne8 = vector.shuffle %pne4, %pne4 [0, 0, 1, 1, 2, 2, 3, 3] : vector<4xi1>, vector<4xi1>
              %lne8 = scf.if %is_sh1 -> (vector<8xi1>) {
                %li = arith.addi %lrow, %dx_h : index
                %lc4 = vector.load %z_cur[%li] : memref<1073741824xi16>, vector<4xi16>
                %lr4 = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<4xi16>
                %ne4 = arith.cmpi ne, %lc4, %lr4 : vector<4xi16>
                %ne8 = vector.shuffle %ne4, %ne4 [0, 0, 1, 1, 2, 2, 3, 3] : vector<4xi1>, vector<4xi1>
                scf.yield %ne8 : vector<8xi1>
              } else {
                %dx_q = arith.shrui %dx, %c2 : index
                %li = arith.addi %lrow, %dx_q : index
                %lc2 = vector.load %z_cur[%li] : memref<1073741824xi16>, vector<2xi16>
                %lr2 = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<2xi16>
                %ne2 = arith.cmpi ne, %lc2, %lr2 : vector<2xi16>
                %ne8 = vector.shuffle %ne2, %ne2 [0, 0, 0, 0, 1, 1, 1, 1] : vector<2xi1>, vector<2xi1>
                scf.yield %ne8 : vector<8xi1>
              }
              %comb = arith.ori %pne8, %lne8 : vector<8xi1>
              scf.yield %comb : vector<8xi1>
            }
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %cv16 = vector.load %z_cur[%zi] : memref<1073741824xi16>, vector<8xi16>
            %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
            %cv32 = arith.extsi %cv16 : vector<8xi16> to vector<8xi32>
            %rv32 = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>
            %pcc32 = arith.muli %cv32, %cv32 : vector<8xi32>
            %pcr32 = arith.muli %cv32, %rv32 : vector<8xi32>
            %prr32 = arith.muli %rv32, %rv32 : vector<8xi32>
            %pcc = arith.extsi %pcc32 : vector<8xi32> to vector<8xi64>
            %pcr = arith.extsi %pcr32 : vector<8xi32> to vector<8xi64>
            %prr = arith.extsi %prr32 : vector<8xi32> to vector<8xi64>
            %ntc = arith.addi %b_tc, %pcc : vector<8xi64>
            %ntr = arith.addi %b_tr, %pcr : vector<8xi64>
            %ntq = arith.addi %b_tq, %prr : vector<8xi64>
            %mcc = arith.select %is_mov, %pcc, %vz64 : vector<8xi1>, vector<8xi64>
            %mcr = arith.select %is_mov, %pcr, %vz64 : vector<8xi1>, vector<8xi64>
            %mrr = arith.select %is_mov, %prr, %vz64 : vector<8xi1>, vector<8xi64>
            %nmc = arith.addi %b_mc, %mcc : vector<8xi64>
            %nmr = arith.addi %b_mr, %mcr : vector<8xi64>
            %nmq = arith.addi %b_mq, %mrr : vector<8xi64>
            scf.yield %nmc, %nmr, %nmq, %ntc, %ntr, %ntq : vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>, vector<8xi64>
          }
          %rmc0 = vector.reduction <add>, %vmc : vector<8xi64> into i64
          %rmr0 = vector.reduction <add>, %vmr : vector<8xi64> into i64
          %rmq0 = vector.reduction <add>, %vmq : vector<8xi64> into i64
          %rtc0 = vector.reduction <add>, %vtc : vector<8xi64> into i64
          %rtr0 = vector.reduction <add>, %vtr : vector<8xi64> into i64
          %rtq0 = vector.reduction <add>, %vtq : vector<8xi64> into i64
          %amc1 = arith.addi %amc, %rmc0 : i64
          %amr1 = arith.addi %amr, %rmr0 : i64
          %amq1 = arith.addi %amq, %rmq0 : i64
          %atc1 = arith.addi %atc, %rtc0 : i64
          %atr1 = arith.addi %atr, %rtr0 : i64
          %atq1 = arith.addi %atq, %rtq0 : i64

          %amc2, %amr2, %amq2, %atc2, %atr2, %atq2 = scf.for %dx = %w8 to %wi step %c1
              iter_args(%smc = %amc1, %smr = %amr1, %smq = %amq1,
                        %stc = %atc1, %str = %atr1, %stq = %atq1) -> (i64, i64, i64, i64, i64, i64) {
            %lx = arith.shrui %dx, %lsh : index
            %li = arith.addi %lrow, %lx : index
            %lc = memref.load %z_cur[%li] : memref<1073741824xi16>
            %lr = memref.load %z_ref[%li] : memref<1073741824xi16>
            %l_mov = arith.cmpi ne, %lc, %lr : i16
            %is_mov = scf.if %is_sh0 -> (i1) {
              scf.yield %l_mov : i1
            } else {
              %dx_h = arith.shrui %dx, %c1 : index
              %px = arith.addi %pxi0, %dx_h : index
              %pi = arith.addi %prow, %px : index
              %pc = memref.load %z_cur[%pi] : memref<1073741824xi16>
              %pr = memref.load %z_ref[%pi] : memref<1073741824xi16>
              %p_mov = arith.cmpi ne, %pc, %pr : i16
              %or_m = arith.ori %l_mov, %p_mov : i1
              scf.yield %or_m : i1
            }
            %zx = arith.addi %xi0, %dx : index
            %zi = arith.addi %zrow, %zx : index
            %cs16 = memref.load %z_cur[%zi] : memref<1073741824xi16>
            %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
            %cs = arith.extsi %cs16 : i16 to i64
            %rs = arith.extsi %rs16 : i16 to i64
            %pcc = arith.muli %cs, %cs : i64
            %pcr = arith.muli %cs, %rs : i64
            %prr = arith.muli %rs, %rs : i64
            %ntc = arith.addi %stc, %pcc : i64
            %ntr = arith.addi %str, %pcr : i64
            %ntq = arith.addi %stq, %prr : i64
            %mcc = arith.select %is_mov, %pcc, %c0_i64 : i64
            %mcr = arith.select %is_mov, %pcr, %c0_i64 : i64
            %mrr = arith.select %is_mov, %prr, %c0_i64 : i64
            %nmc = arith.addi %smc, %mcc : i64
            %nmr = arith.addi %smr, %mcr : i64
            %nmq = arith.addi %smq, %mrr : i64
            scf.yield %nmc, %nmr, %nmq, %ntc, %ntr, %ntq : i64, i64, i64, i64, i64, i64
          }
          scf.yield %amc2, %amr2, %amq2, %atc2, %atr2, %atq2 : i64, i64, i64, i64, i64, i64
        }
        scf.yield %rmc, %rmr, %rmq, %rtc, %rtr, %rtq : i64, i64, i64, i64, i64, i64
      }

      // 3-way exact RD MSE selection: Keep (16) vs Local Cross-Scale Gate (0..15) vs Global Wiener (17..32)!
      %c17_i64 = arith.constant 17 : i64
      %c75_i64 = arith.constant 75 : i64
      %c5_i64_a = arith.constant 5 : i64
      %c9_i64_a = arith.constant 9 : i64
      %has_tot = arith.cmpi sgt, %t_rr, %c0_i64 : i64
      %gate_code = scf.if %has_tot -> (i64) {
        // Total keep SSE (scaled by 256)
        %tcc256 = arith.shli %t_cc, %c8_i64 : i64
        %tcr512 = arith.shli %t_cr, %c9_i64_a : i64
        %trr256 = arith.shli %t_rr, %c8_i64 : i64
        %tk0 = arith.subi %tcc256, %tcr512 : i64
        %sse_keep = arith.addi %tk0, %trr256 : i64
        %sse_keep_s = arith.shrsi %sse_keep, %c8_i64 : i64

        // Candidate A: Global Wiener alpha_glb in [0..16]
        %g_pos = arith.cmpi sgt, %t_cr, %c0_i64 : i64
        %a_glb = scf.if %g_pos -> (i64) {
          %h = arith.shrsi %t_rr, %c1_i64 : i64
          %n0 = arith.shli %t_cr, %c4_i64 : i64
          %n1 = arith.addi %n0, %h : i64
          %ar = arith.divsi %n1, %t_rr : i64
          %ac = arith.minsi %ar, %c16_i64 : i64
          scf.yield %ac : i64
        } else {
          scf.yield %c0_i64 : i64
        }
        %ag2 = arith.muli %a_glb, %a_glb : i64
        %g_cr0 = arith.muli %a_glb, %t_cr : i64
        %g_cr  = arith.shli %g_cr0, %c5_i64_a : i64
        %g_rr  = arith.muli %ag2, %t_rr : i64
        %sg0   = arith.subi %tcc256, %g_cr : i64
        %sse_glb = arith.addi %sg0, %g_rr : i64
        %sse_glb_s = arith.shrsi %sse_glb, %c8_i64 : i64

        // Candidate B: Cross-Scale Local Motion Gate gamma_loc in [0..16]
        %has_mov = arith.cmpi sgt, %m_rr, %c0_i64 : i64
        %g_loc, %sse_loc_s = scf.if %has_mov -> (i64, i64) {
          %m_pos = arith.cmpi sgt, %m_cr, %c0_i64 : i64
          %gl = scf.if %m_pos -> (i64) {
            %hm = arith.shrsi %m_rr, %c1_i64 : i64
            %nm0 = arith.shli %m_cr, %c4_i64 : i64
            %nm1 = arith.addi %nm0, %hm : i64
            %amr = arith.divsi %nm1, %m_rr : i64
            %amc = arith.minsi %amr, %c16_i64 : i64
            scf.yield %amc : i64
          } else {
            scf.yield %c0_i64 : i64
          }
          // SSE_loc = SSE_keep - SSE_mov_keep + SSE_mov(gl)
          %mcc256 = arith.shli %m_cc, %c8_i64 : i64
          %mcr512 = arith.shli %m_cr, %c9_i64_a : i64
          %mrr256 = arith.shli %m_rr, %c8_i64 : i64
          %mk0 = arith.subi %mcc256, %mcr512 : i64
          %sse_mk = arith.addi %mk0, %mrr256 : i64
          %gl2 = arith.muli %gl, %gl : i64
          %ml_cr0 = arith.muli %gl, %m_cr : i64
          %ml_cr  = arith.shli %ml_cr0, %c5_i64_a : i64
          %ml_rr  = arith.muli %gl2, %m_rr : i64
          %ml0    = arith.subi %mcc256, %ml_cr : i64
          %sse_ml = arith.addi %ml0, %ml_rr : i64
          %diff_l = arith.subi %sse_keep, %sse_mk : i64
          %sse_l  = arith.addi %diff_l, %sse_ml : i64
          %sse_ls = arith.shrsi %sse_l, %c8_i64 : i64
          scf.yield %gl, %sse_ls : i64, i64
        } else {
          scf.yield %c16_i64, %sse_keep_s : i64, i64
        }

        // Compare Local vs Global vs Keep:
        // When m_rr == 0 (no coarse motion detected, e.g. slow global pan/chroma drift below LL deadzone),
        // Global Wiener competes directly against Keep at 86%; when m_rr > 0 (localized motion),
        // protect static background by requiring Global to beat Local by > 24% (76% coarse / 65% fine)!
        %c65_th = arith.constant 65 : i64
        %c76_th = arith.constant 76 : i64
        %c80_th = arith.constant 80 : i64
        %c86_th = arith.constant 86 : i64
        %no_mov_px = arith.cmpi sle, %m_rr, %c0_i64 : i64
        %coarse_q = arith.cmpi sge, %qstep_in, %c64_i64 : i64
        %gl_thr0 = arith.select %coarse_q, %c76_th, %c65_th : i64
        %gl_thr  = arith.select %no_mov_px, %c86_th, %gl_thr0 : i64
        %gl_lhs = arith.muli %sse_glb_s, %c100_i64 : i64
        %gl_rhs = arith.muli %sse_loc_s, %gl_thr : i64
        %glb_better = arith.cmpi slt, %gl_lhs, %gl_rhs : i64
        %glb_lt16 = arith.cmpi slt, %a_glb, %c16_i64 : i64
        %pick_glb = arith.andi %glb_better, %glb_lt16 : i1
        %best_sse = arith.select %pick_glb, %sse_glb_s, %sse_loc_s : i64
        %glb_code = arith.addi %a_glb, %c17_i64 : i64
        %best_code = arith.select %pick_glb, %glb_code, %g_loc : i64
        %k_thr = arith.select %no_mov_px, %c86_th, %c80_th : i64
        %lhs_k = arith.muli %best_sse, %c100_i64 : i64
        %rhs_k = arith.muli %sse_keep_s, %k_thr : i64
        %worth = arith.cmpi slt, %lhs_k, %rhs_k : i64
        %cfin = arith.select %worth, %best_code, %c16_i64 : i64
        scf.yield %cfin : i64
      } else {
        scf.yield %c16_i64 : i64
      }

      // Pass 2: Fused dual-mode predict + quantize residual + MMSE gain
      %qr = arith.trunci %qstep_in : i64 to i32
      %qs = arith.maxsi %qr, %c1_i32 : i32
      %qs64 = arith.extsi %qs : i32 to i64
      %bm = arith.muli %qs, %c3_i32 : i32
      %bias = arith.divsi %bm, %c10_i32 : i32
      %rn0 = arith.addi %c1048576_i64, %qs64 : i64
      %rn1 = arith.subi %rn0, %c1_i64 : i64
      %recip64 = arith.divsi %rn1, %qs64 : i64
      %g_is_16 = arith.cmpi eq, %gate_code, %c16_i64 : i64
      %is_glb_m = arith.cmpi sge, %gate_code, %c17_i64 : i64
      %gc_sub = arith.subi %gate_code, %c17_i64 : i64
      %gamma_val = arith.select %is_glb_m, %gc_sub, %gate_code : i64
      %g32 = arith.trunci %gamma_val : i64 to i32
      %fast_u32 = arith.cmpi sge, %qs64, %c18_i64 : i64
      %rec32 = arith.trunci %recip64 : i64 to i32

      %vg   = vector.broadcast %g32 : i32 to vector<8xi32>
      %vb   = vector.broadcast %bias : i32 to vector<8xi32>
      %vr   = vector.broadcast %recip64 : i64 to vector<8xi64>
      %vr32 = vector.broadcast %rec32 : i32 to vector<8xi32>
      %v4   = arith.constant dense<4> : vector<8xi32>
      %v8   = arith.constant dense<8> : vector<8xi32>
      %vsh  = arith.constant dense<20> : vector<8xi64>
      %vsh32 = arith.constant dense<20> : vector<8xi32>

      %sum_rq, %sum_qq = scf.for %dy = %c0 to %hi step %c1
          iter_args(%arq_y = %c0_i64, %aqq_y = %c0_i64) -> (i64, i64) {
        %y = arith.addi %yi0, %dy : index
        %zrow = arith.muli %y, %st : index
        %qrow = arith.muli %dy, %wi : index
        %dy_h = arith.shrui %dy, %c1 : index
        %py   = arith.addi %pyi0, %dy_h : index
        %prow = arith.muli %py, %st : index
        %ly   = arith.shrui %dy, %lsh : index
        %lrow = arith.muli %ly, %st : index

        %vrq, %vqq = scf.for %dx = %c0 to %w8 step %c8
            iter_args(%avrq = %vz64, %avqq = %vz64) -> (vector<8xi64>, vector<8xi64>) {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          %qi = arith.addi %qrow, %dx : index
          %cv16 = vector.load %z_cur[%zi] : memref<1073741824xi16>, vector<8xi16>
          %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<8xi16>
          %cv = arith.extsi %cv16 : vector<8xi16> to vector<8xi32>
          %rv = arith.extsi %rv16 : vector<8xi16> to vector<8xi32>

          %pred = scf.if %g_is_16 -> (vector<8xi32>) {
            scf.yield %rv : vector<8xi32>
          } else {
            %pm = arith.muli %rv, %vg : vector<8xi32>
            %pr = arith.addi %pm, %v8 : vector<8xi32>
            %pred_m = arith.shrsi %pr, %v4 : vector<8xi32>
            %p_res = scf.if %is_glb_m -> (vector<8xi32>) {
              scf.yield %pred_m : vector<8xi32>
            } else {
              %is_mov = scf.if %is_sh0 -> (vector<8xi1>) {
                %li = arith.addi %lrow, %dx : index
                %lc = vector.load %z_cur[%li] : memref<1073741824xi16>, vector<8xi16>
                %lr = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<8xi16>
                %ne = arith.cmpi ne, %lc, %lr : vector<8xi16>
                scf.yield %ne : vector<8xi1>
              } else {
                %dx_h = arith.shrui %dx, %c1 : index
                %px = arith.addi %pxi0, %dx_h : index
                %pi = arith.addi %prow, %px : index
                %pc4 = vector.load %z_cur[%pi] : memref<1073741824xi16>, vector<4xi16>
                %pr4 = vector.load %z_ref[%pi] : memref<1073741824xi16>, vector<4xi16>
                %pne4 = arith.cmpi ne, %pc4, %pr4 : vector<4xi16>
                %pne8 = vector.shuffle %pne4, %pne4 [0, 0, 1, 1, 2, 2, 3, 3] : vector<4xi1>, vector<4xi1>
                %lne8 = scf.if %is_sh1 -> (vector<8xi1>) {
                  %li = arith.addi %lrow, %dx_h : index
                  %lc4 = vector.load %z_cur[%li] : memref<1073741824xi16>, vector<4xi16>
                  %lr4 = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<4xi16>
                  %ne4 = arith.cmpi ne, %lc4, %lr4 : vector<4xi16>
                  %ne8 = vector.shuffle %ne4, %ne4 [0, 0, 1, 1, 2, 2, 3, 3] : vector<4xi1>, vector<4xi1>
                  scf.yield %ne8 : vector<8xi1>
                } else {
                  %l2 = scf.if %is_sh2 -> (vector<8xi1>) {
                    %dx_q = arith.shrui %dx, %c2 : index
                    %li = arith.addi %lrow, %dx_q : index
                    %lc2 = vector.load %z_cur[%li] : memref<1073741824xi16>, vector<2xi16>
                    %lr2 = vector.load %z_ref[%li] : memref<1073741824xi16>, vector<2xi16>
                    %ne2 = arith.cmpi ne, %lc2, %lr2 : vector<2xi16>
                    %ne8 = vector.shuffle %ne2, %ne2 [0, 0, 0, 0, 1, 1, 1, 1] : vector<2xi1>, vector<2xi1>
                    scf.yield %ne8 : vector<8xi1>
                  } else {
                    %lx = arith.shrui %dx, %lsh : index
                    %li = arith.addi %lrow, %lx : index
                    %lc1 = memref.load %z_cur[%li] : memref<1073741824xi16>
                    %lr1 = memref.load %z_ref[%li] : memref<1073741824xi16>
                    %ne1 = arith.cmpi ne, %lc1, %lr1 : i16
                    %ne8 = vector.broadcast %ne1 : i1 to vector<8xi1>
                    scf.yield %ne8 : vector<8xi1>
                  }
                  scf.yield %l2 : vector<8xi1>
                }
                %comb = arith.ori %pne8, %lne8 : vector<8xi1>
                scf.yield %comb : vector<8xi1>
              }
              %p_sel = arith.select %is_mov, %pred_m, %rv : vector<8xi1>, vector<8xi32>
              scf.yield %p_sel : vector<8xi32>
            }
            scf.yield %p_res : vector<8xi32>
          }

          %zv = arith.subi %cv, %pred : vector<8xi32>
          %is_n = arith.cmpi slt, %zv, %vz32 : vector<8xi32>
          %az = math.absi %zv : vector<8xi32>
          %num = arith.addi %az, %vb : vector<8xi32>
          %qv = scf.if %fast_u32 -> (vector<8xi32>) {
            %prd32 = arith.muli %num, %vr32 : vector<8xi32>
            %aq = arith.shrui %prd32, %vsh32 : vector<8xi32>
            %naq = arith.subi %vz32, %aq : vector<8xi32>
            %q0 = arith.select %is_n, %naq, %aq : vector<8xi1>, vector<8xi32>
            scf.yield %q0 : vector<8xi32>
          } else {
            %num64 = arith.extsi %num : vector<8xi32> to vector<8xi64>
            %prd = arith.muli %num64, %vr : vector<8xi64>
            %aq64 = arith.shrsi %prd, %vsh : vector<8xi64>
            %aq = arith.trunci %aq64 : vector<8xi64> to vector<8xi32>
            %naq = arith.subi %vz32, %aq : vector<8xi32>
            %q0 = arith.select %is_n, %naq, %aq : vector<8xi1>, vector<8xi32>
            scf.yield %q0 : vector<8xi32>
          }
          %q16 = arith.trunci %qv : vector<8xi32> to vector<8xi16>
          vector.store %q16, %q_out[%qi] : memref<1073741824xi16>, vector<8xi16>

          %nrq, %nqq = scf.if %fast_u32 -> (vector<8xi64>, vector<8xi64>) {
            %prq32 = arith.muli %zv, %qv : vector<8xi32>
            %pqq32 = arith.muli %qv, %qv : vector<8xi32>
            %prq = arith.extsi %prq32 : vector<8xi32> to vector<8xi64>
            %pqq = arith.extsi %pqq32 : vector<8xi32> to vector<8xi64>
            %r1 = arith.addi %avrq, %prq : vector<8xi64>
            %q1 = arith.addi %avqq, %pqq : vector<8xi64>
            scf.yield %r1, %q1 : vector<8xi64>, vector<8xi64>
          } else {
            %zv64 = arith.extsi %zv : vector<8xi32> to vector<8xi64>
            %qv64 = arith.extsi %qv : vector<8xi32> to vector<8xi64>
            %prq = arith.muli %zv64, %qv64 : vector<8xi64>
            %pqq = arith.muli %qv64, %qv64 : vector<8xi64>
            %r1 = arith.addi %avrq, %prq : vector<8xi64>
            %q1 = arith.addi %avqq, %pqq : vector<8xi64>
            scf.yield %r1, %q1 : vector<8xi64>, vector<8xi64>
          }
          scf.yield %nrq, %nqq : vector<8xi64>, vector<8xi64>
        }
        %rrq = vector.reduction <add>, %vrq : vector<8xi64> into i64
        %rqq = vector.reduction <add>, %vqq : vector<8xi64> into i64
        %arq1 = arith.addi %arq_y, %rrq : i64
        %aqq1 = arith.addi %aqq_y, %rqq : i64

        %arq2, %aqq2 = scf.for %dx = %w8 to %wi step %c1
            iter_args(%srq = %arq1, %sqq = %aqq1) -> (i64, i64) {
          %zx = arith.addi %xi0, %dx : index
          %zi = arith.addi %zrow, %zx : index
          %qi = arith.addi %qrow, %dx : index
          %cs16 = memref.load %z_cur[%zi] : memref<1073741824xi16>
          %rs16 = memref.load %z_ref[%zi] : memref<1073741824xi16>
          %cs = arith.extsi %cs16 : i16 to i32
          %rs = arith.extsi %rs16 : i16 to i32
          %pred = scf.if %g_is_16 -> (i32) {
            scf.yield %rs : i32
          } else {
            %pm = arith.muli %rs, %g32 : i32
            %p_r = arith.addi %pm, %c8_i32 : i32
            %pred_m = arith.shrsi %p_r, %c4_i32 : i32
            %p_res = scf.if %is_glb_m -> (i32) {
              scf.yield %pred_m : i32
            } else {
              %lx = arith.shrui %dx, %lsh : index
              %li = arith.addi %lrow, %lx : index
              %lc = memref.load %z_cur[%li] : memref<1073741824xi16>
              %lr = memref.load %z_ref[%li] : memref<1073741824xi16>
              %l_mov = arith.cmpi ne, %lc, %lr : i16
              %is_mov = scf.if %is_sh0 -> (i1) {
                scf.yield %l_mov : i1
              } else {
                %dx_h = arith.shrui %dx, %c1 : index
                %px = arith.addi %pxi0, %dx_h : index
                %pi = arith.addi %prow, %px : index
                %pc = memref.load %z_cur[%pi] : memref<1073741824xi16>
                %pr = memref.load %z_ref[%pi] : memref<1073741824xi16>
                %p_mov = arith.cmpi ne, %pc, %pr : i16
                %or_m = arith.ori %l_mov, %p_mov : i1
                scf.yield %or_m : i1
              }
              %p_sel = arith.select %is_mov, %pred_m, %rs : i32
              scf.yield %p_sel : i32
            }
            scf.yield %p_res : i32
          }
          %zv = arith.subi %cs, %pred : i32
          %is_n = arith.cmpi slt, %zv, %c0_i32 : i32
          %az = math.absi %zv : i32
          %num = arith.addi %az, %bias : i32
          %num64 = arith.extsi %num : i32 to i64
          %prd = arith.muli %num64, %recip64 : i64
          %aq64 = arith.shrsi %prd, %c20_i64 : i64
          %aq = arith.trunci %aq64 : i64 to i32
          %naq = arith.subi %c0_i32, %aq : i32
          %qv = arith.select %is_n, %naq, %aq : i32
          %q16 = arith.trunci %qv : i32 to i16
          memref.store %q16, %q_out[%qi] : memref<1073741824xi16>
          %zv64 = arith.extsi %zv : i32 to i64
          %qv64 = arith.extsi %qv : i32 to i64
          %prq = arith.muli %zv64, %qv64 : i64
          %pqq = arith.muli %qv64, %qv64 : i64
          %nrq = arith.addi %srq, %prq : i64
          %nqq = arith.addi %sqq, %pqq : i64
          scf.yield %nrq, %nqq : i64, i64
        }
        scf.yield %arq2, %aqq2 : i64, i64
      }

      %is_act = arith.cmpi sgt, %sum_qq, %c0_i64 : i64
      %gain_q7 = scf.if %is_act -> (i64) {
        %small_q = arith.cmpi sle, %qs64, %c2_i64 : i64
        %g_q7 = scf.if %small_q -> (i64) {
          scf.yield %c128_i64 : i64
        } else {
          %den = arith.muli %sum_qq, %qs64 : i64
          %half = arith.shrsi %den, %c1_i64 : i64
          %num0 = arith.shli %sum_rq, %c7_i64 : i64
          %num1 = arith.addi %num0, %half : i64
          %g_raw = arith.divsi %num1, %den : i64
          %g1 = arith.maxsi %g_raw, %c80_i64 : i64
          %g2 = arith.minsi %g1, %c191_i64 : i64
          scf.yield %g2 : i64
        }
        %dq_num0 = arith.muli %qs64, %g_q7 : i64
        %dq_num1 = arith.addi %dq_num0, %c64_i64 : i64
        %dq_raw  = arith.shrsi %dq_num1, %c7_i64 : i64
        %dq_step = arith.maxsi %dq_raw, %c1_i64 : i64
        func.call @aaa_ff_latent_cross_dequant_fuse(%q_out, %z_ref, %z_cur, %stride, %x0, %y0, %bw, %bh, %px0, %py0, %ll_shift, %dq_step, %gate_code, %c1_i64)
            : (memref<1073741824xi16>, memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
        scf.yield %g_q7 : i64
      } else {
        func.call @aaa_ff_latent_cross_dequant_fuse(%q_out, %z_ref, %z_cur, %stride, %x0, %y0, %bw, %bh, %px0, %py0, %ll_shift, %c1_i64, %gate_code, %c0_i64)
            : (memref<1073741824xi16>, memref<1073741824xi16>, memref<1073741824xi16>, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
        scf.yield %c0_i64 : i64
      }

      %g_sh = arith.shli %gate_code, %c8_i64 : i64
      %packed = arith.ori %g_sh, %gain_q7 : i64
      scf.yield %packed : i64
    }
    return %ret : i64
  }

}
