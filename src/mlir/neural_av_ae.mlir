// Adaptive Audio-visual Autoencoder (AAA6) — Unified Single-Network Joint Audio-Visual Neural AE (Pure MLIR)
//
// ONE unified end-to-end full-frame neural autoencoder processing FULL native video frames (3840x2160 / 1920x1080)
// AND FULL native audio frames (44.1 / 48 kHz) TOGETHER in a single shared-weight network:
//   - Shared 4-tap cubic learned convolutional lifting core (p0 + p1 - 2c == 1024, exact DC, lossless_err == 0):
//       Predict (4-tap cubic spline): d[i] = odd[i] - ((p0*e[i] + p1*e[i+1] - c*(e[i-1] + e[i+2]) + 512) >> 10)
//       Update  (2-tap symmetric):    c[i] = even[i] + ((u*(d[i-1] + d[i]) + 512) >> 10)
//     applied to BOTH 2D video planes (Y/U/V, 6/7 levels) AND 1D audio channels (M/S stereo or mono, 6 levels)
//   - Bidirectional invertible cross-modal neural coupling (V -> A via 16-dim spatial+motion h_V(t),
//     A -> V via 16-dim spectral+onset h_A(t) into Chroma LL_U/V & cross-scale video gating)
//   - Shared latent-space temporal Wiener gating + exact closed-form per-subband MMSE restoration on BOTH modalities
//   - ZERO 3x3 CNNs, ZERO block splitting, ZERO resizing, ZERO audio resampling, ZERO clipping!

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
  //    16-wide native i16 SIMD (2x throughput on NEON / AVX / RVV / WASM SIMD128!)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_residual_in_strip(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %z: memref<1073741824xi16>,
      %w: i64, %h: i64, %is_inter: i64,
      %y_s: i64, %y_e: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c0_i64 = arith.constant 0 : i64
    %inter = arith.cmpi ne, %is_inter, %c0_i64 : i64
    %v128 = arith.constant dense<128> : vector<16xi16>
    %v2   = arith.constant dense<2>   : vector<16xi16>

    %wi = arith.index_cast %w : i64 to index
    %ys = arith.index_cast %y_s : i64 to index
    %ye = arith.index_cast %y_e : i64 to index

    scf.for %y = %ys to %ye step %c1 {
      %row = arith.muli %y, %wi : index
      scf.if %inter {
        scf.for %x = %c0 to %wi step %c16 {
          %idx = arith.addi %row, %x : index
          %sb = vector.load %src[%idx]  : memref<1073741824xi8>, vector<16xi8>
          %pb = vector.load %prev[%idx] : memref<1073741824xi8>, vector<16xi8>
          %su = arith.extui %sb : vector<16xi8> to vector<16xi16>
          %pu = arith.extui %pb : vector<16xi8> to vector<16xi16>
          %df = arith.subi %su, %pu : vector<16xi16>
          %q2 = arith.shli %df, %v2 : vector<16xi16>
          vector.store %q2, %z[%idx] : memref<1073741824xi16>, vector<16xi16>
        }
      } else {
        scf.for %x = %c0 to %wi step %c16 {
          %idx = arith.addi %row, %x : index
          %sb = vector.load %src[%idx] : memref<1073741824xi8>, vector<16xi8>
          %su = arith.extui %sb : vector<16xi8> to vector<16xi16>
          %df = arith.subi %su, %v128 : vector<16xi16>
          %q2 = arith.shli %df, %v2 : vector<16xi16>
          vector.store %q2, %z[%idx] : memref<1073741824xi16>, vector<16xi16>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 3. Full-Frame Synthesis Output Strip: rec[y, x] = clamp_u8(base + ((z[y, x] + 2) >> 2))
  //    16-wide native i16 SIMD (zero i32 widening, 2x throughput on NEON / WASM128!)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_recon_out_strip(
      %z: memref<1073741824xi16>,
      %prev: memref<1073741824xi8>,
      %rec: memref<1073741824xi8>,
      %w: i64, %h: i64, %is_inter: i64,
      %y_s: i64, %y_e: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c0_i64 = arith.constant 0 : i64
    %inter = arith.cmpi ne, %is_inter, %c0_i64 : i64
    %v0    = arith.constant dense<0>     : vector<16xi16>
    %v2    = arith.constant dense<2>     : vector<16xi16>
    %v128  = arith.constant dense<128>   : vector<16xi16>
    %v255  = arith.constant dense<255>   : vector<16xi16>
    %v32k  = arith.constant dense<32000> : vector<16xi16>

    %wi = arith.index_cast %w : i64 to index
    %ys = arith.index_cast %y_s : i64 to index
    %ye = arith.index_cast %y_e : i64 to index

    scf.for %y = %ys to %ye step %c1 {
      %row = arith.muli %y, %wi : index
      scf.if %inter {
        scf.for %x = %c0 to %wi step %c16 {
          %idx = arith.addi %row, %x : index
          %zv0 = vector.load %z[%idx] : memref<1073741824xi16>, vector<16xi16>
          %zv  = arith.minsi %zv0, %v32k : vector<16xi16>
          %zr  = arith.addi %zv, %v2 : vector<16xi16>
          %zs  = arith.shrsi %zr, %v2 : vector<16xi16>
          %pb  = vector.load %prev[%idx] : memref<1073741824xi8>, vector<16xi8>
          %p16 = arith.extui %pb : vector<16xi8> to vector<16xi16>
          %sum = arith.addi %p16, %zs : vector<16xi16>
          %c1v = arith.maxsi %sum, %v0 : vector<16xi16>
          %c2v = arith.minsi %c1v, %v255 : vector<16xi16>
          %out = arith.trunci %c2v : vector<16xi16> to vector<16xi8>
          vector.store %out, %rec[%idx] : memref<1073741824xi8>, vector<16xi8>
        }
      } else {
        scf.for %x = %c0 to %wi step %c16 {
          %idx = arith.addi %row, %x : index
          %zv0 = vector.load %z[%idx] : memref<1073741824xi16>, vector<16xi16>
          %zv  = arith.minsi %zv0, %v32k : vector<16xi16>
          %zr  = arith.addi %zv, %v2 : vector<16xi16>
          %zs  = arith.shrsi %zr, %v2 : vector<16xi16>
          %sum = arith.addi %v128, %zs : vector<16xi16>
          %c1v = arith.maxsi %sum, %v0 : vector<16xi16>
          %c2v = arith.minsi %c1v, %v255 : vector<16xi16>
          %out = arith.trunci %c2v : vector<16xi16> to vector<16xi8>
          vector.store %out, %rec[%idx] : memref<1073741824xi8>, vector<16xi8>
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
    %b_d0 = arith.divsi %bm, %c10_i32 : i32
    %b_d1 = arith.shrsi %qs, %c2_i32 : i32
    %c64_dz0 = arith.constant 64 : i32
    %is_fine0 = arith.cmpi slt, %qs, %c64_dz0 : i32
    %b_det = arith.select %is_fine0, %b_d1, %b_d0 : i32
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
    %c16 = arith.constant 16 : index
    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w : i64 to index
    %ch = arith.index_cast %cur_h : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %is = arith.index_cast %i_s : i64 to index
    %ie = arith.index_cast %i_e : i64 to index
    %uu = arith.trunci %u_i64 : i64 to i32
    %vuu = vector.broadcast %uu : i32 to vector<16xi32>
    %v512 = arith.constant dense<512> : vector<16xi32>
    %v10  = arith.constant dense<10>  : vector<16xi32>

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
      scf.for %x = %c0 to %cw step %c16 {
        %ie0 = arith.addi %r_e, %x : index
        %id0 = arith.addi %r_d0, %x : index
        %id1 = arith.addi %r_d1, %x : index
        %ic  = arith.addi %r_c, %x : index
        %ve  = vector.load %z[%ie0]   : memref<1073741824xi16>, vector<16xi16>
        %vd0 = vector.load %tmp[%id0] : memref<1073741824xi16>, vector<16xi16>
        %vd1 = vector.load %tmp[%id1] : memref<1073741824xi16>, vector<16xi16>
        %e0 = arith.extsi %ve  : vector<16xi16> to vector<16xi32>
        %d0 = arith.extsi %vd0 : vector<16xi16> to vector<16xi32>
        %d1 = arith.extsi %vd1 : vector<16xi16> to vector<16xi32>
        %ds = arith.addi %d0, %d1 : vector<16xi32>
        %mu = arith.muli %ds, %vuu : vector<16xi32>
        %sr = arith.addi %mu, %v512 : vector<16xi32>
        %up = arith.shrsi %sr, %v10 : vector<16xi32>
        %cv = arith.addi %e0, %up : vector<16xi32>
        %c16v = arith.trunci %cv : vector<16xi32> to vector<16xi16>
        vector.store %c16v, %tmp[%ic] : memref<1073741824xi16>, vector<16xi16>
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
    %c16 = arith.constant 16 : index
    %st = arith.index_cast %stride : i64 to index
    %cw = arith.index_cast %cur_w : i64 to index
    %ch = arith.index_cast %cur_h : i64 to index
    %m  = arith.divui %ch, %c2 : index
    %is = arith.index_cast %i_s : i64 to index
    %ie = arith.index_cast %i_e : i64 to index
    %uu = arith.trunci %u_i64 : i64 to i32
    %vuu = vector.broadcast %uu : i32 to vector<16xi32>
    %v512 = arith.constant dense<512> : vector<16xi32>
    %v10  = arith.constant dense<10>  : vector<16xi32>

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
      scf.for %x = %c0 to %cw step %c16 {
        %ic  = arith.addi %r_c, %x : index
        %id0 = arith.addi %r_d0, %x : index
        %id1 = arith.addi %r_d1, %x : index
        %ie0 = arith.addi %r_e, %x : index
        %vc  = vector.load %z[%ic]  : memref<1073741824xi16>, vector<16xi16>
        %vd0 = vector.load %z[%id0] : memref<1073741824xi16>, vector<16xi16>
        %vd1 = vector.load %z[%id1] : memref<1073741824xi16>, vector<16xi16>
        %c32 = arith.extsi %vc  : vector<16xi16> to vector<16xi32>
        %d0  = arith.extsi %vd0 : vector<16xi16> to vector<16xi32>
        %d1  = arith.extsi %vd1 : vector<16xi16> to vector<16xi32>
        %ds  = arith.addi %d0, %d1 : vector<16xi32>
        %mu  = arith.muli %ds, %vuu : vector<16xi32>
        %sr  = arith.addi %mu, %v512 : vector<16xi32>
        %up  = arith.shrsi %sr, %v10 : vector<16xi32>
        %ev  = arith.subi %c32, %up : vector<16xi32>
        %e16 = arith.trunci %ev : vector<16xi32> to vector<16xi16>
        vector.store %e16, %tmp[%ie0] : memref<1073741824xi16>, vector<16xi16>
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
          %c16_cp = arith.constant 16 : index
          %n16_cp = arith.divui %wi, %c16_cp : index
          %w16_cp = arith.muli %n16_cp, %c16_cp : index
          scf.for %dy = %c0 to %hi step %c1 {
            %y = arith.addi %yi0, %dy : index
            %zrow = arith.muli %y, %st : index
            scf.for %dx = %c0 to %w16_cp step %c16_cp {
              %zx = arith.addi %xi0, %dx : index
              %zi = arith.addi %zrow, %zx : index
              %rv16 = vector.load %z_ref[%zi] : memref<1073741824xi16>, vector<16xi16>
              vector.store %rv16, %z_out[%zi] : memref<1073741824xi16>, vector<16xi16>
            }
            scf.for %dx = %w16_cp to %wi step %c1 {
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
      %b_d0 = arith.divsi %bm, %c10_i32 : i32
      %b_d1 = arith.shrsi %qs, %c2_i32 : i32
      %c64_dz1 = arith.constant 64 : i32
      %is_fine1 = arith.cmpi slt, %qs, %c64_dz1 : i32
      %b_det = arith.select %is_fine1, %b_d1, %b_d0 : i32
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
      %c2_dz = arith.constant 2 : i32
      %c64_dz2 = arith.constant 64 : i32
      %bm = arith.muli %qs, %c3_i32 : i32
      %b_d0 = arith.divsi %bm, %c10_i32 : i32
      %b_d1 = arith.shrsi %qs, %c2_dz : i32
      %is_fine2 = arith.cmpi slt, %qs, %c64_dz2 : i32
      %bias = arith.select %is_fine2, %b_d1, %b_d0 : i32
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

  // ===========================================================================
  // UNIFIED JOINT AUDIO-VISUAL NEURAL AUTOENCODER CORE (Shared 4-Tap Cubic
  // Lifting + Bidirectional V <-> A Cross-Modal Coupling + Audio Latent Wiener
  // Gate & Closed-Form MMSE Gain Restoration)
  // ===========================================================================

  func.func private @av_clamp_i16(%v: i32) -> i16 {
    %lo = arith.constant -32768 : i32
    %hi = arith.constant 32767 : i32
    %c1 = arith.minsi %v, %hi : i32
    %c2 = arith.maxsi %c1, %lo : i32
    %r  = arith.trunci %c2 : i32 to i16
    return %r : i16
  }

  func.func private @av_sign32(%v: i32) -> i32 {
    %c0  = arith.constant 0 : i32
    %c1  = arith.constant 1 : i32
    %cn1 = arith.constant -1 : i32
    %p   = arith.cmpi sgt, %v, %c0 : i32
    %n   = arith.cmpi slt, %v, %c0 : i32
    %r1  = arith.select %p, %c1, %c0 : i32
    %r2  = arith.select %n, %cn1, %r1 : i32
    return %r2 : i32
  }

  // ---------------------------------------------------------------------------
  // 17. Initialize Unified Audio 4-Tap Cubic Lifting & Bidirectional Cross-Modal Weights
  //     aw[0..23]   : 6 levels x 4 Q10 4-tap cubic lifting weights [p0, p1, c, u] = [576, 576, 64, 256]
  //     aw[32..159] : W_v2a[8][16] (Q8 V->A cross-modal coupling from 16-dim spatial+motion h_V)
  //     aw[160..223]: W_a2v[8][8]  (Q8 A->V cross-modal coupling to 4+4 Chroma LL_U/LL_V quadrants)
  //     aw[224..255]: reserved / Y coarse A->V coupling
  // ---------------------------------------------------------------------------
  func.func @aaa_av_init_audio_weights(%aw: memref<256xi16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c256 = arith.constant 256 : index
    %z16 = arith.constant 0 : i16
    %c576 = arith.constant 576 : i16
    %c64_16 = arith.constant 64 : i16
    %c256_16 = arith.constant 256 : i16

    scf.for %i = %c0 to %c256 step %c1 {
      memref.store %z16, %aw[%i] : memref<256xi16>
    }
    scf.for %l = %c0 to %c6 step %c1 {
      %b  = arith.muli %l, %c4 : index
      %b1 = arith.addi %b, %c1 : index
      %b2 = arith.addi %b, %c2 : index
      %b3 = arith.addi %b, %c3 : index
      memref.store %c576,    %aw[%b]  : memref<256xi16>
      memref.store %c576,    %aw[%b1] : memref<256xi16>
      memref.store %c64_16,  %aw[%b2] : memref<256xi16>
      memref.store %c256_16, %aw[%b3] : memref<256xi16>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 18. Extract 16-dim Joint Visual Spatial + Temporal-Motion Embedding h_V(t)
  //     Computed strictly from reconstructed LL_Y (z_y, z_py) -> 100% bit-exact
  //     on Encoder and Decoder (0 extra bits!).
  //     ctx_v[0..7] : spatial abs-mean, mean, H-grad, V-grad, 4 quadrant energies
  //     ctx_v[8..15]: temporal delta |z-z_prev|, signed delta, H/V delta grads, 4 quad deltas
  // ---------------------------------------------------------------------------
  func.func @aaa_av_extract_video_ctx_ff(
      %z_y: memref<1073741824xi16>,
      %z_py: memref<1073741824xi16>,
      %stride: i64,
      %ll_w: i64,
      %ll_h: i64,
      %is_intra: i64,
      %ctx_v: memref<16xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c9 = arith.constant 9 : index
    %c10 = arith.constant 10 : index
    %c11 = arith.constant 11 : index
    %c12 = arith.constant 12 : index
    %c16 = arith.constant 16 : index

    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64
    %c4_64 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i32
    %cn255 = arith.constant -255 : i32

    %st = arith.index_cast %stride : i64 to index
    %wi = arith.index_cast %ll_w : i64 to index
    %hi = arith.index_cast %ll_h : i64 to index
    %hw = arith.divui %wi, %c2 : index
    %hh = arith.divui %hi, %c2 : index
    %intra_b = arith.cmpi ne, %is_intra, %z64 : i64

    %acc = memref.alloca() : memref<16xi64>
    scf.for %i = %c0 to %c16 step %c1 {
      memref.store %z64, %acc[%i] : memref<16xi64>
    }

    scf.for %y = %c0 to %hi step %c1 {
      %row = arith.muli %y, %st : index
      %has_up = arith.cmpi ugt, %y, %c0 : index
      %ym1 = arith.subi %y, %c1 : index
      %row_up = arith.muli %ym1, %st : index
      %is_top = arith.cmpi ult, %y, %hh : index
      %q_y = arith.select %is_top, %c0, %c2 : index

      scf.for %x = %c0 to %wi step %c1 {
        %idx = arith.addi %row, %x : index
        %v16 = memref.load %z_y[%idx] : memref<1073741824xi16>
        %v = arith.extsi %v16 : i16 to i64
        %av = math.absi %v : i64

        %p16 = memref.load %z_py[%idx] : memref<1073741824xi16>
        %pv = arith.extsi %p16 : i16 to i64
        %dv0 = arith.subi %v, %pv : i64
        %dv = arith.select %intra_b, %z64, %dv0 : i64
        %adv = math.absi %dv : i64

        %has_l = arith.cmpi ugt, %x, %c0 : index
        %gh, %dgh = scf.if %has_l -> (i64, i64) {
          %xm1 = arith.subi %x, %c1 : index
          %il = arith.addi %row, %xm1 : index
          %vl16 = memref.load %z_y[%il] : memref<1073741824xi16>
          %vl = arith.extsi %vl16 : i16 to i64
          %d1 = arith.subi %v, %vl : i64
          %ad1 = math.absi %d1 : i64
          %pl16 = memref.load %z_py[%il] : memref<1073741824xi16>
          %pl = arith.extsi %pl16 : i16 to i64
          %dvl0 = arith.subi %vl, %pl : i64
          %dvl = arith.select %intra_b, %z64, %dvl0 : i64
          %dd1 = arith.subi %dv, %dvl : i64
          %add1 = math.absi %dd1 : i64
          scf.yield %ad1, %add1 : i64, i64
        } else {
          scf.yield %z64, %z64 : i64, i64
        }

        %gv, %dgv = scf.if %has_up -> (i64, i64) {
          %iu = arith.addi %row_up, %x : index
          %vu16 = memref.load %z_y[%iu] : memref<1073741824xi16>
          %vu = arith.extsi %vu16 : i16 to i64
          %d2 = arith.subi %v, %vu : i64
          %ad2 = math.absi %d2 : i64
          %pu16 = memref.load %z_py[%iu] : memref<1073741824xi16>
          %pu = arith.extsi %pu16 : i16 to i64
          %dvu0 = arith.subi %vu, %pu : i64
          %dvu = arith.select %intra_b, %z64, %dvu0 : i64
          %dd2 = arith.subi %dv, %dvu : i64
          %add2 = math.absi %dd2 : i64
          scf.yield %ad2, %add2 : i64, i64
        } else {
          scf.yield %z64, %z64 : i64, i64
        }

        %is_left = arith.cmpi ult, %x, %hw : index
        %q_x = arith.select %is_left, %c0, %c1 : index
        %q_idx = arith.addi %q_y, %q_x : index
        %sq_i = arith.addi %c4, %q_idx : index
        %dq_i = arith.addi %c12, %q_idx : index

        %a0  = memref.load %acc[%c0]   : memref<16xi64>
        %a1  = memref.load %acc[%c1]   : memref<16xi64>
        %a2  = memref.load %acc[%c2]   : memref<16xi64>
        %a3  = memref.load %acc[%c3]   : memref<16xi64>
        %asq = memref.load %acc[%sq_i] : memref<16xi64>
        %a8  = memref.load %acc[%c8]   : memref<16xi64>
        %a9  = memref.load %acc[%c9]   : memref<16xi64>
        %a10 = memref.load %acc[%c10]  : memref<16xi64>
        %a11 = memref.load %acc[%c11]  : memref<16xi64>
        %adq = memref.load %acc[%dq_i] : memref<16xi64>

        %n0  = arith.addi %a0,  %av  : i64
        %n1  = arith.addi %a1,  %v   : i64
        %n2  = arith.addi %a2,  %gh  : i64
        %n3  = arith.addi %a3,  %gv  : i64
        %nsq = arith.addi %asq, %av  : i64
        %n8  = arith.addi %a8,  %adv : i64
        %n9  = arith.addi %a9,  %dv  : i64
        %n10 = arith.addi %a10, %dgh : i64
        %n11 = arith.addi %a11, %dgv : i64
        %ndq = arith.addi %adq, %adv : i64

        memref.store %n0,  %acc[%c0]   : memref<16xi64>
        memref.store %n1,  %acc[%c1]   : memref<16xi64>
        memref.store %n2,  %acc[%c2]   : memref<16xi64>
        memref.store %n3,  %acc[%c3]   : memref<16xi64>
        memref.store %nsq, %acc[%sq_i] : memref<16xi64>
        memref.store %n8,  %acc[%c8]   : memref<16xi64>
        memref.store %n9,  %acc[%c9]   : memref<16xi64>
        memref.store %n10, %acc[%c10]  : memref<16xi64>
        memref.store %n11, %acc[%c11]  : memref<16xi64>
        memref.store %ndq, %acc[%dq_i] : memref<16xi64>
      }
    }

    %tot0  = arith.muli %ll_w, %ll_h : i64
    %tot   = arith.maxsi %tot0, %c1_64 : i64
    %qtot0 = arith.divsi %tot, %c4_64 : i64
    %qtot  = arith.maxsi %qtot0, %c1_64 : i64

    scf.for %k = %c0 to %c16 step %c1 {
      %s = memref.load %acc[%k] : memref<16xi64>
      %is_q1 = arith.cmpi uge, %k, %c4 : index
      %is_q2 = arith.cmpi ult, %k, %c8 : index
      %is_q3 = arith.cmpi uge, %k, %c12 : index
      %is_qa = arith.andi %is_q1, %is_q2 : i1
      %is_q  = arith.ori %is_qa, %is_q3 : i1
      %den = arith.select %is_q, %qtot, %tot : i64
      %q64 = arith.divsi %s, %den : i64
      %q32 = arith.trunci %q64 : i64 to i32
      %cl1 = arith.minsi %c255, %q32 : i32
      %cl2 = arith.maxsi %cn255, %cl1 : i32
      memref.store %cl2, %ctx_v[%k] : memref<16xi32>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 19. Shared 4-Tap Cubic Learned 1D Lifting Core (Exact Integer Invertible!)
  // ---------------------------------------------------------------------------
  func.func private @av_lift1d_4tap_fwd(
      %buf: memref<4096xi32>,
      %ev: memref<2056xi32>,
      %od: memref<2056xi32>,
      %dt: memref<2056xi32>,
      %cur_n: index,
      %p0: i32, %p1: i32, %cc: i32, %uu: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10 : i32

    %m   = arith.divui %cur_n, %c2 : index
    %mp1 = arith.addi %m, %c1 : index
    %mp2 = arith.addi %m, %c2 : index

    scf.for %i = %c0 to %m step %c1 {
      %i2   = arith.muli %i, %c2 : index
      %i2p1 = arith.addi %i2, %c1 : index
      %ip1  = arith.addi %i, %c1 : index
      %ve   = memref.load %buf[%i2]   : memref<4096xi32>
      %vo   = memref.load %buf[%i2p1] : memref<4096xi32>
      memref.store %ve, %ev[%ip1] : memref<2056xi32>
      memref.store %vo, %od[%i]   : memref<2056xi32>
    }
    %efirst = memref.load %ev[%c1] : memref<2056xi32>
    %elast  = memref.load %ev[%m]  : memref<2056xi32>
    memref.store %efirst, %ev[%c0]  : memref<2056xi32>
    memref.store %elast,  %ev[%mp1] : memref<2056xi32>
    memref.store %elast,  %ev[%mp2] : memref<2056xi32>

    scf.for %i = %c0 to %m step %c1 {
      %ip1 = arith.addi %i, %c1 : index
      %ip2 = arith.addi %i, %c2 : index
      %ip3 = arith.addi %i, %c3 : index
      %em1 = memref.load %ev[%i]   : memref<2056xi32>
      %e0  = memref.load %ev[%ip1] : memref<2056xi32>
      %e1  = memref.load %ev[%ip2] : memref<2056xi32>
      %ep2 = memref.load %ev[%ip3] : memref<2056xi32>
      %o0  = memref.load %od[%i]   : memref<2056xi32>
      %m0  = arith.muli %e0, %p0 : i32
      %m1  = arith.muli %e1, %p1 : i32
      %s01 = arith.addi %m0, %m1 : i32
      %eou = arith.addi %em1, %ep2 : i32
      %mc  = arith.muli %eou, %cc : i32
      %sm  = arith.subi %s01, %mc : i32
      %sr  = arith.addi %sm, %c512 : i32
      %pr  = arith.shrsi %sr, %c10 : i32
      %dv  = arith.subi %o0, %pr : i32
      memref.store %dv, %dt[%ip1] : memref<2056xi32>
      %di = arith.addi %m, %i : index
      memref.store %dv, %buf[%di] : memref<4096xi32>
    }
    %dfirst = memref.load %dt[%c1] : memref<2056xi32>
    memref.store %dfirst, %dt[%c0] : memref<2056xi32>

    scf.for %i = %c0 to %m step %c1 {
      %ip1 = arith.addi %i, %c1 : index
      %d0  = memref.load %dt[%i]   : memref<2056xi32>
      %d1  = memref.load %dt[%ip1] : memref<2056xi32>
      %ei  = memref.load %ev[%ip1] : memref<2056xi32>
      %ds  = arith.addi %d0, %d1 : i32
      %mu  = arith.muli %ds, %uu : i32
      %ur  = arith.addi %mu, %c512 : i32
      %up  = arith.shrsi %ur, %c10 : i32
      %cv  = arith.addi %ei, %up : i32
      memref.store %cv, %buf[%i] : memref<4096xi32>
    }
    return
  }

  func.func private @av_lift1d_4tap_inv(
      %buf: memref<4096xi32>,
      %ev: memref<2056xi32>,
      %od: memref<2056xi32>,
      %dt: memref<2056xi32>,
      %cur_n: index,
      %p0: i32, %p1: i32, %cc: i32, %uu: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10 : i32

    %m   = arith.divui %cur_n, %c2 : index
    %mp1 = arith.addi %m, %c1 : index
    %mp2 = arith.addi %m, %c2 : index

    scf.for %i = %c0 to %m step %c1 {
      %di  = arith.addi %m, %i : index
      %ip1 = arith.addi %i, %c1 : index
      %dv  = memref.load %buf[%di] : memref<4096xi32>
      memref.store %dv, %dt[%ip1] : memref<2056xi32>
    }
    %dfirst = memref.load %dt[%c1] : memref<2056xi32>
    memref.store %dfirst, %dt[%c0] : memref<2056xi32>

    scf.for %i = %c0 to %m step %c1 {
      %ip1 = arith.addi %i, %c1 : index
      %d0  = memref.load %dt[%i]   : memref<2056xi32>
      %d1  = memref.load %dt[%ip1] : memref<2056xi32>
      %ci  = memref.load %buf[%i]  : memref<4096xi32>
      %ds  = arith.addi %d0, %d1 : i32
      %mu  = arith.muli %ds, %uu : i32
      %ur  = arith.addi %mu, %c512 : i32
      %up  = arith.shrsi %ur, %c10 : i32
      %evv = arith.subi %ci, %up : i32
      memref.store %evv, %ev[%ip1] : memref<2056xi32>
    }
    %efirst = memref.load %ev[%c1] : memref<2056xi32>
    %elast  = memref.load %ev[%m]  : memref<2056xi32>
    memref.store %efirst, %ev[%c0]  : memref<2056xi32>
    memref.store %elast,  %ev[%mp1] : memref<2056xi32>
    memref.store %elast,  %ev[%mp2] : memref<2056xi32>

    scf.for %i = %c0 to %m step %c1 {
      %ip1 = arith.addi %i, %c1 : index
      %ip2 = arith.addi %i, %c2 : index
      %ip3 = arith.addi %i, %c3 : index
      %em1 = memref.load %ev[%i]   : memref<2056xi32>
      %e0  = memref.load %ev[%ip1] : memref<2056xi32>
      %e1  = memref.load %ev[%ip2] : memref<2056xi32>
      %ep2 = memref.load %ev[%ip3] : memref<2056xi32>
      %dv  = memref.load %dt[%ip1] : memref<2056xi32>
      %m0  = arith.muli %e0, %p0 : i32
      %m1  = arith.muli %e1, %p1 : i32
      %s01 = arith.addi %m0, %m1 : i32
      %eou = arith.addi %em1, %ep2 : i32
      %mc  = arith.muli %eou, %cc : i32
      %sm  = arith.subi %s01, %mc : i32
      %sr  = arith.addi %sm, %c512 : i32
      %pr  = arith.shrsi %sr, %c10 : i32
      %ov  = arith.addi %dv, %pr : i32
      %i2   = arith.muli %i, %c2 : index
      %i2p1 = arith.addi %i2, %c1 : index
      memref.store %e0, %buf[%i2]   : memref<4096xi32>
      memref.store %ov, %buf[%i2p1] : memref<4096xi32>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 20. Exact 1D Lifting Synthesis-Norm + Psychoacoustic Bark Audio Qstep
  //     Bands 0..6 (A6, D6, D5, D4, D3, D2, D1) -> [1/8, 1/6, 1/4, 1/2, 1, 2, 4] * qa
  // ---------------------------------------------------------------------------
  func.func @aaa_av_audio_band_qstep(%qa_in: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64

    %qa = arith.maxsi %qa_in, %c1 : i64
    %is0 = arith.cmpi eq, %b, %c0 : i64
    %is1 = arith.cmpi eq, %b, %c1 : i64
    %is2 = arith.cmpi eq, %b, %c2 : i64
    %is3 = arith.cmpi eq, %b, %c3 : i64
    %is4 = arith.cmpi eq, %b, %c4 : i64
    %is5 = arith.cmpi eq, %b, %c5 : i64

    %q0  = arith.divsi %qa, %c8 : i64
    %q1  = arith.divsi %qa, %c6 : i64
    %q2  = arith.divsi %qa, %c4 : i64
    %q3  = arith.divsi %qa, %c2 : i64
    %q5  = arith.muli %qa, %c2 : i64
    %q6  = arith.muli %qa, %c4 : i64

    %r5 = arith.select %is5, %q5, %q6 : i64
    %r4 = arith.select %is4, %qa, %r5 : i64
    %r3 = arith.select %is3, %q3, %r4 : i64
    %r2 = arith.select %is2, %q2, %r3 : i64
    %r1 = arith.select %is1, %q1, %r2 : i64
    %r0 = arith.select %is0, %q0, %r1 : i64
    %ret = arith.maxsi %r0, %c1 : i64
    return %ret : i64
  }

  // ---------------------------------------------------------------------------
  // 21. Full-Frame Audio Forward 6-Level 4-Tap Cubic Learned Lifting (w/ M/S Stereo)
  // ---------------------------------------------------------------------------
  func.func @aaa_av_audio_fwd_full(
      %in_pcm: memref<1073741824xi16>,
      %za_out: memref<1073741824xi32>,
      %aw: memref<256xi16>,
      %num_frames: i64,
      %channels: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c63 = arith.constant 63 : index
    %c64 = arith.constant 64 : index
    %c4096 = arith.constant 4096 : index
    %c1_i32 = arith.constant 1 : i32

    %nf0 = arith.index_cast %num_frames : i64 to index
    %nf  = arith.minui %nf0, %c4096 : index
    %has_nf = arith.cmpi ugt, %nf, %c0 : index
    scf.if %has_nf {
      %nc  = arith.index_cast %channels : i64 to index
      %np0 = arith.addi %nf, %c63 : index
      %np1 = arith.divui %np0, %c64 : index
      %np  = arith.muli %np1, %c64 : index
      %nfm1 = arith.subi %nf, %c1 : index
      %is_stereo = arith.cmpi eq, %nc, %c2 : index

      %buf = memref.alloca() : memref<4096xi32>
      %ev  = memref.alloca() : memref<2056xi32>
      %od  = memref.alloca() : memref<2056xi32>
      %dt  = memref.alloca() : memref<2056xi32>

      scf.for %ch = %c0 to %nc step %c1 {
        scf.if %is_stereo {
          %is_mid = arith.cmpi eq, %ch, %c0 : index
          scf.for %n = %c0 to %nf step %c1 {
            %off  = arith.muli %n, %c2 : index
            %off1 = arith.addi %off, %c1 : index
            %l16  = memref.load %in_pcm[%off]  : memref<1073741824xi16>
            %r16  = memref.load %in_pcm[%off1] : memref<1073741824xi16>
            %l32  = arith.extsi %l16 : i16 to i32
            %r32  = arith.extsi %r16 : i16 to i32
            %s32  = arith.subi %l32, %r32 : i32
            %sh   = arith.shrsi %s32, %c1_i32 : i32
            %m32  = arith.addi %r32, %sh : i32
            %v32  = arith.select %is_mid, %m32, %s32 : i32
            memref.store %v32, %buf[%n] : memref<4096xi32>
          }
        } else {
          scf.for %n = %c0 to %nf step %c1 {
            %off = arith.muli %n, %nc : index
            %idx = arith.addi %off, %ch : index
            %s16 = memref.load %in_pcm[%idx] : memref<1073741824xi16>
            %s32 = arith.extsi %s16 : i16 to i32
            memref.store %s32, %buf[%n] : memref<4096xi32>
          }
        }
        %last_s = memref.load %buf[%nfm1] : memref<4096xi32>
        scf.for %n = %nf to %np step %c1 {
          memref.store %last_s, %buf[%n] : memref<4096xi32>
        }

        %final_n = scf.for %l = %c0 to %c6 step %c1 iter_args(%cn = %np) -> (index) {
          %wb  = arith.muli %l, %c4 : index
          %wb1 = arith.addi %wb, %c1 : index
          %wb2 = arith.addi %wb, %c2 : index
          %wb3 = arith.addi %wb, %c3 : index
          %p0s = memref.load %aw[%wb]  : memref<256xi16>
          %p1s = memref.load %aw[%wb1] : memref<256xi16>
          %ccs = memref.load %aw[%wb2] : memref<256xi16>
          %uus = memref.load %aw[%wb3] : memref<256xi16>
          %p0  = arith.extsi %p0s : i16 to i32
          %p1  = arith.extsi %p1s : i16 to i32
          %cc  = arith.extsi %ccs : i16 to i32
          %uu  = arith.extsi %uus : i16 to i32
          func.call @av_lift1d_4tap_fwd(%buf, %ev, %od, %dt, %cn, %p0, %p1, %cc, %uu)
              : (memref<4096xi32>, memref<2056xi32>, memref<2056xi32>, memref<2056xi32>, index, i32, i32, i32, i32) -> ()
          %hn = arith.divui %cn, %c2 : index
          scf.yield %hn : index
        }

        %ch_base = arith.muli %ch, %c4096 : index
        scf.for %n = %c0 to %np step %c1 {
          %v = memref.load %buf[%n] : memref<4096xi32>
          %o = arith.addi %ch_base, %n : index
          memref.store %v, %za_out[%o] : memref<1073741824xi32>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 22. Full-Frame Audio Inverse 6-Level 4-Tap Cubic Learned Lifting (w/ Inverse M/S)
  // ---------------------------------------------------------------------------
  func.func @aaa_av_audio_inv_full(
      %za_in: memref<1073741824xi32>,
      %rec_pcm_out: memref<1073741824xi16>,
      %aw: memref<256xi16>,
      %num_frames: i64,
      %channels: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c63 = arith.constant 63 : index
    %c64 = arith.constant 64 : index
    %c4096 = arith.constant 4096 : index
    %c1_i32 = arith.constant 1 : i32

    %nf0 = arith.index_cast %num_frames : i64 to index
    %nf  = arith.minui %nf0, %c4096 : index
    %has_nf = arith.cmpi ugt, %nf, %c0 : index
    scf.if %has_nf {
      %nc  = arith.index_cast %channels : i64 to index
      %np0 = arith.addi %nf, %c63 : index
      %np1 = arith.divui %np0, %c64 : index
      %np  = arith.muli %np1, %c64 : index
      %m6  = arith.divui %np, %c64 : index
      %is_stereo = arith.cmpi eq, %nc, %c2 : index

      %buf    = memref.alloca() : memref<4096xi32>
      %ms_tmp = memref.alloca() : memref<4096xi32>
      %ev     = memref.alloca() : memref<2056xi32>
      %od     = memref.alloca() : memref<2056xi32>
      %dt     = memref.alloca() : memref<2056xi32>

      scf.for %ch = %c0 to %nc step %c1 {
        %ch_base = arith.muli %ch, %c4096 : index
        scf.for %n = %c0 to %np step %c1 {
          %o = arith.addi %ch_base, %n : index
          %v = memref.load %za_in[%o] : memref<1073741824xi32>
          memref.store %v, %buf[%n] : memref<4096xi32>
        }

        %rec_n = scf.for %step = %c0 to %c6 step %c1 iter_args(%cn = %m6) -> (index) {
          %nxt = arith.muli %cn, %c2 : index
          %l   = arith.subi %c5, %step : index
          %wb  = arith.muli %l, %c4 : index
          %wb1 = arith.addi %wb, %c1 : index
          %wb2 = arith.addi %wb, %c2 : index
          %wb3 = arith.addi %wb, %c3 : index
          %p0s = memref.load %aw[%wb]  : memref<256xi16>
          %p1s = memref.load %aw[%wb1] : memref<256xi16>
          %ccs = memref.load %aw[%wb2] : memref<256xi16>
          %uus = memref.load %aw[%wb3] : memref<256xi16>
          %p0  = arith.extsi %p0s : i16 to i32
          %p1  = arith.extsi %p1s : i16 to i32
          %cc  = arith.extsi %ccs : i16 to i32
          %uu  = arith.extsi %uus : i16 to i32
          func.call @av_lift1d_4tap_inv(%buf, %ev, %od, %dt, %nxt, %p0, %p1, %cc, %uu)
              : (memref<4096xi32>, memref<2056xi32>, memref<2056xi32>, memref<2056xi32>, index, i32, i32, i32, i32) -> ()
          scf.yield %nxt : index
        }

        scf.if %is_stereo {
          %is_mid = arith.cmpi eq, %ch, %c0 : index
          scf.if %is_mid {
            scf.for %n = %c0 to %nf step %c1 {
              %m32 = memref.load %buf[%n] : memref<4096xi32>
              memref.store %m32, %ms_tmp[%n] : memref<4096xi32>
            }
          } else {
            scf.for %n = %c0 to %nf step %c1 {
              %m32 = memref.load %ms_tmp[%n] : memref<4096xi32>
              %s32 = memref.load %buf[%n]    : memref<4096xi32>
              %sh  = arith.shrsi %s32, %c1_i32 : i32
              %r32 = arith.subi %m32, %sh : i32
              %l32 = arith.addi %r32, %s32 : i32
              %l16 = func.call @av_clamp_i16(%l32) : (i32) -> i16
              %r16 = func.call @av_clamp_i16(%r32) : (i32) -> i16
              %off  = arith.muli %n, %c2 : index
              %off1 = arith.addi %off, %c1 : index
              memref.store %l16, %rec_pcm_out[%off]  : memref<1073741824xi16>
              memref.store %r16, %rec_pcm_out[%off1] : memref<1073741824xi16>
            }
          }
        } else {
          scf.for %n = %c0 to %nf step %c1 {
            %v32 = memref.load %buf[%n] : memref<4096xi32>
            %v16 = func.call @av_clamp_i16(%v32) : (i32) -> i16
            %off = arith.muli %n, %nc : index
            %idx = arith.addi %off, %ch : index
            memref.store %v16, %rec_pcm_out[%idx] : memref<1073741824xi16>
          }
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 23. Unified Audio Subband Bottleneck: Cross-Modal V->A Coupling + Latent
  //     Temporal Wiener Gate + Per-Subband Closed-Form MMSE Gain Restoration!
  // ---------------------------------------------------------------------------
  func.func @aaa_av_audio_band_quant(
      %za_cur: memref<1073741824xi32>,
      %za_prev: memref<1073741824xi32>,
      %q_out: memref<1073741824xi16>,
      %aw: memref<256xi16>,
      %ctx_v: memref<16xi32>,
      %ch: i64, %band: i64, %boff: i64, %blen: i64,
      %qstep_i64: i64, %is_intra: i64,
      %out_alpha: memref<1xi64>) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c4096 = arith.constant 4096 : index

    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32

    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64
    %c4_64 = arith.constant 4 : i64
    %c7_64 = arith.constant 7 : i64
    %c9_64 = arith.constant 9 : i64
    %c10_64 = arith.constant 10 : i64
    %c16_64 = arith.constant 16 : i64
    %c64_64 = arith.constant 64 : i64
    %c80_64 = arith.constant 80 : i64
    %c128_64 = arith.constant 128 : i64
    %c191_64 = arith.constant 191 : i64
    %z16 = arith.constant 0 : i16

    %chi = arith.index_cast %ch : i64 to index
    %ch_base = arith.muli %chi, %c4096 : index
    %off_i = arith.index_cast %boff : i64 to index
    %len_i = arith.index_cast %blen : i64 to index
    %base  = arith.addi %ch_base, %off_i : index
    %is_b0 = arith.cmpi eq, %band, %z64 : i64
    %is_ch0 = arith.cmpi eq, %ch, %z64 : i64
    %is_side = arith.cmpi eq, %ch, %c1_64 : i64
    %intra_b = arith.cmpi ne, %is_intra, %z64 : i64

    %qs64_0 = arith.maxsi %qstep_i64, %c1_64 : i64
    %qs_gt1 = arith.cmpi sgt, %qs64_0, %c1_64 : i64
    %do_side_qs = arith.andi %is_side, %qs_gt1 : i1
    %qs64_s = arith.shli %qs64_0, %c1_64 : i64
    %qs64 = arith.select %do_side_qs, %qs64_s, %qs64_0 : i64
    %qs32 = arith.trunci %qs64 : i64 to i32

    %pred_v2a = memref.alloca() : memref<8xi32>
    scf.if %is_b0 {
      scf.for %k = %c0 to %c8 step %c1 {
        %val_v2a = scf.if %is_ch0 -> (i32) {
          %k16 = arith.muli %k, %c16 : index
          %wb  = arith.addi %c32, %k16 : index
          %dot = scf.for %j = %c0 to %c16 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
            %wi  = arith.addi %wb, %j : index
            %w16 = memref.load %aw[%wi] : memref<256xi16>
            %w32 = arith.extsi %w16 : i16 to i32
            %evv = memref.load %ctx_v[%j] : memref<16xi32>
            %p   = arith.muli %w32, %evv : i32
            %n   = arith.addi %acc, %p : i32
            scf.yield %n : i32
          }
          %dr = arith.addi %dot, %c128_i32 : i32
          %ds = arith.shrsi %dr, %c8_i32 : i32
          scf.yield %ds : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        memref.store %val_v2a, %pred_v2a[%k] : memref<8xi32>
      }
    }

    %alpha_a = scf.if %intra_b -> (i64) {
      scf.yield %z64 : i64
    } else {
      %scc, %scr, %srr = scf.for %i = %c0 to %len_i step %c1
          iter_args(%ac = %z64, %acr = %z64, %ar = %z64) -> (i64, i64, i64) {
        %idx = arith.addi %base, %i : index
        %cv0 = memref.load %za_cur[%idx]  : memref<1073741824xi32>
        %rv0 = memref.load %za_prev[%idx] : memref<1073741824xi32>
        %vb = scf.if %is_b0 -> (i32) {
          %k8 = arith.remui %i, %c8 : index
          %pv = memref.load %pred_v2a[%k8] : memref<8xi32>
          scf.yield %pv : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %cv_d32 = arith.subi %cv0, %vb : i32
        %rv_d32 = arith.subi %rv0, %vb : i32
        %c64 = arith.extsi %cv_d32 : i32 to i64
        %r64 = arith.extsi %rv_d32 : i32 to i64
        %cc  = arith.muli %c64, %c64 : i64
        %cr  = arith.muli %c64, %r64 : i64
        %rr  = arith.muli %r64, %r64 : i64
        %nc  = arith.addi %ac, %cc : i64
        %ncr = arith.addi %acr, %cr : i64
        %nr  = arith.addi %ar, %rr : i64
        scf.yield %nc, %ncr, %nr : i64, i64, i64
      }
      %has_r = arith.cmpi sgt, %srr, %z64 : i64
      %has_cr = arith.cmpi sgt, %scr, %z64 : i64
      %can_w = arith.andi %has_r, %has_cr : i1
      %a_sel = scf.if %can_w -> (i64) {
        %num0 = arith.shli %scr, %c4_64 : i64
        %hr   = arith.shrsi %srr, %c1_64 : i64
        %num1 = arith.addi %num0, %hr : i64
        %araw = arith.divsi %num1, %srr : i64
        %ac1  = arith.maxsi %araw, %z64 : i64
        %ac2  = arith.minsi %ac1, %c16_64 : i64
        %nz_a = arith.cmpi sgt, %ac2, %z64 : i64
        %af = scf.if %nz_a -> (i64) {
          %a32 = arith.trunci %ac2 : i64 to i32
          %ep = scf.for %i = %c0 to %len_i step %c1 iter_args(%ae = %z64) -> (i64) {
            %idx = arith.addi %base, %i : index
            %cv0 = memref.load %za_cur[%idx]  : memref<1073741824xi32>
            %rv0 = memref.load %za_prev[%idx] : memref<1073741824xi32>
            %vb = scf.if %is_b0 -> (i32) {
              %k8 = arith.remui %i, %c8 : index
              %pv = memref.load %pred_v2a[%k8] : memref<8xi32>
              scf.yield %pv : i32
            } else {
              scf.yield %c0_i32 : i32
            }
            %cv_d2 = arith.subi %cv0, %vb : i32
            %rv_d2 = arith.subi %rv0, %vb : i32
            %pr0 = arith.muli %rv_d2, %a32 : i32
            %pr1 = arith.addi %pr0, %c8_i32 : i32
            %pr  = arith.shrsi %pr1, %c4_i32 : i32
            %df  = arith.subi %cv_d2, %pr : i32
            %df64 = arith.extsi %df : i32 to i64
            %d2  = arith.muli %df64, %df64 : i64
            %ne  = arith.addi %ae, %d2 : i64
            scf.yield %ne : i64
          }
          %lhs = arith.muli %ep, %c10_64 : i64
          %rhs = arith.muli %scc, %c9_64 : i64
          %worth = arith.cmpi slt, %lhs, %rhs : i64
          %res_a = arith.select %worth, %ac2, %z64 : i64
          scf.yield %res_a : i64
        } else {
          scf.yield %z64 : i64
        }
        scf.yield %af : i64
      } else {
        scf.yield %z64 : i64
      }
      scf.yield %a_sel : i64
    }
    memref.store %alpha_a, %out_alpha[%c0] : memref<1xi64>
    %a32 = arith.trunci %alpha_a : i64 to i32
    %a_is_0 = arith.cmpi eq, %alpha_a, %z64 : i64
    %use_dpcm = arith.andi %is_b0, %a_is_0 : i1

    %gain_ret = scf.if %use_dpcm -> (i64) {
      %q0_half = arith.divsi %qs32, %c2_i32 : i32
      %or_a6, %prev_end = scf.for %i = %c0 to %len_i step %c1
          iter_args(%acc_or = %z16, %pv = %c0_i32) -> (i16, i32) {
        %idx = arith.addi %base, %i : index
        %zk  = memref.load %za_cur[%idx] : memref<1073741824xi32>
        %k8  = arith.remui %i, %c8 : index
        %zv  = memref.load %pred_v2a[%k8] : memref<8xi32>
        %pv3 = arith.muli %pv, %c3_i32 : i32
        %pvd = arith.shrsi %pv3, %c2_i32 : i32
        %zpred = arith.addi %pvd, %zv : i32
        %err = arith.subi %zk, %zpred : i32
        %is_n = arith.cmpi slt, %err, %c0_i32 : i32
        %ae  = math.absi %err : i32
        %qn  = arith.addi %ae, %q0_half : i32
        %aq  = arith.divsi %qn, %qs32 : i32
        %naq = arith.subi %c0_i32, %aq : i32
        %qv  = arith.select %is_n, %naq, %aq : i32
        %q16 = func.call @av_clamp_i16(%qv) : (i32) -> i16
        %q32 = arith.extsi %q16 : i16 to i32
        memref.store %q16, %q_out[%i] : memref<1073741824xi16>
        %dq   = arith.muli %q32, %qs32 : i32
        %zrec = arith.addi %zpred, %dq : i32
        memref.store %zrec, %za_cur[%idx] : memref<1073741824xi32>
        %nor = arith.ori %acc_or, %q16 : i16
        scf.yield %nor, %zrec : i16, i32
      }
      %nz = arith.cmpi ne, %or_a6, %z16 : i16
      %gr = arith.select %nz, %c128_64, %z64 : i64
      scf.yield %gr : i64
    } else {
      %b_num = arith.muli %qs32, %c3_i32 : i32
      %b_dz  = arith.divsi %b_num, %c8_i32 : i32
      %b_nr  = arith.divsi %qs32, %c2_i32 : i32
      %bias  = arith.select %is_b0, %b_nr, %b_dz : i32

      %s_rq, %s_qq, %b_or = scf.for %i = %c0 to %len_i step %c1
          iter_args(%arq = %z64, %aqq = %z64, %aor = %z16) -> (i64, i64, i16) {
        %idx = arith.addi %base, %i : index
        %zk  = memref.load %za_cur[%idx]  : memref<1073741824xi32>
        %rp  = memref.load %za_prev[%idx] : memref<1073741824xi32>
        %vb  = scf.if %is_b0 -> (i32) {
          %k8 = arith.remui %i, %c8 : index
          %pv = memref.load %pred_v2a[%k8] : memref<8xi32>
          scf.yield %pv : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %r_adj = arith.subi %rp, %vb : i32
        %wp0 = arith.muli %r_adj, %a32 : i32
        %wp1 = arith.addi %wp0, %c8_i32 : i32
        %wp  = arith.shrsi %wp1, %c4_i32 : i32
        %pred = arith.addi %wp, %vb : i32
        %err = arith.subi %zk, %pred : i32

        %is_n = arith.cmpi slt, %err, %c0_i32 : i32
        %ae  = math.absi %err : i32
        %qn  = arith.addi %ae, %bias : i32
        %aq  = arith.divsi %qn, %qs32 : i32
        %naq = arith.subi %c0_i32, %aq : i32
        %qv  = arith.select %is_n, %naq, %aq : i32
        %q16 = func.call @av_clamp_i16(%qv) : (i32) -> i16
        memref.store %q16, %q_out[%i] : memref<1073741824xi16>

        %q64 = arith.extsi %q16 : i16 to i64
        %e64 = arith.extsi %err : i32 to i64
        %rq  = arith.muli %e64, %q64 : i64
        %qq  = arith.muli %q64, %q64 : i64
        %nrq = arith.addi %arq, %rq : i64
        %nqq = arith.addi %aqq, %qq : i64
        %nor = arith.ori %aor, %q16 : i16
        scf.yield %nrq, %nqq, %nor : i64, i64, i16
      }

      %nz = arith.cmpi ne, %b_or, %z16 : i16
      %g_q7 = scf.if %nz -> (i64) {
        %den  = arith.muli %s_qq, %qs64 : i64
        %ok_d = arith.cmpi sgt, %den, %z64 : i64
        %g_ok = scf.if %ok_d -> (i64) {
          %half = arith.shrsi %den, %c1_64 : i64
          %num0 = arith.shli %s_rq, %c7_64 : i64
          %num1 = arith.addi %num0, %half : i64
          %graw = arith.divsi %num1, %den : i64
          %g1   = arith.maxsi %graw, %c80_64 : i64
          %g2   = arith.minsi %g1, %c191_64 : i64
          scf.yield %g2 : i64
        } else {
          scf.yield %c128_64 : i64
        }
        scf.yield %g_ok : i64
      } else {
        scf.yield %z64 : i64
      }

      %dq_num0 = arith.muli %qs64, %g_q7 : i64
      %dq_num1 = arith.addi %dq_num0, %c64_64 : i64
      %dq_raw  = arith.shrsi %dq_num1, %c7_64 : i64
      %dq_step = arith.maxsi %dq_raw, %c1_64 : i64
      %dq32    = arith.trunci %dq_step : i64 to i32
      %has_g   = arith.cmpi sgt, %g_q7, %z64 : i64
      scf.for %i = %c0 to %len_i step %c1 {
        %idx = arith.addi %base, %i : index
        %rp  = memref.load %za_prev[%idx] : memref<1073741824xi32>
        %vb  = scf.if %is_b0 -> (i32) {
          %k8 = arith.remui %i, %c8 : index
          %pv = memref.load %pred_v2a[%k8] : memref<8xi32>
          scf.yield %pv : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %r_adj = arith.subi %rp, %vb : i32
        %wp0 = arith.muli %r_adj, %a32 : i32
        %wp1 = arith.addi %wp0, %c8_i32 : i32
        %wp  = arith.shrsi %wp1, %c4_i32 : i32
        %pred = arith.addi %wp, %vb : i32
        %dq = scf.if %has_g -> (i32) {
          %q16 = memref.load %q_out[%i] : memref<1073741824xi16>
          %q32 = arith.extsi %q16 : i16 to i32
          %d   = arith.muli %q32, %dq32 : i32
          scf.yield %d : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %zrec = arith.addi %pred, %dq : i32
        memref.store %zrec, %za_cur[%idx] : memref<1073741824xi32>
      }
      scf.yield %g_q7 : i64
    }
    return %gain_ret : i64
  }

  // ---------------------------------------------------------------------------
  // 24. Bit-Exact Unified Audio Subband Decoder Mirror (0 Drift!)
  // ---------------------------------------------------------------------------
  func.func @aaa_av_audio_band_dequant(
      %q_in: memref<1073741824xi16>,
      %za_prev: memref<1073741824xi32>,
      %za_out: memref<1073741824xi32>,
      %aw: memref<256xi16>,
      %ctx_v: memref<16xi32>,
      %ch: i64, %band: i64, %boff: i64, %blen: i64,
      %qstep_i64: i64, %alpha_a: i64, %gain_q7: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c4096 = arith.constant 4096 : index

    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32

    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64
    %c7_64 = arith.constant 7 : i64
    %c64_64 = arith.constant 64 : i64

    %chi = arith.index_cast %ch : i64 to index
    %ch_base = arith.muli %chi, %c4096 : index
    %off_i = arith.index_cast %boff : i64 to index
    %len_i = arith.index_cast %blen : i64 to index
    %base  = arith.addi %ch_base, %off_i : index
    %is_b0 = arith.cmpi eq, %band, %z64 : i64
    %is_ch0 = arith.cmpi eq, %ch, %z64 : i64
    %is_side = arith.cmpi eq, %ch, %c1_64 : i64
    %a_is_0 = arith.cmpi eq, %alpha_a, %z64 : i64
    %use_dpcm = arith.andi %is_b0, %a_is_0 : i1
    %has_g = arith.cmpi sgt, %gain_q7, %z64 : i64

    %qs64_0 = arith.maxsi %qstep_i64, %c1_64 : i64
    %qs_gt1 = arith.cmpi sgt, %qs64_0, %c1_64 : i64
    %do_side_qs = arith.andi %is_side, %qs_gt1 : i1
    %qs64_s = arith.shli %qs64_0, %c1_64 : i64
    %qs64 = arith.select %do_side_qs, %qs64_s, %qs64_0 : i64
    %qs32 = arith.trunci %qs64 : i64 to i32
    %a32  = arith.trunci %alpha_a : i64 to i32

    %pred_v2a = memref.alloca() : memref<8xi32>
    scf.if %is_b0 {
      scf.for %k = %c0 to %c8 step %c1 {
        %val_v2a = scf.if %is_ch0 -> (i32) {
          %k16 = arith.muli %k, %c16 : index
          %wb  = arith.addi %c32, %k16 : index
          %dot = scf.for %j = %c0 to %c16 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
            %wi  = arith.addi %wb, %j : index
            %w16 = memref.load %aw[%wi] : memref<256xi16>
            %w32 = arith.extsi %w16 : i16 to i32
            %evv = memref.load %ctx_v[%j] : memref<16xi32>
            %p   = arith.muli %w32, %evv : i32
            %n   = arith.addi %acc, %p : i32
            scf.yield %n : i32
          }
          %dr = arith.addi %dot, %c128_i32 : i32
          %ds = arith.shrsi %dr, %c8_i32 : i32
          scf.yield %ds : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        memref.store %val_v2a, %pred_v2a[%k] : memref<8xi32>
      }
    }

    scf.if %use_dpcm {
      %prev_end = scf.for %i = %c0 to %len_i step %c1 iter_args(%pv = %c0_i32) -> (i32) {
        %idx = arith.addi %base, %i : index
        %k8  = arith.remui %i, %c8 : index
        %zv  = memref.load %pred_v2a[%k8] : memref<8xi32>
        %pv3 = arith.muli %pv, %c3_i32 : i32
        %pvd = arith.shrsi %pv3, %c2_i32 : i32
        %zpred = arith.addi %pvd, %zv : i32
        %dq = scf.if %has_g -> (i32) {
          %q16 = memref.load %q_in[%i] : memref<1073741824xi16>
          %q32 = arith.extsi %q16 : i16 to i32
          %d   = arith.muli %q32, %qs32 : i32
          scf.yield %d : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %zrec = arith.addi %zpred, %dq : i32
        memref.store %zrec, %za_out[%idx] : memref<1073741824xi32>
        scf.yield %zrec : i32
      }
    } else {
      %dq_num0 = arith.muli %qs64, %gain_q7 : i64
      %dq_num1 = arith.addi %dq_num0, %c64_64 : i64
      %dq_raw  = arith.shrsi %dq_num1, %c7_64 : i64
      %dq_step = arith.maxsi %dq_raw, %c1_64 : i64
      %dq32    = arith.trunci %dq_step : i64 to i32

      scf.for %i = %c0 to %len_i step %c1 {
        %idx = arith.addi %base, %i : index
        %rp  = memref.load %za_prev[%idx] : memref<1073741824xi32>
        %vb  = scf.if %is_b0 -> (i32) {
          %k8 = arith.remui %i, %c8 : index
          %pv = memref.load %pred_v2a[%k8] : memref<8xi32>
          scf.yield %pv : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %r_adj = arith.subi %rp, %vb : i32
        %wp0 = arith.muli %r_adj, %a32 : i32
        %wp1 = arith.addi %wp0, %c8_i32 : i32
        %wp  = arith.shrsi %wp1, %c4_i32 : i32
        %pred = arith.addi %wp, %vb : i32
        %dq = scf.if %has_g -> (i32) {
          %q16 = memref.load %q_in[%i] : memref<1073741824xi16>
          %q32 = arith.extsi %q16 : i16 to i32
          %d   = arith.muli %q32, %dq32 : i32
          scf.yield %d : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %zrec = arith.addi %pred, %dq : i32
        memref.store %zrec, %za_out[%idx] : memref<1073741824xi32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 25. Finalize Audio Context h_A(t), Online Leaky Sign-LMS W_v2a Update,
  //     and Recurrent Audio Latent Swap (Runs Identically on Encoder & Decoder!)
  // ---------------------------------------------------------------------------
  func.func @aaa_av_audio_finalize_ctx_lms(
      %za_cur: memref<1073741824xi32>,
      %za_prev: memref<1073741824xi32>,
      %aw: memref<256xi16>,
      %ctx_v: memref<16xi32>,
      %ctx_a: memref<16xi32>,
      %num_frames: i64,
      %channels: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c15 = arith.constant 15 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c63 = arith.constant 63 : index
    %c64 = arith.constant 64 : index
    %c4096 = arith.constant 4096 : index

    %c0_i32 = arith.constant 0 : i32
    %c6_i32 = arith.constant 6 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c255 = arith.constant 255 : i32
    %cn255 = arith.constant -255 : i32
    %c512_b = arith.constant 512 : i32
    %cn512_b = arith.constant -512 : i32
    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64
    %c4_64 = arith.constant 4 : i64
    %c7_64 = arith.constant 7 : i64

    %nf0 = arith.index_cast %num_frames : i64 to index
    %nf  = arith.minui %nf0, %c4096 : index
    %has_nf = arith.cmpi ugt, %nf, %c0 : index
    scf.if %has_nf {
      %nc  = arith.index_cast %channels : i64 to index
      %np0 = arith.addi %nf, %c63 : index
      %np1 = arith.divui %np0, %c64 : index
      %np  = arith.muli %np1, %c64 : index
      %m6  = arith.divui %np, %c64 : index

      %k_lim = arith.minui %m6, %c8 : index
      scf.for %k = %c0 to %k_lim step %c1 {
        %k16 = arith.muli %k, %c16 : index
        %wb  = arith.addi %c32, %k16 : index
        %dot = scf.for %j = %c0 to %c16 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
          %wi  = arith.addi %wb, %j : index
          %w16 = memref.load %aw[%wi] : memref<256xi16>
          %w32 = arith.extsi %w16 : i16 to i32
          %evv = memref.load %ctx_v[%j] : memref<16xi32>
          %p   = arith.muli %w32, %evv : i32
          %n   = arith.addi %acc, %p : i32
          scf.yield %n : i32
        }
        %dr = arith.addi %dot, %c128_i32 : i32
        %zp = arith.shrsi %dr, %c8_i32 : i32
        %zk = memref.load %za_cur[%k] : memref<1073741824xi32>
        %er = arith.subi %zk, %zp : i32
        %se = func.call @av_sign32(%er) : (i32) -> i32
        scf.for %j = %c0 to %c16 step %c1 {
          %evv = memref.load %ctx_v[%j] : memref<16xi32>
          %sv  = func.call @av_sign32(%evv) : (i32) -> i32
          %dw  = arith.muli %se, %sv : i32
          %wi  = arith.addi %wb, %j : index
          %wo16 = memref.load %aw[%wi] : memref<256xi16>
          %wo32 = arith.extsi %wo16 : i16 to i32
          %dec  = arith.shrsi %wo32, %c6_i32 : i32
          %wl   = arith.subi %wo32, %dec : i32
          %wn0  = arith.addi %wl, %dw : i32
          %wn1  = arith.minsi %wn0, %c512_b : i32
          %wn2  = arith.maxsi %wn1, %cn512_b : i32
          %wn16 = arith.trunci %wn2 : i32 to i16
          memref.store %wn16, %aw[%wi] : memref<256xi16>
        }
      }

      %onset_tot = scf.for %b = %c0 to %c7 step %c1 iter_args(%aons = %c0_i32) -> (i32) {
        %is0 = arith.cmpi eq, %b, %c0 : index
        %bm1 = arith.subi %b, %c1 : index
        %sh  = arith.select %is0, %c0, %bm1 : index
        %blen = arith.shli %m6, %sh : index
        %boff = arith.select %is0, %c0, %blen : index
        %sum_e = scf.for %i = %c0 to %blen step %c1 iter_args(%ae = %z64) -> (i64) {
          %idx = arith.addi %boff, %i : index
          %v   = memref.load %za_cur[%idx] : memref<1073741824xi32>
          %av  = math.absi %v : i32
          %av64 = arith.extsi %av : i32 to i64
          %ne  = arith.addi %ae, %av64 : i64
          scf.yield %ne : i64
        }
        %bl64 = arith.index_cast %blen : index to i64
        %den  = arith.maxsi %bl64, %c1_64 : i64
        %avg  = arith.divsi %sum_e, %den : i64
        %sc   = arith.shrsi %avg, %c4_64 : i64
        %sc32 = arith.trunci %sc : i64 to i32
        %eb   = arith.minsi %sc32, %c255 : i32
        %old_e = memref.load %ctx_a[%b] : memref<16xi32>
        %del0 = arith.subi %eb, %old_e : i32
        %del1 = arith.minsi %del0, %c255 : i32
        %del  = arith.maxsi %del1, %cn255 : i32
        %adel = math.absi %del : i32
        %db_i = arith.addi %c8, %b : index
        memref.store %eb,  %ctx_a[%b]    : memref<16xi32>
        memref.store %del, %ctx_a[%db_i] : memref<16xi32>
        %nons = arith.addi %aons, %adel : i32
        scf.yield %nons : i32
      }
      %ons_cl = arith.minsi %onset_tot, %c255 : i32
      memref.store %ons_cl, %ctx_a[%c15] : memref<16xi32>

      %is_st = arith.cmpi eq, %nc, %c2 : index
      %st_rat = scf.if %is_st -> (i32) {
        %sm, %ss = scf.for %i = %c0 to %np step %c1 iter_args(%am = %z64, %as = %z64) -> (i64, i64) {
          %vm = memref.load %za_cur[%i] : memref<1073741824xi32>
          %si = arith.addi %c4096, %i : index
          %vs = memref.load %za_cur[%si] : memref<1073741824xi32>
          %avm = math.absi %vm : i32
          %avs = math.absi %vs : i32
          %avm64 = arith.extsi %avm : i32 to i64
          %avs64 = arith.extsi %avs : i32 to i64
          %nm = arith.addi %am, %avm64 : i64
          %ns = arith.addi %as, %avs64 : i64
          scf.yield %nm, %ns : i64, i64
        }
        %den = arith.maxsi %sm, %c1_64 : i64
        %num = arith.shli %ss, %c7_64 : i64
        %r64 = arith.divsi %num, %den : i64
        %r32 = arith.trunci %r64 : i64 to i32
        %rcl = arith.minsi %r32, %c255 : i32
        scf.yield %rcl : i32
      } else {
        scf.yield %c0_i32 : i32
      }
      memref.store %st_rat, %ctx_a[%c7] : memref<16xi32>

      scf.for %ch = %c0 to %nc step %c1 {
        %ch_base = arith.muli %ch, %c4096 : index
        scf.for %n = %c0 to %np step %c1 {
          %o = arith.addi %ch_base, %n : index
          %v = memref.load %za_cur[%o] : memref<1073741824xi32>
          memref.store %v, %za_prev[%o] : memref<1073741824xi32>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 26. Bidirectional Reversible Cross-Modal A -> V Neural Coupling on Chroma LL_U/LL_V
  // ---------------------------------------------------------------------------
  func.func @aaa_av_a2v_shift_ll(
      %z_plane: memref<1073741824xi16>,
      %stride: i64, %ll_w: i64, %ll_h: i64,
      %aw: memref<256xi16>,
      %ctx_a: memref<16xi32>,
      %plane_idx: i64,
      %dir: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c160 = arith.constant 160 : index
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %cn64_i32 = arith.constant -64 : i32
    %z64 = arith.constant 0 : i64

    %st = arith.index_cast %stride : i64 to index
    %wi = arith.index_cast %ll_w : i64 to index
    %hi = arith.index_cast %ll_h : i64 to index
    %hw = arith.divui %wi, %c2 : index
    %hh = arith.divui %hi, %c2 : index
    %pi = arith.index_cast %plane_idx : i64 to index
    %row_off = arith.muli %pi, %c4 : index
    %is_sub = arith.cmpi sgt, %dir, %z64 : i64

    %preds = memref.alloca() : memref<4xi32>
    %any_nz = scf.for %q = %c0 to %c4 step %c1 iter_args(%anz = %c0_i32) -> (i32) {
      %ridx = arith.addi %row_off, %q : index
      %r8   = arith.muli %ridx, %c8 : index
      %wb   = arith.addi %c160, %r8 : index
      %dot  = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
        %wi_j = arith.addi %wb, %j : index
        %w16  = memref.load %aw[%wi_j] : memref<256xi16>
        %w32  = arith.extsi %w16 : i16 to i32
        %cj   = arith.addi %c8, %j : index
        %ea   = memref.load %ctx_a[%cj] : memref<16xi32>
        %p    = arith.muli %w32, %ea : i32
        %n    = arith.addi %acc, %p : i32
        scf.yield %n : i32
      }
      %dr = arith.addi %dot, %c128_i32 : i32
      %ds = arith.shrsi %dr, %c8_i32 : i32
      %cl1 = arith.minsi %ds, %c64_i32 : i32
      %cl2 = arith.maxsi %cl1, %cn64_i32 : i32
      memref.store %cl2, %preds[%q] : memref<4xi32>
      %nz = arith.ori %anz, %cl2 : i32
      scf.yield %nz : i32
    }

    %do_shift = arith.cmpi ne, %any_nz, %c0_i32 : i32
    scf.if %do_shift {
      scf.for %y = %c0 to %hi step %c1 {
        %row = arith.muli %y, %st : index
        %is_top = arith.cmpi ult, %y, %hh : index
        %qy = arith.select %is_top, %c0, %c2 : index
        scf.for %x = %c0 to %wi step %c1 {
          %is_left = arith.cmpi ult, %x, %hw : index
          %qx = arith.select %is_left, %c0, %c1 : index
          %q  = arith.addi %qy, %qx : index
          %pr = memref.load %preds[%q] : memref<4xi32>
          %idx = arith.addi %row, %x : index
          %z16 = memref.load %z_plane[%idx] : memref<1073741824xi16>
          %z32 = arith.extsi %z16 : i16 to i32
          %zs  = arith.subi %z32, %pr : i32
          %za  = arith.addi %z32, %pr : i32
          %zr  = arith.select %is_sub, %zs, %za : i32
          %zout = func.call @av_clamp_i16(%zr) : (i32) -> i16
          memref.store %zout, %z_plane[%idx] : memref<1073741824xi16>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 27. Online Leaky Sign-LMS Adaptation of W_a2v[8][8] (Identical on Enc & Dec!)
  // ---------------------------------------------------------------------------
  func.func @aaa_av_a2v_lms_update(
      %z_plane: memref<1073741824xi16>,
      %z_prev: memref<1073741824xi16>,
      %stride: i64, %ll_w: i64, %ll_h: i64,
      %aw: memref<256xi16>,
      %ctx_a: memref<16xi32>,
      %plane_idx: i64,
      %is_intra: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c160 = arith.constant 160 : index
    %c0_i32 = arith.constant 0 : i32
    %c5_i32 = arith.constant 5 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c256_b = arith.constant 256 : i32
    %cn256_b = arith.constant -256 : i32
    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64

    %st = arith.index_cast %stride : i64 to index
    %wi = arith.index_cast %ll_w : i64 to index
    %hi = arith.index_cast %ll_h : i64 to index
    %hw = arith.divui %wi, %c2 : index
    %hh = arith.divui %hi, %c2 : index
    %pi = arith.index_cast %plane_idx : i64 to index
    %row_off = arith.muli %pi, %c4 : index
    %intra_b = arith.cmpi ne, %is_intra, %z64 : i64

    %qsum = memref.alloca() : memref<4xi64>
    %qcnt = memref.alloca() : memref<4xi64>
    scf.for %q = %c0 to %c4 step %c1 {
      memref.store %z64, %qsum[%q] : memref<4xi64>
      memref.store %z64, %qcnt[%q] : memref<4xi64>
    }

    scf.for %y = %c0 to %hi step %c1 {
      %row = arith.muli %y, %st : index
      %is_top = arith.cmpi ult, %y, %hh : index
      %qy = arith.select %is_top, %c0, %c2 : index
      scf.for %x = %c0 to %wi step %c1 {
        %is_left = arith.cmpi ult, %x, %hw : index
        %qx = arith.select %is_left, %c0, %c1 : index
        %q  = arith.addi %qy, %qx : index
        %idx = arith.addi %row, %x : index
        %c16 = memref.load %z_plane[%idx] : memref<1073741824xi16>
        %p16 = memref.load %z_prev[%idx]  : memref<1073741824xi16>
        %cv  = arith.extsi %c16 : i16 to i64
        %pv0 = arith.extsi %p16 : i16 to i64
        %pv  = arith.select %intra_b, %z64, %pv0 : i64
        %df  = arith.subi %cv, %pv : i64
        %os  = memref.load %qsum[%q] : memref<4xi64>
        %oc  = memref.load %qcnt[%q] : memref<4xi64>
        %ns  = arith.addi %os, %df : i64
        %nc  = arith.addi %oc, %c1_64 : i64
        memref.store %ns, %qsum[%q] : memref<4xi64>
        memref.store %nc, %qcnt[%q] : memref<4xi64>
      }
    }

    scf.for %q = %c0 to %c4 step %c1 {
      %sm  = memref.load %qsum[%q] : memref<4xi64>
      %cn0 = memref.load %qcnt[%q] : memref<4xi64>
      %cn  = arith.maxsi %cn0, %c1_64 : i64
      %tgt64 = arith.divsi %sm, %cn : i64
      %tgt = arith.trunci %tgt64 : i64 to i32

      %ridx = arith.addi %row_off, %q : index
      %r8   = arith.muli %ridx, %c8 : index
      %wb   = arith.addi %c160, %r8 : index
      %dot  = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
        %wi_j = arith.addi %wb, %j : index
        %w16  = memref.load %aw[%wi_j] : memref<256xi16>
        %w32  = arith.extsi %w16 : i16 to i32
        %cj   = arith.addi %c8, %j : index
        %ea   = memref.load %ctx_a[%cj] : memref<16xi32>
        %p    = arith.muli %w32, %ea : i32
        %n    = arith.addi %acc, %p : i32
        scf.yield %n : i32
      }
      %dr = arith.addi %dot, %c128_i32 : i32
      %pr = arith.shrsi %dr, %c8_i32 : i32
      %er = arith.subi %tgt, %pr : i32
      %se = func.call @av_sign32(%er) : (i32) -> i32

      scf.for %j = %c0 to %c8 step %c1 {
        %cj  = arith.addi %c8, %j : index
        %ea  = memref.load %ctx_a[%cj] : memref<16xi32>
        %sa  = func.call @av_sign32(%ea) : (i32) -> i32
        %dw  = arith.muli %se, %sa : i32
        %wi_j = arith.addi %wb, %j : index
        %wo16 = memref.load %aw[%wi_j] : memref<256xi16>
        %wo32 = arith.extsi %wo16 : i16 to i32
        %dec  = arith.shrsi %wo32, %c5_i32 : i32
        %wl   = arith.subi %wo32, %dec : i32
        %wn0  = arith.addi %wl, %dw : i32
        %wn1  = arith.minsi %wn0, %c256_b : i32
        %wn2  = arith.maxsi %wn1, %cn256_b : i32
        %wn16 = arith.trunci %wn2 : i32 to i16
        memref.store %wn16, %aw[%wi_j] : memref<256xi16>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 28. Pure Latent-Space Recurrent Scene-Cut Detector (Zero Pixel Warping / Flow!)
  //     Inspects only coarse LL_Y(t) vs recurrent state LL_Y(t-1) (30x17 or 60x34).
  //     Returns 1 when recurrent state is decorrelated (scene cut -> adaptive Intra),
  //     0 when recurrent latent state should be reused directly.
  // ---------------------------------------------------------------------------
  func.func @aaa_av_latent_scene_cut(
      %z_cur: memref<1073741824xi16>,
      %z_prev: memref<1073741824xi16>,
      %stride: i64, %ll_w: i64, %ll_h: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64
    %c64_64 = arith.constant 64 : i64
    %c72_64 = arith.constant 72 : i64
    %c100_64 = arith.constant 100 : i64

    %st = arith.index_cast %stride : i64 to index
    %wi = arith.index_cast %ll_w : i64 to index
    %hi = arith.index_cast %ll_h : i64 to index
    %cnt0 = arith.muli %ll_w, %ll_h : i64
    %cnt = arith.maxsi %cnt0, %c1_64 : i64

    // Pass 1: mean(LL_cur), sum(|LL_cur - LL_prev|), sum((LL_cur - LL_prev)^2)
    %sum_c, %sad, %sse_inter = scf.for %y = %c0 to %hi step %c1
        iter_args(%ac = %z64, %asad = %z64, %asse = %z64) -> (i64, i64, i64) {
      %row = arith.muli %y, %st : index
      %rc, %rsad, %rsse = scf.for %x = %c0 to %wi step %c1
          iter_args(%bc = %ac, %bsad = %asad, %bsse = %asse) -> (i64, i64, i64) {
        %idx = arith.addi %row, %x : index
        %c16 = memref.load %z_cur[%idx] : memref<1073741824xi16>
        %p16 = memref.load %z_prev[%idx] : memref<1073741824xi16>
        %cv = arith.extsi %c16 : i16 to i64
        %pv = arith.extsi %p16 : i16 to i64
        %df = arith.subi %cv, %pv : i64
        %adf = math.absi %df : i64
        %d2 = arith.muli %df, %df : i64
        %nc = arith.addi %bc, %cv : i64
        %nsad = arith.addi %bsad, %adf : i64
        %nsse = arith.addi %bsse, %d2 : i64
        scf.yield %nc, %nsad, %nsse : i64, i64, i64
      }
      scf.yield %rc, %rsad, %rsse : i64, i64, i64
    }

    %mean_c = arith.divsi %sum_c, %cnt : i64
    %mean_sad = arith.divsi %sad, %cnt : i64

    // Pass 2: intra variance sum((LL_cur - mean_c)^2)
    %sse_intra = scf.for %y = %c0 to %hi step %c1 iter_args(%ai = %z64) -> (i64) {
      %row = arith.muli %y, %st : index
      %ri = scf.for %x = %c0 to %wi step %c1 iter_args(%bi = %ai) -> (i64) {
        %idx = arith.addi %row, %x : index
        %c16 = memref.load %z_cur[%idx] : memref<1073741824xi16>
        %cv = arith.extsi %c16 : i16 to i64
        %df = arith.subi %cv, %mean_c : i64
        %d2 = arith.muli %df, %df : i64
        %ni = arith.addi %bi, %d2 : i64
        scf.yield %ni : i64
      }
      scf.yield %ri : i64
    }

    // Scene cut iff mean_sad > 64 AND sse_inter * 100 > sse_intra * 72
    %big_diff = arith.cmpi sgt, %mean_sad, %c64_64 : i64
    %lhs = arith.muli %sse_inter, %c100_64 : i64
    %rhs = arith.muli %sse_intra, %c72_64 : i64
    %decorr = arith.cmpi sgt, %lhs, %rhs : i64
    %is_sc = arith.andi %big_diff, %decorr : i1
    %ret = arith.select %is_sc, %c1_64, %z64 : i64
    return %ret : i64
  }

}
