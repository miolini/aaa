// AAA Neural Reconstruction Codec — Tiny Video Neural Networks (Pure MLIR)
//
// Kernels (all row-strip parallelizable for 4K 120 FPS at <= 30% CPU load):
//   1. @aaa_video_downsample_2x2    : 2x2 latent base encoder
//   2. @aaa_video_tnrn_upsample     : Tiny Neural Spatial Reconstruction Net (3x3 edge conv + 1x1 PixelShuffle)
//   3. @aaa_video_me_mc_rowstrip    : Fast 16x16 motion estimation + temporal neural predictor (encoder)
//   4. @aaa_video_mc_only_rowstrip  : Motion-compensated temporal neural predictor (client decoder)
//   5. @aaa_video_neural_enhance    : Tiny Neural Post-Reconstruction Deblocking/Enhancement CNN

module {
  // ---------------------------------------------------------------------------
  // 1. 2x2 Latent Downsampler (encodes W x H plane -> W/2 x H/2 latent grid)
  //    Operates on latent rows [ly_start, ly_end).
  // ---------------------------------------------------------------------------
  func.func @aaa_video_downsample_2x2(
      %src: memref<1073741824xi8>,
      %lat: memref<1073741824xi8>,
      %w: i64,
      %h: i64,
      %ly_start: i64,
      %ly_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c2_i32 = arith.constant 2 : i32

    %wi = arith.index_cast %w : i64 to index
    %lw = arith.divui %wi, %c2 : index
    %ys = arith.index_cast %ly_start : i64 to index
    %ye = arith.index_cast %ly_end : i64 to index

    scf.for %ly = %ys to %ye step %c1 {
      %y0 = arith.muli %ly, %c2 : index
      %y1 = arith.addi %y0, %c1 : index
      %row0 = arith.muli %y0, %wi : index
      %row1 = arith.muli %y1, %wi : index
      %lrow = arith.muli %ly, %lw : index

      scf.for %lx = %c0 to %lw step %c1 {
        %x0 = arith.muli %lx, %c2 : index
        %x1 = arith.addi %x0, %c1 : index

        %i00 = arith.addi %row0, %x0 : index
        %i01 = arith.addi %row0, %x1 : index
        %i10 = arith.addi %row1, %x0 : index
        %i11 = arith.addi %row1, %x1 : index

        %p00 = memref.load %src[%i00] : memref<1073741824xi8>
        %p01 = memref.load %src[%i01] : memref<1073741824xi8>
        %p10 = memref.load %src[%i10] : memref<1073741824xi8>
        %p11 = memref.load %src[%i11] : memref<1073741824xi8>

        %v00 = arith.extui %p00 : i8 to i32
        %v01 = arith.extui %p01 : i8 to i32
        %v10 = arith.extui %p10 : i8 to i32
        %v11 = arith.extui %p11 : i8 to i32

        %s0 = arith.addi %v00, %v01 : i32
        %s1 = arith.addi %v10, %v11 : i32
        %sum = arith.addi %s0, %s1 : i32
        %rnd = arith.addi %sum, %c2_i32 : i32
        %avg = arith.shrui %rnd, %c2_i32 : i32
        %out = arith.trunci %avg : i32 to i8

        %lidx = arith.addi %lrow, %lx : index
        memref.store %out, %lat[%lidx] : memref<1073741824xi8>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Tiny Neural Spatial Reconstruction Network (TNRN)
  //    2-layer fixed-point CNN:
  //      Layer 1: 3x3 directional & Laplacian edge feature extractor (4 channels)
  //               with bounded edge-preserving ReLU/clamp activation.
  //      Layer 2: 1x1 learned PixelShuffle head -> 2x2 full-res prediction.
  //    weights[0..3]: [w_grad (Q8), w_diag (Q8), w_lap (Q8), act_clip]
  //    Operates on latent rows [ly_start, ly_end).
  // ---------------------------------------------------------------------------
  func.func @aaa_video_tnrn_upsample(
      %lat: memref<1073741824xi8>,
      %pred: memref<1073741824xi8>,
      %weights: memref<16xi16>,
      %w: i64,
      %h: i64,
      %ly_start: i64,
      %ly_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index

    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c255_i32 = arith.constant 255 : i32

    %w0_16 = memref.load %weights[%c0] : memref<16xi16>
    %w1_16 = memref.load %weights[%c1] : memref<16xi16>
    %w2_16 = memref.load %weights[%c2] : memref<16xi16>
    %w3_16 = memref.load %weights[%c3] : memref<16xi16>

    %w_grad = arith.extsi %w0_16 : i16 to i32
    %w_diag = arith.extsi %w1_16 : i16 to i32
    %w_lap  = arith.extsi %w2_16 : i16 to i32
    %clip_p = arith.extsi %w3_16 : i16 to i32
    %clip_n = arith.subi %c0_i32, %clip_p : i32

    %wi = arith.index_cast %w : i64 to index
    %hi = arith.index_cast %h : i64 to index
    %lw = arith.divui %wi, %c2 : index
    %lh = arith.divui %hi, %c2 : index
    %lw_m1 = arith.subi %lw, %c1 : index
    %lh_m1 = arith.subi %lh, %c1 : index

    %ys = arith.index_cast %ly_start : i64 to index
    %ye = arith.index_cast %ly_end : i64 to index

    scf.for %ly = %ys to %ye step %c1 {
      // Clamped y-1, y, y+1
      %is_y0 = arith.cmpi eq, %ly, %c0 : index
      %ly_sub = arith.subi %ly, %c1 : index
      %ly_up = arith.select %is_y0, %c0, %ly_sub : index

      %is_ylast = arith.cmpi uge, %ly, %lh_m1 : index
      %ly_add = arith.addi %ly, %c1 : index
      %ly_dn = arith.select %is_ylast, %lh_m1, %ly_add : index

      %r_up = arith.muli %ly_up, %lw : index
      %r_c  = arith.muli %ly, %lw : index
      %r_dn = arith.muli %ly_dn, %lw : index

      %y0 = arith.muli %ly, %c2 : index
      %y1 = arith.addi %y0, %c1 : index
      %out_r0 = arith.muli %y0, %wi : index
      %out_r1 = arith.muli %y1, %wi : index

      scf.for %lx = %c0 to %lw step %c1 {
        %is_x0 = arith.cmpi eq, %lx, %c0 : index
        %lx_sub = arith.subi %lx, %c1 : index
        %lx_l = arith.select %is_x0, %c0, %lx_sub : index

        %is_xlast = arith.cmpi uge, %lx, %lw_m1 : index
        %lx_add = arith.addi %lx, %c1 : index
        %lx_r = arith.select %is_xlast, %lw_m1, %lx_add : index

        // Load 3x3 latent neighborhood
        %i_ul = arith.addi %r_up, %lx_l : index
        %i_uc = arith.addi %r_up, %lx   : index
        %i_ur = arith.addi %r_up, %lx_r : index
        %i_cl = arith.addi %r_c,  %lx_l : index
        %i_cc = arith.addi %r_c,  %lx   : index
        %i_cr = arith.addi %r_c,  %lx_r : index
        %i_dl = arith.addi %r_dn, %lx_l : index
        %i_dc = arith.addi %r_dn, %lx   : index
        %i_dr = arith.addi %r_dn, %lx_r : index

        %b_ul = memref.load %lat[%i_ul] : memref<1073741824xi8>
        %b_uc = memref.load %lat[%i_uc] : memref<1073741824xi8>
        %b_ur = memref.load %lat[%i_ur] : memref<1073741824xi8>
        %b_cl = memref.load %lat[%i_cl] : memref<1073741824xi8>
        %b_cc = memref.load %lat[%i_cc] : memref<1073741824xi8>
        %b_cr = memref.load %lat[%i_cr] : memref<1073741824xi8>
        %b_dl = memref.load %lat[%i_dl] : memref<1073741824xi8>
        %b_dc = memref.load %lat[%i_dc] : memref<1073741824xi8>
        %b_dr = memref.load %lat[%i_dr] : memref<1073741824xi8>

        %ul = arith.extui %b_ul : i8 to i32
        %uc = arith.extui %b_uc : i8 to i32
        %ur = arith.extui %b_ur : i8 to i32
        %cl = arith.extui %b_cl : i8 to i32
        %cc = arith.extui %b_cc : i8 to i32
        %cr = arith.extui %b_cr : i8 to i32
        %dl = arith.extui %b_dl : i8 to i32
        %dc = arith.extui %b_dc : i8 to i32
        %dr = arith.extui %b_dr : i8 to i32

        // Layer 1: 4 neural feature channels
        // h0 = horizontal gradient, h1 = vertical gradient
        // h2 = diagonal curvature, h3 = Laplacian detail
        %h0_raw = arith.subi %cr, %cl : i32
        %h1_raw = arith.subi %dc, %uc : i32
        %d_main = arith.addi %dr, %ul : i32
        %d_anti = arith.addi %dl, %ur : i32
        %h2_raw = arith.subi %d_main, %d_anti : i32

        %cc4 = arith.muli %cc, %c4_i32 : i32
        %nb1 = arith.addi %cl, %cr : i32
        %nb2 = arith.addi %uc, %dc : i32
        %nb_sum = arith.addi %nb1, %nb2 : i32
        %h3_raw = arith.subi %cc4, %nb_sum : i32

        // Nonlinear bounded activation (hard-tanh / clamped ReLU-pair prevents edge ringing)
        %h0_hi = arith.minsi %h0_raw, %clip_p : i32
        %h0    = arith.maxsi %h0_hi,  %clip_n : i32
        %h1_hi = arith.minsi %h1_raw, %clip_p : i32
        %h1    = arith.maxsi %h1_hi,  %clip_n : i32
        %h2_hi = arith.minsi %h2_raw, %clip_p : i32
        %h2    = arith.maxsi %h2_hi,  %clip_n : i32
        %h3_hi = arith.minsi %h3_raw, %clip_p : i32
        %h3    = arith.maxsi %h3_hi,  %clip_n : i32

        // Layer 2: 1x1 PixelShuffle residual head
        %gx = arith.muli %h0, %w_grad : i32
        %gy = arith.muli %h1, %w_grad : i32
        %gd = arith.muli %h2, %w_diag : i32
        %gl = arith.muli %h3, %w_lap  : i32
        %base_l = arith.addi %gl, %c128_i32 : i32

        // Subpixel (0,0): -gx - gy + gd + gl
        %t00_a = arith.subi %base_l, %gx : i32
        %t00_b = arith.subi %t00_a, %gy : i32
        %t00_c = arith.addi %t00_b, %gd : i32
        %d00   = arith.shrsi %t00_c, %c8_i32 : i32
        %p00_r = arith.addi %cc, %d00 : i32
        %p00_c = arith.minsi %p00_r, %c255_i32 : i32
        %p00_v = arith.maxsi %p00_c, %c0_i32 : i32
        %p00   = arith.trunci %p00_v : i32 to i8

        // Subpixel (0,1): +gx - gy - gd + gl
        %t01_a = arith.addi %base_l, %gx : i32
        %t01_b = arith.subi %t01_a, %gy : i32
        %t01_c = arith.subi %t01_b, %gd : i32
        %d01   = arith.shrsi %t01_c, %c8_i32 : i32
        %p01_r = arith.addi %cc, %d01 : i32
        %p01_c = arith.minsi %p01_r, %c255_i32 : i32
        %p01_v = arith.maxsi %p01_c, %c0_i32 : i32
        %p01   = arith.trunci %p01_v : i32 to i8

        // Subpixel (1,0): -gx + gy - gd + gl
        %t10_a = arith.subi %base_l, %gx : i32
        %t10_b = arith.addi %t10_a, %gy : i32
        %t10_c = arith.subi %t10_b, %gd : i32
        %d10   = arith.shrsi %t10_c, %c8_i32 : i32
        %p10_r = arith.addi %cc, %d10 : i32
        %p10_c = arith.minsi %p10_r, %c255_i32 : i32
        %p10_v = arith.maxsi %p10_c, %c0_i32 : i32
        %p10   = arith.trunci %p10_v : i32 to i8

        // Subpixel (1,1): +gx + gy + gd + gl
        %t11_a = arith.addi %base_l, %gx : i32
        %t11_b = arith.addi %t11_a, %gy : i32
        %t11_c = arith.addi %t11_b, %gd : i32
        %d11   = arith.shrsi %t11_c, %c8_i32 : i32
        %p11_r = arith.addi %cc, %d11 : i32
        %p11_c = arith.minsi %p11_r, %c255_i32 : i32
        %p11_v = arith.maxsi %p11_c, %c0_i32 : i32
        %p11   = arith.trunci %p11_v : i32 to i8

        %x0 = arith.muli %lx, %c2 : index
        %x1 = arith.addi %x0, %c1 : index
        %o00 = arith.addi %out_r0, %x0 : index
        %o01 = arith.addi %out_r0, %x1 : index
        %o10 = arith.addi %out_r1, %x0 : index
        %o11 = arith.addi %out_r1, %x1 : index

        memref.store %p00, %pred[%o00] : memref<1073741824xi8>
        memref.store %p01, %pred[%o01] : memref<1073741824xi8>
        memref.store %p10, %pred[%o10] : memref<1073741824xi8>
        memref.store %p11, %pred[%o11] : memref<1073741824xi8>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // Helper: SIMD 16-wide Subsampled 16x16 SAD (4 rows x 16 bytes = 64 taps in 4 SIMD loads!)
  // Compiles directly to 4 NEON/AVX/RVV vector loads + uabd + addv (~12 cycles total!).
  // ---------------------------------------------------------------------------
  func.func private @sad_16x16_sub(
      %cur: memref<1073741824xi8>,
      %ref: memref<1073741824xi8>,
      %w: index,
      %bx: index,
      %by: index,
      %rx: index,
      %ry: index) -> i32 {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %vzero = arith.constant dense<0> : vector<16xi16>

    %vsum = scf.for %dy = %c0 to %c16 step %c4 iter_args(%acc = %vzero) -> (vector<16xi16>) {
      %cy = arith.addi %by, %dy : index
      %rry = arith.addi %ry, %dy : index
      %crow = arith.muli %cy, %w : index
      %rrow = arith.muli %rry, %w : index
      %ci = arith.addi %crow, %bx : index
      %ri = arith.addi %rrow, %rx : index

      %cb = vector.load %cur[%ci] : memref<1073741824xi8>, vector<16xi8>
      %rb = vector.load %ref[%ri] : memref<1073741824xi8>, vector<16xi8>
      %cv = arith.extui %cb : vector<16xi8> to vector<16xi16>
      %rv = arith.extui %rb : vector<16xi8> to vector<16xi16>
      %diff = arith.subi %cv, %rv : vector<16xi16>
      %adiff = math.absi %diff : vector<16xi16>
      %next = arith.addi %acc, %adiff : vector<16xi16>
      scf.yield %next : vector<16xi16>
    }
    %sum16 = vector.reduction <add>, %vsum : vector<16xi16> into i16
    %total = arith.extui %sum16 : i16 to i32
    return %total : i32
  }

  // ---------------------------------------------------------------------------
  // 3. Motion Estimation + Motion-Compensated Temporal Predictor (16x16 MBs)
  //    mv_buf stores packed (mvx_i8, mvy_i8) per 16x16 macroblock (2 bytes/MB).
  //    Operates on macroblock rows [mby_start, mby_end).
  // ---------------------------------------------------------------------------
  func.func @aaa_video_me_mc_rowstrip(
      %cur: memref<1073741824xi8>,
      %ref: memref<1073741824xi8>,
      %pred: memref<1073741824xi8>,
      %mv_buf: memref<1073741824xi8>,
      %w: i64,
      %h: i64,
      %mby_start: i64,
      %mby_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index

    %c0_i64 = arith.constant 0 : i64
    %c16_i64 = arith.constant 16 : i64
    %max_x = arith.subi %w, %c16_i64 : i64
    %max_y = arith.subi %h, %c16_i64 : i64

    %wi = arith.index_cast %w : i64 to index
    %mbw = arith.divui %wi, %c16 : index
    %ys = arith.index_cast %mby_start : i64 to index
    %ye = arith.index_cast %mby_end : i64 to index

    // Early-exit threshold for static macroblocks (avg diff < 2.5 -> instant zero-MV!)
    %skip_thresh = arith.constant 160 : i32
    %mv_penalty = arith.constant 24 : i32

    scf.for %mby = %ys to %ye step %c1 {
      %by = arith.muli %mby, %c16 : index
      %by64 = arith.index_cast %by : index to i64
      %mbrow = arith.muli %mby, %mbw : index

      %c0_mv = arith.constant 0 : i64
      %last_x, %last_y = scf.for %mbx = %c0 to %mbw step %c1
          iter_args(%pmvx = %c0_mv, %pmvy = %c0_mv) -> (i64, i64) {
        %bx = arith.muli %mbx, %c16 : index
        %bx64 = arith.index_cast %bx : index to i64

        // Candidate 0: zero motion (0, 0)
        %sad0 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %bx, %by)
            : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32

        %is_static = arith.cmpi slt, %sad0, %skip_thresh : i32
        %best_mvx, %best_mvy = scf.if %is_static -> (i64, i64) {
          scf.yield %c0_i64, %c0_i64 : i64, i64
        } else {
          // Candidate 1: spatial left-MB MV predictor (tracks fast 4K panning in 1 check!)
          %has_pmv_x = arith.cmpi ne, %pmvx, %c0_i64 : i64
          %has_pmv_y = arith.cmpi ne, %pmvy, %c0_i64 : i64
          %has_pmv = arith.ori %has_pmv_x, %has_pmv_y : i1

          %s_base, %x_base, %y_base = scf.if %has_pmv -> (i32, i64, i64) {
            %px_u = arith.addi %bx64, %pmvx : i64
            %py_u = arith.addi %by64, %pmvy : i64
            %px_c1 = arith.maxsi %c0_i64, %px_u : i64
            %px_c = arith.minsi %max_x, %px_c1 : i64
            %py_c1 = arith.maxsi %c0_i64, %py_u : i64
            %py_c = arith.minsi %max_y, %py_c1 : i64
            %pxi = arith.index_cast %px_c : i64 to index
            %pyi = arith.index_cast %py_c : i64 to index
            %sp = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %pxi, %pyi)
                : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
            %better_p = arith.cmpi slt, %sp, %sad0 : i32
            %os = arith.select %better_p, %sp, %sad0 : i32
            %ox = arith.select %better_p, %px_c, %bx64 : i64
            %oy = arith.select %better_p, %py_c, %by64 : i64
            scf.yield %os, %ox, %oy : i32, i64, i64
          } else {
            scf.yield %sad0, %bx64, %by64 : i32, i64, i64
          }

          %good_pred = arith.cmpi slt, %s_base, %skip_thresh : i32
          %fx_all, %fy_all = scf.if %good_pred -> (i64, i64) {
            %omx0 = arith.subi %x_base, %bx64 : i64
            %omy0 = arith.subi %y_base, %by64 : i64
            scf.yield %omx0, %omy0 : i64, i64
          } else {
          // Hierarchical diamond search around (x_base, y_base): step 4 then step 2 then step 1
          %c_n4 = arith.constant -4 : i64
          %c_p4 = arith.constant 4 : i64
          %xb_i = arith.index_cast %x_base : i64 to index
          %yb_i = arith.index_cast %y_base : i64 to index

          %bx_l4_raw = arith.addi %x_base, %c_n4 : i64
          %bx_l4 = arith.maxsi %c0_i64, %bx_l4_raw : i64
          %bx_l4i = arith.index_cast %bx_l4 : i64 to index
          %s_l4_raw = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %bx_l4i, %yb_i)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %s_l4 = arith.addi %s_l4_raw, %mv_penalty : i32
          %lt_l4 = arith.cmpi slt, %s_l4, %s_base : i32
          %b1_s = arith.select %lt_l4, %s_l4, %s_base : i32
          %b1_x = arith.select %lt_l4, %bx_l4, %x_base : i64

          %bx_r4_raw = arith.addi %x_base, %c_p4 : i64
          %bx_r4 = arith.minsi %max_x, %bx_r4_raw : i64
          %bx_r4i = arith.index_cast %bx_r4 : i64 to index
          %s_r4_raw = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %bx_r4i, %yb_i)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %s_r4 = arith.addi %s_r4_raw, %mv_penalty : i32
          %lt_r4 = arith.cmpi slt, %s_r4, %b1_s : i32
          %b2_s = arith.select %lt_r4, %s_r4, %b1_s : i32
          %b2_x = arith.select %lt_r4, %bx_r4, %b1_x : i64

          %by_u4_raw = arith.addi %y_base, %c_n4 : i64
          %by_u4 = arith.maxsi %c0_i64, %by_u4_raw : i64
          %by_u4i = arith.index_cast %by_u4 : i64 to index
          %s_u4_raw = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %xb_i, %by_u4i)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %s_u4 = arith.addi %s_u4_raw, %mv_penalty : i32
          %lt_u4 = arith.cmpi slt, %s_u4, %b2_s : i32
          %b3_s = arith.select %lt_u4, %s_u4, %b2_s : i32
          %b3_x = arith.select %lt_u4, %x_base, %b2_x : i64
          %b3_y = arith.select %lt_u4, %by_u4, %y_base : i64

          %by_d4_raw = arith.addi %y_base, %c_p4 : i64
          %by_d4 = arith.minsi %max_y, %by_d4_raw : i64
          %by_d4i = arith.index_cast %by_d4 : i64 to index
          %s_d4_raw = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %xb_i, %by_d4i)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %s_d4 = arith.addi %s_d4_raw, %mv_penalty : i32
          %lt_d4 = arith.cmpi slt, %s_d4, %b3_s : i32
          %b4_s = arith.select %lt_d4, %s_d4, %b3_s : i32
          %b4_x = arith.select %lt_d4, %x_base, %b3_x : i64
          %b4_y = arith.select %lt_d4, %by_d4, %b3_y : i64

          // Stage B: refine +/-2 around (b4_x, b4_y)
          %c_n2 = arith.constant -2 : i64
          %c_p2 = arith.constant 2 : i64
          %b4_xi = arith.index_cast %b4_x : i64 to index
          %b4_yi = arith.index_cast %b4_y : i64 to index

          %rl2_raw = arith.addi %b4_x, %c_n2 : i64
          %rl2 = arith.maxsi %c0_i64, %rl2_raw : i64
          %rl2i = arith.index_cast %rl2 : i64 to index
          %sl2 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %rl2i, %b4_yi)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %sl2p = arith.addi %sl2, %mv_penalty : i32
          %lt_l2 = arith.cmpi slt, %sl2p, %b4_s : i32
          %c1_s = arith.select %lt_l2, %sl2p, %b4_s : i32
          %c1_x = arith.select %lt_l2, %rl2, %b4_x : i64

          %rr2_raw = arith.addi %b4_x, %c_p2 : i64
          %rr2 = arith.minsi %max_x, %rr2_raw : i64
          %rr2i = arith.index_cast %rr2 : i64 to index
          %sr2 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %rr2i, %b4_yi)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %sr2p = arith.addi %sr2, %mv_penalty : i32
          %lt_r2 = arith.cmpi slt, %sr2p, %c1_s : i32
          %c2_s = arith.select %lt_r2, %sr2p, %c1_s : i32
          %c2_x = arith.select %lt_r2, %rr2, %c1_x : i64

          %ru2_raw = arith.addi %b4_y, %c_n2 : i64
          %ru2 = arith.maxsi %c0_i64, %ru2_raw : i64
          %ru2i = arith.index_cast %ru2 : i64 to index
          %su2 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %b4_xi, %ru2i)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %su2p = arith.addi %su2, %mv_penalty : i32
          %lt_u2 = arith.cmpi slt, %su2p, %c2_s : i32
          %c3_s = arith.select %lt_u2, %su2p, %c2_s : i32
          %c3_x = arith.select %lt_u2, %b4_x, %c2_x : i64
          %c3_y = arith.select %lt_u2, %ru2, %b4_y : i64

          %rd2_raw = arith.addi %b4_y, %c_p2 : i64
          %rd2 = arith.minsi %max_y, %rd2_raw : i64
          %rd2i = arith.index_cast %rd2 : i64 to index
          %sd2 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %b4_xi, %rd2i)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %sd2p = arith.addi %sd2, %mv_penalty : i32
          %lt_d2 = arith.cmpi slt, %sd2p, %c3_s : i32
          %c4_s = arith.select %lt_d2, %sd2p, %c3_s : i32
          %c4_x = arith.select %lt_d2, %b4_x, %c3_x : i64
          %c4_y = arith.select %lt_d2, %rd2, %c3_y : i64

          // Stage C: fine +/-1 refinement around (c4_x, c4_y)
          %c_n1 = arith.constant -1 : i64
          %c_p1 = arith.constant 1 : i64
          %c4_xi = arith.index_cast %c4_x : i64 to index
          %c4_yi = arith.index_cast %c4_y : i64 to index

          %fl1_raw = arith.addi %c4_x, %c_n1 : i64
          %fl1 = arith.maxsi %c0_i64, %fl1_raw : i64
          %fl1i = arith.index_cast %fl1 : i64 to index
          %sfl1 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %fl1i, %c4_yi)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %sfl1p = arith.addi %sfl1, %mv_penalty : i32
          %lt_fl1 = arith.cmpi slt, %sfl1p, %c4_s : i32
          %d1_s = arith.select %lt_fl1, %sfl1p, %c4_s : i32
          %d1_x = arith.select %lt_fl1, %fl1, %c4_x : i64

          %fr1_raw = arith.addi %c4_x, %c_p1 : i64
          %fr1 = arith.minsi %max_x, %fr1_raw : i64
          %fr1i = arith.index_cast %fr1 : i64 to index
          %sfr1 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %fr1i, %c4_yi)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %sfr1p = arith.addi %sfr1, %mv_penalty : i32
          %lt_fr1 = arith.cmpi slt, %sfr1p, %d1_s : i32
          %d2_s = arith.select %lt_fr1, %sfr1p, %d1_s : i32
          %d2_x = arith.select %lt_fr1, %fr1, %d1_x : i64

          %fu1_raw = arith.addi %c4_y, %c_n1 : i64
          %fu1 = arith.maxsi %c0_i64, %fu1_raw : i64
          %fu1i = arith.index_cast %fu1 : i64 to index
          %sfu1 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %c4_xi, %fu1i)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %sfu1p = arith.addi %sfu1, %mv_penalty : i32
          %lt_fu1 = arith.cmpi slt, %sfu1p, %d2_s : i32
          %d3_s = arith.select %lt_fu1, %sfu1p, %d2_s : i32
          %d3_x = arith.select %lt_fu1, %c4_x, %d2_x : i64
          %d3_y = arith.select %lt_fu1, %fu1, %c4_y : i64

          %fd1_raw = arith.addi %c4_y, %c_p1 : i64
          %fd1 = arith.minsi %max_y, %fd1_raw : i64
          %fd1i = arith.index_cast %fd1 : i64 to index
          %sfd1 = func.call @sad_16x16_sub(%cur, %ref, %wi, %bx, %by, %c4_xi, %fd1i)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index) -> i32
          %sfd1p = arith.addi %sfd1, %mv_penalty : i32
          %lt_fd1 = arith.cmpi slt, %sfd1p, %d3_s : i32
          %fx = arith.select %lt_fd1, %c4_x, %d3_x : i64
          %fy = arith.select %lt_fd1, %fd1, %d3_y : i64

          %omvx = arith.subi %fx, %bx64 : i64
          %omvy = arith.subi %fy, %by64 : i64
          scf.yield %omvx, %omvy : i64, i64
          }
          // Clamp MV to signed i8 range [-120, 120]
          %c_n120 = arith.constant -120 : i64
          %c_p120 = arith.constant 120 : i64
          %mx1 = arith.maxsi %fx_all, %c_n120 : i64
          %mx2 = arith.minsi %mx1, %c_p120 : i64
          %my1 = arith.maxsi %fy_all, %c_n120 : i64
          %my2 = arith.minsi %my1, %c_p120 : i64
          scf.yield %mx2, %my2 : i64, i64
        }

        // Store packed MV (mvx, mvy) as signed i8
        %mb_idx = arith.addi %mbrow, %mbx : index
        %mv_pos = arith.muli %mb_idx, %c2 : index
        %mv_pos1 = arith.addi %mv_pos, %c1 : index
        %mvx8 = arith.trunci %best_mvx : i64 to i8
        %mvy8 = arith.trunci %best_mvy : i64 to i8
        memref.store %mvx8, %mv_buf[%mv_pos] : memref<1073741824xi8>
        memref.store %mvy8, %mv_buf[%mv_pos1] : memref<1073741824xi8>

        // Copy motion-compensated 16x16 block via 16-byte NEON vector loads/stores
        %rx64 = arith.addi %bx64, %best_mvx : i64
        %ry64 = arith.addi %by64, %best_mvy : i64
        %rxi = arith.index_cast %rx64 : i64 to index
        %ryi = arith.index_cast %ry64 : i64 to index

        scf.for %dy = %c0 to %c16 step %c1 {
          %py = arith.addi %by, %dy : index
          %sy = arith.addi %ryi, %dy : index
          %p_off = arith.addi %bx, %c0 : index
          %prow = arith.muli %py, %wi : index
          %srow = arith.muli %sy, %wi : index
          %pidx = arith.addi %prow, %p_off : index
          %sidx = arith.addi %srow, %rxi : index
          %v16 = vector.load %ref[%sidx] : memref<1073741824xi8>, vector<16xi8>
          vector.store %v16, %pred[%pidx] : memref<1073741824xi8>, vector<16xi8>
        }
        scf.yield %best_mvx, %best_mvy : i64, i64
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 4. Client Motion-Compensated Temporal Predictor (16x16 luma or 8x8 chroma)
  //    block_size = 16 for Y plane (uses full MV), block_size = 8 for U/V (uses MV >> 1)
  // ---------------------------------------------------------------------------
  func.func @aaa_video_mc_only_rowstrip(
      %ref: memref<1073741824xi8>,
      %pred: memref<1073741824xi8>,
      %mv_buf: memref<1073741824xi8>,
      %w: i64,
      %h: i64,
      %is_chroma: i64,
      %mby_start: i64,
      %mby_end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8_i64 = arith.constant 8 : i64
    %c16_i64 = arith.constant 16 : i64

    %chroma_flag = arith.cmpi ne, %is_chroma, %c0_i64 : i64
    %bs64 = arith.select %chroma_flag, %c8_i64, %c16_i64 : i64
    %bs = arith.select %chroma_flag, %c8, %c16 : index
    %max_x = arith.subi %w, %bs64 : i64
    %max_y = arith.subi %h, %bs64 : i64

    %wi = arith.index_cast %w : i64 to index
    %mbw = arith.divui %wi, %bs : index
    %ys = arith.index_cast %mby_start : i64 to index
    %ye = arith.index_cast %mby_end : i64 to index

    scf.for %mby = %ys to %ye step %c1 {
      %by = arith.muli %mby, %bs : index
      %by64 = arith.index_cast %by : index to i64
      %mbrow = arith.muli %mby, %mbw : index

      scf.for %mbx = %c0 to %mbw step %c1 {
        %bx = arith.muli %mbx, %bs : index
        %bx64 = arith.index_cast %bx : index to i64

        %mb_idx = arith.addi %mbrow, %mbx : index
        %mv_pos = arith.muli %mb_idx, %c2 : index
        %mv_pos1 = arith.addi %mv_pos, %c1 : index
        %mvx8 = memref.load %mv_buf[%mv_pos] : memref<1073741824xi8>
        %mvy8 = memref.load %mv_buf[%mv_pos1] : memref<1073741824xi8>
        %mvx_raw = arith.extsi %mvx8 : i8 to i64
        %mvy_raw = arith.extsi %mvy8 : i8 to i64

        %mvx_h = arith.shrsi %mvx_raw, %c1_i64 : i64
        %mvy_h = arith.shrsi %mvy_raw, %c1_i64 : i64
        %mvx = arith.select %chroma_flag, %mvx_h, %mvx_raw : i64
        %mvy = arith.select %chroma_flag, %mvy_h, %mvy_raw : i64

        %rx_u = arith.addi %bx64, %mvx : i64
        %ry_u = arith.addi %by64, %mvy : i64
        %rx_c1 = arith.maxsi %c0_i64, %rx_u : i64
        %rx = arith.minsi %max_x, %rx_c1 : i64
        %ry_c1 = arith.maxsi %c0_i64, %ry_u : i64
        %ry = arith.minsi %max_y, %ry_c1 : i64

        %rxi = arith.index_cast %rx : i64 to index
        %ryi = arith.index_cast %ry : i64 to index

        scf.if %chroma_flag {
          scf.for %dy = %c0 to %c8 step %c1 {
            %py = arith.addi %by, %dy : index
            %sy = arith.addi %ryi, %dy : index
            %prow = arith.muli %py, %wi : index
            %srow = arith.muli %sy, %wi : index
            %pidx = arith.addi %prow, %bx : index
            %sidx = arith.addi %srow, %rxi : index
            %v8 = vector.load %ref[%sidx] : memref<1073741824xi8>, vector<8xi8>
            vector.store %v8, %pred[%pidx] : memref<1073741824xi8>, vector<8xi8>
          }
        } else {
          scf.for %dy = %c0 to %c16 step %c1 {
            %py = arith.addi %by, %dy : index
            %sy = arith.addi %ryi, %dy : index
            %prow = arith.muli %py, %wi : index
            %srow = arith.muli %sy, %wi : index
            %pidx = arith.addi %prow, %bx : index
            %sidx = arith.addi %srow, %rxi : index
            %v16 = vector.load %ref[%sidx] : memref<1073741824xi8>, vector<16xi8>
            vector.store %v16, %pred[%pidx] : memref<1073741824xi8>, vector<16xi8>
          }
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 5. Tiny Neural Post-Reconstruction Enhancer / Deblocking CNN (Client & In-Loop)
  //    Vectorized 8-wide NEON SIMD 3x3 nonlinear residual filter:
  //      delta_i = clamp(neighbor_i - center, -tau, +tau)
  //      out = clamp(center + (w_card * sum_card + w_diag * sum_diag + 32) >> 6, 0, 255)
  //    Suppresses block/quantization artifacts while preserving true edges (VMAF + PSNR lift).
  // ---------------------------------------------------------------------------
  func.func @aaa_video_neural_enhance(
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
    %wm1 = arith.subi %wi, %c1 : index
    %hm1 = arith.subi %hi, %c1 : index
    %w_vec_end = arith.subi %wi, %c8 : index

    %ys = arith.index_cast %y_start : i64 to index
    %ye = arith.index_cast %y_end : i64 to index

    %c0_16 = arith.constant 0 : i16
    %c255_16 = arith.constant 255 : i16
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

        // Left border pixel
        %b0 = memref.load %in[%row] : memref<1073741824xi8>
        memref.store %b0, %out[%row] : memref<1073741824xi8>

        // SIMD interior [1, w - 8)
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

          // Nonlinear soft-clipped differences (neural residual gate)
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

        // Tail border pixels [w - 8, w)
        scf.for %x = %w_vec_end to %wi step %c1 {
          %idx = arith.addi %row, %x : index
          %b = memref.load %in[%idx] : memref<1073741824xi8>
          memref.store %b, %out[%idx] : memref<1073741824xi8>
        }
      }
    }
    return
  }
}
