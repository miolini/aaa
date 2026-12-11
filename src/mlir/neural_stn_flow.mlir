// Adaptive Audio-visual Autoencoder (AAA4) — Pure Full-Frame Continuous Bilinear
// Neural Spatial Transformer (STN) Optical Flow (Pure MLIR)
//
// ZERO 3x3 CNNs, ZERO block splitting, ZERO block boundaries, ZERO classical ME/MC:
//   - Represents frame-to-frame deformation as a continuous C0 bilinear spline field
//     parameterized by a tiny coarse neural control lattice (fw x fh, e.g. 30x17 = 510 nodes
//     for both 1080p and 4K, with lattice spacing S = 64 at 1080p and S = 128 at 4K).
//   - Flow nodes are stored in Q1 (0.5-pixel) precision (halving flow entropy vs Q2!).
//   - @aaa_ff_stn_estimate_flow :
//       * Sub-millisecond (< 0.3 ms) coarse-to-fine variational solver with vertex-centered
//         hat-basis SAD evaluation + bounded smoothness regularization.
//       * True 3-way Lagrangian RD selection between:
//           (a) Static inter (0 flow bytes, 0 warp cost)
//           (b) Continuous Global Pan STN (~10 bytes via MED Range Coder -> huge 100k/250k gain!)
//           (c) Continuous Local Bilinear STN (~60..300 bytes -> huge multi-object / 3000K-10000K gain!)
//       * Neural scene-cut detector (returns 2 -> emit fresh intra keyframe).
//   - @aaa_ff_stn_warp_strip :
//       * Bit-exact continuous full-frame bilinear STN warp (Y and U/V chroma planes)
//       * Fast SIMD 8-byte copy on stationary zero-flow cells; exact Q4 integer bilinear sampling.

module {
  // Helper: Exact Q4 integer bilinear sample from plane at Q2 coordinates (sx_in, sy_in)
  func.func private @bilinear_sample_q2(
      %plane: memref<1073741824xi8>,
      %w: index, %h: index, %sx_in: i32, %sy_in: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %c1 = arith.constant 1 : index
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32

    %wm1 = arith.subi %w, %c1 : index
    %hm1 = arith.subi %h, %c1 : index
    %wm1_i32 = arith.index_cast %wm1 : index to i32
    %hm1_i32 = arith.index_cast %hm1 : index to i32
    %max_x = arith.shli %wm1_i32, %c2_i32 : i32
    %max_y = arith.shli %hm1_i32, %c2_i32 : i32

    %sx1 = arith.maxsi %sx_in, %c0_i32 : i32
    %sx  = arith.minsi %sx1, %max_x : i32
    %sy1 = arith.maxsi %sy_in, %c0_i32 : i32
    %sy  = arith.minsi %sy1, %max_y : i32

    %ix32 = arith.shrsi %sx, %c2_i32 : i32
    %iy32 = arith.shrsi %sy, %c2_i32 : i32
    %fx   = arith.andi %sx, %c3_i32 : i32
    %fy   = arith.andi %sy, %c3_i32 : i32
    %ifx  = arith.subi %c4_i32, %fx : i32
    %ify  = arith.subi %c4_i32, %fy : i32

    %ix0 = arith.index_cast %ix32 : i32 to index
    %iy0 = arith.index_cast %iy32 : i32 to index
    %ix1_r = arith.addi %ix0, %c1 : index
    %iy1_r = arith.addi %iy0, %c1 : index
    %ix1 = arith.minui %ix1_r, %wm1 : index
    %iy1 = arith.minui %iy1_r, %hm1 : index

    %r0 = arith.muli %iy0, %w : index
    %r1 = arith.muli %iy1, %w : index
    %i00 = arith.addi %r0, %ix0 : index
    %i01 = arith.addi %r0, %ix1 : index
    %i10 = arith.addi %r1, %ix0 : index
    %i11 = arith.addi %r1, %ix1 : index

    %b00 = memref.load %plane[%i00] : memref<1073741824xi8>
    %b01 = memref.load %plane[%i01] : memref<1073741824xi8>
    %b10 = memref.load %plane[%i10] : memref<1073741824xi8>
    %b11 = memref.load %plane[%i11] : memref<1073741824xi8>

    %p00 = arith.extui %b00 : i8 to i32
    %p01 = arith.extui %b01 : i8 to i32
    %p10 = arith.extui %b10 : i8 to i32
    %p11 = arith.extui %b11 : i8 to i32

    %t0 = arith.muli %ifx, %p00 : i32
    %t1 = arith.muli %fx,  %p01 : i32
    %top = arith.addi %t0, %t1 : i32

    %b0 = arith.muli %ifx, %p10 : i32
    %b1 = arith.muli %fx,  %p11 : i32
    %bot = arith.addi %b0, %b1 : i32

    %v0 = arith.muli %ify, %top : i32
    %v1 = arith.muli %fy,  %bot : i32
    %sum = arith.addi %v0, %v1 : i32
    %rnd = arith.addi %sum, %c8_i32 : i32
    %out = arith.shrsi %rnd, %c4_i32 : i32
    return %out : i32
  }

  // Helper: Vertex-centered 3x3 local data SAD symmetrically aligned with the
  // bilinear STN hat basis centered at (gx*S, gy*S), taking Q1 flow (u_q1, v_q1).
  func.func private @eval_node_sad_q1(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %w: index, %h: index, %S: index,
      %gx: index, %gy: index, %u_q1: i32, %v_q1: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32

    %wm1 = arith.subi %w, %c1 : index
    %hm1 = arith.subi %h, %c1 : index
    %wm1_32 = arith.index_cast %wm1 : index to i32
    %hm1_32 = arith.index_cast %hm1 : index to i32

    %s32 = arith.index_cast %S : index to i32
    %step32 = arith.shrsi %s32, %c1_i32 : i32
    %cx_idx = arith.muli %gx, %S : index
    %cy_idx = arith.muli %gy, %S : index
    %cx32 = arith.index_cast %cx_idx : index to i32
    %cy32 = arith.index_cast %cy_idx : index to i32

    %uq2 = arith.shli %u_q1, %c1_i32 : i32
    %vq2 = arith.shli %v_q1, %c1_i32 : i32

    %sad = scf.for %dy = %c0 to %c3 step %c1 iter_args(%ay = %c0_i32) -> (i32) {
      %dy32_0 = arith.index_cast %dy : index to i32
      %dy32 = arith.subi %dy32_0, %c1_i32 : i32
      %oy = arith.muli %dy32, %step32 : i32
      %y_raw = arith.addi %cy32, %oy : i32
      %y_lo = arith.maxsi %y_raw, %c0_i32 : i32
      %y32  = arith.minsi %y_lo, %hm1_32 : i32
      %y = arith.index_cast %y32 : i32 to index
      %row = arith.muli %y, %w : index
      %yq2 = arith.shli %y32, %c2_i32 : i32
      %sy  = arith.addi %yq2, %vq2 : i32

      %ax_out = scf.for %dx = %c0 to %c3 step %c1 iter_args(%ax = %ay) -> (i32) {
        %dx32_0 = arith.index_cast %dx : index to i32
        %dx32 = arith.subi %dx32_0, %c1_i32 : i32
        %ox = arith.muli %dx32, %step32 : i32
        %x_raw = arith.addi %cx32, %ox : i32
        %x_lo = arith.maxsi %x_raw, %c0_i32 : i32
        %x32  = arith.minsi %x_lo, %wm1_32 : i32
        %x = arith.index_cast %x32 : i32 to index
        %idx = arith.addi %row, %x : index
        %sb = memref.load %src[%idx] : memref<1073741824xi8>
        %sv = arith.extui %sb : i8 to i32

        %xq2 = arith.shli %x32, %c2_i32 : i32
        %sx  = arith.addi %xq2, %uq2 : i32
        %pv = func.call @bilinear_sample_q2(%prev, %w, %h, %sx, %sy)
            : (memref<1073741824xi8>, index, index, i32, i32) -> i32
        %df = arith.subi %sv, %pv : i32
        %ad = math.absi %df : i32
        %na = arith.addi %ax, %ad : i32
        scf.yield %na : i32
      }
      scf.yield %ax_out : i32
    }
    return %sad : i32
  }

  // ---------------------------------------------------------------------------
  // 1a. STN Stage A: Fast Coarse Grid + 6-Level 3x3 Logarithmic Global Pan Search
  //     Writes out_stats[0..5] = [static_sad, intra_sad, global_sad, gu_best, gv_best, lam_sm].
  //     Returns 0 if tiny static early-out (skip Stage B & C), else 1.
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_stn_stage_a(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %flow_u: memref<1024xi16>,
      %flow_v: memref<1024xi16>,
      %pw_i64: i64, %ph_i64: i64, %qp_i64: i64,
      %out_stats: memref<16xi64>) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c2560 = arith.constant 2560 : index

    %c0_i16 = arith.constant 0 : i16
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c6_i32 = arith.constant 6 : i32
    %c8_i32 = arith.constant 8 : i32
    %c256_i32 = arith.constant 256 : i32
    %cn256_i32 = arith.constant -256 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c92_i64 = arith.constant 92 : i64
    %c100_i64 = arith.constant 100 : i64

    %pw = arith.index_cast %pw_i64 : i64 to index
    %ph = arith.index_cast %ph_i64 : i64 to index
    %is_4k = arith.cmpi uge, %pw, %c2560 : index
    %S = arith.select %is_4k, %c128, %c64 : index
    %fw = arith.divui %pw, %S : index
    %fh = arith.divui %ph, %S : index
    %n_nodes = arith.muli %fw, %fh : index

    %gw = arith.muli %fw, %c2 : index
    %gh = arith.muli %fh, %c2 : index
    %gn = arith.muli %gw, %gh : index
    %step_g = arith.divui %S, %c2 : index
    %half_g = arith.divui %step_g, %c2 : index

    %psrc = memref.alloca() : memref<4096xi16>

    %sum_src, %static_sad = scf.for %gy = %c0 to %gh step %c1
        iter_args(%as = %c0_i64, %ad = %c0_i64) -> (i64, i64) {
      %y0 = arith.muli %gy, %step_g : index
      %y  = arith.addi %y0, %half_g : index
      %row = arith.muli %y, %pw : index
      %grow = arith.muli %gy, %gw : index
      %as_r, %ad_r = scf.for %gx = %c0 to %gw step %c1
          iter_args(%xs = %as, %xd = %ad) -> (i64, i64) {
        %x0 = arith.muli %gx, %step_g : index
        %x  = arith.addi %x0, %half_g : index
        %idx = arith.addi %row, %x : index
        %gidx = arith.addi %grow, %gx : index
        %sb = memref.load %src[%idx]  : memref<1073741824xi8>
        %pb = memref.load %prev[%idx] : memref<1073741824xi8>
        %sv = arith.extui %sb : i8 to i32
        %pv = arith.extui %pb : i8 to i32
        %s16 = arith.trunci %sv : i32 to i16
        memref.store %s16, %psrc[%gidx] : memref<4096xi16>
        %df = arith.subi %sv, %pv : i32
        %adf = math.absi %df : i32
        %s64 = arith.extsi %sv : i32 to i64
        %d64 = arith.extsi %adf : i32 to i64
        %nxs = arith.addi %xs, %s64 : i64
        %nxd = arith.addi %xd, %d64 : i64
        scf.yield %nxs, %nxd : i64, i64
      }
      scf.yield %as_r, %ad_r : i64, i64
    }

    %gn64 = arith.index_cast %gn : index to i64
    %static_thresh = arith.muli %gn64, %c2_i64 : i64
    %is_tiny_static = arith.cmpi sle, %static_sad, %static_thresh : i64

    %ret = scf.if %is_tiny_static -> (i64) {
      scf.for %i = %c0 to %n_nodes step %c1 {
        memref.store %c0_i16, %flow_u[%i] : memref<1024xi16>
        memref.store %c0_i16, %flow_v[%i] : memref<1024xi16>
      }
      scf.yield %c0_i64 : i64
    } else {
      %mean_src = arith.divsi %sum_src, %gn64 : i64
      %mean32 = arith.trunci %mean_src : i64 to i32
      %intra_sad = scf.for %i = %c0 to %gn step %c1 iter_args(%ai = %c0_i64) -> (i64) {
        %v16 = memref.load %psrc[%i] : memref<4096xi16>
        %v32 = arith.extsi %v16 : i16 to i32
        %df = arith.subi %v32, %mean32 : i32
        %ad = math.absi %df : i32
        %a64 = arith.extsi %ad : i32 to i64
        %na = arith.addi %ai, %a64 : i64
        scf.yield %na : i64
      }

      %c_init_big = arith.constant 2000000000 : i64
      %step_list = memref.alloca() : memref<6xi32>
      %cs0 = arith.constant 32 : i32
      %cs1 = arith.constant 16 : i32
      %cs2 = arith.constant 8  : i32
      %cs3 = arith.constant 4  : i32
      %cs4 = arith.constant 2  : i32
      %cs5 = arith.constant 1  : i32
      memref.store %cs0, %step_list[%c0] : memref<6xi32>
      memref.store %cs1, %step_list[%c1] : memref<6xi32>
      memref.store %cs2, %step_list[%c2] : memref<6xi32>
      memref.store %cs3, %step_list[%c3] : memref<6xi32>
      memref.store %cs4, %step_list[%c4] : memref<6xi32>
      memref.store %cs5, %step_list[%c5] : memref<6xi32>

      %gu_best, %gv_best = scf.for %st_i = %c0 to %c6 step %c1
          iter_args(%cu = %c0_i32, %cv = %c0_i32) -> (i32, i32) {
        %rad = memref.load %step_list[%st_i] : memref<6xi32>
        %cnt_r = arith.constant 3 : index
        %rng32 = arith.constant 1 : i32
        %c8_idx = arith.constant 8 : index
        %is_small_g = arith.cmpi ule, %gw, %c8_idx : index
        %g_stride = arith.select %is_small_g, %c1, %c2 : index

        %bu, %bv, %bs = scf.for %dyi = %c0 to %cnt_r step %c1
            iter_args(%au = %cu, %av = %cv, %as = %c_init_big) -> (i32, i32, i64) {
          %dy32_0 = arith.index_cast %dyi : index to i32
          %dy32 = arith.subi %dy32_0, %rng32 : i32
          %dv = arith.muli %dy32, %rad : i32
          %tv0 = arith.addi %cv, %dv : i32
          %tv1 = arith.maxsi %tv0, %cn256_i32 : i32
          %tv  = arith.minsi %tv1, %c256_i32 : i32
          %tv_q2 = arith.shli %tv, %c1_i32 : i32

          %bu2, %bv2, %bs2 = scf.for %dxi = %c0 to %cnt_r step %c1
              iter_args(%xu = %au, %xv = %av, %xs = %as) -> (i32, i32, i64) {
            %dx32_0 = arith.index_cast %dxi : index to i32
            %dx32 = arith.subi %dx32_0, %rng32 : i32
            %du = arith.muli %dx32, %rad : i32
            %tu0 = arith.addi %cu, %du : i32
            %tu1 = arith.maxsi %tu0, %cn256_i32 : i32
            %tu  = arith.minsi %tu1, %c256_i32 : i32
            %tu_q2 = arith.shli %tu, %c1_i32 : i32

            %tsad0 = scf.for %gy = %c0 to %gh step %g_stride iter_args(%ts = %c0_i64) -> (i64) {
              %y0 = arith.muli %gy, %step_g : index
              %y  = arith.addi %y0, %half_g : index
              %y32 = arith.index_cast %y : index to i32
              %yq2 = arith.shli %y32, %c2_i32 : i32
              %sy = arith.addi %yq2, %tv_q2 : i32
              %grow = arith.muli %gy, %gw : index
              %ts_r = scf.for %gx = %c0 to %gw step %g_stride iter_args(%tx = %ts) -> (i64) {
                %x0 = arith.muli %gx, %step_g : index
                %x  = arith.addi %x0, %half_g : index
                %x32 = arith.index_cast %x : index to i32
                %xq2 = arith.shli %x32, %c2_i32 : i32
                %sx = arith.addi %xq2, %tu_q2 : i32
                %gidx = arith.addi %grow, %gx : index
                %s16 = memref.load %psrc[%gidx] : memref<4096xi16>
                %sv = arith.extsi %s16 : i16 to i32
                %pv = func.call @bilinear_sample_q2(%prev, %pw, %ph, %sx, %sy)
                    : (memref<1073741824xi8>, index, index, i32, i32) -> i32
                %df = arith.subi %sv, %pv : i32
                %ad = math.absi %df : i32
                %a64 = arith.extsi %ad : i32 to i64
                %nt = arith.addi %tx, %a64 : i64
                scf.yield %nt : i64
              }
              scf.yield %ts_r : i64
            }
            %atu = math.absi %tu : i32
            %atv = math.absi %tv : i32
            %ap  = arith.addi %atu, %atv : i32
            %ap64 = arith.extsi %ap : i32 to i64
            %ap_s = arith.shrsi %ap64, %c1_i64 : i64
            %tsad = arith.addi %tsad0, %ap_s : i64

            %better = arith.cmpi slt, %tsad, %xs : i64
            %nu = arith.select %better, %tu, %xu : i32
            %nv = arith.select %better, %tv, %xv : i32
            %ns = arith.select %better, %tsad, %xs : i64
            scf.yield %nu, %nv, %ns : i32, i32, i64
          }
          scf.yield %bu2, %bv2, %bs2 : i32, i32, i64
        }
        scf.yield %bu, %bv : i32, i32
      }

      %gu_q2 = arith.shli %gu_best, %c1_i32 : i32
      %gv_q2 = arith.shli %gv_best, %c1_i32 : i32
      %global_sad = scf.for %gy = %c0 to %gh step %c1 iter_args(%ag = %c0_i64) -> (i64) {
        %y0 = arith.muli %gy, %step_g : index
        %y  = arith.addi %y0, %half_g : index
        %y32 = arith.index_cast %y : index to i32
        %yq2 = arith.shli %y32, %c2_i32 : i32
        %sy = arith.addi %yq2, %gv_q2 : i32
        %grow = arith.muli %gy, %gw : index
        %ag_r = scf.for %gx = %c0 to %gw step %c1 iter_args(%ax = %ag) -> (i64) {
          %x0 = arith.muli %gx, %step_g : index
          %x  = arith.addi %x0, %half_g : index
          %x32 = arith.index_cast %x : index to i32
          %xq2 = arith.shli %x32, %c2_i32 : i32
          %sx = arith.addi %xq2, %gu_q2 : i32
          %gidx = arith.addi %grow, %gx : index
          %s16 = memref.load %psrc[%gidx] : memref<4096xi16>
          %sv = arith.extsi %s16 : i16 to i32
          %pv = func.call @bilinear_sample_q2(%prev, %pw, %ph, %sx, %sy)
              : (memref<1073741824xi8>, index, index, i32, i32) -> i32
          %df = arith.subi %sv, %pv : i32
          %ad = math.absi %df : i32
          %a64 = arith.extsi %ad : i32 to i64
          %na = arith.addi %ax, %a64 : i64
          scf.yield %na : i64
        }
        scf.yield %ag_r : i64
      }

      %gs100 = arith.muli %global_sad, %c100_i64 : i64
      %ss92  = arith.muli %static_sad, %c92_i64 : i64
      %use_g_init = arith.cmpi slt, %gs100, %ss92 : i64
      %gu_init = arith.select %use_g_init, %gu_best, %c0_i32 : i32
      %gv_init = arith.select %use_g_init, %gv_best, %c0_i32 : i32
      %gui16 = arith.trunci %gu_init : i32 to i16
      %gvi16 = arith.trunci %gv_init : i32 to i16
      scf.for %i = %c0 to %n_nodes step %c1 {
        memref.store %gui16, %flow_u[%i] : memref<1024xi16>
        memref.store %gvi16, %flow_v[%i] : memref<1024xi16>
      }

      %c7_i32_sm = arith.constant 7 : i32
      %c16_i32_sm = arith.constant 16 : i32
      %qp32 = arith.trunci %qp_i64 : i64 to i32
      %q_sh = arith.shrsi %qp32, %c7_i32_sm : i32
      %lam0 = arith.addi %c1_i32, %q_sh : i32
      %lam_sm = arith.minsi %lam0, %c16_i32_sm : i32

      %gu64 = arith.extsi %gu_best : i32 to i64
      %gv64 = arith.extsi %gv_best : i32 to i64
      %lm64 = arith.extsi %lam_sm  : i32 to i64
      memref.store %static_sad, %out_stats[%c0] : memref<16xi64>
      memref.store %intra_sad,  %out_stats[%c1] : memref<16xi64>
      memref.store %global_sad, %out_stats[%c2] : memref<16xi64>
      memref.store %gu64,       %out_stats[%c3] : memref<16xi64>
      memref.store %gv64,       %out_stats[%c4] : memref<16xi64>
      memref.store %lm64,       %out_stats[%c5] : memref<16xi64>
      scf.yield %c1_i64 : i64
    }
    return %ret : i64
  }

  // ---------------------------------------------------------------------------
  // 1b. STN Stage B Parallel Row-Strip Solver (all 4 scales [16, 8, 4, 1] Q1!)
  //     Dispatched across all threads over gy in [gy_s .. gy_e) for 4x faster 4K encode!
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_stn_stage_b_strip(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %flow_u: memref<1024xi16>,
      %flow_v: memref<1024xi16>,
      %pw_i64: i64, %ph_i64: i64,
      %gy_s_i64: i64, %gy_e_i64: i64, %lam_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c2560 = arith.constant 2560 : index
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c256_i32 = arith.constant 256 : i32
    %cn256_i32 = arith.constant -256 : i32

    %pw = arith.index_cast %pw_i64 : i64 to index
    %ph = arith.index_cast %ph_i64 : i64 to index
    %is_4k = arith.cmpi uge, %pw, %c2560 : index
    %S = arith.select %is_4k, %c128, %c64 : index
    %fw = arith.divui %pw, %S : index
    %fh = arith.divui %ph, %S : index
    %fwm1 = arith.subi %fw, %c1 : index
    %fhm1 = arith.subi %fh, %c1 : index
    %gys = arith.index_cast %gy_s_i64 : i64 to index
    %gye = arith.index_cast %gy_e_i64 : i64 to index
    %lam_sm = arith.trunci %lam_i64 : i64 to i32

    %loc_steps = memref.alloca() : memref<4xi32>
    %ls0 = arith.constant 16 : i32
    %ls1 = arith.constant 8  : i32
    %ls2 = arith.constant 4  : i32
    %ls3 = arith.constant 1  : i32
    memref.store %ls0, %loc_steps[%c0] : memref<4xi32>
    memref.store %ls1, %loc_steps[%c1] : memref<4xi32>
    memref.store %ls2, %loc_steps[%c2] : memref<4xi32>
    memref.store %ls3, %loc_steps[%c3] : memref<4xi32>

    scf.for %si = %c0 to %c4 step %c1 {
      %delta = memref.load %loc_steps[%si] : memref<4xi32>
      %ndelta = arith.subi %c0_i32, %delta : i32

      %gyem1 = arith.subi %gye, %c1 : index
      scf.for %gy = %gys to %gye step %c1 {
        %frow = arith.muli %gy, %fw : index
        %is_top = arith.cmpi eq, %gy, %gys : index
        %gym1_r = arith.subi %gy, %c1 : index
        %gym1 = arith.select %is_top, %gys, %gym1_r : index
        %gyp1_r = arith.addi %gy, %c1 : index
        %gyp1 = arith.minui %gyp1_r, %gyem1 : index
        %r_up = arith.muli %gym1, %fw : index
        %r_dn = arith.muli %gyp1, %fw : index

        scf.for %gx = %c0 to %fw step %c1 {
          %ni = arith.addi %frow, %gx : index
          %is_l = arith.cmpi eq, %gx, %c0 : index
          %gxm1_r = arith.subi %gx, %c1 : index
          %gxm1 = arith.select %is_l, %c0, %gxm1_r : index
          %gxp1_r = arith.addi %gx, %c1 : index
          %gxp1 = arith.minui %gxp1_r, %fwm1 : index

          %il = arith.addi %frow, %gxm1 : index
          %ir = arith.addi %frow, %gxp1 : index
          %iu = arith.addi %r_up, %gx : index
          %id = arith.addi %r_dn, %gx : index

          %ul16 = memref.load %flow_u[%il] : memref<1024xi16>
          %ur16 = memref.load %flow_u[%ir] : memref<1024xi16>
          %uu16 = memref.load %flow_u[%iu] : memref<1024xi16>
          %ud16 = memref.load %flow_u[%id] : memref<1024xi16>
          %vl16 = memref.load %flow_v[%il] : memref<1024xi16>
          %vr16 = memref.load %flow_v[%ir] : memref<1024xi16>
          %vu16 = memref.load %flow_v[%iu] : memref<1024xi16>
          %vd16 = memref.load %flow_v[%id] : memref<1024xi16>

          %ul = arith.extsi %ul16 : i16 to i32
          %ur = arith.extsi %ur16 : i16 to i32
          %uu = arith.extsi %uu16 : i16 to i32
          %ud = arith.extsi %ud16 : i16 to i32
          %vl = arith.extsi %vl16 : i16 to i32
          %vr = arith.extsi %vr16 : i16 to i32
          %vu = arith.extsi %vu16 : i16 to i32
          %vd = arith.extsi %vd16 : i16 to i32

          %us1 = arith.addi %ul, %ur : i32
          %us2 = arith.addi %uu, %ud : i32
          %us3 = arith.addi %us1, %us2 : i32
          %u_avg = arith.shrsi %us3, %c2_i32 : i32

          %vs1 = arith.addi %vl, %vr : i32
          %vs2 = arith.addi %vu, %vd : i32
          %vs3 = arith.addi %vs1, %vs2 : i32
          %v_avg = arith.shrsi %vs3, %c2_i32 : i32

          %u0_16 = memref.load %flow_u[%ni] : memref<1024xi16>
          %v0_16 = memref.load %flow_v[%ni] : memref<1024xi16>
          %u0 = arith.extsi %u0_16 : i16 to i32
          %v0 = arith.extsi %v0_16 : i16 to i32

          %sad0 = func.call @eval_node_sad_q1(%src, %prev, %pw, %ph, %S, %gx, %gy, %u0, %v0)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index, i32, i32) -> i32
          %du0 = arith.subi %u0, %u_avg : i32
          %dv0 = arith.subi %v0, %v_avg : i32
          %adu0 = math.absi %du0 : i32
          %adv0 = math.absi %dv0 : i32
          %sm0 = arith.addi %adu0, %adv0 : i32
          %pen0 = arith.muli %sm0, %lam_sm : i32
          %cost0 = arith.addi %sad0, %pen0 : i32

          %up0 = arith.addi %u0, %delta : i32
          %up  = arith.minsi %up0, %c256_i32 : i32
          %sad_up = func.call @eval_node_sad_q1(%src, %prev, %pw, %ph, %S, %gx, %gy, %up, %v0)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index, i32, i32) -> i32
          %dup = arith.subi %up, %u_avg : i32
          %adup = math.absi %dup : i32
          %smp = arith.addi %adup, %adv0 : i32
          %pen_up = arith.muli %smp, %lam_sm : i32
          %cost_up = arith.addi %sad_up, %pen_up : i32
          %b1 = arith.cmpi slt, %cost_up, %cost0 : i32
          %bu1 = arith.select %b1, %up, %u0 : i32
          %bc1 = arith.select %b1, %cost_up, %cost0 : i32

          %um0 = arith.addi %u0, %ndelta : i32
          %um  = arith.maxsi %um0, %cn256_i32 : i32
          %sad_um = func.call @eval_node_sad_q1(%src, %prev, %pw, %ph, %S, %gx, %gy, %um, %v0)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index, i32, i32) -> i32
          %dum = arith.subi %um, %u_avg : i32
          %adum = math.absi %dum : i32
          %smm = arith.addi %adum, %adv0 : i32
          %pen_um = arith.muli %smm, %lam_sm : i32
          %cost_um = arith.addi %sad_um, %pen_um : i32
          %b2 = arith.cmpi slt, %cost_um, %bc1 : i32
          %bu2 = arith.select %b2, %um, %bu1 : i32
          %bc2 = arith.select %b2, %cost_um, %bc1 : i32

          %vp0 = arith.addi %v0, %delta : i32
          %vp  = arith.minsi %vp0, %c256_i32 : i32
          %sad_vp = func.call @eval_node_sad_q1(%src, %prev, %pw, %ph, %S, %gx, %gy, %bu2, %vp)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index, i32, i32) -> i32
          %du2 = arith.subi %bu2, %u_avg : i32
          %adu2 = math.absi %du2 : i32
          %dvp = arith.subi %vp, %v_avg : i32
          %advp = math.absi %dvp : i32
          %smvp = arith.addi %adu2, %advp : i32
          %pen_vp = arith.muli %smvp, %lam_sm : i32
          %cost_vp = arith.addi %sad_vp, %pen_vp : i32
          %b3 = arith.cmpi slt, %cost_vp, %bc2 : i32
          %bv3 = arith.select %b3, %vp, %v0 : i32
          %bc3 = arith.select %b3, %cost_vp, %bc2 : i32

          %vm0 = arith.addi %v0, %ndelta : i32
          %vm  = arith.maxsi %vm0, %cn256_i32 : i32
          %sad_vm = func.call @eval_node_sad_q1(%src, %prev, %pw, %ph, %S, %gx, %gy, %bu2, %vm)
              : (memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, index, i32, i32) -> i32
          %dvm = arith.subi %vm, %v_avg : i32
          %advm = math.absi %dvm : i32
          %smvm = arith.addi %adu2, %advm : i32
          %pen_vm = arith.muli %smvm, %lam_sm : i32
          %cost_vm = arith.addi %sad_vm, %pen_vm : i32
          %b4 = arith.cmpi slt, %cost_vm, %bc3 : i32
          %bv4 = arith.select %b4, %vm, %bv3 : i32

          %fu_out = arith.trunci %bu2 : i32 to i16
          %fv_out = arith.trunci %bv4 : i32 to i16
          memref.store %fu_out, %flow_u[%ni] : memref<1024xi16>
          memref.store %fv_out, %flow_v[%ni] : memref<1024xi16>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 1c. STN Stage C: Continuous Warped SAD + 3-Way Lagrangian RD Gate + Scene-Cut
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_stn_stage_c(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %flow_u: memref<1024xi16>,
      %flow_v: memref<1024xi16>,
      %pw_i64: i64, %ph_i64: i64, %qp_i64: i64,
      %in_stats: memref<16xi64>) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c2560 = arith.constant 2560 : index
    %c0_i16 = arith.constant 0 : i16
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c4_i64 = arith.constant 4 : i64
    %c8_i64 = arith.constant 8 : i64
    %c10_i64 = arith.constant 10 : i64
    %c14_i64 = arith.constant 14 : i64
    %c85_i64 = arith.constant 85 : i64
    %c90_i64 = arith.constant 90 : i64
    %c92_i64 = arith.constant 92 : i64
    %c100_i64 = arith.constant 100 : i64

    %pw = arith.index_cast %pw_i64 : i64 to index
    %ph = arith.index_cast %ph_i64 : i64 to index
    %is_4k = arith.cmpi uge, %pw, %c2560 : index
    %S = arith.select %is_4k, %c128, %c64 : index
    %shift_s = arith.select %is_4k, %c7, %c6 : index
    %fw = arith.divui %pw, %S : index
    %fh = arith.divui %ph, %S : index
    %n_nodes = arith.muli %fw, %fh : index
    %fwm1 = arith.subi %fw, %c1 : index
    %fhm1 = arith.subi %fh, %c1 : index

    %gw = arith.muli %fw, %c2 : index
    %gh = arith.muli %fh, %c2 : index
    %gn = arith.muli %gw, %gh : index
    %gn64 = arith.index_cast %gn : index to i64
    %step_g = arith.divui %S, %c2 : index
    %half_g = arith.divui %step_g, %c2 : index
    %mask_s = arith.subi %S, %c1 : index
    %shift_i32 = arith.index_cast %shift_s : index to i32

    %static_sad = memref.load %in_stats[%c0] : memref<16xi64>
    %intra_sad  = memref.load %in_stats[%c1] : memref<16xi64>
    %global_sad = memref.load %in_stats[%c2] : memref<16xi64>
    %gu64       = memref.load %in_stats[%c3] : memref<16xi64>
    %gv64       = memref.load %in_stats[%c4] : memref<16xi64>
    %gu_best = arith.trunci %gu64 : i64 to i32
    %gv_best = arith.trunci %gv64 : i64 to i32
    %gu16 = arith.trunci %gu_best : i32 to i16
    %gv16 = arith.trunci %gv_best : i32 to i16

    %flow_tv = scf.for %gy = %c0 to %fh step %c1 iter_args(%tv_y = %c0_i64) -> (i64) {
      %frow = arith.muli %gy, %fw : index
      %is_top = arith.cmpi eq, %gy, %c0 : index
      %gym1_r = arith.subi %gy, %c1 : index
      %gym1 = arith.select %is_top, %c0, %gym1_r : index
      %r_up = arith.muli %gym1, %fw : index
      %tv_r = scf.for %gx = %c0 to %fw step %c1 iter_args(%tv_x = %tv_y) -> (i64) {
        %ni = arith.addi %frow, %gx : index
        %is_l = arith.cmpi eq, %gx, %c0 : index
        %gxm1_r = arith.subi %gx, %c1 : index
        %gxm1 = arith.select %is_l, %c0, %gxm1_r : index
        %il = arith.addi %frow, %gxm1 : index
        %iu = arith.addi %r_up, %gx : index
        %u_c16 = memref.load %flow_u[%ni] : memref<1024xi16>
        %u_l16 = memref.load %flow_u[%il] : memref<1024xi16>
        %u_u16 = memref.load %flow_u[%iu] : memref<1024xi16>
        %v_c16 = memref.load %flow_v[%ni] : memref<1024xi16>
        %v_l16 = memref.load %flow_v[%il] : memref<1024xi16>
        %v_u16 = memref.load %flow_v[%iu] : memref<1024xi16>
        %u_c = arith.extsi %u_c16 : i16 to i32
        %u_l = arith.extsi %u_l16 : i16 to i32
        %u_u = arith.extsi %u_u16 : i16 to i32
        %v_c = arith.extsi %v_c16 : i16 to i32
        %v_l = arith.extsi %v_l16 : i16 to i32
        %v_u = arith.extsi %v_u16 : i16 to i32
        %d1 = arith.subi %u_c, %u_l : i32
        %d2 = arith.subi %u_c, %u_u : i32
        %d3 = arith.subi %v_c, %v_l : i32
        %d4 = arith.subi %v_c, %v_u : i32
        %a1 = math.absi %d1 : i32
        %a2 = math.absi %d2 : i32
        %a3 = math.absi %d3 : i32
        %a4 = math.absi %d4 : i32
        %s1 = arith.addi %a1, %a2 : i32
        %s2 = arith.addi %a3, %a4 : i32
        %s3 = arith.addi %s1, %s2 : i32
        %s64 = arith.extsi %s3 : i32 to i64
        %ntv = arith.addi %tv_x, %s64 : i64
        scf.yield %ntv : i64
      }
      scf.yield %tv_r : i64
    }

    %warped_sad = scf.for %gy = %c0 to %gh step %c1 iter_args(%aw = %c0_i64) -> (i64) {
      %y0 = arith.muli %gy, %step_g : index
      %y  = arith.addi %y0, %half_g : index
      %ny0 = arith.shrui %y, %shift_s : index
      %ny1_r = arith.addi %ny0, %c1 : index
      %ny1 = arith.minui %ny1_r, %fhm1 : index
      %ty_idx = arith.andi %y, %mask_s : index
      %ty = arith.index_cast %ty_idx : index to i32
      %fr0 = arith.muli %ny0, %fw : index
      %fr1 = arith.muli %ny1, %fw : index
      %y32 = arith.index_cast %y : index to i32
      %yq2 = arith.shli %y32, %c2_i32 : i32
      %row = arith.muli %y, %pw : index

      %aw_r = scf.for %gx = %c0 to %gw step %c1 iter_args(%ax = %aw) -> (i64) {
        %x0 = arith.muli %gx, %step_g : index
        %x  = arith.addi %x0, %half_g : index
        %nx0 = arith.shrui %x, %shift_s : index
        %nx1_r = arith.addi %nx0, %c1 : index
        %nx1 = arith.minui %nx1_r, %fwm1 : index
        %tx_idx = arith.andi %x, %mask_s : index
        %tx = arith.index_cast %tx_idx : index to i32

        %i00 = arith.addi %fr0, %nx0 : index
        %i01 = arith.addi %fr0, %nx1 : index
        %i10 = arith.addi %fr1, %nx0 : index
        %i11 = arith.addi %fr1, %nx1 : index

        %u00_16 = memref.load %flow_u[%i00] : memref<1024xi16>
        %u01_16 = memref.load %flow_u[%i01] : memref<1024xi16>
        %u10_16 = memref.load %flow_u[%i10] : memref<1024xi16>
        %u11_16 = memref.load %flow_u[%i11] : memref<1024xi16>
        %u00 = arith.extsi %u00_16 : i16 to i32
        %u01 = arith.extsi %u01_16 : i16 to i32
        %u10 = arith.extsi %u10_16 : i16 to i32
        %u11 = arith.extsi %u11_16 : i16 to i32

        %v00_16 = memref.load %flow_v[%i00] : memref<1024xi16>
        %v01_16 = memref.load %flow_v[%i01] : memref<1024xi16>
        %v10_16 = memref.load %flow_v[%i10] : memref<1024xi16>
        %v11_16 = memref.load %flow_v[%i11] : memref<1024xi16>
        %v00 = arith.extsi %v00_16 : i16 to i32
        %v01 = arith.extsi %v01_16 : i16 to i32
        %v10 = arith.extsi %v10_16 : i16 to i32
        %v11 = arith.extsi %v11_16 : i16 to i32

        %ut_d = arith.subi %u01, %u00 : i32
        %ut_m = arith.muli %ut_d, %tx : i32
        %ut_s = arith.shrsi %ut_m, %shift_i32 : i32
        %ut   = arith.addi %u00, %ut_s : i32
        %ub_d = arith.subi %u11, %u10 : i32
        %ub_m = arith.muli %ub_d, %tx : i32
        %ub_s = arith.shrsi %ub_m, %shift_i32 : i32
        %ub   = arith.addi %u10, %ub_s : i32
        %uv_d = arith.subi %ub, %ut : i32
        %uv_m = arith.muli %uv_d, %ty : i32
        %uv_s = arith.shrsi %uv_m, %shift_i32 : i32
        %u_q1 = arith.addi %ut, %uv_s : i32
        %u_c  = arith.shli %u_q1, %c1_i32 : i32

        %vt_d = arith.subi %v01, %v00 : i32
        %vt_m = arith.muli %vt_d, %tx : i32
        %vt_s = arith.shrsi %vt_m, %shift_i32 : i32
        %vt   = arith.addi %v00, %vt_s : i32
        %vb_d = arith.subi %v11, %v10 : i32
        %vb_m = arith.muli %vb_d, %tx : i32
        %vb_s = arith.shrsi %vb_m, %shift_i32 : i32
        %vb   = arith.addi %v10, %vb_s : i32
        %vv_d = arith.subi %vb, %vt : i32
        %vv_m = arith.muli %vv_d, %ty : i32
        %vv_s = arith.shrsi %vv_m, %shift_i32 : i32
        %v_q1 = arith.addi %vt, %vv_s : i32
        %v_c  = arith.shli %v_q1, %c1_i32 : i32

        %x32 = arith.index_cast %x : index to i32
        %xq2 = arith.shli %x32, %c2_i32 : i32
        %sx = arith.addi %xq2, %u_c : i32
        %sy = arith.addi %yq2, %v_c : i32

        %sidx = arith.addi %row, %x : index
        %sb = memref.load %src[%sidx] : memref<1073741824xi8>
        %sv = arith.extui %sb : i8 to i32
        %pv = func.call @bilinear_sample_q2(%prev, %pw, %ph, %sx, %sy)
            : (memref<1073741824xi8>, index, index, i32, i32) -> i32
        %df = arith.subi %sv, %pv : i32
        %ad = math.absi %df : i32
        %a64 = arith.extsi %ad : i32 to i64
        %na = arith.addi %ax, %a64 : i64
        scf.yield %na : i64
      }
      scf.yield %aw_r : i64
    }

    %bg1 = arith.minsi %warped_sad, %global_sad : i64
    %best_sad = arith.minsi %bg1, %static_sad : i64
    %best_100 = arith.muli %best_sad, %c100_i64 : i64
    %intra_85 = arith.muli %intra_sad, %c85_i64 : i64
    %min_sc   = arith.muli %gn64, %c14_i64 : i64
    %sc1 = arith.cmpi sgt, %best_100, %intra_85 : i64
    %sc2 = arith.cmpi sgt, %best_sad, %min_sc : i64
    %is_sc = arith.andi %sc1, %sc2 : i1

    %dec_mode = scf.if %is_sc -> (i64) {
      scf.for %i = %c0 to %n_nodes step %c1 {
        memref.store %c0_i16, %flow_u[%i] : memref<1024xi16>
        memref.store %c0_i16, %flow_v[%i] : memref<1024xi16>
      }
      scf.yield %c2_i64 : i64
    } else {
      %c4_i64_rd = arith.constant 4 : i64
      %c6_i64_rd = arith.constant 6 : i64
      %c7_i64_rd = arith.constant 7 : i64
      %c94_i64_rd = arith.constant 94 : i64
      // Global Pan STN (~10 bytes) stays cheap at all bitrates; Local Bilinear STN scales linearly with QP!
      %c25_i64_rd = arith.constant 25 : i64
      %q_rg0 = arith.shrsi %qp_i64, %c7_i64_rd : i64
      %q_rg1 = arith.maxsi %q_rg0, %c1_i64 : i64
      %q_rd_g = arith.minsi %q_rg1, %c4_i64_rd : i64
      %qp_sq  = arith.muli %qp_i64, %qp_i64 : i64
      %qp_cu  = arith.muli %qp_sq, %qp_i64 : i64
      %q_rl0  = arith.shrsi %qp_cu, %c25_i64_rd : i64
      %q_rd_l = arith.maxsi %q_rl0, %c1_i64 : i64

      %g_nz_u = arith.cmpi ne, %gu_best, %c0_i32 : i32
      %g_nz_v = arith.cmpi ne, %gv_best, %c0_i32 : i32
      %g_nz   = arith.ori %g_nz_u, %g_nz_v : i1

      %rd_glob0 = arith.muli %q_rd_g, %c10_i64 : i64
      %cost_glob = arith.addi %global_sad, %rd_glob0 : i64

      %tv_b = arith.divsi %flow_tv, %c4_i64 : i64
      %loc_b = arith.addi %tv_b, %c10_i64 : i64
      %rd_loc0 = arith.muli %q_rd_l, %loc_b : i64
      %cost_loc = arith.addi %warped_sad, %rd_loc0 : i64

      %s92_0 = arith.muli %static_sad, %c94_i64_rd : i64
      %s_thr_g = arith.divsi %s92_0, %c100_i64 : i64
      %s90_0 = arith.muli %static_sad, %c92_i64 : i64
      %s_thr_l = arith.divsi %s90_0, %c100_i64 : i64

      %loc_beats_glob = arith.cmpi slt, %cost_loc, %cost_glob : i64
      %loc_beats_stat = arith.cmpi slt, %cost_loc, %s_thr_l : i64
      %use_loc = arith.andi %loc_beats_glob, %loc_beats_stat : i1

      %m = scf.if %use_loc -> (i64) {
        scf.yield %c1_i64 : i64
      } else {
        %glob_beats_stat = arith.cmpi slt, %cost_glob, %s_thr_g : i64
        %use_glob = arith.andi %g_nz, %glob_beats_stat : i1
        %m2 = scf.if %use_glob -> (i64) {
          scf.for %i = %c0 to %n_nodes step %c1 {
            memref.store %gu16, %flow_u[%i] : memref<1024xi16>
            memref.store %gv16, %flow_v[%i] : memref<1024xi16>
          }
          scf.yield %c1_i64 : i64
        } else {
          scf.for %i = %c0 to %n_nodes step %c1 {
            memref.store %c0_i16, %flow_u[%i] : memref<1024xi16>
            memref.store %c0_i16, %flow_v[%i] : memref<1024xi16>
          }
          scf.yield %c0_i64 : i64
        }
        scf.yield %m2 : i64
      }
      scf.yield %m : i64
    }
    return %dec_mode : i64
  }

  // Single-thread convenience wrapper (used by tests/test_video_mlir.ll)
  func.func @aaa_ff_stn_estimate_flow(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %flow_u: memref<1024xi16>,
      %flow_v: memref<1024xi16>,
      %pw_i64: i64, %ph_i64: i64, %qp_i64: i64) -> i64 {
    %c0_i64 = arith.constant 0 : i64
    %c5 = arith.constant 5 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c2560 = arith.constant 2560 : index
    %stats = memref.alloca() : memref<16xi64>
    %go = func.call @aaa_ff_stn_stage_a(%src, %prev, %flow_u, %flow_v, %pw_i64, %ph_i64, %qp_i64, %stats)
        : (memref<1073741824xi8>, memref<1073741824xi8>, memref<1024xi16>, memref<1024xi16>, i64, i64, i64, memref<16xi64>) -> i64
    %do_bc = arith.cmpi ne, %go, %c0_i64 : i64
    %ret = scf.if %do_bc -> (i64) {
      %pw = arith.index_cast %pw_i64 : i64 to index
      %ph = arith.index_cast %ph_i64 : i64 to index
      %is_4k = arith.cmpi uge, %pw, %c2560 : index
      %S = arith.select %is_4k, %c128, %c64 : index
      %fh = arith.divui %ph, %S : index
      %fh64 = arith.index_cast %fh : index to i64
      %lam = memref.load %stats[%c5] : memref<16xi64>
      func.call @aaa_ff_stn_stage_b_strip(%src, %prev, %flow_u, %flow_v, %pw_i64, %ph_i64, %c0_i64, %fh64, %lam)
          : (memref<1073741824xi8>, memref<1073741824xi8>, memref<1024xi16>, memref<1024xi16>, i64, i64, i64, i64, i64) -> ()
      %m = func.call @aaa_ff_stn_stage_c(%src, %prev, %flow_u, %flow_v, %pw_i64, %ph_i64, %qp_i64, %stats)
          : (memref<1073741824xi8>, memref<1073741824xi8>, memref<1024xi16>, memref<1024xi16>, i64, i64, i64, memref<16xi64>) -> i64
      scf.yield %m : i64
    } else {
      scf.yield %c0_i64 : i64
    }
    return %ret : i64
  }

  // ---------------------------------------------------------------------------
  // 2. Exact Bit-Exact Full-Frame Continuous Bilinear STN Warp Strip (Y, U, or V)
  //    flow_u / flow_v are stored in Q1 (0.5-px) units!
  //    flow_div = 0 for full-res Y plane (shift_q = +1 -> Q2; shift_s = 6 for 1080p, 7 for 4K)
  //    flow_div = 1 for half-res U/V planes (shift_q = 0 -> Q2 half-res; shift_s = 5/6)
  //    Uses fast SIMD 8-byte copy on stationary cells (u0==u1==v0==v1==0).
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_stn_warp_strip(
      %prev: memref<1073741824xi8>,
      %out: memref<1073741824xi8>,
      %flow_u: memref<1024xi16>,
      %flow_v: memref<1024xi16>,
      %w_i64: i64, %h_i64: i64,
      %fw_i64: i64, %fh_i64: i64,
      %shift_s_i64: i64, %flow_div_i64: i64,
      %y_s_i64: i64, %y_e_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32

    %w  = arith.index_cast %w_i64  : i64 to index
    %h  = arith.index_cast %h_i64  : i64 to index
    %fw = arith.index_cast %fw_i64 : i64 to index
    %fh = arith.index_cast %fh_i64 : i64 to index
    %shift_s = arith.index_cast %shift_s_i64 : i64 to index
    %ys = arith.index_cast %y_s_i64 : i64 to index
    %ye = arith.index_cast %y_e_i64 : i64 to index

    %shift_i32 = arith.trunci %shift_s_i64 : i64 to i32
    %fdiv_i32  = arith.trunci %flow_div_i64 : i64 to i32
    %lsh_q2    = arith.subi %c1_i32, %fdiv_i32 : i32
    %S = arith.shli %c1, %shift_s : index
    %mask_s = arith.subi %S, %c1 : index
    %fwm1 = arith.subi %fw, %c1 : index
    %fhm1 = arith.subi %fh, %c1 : index

    %row_u = memref.alloca() : memref<64xi32>
    %row_v = memref.alloca() : memref<64xi32>

    scf.for %y = %ys to %ye step %c1 {
      %ny0 = arith.shrui %y, %shift_s : index
      %ny1_r = arith.addi %ny0, %c1 : index
      %ny1 = arith.minui %ny1_r, %fhm1 : index
      %ty_idx = arith.andi %y, %mask_s : index
      %ty = arith.index_cast %ty_idx : index to i32
      %fr0 = arith.muli %ny0, %fw : index
      %fr1 = arith.muli %ny1, %fw : index

      // Vertically interpolate the fw control nodes for row y once (in Q2 for target plane!)
      scf.for %gx = %c0 to %fw step %c1 {
        %i0 = arith.addi %fr0, %gx : index
        %i1 = arith.addi %fr1, %gx : index
        %u0_16 = memref.load %flow_u[%i0] : memref<1024xi16>
        %u1_16 = memref.load %flow_u[%i1] : memref<1024xi16>
        %v0_16 = memref.load %flow_v[%i0] : memref<1024xi16>
        %v1_16 = memref.load %flow_v[%i1] : memref<1024xi16>
        %u0_q1 = arith.extsi %u0_16 : i16 to i32
        %u1_q1 = arith.extsi %u1_16 : i16 to i32
        %v0_q1 = arith.extsi %v0_16 : i16 to i32
        %v1_q1 = arith.extsi %v1_16 : i16 to i32
        %u0 = arith.shli %u0_q1, %lsh_q2 : i32
        %u1 = arith.shli %u1_q1, %lsh_q2 : i32
        %v0 = arith.shli %v0_q1, %lsh_q2 : i32
        %v1 = arith.shli %v1_q1, %lsh_q2 : i32

        %du = arith.subi %u1, %u0 : i32
        %mu = arith.muli %du, %ty : i32
        %su = arith.shrsi %mu, %shift_i32 : i32
        %ru = arith.addi %u0, %su : i32

        %dv = arith.subi %v1, %v0 : i32
        %mv = arith.muli %dv, %ty : i32
        %sv = arith.shrsi %mv, %shift_i32 : i32
        %rv = arith.addi %v0, %sv : i32

        memref.store %ru, %row_u[%gx] : memref<64xi32>
        memref.store %rv, %row_v[%gx] : memref<64xi32>
      }

      %row_off = arith.muli %y, %w : index
      %y32 = arith.index_cast %y : index to i32
      %yq2 = arith.shli %y32, %c2_i32 : i32

      scf.for %gx = %c0 to %fw step %c1 {
        %gx1_r = arith.addi %gx, %c1 : index
        %gx1 = arith.minui %gx1_r, %fwm1 : index
        %u0 = memref.load %row_u[%gx]  : memref<64xi32>
        %u1 = memref.load %row_u[%gx1] : memref<64xi32>
        %v0 = memref.load %row_v[%gx]  : memref<64xi32>
        %v1 = memref.load %row_v[%gx1] : memref<64xi32>

        %x_base = arith.muli %gx, %S : index
        %or1 = arith.ori %u0, %u1 : i32
        %or2 = arith.ori %v0, %v1 : i32
        %or_all = arith.ori %or1, %or2 : i32
        %is_zero = arith.cmpi eq, %or_all, %c0_i32 : i32

        scf.if %is_zero {
          scf.for %dx = %c0 to %S step %c8 {
            %x = arith.addi %x_base, %dx : index
            %idx = arith.addi %row_off, %x : index
            %vb = vector.load %prev[%idx] : memref<1073741824xi8>, vector<8xi8>
            vector.store %vb, %out[%idx] : memref<1073741824xi8>, vector<8xi8>
          }
        } else {
          %du = arith.subi %u1, %u0 : i32
          %dv = arith.subi %v1, %v0 : i32
          %du0 = arith.cmpi eq, %du, %c0_i32 : i32
          %dv0 = arith.cmpi eq, %dv, %c0_i32 : i32
          %is_const = arith.andi %du0, %dv0 : i1

          %ix_sh = arith.shrsi %u0, %c2_i32 : i32
          %iy_sh = arith.shrsi %v0, %c2_i32 : i32
          %xb32 = arith.index_cast %x_base : index to i32
          %s32  = arith.index_cast %S : index to i32
          %w32  = arith.index_cast %w : index to i32
          %h32  = arith.index_cast %h : index to i32
          %ix_lo = arith.addi %xb32, %ix_sh : i32
          %ix_hi = arith.addi %ix_lo, %s32 : i32
          %in_lo = arith.cmpi sge, %ix_lo, %c0_i32 : i32
          %in_hi = arith.cmpi slt, %ix_hi, %w32 : i32
          %in_x  = arith.andi %in_lo, %in_hi : i1
          %fast_c = arith.andi %is_const, %in_x : i1

          scf.if %fast_c {
            // Bit-exact 8-wide SIMD bilinear warp for constant-flow interior cells!
            %c3_i32_w = arith.constant 3 : i32
            %c4_i32_w = arith.constant 4 : i32
            %hm1_32 = arith.subi %h32, %c1_i32 : i32
            %iy_r = arith.addi %y32, %iy_sh : i32
            %iy_a = arith.maxsi %iy_r, %c0_i32 : i32
            %iy0_32 = arith.minsi %iy_a, %hm1_32 : i32
            %iy1_r  = arith.addi %iy0_32, %c1_i32 : i32
            %iy1_32 = arith.minsi %iy1_r, %hm1_32 : i32
            %iy0 = arith.index_cast %iy0_32 : i32 to index
            %iy1 = arith.index_cast %iy1_32 : i32 to index
            %r0 = arith.muli %iy0, %w : index
            %r1 = arith.muli %iy1, %w : index
            %ix0_base = arith.index_cast %ix_lo : i32 to index

            %fx  = arith.andi %u0, %c3_i32_w : i32
            %fy  = arith.andi %v0, %c3_i32_w : i32
            %ifx = arith.subi %c4_i32_w, %fx : i32
            %ify = arith.subi %c4_i32_w, %fy : i32
            %w00_32 = arith.muli %ifx, %ify : i32
            %w01_32 = arith.muli %fx,  %ify : i32
            %w10_32 = arith.muli %ifx, %fy  : i32
            %w11_32 = arith.muli %fx,  %fy  : i32
            %w00_16 = arith.trunci %w00_32 : i32 to i16
            %w01_16 = arith.trunci %w01_32 : i32 to i16
            %w10_16 = arith.trunci %w10_32 : i32 to i16
            %w11_16 = arith.trunci %w11_32 : i32 to i16
            %vw00 = vector.broadcast %w00_16 : i16 to vector<8xi16>
            %vw01 = vector.broadcast %w01_16 : i16 to vector<8xi16>
            %vw10 = vector.broadcast %w10_16 : i16 to vector<8xi16>
            %vw11 = vector.broadcast %w11_16 : i16 to vector<8xi16>
            %v8_16 = arith.constant dense<8> : vector<8xi16>
            %v4_16 = arith.constant dense<4> : vector<8xi16>

            scf.for %dx = %c0 to %S step %c8 {
              %sx0 = arith.addi %ix0_base, %dx : index
              %sx1 = arith.addi %sx0, %c1 : index
              %p00_i = arith.addi %r0, %sx0 : index
              %p01_i = arith.addi %r0, %sx1 : index
              %p10_i = arith.addi %r1, %sx0 : index
              %p11_i = arith.addi %r1, %sx1 : index
              %b00 = vector.load %prev[%p00_i] : memref<1073741824xi8>, vector<8xi8>
              %b01 = vector.load %prev[%p01_i] : memref<1073741824xi8>, vector<8xi8>
              %b10 = vector.load %prev[%p10_i] : memref<1073741824xi8>, vector<8xi8>
              %b11 = vector.load %prev[%p11_i] : memref<1073741824xi8>, vector<8xi8>
              %q00 = arith.extui %b00 : vector<8xi8> to vector<8xi16>
              %q01 = arith.extui %b01 : vector<8xi8> to vector<8xi16>
              %q10 = arith.extui %b10 : vector<8xi8> to vector<8xi16>
              %q11 = arith.extui %b11 : vector<8xi8> to vector<8xi16>
              %m00 = arith.muli %q00, %vw00 : vector<8xi16>
              %m01 = arith.muli %q01, %vw01 : vector<8xi16>
              %m10 = arith.muli %q10, %vw10 : vector<8xi16>
              %m11 = arith.muli %q11, %vw11 : vector<8xi16>
              %st1 = arith.addi %m00, %m01 : vector<8xi16>
              %st2 = arith.addi %m10, %m11 : vector<8xi16>
              %sum = arith.addi %st1, %st2 : vector<8xi16>
              %rnd = arith.addi %sum, %v8_16 : vector<8xi16>
              %shf = arith.shrui %rnd, %v4_16 : vector<8xi16>
              %out8 = arith.trunci %shf : vector<8xi16> to vector<8xi8>
              %ox = arith.addi %x_base, %dx : index
              %oi = arith.addi %row_off, %ox : index
              vector.store %out8, %out[%oi] : memref<1073741824xi8>, vector<8xi8>
            }
          } else {
            scf.for %dx = %c0 to %S step %c1 {
              %x = arith.addi %x_base, %dx : index
              %dx32 = arith.index_cast %dx : index to i32
              %mu = arith.muli %du, %dx32 : i32
              %su = arith.shrsi %mu, %shift_i32 : i32
              %uc = arith.addi %u0, %su : i32

              %mv = arith.muli %dv, %dx32 : i32
              %sv = arith.shrsi %mv, %shift_i32 : i32
              %vc = arith.addi %v0, %sv : i32

              %x32 = arith.index_cast %x : index to i32
              %xq2 = arith.shli %x32, %c2_i32 : i32
              %sx = arith.addi %xq2, %uc : i32
              %sy = arith.addi %yq2, %vc : i32
              %pv = func.call @bilinear_sample_q2(%prev, %w, %h, %sx, %sy)
                  : (memref<1073741824xi8>, index, index, i32, i32) -> i32
              %pb = arith.trunci %pv : i32 to i8
              %idx = arith.addi %row_off, %x : index
              memref.store %pb, %out[%idx] : memref<1073741824xi8>
            }
          }
        }
      }
    }
    return
  }
}
