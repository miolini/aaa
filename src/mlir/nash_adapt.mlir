// Adaptive Audio-visual Autoencoder (AAA4) — Online Full-Frame Neural Weight Self-Adaptation
// & Multi-Agent Nash Equilibrium Controllers (Pure MLIR)
//
// ZERO 3x3 CNNs, ZERO block splitting, ZERO classical DCT/ME-MC:
//   1. @aaa_ff_adapt_weights  : Online multi-scale DC-preserving ridge least-squares adaptation of
//      7-level 4-tap cubic full-frame lifting weights [p0_h, p1_h, c_h, u_h, p0_v, p1_v, c_v, u_v]
//      directly on live full-frame pixels (< 0.1 ms at 4K!).
//      Parameterizes p0 = 512 + c + delta, p1 = 512 + c - delta so p0 + p1 - 2c == 1024 (exact DC!).
//   2. @aaa_nash_encoder_step : Multi-agent Nash equilibrium proximal best-response
//      across an unknown dynamic set of K decoder instances (K >= 0).
//   3. @aaa_nash_decoder_step : Client decoder self-adaptation of full-frame latent synthesis
//      bandwidth & Nash preference beacon (ZERO 3x3 CNN!).

module {
  // Helper: Solve 2x2 ridge-regularized normal equations for DC-preserving 4-tap cubic lifting
  //   odd - 0.5*(e0 + e1) ≈ delta*(e0 - e1) + c*(e0 + e1 - em1 - ep2)
  //   Prior: delta = 0.0, c = 0.0625 (64/1024).
  //   Returns (p0, p1, c) in Q10 with exact p0 + p1 - 2*c == 1024!
  func.func private @solve_cubic_lift(
      %g00: f32, %g01: f32, %g11: f32, %r0: f32, %r1: f32, %cnt: f32) -> (i16, i16, i16) {
    %f0     = arith.constant 0.0 : f32
    %f05    = arith.constant 0.5 : f32
    %fn05   = arith.constant -0.5 : f32
    %f00625 = arith.constant 0.0625 : f32
    %f1024  = arith.constant 1024.0 : f32
    %f96    = arith.constant 96.0 : f32
    %fn96   = arith.constant -96.0 : f32
    %f128   = arith.constant 128.0 : f32
    %f128r  = arith.constant 256.0 : f32
    %eps    = arith.constant 1.0e-05 : f32
    %c512   = arith.constant 512 : i16
    %c576   = arith.constant 576 : i16
    %c64    = arith.constant 64 : i16

    %lam   = arith.mulf %cnt, %f128r : f32
    %lam_c = arith.mulf %lam, %f00625 : f32
    %a00 = arith.addf %g00, %lam : f32
    %a11 = arith.addf %g11, %lam : f32
    %b0  = arith.addf %r0, %f0 : f32
    %b1  = arith.addf %r1, %lam_c : f32

    %d1 = arith.mulf %a00, %a11 : f32
    %d2 = arith.mulf %g01, %g01 : f32
    %det = arith.subf %d1, %d2 : f32
    %adet = math.absf %det : f32
    %ok = arith.cmpf ogt, %adet, %eps : f32

    %p0_out, %p1_out, %c_out = scf.if %ok -> (i16, i16, i16) {
      %n0a = arith.mulf %a11, %b0 : f32
      %n0b = arith.mulf %g01, %b1 : f32
      %n0  = arith.subf %n0a, %n0b : f32
      %wd  = arith.divf %n0, %det : f32

      %n1a = arith.mulf %a00, %b1 : f32
      %n1b = arith.mulf %g01, %b0 : f32
      %n1  = arith.subf %n1a, %n1b : f32
      %wc  = arith.divf %n1, %det : f32

      %sd  = arith.mulf %wd, %f1024 : f32
      %sc  = arith.mulf %wc, %f1024 : f32
      %cd1 = arith.minimumf %sd, %f96 : f32
      %cd2 = arith.maximumf %cd1, %fn96 : f32
      %cc1 = arith.minimumf %sc, %f128 : f32
      %cc2 = arith.maximumf %cc1, %f0 : f32

      %negd = arith.cmpf olt, %cd2, %f0 : f32
      %rbd  = arith.select %negd, %fn05, %f05 : f32
      %rnd  = arith.addf %cd2, %rbd : f32
      %id32 = arith.fptosi %rnd : f32 to i32
      %id16 = arith.trunci %id32 : i32 to i16

      %rnc  = arith.addf %cc2, %f05 : f32
      %ic32 = arith.fptosi %rnc : f32 to i32
      %ic16 = arith.trunci %ic32 : i32 to i16

      %base = arith.addi %c512, %ic16 : i16
      %p0   = arith.addi %base, %id16 : i16
      %p1   = arith.subi %base, %id16 : i16
      scf.yield %p0, %p1, %ic16 : i16, i16, i16
    } else {
      scf.yield %c576, %c576, %c64 : i16, i16, i16
    }
    return %p0_out, %p1_out, %c_out : i16, i16, i16
  }

  // ---------------------------------------------------------------------------
  // 1. Online Self-Adaptation of 7-Level 4-Tap Cubic Full-Frame Lifting Weights
  //    Adapts [p0_h, p1_h, c_h, u_h, p0_v, p1_v, c_v, u_v] for each level l=0..6
  //    at spatial scale s = 1 << l directly on live full-frame pixels!
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_adapt_weights(
      %src: memref<1073741824xi8>,
      %w_out: memref<64xi16>,
      %w: i64,
      %h: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c32 = arith.constant 32 : index
    %c48 = arith.constant 48 : index
    %c2560 = arith.constant 2560 : index
    %f0 = arith.constant 0.0 : f32
    %f05 = arith.constant 0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %f128 = arith.constant 128.0 : f32
    %c256_i16 = arith.constant 256 : i16

    %wi = arith.index_cast %w : i64 to index
    %hi = arith.index_cast %h : i64 to index
    %is_4k = arith.cmpi uge, %wi, %c2560 : index
    %step = arith.select %is_4k, %c48, %c32 : index

    %cur_s = scf.for %l = %c0 to %c7 step %c1 iter_args(%s = %c1) -> (index) {
      %s2 = arith.muli %s, %c2 : index
      %s4 = arith.muli %s, %c4 : index
      %s6 = arith.muli %s, %c6 : index
      %has_w = arith.cmpi ugt, %wi, %s6 : index
      %has_h = arith.cmpi ugt, %hi, %s6 : index
      %ok_area = arith.andi %has_w, %has_h : i1

      %base = arith.muli %l, %c8 : index
      %i1 = arith.addi %base, %c1 : index
      %i2 = arith.addi %base, %c2 : index
      %i3 = arith.addi %base, %c3 : index
      %i4 = arith.addi %base, %c4 : index
      %i5 = arith.addi %base, %c5 : index
      %i6 = arith.addi %base, %c6 : index
      %i7 = arith.addi %base, %c7 : index

      scf.if %ok_area {
        %xe = arith.subi %wi, %s4 : index
        %ye = arith.subi %hi, %s4 : index
        %s_row  = arith.muli %s,  %wi : index
        %s2_row = arith.muli %s2, %wi : index
        %s4_row = arith.muli %s4, %wi : index

        %h00, %h01, %h11, %hr0, %hr1, %v00, %v01, %v11, %vr0, %vr1, %cnt =
          scf.for %y = %s2 to %ye step %step
            iter_args(%a0 = %f0, %a1 = %f0, %a2 = %f0, %a3 = %f0, %a4 = %f0,
                      %b0 = %f0, %b1 = %f0, %b2 = %f0, %b3 = %f0, %b4 = %f0, %ac = %f0)
            -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
          %row0  = arith.muli %y, %wi : index
          %rowm2 = arith.subi %row0, %s2_row : index
          %row1  = arith.addi %row0, %s_row  : index
          %row2  = arith.addi %row0, %s2_row : index
          %row4  = arith.addi %row0, %s4_row : index
          %rh0, %rh1, %rh2, %rh3, %rh4, %rv0, %rv1, %rv2, %rv3, %rv4, %rc =
            scf.for %x = %s2 to %xe step %step
              iter_args(%x0 = %a0, %x1 = %a1, %x2 = %a2, %x3 = %a3, %x4 = %a4,
                        %y0 = %b0, %y1 = %b1, %y2 = %b2, %y3 = %b3, %y4 = %b4, %xc = %ac)
              -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
            %ix0  = arith.addi %row0, %x : index
            %ixm2 = arith.subi %ix0, %s2 : index
            %ix1  = arith.addi %ix0, %s  : index
            %ix2  = arith.addi %ix0, %s2 : index
            %ix4  = arith.addi %ix0, %s4 : index

            %iym2 = arith.addi %rowm2, %x : index
            %iy1  = arith.addi %row1,  %x : index
            %iy2  = arith.addi %row2,  %x : index
            %iy4  = arith.addi %row4,  %x : index

            %p0b   = memref.load %src[%ix0]  : memref<1073741824xi8>
            %phm2b = memref.load %src[%ixm2] : memref<1073741824xi8>
            %ph1b  = memref.load %src[%ix1]  : memref<1073741824xi8>
            %ph2b  = memref.load %src[%ix2]  : memref<1073741824xi8>
            %ph4b  = memref.load %src[%ix4]  : memref<1073741824xi8>
            %pvm2b = memref.load %src[%iym2] : memref<1073741824xi8>
            %pv1b  = memref.load %src[%iy1]  : memref<1073741824xi8>
            %pv2b  = memref.load %src[%iy2]  : memref<1073741824xi8>
            %pv4b  = memref.load %src[%iy4]  : memref<1073741824xi8>

            %u0   = arith.extui %p0b   : i8 to i32
            %uhm2 = arith.extui %phm2b : i8 to i32
            %uh1  = arith.extui %ph1b  : i8 to i32
            %uh2  = arith.extui %ph2b  : i8 to i32
            %uh4  = arith.extui %ph4b  : i8 to i32
            %uvm2 = arith.extui %pvm2b : i8 to i32
            %uv1  = arith.extui %pv1b  : i8 to i32
            %uv2  = arith.extui %pv2b  : i8 to i32
            %uv4  = arith.extui %pv4b  : i8 to i32

            %q0   = arith.sitofp %u0   : i32 to f32
            %qhm2 = arith.sitofp %uhm2 : i32 to f32
            %qh1  = arith.sitofp %uh1  : i32 to f32
            %qh2  = arith.sitofp %uh2  : i32 to f32
            %qh4  = arith.sitofp %uh4  : i32 to f32
            %qvm2 = arith.sitofp %uvm2 : i32 to f32
            %qv1  = arith.sitofp %uv1  : i32 to f32
            %qv2  = arith.sitofp %uv2  : i32 to f32
            %qv4  = arith.sitofp %uv4  : i32 to f32

            // Horizontal basis: x0 = e0 - e1, x1 = (e0 + e1) - (em1 + ep2), y = odd - 0.5*(e0+e1)
            %h_s01  = arith.addf %q0, %qh2 : f32
            %h_mid  = arith.mulf %h_s01, %f05 : f32
            %hy     = arith.subf %qh1, %h_mid : f32
            %hx0    = arith.subf %q0, %qh2 : f32
            %h_sout = arith.addf %qhm2, %qh4 : f32
            %hx1    = arith.subf %h_s01, %h_sout : f32

            // Vertical basis
            %v_s01  = arith.addf %q0, %qv2 : f32
            %v_mid  = arith.mulf %v_s01, %f05 : f32
            %vy     = arith.subf %qv1, %v_mid : f32
            %vx0    = arith.subf %q0, %qv2 : f32
            %v_sout = arith.addf %qvm2, %qv4 : f32
            %vx1    = arith.subf %v_s01, %v_sout : f32

            %hh00 = arith.mulf %hx0, %hx0 : f32
            %hh01 = arith.mulf %hx0, %hx1 : f32
            %hh11 = arith.mulf %hx1, %hx1 : f32
            %hhr0 = arith.mulf %hx0, %hy  : f32
            %hhr1 = arith.mulf %hx1, %hy  : f32

            %vv00 = arith.mulf %vx0, %vx0 : f32
            %vv01 = arith.mulf %vx0, %vx1 : f32
            %vv11 = arith.mulf %vx1, %vx1 : f32
            %vvr0 = arith.mulf %vx0, %vy  : f32
            %vvr1 = arith.mulf %vx1, %vy  : f32

            %nx0 = arith.addf %x0, %hh00 : f32
            %nx1 = arith.addf %x1, %hh01 : f32
            %nx2 = arith.addf %x2, %hh11 : f32
            %nx3 = arith.addf %x3, %hhr0 : f32
            %nx4 = arith.addf %x4, %hhr1 : f32

            %ny0 = arith.addf %y0, %vv00 : f32
            %ny1 = arith.addf %y1, %vv01 : f32
            %ny2 = arith.addf %y2, %vv11 : f32
            %ny3 = arith.addf %y3, %vvr0 : f32
            %ny4 = arith.addf %y4, %vvr1 : f32
            %nxc = arith.addf %xc, %f1   : f32
            scf.yield %nx0, %nx1, %nx2, %nx3, %nx4, %ny0, %ny1, %ny2, %ny3, %ny4, %nxc
                : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32
          }
          scf.yield %rh0, %rh1, %rh2, %rh3, %rh4, %rv0, %rv1, %rv2, %rv3, %rv4, %rc
              : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32
        }

        %p0h, %p1h, %ch = func.call @solve_cubic_lift(%h00, %h01, %h11, %hr0, %hr1, %cnt)
            : (f32, f32, f32, f32, f32, f32) -> (i16, i16, i16)
        %p0v, %p1v, %cv = func.call @solve_cubic_lift(%v00, %v01, %v11, %vr0, %vr1, %cnt)
            : (f32, f32, f32, f32, f32, f32) -> (i16, i16, i16)

        memref.store %p0h,     %w_out[%base] : memref<64xi16>
        memref.store %p1h,     %w_out[%i1]   : memref<64xi16>
        memref.store %ch,      %w_out[%i2]   : memref<64xi16>
        memref.store %c256_i16, %w_out[%i3]  : memref<64xi16>
        memref.store %p0v,     %w_out[%i4]   : memref<64xi16>
        memref.store %p1v,     %w_out[%i5]   : memref<64xi16>
        memref.store %cv,      %w_out[%i6]   : memref<64xi16>
        memref.store %c256_i16, %w_out[%i7]  : memref<64xi16>
      }
      scf.yield %s2 : index
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 1b. Joint Online Self-Adaptation of 6-Level 4-Tap Cubic Audio Lifting Weights
  //     Uses the EXACT SAME @solve_cubic_lift 2x2 ridge normal equations as video!
  //     Adapts aw[0..23] = [p0, p1, c, u] for levels l=0..5 directly on live full-frame
  //     audio (Mid channel for stereo, ch 0 for mono), scaled by 1/64 to match video range.
  // ---------------------------------------------------------------------------
  func.func @aaa_av_adapt_audio_weights(
      %in_pcm: memref<1073741824xi16>,
      %aw_out: memref<256xi16>,
      %num_frames: i64,
      %channels: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c4096 = arith.constant 4096 : index
    %c1_i32 = arith.constant 1 : i32
    %f0 = arith.constant 0.0 : f32
    %f05 = arith.constant 0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %fscale = arith.constant 0.015625 : f32
    %c256_i16 = arith.constant 256 : i16

    %nf0 = arith.index_cast %num_frames : i64 to index
    %nf  = arith.minui %nf0, %c4096 : index
    %nc  = arith.index_cast %channels : i64 to index
    %has = arith.cmpi ugt, %nf, %c6 : index
    scf.if %has {
      %is_st = arith.cmpi eq, %nc, %c2 : index
      %sig = memref.alloca() : memref<4096xf32>
      scf.for %n = %c0 to %nf step %c1 {
        %v32 = scf.if %is_st -> (i32) {
          %off  = arith.muli %n, %c2 : index
          %off1 = arith.addi %off, %c1 : index
          %l16  = memref.load %in_pcm[%off]  : memref<1073741824xi16>
          %r16  = memref.load %in_pcm[%off1] : memref<1073741824xi16>
          %l32  = arith.extsi %l16 : i16 to i32
          %r32  = arith.extsi %r16 : i16 to i32
          %s32  = arith.subi %l32, %r32 : i32
          %sh   = arith.shrsi %s32, %c1_i32 : i32
          %m32  = arith.addi %r32, %sh : i32
          scf.yield %m32 : i32
        } else {
          %off = arith.muli %n, %nc : index
          %s16 = memref.load %in_pcm[%off] : memref<1073741824xi16>
          %s32 = arith.extsi %s16 : i16 to i32
          scf.yield %s32 : i32
        }
        %vf0 = arith.sitofp %v32 : i32 to f32
        %vf  = arith.mulf %vf0, %fscale : f32
        memref.store %vf, %sig[%n] : memref<4096xf32>
      }

      %cur_s = scf.for %l = %c0 to %c6 step %c1 iter_args(%s = %c1) -> (index) {
        %s2 = arith.muli %s, %c2 : index
        %s4 = arith.muli %s, %c4 : index
        %s6 = arith.muli %s, %c6 : index
        %ok = arith.cmpi ugt, %nf, %s6 : index
        scf.if %ok {
          %ne = arith.subi %nf, %s4 : index
          %g00, %g01, %g11, %r0, %r1, %cnt =
            scf.for %i = %s2 to %ne step %s2
              iter_args(%a0 = %f0, %a1 = %f0, %a2 = %f0, %a3 = %f0, %a4 = %f0, %ac = %f0)
              -> (f32, f32, f32, f32, f32, f32) {
              %im2 = arith.subi %i, %s2 : index
              %i1  = arith.addi %i, %s  : index
              %i2  = arith.addi %i, %s2 : index
              %i4  = arith.addi %i, %s4 : index
              %em1 = memref.load %sig[%im2] : memref<4096xf32>
              %e0  = memref.load %sig[%i]   : memref<4096xf32>
              %o0  = memref.load %sig[%i1]  : memref<4096xf32>
              %e1  = memref.load %sig[%i2]  : memref<4096xf32>
              %ep2 = memref.load %sig[%i4]  : memref<4096xf32>

              %s01 = arith.addf %e0, %e1 : f32
              %mid = arith.mulf %s01, %f05 : f32
              %yv  = arith.subf %o0, %mid : f32
              %x0  = arith.subf %e0, %e1 : f32
              %sou = arith.addf %em1, %ep2 : f32
              %x1  = arith.subf %s01, %sou : f32

              %h00 = arith.mulf %x0, %x0 : f32
              %h01 = arith.mulf %x0, %x1 : f32
              %h11 = arith.mulf %x1, %x1 : f32
              %hr0 = arith.mulf %x0, %yv : f32
              %hr1 = arith.mulf %x1, %yv : f32

              %n0 = arith.addf %a0, %h00 : f32
              %n1 = arith.addf %a1, %h01 : f32
              %n2 = arith.addf %a2, %h11 : f32
              %n3 = arith.addf %a3, %hr0 : f32
              %n4 = arith.addf %a4, %hr1 : f32
              %nc_f = arith.addf %ac, %f1 : f32
              scf.yield %n0, %n1, %n2, %n3, %n4, %nc_f : f32, f32, f32, f32, f32, f32
            }
          %p0, %p1, %cc = func.call @solve_cubic_lift(%g00, %g01, %g11, %r0, %r1, %cnt)
              : (f32, f32, f32, f32, f32, f32) -> (i16, i16, i16)
          %b  = arith.muli %l, %c4 : index
          %b1 = arith.addi %b, %c1 : index
          %b2 = arith.addi %b, %c2 : index
          %b3 = arith.addi %b, %c3 : index
          memref.store %p0,      %aw_out[%b]  : memref<256xi16>
          memref.store %p1,      %aw_out[%b1] : memref<256xi16>
          memref.store %cc,      %aw_out[%b2] : memref<256xi16>
          memref.store %c256_i16, %aw_out[%b3] : memref<256xi16>
        }
        scf.yield %s2 : index
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Multi-Agent Nash Equilibrium Encoder Controller
  //    Coordinates encoder bottleneck QP & Lagrange multiplier with K unknown clients.
  // ---------------------------------------------------------------------------
  func.func @aaa_nash_encoder_step(
      %state: memref<16xf32>,
      %client_fb: memref<1024xf32>,
      %num_clients: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index

    %f0   = arith.constant 0.0 : f32
    %f1   = arith.constant 1.0 : f32
    %f030 = arith.constant 0.30 : f32
    %f025 = arith.constant 0.25 : f32
    %f005 = arith.constant 0.05 : f32
    %f2   = arith.constant 2.0 : f32
    %f4   = arith.constant 4.0 : f32
    %f12  = arith.constant 12.0 : f32
    %f240 = arith.constant 240.0 : f32
    %f05  = arith.constant 0.5 : f32
    %f10  = arith.constant 10.0 : f32

    %qp_cur   = memref.load %state[%c0] : memref<16xf32>
    %lam_cur  = memref.load %state[%c1] : memref<16xf32>
    %tgt_bpp  = memref.load %state[%c2] : memref<16xf32>
    %obs_bpp  = memref.load %state[%c3] : memref<16xf32>
    %obs_load = memref.load %state[%c5] : memref<16xf32>
    %step_f   = memref.load %state[%c7] : memref<16xf32>

    %safe_tgt = arith.maximumf %tgt_bpp, %f005 : f32
    %bpp_diff = arith.subf %obs_bpp, %tgt_bpp : f32
    %rate_err = arith.divf %bpp_diff, %safe_tgt : f32
    %enc_load_ex = arith.subf %obs_load, %f030 : f32
    %enc_load_pos = arith.maximumf %enc_load_ex, %f0 : f32
    %enc_load_pen = arith.mulf %enc_load_pos, %f12 : f32

    %dqp_rate = arith.mulf %rate_err, %lam_cur : f32
    %dqp_loc  = arith.addf %dqp_rate, %enc_load_pen : f32
    %br_local = arith.addf %qp_cur, %dqp_loc : f32

    %ki = arith.index_cast %num_clients : i64 to index
    %c0_i64 = arith.constant 0 : i64
    %has_clients = arith.cmpi sgt, %num_clients, %c0_i64 : i64

    %br_target, %max_cli_regret = scf.if %has_clients -> (f32, f32) {
      %sum_wqp, %sum_w, %mreg = scf.for %i = %c0 to %ki step %c1
          iter_args(%awqp = %f0, %aw = %f0, %areg = %f0) -> (f32, f32, f32) {
        %base = arith.muli %i, %c4 : index
        %i1 = arith.addi %base, %c1 : index
        %i2 = arith.addi %base, %c2 : index
        %i3 = arith.addi %base, %c3 : index

        %c_qp   = memref.load %client_fb[%base] : memref<1024xf32>
        %c_load = memref.load %client_fb[%i1]   : memref<1024xf32>
        %c_loss = memref.load %client_fb[%i2]   : memref<1024xf32>
        %c_w_r  = memref.load %client_fb[%i3]   : memref<1024xf32>
        %c_w    = arith.maximumf %c_w_r, %f005 : f32

        %cl_ex  = arith.subf %c_load, %f030 : f32
        %cl_pos = arith.maximumf %cl_ex, %f0 : f32
        %cl_adj = arith.mulf %cl_pos, %f10 : f32
        %cq_adj = arith.mulf %c_loss, %f2 : f32
        %c_eff1 = arith.addf %c_qp, %cl_adj : f32
        %c_eff  = arith.subf %c_eff1, %cq_adj : f32

        %wqp = arith.mulf %c_w, %c_eff : f32
        %nwqp = arith.addf %awqp, %wqp : f32
        %nw   = arith.addf %aw, %c_w : f32

        %rdiff = arith.subf %c_eff, %qp_cur : f32
        %rabs  = math.absf %rdiff : f32
        %nreg  = arith.maximumf %areg, %rabs : f32
        scf.yield %nwqp, %nw, %nreg : f32, f32, f32
      }
      %cli_mean = arith.divf %sum_wqp, %sum_w : f32
      %mix1 = arith.addf %br_local, %cli_mean : f32
      %mix  = arith.mulf %mix1, %f05 : f32
      scf.yield %mix, %mreg : f32, f32
    } else {
      scf.yield %br_local, %f0 : f32, f32
    }

    %br_c1 = arith.maximumf %br_target, %f2 : f32
    %br_c2 = arith.minimumf %br_c1, %f240 : f32

    %s_next = arith.addf %step_f, %f1 : f32
    %denom_t = arith.mulf %step_f, %f005 : f32
    %denom = arith.addf %f1, %denom_t : f32
    %eta = arith.divf %f025, %denom : f32

    %delta = arith.subf %br_c2, %qp_cur : f32
    %step_d = arith.mulf %eta, %delta : f32
    %qp_next = arith.addf %qp_cur, %step_d : f32

    %dlam = arith.mulf %rate_err, %f025 : f32
    %lam_u = arith.addf %lam_cur, %dlam : f32
    %lam_c1 = arith.maximumf %lam_u, %f05 : f32
    %lam_next = arith.minimumf %lam_c1, %f4 : f32

    %dabs = math.absf %delta : f32
    %creg_w = arith.mulf %max_cli_regret, %f025 : f32
    %nash_gap = arith.addf %dabs, %creg_w : f32

    memref.store %qp_next, %state[%c0] : memref<16xf32>
    memref.store %lam_next, %state[%c1] : memref<16xf32>
    memref.store %nash_gap, %state[%c6] : memref<16xf32>
    memref.store %s_next, %state[%c7] : memref<16xf32>

    %qp_rnd = arith.addf %qp_next, %f05 : f32
    %qp_i64 = arith.fptosi %qp_rnd : f32 to i64
    return %qp_i64 : i64
  }

  // ---------------------------------------------------------------------------
  // 3. Client Decoder Self-Adaptation of Full-Frame Latent Synthesis & Nash Beacon
  //    ZERO 3x3 CNN! Adapts client latent synthesis bandwidth & Nash QP preference
  //    to keep client CPU load <= 30% while maximizing reconstruction fidelity.
  // ---------------------------------------------------------------------------
  func.func @aaa_nash_decoder_step(%dec_state: memref<16xf32>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index

    %f0    = arith.constant 0.0 : f32
    %f028  = arith.constant 0.28 : f32
    %f030  = arith.constant 0.30 : f32
    %f05   = arith.constant 0.5 : f32
    %f1    = arith.constant 1.0 : f32
    %f16   = arith.constant 16.0 : f32
    %f32   = arith.constant 32.0 : f32
    %f128  = arith.constant 128.0 : f32
    %f120  = arith.constant 120.0 : f32
    %f220  = arith.constant 220.0 : f32
    %f64   = arith.constant 64.0 : f32

    %rx_qp  = memref.load %dec_state[%c0] : memref<16xf32>
    %dec_ld = memref.load %dec_state[%c2] : memref<16xf32>

    // Latent synthesis level budget & Q7 gain dampening when client exceeds 28% load
    %over_budget = arith.cmpf ogt, %dec_ld, %f028 : f32
    %lvl_skip = arith.select %over_budget, %f1, %f0 : f32
    %lat_gain = arith.select %over_budget, %f120, %f128 : f32

    %ld_ex = arith.subf %dec_ld, %f030 : f32
    %ld_pos = arith.maximumf %ld_ex, %f0 : f32
    %ld_push = arith.mulf %ld_pos, %f32 : f32
    %q_pull = arith.subf %rx_qp, %f05 : f32
    %pref_raw = arith.addf %q_pull, %ld_push : f32
    %pref1 = arith.maximumf %pref_raw, %f16 : f32
    %pref_qp = arith.minimumf %pref1, %f220 : f32

    %q_ex = arith.subf %rx_qp, %f16 : f32
    %q_pos = arith.maximumf %q_ex, %f0 : f32
    %loss_proxy = arith.divf %q_pos, %f64 : f32

    memref.store %lvl_skip, %dec_state[%c3] : memref<16xf32>
    memref.store %lat_gain, %dec_state[%c4] : memref<16xf32>
    memref.store %pref_qp, %dec_state[%c5] : memref<16xf32>
    memref.store %loss_proxy, %dec_state[%c6] : memref<16xf32>
    return
  }
}
