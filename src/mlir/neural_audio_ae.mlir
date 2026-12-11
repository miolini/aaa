// Adaptive Audio-visual Autoencoder (AAA3) — Full-Frame Joint Multimodal 1D Neural Audio AE (Pure MLIR)
//
// ZERO audio resampling, ZERO 8-sample block chunking:
//   Processes the ENTIRE native audio frame per channel (e.g. 1470 @ 44.1 kHz or 1600 @ 48 kHz,
//   internally edge-padded to a multiple of 64 and cropped back to exact N) through a continuous
//   6-level 1D learned convolutional lifting neural autoencoder (i32 overflow-free exact inverse)
//   coupled to the full-frame video autoencoder via a shared cross-modal bridge:
//     1. @aaa_av_extract_video_ctx_ff : Extracts 8-dim visual context e_V from quantized video LL5.
//     2. @aaa_ff_audio_init_weights   : Initializes 6-level 1D lifting conv weights + W_v2a[8x8].
//     3. @aaa_ff_audio_encode_joint   : Full-frame 6-level 1D lifting encode + perceptual band
//                                       soft-shrinkage bottleneck + 1-bit band-active flags +
//                                       online cross-modal LMS W_v2a + acoustic salience ctx_a.
//     4. @aaa_ff_audio_decode_joint   : Bit-exact full-frame client decoder (0 drift!).

module {
  func.func private @clamp_i16(%v: i32) -> i16 {
    %lo = arith.constant -32768 : i32
    %hi = arith.constant 32767 : i32
    %c1 = arith.minsi %v, %hi : i32
    %c2 = arith.maxsi %c1, %lo : i32
    %r  = arith.trunci %c2 : i32 to i16
    return %r : i16
  }

  func.func private @sign32(%v: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cn1 = arith.constant -1 : i32
    %p = arith.cmpi sgt, %v, %c0 : i32
    %n = arith.cmpi slt, %v, %c0 : i32
    %r1 = arith.select %p, %c1, %c0 : i32
    %r2 = arith.select %n, %cn1, %r1 : i32
    return %r2 : i32
  }

  // ---------------------------------------------------------------------------
  // 1. Extract 8-dim Shared Visual Latent Context e_V from Full-Frame Coarse LL5
  //    Computed purely from quantized/dequantized LL5 in z_y[0..ll_h, 0..ll_w]
  //    => 100% bit-exact on Encoder & Decoder (0 extra bits!).
  // ---------------------------------------------------------------------------
  func.func @aaa_av_extract_video_ctx_ff(
      %z_y: memref<1073741824xi16>,
      %stride: i64,
      %ll_w: i64,
      %ll_h: i64,
      %ctx_v: memref<16xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index

    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i32
    %cn255 = arith.constant -255 : i32

    %st = arith.index_cast %stride : i64 to index
    %wi = arith.index_cast %ll_w : i64 to index
    %hi = arith.index_cast %ll_h : i64 to index
    %hw = arith.divui %wi, %c2 : index
    %hh = arith.divui %hi, %c2 : index

    %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7 =
      scf.for %y = %c0 to %hi step %c1
        iter_args(%s0 = %z64, %s1 = %z64, %s2 = %z64, %s3 = %z64,
                  %s4 = %z64, %s5 = %z64, %s6 = %z64, %s7 = %z64)
        -> (i64, i64, i64, i64, i64, i64, i64, i64) {
      %row = arith.muli %y, %st : index
      %has_up = arith.cmpi ugt, %y, %c0 : index
      %ym1 = arith.subi %y, %c1 : index
      %row_up = arith.muli %ym1, %st : index
      %is_top = arith.cmpi ult, %y, %hh : index

      %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 =
        scf.for %x = %c0 to %wi step %c1
          iter_args(%b0 = %s0, %b1 = %s1, %b2 = %s2, %b3 = %s3,
                    %b4 = %s4, %b5 = %s5, %b6 = %s6, %b7 = %s7)
          -> (i64, i64, i64, i64, i64, i64, i64, i64) {
        %idx = arith.addi %row, %x : index
        %v16 = memref.load %z_y[%idx] : memref<1073741824xi16>
        %v = arith.extsi %v16 : i16 to i64
        %av = math.absi %v : i64

        %has_l = arith.cmpi ugt, %x, %c0 : index
        %gh = scf.if %has_l -> (i64) {
          %xm1 = arith.subi %x, %c1 : index
          %il = arith.addi %row, %xm1 : index
          %vl16 = memref.load %z_y[%il] : memref<1073741824xi16>
          %vl = arith.extsi %vl16 : i16 to i64
          %d = arith.subi %v, %vl : i64
          %ad = math.absi %d : i64
          scf.yield %ad : i64
        } else {
          scf.yield %z64 : i64
        }

        %gv = scf.if %has_up -> (i64) {
          %iu = arith.addi %row_up, %x : index
          %vu16 = memref.load %z_y[%iu] : memref<1073741824xi16>
          %vu = arith.extsi %vu16 : i16 to i64
          %d = arith.subi %v, %vu : i64
          %ad = math.absi %d : i64
          scf.yield %ad : i64
        } else {
          scf.yield %z64 : i64
        }

        %is_left = arith.cmpi ult, %x, %hw : index
        %dl = arith.select %is_left, %av, %z64 : i64
        %dr = arith.select %is_left, %z64, %av : i64
        %dt = arith.select %is_top, %av, %z64 : i64
        %db = arith.select %is_top, %z64, %av : i64

        %n0 = arith.addi %b0, %av : i64
        %n1 = arith.addi %b1, %v  : i64
        %n2 = arith.addi %b2, %gh : i64
        %n3 = arith.addi %b3, %gv : i64
        %n4 = arith.addi %b4, %dl : i64
        %n5 = arith.addi %b5, %dr : i64
        %n6 = arith.addi %b6, %dt : i64
        %n7 = arith.addi %b7, %db : i64
        scf.yield %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7 : i64, i64, i64, i64, i64, i64, i64, i64
      }
      scf.yield %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 : i64, i64, i64, i64, i64, i64, i64, i64
    }

    %tot0 = arith.muli %ll_w, %ll_h : i64
    %tot = arith.maxsi %tot0, %c1_64 : i64
    %q0 = arith.divsi %a0, %tot : i64
    %q1 = arith.divsi %a1, %tot : i64
    %q2 = arith.divsi %a2, %tot : i64
    %q3 = arith.divsi %a3, %tot : i64
    %q4 = arith.divsi %a4, %tot : i64
    %q5 = arith.divsi %a5, %tot : i64
    %q6 = arith.divsi %a6, %tot : i64
    %q7 = arith.divsi %a7, %tot : i64

    %t0 = arith.trunci %q0 : i64 to i32
    %t1 = arith.trunci %q1 : i64 to i32
    %t2 = arith.trunci %q2 : i64 to i32
    %t3 = arith.trunci %q3 : i64 to i32
    %t4 = arith.trunci %q4 : i64 to i32
    %t5 = arith.trunci %q5 : i64 to i32
    %t6 = arith.trunci %q6 : i64 to i32
    %t7 = arith.trunci %q7 : i64 to i32

    %e0 = arith.minsi %c255, %t0 : i32
    %e1a = arith.minsi %c255, %t1 : i32
    %e1 = arith.maxsi %cn255, %e1a : i32
    %e2 = arith.minsi %c255, %t2 : i32
    %e3 = arith.minsi %c255, %t3 : i32
    %e4 = arith.minsi %c255, %t4 : i32
    %e5 = arith.minsi %c255, %t5 : i32
    %e6 = arith.minsi %c255, %t6 : i32
    %e7 = arith.minsi %c255, %t7 : i32

    memref.store %e0, %ctx_v[%c0] : memref<16xi32>
    memref.store %e1, %ctx_v[%c1] : memref<16xi32>
    memref.store %e2, %ctx_v[%c2] : memref<16xi32>
    memref.store %e3, %ctx_v[%c3] : memref<16xi32>
    memref.store %e4, %ctx_v[%c4] : memref<16xi32>
    memref.store %e5, %ctx_v[%c5] : memref<16xi32>
    memref.store %e6, %ctx_v[%c6] : memref<16xi32>
    memref.store %e7, %ctx_v[%c7] : memref<16xi32>
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Initialize 6-Level Full-Frame 1D Learned Lifting Audio Weights + W_v2a
  //    aw[0..23]:    6 levels x 4 Q10 weights [p0, p1, u0, u1] = [512, 512, 256, 256]
  //    aw[128..191]: W_v2a[8][8] cross-modal bridge (Q8, initialized 0, online LMS)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_audio_init_weights(%aw: memref<256xi16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c256 = arith.constant 256 : index
    %z16 = arith.constant 0 : i16
    %c512 = arith.constant 512 : i16
    %c256_16 = arith.constant 256 : i16

    scf.for %i = %c0 to %c256 step %c1 {
      memref.store %z16, %aw[%i] : memref<256xi16>
    }
    scf.for %l = %c0 to %c6 step %c1 {
      %b = arith.muli %l, %c4 : index
      %b1 = arith.addi %b, %c1 : index
      %b2 = arith.addi %b, %c2 : index
      %b3 = arith.addi %b, %c3 : index
      memref.store %c512, %aw[%b]  : memref<256xi16>
      memref.store %c512, %aw[%b1] : memref<256xi16>
      memref.store %c256_16, %aw[%b2] : memref<256xi16>
      memref.store %c256_16, %aw[%b3] : memref<256xi16>
    }
    return
  }

  // Internal helper: 1D forward learned lifting on buf[0..cur_n-1]
  func.func private @lift1d_fwd(
      %buf: memref<4096xi32>,
      %ev: memref<2052xi32>,
      %od: memref<2052xi32>,
      %dt: memref<2052xi32>,
      %cur_n: index,
      %p0: i32, %p1: i32, %u0: i32, %u1: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10 : i32

    %m = arith.divui %cur_n, %c2 : index
    %mm1 = arith.subi %m, %c1 : index

    scf.for %i = %c0 to %m step %c1 {
      %i2 = arith.muli %i, %c2 : index
      %i2p1 = arith.addi %i2, %c1 : index
      %ve = memref.load %buf[%i2] : memref<4096xi32>
      %vo = memref.load %buf[%i2p1] : memref<4096xi32>
      memref.store %ve, %ev[%i] : memref<2052xi32>
      memref.store %vo, %od[%i] : memref<2052xi32>
    }
    %elast = memref.load %ev[%mm1] : memref<2052xi32>
    memref.store %elast, %ev[%m] : memref<2052xi32>

    scf.for %i = %c0 to %m step %c1 {
      %ip1 = arith.addi %i, %c1 : index
      %e0 = memref.load %ev[%i] : memref<2052xi32>
      %e1 = memref.load %ev[%ip1] : memref<2052xi32>
      %o0 = memref.load %od[%i] : memref<2052xi32>
      %m0 = arith.muli %e0, %p0 : i32
      %m1 = arith.muli %e1, %p1 : i32
      %s0 = arith.addi %m0, %m1 : i32
      %sr = arith.addi %s0, %c512 : i32
      %pr = arith.shrsi %sr, %c10 : i32
      %dv = arith.subi %o0, %pr : i32
      memref.store %dv, %dt[%i] : memref<2052xi32>
      %di = arith.addi %m, %i : index
      memref.store %dv, %buf[%di] : memref<4096xi32>
    }

    // Coarse update i = 0 (mirror dt[-1] = dt[0])
    %d0 = memref.load %dt[%c0] : memref<2052xi32>
    %e00 = memref.load %ev[%c0] : memref<2052xi32>
    %u00 = arith.muli %d0, %u0 : i32
    %u01 = arith.muli %d0, %u1 : i32
    %us0 = arith.addi %u00, %u01 : i32
    %ur0 = arith.addi %us0, %c512 : i32
    %up0 = arith.shrsi %ur0, %c10 : i32
    %cv0 = arith.addi %e00, %up0 : i32
    memref.store %cv0, %buf[%c0] : memref<4096xi32>

    scf.for %i = %c1 to %m step %c1 {
      %im1 = arith.subi %i, %c1 : index
      %dm = memref.load %dt[%im1] : memref<2052xi32>
      %dc = memref.load %dt[%i] : memref<2052xi32>
      %ei = memref.load %ev[%i] : memref<2052xi32>
      %um = arith.muli %dm, %u0 : i32
      %uc = arith.muli %dc, %u1 : i32
      %us = arith.addi %um, %uc : i32
      %ur = arith.addi %us, %c512 : i32
      %up = arith.shrsi %ur, %c10 : i32
      %cv = arith.addi %ei, %up : i32
      memref.store %cv, %buf[%i] : memref<4096xi32>
    }
    return
  }

  // Internal helper: exact bit-for-bit inverse 1D learned lifting on buf[0..cur_n-1]
  func.func private @lift1d_inv(
      %buf: memref<4096xi32>,
      %ev: memref<2052xi32>,
      %od: memref<2052xi32>,
      %dt: memref<2052xi32>,
      %cur_n: index,
      %p0: i32, %p1: i32, %u0: i32, %u1: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c512 = arith.constant 512 : i32
    %c10  = arith.constant 10 : i32

    %m = arith.divui %cur_n, %c2 : index
    %mm1 = arith.subi %m, %c1 : index

    scf.for %i = %c0 to %m step %c1 {
      %di = arith.addi %m, %i : index
      %dv = memref.load %buf[%di] : memref<4096xi32>
      memref.store %dv, %dt[%i] : memref<2052xi32>
    }

    // Undo coarse update: ev[i] = c[i] - ((u0*dt[i-1] + u1*dt[i] + 512) >> 10)
    %d0 = memref.load %dt[%c0] : memref<2052xi32>
    %c00 = memref.load %buf[%c0] : memref<4096xi32>
    %u00 = arith.muli %d0, %u0 : i32
    %u01 = arith.muli %d0, %u1 : i32
    %us0 = arith.addi %u00, %u01 : i32
    %ur0 = arith.addi %us0, %c512 : i32
    %up0 = arith.shrsi %ur0, %c10 : i32
    %ev0 = arith.subi %c00, %up0 : i32
    memref.store %ev0, %ev[%c0] : memref<2052xi32>

    scf.for %i = %c1 to %m step %c1 {
      %im1 = arith.subi %i, %c1 : index
      %dm = memref.load %dt[%im1] : memref<2052xi32>
      %dc = memref.load %dt[%i] : memref<2052xi32>
      %ci = memref.load %buf[%i] : memref<4096xi32>
      %um = arith.muli %dm, %u0 : i32
      %uc = arith.muli %dc, %u1 : i32
      %us = arith.addi %um, %uc : i32
      %ur = arith.addi %us, %c512 : i32
      %up = arith.shrsi %ur, %c10 : i32
      %evi = arith.subi %ci, %up : i32
      memref.store %evi, %ev[%i] : memref<2052xi32>
    }
    %elast = memref.load %ev[%mm1] : memref<2052xi32>
    memref.store %elast, %ev[%m] : memref<2052xi32>

    // Undo detail predict & interleave
    scf.for %i = %c0 to %m step %c1 {
      %ip1 = arith.addi %i, %c1 : index
      %e0 = memref.load %ev[%i] : memref<2052xi32>
      %e1 = memref.load %ev[%ip1] : memref<2052xi32>
      %dv = memref.load %dt[%i] : memref<2052xi32>
      %m0 = arith.muli %e0, %p0 : i32
      %m1 = arith.muli %e1, %p1 : i32
      %s0 = arith.addi %m0, %m1 : i32
      %sr = arith.addi %s0, %c512 : i32
      %pr = arith.shrsi %sr, %c10 : i32
      %ov = arith.addi %dv, %pr : i32
      %i2 = arith.muli %i, %c2 : index
      %i2p1 = arith.addi %i2, %c1 : index
      memref.store %e0, %buf[%i2] : memref<4096xi32>
      memref.store %ov, %buf[%i2p1] : memref<4096xi32>
    }
    return
  }

  // Helper: perceptual band qstep for band b in 0..6 (A6, D6, D5, D4, D3, D2, D1)
  func.func private @audio_band_qstep(%qa: i32, %b: index) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c1_32 = arith.constant 1 : i32
    %c2_32 = arith.constant 2 : i32
    %c4_32 = arith.constant 4 : i32
    %c8_32 = arith.constant 8 : i32
    %c16_32 = arith.constant 16 : i32

    %is0 = arith.cmpi eq, %b, %c0 : index
    %is1 = arith.cmpi eq, %b, %c1 : index
    %is2 = arith.cmpi eq, %b, %c2 : index
    %is3 = arith.cmpi eq, %b, %c3 : index
    %is4 = arith.cmpi eq, %b, %c4 : index
    %is5 = arith.cmpi eq, %b, %c5 : index

    %q0 = arith.divsi %qa, %c4_32 : i32
    %q1 = arith.divsi %qa, %c2_32 : i32
    %q3 = arith.muli %qa, %c2_32 : i32
    %q4 = arith.muli %qa, %c4_32 : i32
    %q5 = arith.muli %qa, %c8_32 : i32
    %q6 = arith.muli %qa, %c16_32 : i32

    %r5 = arith.select %is5, %q5, %q6 : i32
    %r4 = arith.select %is4, %q4, %r5 : i32
    %r3 = arith.select %is3, %q3, %r4 : i32
    %r2 = arith.select %is2, %qa, %r3 : i32
    %r1 = arith.select %is1, %q1, %r2 : i32
    %r0 = arith.select %is0, %q0, %r1 : i32
    %ret = arith.maxsi %r0, %c1_32 : i32
    return %ret : i32
  }

  // ---------------------------------------------------------------------------
  // 3. Full-Frame Joint Multimodal 1D Neural Audio Autoencoder ENCODE
  //    lat_out is channel-planar: channel ch occupies [ch*Np .. (ch+1)*Np - 1]
  //    with 7 contiguous subbands: A6[0..m6), D6[m6..2m6), ..., D1[Np/2..Np).
  //    band_flags_out[ch*8 + b] = 1 if band b has any nonzero neuron, else 0.
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_audio_encode_joint(
      %in_pcm: memref<1073741824xi16>,
      %lat_out: memref<1073741824xi16>,
      %rec_pcm_out: memref<1073741824xi16>,
      %band_flags_out: memref<64xi8>,
      %aw: memref<256xi16>,
      %ctx_v: memref<16xi32>,
      %ctx_a: memref<16xi32>,
      %num_frames: i64,
      %channels: i64,
      %qa_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c63 = arith.constant 63 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c4096 = arith.constant 4096 : index

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c512_b = arith.constant 512 : i32
    %cn512_b = arith.constant -512 : i32
    %z8 = arith.constant 0 : i8
    %o8 = arith.constant 1 : i8
    %z16 = arith.constant 0 : i16
    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64

    %qa_r = arith.trunci %qa_i64 : i64 to i32
    %qa = arith.maxsi %qa_r, %c1_i32 : i32

    %nf0 = arith.index_cast %num_frames : i64 to index
    %nf = arith.minui %nf0, %c4096 : index
    %has_nf = arith.cmpi ugt, %nf, %c0 : index
    scf.if %has_nf {
      %nc = arith.index_cast %channels : i64 to index
      %np0 = arith.addi %nf, %c63 : index
      %np1 = arith.divui %np0, %c64 : index
      %np  = arith.muli %np1, %c64 : index
      %m6  = arith.divui %np, %c64 : index
      %nfm1 = arith.subi %nf, %c1 : index

      %buf = memref.alloca() : memref<4096xi32>
      %ms_tmp = memref.alloca() : memref<4096xi32>
      %ev  = memref.alloca() : memref<2052xi32>
      %od  = memref.alloca() : memref<2052xi32>
      %dt  = memref.alloca() : memref<2052xi32>
      %pred_v2a = memref.alloca() : memref<8xi32>
      %last_a6  = memref.alloca() : memref<8xi32>
      %tot_e_ref = memref.alloca() : memref<1xi64>
      memref.store %z64, %tot_e_ref[%c0] : memref<1xi64>
      %is_stereo = arith.cmpi eq, %nc, %c2 : index

      // Precompute cross-modal video->audio latent bias pred_v2a[k] = (W_v2a[k] . e_V + 128) >> 8
      scf.for %k = %c0 to %c8 step %c1 {
        %k8 = arith.muli %k, %c8 : index
        %wbase = arith.addi %c128, %k8 : index
        %dot = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
          %wi = arith.addi %wbase, %j : index
          %w16 = memref.load %aw[%wi] : memref<256xi16>
          %w32 = arith.extsi %w16 : i16 to i32
          %evv = memref.load %ctx_v[%j] : memref<16xi32>
          %p   = arith.muli %w32, %evv : i32
          %n   = arith.addi %acc, %p : i32
          scf.yield %n : i32
        }
        %dr = arith.addi %dot, %c128_i32 : i32
        %ds = arith.shrsi %dr, %c8_i32 : i32
        memref.store %ds, %pred_v2a[%k] : memref<8xi32>
        memref.store %c0_i32, %last_a6[%k] : memref<8xi32>
      }

      scf.for %ch = %c0 to %nc step %c1 {
        %ch_lat_base = arith.muli %ch, %np : index
        %ch_flg_base = arith.muli %ch, %c8 : index

        // Load full channel audio frame into buf[0..nf-1] (exact reversible M/S lifting for stereo!)
        scf.if %is_stereo {
          %is_mid = arith.cmpi eq, %ch, %c0 : index
          scf.for %n = %c0 to %nf step %c1 {
            %off = arith.muli %n, %c2 : index
            %off1 = arith.addi %off, %c1 : index
            %l16 = memref.load %in_pcm[%off]  : memref<1073741824xi16>
            %r16 = memref.load %in_pcm[%off1] : memref<1073741824xi16>
            %l32 = arith.extsi %l16 : i16 to i32
            %r32 = arith.extsi %r16 : i16 to i32
            %s32 = arith.subi %l32, %r32 : i32
            %sh  = arith.shrsi %s32, %c1_i32 : i32
            %m32 = arith.addi %r32, %sh : i32
            %v32 = arith.select %is_mid, %m32, %s32 : i32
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

        // 6-level full-frame 1D learned convolutional lifting forward
        %final_n = scf.for %l = %c0 to %c6 step %c1 iter_args(%cn = %np) -> (index) {
          %wb = arith.muli %l, %c4 : index
          %wb1 = arith.addi %wb, %c1 : index
          %wb2 = arith.addi %wb, %c2 : index
          %wb3 = arith.addi %wb, %c3 : index
          %p0s = memref.load %aw[%wb]  : memref<256xi16>
          %p1s = memref.load %aw[%wb1] : memref<256xi16>
          %u0s = memref.load %aw[%wb2] : memref<256xi16>
          %u1s = memref.load %aw[%wb3] : memref<256xi16>
          %p0 = arith.extsi %p0s : i16 to i32
          %p1 = arith.extsi %p1s : i16 to i32
          %u0 = arith.extsi %u0s : i16 to i32
          %u1 = arith.extsi %u1s : i16 to i32
          func.call @lift1d_fwd(%buf, %ev, %od, %dt, %cn, %p0, %p1, %u0, %u1)
              : (memref<4096xi32>, memref<2052xi32>, memref<2052xi32>, memref<2052xi32>, index, i32, i32, i32, i32) -> ()
          %hn = arith.divui %cn, %c2 : index
          scf.yield %hn : index
        }

        // Band 0 (A6): [0 .. m6) with causal + cross-modal video->audio prediction
        %q0 = func.call @audio_band_qstep(%qa, %c0) : (i32, index) -> i32
        %q0_half = arith.divsi %q0, %c2_i32 : i32
        %a6_or, %a6_prev = scf.for %i = %c0 to %m6 step %c1 iter_args(%or0 = %z16, %pv = %c0_i32) -> (i16, i32) {
          %zk = memref.load %buf[%i] : memref<4096xi32>
          %k8 = arith.remui %i, %c8 : index
          %zv = memref.load %pred_v2a[%k8] : memref<8xi32>
          %pv3 = arith.muli %pv, %c3_i32 : i32
          %pvd = arith.shrsi %pv3, %c2_i32 : i32
          %zpred = arith.addi %pvd, %zv : i32
          %err = arith.subi %zk, %zpred : i32
          %is_n = arith.cmpi slt, %err, %c0_i32 : i32
          %ae = math.absi %err : i32
          %qn = arith.addi %ae, %q0_half : i32
          %aq = arith.divsi %qn, %q0 : i32
          %naq = arith.subi %c0_i32, %aq : i32
          %qv = arith.select %is_n, %naq, %aq : i32
          %q16 = func.call @clamp_i16(%qv) : (i32) -> i16
          %q32 = arith.extsi %q16 : i16 to i32
          %lidx = arith.addi %ch_lat_base, %i : index
          memref.store %q16, %lat_out[%lidx] : memref<1073741824xi16>
          %dq = arith.muli %q32, %q0 : i32
          %zrec = arith.addi %zpred, %dq : i32
          memref.store %zrec, %buf[%i] : memref<4096xi32>
          %is_first8 = arith.cmpi ult, %i, %c8 : index
          scf.if %is_first8 {
            memref.store %zrec, %last_a6[%i] : memref<8xi32>
          }
          %az = math.absi %zrec : i32
          %az64 = arith.extsi %az : i32 to i64
          %eo = memref.load %tot_e_ref[%c0] : memref<1xi64>
          %en = arith.addi %eo, %az64 : i64
          memref.store %en, %tot_e_ref[%c0] : memref<1xi64>
          %nor = arith.ori %or0, %q16 : i16
          scf.yield %nor, %zrec : i16, i32
        }
        %a6_nz = arith.cmpi ne, %a6_or, %z16 : i16
        %a6_fl = arith.select %a6_nz, %o8, %z8 : i8
        memref.store %a6_fl, %band_flags_out[%ch_flg_base] : memref<64xi8>

        // Bands 1..6 (D6..D1): [off .. off+len) perceptual soft-shrinkage bottleneck
        %end_off = scf.for %b = %c1 to %c7 step %c1 iter_args(%boff = %m6) -> (index) {
          %qb = func.call @audio_band_qstep(%qa, %b) : (i32, index) -> i32
          %qb_num = arith.muli %qb, %c3_i32 : i32
          %qb_bias = arith.divsi %qb_num, %c8_i32 : i32
          %bend = arith.addi %boff, %boff : index
          %bor = scf.for %i = %boff to %bend step %c1 iter_args(%acc_or = %z16) -> (i16) {
            %zk = memref.load %buf[%i] : memref<4096xi32>
            %is_n = arith.cmpi slt, %zk, %c0_i32 : i32
            %az = math.absi %zk : i32
            %qn = arith.addi %az, %qb_bias : i32
            %aq = arith.divsi %qn, %qb : i32
            %naq = arith.subi %c0_i32, %aq : i32
            %qv = arith.select %is_n, %naq, %aq : i32
            %q16 = func.call @clamp_i16(%qv) : (i32) -> i16
            %q32 = arith.extsi %q16 : i16 to i32
            %lidx = arith.addi %ch_lat_base, %i : index
            memref.store %q16, %lat_out[%lidx] : memref<1073741824xi16>
            %dq = arith.muli %q32, %qb : i32
            memref.store %dq, %buf[%i] : memref<4096xi32>
            %adq = math.absi %dq : i32
            %adq64 = arith.extsi %adq : i32 to i64
            %eo = memref.load %tot_e_ref[%c0] : memref<1xi64>
            %en = arith.addi %eo, %adq64 : i64
            memref.store %en, %tot_e_ref[%c0] : memref<1xi64>
            %nor = arith.ori %acc_or, %q16 : i16
            scf.yield %nor : i16
          }
          %bnz = arith.cmpi ne, %bor, %z16 : i16
          %bfl = arith.select %bnz, %o8, %z8 : i8
          %fidx = arith.addi %ch_flg_base, %b : index
          memref.store %bfl, %band_flags_out[%fidx] : memref<64xi8>
          scf.yield %bend : index
        }

        // Exact 6-level 1D learned lifting inverse (level 5 down to 0)
        %rec_n = scf.for %step = %c0 to %c6 step %c1 iter_args(%cn = %m6) -> (index) {
          %nxt = arith.muli %cn, %c2 : index
          %l = arith.subi %c5, %step : index
          %wb = arith.muli %l, %c4 : index
          %wb1 = arith.addi %wb, %c1 : index
          %wb2 = arith.addi %wb, %c2 : index
          %wb3 = arith.addi %wb, %c3 : index
          %p0s = memref.load %aw[%wb]  : memref<256xi16>
          %p1s = memref.load %aw[%wb1] : memref<256xi16>
          %u0s = memref.load %aw[%wb2] : memref<256xi16>
          %u1s = memref.load %aw[%wb3] : memref<256xi16>
          %p0 = arith.extsi %p0s : i16 to i32
          %p1 = arith.extsi %p1s : i16 to i32
          %u0 = arith.extsi %u0s : i16 to i32
          %u1 = arith.extsi %u1s : i16 to i32
          func.call @lift1d_inv(%buf, %ev, %od, %dt, %nxt, %p0, %p1, %u0, %u1)
              : (memref<4096xi32>, memref<2052xi32>, memref<2052xi32>, memref<2052xi32>, index, i32, i32, i32, i32) -> ()
          scf.yield %nxt : index
        }

        // Crop back to exact native num_frames and store interleaved PCM16 (exact inverse M/S for stereo!)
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
              %l16 = func.call @clamp_i16(%l32) : (i32) -> i16
              %r16 = func.call @clamp_i16(%r32) : (i32) -> i16
              %off = arith.muli %n, %c2 : index
              %off1 = arith.addi %off, %c1 : index
              memref.store %l16, %rec_pcm_out[%off]  : memref<1073741824xi16>
              memref.store %r16, %rec_pcm_out[%off1] : memref<1073741824xi16>
            }
          }
        } else {
          scf.for %n = %c0 to %nf step %c1 {
            %v32 = memref.load %buf[%n] : memref<4096xi32>
            %v16 = func.call @clamp_i16(%v32) : (i32) -> i16
            %off = arith.muli %n, %nc : index
            %idx = arith.addi %off, %ch : index
            memref.store %v16, %rec_pcm_out[%idx] : memref<1073741824xi16>
          }
        }
      }

      // Online Cross-Modal LMS Adaptation of W_v2a (runs identically on Encoder & Decoder!)
      scf.for %k = %c0 to %c8 step %c1 {
        %zk_r = memref.load %last_a6[%k] : memref<8xi32>
        %zp_v = memref.load %pred_v2a[%k] : memref<8xi32>
        %err_c = arith.subi %zk_r, %zp_v : i32
        %se = func.call @sign32(%err_c) : (i32) -> i32
        %k8 = arith.muli %k, %c8 : index
        %wbase = arith.addi %c128, %k8 : index
        scf.for %j = %c0 to %c8 step %c1 {
          %evv = memref.load %ctx_v[%j] : memref<16xi32>
          %sv = func.call @sign32(%evv) : (i32) -> i32
          %dw = arith.muli %se, %sv : i32
          %wi = arith.addi %wbase, %j : index
          %wo16 = memref.load %aw[%wi] : memref<256xi16>
          %wo32 = arith.extsi %wo16 : i16 to i32
          %wn0 = arith.addi %wo32, %dw : i32
          %wn1 = arith.minsi %wn0, %c512_b : i32
          %wn2 = arith.maxsi %wn1, %cn512_b : i32
          %wn16 = arith.trunci %wn2 : i32 to i16
          memref.store %wn16, %aw[%wi] : memref<256xi16>
        }
      }

      // Output acoustic salience ctx_a[0] = avg energy, ctx_a[1] = energy delta (onset/scene-cut cue)
      %tot_e = memref.load %tot_e_ref[%c0] : memref<1xi64>
      %ns0 = arith.muli %num_frames, %channels : i64
      %ns = arith.maxsi %ns0, %c1_64 : i64
      %avg_e64 = arith.divsi %tot_e, %ns : i64
      %avg_e32 = arith.trunci %avg_e64 : i64 to i32
      %prev_e = memref.load %ctx_a[%c0] : memref<16xi32>
      %delta_e = arith.subi %avg_e32, %prev_e : i32
      %adelta_e = math.absi %delta_e : i32
      memref.store %avg_e32, %ctx_a[%c0] : memref<16xi32>
      memref.store %adelta_e, %ctx_a[%c1] : memref<16xi32>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 4. Full-Frame Joint Multimodal 1D Neural Audio Autoencoder DECODE (0 drift!)
  // ---------------------------------------------------------------------------
  func.func @aaa_ff_audio_decode_joint(
      %lat_in: memref<1073741824xi16>,
      %rec_pcm_out: memref<1073741824xi16>,
      %band_flags_in: memref<64xi8>,
      %aw: memref<256xi16>,
      %ctx_v: memref<16xi32>,
      %ctx_a: memref<16xi32>,
      %num_frames: i64,
      %channels: i64,
      %qa_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c63 = arith.constant 63 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c4096 = arith.constant 4096 : index

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c512_b = arith.constant 512 : i32
    %cn512_b = arith.constant -512 : i32
    %z8 = arith.constant 0 : i8

    %qa_r = arith.trunci %qa_i64 : i64 to i32
    %qa = arith.maxsi %qa_r, %c1_i32 : i32

    %nf0 = arith.index_cast %num_frames : i64 to index
    %nf = arith.minui %nf0, %c4096 : index
    %has_nf = arith.cmpi ugt, %nf, %c0 : index
    scf.if %has_nf {
      %nc = arith.index_cast %channels : i64 to index
      %np0 = arith.addi %nf, %c63 : index
      %np1 = arith.divui %np0, %c64 : index
      %np  = arith.muli %np1, %c64 : index
      %m6  = arith.divui %np, %c64 : index

      %buf = memref.alloca() : memref<4096xi32>
      %ms_tmp = memref.alloca() : memref<4096xi32>
      %ev  = memref.alloca() : memref<2052xi32>
      %od  = memref.alloca() : memref<2052xi32>
      %dt  = memref.alloca() : memref<2052xi32>
      %pred_v2a = memref.alloca() : memref<8xi32>
      %last_a6  = memref.alloca() : memref<8xi32>
      %is_stereo = arith.cmpi eq, %nc, %c2 : index

      scf.for %k = %c0 to %c8 step %c1 {
        %k8 = arith.muli %k, %c8 : index
        %wbase = arith.addi %c128, %k8 : index
        %dot = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
          %wi = arith.addi %wbase, %j : index
          %w16 = memref.load %aw[%wi] : memref<256xi16>
          %w32 = arith.extsi %w16 : i16 to i32
          %evv = memref.load %ctx_v[%j] : memref<16xi32>
          %p   = arith.muli %w32, %evv : i32
          %n   = arith.addi %acc, %p : i32
          scf.yield %n : i32
        }
        %dr = arith.addi %dot, %c128_i32 : i32
        %ds = arith.shrsi %dr, %c8_i32 : i32
        memref.store %ds, %pred_v2a[%k] : memref<8xi32>
        memref.store %c0_i32, %last_a6[%k] : memref<8xi32>
      }

      scf.for %ch = %c0 to %nc step %c1 {
        %ch_lat_base = arith.muli %ch, %np : index
        %ch_flg_base = arith.muli %ch, %c8 : index

        // Band 0 (A6): reconstruct with causal + cross-modal prediction
        %q0 = func.call @audio_band_qstep(%qa, %c0) : (i32, index) -> i32
        %fl0 = memref.load %band_flags_in[%ch_flg_base] : memref<64xi8>
        %act0 = arith.cmpi ne, %fl0, %z8 : i8
        %a6_prev = scf.for %i = %c0 to %m6 step %c1 iter_args(%pv = %c0_i32) -> (i32) {
          %k8 = arith.remui %i, %c8 : index
          %zv = memref.load %pred_v2a[%k8] : memref<8xi32>
          %pv3 = arith.muli %pv, %c3_i32 : i32
          %pvd = arith.shrsi %pv3, %c2_i32 : i32
          %zpred = arith.addi %pvd, %zv : i32
          %dq = scf.if %act0 -> (i32) {
            %lidx = arith.addi %ch_lat_base, %i : index
            %q16 = memref.load %lat_in[%lidx] : memref<1073741824xi16>
            %q32 = arith.extsi %q16 : i16 to i32
            %d = arith.muli %q32, %q0 : i32
            scf.yield %d : i32
          } else {
            scf.yield %c0_i32 : i32
          }
          %zrec = arith.addi %zpred, %dq : i32
          memref.store %zrec, %buf[%i] : memref<4096xi32>
          %is_first8 = arith.cmpi ult, %i, %c8 : index
          scf.if %is_first8 {
            memref.store %zrec, %last_a6[%i] : memref<8xi32>
          }
          scf.yield %zrec : i32
        }

        // Bands 1..6 (D6..D1): dequantize or zero-fill
        %end_off = scf.for %b = %c1 to %c7 step %c1 iter_args(%boff = %m6) -> (index) {
          %qb = func.call @audio_band_qstep(%qa, %b) : (i32, index) -> i32
          %bend = arith.addi %boff, %boff : index
          %fidx = arith.addi %ch_flg_base, %b : index
          %flb = memref.load %band_flags_in[%fidx] : memref<64xi8>
          %actb = arith.cmpi ne, %flb, %z8 : i8
          scf.if %actb {
            scf.for %i = %boff to %bend step %c1 {
              %lidx = arith.addi %ch_lat_base, %i : index
              %q16 = memref.load %lat_in[%lidx] : memref<1073741824xi16>
              %q32 = arith.extsi %q16 : i16 to i32
              %dq = arith.muli %q32, %qb : i32
              memref.store %dq, %buf[%i] : memref<4096xi32>
            }
          } else {
            scf.for %i = %boff to %bend step %c1 {
              memref.store %c0_i32, %buf[%i] : memref<4096xi32>
            }
          }
          scf.yield %bend : index
        }

        // Exact 6-level 1D learned lifting inverse (level 5 down to 0)
        %rec_n = scf.for %step = %c0 to %c6 step %c1 iter_args(%cn = %m6) -> (index) {
          %nxt = arith.muli %cn, %c2 : index
          %l = arith.subi %c5, %step : index
          %wb = arith.muli %l, %c4 : index
          %wb1 = arith.addi %wb, %c1 : index
          %wb2 = arith.addi %wb, %c2 : index
          %wb3 = arith.addi %wb, %c3 : index
          %p0s = memref.load %aw[%wb]  : memref<256xi16>
          %p1s = memref.load %aw[%wb1] : memref<256xi16>
          %u0s = memref.load %aw[%wb2] : memref<256xi16>
          %u1s = memref.load %aw[%wb3] : memref<256xi16>
          %p0 = arith.extsi %p0s : i16 to i32
          %p1 = arith.extsi %p1s : i16 to i32
          %u0 = arith.extsi %u0s : i16 to i32
          %u1 = arith.extsi %u1s : i16 to i32
          func.call @lift1d_inv(%buf, %ev, %od, %dt, %nxt, %p0, %p1, %u0, %u1)
              : (memref<4096xi32>, memref<2052xi32>, memref<2052xi32>, memref<2052xi32>, index, i32, i32, i32, i32) -> ()
          scf.yield %nxt : index
        }

        // Crop back to exact native num_frames and store interleaved PCM16 (exact inverse M/S for stereo!)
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
              %l16 = func.call @clamp_i16(%l32) : (i32) -> i16
              %r16 = func.call @clamp_i16(%r32) : (i32) -> i16
              %off = arith.muli %n, %c2 : index
              %off1 = arith.addi %off, %c1 : index
              memref.store %l16, %rec_pcm_out[%off]  : memref<1073741824xi16>
              memref.store %r16, %rec_pcm_out[%off1] : memref<1073741824xi16>
            }
          }
        } else {
          scf.for %n = %c0 to %nf step %c1 {
            %v32 = memref.load %buf[%n] : memref<4096xi32>
            %v16 = func.call @clamp_i16(%v32) : (i32) -> i16
            %off = arith.muli %n, %nc : index
            %idx = arith.addi %off, %ch : index
            memref.store %v16, %rec_pcm_out[%idx] : memref<1073741824xi16>
          }
        }
      }

      // Identical online cross-modal LMS update on client decoder (0 drift!)
      scf.for %k = %c0 to %c8 step %c1 {
        %zk_r = memref.load %last_a6[%k] : memref<8xi32>
        %zp_v = memref.load %pred_v2a[%k] : memref<8xi32>
        %err_c = arith.subi %zk_r, %zp_v : i32
        %se = func.call @sign32(%err_c) : (i32) -> i32
        %k8 = arith.muli %k, %c8 : index
        %wbase = arith.addi %c128, %k8 : index
        scf.for %j = %c0 to %c8 step %c1 {
          %evv = memref.load %ctx_v[%j] : memref<16xi32>
          %sv = func.call @sign32(%evv) : (i32) -> i32
          %dw = arith.muli %se, %sv : i32
          %wi = arith.addi %wbase, %j : index
          %wo16 = memref.load %aw[%wi] : memref<256xi16>
          %wo32 = arith.extsi %wo16 : i16 to i32
          %wn0 = arith.addi %wo32, %dw : i32
          %wn1 = arith.minsi %wn0, %c512_b : i32
          %wn2 = arith.maxsi %wn1, %cn512_b : i32
          %wn16 = arith.trunci %wn2 : i32 to i16
          memref.store %wn16, %aw[%wi] : memref<256xi16>
        }
      }
    }
    return
  }
}
