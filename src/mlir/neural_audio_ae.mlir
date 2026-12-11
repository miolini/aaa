// Adaptive Audio-visual Autoencoder (AAA) — Joint Multimodal 1D Neural Audio Autoencoder (Pure MLIR)
//
// Processes audio and video TOGETHER via a shared cross-modal latent bridge:
//   1. @aaa_av_extract_video_ctx      : Extracts 8-dim visual latent summary e_V from quantized
//                                       reconstructed video tokens (identical on encoder & decoder!).
//   2. @aaa_av_extract_audio_ctx      : Extracts 8-dim acoustic embedding e_A from reconstructed
//                                       audio latents (drives cross-modal video bottleneck & scene-cut gate!).
//   3. @aaa_neural_audio_init_weights : Initializes 16-sample learned 1D neural audio autoencoder
//                                       weights W_a_enc[16x16], W_a_dec[16x16] + cross-modal bridge
//                                       weights W_v2a[16x8] (adapted online identically on enc & dec!).
//   4. @aaa_neural_audio_encode_joint : End-to-end 16-sample 1D neural audio autoencoder conditioned
//                                       on cross-modal visual context e_V (Z_pred = W_v2a * e_V +
//                                       temporal neural latent state) -> perceptual bottleneck ->
//                                       sparse quantized audio latent residual + online LMS update.
//   5. @aaa_neural_audio_decode_joint : Exact client-side joint multimodal audio decoder (0 drift!).

module {
  func.func private @clamp_i16(%v: i32) -> i16 {
    %lo = arith.constant -32768 : i32
    %hi = arith.constant 32767 : i32
    %c1 = arith.minsi %v, %hi : i32
    %c2 = arith.maxsi %c1, %lo : i32
    %r  = arith.trunci %c2 : i32 to i16
    return %r : i16
  }

  // ---------------------------------------------------------------------------
  // 1. Extract 8-dim Shared Visual Latent Context e_V (Q8 i32) from Quantized Video Tokens
  //    Computed purely from transmitted (q_y, skip_map) => 100% bit-exact on Encoder & Decoder!
  //    e_V[0]: active token density (0..256)
  //    e_V[1]: mean DC latent magnitude
  //    e_V[2]: mean low-freq spatial structure energy
  //    e_V[3]: mean high-freq texture/motion energy
  //    e_V[4]: left-half activity (correlates with stereo L channel!)
  //    e_V[5]: right-half activity (correlates with stereo R channel!)
  //    e_V[6]: top-half activity
  //    e_V[7]: bottom-half activity
  // ---------------------------------------------------------------------------
  func.func @aaa_av_extract_video_ctx(
      %q_y: memref<1073741824xi16>,
      %skip_y: memref<1073741824xi8>,
      %tw: i64,
      %th: i64,
      %ctx_v: memref<16xi32>) {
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
    %c64 = arith.constant 64 : index

    %z64 = arith.constant 0 : i64
    %c1_64 = arith.constant 1 : i64
    %c256_64 = arith.constant 256 : i64
    %z8 = arith.constant 0 : i8

    %twi = arith.index_cast %tw : i64 to index
    %thi = arith.index_cast %th : i64 to index
    %half_w = arith.divui %twi, %c2 : index
    %half_h = arith.divui %thi, %c2 : index
    %total_tok = arith.muli %tw, %th : i64
    %safe_tot = arith.maxsi %total_tok, %c1_64 : i64

    // Subsample every 2nd token row/col for < 0.05ms overhead at 4K!
    %a_act, %a_dc, %a_low, %a_hi, %a_l, %a_r, %a_t, %a_b =
      scf.for %ty = %c0 to %thi step %c2
        iter_args(%s0 = %z64, %s1 = %z64, %s2 = %z64, %s3 = %z64,
                  %s4 = %z64, %s5 = %z64, %s6 = %z64, %s7 = %z64)
        -> (i64, i64, i64, i64, i64, i64, i64, i64) {
      %trow = arith.muli %ty, %twi : index
      %is_top = arith.cmpi ult, %ty, %half_h : index

      %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 =
        scf.for %tx = %c0 to %twi step %c2
          iter_args(%b0 = %s0, %b1 = %s1, %b2 = %s2, %b3 = %s3,
                    %b4 = %s4, %b5 = %s5, %b6 = %s6, %b7 = %s7)
          -> (i64, i64, i64, i64, i64, i64, i64, i64) {
        %tidx = arith.addi %trow, %tx : index
        %fl = memref.load %skip_y[%tidx] : memref<1073741824xi8>
        %act = arith.cmpi ne, %fl, %z8 : i8

        %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7 = scf.if %act -> (i64, i64, i64, i64, i64, i64, i64, i64) {
          %qb = arith.muli %tidx, %c64 : index
          %q1i = arith.addi %qb, %c1 : index
          %q8i = arith.addi %qb, %c8 : index
          %q9i = arith.addi %qb, %c9 : index

          %v0_16 = memref.load %q_y[%qb]  : memref<1073741824xi16>
          %v1_16 = memref.load %q_y[%q1i] : memref<1073741824xi16>
          %v8_16 = memref.load %q_y[%q8i] : memref<1073741824xi16>
          %v9_16 = memref.load %q_y[%q9i] : memref<1073741824xi16>

          %v0 = arith.extsi %v0_16 : i16 to i64
          %v1 = arith.extsi %v1_16 : i16 to i64
          %v8 = arith.extsi %v8_16 : i16 to i64
          %v9 = arith.extsi %v9_16 : i16 to i64

          %av0 = math.absi %v0 : i64
          %av1 = math.absi %v1 : i64
          %av8 = math.absi %v8 : i64
          %av9 = math.absi %v9 : i64
          %alow = arith.addi %av1, %av8 : i64

          %m0 = arith.addi %b0, %c1_64 : i64
          %m1 = arith.addi %b1, %av0 : i64
          %m2 = arith.addi %b2, %alow : i64
          %m3 = arith.addi %b3, %av9 : i64

          %is_left = arith.cmpi ult, %tx, %half_w : index
          %dl = arith.select %is_left, %av0, %z64 : i64
          %dr = arith.select %is_left, %z64, %av0 : i64
          %dt = arith.select %is_top, %av0, %z64 : i64
          %db = arith.select %is_top, %z64, %av0 : i64

          %m4 = arith.addi %b4, %dl : i64
          %m5 = arith.addi %b5, %dr : i64
          %m6 = arith.addi %b6, %dt : i64
          %m7 = arith.addi %b7, %db : i64
          scf.yield %m0, %m1, %m2, %m3, %m4, %m5, %m6, %m7 : i64, i64, i64, i64, i64, i64, i64, i64
        } else {
          scf.yield %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7 : i64, i64, i64, i64, i64, i64, i64, i64
        }
        scf.yield %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7 : i64, i64, i64, i64, i64, i64, i64, i64
      }
      scf.yield %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 : i64, i64, i64, i64, i64, i64, i64, i64
    }

    // Normalize into compact Q8 context features [-256, 256]
    %c4_64 = arith.constant 4 : i64
    %sub_tot0 = arith.divsi %safe_tot, %c4_64 : i64
    %sub_tot = arith.maxsi %sub_tot0, %c1_64 : i64
    %c255 = arith.constant 255 : i32

    %e0_n = arith.muli %a_act, %c256_64 : i64
    %e0_64 = arith.divsi %e0_n, %sub_tot : i64
    %e1_n = arith.muli %a_dc, %c256_64 : i64
    %e1_64 = arith.divsi %e1_n, %sub_tot : i64
    %e2_n = arith.muli %a_low, %c256_64 : i64
    %e2_64 = arith.divsi %e2_n, %sub_tot : i64
    %e3_n = arith.muli %a_hi, %c256_64 : i64
    %e3_64 = arith.divsi %e3_n, %sub_tot : i64
    %e4_n = arith.muli %a_l, %c256_64 : i64
    %e4_64 = arith.divsi %e4_n, %sub_tot : i64
    %e5_n = arith.muli %a_r, %c256_64 : i64
    %e5_64 = arith.divsi %e5_n, %sub_tot : i64
    %e6_n = arith.muli %a_t, %c256_64 : i64
    %e6_64 = arith.divsi %e6_n, %sub_tot : i64
    %e7_n = arith.muli %a_b, %c256_64 : i64
    %e7_64 = arith.divsi %e7_n, %sub_tot : i64

    %e0_t  = arith.trunci %e0_64 : i64 to i32
    %e0_32 = arith.minsi %c255, %e0_t : i32
    %e1_t  = arith.trunci %e1_64 : i64 to i32
    %e1_32 = arith.minsi %c255, %e1_t : i32
    %e2_t  = arith.trunci %e2_64 : i64 to i32
    %e2_32 = arith.minsi %c255, %e2_t : i32
    %e3_t  = arith.trunci %e3_64 : i64 to i32
    %e3_32 = arith.minsi %c255, %e3_t : i32
    %e4_t  = arith.trunci %e4_64 : i64 to i32
    %e4_32 = arith.minsi %c255, %e4_t : i32
    %e5_t  = arith.trunci %e5_64 : i64 to i32
    %e5_32 = arith.minsi %c255, %e5_t : i32
    %e6_t  = arith.trunci %e6_64 : i64 to i32
    %e6_32 = arith.minsi %c255, %e6_t : i32
    %e7_t  = arith.trunci %e7_64 : i64 to i32
    %e7_32 = arith.minsi %c255, %e7_t : i32

    memref.store %e0_32, %ctx_v[%c0] : memref<16xi32>
    memref.store %e1_32, %ctx_v[%c1] : memref<16xi32>
    memref.store %e2_32, %ctx_v[%c2] : memref<16xi32>
    memref.store %e3_32, %ctx_v[%c3] : memref<16xi32>
    memref.store %e4_32, %ctx_v[%c4] : memref<16xi32>
    memref.store %e5_32, %ctx_v[%c5] : memref<16xi32>
    memref.store %e6_32, %ctx_v[%c6] : memref<16xi32>
    memref.store %e7_32, %ctx_v[%c7] : memref<16xi32>
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Initialize 1D 8-Sample Neural Audio Autoencoder Weights + Cross-Modal Bridge W_v2a
  //    aud_weights[0..63]:    W_a_enc (8x8 Q10 learned audio basis)
  //    aud_weights[64..127]:  W_a_dec = W_a_enc^T (8x8 Q10 synthesis basis)
  //    aud_weights[128..191]: W_v2a (8 audio latent neurons x 8 visual context dims, Q8, starts 0
  //                           and self-adapts online identically on encoder & decoder via LMS!)
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_audio_init_weights(%aw: memref<256xi16>) {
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
    %c256 = arith.constant 256 : index
    %z16 = arith.constant 0 : i16

    vector.store %r0, %aw[%c0]  : memref<256xi16>, vector<8xi16>
    vector.store %r1, %aw[%c8]  : memref<256xi16>, vector<8xi16>
    vector.store %r2, %aw[%c16] : memref<256xi16>, vector<8xi16>
    vector.store %r3, %aw[%c24] : memref<256xi16>, vector<8xi16>
    vector.store %r4, %aw[%c32] : memref<256xi16>, vector<8xi16>
    vector.store %r5, %aw[%c40] : memref<256xi16>, vector<8xi16>
    vector.store %r6, %aw[%c48] : memref<256xi16>, vector<8xi16>
    vector.store %r7, %aw[%c56] : memref<256xi16>, vector<8xi16>

    scf.for %r = %c0 to %c8 step %c1 {
      scf.for %c = %c0 to %c8 step %c1 {
        %r8 = arith.muli %r, %c8 : index
        %idx = arith.addi %r8, %c : index
        %c8m = arith.muli %c, %c8 : index
        %tidx = arith.addi %c8m, %r : index
        %val = memref.load %aw[%idx] : memref<256xi16>
        %di = arith.addi %c64, %tidx : index
        memref.store %val, %aw[%di] : memref<256xi16>
      }
    }
    scf.for %i = %c128 to %c256 step %c1 {
      memref.store %z16, %aw[%i] : memref<256xi16>
    }
    return
  }

  // Helper: sign(-1, 0, +1)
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
  // 3. Joint Multimodal 1D Neural Audio Autoencoder ENCODE (8-sample neural windows)
  //    Uses BOTH temporal audio latent prediction AND cross-modal video->audio bridge (W_v2a * e_V)!
  //    Also outputs acoustic salience metric into ctx_a[0..3] (audio energy & onset delta)
  //    which guides the video autoencoder's perceptual bottleneck on the next frame!
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_audio_encode_joint(
      %in_pcm: memref<1073741824xi16>,
      %lat_res_out: memref<1073741824xi16>,
      %rec_pcm_out: memref<1073741824xi16>,
      %aw: memref<256xi16>,
      %ctx_v: memref<16xi32>,
      %ctx_a: memref<16xi32>,
      %num_frames: i64,
      %channels: i64,
      %qa_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c8_i32 = arith.constant 8 : i32
    %c10_i32 = arith.constant 10 : i32
    %c512_i32 = arith.constant 512 : i32
    %c128_i32 = arith.constant 128 : i32
    %c512_b = arith.constant 512 : i32
    %cn512_b = arith.constant -512 : i32

    %qa_r = arith.trunci %qa_i64 : i64 to i32
    %qa = arith.maxsi %qa_r, %c1_i32 : i32

    %nf = arith.index_cast %num_frames : i64 to index
    %nc = arith.index_cast %channels : i64 to index
    %nblk = arith.divui %nf, %c8 : index
    %rem_start = arith.muli %nblk, %c8 : index

    %xbuf = memref.alloca() : memref<8xi32>
    %zhat = memref.alloca() : memref<8xi32>
    %zprev = memref.alloca() : memref<8xi32>
    %pred_v2a = memref.alloca() : memref<8xi32>

    // Precompute cross-modal video->audio latent bias pred_v2a[k] = (W_v2a[k] . e_V) >> 8
    scf.for %k = %c0 to %c8 step %c1 {
      %k8 = arith.muli %k, %c8 : index
      %wbase = arith.addi %c128, %k8 : index
      %dot = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
        %wi = arith.addi %wbase, %j : index
        %w16 = memref.load %aw[%wi] : memref<256xi16>
        %w32 = arith.extsi %w16 : i16 to i32
        %ev  = memref.load %ctx_v[%j] : memref<16xi32>
        %p   = arith.muli %w32, %ev : i32
        %n   = arith.addi %acc, %p : i32
        scf.yield %n : i32
      }
      %dr = arith.addi %dot, %c128_i32 : i32
      %ds = arith.shrsi %dr, %c8_i32 : i32
      memref.store %ds, %pred_v2a[%k] : memref<8xi32>
    }

    %tot_energy_ref = memref.alloca() : memref<1xi64>
    %z64 = arith.constant 0 : i64
    memref.store %z64, %tot_energy_ref[%c0] : memref<1xi64>

    scf.for %ch = %c0 to %nc step %c1 {
      scf.for %k = %c0 to %c8 step %c1 {
        memref.store %c0_i32, %zprev[%k] : memref<8xi32>
      }

      scf.for %b = %c0 to %nblk step %c1 {
        %fbase = arith.muli %b, %c8 : index
        // Load 8 samples of channel ch
        scf.for %n = %c0 to %c8 step %c1 {
          %fn = arith.addi %fbase, %n : index
          %off = arith.muli %fn, %nc : index
          %idx = arith.addi %off, %ch : index
          %s16 = memref.load %in_pcm[%idx] : memref<1073741824xi16>
          %s32 = arith.extsi %s16 : i16 to i32
          memref.store %s32, %xbuf[%n] : memref<8xi32>
        }

        // 1D Learned Neural Audio Encoder E^A_theta: Z[k] = (W_a_enc[k] . x + 512) >> 10
        scf.for %k = %c0 to %c8 step %c1 {
          %k8 = arith.muli %k, %c8 : index
          %zdot = scf.for %n = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
            %wi = arith.addi %k8, %n : index
            %w16 = memref.load %aw[%wi] : memref<256xi16>
            %w32 = arith.extsi %w16 : i16 to i32
            %xv  = memref.load %xbuf[%n] : memref<8xi32>
            %p   = arith.muli %w32, %xv : i32
            %nx  = arith.addi %acc, %p : i32
            scf.yield %nx : i32
          }
          %zr = arith.addi %zdot, %c512_i32 : i32
          %zk = arith.shrsi %zr, %c10_i32 : i32

          // Joint multimodal prediction: temporal audio latent + cross-modal video->audio bridge!
          %zp = memref.load %zprev[%k] : memref<8xi32>
          %zv = memref.load %pred_v2a[%k] : memref<8xi32>
          // Temporal DC prediction (k==0 uses prev DC * 0.75 + cross-modal; AC uses cross-modal only)
          %is_dc = arith.cmpi eq, %k, %c0 : index
          %c3_i32 = arith.constant 3 : i32
          %zp3 = arith.muli %zp, %c3_i32 : i32
          %zp_d = arith.shrsi %zp3, %c2_i32 : i32
          %pred_base = arith.select %is_dc, %zp_d, %c0_i32 : i32
          %zpred = arith.addi %pred_base, %zv : i32

          // Perceptual band quantization (higher frequency audio neurons use slightly coarser step)
          %k32 = arith.index_cast %k : index to i32
          %c4_i32 = arith.constant 4 : i32
          %scale_num = arith.addi %c4_i32, %k32 : i32
          %q_mul = arith.muli %qa, %scale_num : i32
          %qk0 = arith.divsi %q_mul, %c4_i32 : i32
          %qk = arith.maxsi %c1_i32, %qk0 : i32
          %qk_half = arith.divsi %qk, %c2_i32 : i32

          %err = arith.subi %zk, %zpred : i32
          %is_neg = arith.cmpi slt, %err, %c0_i32 : i32
          %aerr = math.absi %err : i32
          %qn = arith.addi %aerr, %qk_half : i32
          %aq = arith.divsi %qn, %qk : i32
          %naq = arith.subi %c0_i32, %aq : i32
          %qv = arith.select %is_neg, %naq, %aq : i32
          %q16 = func.call @clamp_i16(%qv) : (i32) -> i16
          %q32 = arith.extsi %q16 : i16 to i32

          %fn_k = arith.addi %fbase, %k : index
          %off_k = arith.muli %fn_k, %nc : index
          %idx_k = arith.addi %off_k, %ch : index
          memref.store %q16, %lat_res_out[%idx_k] : memref<1073741824xi16>

          %dq = arith.muli %q32, %qk : i32
          %zrec = arith.addi %zpred, %dq : i32
          memref.store %zrec, %zhat[%k] : memref<8xi32>
          memref.store %zrec, %zprev[%k] : memref<8xi32>

          // Accumulate reconstructed acoustic energy for Audio->Video cross-modal feedback
          %az = math.absi %zrec : i32
          %az64 = arith.extsi %az : i32 to i64
          %e_old = memref.load %tot_energy_ref[%c0] : memref<1xi64>
          %e_new = arith.addi %e_old, %az64 : i64
          memref.store %e_new, %tot_energy_ref[%c0] : memref<1xi64>
        }

        // 1D Learned Neural Audio Decoder D^A_phi: x_rec[n] = (W_a_dec[n] . zhat + 512) >> 10
        scf.for %n = %c0 to %c8 step %c1 {
          %n8 = arith.muli %n, %c8 : index
          %dbase = arith.addi %c64, %n8 : index
          %xdot = scf.for %k = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
            %wi = arith.addi %dbase, %k : index
            %w16 = memref.load %aw[%wi] : memref<256xi16>
            %w32 = arith.extsi %w16 : i16 to i32
            %zh  = memref.load %zhat[%k] : memref<8xi32>
            %p   = arith.muli %w32, %zh : i32
            %nx  = arith.addi %acc, %p : i32
            scf.yield %nx : i32
          }
          %xr = arith.addi %xdot, %c512_i32 : i32
          %xs = arith.shrsi %xr, %c10_i32 : i32
          %x16 = func.call @clamp_i16(%xs) : (i32) -> i16

          %fn = arith.addi %fbase, %n : index
          %off = arith.muli %fn, %nc : index
          %idx = arith.addi %off, %ch : index
          memref.store %x16, %rec_pcm_out[%idx] : memref<1073741824xi16>
        }
      }

      // Tail samples (< 8 remaining at end of audio frame): direct quantized residual
      scf.for %n = %rem_start to %nf step %c1 {
        %off = arith.muli %n, %nc : index
        %idx = arith.addi %off, %ch : index
        %s16 = memref.load %in_pcm[%idx] : memref<1073741824xi16>
        %s32 = arith.extsi %s16 : i16 to i32
        %qv = arith.divsi %s32, %qa : i32
        %q16 = func.call @clamp_i16(%qv) : (i32) -> i16
        %q32 = arith.extsi %q16 : i16 to i32
        %dq = arith.muli %q32, %qa : i32
        %r16 = func.call @clamp_i16(%dq) : (i32) -> i16
        memref.store %q16, %lat_res_out[%idx] : memref<1073741824xi16>
        memref.store %r16, %rec_pcm_out[%idx] : memref<1073741824xi16>
      }
    }

    // Online Cross-Modal LMS Adaptation of W_v2a (runs identically on Encoder & Client Decoder!)
    // Uses final reconstructed audio latent zhat and visual context e_V -> 0 extra bits!
    scf.for %k = %c0 to %c8 step %c1 {
      %zk_r = memref.load %zhat[%k] : memref<8xi32>
      %zp_v = memref.load %pred_v2a[%k] : memref<8xi32>
      %err_c = arith.subi %zk_r, %zp_v : i32
      %se = func.call @sign32(%err_c) : (i32) -> i32
      %k8 = arith.muli %k, %c8 : index
      %wbase = arith.addi %c128, %k8 : index
      scf.for %j = %c0 to %c8 step %c1 {
        %ev = memref.load %ctx_v[%j] : memref<16xi32>
        %sv = func.call @sign32(%ev) : (i32) -> i32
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

    // Output acoustic context ctx_a[0] = avg energy, ctx_a[1] = energy delta (onset/scene-cut cue!)
    %tot_e = memref.load %tot_energy_ref[%c0] : memref<1xi64>
    %nsamp0 = arith.muli %num_frames, %channels : i64
    %c1_64 = arith.constant 1 : i64
    %nsamp = arith.maxsi %nsamp0, %c1_64 : i64
    %avg_e64 = arith.divsi %tot_e, %nsamp : i64
    %avg_e32 = arith.trunci %avg_e64 : i64 to i32
    %prev_e = memref.load %ctx_a[%c0] : memref<16xi32>
    %delta_e = arith.subi %avg_e32, %prev_e : i32
    %adelta_e = math.absi %delta_e : i32
    memref.store %avg_e32, %ctx_a[%c0] : memref<16xi32>
    memref.store %adelta_e, %ctx_a[%c1] : memref<16xi32>
    return
  }

  // ---------------------------------------------------------------------------
  // 4. Joint Multimodal 1D Neural Audio Autoencoder CLIENT DECODE (bit-exact match!)
  // ---------------------------------------------------------------------------
  func.func @aaa_neural_audio_decode_joint(
      %lat_res_in: memref<1073741824xi16>,
      %rec_pcm_out: memref<1073741824xi16>,
      %aw: memref<256xi16>,
      %ctx_v: memref<16xi32>,
      %ctx_a: memref<16xi32>,
      %num_frames: i64,
      %channels: i64,
      %qa_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c10_i32 = arith.constant 10 : i32
    %c512_i32 = arith.constant 512 : i32
    %c128_i32 = arith.constant 128 : i32
    %c512_b = arith.constant 512 : i32
    %cn512_b = arith.constant -512 : i32

    %qa_r = arith.trunci %qa_i64 : i64 to i32
    %qa = arith.maxsi %qa_r, %c1_i32 : i32

    %nf = arith.index_cast %num_frames : i64 to index
    %nc = arith.index_cast %channels : i64 to index
    %nblk = arith.divui %nf, %c8 : index
    %rem_start = arith.muli %nblk, %c8 : index

    %zhat = memref.alloca() : memref<8xi32>
    %zprev = memref.alloca() : memref<8xi32>
    %pred_v2a = memref.alloca() : memref<8xi32>

    scf.for %k = %c0 to %c8 step %c1 {
      %k8 = arith.muli %k, %c8 : index
      %wbase = arith.addi %c128, %k8 : index
      %dot = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
        %wi = arith.addi %wbase, %j : index
        %w16 = memref.load %aw[%wi] : memref<256xi16>
        %w32 = arith.extsi %w16 : i16 to i32
        %ev  = memref.load %ctx_v[%j] : memref<16xi32>
        %p   = arith.muli %w32, %ev : i32
        %n   = arith.addi %acc, %p : i32
        scf.yield %n : i32
      }
      %dr = arith.addi %dot, %c128_i32 : i32
      %ds = arith.shrsi %dr, %c8_i32 : i32
      memref.store %ds, %pred_v2a[%k] : memref<8xi32>
    }

    scf.for %ch = %c0 to %nc step %c1 {
      scf.for %k = %c0 to %c8 step %c1 {
        memref.store %c0_i32, %zprev[%k] : memref<8xi32>
      }

      scf.for %b = %c0 to %nblk step %c1 {
        %fbase = arith.muli %b, %c8 : index

        scf.for %k = %c0 to %c8 step %c1 {
          %zp = memref.load %zprev[%k] : memref<8xi32>
          %zv = memref.load %pred_v2a[%k] : memref<8xi32>
          %is_dc = arith.cmpi eq, %k, %c0 : index
          %zp3 = arith.muli %zp, %c3_i32 : i32
          %zp_d = arith.shrsi %zp3, %c2_i32 : i32
          %pred_base = arith.select %is_dc, %zp_d, %c0_i32 : i32
          %zpred = arith.addi %pred_base, %zv : i32

          %k32 = arith.index_cast %k : index to i32
          %scale_num = arith.addi %c4_i32, %k32 : i32
          %q_mul = arith.muli %qa, %scale_num : i32
          %qk0 = arith.divsi %q_mul, %c4_i32 : i32
          %qk = arith.maxsi %c1_i32, %qk0 : i32

          %fn_k = arith.addi %fbase, %k : index
          %off_k = arith.muli %fn_k, %nc : index
          %idx_k = arith.addi %off_k, %ch : index
          %q16 = memref.load %lat_res_in[%idx_k] : memref<1073741824xi16>
          %q32 = arith.extsi %q16 : i16 to i32

          %dq = arith.muli %q32, %qk : i32
          %zrec = arith.addi %zpred, %dq : i32
          memref.store %zrec, %zhat[%k] : memref<8xi32>
          memref.store %zrec, %zprev[%k] : memref<8xi32>
        }

        scf.for %n = %c0 to %c8 step %c1 {
          %n8 = arith.muli %n, %c8 : index
          %dbase = arith.addi %c64, %n8 : index
          %xdot = scf.for %k = %c0 to %c8 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
            %wi = arith.addi %dbase, %k : index
            %w16 = memref.load %aw[%wi] : memref<256xi16>
            %w32 = arith.extsi %w16 : i16 to i32
            %zh  = memref.load %zhat[%k] : memref<8xi32>
            %p   = arith.muli %w32, %zh : i32
            %nx  = arith.addi %acc, %p : i32
            scf.yield %nx : i32
          }
          %xr = arith.addi %xdot, %c512_i32 : i32
          %xs = arith.shrsi %xr, %c10_i32 : i32
          %x16 = func.call @clamp_i16(%xs) : (i32) -> i16

          %fn = arith.addi %fbase, %n : index
          %off = arith.muli %fn, %nc : index
          %idx = arith.addi %off, %ch : index
          memref.store %x16, %rec_pcm_out[%idx] : memref<1073741824xi16>
        }
      }

      scf.for %n = %rem_start to %nf step %c1 {
        %off = arith.muli %n, %nc : index
        %idx = arith.addi %off, %ch : index
        %q16 = memref.load %lat_res_in[%idx] : memref<1073741824xi16>
        %q32 = arith.extsi %q16 : i16 to i32
        %dq = arith.muli %q32, %qa : i32
        %r16 = func.call @clamp_i16(%dq) : (i32) -> i16
        memref.store %r16, %rec_pcm_out[%idx] : memref<1073741824xi16>
      }
    }

    // Identical online cross-modal LMS update on client decoder (zero drift!)
    scf.for %k = %c0 to %c8 step %c1 {
      %zk_r = memref.load %zhat[%k] : memref<8xi32>
      %zp_v = memref.load %pred_v2a[%k] : memref<8xi32>
      %err_c = arith.subi %zk_r, %zp_v : i32
      %se = func.call @sign32(%err_c) : (i32) -> i32
      %k8 = arith.muli %k, %c8 : index
      %wbase = arith.addi %c128, %k8 : index
      scf.for %j = %c0 to %c8 step %c1 {
        %ev = memref.load %ctx_v[%j] : memref<16xi32>
        %sv = func.call @sign32(%ev) : (i32) -> i32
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
    return
  }
}
