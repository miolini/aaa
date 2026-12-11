// Adaptive Audio-visual Autoencoder (AAA) — Tiny Self-Adapting 1D Neural Audio Codec (Pure MLIR)
//
// Architecture-agnostic MLIR kernels for PCM16 mono/stereo audio:
//   - @aaa_audio_encode_frame : Causal 4-tap adaptive neural predictor + nonlinear transient unit
//                               with online sign-LMS weight self-adaptation on reconstructed history.
//                               Outputs quantized residual i16 stream + bit-exact reconstructed PCM16.
//   - @aaa_audio_decode_frame : Identical client-side causal neural reconstructor (0 drift, bit-exact).

module {
  // Clamp i32 to signed 16-bit PCM [-32768, 32767]
  func.func private @clamp_i16(%v: i32) -> i16 {
    %min_v = arith.constant -32768 : i32
    %max_v = arith.constant 32767 : i32
    %hi = arith.minsi %v, %max_v : i32
    %lo = arith.maxsi %hi, %min_v : i32
    %out = arith.trunci %lo : i32 to i16
    return %out : i16
  }

  // Clamp i32 to [-bound, +bound]
  func.func private @clamp_sym(%v: i32, %bound: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %neg = arith.subi %c0, %bound : i32
    %hi = arith.minsi %v, %bound : i32
    %lo = arith.maxsi %hi, %neg : i32
    return %lo : i32
  }

  // Sign function returning -1, 0, or +1
  func.func private @sign_i32(%v: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cn1 = arith.constant -1 : i32
    %pos = arith.cmpi sgt, %v, %c0 : i32
    %neg = arith.cmpi slt, %v, %c0 : i32
    %r1 = arith.select %pos, %c1, %c0 : i32
    %r2 = arith.select %neg, %cn1, %r1 : i32
    return %r2 : i32
  }

  // ---------------------------------------------------------------------------
  // Encoder: processes `num_frames` interleaved PCM16 audio frames (`channels` = 1 or 2)
  //   in_pcm:  interleaved i16 [num_frames * channels]
  //   res_out: quantized i16 residuals [num_frames * channels]
  //   rec_out: reconstructed i16 PCM [num_frames * channels]
  //   qa:      audio quantization step (>= 1; qa=1 is lossless, qa=16 gives ~60+ dB APSNR)
  // ---------------------------------------------------------------------------
  func.func @aaa_audio_encode_frame(
      %in_pcm: memref<1073741824xi16>,
      %res_out: memref<1073741824xi16>,
      %rec_out: memref<1073741824xi16>,
      %num_frames: i64,
      %channels: i64,
      %qa_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c12_i32 = arith.constant 12 : i32
    %c2048_i32 = arith.constant 2048 : i32
    %c512_i32 = arith.constant 512 : i32
    %c8192_i32 = arith.constant 8192 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %step_w = arith.constant 16 : i32

    // Initial Q12 neural weights: [1.5, -0.5, 0.0, 0.0, nl=0.125]
    %w0_init = arith.constant 6144 : i32
    %w1_init = arith.constant -2048 : i32
    %w2_init = arith.constant 0 : i32
    %w3_init = arith.constant 0 : i32
    %wn_init = arith.constant 512 : i32

    %qa_raw = arith.trunci %qa_i64 : i64 to i32
    %qa = arith.maxsi %qa_raw, %c1_i32 : i32
    %qa_half = arith.divsi %qa, %c2_i32 : i32

    %nf = arith.index_cast %num_frames : i64 to index
    %nc = arith.index_cast %channels : i64 to index

    scf.for %ch = %c0 to %nc step %c1 {
      // State carried across samples: 4 causal taps (h1..h4), prev diff (hd), 5 adaptive weights
      %fh1, %fh2, %fh3, %fh4, %fw0, %fw1, %fw2, %fw3, %fwn =
        scf.for %n = %c0 to %nf step %c1
          iter_args(%h1 = %c0_i32, %h2 = %c0_i32, %h3 = %c0_i32, %h4 = %c0_i32,
                    %w0 = %w0_init, %w1 = %w1_init, %w2 = %w2_init, %w3 = %w3_init, %wn = %wn_init)
          -> (i32, i32, i32, i32, i32, i32, i32, i32, i32) {
        %base = arith.muli %n, %nc : index
        %idx = arith.addi %base, %ch : index
        %s16 = memref.load %in_pcm[%idx] : memref<1073741824xi16>
        %s = arith.extsi %s16 : i16 to i32

        // Tiny neural prediction: 4-tap linear + nonlinear clipped transient feature
        %p0 = arith.muli %w0, %h1 : i32
        %p1 = arith.muli %w1, %h2 : i32
        %p2 = arith.muli %w2, %h3 : i32
        %p3 = arith.muli %w3, %h4 : i32
        %d_tr = arith.subi %h1, %h2 : i32
        %nl_act = func.call @clamp_sym(%d_tr, %c512_i32) : (i32, i32) -> i32
        %pn = arith.muli %wn, %nl_act : i32

        %a01 = arith.addi %p0, %p1 : i32
        %a23 = arith.addi %p2, %p3 : i32
        %alin = arith.addi %a01, %a23 : i32
        %atot = arith.addi %alin, %pn : i32
        %arnd = arith.addi %atot, %c2048_i32 : i32
        %pred_raw = arith.shrsi %arnd, %c12_i32 : i32
        %pred16 = func.call @clamp_i16(%pred_raw) : (i32) -> i16
        %pred = arith.extsi %pred16 : i16 to i32

        // Residual & uniform quantization
        %err = arith.subi %s, %pred : i32
        %is_neg = arith.cmpi slt, %err, %c0_i32 : i32
        %aerr = math.absi %err : i32
        %qnum = arith.addi %aerr, %qa_half : i32
        %aq = arith.divsi %qnum, %qa : i32
        %neg_aq = arith.subi %c0_i32, %aq : i32
        %qval = arith.select %is_neg, %neg_aq, %aq : i32
        %q16 = func.call @clamp_i16(%qval) : (i32) -> i16
        %q32 = arith.extsi %q16 : i16 to i32
        memref.store %q16, %res_out[%idx] : memref<1073741824xi16>

        // Exact client-matching reconstruction
        %dq = arith.muli %q32, %qa : i32
        %rec_raw = arith.addi %pred, %dq : i32
        %rec16 = func.call @clamp_i16(%rec_raw) : (i32) -> i16
        %rec = arith.extsi %rec16 : i16 to i32
        memref.store %rec16, %rec_out[%idx] : memref<1073741824xi16>

        // Online Sign-Sign LMS self-adaptation on quantized residual (identical on decoder!)
        %se = func.call @sign_i32(%dq) : (i32) -> i32
        %sh1 = func.call @sign_i32(%h1) : (i32) -> i32
        %sh2 = func.call @sign_i32(%h2) : (i32) -> i32
        %sh3 = func.call @sign_i32(%h3) : (i32) -> i32
        %sh4 = func.call @sign_i32(%h4) : (i32) -> i32
        %snl = func.call @sign_i32(%nl_act) : (i32) -> i32

        %g0 = arith.muli %se, %sh1 : i32
        %g1 = arith.muli %se, %sh2 : i32
        %g2 = arith.muli %se, %sh3 : i32
        %g3 = arith.muli %se, %sh4 : i32
        %gn = arith.muli %se, %snl : i32

        %dw0 = arith.muli %g0, %step_w : i32
        %dw1 = arith.muli %g1, %step_w : i32
        %dw2 = arith.muli %g2, %step_w : i32
        %dw3 = arith.muli %g3, %step_w : i32
        %dwn = arith.muli %gn, %step_w : i32

        %nw0_r = arith.addi %w0, %dw0 : i32
        %nw1_r = arith.addi %w1, %dw1 : i32
        %nw2_r = arith.addi %w2, %dw2 : i32
        %nw3_r = arith.addi %w3, %dw3 : i32
        %nwn_r = arith.addi %wn, %dwn : i32

        %nw0 = func.call @clamp_sym(%nw0_r, %c8192_i32) : (i32, i32) -> i32
        %nw1 = func.call @clamp_sym(%nw1_r, %c8192_i32) : (i32, i32) -> i32
        %nw2 = func.call @clamp_sym(%nw2_r, %c8192_i32) : (i32, i32) -> i32
        %nw3 = func.call @clamp_sym(%nw3_r, %c8192_i32) : (i32, i32) -> i32
        %nwn = func.call @clamp_sym(%nwn_r, %c1024_i32) : (i32, i32) -> i32

        scf.yield %rec, %h1, %h2, %h3, %nw0, %nw1, %nw2, %nw3, %nwn
            : i32, i32, i32, i32, i32, i32, i32, i32, i32
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // Client Decoder: bit-exact inverse using identical online Sign-LMS neural predictor
  // ---------------------------------------------------------------------------
  func.func @aaa_audio_decode_frame(
      %res_in: memref<1073741824xi16>,
      %rec_out: memref<1073741824xi16>,
      %num_frames: i64,
      %channels: i64,
      %qa_i64: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c12_i32 = arith.constant 12 : i32
    %c2048_i32 = arith.constant 2048 : i32
    %c512_i32 = arith.constant 512 : i32
    %c8192_i32 = arith.constant 8192 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %step_w = arith.constant 16 : i32

    %w0_init = arith.constant 6144 : i32
    %w1_init = arith.constant -2048 : i32
    %w2_init = arith.constant 0 : i32
    %w3_init = arith.constant 0 : i32
    %wn_init = arith.constant 512 : i32

    %qa_raw = arith.trunci %qa_i64 : i64 to i32
    %qa = arith.maxsi %qa_raw, %c1_i32 : i32

    %nf = arith.index_cast %num_frames : i64 to index
    %nc = arith.index_cast %channels : i64 to index

    scf.for %ch = %c0 to %nc step %c1 {
      %fh1, %fh2, %fh3, %fh4, %fw0, %fw1, %fw2, %fw3, %fwn =
        scf.for %n = %c0 to %nf step %c1
          iter_args(%h1 = %c0_i32, %h2 = %c0_i32, %h3 = %c0_i32, %h4 = %c0_i32,
                    %w0 = %w0_init, %w1 = %w1_init, %w2 = %w2_init, %w3 = %w3_init, %wn = %wn_init)
          -> (i32, i32, i32, i32, i32, i32, i32, i32, i32) {
        %base = arith.muli %n, %nc : index
        %idx = arith.addi %base, %ch : index
        %q16 = memref.load %res_in[%idx] : memref<1073741824xi16>
        %q32 = arith.extsi %q16 : i16 to i32

        %p0 = arith.muli %w0, %h1 : i32
        %p1 = arith.muli %w1, %h2 : i32
        %p2 = arith.muli %w2, %h3 : i32
        %p3 = arith.muli %w3, %h4 : i32
        %d_tr = arith.subi %h1, %h2 : i32
        %nl_act = func.call @clamp_sym(%d_tr, %c512_i32) : (i32, i32) -> i32
        %pn = arith.muli %wn, %nl_act : i32

        %a01 = arith.addi %p0, %p1 : i32
        %a23 = arith.addi %p2, %p3 : i32
        %alin = arith.addi %a01, %a23 : i32
        %atot = arith.addi %alin, %pn : i32
        %arnd = arith.addi %atot, %c2048_i32 : i32
        %pred_raw = arith.shrsi %arnd, %c12_i32 : i32
        %pred16 = func.call @clamp_i16(%pred_raw) : (i32) -> i16
        %pred = arith.extsi %pred16 : i16 to i32

        %dq = arith.muli %q32, %qa : i32
        %rec_raw = arith.addi %pred, %dq : i32
        %rec16 = func.call @clamp_i16(%rec_raw) : (i32) -> i16
        %rec = arith.extsi %rec16 : i16 to i32
        memref.store %rec16, %rec_out[%idx] : memref<1073741824xi16>

        %se = func.call @sign_i32(%dq) : (i32) -> i32
        %sh1 = func.call @sign_i32(%h1) : (i32) -> i32
        %sh2 = func.call @sign_i32(%h2) : (i32) -> i32
        %sh3 = func.call @sign_i32(%h3) : (i32) -> i32
        %sh4 = func.call @sign_i32(%h4) : (i32) -> i32
        %snl = func.call @sign_i32(%nl_act) : (i32) -> i32

        %g0 = arith.muli %se, %sh1 : i32
        %g1 = arith.muli %se, %sh2 : i32
        %g2 = arith.muli %se, %sh3 : i32
        %g3 = arith.muli %se, %sh4 : i32
        %gn = arith.muli %se, %snl : i32

        %dw0 = arith.muli %g0, %step_w : i32
        %dw1 = arith.muli %g1, %step_w : i32
        %dw2 = arith.muli %g2, %step_w : i32
        %dw3 = arith.muli %g3, %step_w : i32
        %dwn = arith.muli %gn, %step_w : i32

        %nw0_r = arith.addi %w0, %dw0 : i32
        %nw1_r = arith.addi %w1, %dw1 : i32
        %nw2_r = arith.addi %w2, %dw2 : i32
        %nw3_r = arith.addi %w3, %dw3 : i32
        %nwn_r = arith.addi %wn, %dwn : i32

        %nw0 = func.call @clamp_sym(%nw0_r, %c8192_i32) : (i32, i32) -> i32
        %nw1 = func.call @clamp_sym(%nw1_r, %c8192_i32) : (i32, i32) -> i32
        %nw2 = func.call @clamp_sym(%nw2_r, %c8192_i32) : (i32, i32) -> i32
        %nw3 = func.call @clamp_sym(%nw3_r, %c8192_i32) : (i32, i32) -> i32
        %nwn = func.call @clamp_sym(%nwn_r, %c1024_i32) : (i32, i32) -> i32

        scf.yield %rec, %h1, %h2, %h3, %nw0, %nw1, %nw2, %nw3, %nwn
            : i32, i32, i32, i32, i32, i32, i32, i32, i32
      }
    }
    return
  }
}
