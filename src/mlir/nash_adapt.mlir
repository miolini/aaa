// Adaptive Audio-visual Autoencoder (AAA10) — Complete End-to-End Analytical Backpropagation,
// GRU projection training, Bidirectional Cross-Modal FiLM Gradients, 3-Output Entropy NLL, Adam & Nash (Pure MLIR)
//
// Reconstruction gradients use straight through quantization and sampled video tokens.

module {
  // Estimate each trained coarse neuron's variation about its pooled
  // activation. Use the same complete PCM tensors as the packet encoder.
  func.func @aaa10_audio_activity(%z: memref<1073741824xf32>, %n: i64, %stats: memref<5xf64>) {
    %zero = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %nt = arith.index_cast %n : i64 to index
    %nf = arith.sitofp %n : i64 to f64
    %prev = memref.load %stats[%c4] : memref<5xf64>
    %total = arith.addf %prev, %nf : f64
    memref.store %total, %stats[%c4] : memref<5xf64>
    scf.for %i = %c0 to %c4 step %c1 {
      %sum, %ss = scf.for %j = %c0 to %nt step %c1 iter_args(%s = %zero, %q = %zero) -> (f64, f64) {
        %off = arith.muli %j, %c4 : index
        %p = arith.addi %off, %i : index
        %x = memref.load %z[%p] : memref<1073741824xf32>
        %v = arith.extf %x : f32 to f64
        %sq = arith.mulf %v, %v : f64
        %sn = arith.addf %s, %v : f64
        %qn = arith.addf %q, %sq : f64
        scf.yield %sn, %qn : f64, f64
      }
      %mean = arith.divf %sum, %nf : f64
      %dc = arith.mulf %sum, %mean : f64
      %var = arith.subf %ss, %dc : f64
      %old = memref.load %stats[%i] : memref<5xf64>
      %next = arith.addf %old, %var : f64
      memref.store %next, %stats[%i] : memref<5xf64>
    }
    return
  }

  // Center and condition the most responsive coarse output before FiLM.
  // Compensate both decoder inputs. Online gradients then adapt to the
  // actual joint embedding, quantization and recurrent prediction errors.
  func.func @aaa10_audio_condition(%w: memref<4096xf32>, %stats: memref<5xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c16 = arith.constant 16 : index
    %c1792 = arith.constant 1792 : index
    %c1808 = arith.constant 1808 : index
    %c1872 = arith.constant 1872 : index
    %c2048 = arith.constant 2048 : index
    %c2228 = arith.constant 2228 : index
    %eps = arith.constant 1.0e-10 : f64
    %var, %idx = scf.for %i = %c0 to %c4 step %c1 iter_args(%best = %eps, %k = %c0) -> (f64, index) {
      %v = memref.load %stats[%i] : memref<5xf64>
      %win = arith.cmpf ogt, %v, %best : f64
      %new = arith.select %win, %v, %best : f64
      %id = arith.select %win, %i, %k : index
      scf.yield %new, %id : f64, index
    }
    %active = arith.cmpf ogt, %var, %eps : f64
    scf.if %active {
      %n = memref.load %stats[%c4] : memref<5xf64>
      %invvar = arith.divf %n, %var : f64
      %inv = math.sqrt %invvar : f64
      %target = arith.constant 0.35 : f64
      %limit = arith.constant 64.0 : f64
      %one = arith.constant 1.0 : f64
      %g = arith.mulf %target, %inv : f64
      %bounded = arith.minimumf %g, %limit : f64
      %safe = arith.maximumf %bounded, %one : f64
      %gain = arith.truncf %safe : f64 to f32
      %zero = arith.constant 0.0 : f32
      %offset = arith.muli %idx, %c16 : index
      %base = arith.addi %offset, %c1808 : index
      %sum = scf.for %j = %c0 to %c16 step %c1 iter_args(%s = %zero) -> (f32) {
        %bp = arith.addi %c1792, %j : index
        %b = memref.load %w[%bp] : memref<4096xf32>
        %act = func.call @na_silu_r(%b) : (f32) -> f32
        %wp = arith.addi %base, %j : index
        %v = memref.load %w[%wp] : memref<4096xf32>
        %vg = arith.mulf %v, %gain : f32
        memref.store %vg, %w[%wp] : memref<4096xf32>
        %p = arith.mulf %vg, %act : f32
        %sn = arith.subf %s, %p : f32
        scf.yield %sn : f32
      }
      %bi = arith.addi %c1872, %idx : index
      memref.store %sum, %w[%bi] : memref<4096xf32>
      scf.for %j = %c0 to %c16 step %c1 {
        %row = arith.muli %j, %c6 : index
        %col = arith.addi %row, %idx : index
        %wi = arith.addi %col, %c2048 : index
        %v = memref.load %w[%wi] : memref<4096xf32>
        %scaled = arith.divf %v, %gain : f32
        memref.store %scaled, %w[%wi] : memref<4096xf32>
        %skip = arith.cmpi ult, %j, %c4 : index
        scf.if %skip {
          %si = arith.addi %col, %c2228 : index
          %sv = memref.load %w[%si] : memref<4096xf32>
          %sn = arith.divf %sv, %gain : f32
          memref.store %sn, %w[%si] : memref<4096xf32>
        }
      }
    }
    return
  }
  // Fit the output biases on the received first key packet. The gradient
  // of softsign is (1 - abs(output))^2. Use a straight through derivative
  // for byte rounding and accumulate the full native plane in f64.
  func.func @aaa10_fit_plane(%w: memref<4096xf32>, %src: memref<1073741824xi8>,
      %pred: memref<1073741824xi8>, %length: i64, %start: i64, %end: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %n = arith.index_cast %length : i64 to index
    %lo = arith.index_cast %start : i64 to index
    %hi = arith.index_cast %end : i64 to index
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f32
    %scale = arith.constant 0.0078125 : f32
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (f64) {
      %u = memref.load %src[%i] : memref<1073741824xi8>
      %v = memref.load %pred[%i] : memref<1073741824xi8>
      %x = arith.uitofp %u : i8 to f32
      %y = arith.uitofp %v : i8 to f32
      %err = arith.subf %x, %y : f32
      %ys = arith.mulf %y, %scale : f32
      %out = arith.subf %ys, %one : f32
      %a = math.absf %out : f32
      %d = arith.subf %one, %a : f32
      %der = arith.mulf %d, %d : f32
      %g = arith.mulf %err, %der : f32
      %gf = arith.extf %g : f32 to f64
      %next = arith.addf %s, %gf : f64
      scf.yield %next : f64
    }
    %nf = arith.sitofp %length : i64 to f64
    %avg = arith.divf %sum, %nf : f64
    %grad = arith.truncf %avg : f64 to f32
    %delta = arith.mulf %grad, %scale : f32
    scf.for %j = %lo to %hi step %c1 {
      %b = memref.load %w[%j] : memref<4096xf32>
      %updated = arith.addf %b, %delta : f32
      memref.store %updated, %w[%j] : memref<4096xf32>
    }
    return
  }
  // Shift the coarse latent origin to the first full frame mean.
  // Absorb the inverse translation into both synthesis paths.
  func.func @aaa10_center_latent(%w: memref<4096xf32>, %summary: memref<8xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c6 = arith.constant 6 : index
    %c11 = arith.constant 11 : index
    %c24 = arith.constant 24 : index
    %c664 = arith.constant 664 : index
    %c704 = arith.constant 704 : index
    %c968 = arith.constant 968 : index
    %c1136 = arith.constant 1136 : index
    %c1142 = arith.constant 1142 : index
    %one = arith.constant 1.0 : f32
    %floor = arith.constant 0.0625 : f32
    scf.for %i = %c0 to %c6 step %c1 {
      %s = memref.load %summary[%i] : memref<8xf32>
      %a = math.absf %s : f32
      %d = arith.subf %one, %a : f32
      %den = arith.maximumf %d, %floor : f32
      %mean = arith.divf %s, %den : f32
      %idx = arith.addi %c664, %i : index
      %b = memref.load %w[%idx] : memref<4096xf32>
      %new = arith.subf %b, %mean : f32
      memref.store %new, %w[%idx] : memref<4096xf32>
      scf.for %o = %c0 to %c24 step %c1 {
        %row = arith.muli %o, %c11 : index
        %offset = arith.addi %row, %i : index
        %hi = arith.addi %c704, %offset : index
        %hb = arith.addi %c968, %o : index
        %hw = memref.load %w[%hi] : memref<4096xf32>
        %hv = memref.load %w[%hb] : memref<4096xf32>
        %hp = arith.mulf %hw, %mean : f32
        %hn = arith.addf %hv, %hp : f32
        memref.store %hn, %w[%hb] : memref<4096xf32>
        %skip = arith.cmpi ult, %o, %c6 : index
        scf.if %skip {
          %si = arith.addi %c1142, %offset : index
          %sb = arith.addi %c1136, %o : index
          %sw = memref.load %w[%si] : memref<4096xf32>
          %sv = memref.load %w[%sb] : memref<4096xf32>
          %sp = arith.mulf %sw, %mean : f32
          %sn = arith.addf %sv, %sp : f32
          memref.store %sn, %w[%sb] : memref<4096xf32>
        }
      }
    }
    return
  }

  func.func @aaa10_align_luma(%w: memref<4096xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c6 = arith.constant 6 : index
    %c11 = arith.constant 11 : index
    %c24 = arith.constant 24 : index
    %c664 = arith.constant 664 : index
    %c704 = arith.constant 704 : index
    %c968 = arith.constant 968 : index
    %c1142 = arith.constant 1142 : index
    %one = arith.constant 1.0 : f32
    // Align a coarse neuron with the local gradient of mean synthesized
    // luminance. Differentiate the trained SiLU and skip paths at the
    // centered frame origin, then fold the change into all three matrices.
    %c4 = arith.constant 4 : index
    %c520 = arith.constant 520 : index
    %c992 = arith.constant 992 : index
    %zero = arith.constant 0.0 : f32
    %eps = arith.constant 1.0e-12 : f32
    %axis = memref.alloca() : memref<6xf32>
    %norm2 = scf.for %i = %c0 to %c6 step %c1 iter_args(%sum = %eps) -> (f32) {
      %g = scf.for %o = %c0 to %c4 step %c1 iter_args(%a = %zero) -> (f32) {
        %sr = arith.muli %o, %c11 : index
        %si = arith.addi %sr, %i : index
        %sp = arith.addi %c1142, %si : index
        %s = memref.load %w[%sp] : memref<4096xf32>
        %row = arith.muli %o, %c24 : index
        %base = arith.addi %row, %c992 : index
        %d = scf.for %j = %c0 to %c24 step %c1 iter_args(%b = %s) -> (f32) {
          %r = arith.muli %j, %c11 : index
          %p = arith.addi %r, %i : index
          %l = arith.addi %c704, %p : index
          %h = arith.addi %c968, %j : index
          %k = arith.addi %base, %j : index
          %a1 = memref.load %w[%l] : memref<4096xf32>
          %a2 = memref.load %w[%k] : memref<4096xf32>
          %x = memref.load %w[%h] : memref<4096xf32>
          %der = func.call @na_silu_deriv(%x) : (f32) -> f32
          %p1 = arith.mulf %a1, %der : f32
          %p2 = arith.mulf %p1, %a2 : f32
          %bn = arith.addf %b, %p2 : f32
          scf.yield %bn : f32
        }
        %an = arith.addf %a, %d : f32
        scf.yield %an : f32
      }
      memref.store %g, %axis[%i] : memref<6xf32>
      %sq = arith.mulf %g, %g : f32
      %sn = arith.addf %sum, %sq : f32
      scf.yield %sn : f32
    }
    %norm = math.sqrt %norm2 : f32
    %g0 = memref.load %axis[%c0] : memref<6xf32>
    %pos = arith.cmpf oge, %g0, %zero : f32
    %neg = arith.negf %norm : f32
    %signed = arith.select %pos, %norm, %neg : f32
    %head = arith.addf %g0, %signed : f32
    memref.store %head, %axis[%c0] : memref<6xf32>
    %denom = arith.mulf %signed, %head : f32
    %factor = arith.divf %one, %denom : f32
    func.call @align_neurons(%w, %axis, %factor, %c520, %c24, %c1, %c24) : (memref<4096xf32>, memref<6xf32>, f32, index, index, index, index) -> ()
    func.call @align_neurons(%w, %axis, %factor, %c664, %c1, %c1, %c1) : (memref<4096xf32>, memref<6xf32>, f32, index, index, index, index) -> ()
    func.call @align_neurons(%w, %axis, %factor, %c704, %c24, %c11, %c1) : (memref<4096xf32>, memref<6xf32>, f32, index, index, index, index) -> ()
    func.call @align_neurons(%w, %axis, %factor, %c1142, %c6, %c11, %c1) : (memref<4096xf32>, memref<6xf32>, f32, index, index, index, index) -> ()
    return
  }

  func.func private @align_neurons(%w: memref<4096xf32>, %axis: memref<6xf32>, %factor: f32,
      %base: index, %count: index, %stride: index, %step: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c6 = arith.constant 6 : index
    %zero = arith.constant 0.0 : f32
    scf.for %r = %c0 to %count step %c1 {
      %off = arith.muli %r, %stride : index
      %start = arith.addi %off, %base : index
      %dot = scf.for %i = %c0 to %c6 step %c1 iter_args(%s = %zero) -> (f32) {
        %d = arith.muli %i, %step : index
        %j = arith.addi %start, %d : index
        %v = memref.load %w[%j] : memref<4096xf32>
        %u = memref.load %axis[%i] : memref<6xf32>
        %p = arith.mulf %v, %u : f32
        %n = arith.addf %s, %p : f32
        scf.yield %n : f32
      }
      %coeff = arith.mulf %dot, %factor : f32
      scf.for %i = %c0 to %c6 step %c1 {
        %d = arith.muli %i, %step : index
        %j = arith.addi %start, %d : index
        %v = memref.load %w[%j] : memref<4096xf32>
        %u = memref.load %axis[%i] : memref<6xf32>
        %p = arith.mulf %coeff, %u : f32
        %n = arith.subf %v, %p : f32
        memref.store %n, %w[%j] : memref<4096xf32>
      }
    }
    return
  }
  // Proximal step toward a persistent hidden state. Sparse corrections
  // leave the GRU running open loop for many frames between observations.
  func.func @aaa10_condition_predictor(%w: memref<4096xf32>, %cbr: i64) {
    %zero = arith.constant 0 : i64
    %enabled = arith.cmpi ne, %cbr, %zero : i64
    scf.if %enabled {
      %start = arith.constant 1372 : index
      %projection = arith.constant 1450 : index
      %bias = arith.constant 1486 : index
      %end = arith.constant 1492 : index
      %stride = arith.constant 7 : index
      %one = arith.constant 1 : index
      %zeroi = arith.constant 0 : index
      %f0 = arith.constant 0.0 : f32
      %f1 = arith.constant 1.0 : f32
      %gain = arith.constant 0.015625 : f32
      scf.for %i = %start to %end step %one {
        %inside = arith.cmpi uge, %i, %projection : index
        %before = arith.cmpi ult, %i, %bias : index
        %matrix = arith.andi %inside, %before : i1
        %offset = arith.subi %i, %projection : index
        %rem = arith.remui %offset, %stride : index
        %aligned = arith.cmpi eq, %rem, %zeroi : index
        %diag = arith.andi %matrix, %aligned : i1
        %prior = arith.select %diag, %f1, %f0 : f32
        %v = memref.load %w[%i] : memref<4096xf32>
        %delta = arith.subf %v, %prior : f32
        %step = arith.mulf %delta, %gain : f32
        %result = arith.addf %prior, %step : f32
        memref.store %result, %w[%i] : memref<4096xf32>
      }
    }
    return
  }
  // Unique private activation & derivative helpers (no symbol collision with neural_av_ae.mlir)
  func.func private @na_tanh_r(%x: f32) -> f32 {
    %f1 = arith.constant 1.0 : f32
    %ax = math.absf %x : f32
    %d  = arith.addf %f1, %ax : f32
    %r  = arith.divf %x, %d : f32
    return %r : f32
  }

  func.func private @na_tanh_deriv(%x: f32) -> f32 {
    %f1 = arith.constant 1.0 : f32
    %ax = math.absf %x : f32
    %d  = arith.addf %f1, %ax : f32
    %d2 = arith.mulf %d, %d : f32
    %r  = arith.divf %f1, %d2 : f32
    return %r : f32
  }

  func.func private @na_sigmoid_r(%x: f32) -> f32 {
    %f05 = arith.constant 0.5 : f32
    %f1  = arith.constant 1.0 : f32
    %t   = func.call @na_tanh_r(%x) : (f32) -> f32
    %s   = arith.addf %f1, %t : f32
    %r   = arith.mulf %f05, %s : f32
    return %r : f32
  }

  func.func private @na_silu_r(%x: f32) -> f32 {
    %s = func.call @na_sigmoid_r(%x) : (f32) -> f32
    %r = arith.mulf %x, %s : f32
    return %r : f32
  }

  func.func private @na_silu_deriv(%x: f32) -> f32 {
    %f05 = arith.constant 0.5 : f32
    %s   = func.call @na_sigmoid_r(%x) : (f32) -> f32
    %td  = func.call @na_tanh_deriv(%x) : (f32) -> f32
    %sd  = arith.mulf %f05, %td : f32
    %xs  = arith.mulf %x, %sd : f32
    %r   = arith.addf %s, %xs : f32
    return %r : f32
  }

  // ---------------------------------------------------------------------------
  // 1. Real Adam Optimizer over all 4096 AAA10 Neural Parameters
  // ---------------------------------------------------------------------------
  func.func private @adam_range(
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %m: memref<4096xf32>,
      %v: memref<4096xf32>,
      %lr: f32, %lo: index, %hi: index, %long: i1) {
    %c1 = arith.constant 1 : index
    %f0 = arith.constant 0.0 : f32
    // A file fit gets about twenty updates in ten seconds. Smooth
    // the visual spline moments over that horizon. This Adam variant
    // has no bias correction, so the early steps also become smaller.
    %base = arith.constant 0.9 : f32
    %baseStep = arith.constant 0.1 : f32
    %kan = arith.constant 0.95 : f32
    %kanStep = arith.constant 0.05 : f32
    %b1 = arith.select %long, %kan, %base : f32
    %ob1 = arith.select %long, %kanStep, %baseStep : f32
    %b2 = arith.constant 0.999 : f32
    %ob2 = arith.constant 0.001 : f32
    %eps = arith.constant 1.0e-06 : f32
    %wd  = arith.constant 1.0e-04 : f32
    %gc_hi = arith.constant 2.0 : f32
    %gc_lo = arith.constant -2.0 : f32

    scf.for %i = %lo to %hi step %c1 {
      %g0 = memref.load %grad[%i] : memref<4096xf32>
      %has_g = arith.cmpf one, %g0, %f0 : f32
      scf.if %has_g {
        %g1 = arith.maximumf %g0, %gc_lo : f32
        %g  = arith.minimumf %g1, %gc_hi : f32
        %m0 = memref.load %m[%i] : memref<4096xf32>
        %v0 = memref.load %v[%i] : memref<4096xf32>
        %m1 = arith.mulf %b1, %m0 : f32
        %m2 = arith.mulf %ob1, %g : f32
        %mn = arith.addf %m1, %m2 : f32
        %g2 = arith.mulf %g, %g : f32
        %v1 = arith.mulf %b2, %v0 : f32
        %v2 = arith.mulf %ob2, %g2 : f32
        %vn = arith.addf %v1, %v2 : f32
        memref.store %mn, %m[%i] : memref<4096xf32>
        memref.store %vn, %v[%i] : memref<4096xf32>

        %sv = math.sqrt %vn : f32
        %dn = arith.addf %sv, %eps : f32
        %st = arith.divf %mn, %dn : f32
        %w0 = memref.load %w[%i] : memref<4096xf32>
        %dw = arith.mulf %wd, %w0 : f32
        %tot = arith.addf %st, %dw : f32
        %dl = arith.mulf %lr, %tot : f32
        %wn = arith.subf %w0, %dl : f32
        memref.store %wn, %w[%i] : memref<4096xf32>
        memref.store %f0, %grad[%i] : memref<4096xf32>
      }
    }
    return
  }

  // Project the four luminance neurons onto shared parameters. The
  // direct path still evaluates each output at its own coordinates.
  func.func private @share_luma_rows(%w: memref<4096xf32>, %base: index, %width: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %quarter = arith.constant 0.25 : f32
    scf.for %j = %zero to %width step %one {
      %i0 = arith.addi %base, %j : index
      %i1 = arith.addi %i0, %width : index
      %i2 = arith.addi %i1, %width : index
      %i3 = arith.addi %i2, %width : index
      %a = memref.load %w[%i0] : memref<4096xf32>
      %b = memref.load %w[%i1] : memref<4096xf32>
      %c = memref.load %w[%i2] : memref<4096xf32>
      %d = memref.load %w[%i3] : memref<4096xf32>
      %ab = arith.addf %a, %b : f32
      %cd = arith.addf %c, %d : f32
      %s = arith.addf %ab, %cd : f32
      %mean = arith.mulf %s, %quarter : f32
      memref.store %mean, %w[%i0] : memref<4096xf32>
      memref.store %mean, %w[%i1] : memref<4096xf32>
      memref.store %mean, %w[%i2] : memref<4096xf32>
      memref.store %mean, %w[%i3] : memref<4096xf32>
    }
    return
  }

  func.func private @aaa10_share_luma(%w: memref<4096xf32>) {
    %out = arith.constant 992 : index
    %bias = arith.constant 1136 : index
    %skip = arith.constant 1142 : index
    %h = arith.constant 24 : index
    %one = arith.constant 1 : index
    %in = arith.constant 11 : index
    func.call @share_luma_rows(%w, %out, %h) : (memref<4096xf32>, index, index) -> ()
    func.call @share_luma_rows(%w, %bias, %one) : (memref<4096xf32>, index, index) -> ()
    func.call @share_luma_rows(%w, %skip, %in) : (memref<4096xf32>, index, index) -> ()
    return
  }

  func.func @aaa10_init_kan(%w: memref<4096xf32>) {
    %tag = arith.constant 3455 : index
    %start = arith.constant 3400 : index
    %end = arith.constant 3960 : index
    %one = arith.constant 1 : index
    %magic = arith.constant -1234.5 : f32
    %zero = arith.constant 0.0 : f32
    scf.for %i = %start to %end step %one {
      memref.store %zero, %w[%i] : memref<4096xf32>
    }
    memref.store %magic, %w[%tag] : memref<4096xf32>
    return
  }

  // Initialize both output projections before fitting the first packet.
  // Sparse streams tie the four green outputs and need a smaller starting
  // response to large activations. Independent outputs get a contrast
  // boost that decays with density. Preserve the learned color offsets.
  func.func @aaa10_init_synthesis(%w: memref<4096xf32>, %density: f32) {
    %one = arith.constant 1.0 : f32
    // Below one bit per feature use the faster update below. Between
    // one and two bits limit the starting response of both projections.
    %bit = arith.constant 0.125 : f32
    %two = arith.constant 0.25 : f32
    %minimum = arith.constant 0.015625 : f32
    %shared = arith.constant 0.0625 : f32
    %atleast = arith.cmpf oge, %density, %bit : f32
    %below = arith.cmpf olt, %density, %two : f32
    %narrow = arith.andi %atleast, %below : i1
    %small = arith.select %narrow, %minimum, %shared : f32
    %half = arith.constant 0.5 : f32
    %tied = arith.cmpf olt, %density, %one : f32
    %scale = arith.maximumf %one, %density : f32
    // Hold the contrast increment at 1/8 from four to eight bytes
    // per activation, then taper it continuously toward zero.
    %base = arith.divf %half, %scale : f32
    %inv = arith.divf %one, %scale : f32
    %bounded = arith.minimumf %inv, %bit : f32
    %extra = arith.maximumf %base, %bounded : f32
    %dense = arith.addf %one, %extra : f32
    %gain = arith.select %tied, %small, %dense : f32
    %rows = arith.constant 6 : index
    func.call @scale_projections(%w, %rows, %gain) : (memref<4096xf32>, index, f32) -> ()
    return
  }

  // Adjust only the learned luminance projections after the final Adam step.
  func.func @aaa10_finish_synthesis(%w: memref<4096xf32>, %density: f32) {
    %rows = arith.constant 4 : index
    // Limit the gain as joint feature density rises.
    %unit = arith.constant 1.0 : f32
    %quarter = arith.constant 0.25 : f32
    %scale = arith.maximumf %density, %unit : f32
    %extra = arith.divf %quarter, %scale : f32
    %gain = arith.addf %unit, %extra : f32
    // Preserve the decoder response when every latent input is zero.
    %zero = arith.constant 0 : index
    %step = arith.constant 1 : index
    %width = arith.constant 24 : index
    %hidden = arith.constant 968 : index
    %out = arith.constant 992 : index
    %bias = arith.constant 1136 : index
    %dec = arith.subf %unit, %gain : f32
    %ones = arith.constant dense<1.0> : vector<24xf32>
    %half = arith.constant dense<0.5> : vector<24xf32>
    %h = vector.load %w[%hidden] : memref<4096xf32>, vector<24xf32>
    %abs = math.absf %h : vector<24xf32>
    %den = arith.addf %ones, %abs : vector<24xf32>
    %soft = arith.divf %h, %den : vector<24xf32>
    %shift = arith.addf %ones, %soft : vector<24xf32>
    %gate = arith.mulf %half, %shift : vector<24xf32>
    %act = arith.mulf %h, %gate : vector<24xf32>
    scf.for %i = %zero to %rows step %step {
      %offset = arith.muli %i, %width : index
      %idx = arith.addi %offset, %out : index
      %row = vector.load %w[%idx] : memref<4096xf32>, vector<24xf32>
      %prod = arith.mulf %row, %act : vector<24xf32>
      %sum = vector.reduction <add>, %prod : vector<24xf32> into f32
      %diff = arith.mulf %sum, %dec : f32
      %bi = arith.addi %bias, %i : index
      %b = memref.load %w[%bi] : memref<4096xf32>
      %next = arith.addf %b, %diff : f32
      memref.store %next, %w[%bi] : memref<4096xf32>
    }
    func.call @scale_projections(%w, %rows, %gain) : (memref<4096xf32>, index, f32) -> ()
    %marker = arith.constant 3455 : index
    %magic = arith.constant -1234.5 : f32
    %tag = memref.load %w[%marker] : memref<4096xf32>
    %enabled = arith.cmpf oeq, %tag, %magic : f32
    scf.if %enabled {
      // Penalize excess endpoint power relative to both interior knots.
      // Apply one smooth multiplier to the full bank so the learned shapes,
      // relative channel strengths and exact zero response are preserved.
      %origin = arith.constant 3456 : index
      %end = arith.constant 3600 : index
      %outerOffset = arith.constant 18 : index
      %six = arith.constant 6 : index
      %twelve = arith.constant 12 : index
      %nil = arith.constant 0.0 : f32
      %energy = scf.for %i = %origin to %end step %width iter_args(%s = %nil) -> f32 {
        %right = arith.addi %i, %outerOffset : index
        %l = vector.load %w[%i] : memref<4096xf32>, vector<6xf32>
        %r = vector.load %w[%right] : memref<4096xf32>, vector<6xf32>
        %ll = arith.mulf %l, %l : vector<6xf32>
        %rr = arith.mulf %r, %r : vector<6xf32>
        %pair = arith.addf %ll, %rr : vector<6xf32>
        %a = arith.addi %i, %six : index
        %b = arith.addi %i, %twelve : index
        %u = vector.load %w[%a] : memref<4096xf32>, vector<6xf32>
        %v = vector.load %w[%b] : memref<4096xf32>, vector<6xf32>
        %uu = arith.mulf %u, %u : vector<6xf32>
        %vv = arith.mulf %v, %v : vector<6xf32>
        %inner = arith.addf %uu, %vv : vector<6xf32>
        %excess = arith.subf %pair, %inner : vector<6xf32>
        %e = vector.reduction <add>, %excess : vector<6xf32> into f32
        %total = arith.addf %s, %e : f32
        scf.yield %total : f32
      }
      // The mean power scale is (1/8)^2 over 72 endpoints. The squared
      // positive part makes the gain continuously differentiable at zero.
      %reference = arith.constant 1.125 : f32
      %above = arith.maximumf %energy, %nil : f32
      %ratio = arith.divf %above, %reference : f32
      %square = arith.mulf %ratio, %ratio : f32
      %positive = arith.addf %unit, %square : f32
      %root = math.sqrt %positive : f32
      %weight = arith.divf %unit, %root : f32
      %shrink = vector.broadcast %weight : f32 to vector<6xf32>
      scf.for %i = %origin to %end step %six {
        %row = vector.load %w[%i] : memref<4096xf32>, vector<6xf32>
        %bounded = arith.mulf %row, %shrink : vector<6xf32>
        vector.store %bounded, %w[%i] : memref<4096xf32>, vector<6xf32>
      }
    }
    return
  }

  func.func private @scale_projections(%w: memref<4096xf32>, %rows: index, %gain: f32) {
    %start = arith.constant 992 : index
    %direct = arith.constant 1142 : index
    %step = arith.constant 1 : index
    %hidden = arith.constant 24 : index
    %inputs = arith.constant 11 : index
    %hg = vector.broadcast %gain : f32 to vector<24xf32>
    %dg = vector.broadcast %gain : f32 to vector<11xf32>
    %zero = arith.constant 0 : index
    scf.for %i = %zero to %rows step %step {
      %r = arith.muli %i, %hidden : index
      %h = arith.addi %start, %r : index
      %w2 = vector.load %w[%h] : memref<4096xf32>, vector<24xf32>
      %init2 = arith.mulf %w2, %hg : vector<24xf32>
      vector.store %init2, %w[%h] : memref<4096xf32>, vector<24xf32>
      %s = arith.muli %i, %inputs : index
      %d = arith.addi %direct, %s : index
      %ws = vector.load %w[%d] : memref<4096xf32>, vector<11xf32>
      %inits = arith.mulf %ws, %dg : vector<11xf32>
      vector.store %inits, %w[%d] : memref<4096xf32>, vector<11xf32>
    }
    return
  }

  // Keep a packed running mean of the 504 RGB synthesis parameters
  // and 144 KAN knots. At file close extrapolate along the displacement
  // from that mean. Neither online learning nor prediction sees the change.
  func.func @aaa_synthesis_history(%w: memref<4096xf32>, %mean: memref<648xf32>,
      %previous: i64, %finish: i64, %density: f32) {
    %z = arith.constant 0 : index
    %four = arith.constant 4 : index
    %base = arith.constant 704 : index
    %size = arith.constant 504 : index
    %end = arith.constant 648 : index
    %knots = arith.constant 3456 : index
    %offset = arith.subi %knots, %size : index
    %zero = arith.constant 0 : i64
    %final = arith.cmpi ne, %finish, %zero : i64
    %one = arith.constant 1.0 : f32
    // Use the density bands from the analysis Jacobian and knot optimizer.
    %low = arith.constant 0.25 : f32
    %mid = arith.constant 0.5 : f32
    %rare = arith.cmpf olt, %density, %low : f32
    %slow = arith.cmpf olt, %density, %mid : f32
    %sparse = arith.cmpf olt, %density, %one : f32
    %oneBit = arith.constant 0.125 : f32
    %paired = arith.cmpf oge, %density, %oneBit : f32
    %adjust = arith.andi %paired, %sparse : i1
    %project = arith.andi %final, %adjust : i1
    %small = arith.constant 0.375 : f32
    %large = arith.constant 0.75 : f32
    %extra = arith.constant 2.0 : f32
    %baseGain = arith.select %rare, %small, %large : f32
    %knotGain = arith.select %rare, %extra, %large : f32
    %n = arith.sitofp %previous : i64 to f32
    %count = arith.addf %n, %one : f32
    %ratio = arith.divf %one, %count : f32
    scf.for %j = %z to %end step %four {
      %first = arith.cmpi ult, %j, %size : index
      %gain = arith.select %first, %baseGain, %knotGain : f32
      %factor = arith.select %final, %gain, %ratio : f32
      %weight = vector.broadcast %factor : f32 to vector<4xf32>
      %start = arith.select %first, %base, %offset : index
      %i = arith.addi %start, %j : index
      %x = vector.load %w[%i] : memref<4096xf32>, vector<4xf32>
      %y = vector.load %mean[%j] : memref<648xf32>, vector<4xf32>
      %diff = arith.subf %x, %y : vector<4xf32>
      %delta = arith.mulf %diff, %weight : vector<4xf32>
      scf.if %final {
        %updated = arith.addf %x, %delta : vector<4xf32>
        vector.store %updated, %w[%i] : memref<4096xf32>, vector<4xf32>
      } else {
        %next = arith.addf %y, %delta : vector<4xf32>
        vector.store %next, %mean[%j] : memref<648xf32>, vector<4xf32>
      }
    }
    // Adjust only the odd component of each learned spline.
    // Pair opposite knots, preserving their sum and the fixed origin.
    scf.if %project {
      %stride = arith.constant 24 : index
      %six = arith.constant 6 : index
      %span = arith.constant 12 : index
      %last = arith.constant 18 : index
      %stop = arith.constant 3600 : index
      %damp = arith.constant -0.25 : f32
      // Below two bits the supervised targets retain their original
      // contrast. Expand the odd part only, keeping the even part fixed.
      %early = arith.constant 2.5 : f32
      %later = arith.select %slow, %damp, %small : f32
      %scale = arith.select %rare, %early, %later : f32
      %boost = vector.broadcast %scale : f32 to vector<6xf32>
      scf.for %edge = %knots to %stop step %stride {
        %right = arith.addi %edge, %last : index
        scf.for %off = %z to %span step %six {
          %a = arith.addi %edge, %off : index
          %b = arith.subi %right, %off : index
          %lo = vector.load %w[%a] : memref<4096xf32>, vector<6xf32>
          %hi = vector.load %w[%b] : memref<4096xf32>, vector<6xf32>
          %gap = arith.subf %hi, %lo : vector<6xf32>
          %add = arith.mulf %gap, %boost : vector<6xf32>
          %l = arith.subf %lo, %add : vector<6xf32>
          %h = arith.addf %hi, %add : vector<6xf32>
          vector.store %l, %w[%a] : memref<4096xf32>, vector<6xf32>
          vector.store %h, %w[%b] : memref<4096xf32>, vector<6xf32>
        }
      }
    }
    return
  }

  // File adaptation must never project or update the recurrent predictor.
  func.func @aaa10_video_step(
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %m: memref<4096xf32>,
      %v: memref<4096xf32>,
      %density: f32) {
    // More bits per feature permit distinct subpixel weights. Temper
    // the step as the quantized inputs approach the pretrained regime.
    %one = arith.constant 1.0 : f32
    %bit = arith.constant 0.125 : f32
    %fast = arith.constant 0.016 : f32
    %normal = arith.constant 0.008 : f32
    %rare = arith.cmpf olt, %density, %bit : f32
    %peak = arith.select %rare, %fast, %normal : f32
    %safe = arith.maximumf %one, %density : f32
    %lr = arith.divf %peak, %safe : f32
    %lo = arith.constant 704 : index
    %hi = arith.constant 1208 : index
    // Keep the original direct projection for extremely sparse codes
    // and the dense range where projection calibration tapers off.
    %low = arith.constant 0.25 : f32
    %dense_limit = arith.constant 8.0 : f32
    %enough = arith.cmpf oge, %density, %low : f32
    %below = arith.cmpf olt, %density, %dense_limit : f32
    %use_chain = arith.andi %enough, %below : i1
    %true = arith.constant true
    %standard = arith.constant false
    %legacy = arith.xori %use_chain, %true : i1
    scf.if %legacy {
      func.call @adam_range(%w, %grad, %m, %v, %lr, %lo, %hi, %standard) : (memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, f32, index, index, i1) -> ()
    }
    %marker = arith.constant 3455 : index
    %magic = arith.constant -1234.5 : f32
    %tag = memref.load %w[%marker] : memref<4096xf32>
    %enabled = arith.cmpf oeq, %tag, %magic : f32
    scf.if %enabled {
      %start = arith.constant 3456 : index
      %end = arith.constant 3600 : index
      %mid = arith.constant 0.5 : f32
      %sparseK = arith.cmpf olt, %density, %one : f32
      %smoothK = arith.andi %use_chain, %sparseK : i1
      %higher = arith.cmpf oge, %density, %mid : f32
      %fastK = arith.andi %higher, %sparseK : i1
      %fastRate = arith.constant 3.0 : f32
      %mult = arith.select %fastK, %fastRate, %mid : f32
      %klr = arith.mulf %lr, %mult : f32
      // Straight through surrogate. Project RGB loss through the direct
      // synthesis Jacobian on the reconstructed spline basis. Hold
      // pooling, recurrent state and the rate controller fixed.
      %zeroI = arith.constant 0 : index
      %oneI = arith.constant 1 : index
      %four = arith.constant 4 : index
      %six = arith.constant 6 : index
      %eleven = arith.constant 11 : index
      %count = arith.constant 24 : index
      %skip = arith.constant 1142 : index
      %analysis = arith.constant 3400 : index
      %stop = arith.constant 3424 : index
      %zeroF = arith.constant 0.0 : f32
      scf.for %j = %zeroI to %count step %oneI {
        %c = arith.divui %j, %four : index
        %offset = arith.muli %j, %six : index
        %base = arith.addi %start, %offset : index
        %col = arith.addi %skip, %c : index
        %sum = scf.for %o = %zeroI to %six step %oneI iter_args(%s = %zeroF) -> f32 {
          %row = arith.muli %o, %eleven : index
          %wi = arith.addi %row, %col : index
          %gi = arith.addi %base, %o : index
          %a = memref.load %w[%wi] : memref<4096xf32>
          %b = memref.load %grad[%gi] : memref<4096xf32>
          %prod = arith.mulf %a, %b : f32
          %next = arith.addf %s, %prod : f32
          scf.yield %next : f32
        }
        %dest = arith.addi %analysis, %j : index
        %nonlinear = memref.load %grad[%dest] : memref<4096xf32>
        %full = arith.addf %sum, %nonlinear : f32
        %total = arith.select %use_chain, %full, %sum : f32
        memref.store %total, %grad[%dest] : memref<4096xf32>
      }
      %elr = arith.mulf %low, %lr : f32
      func.call @adam_range(%w, %grad, %m, %v, %elr, %analysis, %stop, %smoothK) : (memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, f32, index, index, i1) -> ()
      func.call @adam_range(%w, %grad, %m, %v, %klr, %start, %end, %smoothK) : (memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, f32, index, index, i1) -> ()
    }
    scf.if %use_chain {
      func.call @adam_range(%w, %grad, %m, %v, %lr, %lo, %hi, %standard) : (memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, f32, index, index, i1) -> ()
    }
    %sparse = arith.cmpf olt, %density, %one : f32
    scf.if %sparse {
      func.call @aaa10_share_luma(%w) : (memref<4096xf32>) -> ()
    }
    return
  }

  func.func @aaa10_adam_step(
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %m: memref<4096xf32>,
      %v: memref<4096xf32>,
      %lr: f32, %step_t: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4096 = arith.constant 4096 : index
    %f0 = arith.constant 0.0 : f32
    %standard = arith.constant false
    func.call @adam_range(%w, %grad, %m, %v, %lr, %c0, %c4096, %standard) : (memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, memref<4096xf32>, f32, index, index, i1) -> ()
    // Bound the projection row norm without shrinking the learned diagonal
    // every time the cross channel coefficients exceed the remaining budget.
    %c5_p    = arith.constant 5 : index
    %c6_p    = arith.constant 6 : index
    %c1450_p = arith.constant 1450 : index
    %c1486_p = arith.constant 1486 : index
    %c1492_p = arith.constant 1492 : index
    %f0995   = arith.constant 0.995 : f32
    %f090    = arith.constant 0.90 : f32
    %f085    = arith.constant 0.85 : f32
    %f099    = arith.constant 0.99 : f32
    %fo_lo   = arith.constant -0.02 : f32
    %fo_hi   = arith.constant 0.02 : f32
    %fb_lo   = arith.constant -0.002 : f32
    %fb_hi   = arith.constant 0.002 : f32
    scf.for %r = %c0 to %c6_p step %c1 {
      %r6 = arith.muli %r, %c6_p : index
      %rb = arith.addi %c1450_p, %r6 : index
      %l1 = scf.for %c = %c0 to %c6_p step %c1 iter_args(%acc = %f0) -> (f32) {
        %wi = arith.addi %rb, %c : index
        %wv0 = memref.load %w[%wi] : memref<4096xf32>
        %is_d = arith.cmpi eq, %r, %c : index
        %wv = scf.if %is_d -> (f32) {
          %d1 = arith.maximumf %wv0, %f090 : f32
          %d2 = arith.minimumf %d1, %f0995 : f32
          scf.yield %d2 : f32
        } else {
          %o1 = arith.maximumf %wv0, %fo_lo : f32
          %o2 = arith.minimumf %o1, %fo_hi : f32
          scf.yield %o2 : f32
        }
        memref.store %wv, %w[%wi] : memref<4096xf32>
        %av = math.absf %wv : f32
        %cross = arith.select %is_d, %f0, %av : f32
        %na = arith.addf %acc, %cross : f32
        scf.yield %na : f32
      }
      %di = arith.addi %rb, %r : index
      %diag = memref.load %w[%di] : memref<4096xf32>
      %budget = arith.subf %f0995, %diag : f32
      %over = arith.cmpf ogt, %l1, %budget : f32
      scf.if %over {
        %sc = arith.divf %budget, %l1 : f32
        scf.for %c = %c0 to %c6_p step %c1 {
          %wi = arith.addi %rb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %scaled = arith.mulf %wv, %sc : f32
          %keep = arith.cmpi eq, %c, %r : index
          %nw = arith.select %keep, %wv, %scaled : f32
          memref.store %nw, %w[%wi] : memref<4096xf32>
        }
      }
      %bi = arith.addi %c1486_p, %r : index
      %bv = memref.load %w[%bi] : memref<4096xf32>
      %b1c = arith.maximumf %bv, %fb_lo : f32
      %b2c = arith.minimumf %b1c, %fb_hi : f32
      memref.store %b2c, %w[%bi] : memref<4096xf32>
    }
    scf.for %k = %c0 to %c5_p step %c1 {
      %ai = arith.addi %c1492_p, %k : index
      %av = memref.load %w[%ai] : memref<4096xf32>
      %a1 = arith.maximumf %av, %f085 : f32
      %a2 = arith.minimumf %a1, %f099 : f32
      memref.store %a2, %w[%ai] : memref<4096xf32>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // Pull back a FiLM loss to the other encoder's mean latent.
  // Bias gradients already sum the preactivation adjoints over tokens.
  // For each affine head use W^T db, then differentiate softsign(mean).
  // The receiving trainer divides by tokens * elements, so compensate
  // only for elements here (16 audio or 96 video values per token).
  func.func @aaa10_pool_backward(
      %w: memref<4096xf32>, %grad: memref<4096xf32>,
      %summary: memref<8xf32>, %dst: memref<8xf32>, %from_video: i64) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %six = arith.constant 6 : index
    %av = arith.constant 2496 : index
    %va = arith.constant 2560 : index
    %i0 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %a = arith.constant 16.0 : f32
    %v = arith.constant 96.0 : f32
    %video = arith.cmpi ne, %from_video, %i0 : i64
    %cols = arith.select %video, %four, %six : index
    %rows = arith.select %video, %six, %four : index
    %base = arith.select %video, %av, %va : index
    %scale = arith.select %video, %a, %v : f32
    %size = arith.muli %cols, %rows : index
    %gb = arith.addi %base, %size : index
    %beta = arith.addi %gb, %rows : index
    %bb = arith.addi %beta, %size : index
    scf.for %i = %zero to %cols step %one {
      %sum = scf.for %j = %zero to %rows step %one iter_args(%acc = %f0) -> (f32) {
        %row = arith.muli %j, %cols : index
        %k = arith.addi %row, %i : index
        %gi = arith.addi %base, %k : index
        %bi = arith.addi %beta, %k : index
        %dg = arith.addi %gb, %j : index
        %db = arith.addi %bb, %j : index
        %wg = memref.load %w[%gi] : memref<4096xf32>
        %wb = memref.load %w[%bi] : memref<4096xf32>
        %gg = memref.load %grad[%dg] : memref<4096xf32>
        %bg = memref.load %grad[%db] : memref<4096xf32>
        %x = arith.mulf %wg, %gg : f32
        %y = arith.mulf %wb, %bg : f32
        %xy = arith.addf %x, %y : f32
        %next = arith.addf %acc, %xy : f32
        scf.yield %next : f32
      }
      %s = memref.load %summary[%i] : memref<8xf32>
      %abs = math.absf %s : f32
      %r = arith.subf %f1, %abs : f32
      %deriv = arith.mulf %r, %r : f32
      %dx = arith.mulf %sum, %deriv : f32
      %out = arith.mulf %dx, %scale : f32
      memref.store %out, %dst[%i] : memref<8xf32>
    }
    return
  }

  // 2. End-to-End 3-Scale Video + A->V FiLM Analytical Backpropagation + STE
  //    Spatial sampling approximates the full video mean Jacobian.
  //    Trains ALL of: Enc S0, Enc S1, Enc S2, A->V FiLM, and Dec Synthesis + Skip!
  // ---------------------------------------------------------------------------
  func.func @aaa10_train_step_video(
      %y_in: memref<1073741824xi8>,
      %u_in: memref<1073741824xi8>,
      %v_in: memref<1073741824xi8>,
      %g_a: memref<8xf32>,
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %pw: i64, %ph: i64,
      %qs2: f32, %qs1: f32, %qs0: f32,
      %lambda_r: f32, %stride_tok: i64, %upstream: memref<8xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c8 = arith.constant 8 : index
    %c9 = arith.constant 9 : index
    %c10 = arith.constant 10 : index
    %c11 = arith.constant 11 : index
    %c16 = arith.constant 16 : index
    %c24 = arith.constant 24 : index
    %c96 = arith.constant 96 : index
    %c112 = arith.constant 112 : index
    %c144 = arith.constant 144 : index
    %c160 = arith.constant 160 : index
    %c256 = arith.constant 256 : index
    %c272 = arith.constant 272 : index
    %c320 = arith.constant 320 : index
    %c352 = arith.constant 352 : index
    %c496 = arith.constant 496 : index
    %c520 = arith.constant 520 : index
    %c664 = arith.constant 664 : index
    %c704 = arith.constant 704 : index
    %c968 = arith.constant 968 : index
    %c992 = arith.constant 992 : index
    %c1136 = arith.constant 1136 : index
    %c1142 = arith.constant 1142 : index
    %c2496 = arith.constant 2496 : index
    %c2520 = arith.constant 2520 : index
    %c2526 = arith.constant 2526 : index
    %c2550 = arith.constant 2550 : index
    %c4096 = arith.constant 4096 : index

    %f0 = arith.constant 0.0 : f32
    %f025 = arith.constant 0.25 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %fn1 = arith.constant -1.0 : f32
    %f00625 = arith.constant 0.0625 : f32 // 1/16
    %finv128 = arith.constant 0.0078125 : f32
    %fmins = arith.constant 1.0e-04 : f32

    %q2s = arith.maximumf %qs2, %fmins : f32
    %q1s = arith.maximumf %qs1, %fmins : f32
    %q0s = arith.maximumf %qs0, %fmins : f32
    %iq2 = arith.divf %f1, %q2s : f32
    %iq1 = arith.divf %f1, %q1s : f32
    %iq0 = arith.divf %f1, %q0s : f32

    %pwi = arith.index_cast %pw : i64 to index
    %phi = arith.index_cast %ph : i64 to index
    %uwi = arith.divui %pwi, %c2 : index
    %w2  = arith.divui %pwi, %c8 : index
    %h2  = arith.divui %phi, %c8 : index
    %stp0 = arith.index_cast %stride_tok : i64 to index
    %stp  = arith.maxui %stp0, %c1 : index

    // Hoisted L1 buffers
    %gam_pre = memref.alloca() : memref<6xf32>
    %bet_pre = memref.alloca() : memref<6xf32>
    %gam_val = memref.alloca() : memref<6xf32>
    %bet_val = memref.alloca() : memref<6xf32>

    %q0_all  = memref.alloca() : memref<96xf32>  // 16 quads x 6 pixels
    %q1_all  = memref.alloca() : memref<24xf32>  // 4 mid x 6
    %q2_in   = memref.alloca() : memref<6xf32>
    %err6    = memref.alloca() : memref<6xf32>
    %td6     = memref.alloca() : memref<6xf32>
    %gout6   = memref.alloca() : memref<6xf32>
    %s2_pre  = memref.alloca() : memref<24xf32>
    %s2_act  = memref.alloca() : memref<24xf32>
    %z2_raw  = memref.alloca() : memref<6xf32>
    %z2_hat  = memref.alloca() : memref<6xf32>
    %s1_pre  = memref.alloca() : memref<64xf32>  // 4 x 16
    %s1_act  = memref.alloca() : memref<64xf32>
    %z1_hat  = memref.alloca() : memref<12xf32>  // 4 x 3
    %s0_pre  = memref.alloca() : memref<16xf32>
    %s0_act  = memref.alloca() : memref<16xf32>
    %in11    = memref.alloca() : memref<11xf32>
    %d_pre   = memref.alloca() : memref<24xf32>
    %d_act   = memref.alloca() : memref<24xf32>
    %g_in11  = memref.alloca() : memref<11xf32>
    %g_d24   = memref.alloca() : memref<24xf32>
    %g_z2    = memref.alloca() : memref<6xf32>
    %g_z1    = memref.alloca() : memref<12xf32>
    %g_s0_16 = memref.alloca() : memref<16xf32>
    %g_s1_16 = memref.alloca() : memref<16xf32>
    %g_s2_24 = memref.alloca() : memref<24xf32>

    // Zero grad buffer
    scf.for %i = %c0 to %c4096 step %c1 { memref.store %f0, %grad[%i] : memref<4096xf32> }

    // Precompute A->V FiLM (gamma, beta)
    scf.for %o = %c0 to %c6 step %c1 {
      %o4 = arith.muli %o, %c4 : index
      %wgb = arith.addi %c2496, %o4 : index
      %wbb = arith.addi %c2526, %o4 : index
      %bgi = arith.addi %c2520, %o : index
      %bbi = arith.addi %c2550, %o : index
      %bg0 = memref.load %w[%bgi] : memref<4096xf32>
      %bb0 = memref.load %w[%bbi] : memref<4096xf32>
      %gv, %bv = scf.for %c = %c0 to %c4 step %c1 iter_args(%sg = %bg0, %sb = %bb0) -> (f32, f32) {
        %gi = arith.addi %wgb, %c : index
        %bi = arith.addi %wbb, %c : index
        %wg = memref.load %w[%gi] : memref<4096xf32>
        %wb = memref.load %w[%bi] : memref<4096xf32>
        %ga = memref.load %g_a[%c] : memref<8xf32>
        %pg = arith.mulf %wg, %ga : f32
        %pb = arith.mulf %wb, %ga : f32
        %ng = arith.addf %sg, %pg : f32
        %nb = arith.addf %sb, %pb : f32
        scf.yield %ng, %nb : f32, f32
      }
      %gt = func.call @na_tanh_r(%gv) : (f32) -> f32
      %bt = func.call @na_tanh_r(%bv) : (f32) -> f32
      %g1 = arith.addf %f1, %gt : f32
      memref.store %gv, %gam_pre[%o] : memref<6xf32>
      memref.store %bv, %bet_pre[%o] : memref<6xf32>
      memref.store %g1, %gam_val[%o] : memref<6xf32>
      memref.store %bt, %bet_val[%o] : memref<6xf32>
    }

    %tot_loss, %tot_cnt = scf.for %ly = %c0 to %h2 step %stp
        iter_args(%al = %f0, %ac = %f0) -> (f32, f32) {
      %py0 = arith.muli %ly, %c8 : index
      %uy0 = arith.muli %ly, %c4 : index
      %yl, %yc = scf.for %lx = %c0 to %w2 step %stp
          iter_args(%bl = %al, %bc = %ac) -> (f32, f32) {
        %px0 = arith.muli %lx, %c8 : index
        %ux0 = arith.muli %lx, %c4 : index

        scf.for %k = %c0 to %c24 step %c1 { memref.store %f0, %q1_all[%k] : memref<24xf32> }
        scf.for %k = %c0 to %c6  step %c1 {
          memref.store %f0, %q2_in[%k] : memref<6xf32>
          memref.store %f0, %g_z2[%k]  : memref<6xf32>
        }
        %c12 = arith.constant 12 : index
        scf.for %k = %c0 to %c12 step %c1 { memref.store %f0, %g_z1[%k] : memref<12xf32> }

        // Load all 16 quads in the 8x8 cell + build exact S1 (4x6) and S2 (6) pooled inputs
        scf.for %sy = %c0 to %c4 step %c1 {
          %uy = arith.addi %uy0, %sy : index
          %ur = arith.muli %uy, %uwi : index
          %sy2 = arith.muli %sy, %c2 : index
          %yy0 = arith.addi %py0, %sy2 : index
          %yy1 = arith.addi %yy0, %c1 : index
          %yr0 = arith.muli %yy0, %pwi : index
          %yr1 = arith.muli %yy1, %pwi : index
          %q1y = arith.divui %sy, %c2 : index
          %s4y = arith.muli %sy, %c4 : index

          scf.for %sx = %c0 to %c4 step %c1 {
            %ux = arith.addi %ux0, %sx : index
            %ui = arith.addi %ur, %ux : index
            %sx2 = arith.muli %sx, %c2 : index
            %xx0 = arith.addi %px0, %sx2 : index
            %xx1 = arith.addi %xx0, %c1 : index
            %i00 = arith.addi %yr0, %xx0 : index
            %i01 = arith.addi %yr0, %xx1 : index
            %i10 = arith.addi %yr1, %xx0 : index
            %i11 = arith.addi %yr1, %xx1 : index

            %b00 = memref.load %y_in[%i00] : memref<1073741824xi8>
            %b01 = memref.load %y_in[%i01] : memref<1073741824xi8>
            %b10 = memref.load %y_in[%i10] : memref<1073741824xi8>
            %b11 = memref.load %y_in[%i11] : memref<1073741824xi8>
            // Full RGB projection. Share spatial detail across three output heads.
            %uraw00 = memref.load %u_in[%i00] : memref<1073741824xi8>
            %uf00 = arith.uitofp %uraw00 : i8 to f32
            %uraw01 = memref.load %u_in[%i01] : memref<1073741824xi8>
            %uf01 = arith.uitofp %uraw01 : i8 to f32
            %uraw10 = memref.load %u_in[%i10] : memref<1073741824xi8>
            %uf10 = arith.uitofp %uraw10 : i8 to f32
            %uraw11 = memref.load %u_in[%i11] : memref<1073741824xi8>
            %uf11 = arith.uitofp %uraw11 : i8 to f32
            %utop = arith.addf %uf00, %uf01 : f32
            %ubot = arith.addf %uf10, %uf11 : f32
            %usum = arith.addf %utop, %ubot : f32
            %uavg = arith.mulf %usum, %f025 : f32
            %mu = arith.mulf %uavg, %finv128 : f32
            %vraw00 = memref.load %v_in[%i00] : memref<1073741824xi8>
            %vf00 = arith.uitofp %vraw00 : i8 to f32
            %vraw01 = memref.load %v_in[%i01] : memref<1073741824xi8>
            %vf01 = arith.uitofp %vraw01 : i8 to f32
            %vraw10 = memref.load %v_in[%i10] : memref<1073741824xi8>
            %vf10 = arith.uitofp %vraw10 : i8 to f32
            %vraw11 = memref.load %v_in[%i11] : memref<1073741824xi8>
            %vf11 = arith.uitofp %vraw11 : i8 to f32
            %vtop = arith.addf %vf00, %vf01 : f32
            %vbot = arith.addf %vf10, %vf11 : f32
            %vsum = arith.addf %vtop, %vbot : f32
            %vavg = arith.mulf %vsum, %f025 : f32
            %mv = arith.mulf %vavg, %finv128 : f32
            %brBase = arith.addf %uavg, %vavg : f32
            %thirdRGB = arith.constant 0.333333333 : f32
            %greenSum = arith.constant 0.0 : f32
            %green00 = arith.uitofp %b00 : i8 to f32
            %gs0 = arith.addf %greenSum, %green00 : f32
            %green01 = arith.uitofp %b01 : i8 to f32
            %gs1 = arith.addf %gs0, %green01 : f32
            %green10 = arith.uitofp %b10 : i8 to f32
            %gs2 = arith.addf %gs1, %green10 : f32
            %green11 = arith.uitofp %b11 : i8 to f32
            %gs3 = arith.addf %gs2, %green11 : f32
            %gBase = arith.mulf %gs3, %f025 : f32
            %rgbBase = arith.addf %brBase, %gBase : f32
            %br00 = arith.addf %uf00, %vf00 : f32
            %rgb00 = arith.addf %br00, %green00 : f32
            %diffRGB00 = arith.subf %rgb00, %rgbBase : f32
            %acRGB00 = arith.mulf %diffRGB00, %thirdRGB : f32
            %head00 = arith.addf %gBase, %acRGB00 : f32
            %m00 = arith.mulf %head00, %finv128 : f32
            %br01 = arith.addf %uf01, %vf01 : f32
            %rgb01 = arith.addf %br01, %green01 : f32
            %diffRGB01 = arith.subf %rgb01, %rgbBase : f32
            %acRGB01 = arith.mulf %diffRGB01, %thirdRGB : f32
            %head01 = arith.addf %gBase, %acRGB01 : f32
            %m01 = arith.mulf %head01, %finv128 : f32
            %br10 = arith.addf %uf10, %vf10 : f32
            %rgb10 = arith.addf %br10, %green10 : f32
            %diffRGB10 = arith.subf %rgb10, %rgbBase : f32
            %acRGB10 = arith.mulf %diffRGB10, %thirdRGB : f32
            %head10 = arith.addf %gBase, %acRGB10 : f32
            %m10 = arith.mulf %head10, %finv128 : f32
            %br11 = arith.addf %uf11, %vf11 : f32
            %rgb11 = arith.addf %br11, %green11 : f32
            %diffRGB11 = arith.subf %rgb11, %rgbBase : f32
            %acRGB11 = arith.mulf %diffRGB11, %thirdRGB : f32
            %head11 = arith.addf %gBase, %acRGB11 : f32
            %m11 = arith.mulf %head11, %finv128 : f32
            %x00 = arith.subf %m00, %f1 : f32
            %x01 = arith.subf %m01, %f1 : f32
            %x10 = arith.subf %m10, %f1 : f32
            %x11 = arith.subf %m11, %f1 : f32
            %xu  = arith.subf %mu,  %f1 : f32
            %xv  = arith.subf %mv,  %f1 : f32

            %qp  = arith.addi %s4y, %sx : index
            %qbo = arith.muli %qp, %c6 : index
            %o1  = arith.addi %qbo, %c1 : index
            %o2  = arith.addi %qbo, %c2 : index
            %o3  = arith.addi %qbo, %c3 : index
            %o4  = arith.addi %qbo, %c4 : index
            %o5  = arith.addi %qbo, %c5 : index
            memref.store %x00, %q0_all[%qbo] : memref<96xf32>
            memref.store %x01, %q0_all[%o1]  : memref<96xf32>
            memref.store %x10, %q0_all[%o2]  : memref<96xf32>
            memref.store %x11, %q0_all[%o3]  : memref<96xf32>
            memref.store %xu,  %q0_all[%o4]  : memref<96xf32>
            memref.store %xv,  %q0_all[%o5]  : memref<96xf32>

            %q1x = arith.divui %sx, %c2 : index
            %q1p0 = arith.muli %q1y, %c2 : index
            %q1p  = arith.addi %q1p0, %q1x : index
            %q1o  = arith.muli %q1p, %c6 : index
            scf.for %c = %c0 to %c6 step %c1 {
              %src = arith.addi %qbo, %c : index
              %iv  = memref.load %q0_all[%src] : memref<96xf32>
              %dst = arith.addi %q1o, %c : index
              %ov1 = memref.load %q1_all[%dst] : memref<24xf32>
              %s1  = arith.mulf %iv, %f025 : f32
              %nv1 = arith.addf %ov1, %s1 : f32
              memref.store %nv1, %q1_all[%dst] : memref<24xf32>
              %ov2 = memref.load %q2_in[%c] : memref<6xf32>
              %s2  = arith.mulf %iv, %f00625 : f32
              %nv2 = arith.addf %ov2, %s2 : f32
              memref.store %nv2, %q2_in[%c] : memref<6xf32>
            }
          }
        }

        // Forward Enc S2 (6 -> 24 -> 6) + A->V FiLM + STE(q2s)
        scf.for %o = %c0 to %c24 step %c1 {
          %bi = arith.addi %c496, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o6 = arith.muli %o, %c6 : index
          %wb = arith.addi %c352, %o6 : index
          %acc = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %q2_in[%c] : memref<6xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %acc, %s2_pre[%o] : memref<24xf32>
          memref.store %ao,  %s2_act[%o] : memref<24xf32>
        }
        scf.for %o = %c0 to %c6 step %c1 {
          %bi = arith.addi %c664, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o24 = arith.muli %o, %c24 : index
          %wb = arith.addi %c520, %o24 : index
          %z0 = scf.for %c = %c0 to %c24 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %s2_act[%c] : memref<24xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          memref.store %z0, %z2_raw[%o] : memref<6xf32>
          %g1 = memref.load %gam_val[%o] : memref<6xf32>
          %b1 = memref.load %bet_val[%o] : memref<6xf32>
          %zm = arith.mulf %z0, %g1 : f32
          %zt = arith.addf %zm, %b1 : f32
          %sc = arith.mulf %zt, %iq2 : f32
          %ng = arith.cmpf olt, %sc, %f0 : f32
          %rb = arith.select %ng, %fn05, %f05 : f32
          %rn = arith.addf %sc, %rb : f32
          %qi = arith.fptosi %rn : f32 to i32
          %qf = arith.sitofp %qi : i32 to f32
          %zh = arith.mulf %qf, %q2s : f32
          memref.store %zh, %z2_hat[%o] : memref<6xf32>
        }

        // Forward Enc S1 (4 mid tokens, 6 -> 16 -> 3) + STE(q1s)
        scf.for %q1p = %c0 to %c4 step %c1 {
          %qo = arith.muli %q1p, %c6 : index
          %ho = arith.muli %q1p, %c16 : index
          %zo = arith.muli %q1p, %c3 : index
          scf.for %o = %c0 to %c16 step %c1 {
            %bi = arith.addi %c256, %o : index
            %bv = memref.load %w[%bi] : memref<4096xf32>
            %o6 = arith.muli %o, %c6 : index
            %wb = arith.addi %c160, %o6 : index
            %acc = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bv) -> (f32) {
              %wi = arith.addi %wb, %c : index
              %qi = arith.addi %qo, %c : index
              %wv = memref.load %w[%wi] : memref<4096xf32>
              %v1 = memref.load %q1_all[%qi] : memref<24xf32>
              %v2 = memref.load %q2_in[%c]   : memref<6xf32>
              %iv = arith.subf %v1, %v2 : f32
              %pr = arith.mulf %wv, %iv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %ao = func.call @na_silu_r(%acc) : (f32) -> f32
            %hi = arith.addi %ho, %o : index
            memref.store %acc, %s1_pre[%hi] : memref<64xf32>
            memref.store %ao,  %s1_act[%hi] : memref<64xf32>
          }
          scf.for %o = %c0 to %c3 step %c1 {
            %bi = arith.addi %c320, %o : index
            %bv = memref.load %w[%bi] : memref<4096xf32>
            %o16 = arith.muli %o, %c16 : index
            %wb = arith.addi %c272, %o16 : index
            %zt = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
              %wi = arith.addi %wb, %c : index
              %hi = arith.addi %ho, %c : index
              %wv = memref.load %w[%wi] : memref<4096xf32>
              %iv = memref.load %s1_act[%hi] : memref<64xf32>
              %pr = arith.mulf %wv, %iv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %sc = arith.mulf %zt, %iq1 : f32
            %ng = arith.cmpf olt, %sc, %f0 : f32
            %rb = arith.select %ng, %fn05, %f05 : f32
            %rn = arith.addf %sc, %rb : f32
            %qi = arith.fptosi %rn : f32 to i32
            %qf = arith.sitofp %qi : i32 to f32
            %zh = arith.mulf %qf, %q1s : f32
            %zi = arith.addi %zo, %o : index
            memref.store %zh, %z1_hat[%zi] : memref<12xf32>
          }
        }

        // Matryoshka Progressive Scale Dropout:
        //   25% S2-only (m==0) -> forces S2 to carry full DC/color/structure!
        //   25% S2+S1   (m==1) -> forces S1 to carry mid-frequency detail!
        //   50% S2+S1+S0 (m>=2) -> forces S0 to carry ONLY sparse Nyquist edge residuals!
        %m_sum  = arith.addi %ly, %lx : index
        %m_mod  = arith.remui %m_sum, %c4 : index
        %keep1  = arith.cmpi ne, %m_mod, %c0 : index
        %keep0  = arith.cmpi uge, %m_mod, %c2 : index
        %m1_f   = arith.select %keep1, %f1, %f0 : f32
        %m0_f   = arith.select %keep0, %f1, %f0 : f32
        %f6_l   = arith.constant 2.0 : f32
        %f24_l  = arith.constant 4.0 : f32
        %lam_s1 = arith.mulf %lambda_r, %f6_l : f32
        %lam_s0 = arith.mulf %lambda_r, %f24_l : f32

        // Loop over all 16 fine quads: Forward Enc S0 + Dec Synthesis -> MSE + Backprop S0 & Dec!
        %cell_loss = scf.for %qp = %c0 to %c16 step %c1 iter_args(%cl = %f0) -> (f32) {
          %qbo = arith.muli %qp, %c6 : index
          %sy = arith.divui %qp, %c4 : index
          %sx = arith.remui %qp, %c4 : index
          %q1y = arith.divui %sy, %c2 : index
          %q1x = arith.divui %sx, %c2 : index
          %q1p0 = arith.muli %q1y, %c2 : index
          %q1p  = arith.addi %q1p0, %q1x : index
          %q1o  = arith.muli %q1p, %c6 : index
          %z1o  = arith.muli %q1p, %c3 : index

          // Forward Enc S0 (6 -> 16 -> 2) on zero-mean (q0 - q1_mean) + STE(q0s)
          scf.for %o = %c0 to %c16 step %c1 {
            %bi = arith.addi %c96, %o : index
            %bv = memref.load %w[%bi] : memref<4096xf32>
            %wb = arith.muli %o, %c6 : index
            %acc = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bv) -> (f32) {
              %wi = arith.addi %wb, %c : index
              %qi = arith.addi %qbo, %c : index
              %mi = arith.addi %q1o, %c : index
              %wv = memref.load %w[%wi] : memref<4096xf32>
              %v0 = memref.load %q0_all[%qi] : memref<96xf32>
              %v1 = memref.load %q1_all[%mi] : memref<24xf32>
              %iv = arith.subf %v0, %v1 : f32
              %pr = arith.mulf %wv, %iv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %ao = func.call @na_silu_r(%acc) : (f32) -> f32
            memref.store %acc, %s0_pre[%o] : memref<16xf32>
            memref.store %ao,  %s0_act[%o] : memref<16xf32>
          }

          // Assemble in11 = [z2_hat[6], z1_hat[q1p, 3], z0_hat[2]]
          scf.for %c = %c0 to %c6 step %c1 {
            %zv = memref.load %z2_hat[%c] : memref<6xf32>
            memref.store %zv, %in11[%c] : memref<11xf32>
          }
          scf.for %c = %c0 to %c3 step %c1 {
            %zi = arith.addi %z1o, %c : index
            %zv = memref.load %z1_hat[%zi] : memref<12xf32>
            %zm = arith.mulf %zv, %m1_f : f32
            %di = arith.addi %c6, %c : index
            memref.store %zm, %in11[%di] : memref<11xf32>
          }
          scf.for %o = %c0 to %c2 step %c1 {
            %bi = arith.addi %c144, %o : index
            %bv = memref.load %w[%bi] : memref<4096xf32>
            %o16 = arith.muli %o, %c16 : index
            %wb = arith.addi %c112, %o16 : index
            %zt = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
              %wi = arith.addi %wb, %c : index
              %wv = memref.load %w[%wi] : memref<4096xf32>
              %iv = memref.load %s0_act[%c] : memref<16xf32>
              %pr = arith.mulf %wv, %iv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %sc = arith.mulf %zt, %iq0 : f32
            %ng = arith.cmpf olt, %sc, %f0 : f32
            %rb = arith.select %ng, %fn05, %f05 : f32
            %rn = arith.addf %sc, %rb : f32
            %qi = arith.fptosi %rn : f32 to i32
            %qf = arith.sitofp %qi : i32 to f32
            %zh0 = arith.mulf %qf, %q0s : f32
            %zh  = arith.mulf %zh0, %m0_f : f32
            %di = arith.addi %c9, %o : index
            memref.store %zh, %in11[%di] : memref<11xf32>
          }

          // Forward Dec Synthesis (11 -> 24 -> 6 + linear skip)
          scf.for %o = %c0 to %c24 step %c1 {
            %bi = arith.addi %c968, %o : index
            %bv = memref.load %w[%bi] : memref<4096xf32>
            %o11 = arith.muli %o, %c11 : index
            %wb = arith.addi %c704, %o11 : index
            %acc = scf.for %c = %c0 to %c11 step %c1 iter_args(%s = %bv) -> (f32) {
              %wi = arith.addi %wb, %c : index
              %wv = memref.load %w[%wi] : memref<4096xf32>
              %iv = memref.load %in11[%c] : memref<11xf32>
              %pr = arith.mulf %wv, %iv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %ao = func.call @na_silu_r(%acc) : (f32) -> f32
            memref.store %acc, %d_pre[%o] : memref<24xf32>
            memref.store %ao,  %d_act[%o] : memref<24xf32>
          }

          scf.for %c = %c0 to %c11 step %c1 { memref.store %f0, %g_in11[%c] : memref<11xf32> }
          scf.for %c = %c0 to %c24 step %c1 { memref.store %f0, %g_d24[%c]  : memref<24xf32> }

          // Dec Output (24->6 + Ws[6x11] skip + tanh_r) with weighted feature loss
          %q_mse = scf.for %o = %c0 to %c6 step %c1 iter_args(%am = %f0) -> (f32) {
            %bi = arith.addi %c1136, %o : index
            %bv = memref.load %w[%bi] : memref<4096xf32>
            %o24 = arith.muli %o, %c24 : index
            %wb = arith.addi %c992, %o24 : index
            %acc0 = scf.for %c = %c0 to %c24 step %c1 iter_args(%s = %bv) -> (f32) {
              %wi = arith.addi %wb, %c : index
              %wv = memref.load %w[%wi] : memref<4096xf32>
              %iv = memref.load %d_act[%c] : memref<24xf32>
              %pr = arith.mulf %wv, %iv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %o11 = arith.muli %o, %c11 : index
            %wsb = arith.addi %c1142, %o11 : index
            %acc = scf.for %c = %c0 to %c11 step %c1 iter_args(%s = %acc0) -> (f32) {
              %wi = arith.addi %wsb, %c : index
              %wv = memref.load %w[%wi] : memref<4096xf32>
              %iv = memref.load %in11[%c] : memref<11xf32>
              %pr = arith.mulf %wv, %iv : f32
              %ns = arith.addf %s, %pr : f32
              scf.yield %ns : f32
            }
            %yp  = func.call @na_tanh_r(%acc) : (f32) -> f32
            %ti  = arith.addi %qbo, %o : index
            %yt  = memref.load %q0_all[%ti] : memref<96xf32>
            %err = arith.subf %yp, %yt : f32
            %e2  = arith.mulf %err, %err : f32
            %td  = func.call @na_tanh_deriv(%acc) : (f32) -> f32
            memref.store %err, %err6[%o] : memref<6xf32>
            memref.store %td,  %td6[%o]  : memref<6xf32>
            %nm = arith.addf %am, %e2 : f32
            scf.yield %nm : f32
          }
          // Feature MSE gradient. Weight spatial features by 1.8 and color bases by 1.
          %e0 = memref.load %err6[%c0] : memref<6xf32>
          %e1 = memref.load %err6[%c1] : memref<6xf32>
          %e2 = memref.load %err6[%c2] : memref<6xf32>
          %e3 = memref.load %err6[%c3] : memref<6xf32>
          %e4 = memref.load %err6[%c4] : memref<6xf32>
          %e5 = memref.load %err6[%c5] : memref<6xf32>
          %f18_v = arith.constant 1.8 : f32
          %gp0 = arith.mulf %f18_v, %e0 : f32
          %gp1 = arith.mulf %f18_v, %e1 : f32
          %gp2 = arith.mulf %f18_v, %e2 : f32
          %gp3 = arith.mulf %f18_v, %e3 : f32
          memref.store %gp0, %gout6[%c0] : memref<6xf32>
          memref.store %gp1, %gout6[%c1] : memref<6xf32>
          memref.store %gp2, %gout6[%c2] : memref<6xf32>
          memref.store %gp3, %gout6[%c3] : memref<6xf32>
          memref.store %e4,  %gout6[%c4] : memref<6xf32>
          memref.store %e5,  %gout6[%c5] : memref<6xf32>

          scf.for %o = %c0 to %c6 step %c1 {
            %bi  = arith.addi %c1136, %o : index
            %o24 = arith.muli %o, %c24 : index
            %wb  = arith.addi %c992, %o24 : index
            %o11 = arith.muli %o, %c11 : index
            %wsb = arith.addi %c1142, %o11 : index
            %gpo = memref.load %gout6[%o] : memref<6xf32>
            %td  = memref.load %td6[%o]   : memref<6xf32>
            %dl  = arith.mulf %gpo, %td : f32

            %gb0 = memref.load %grad[%bi] : memref<4096xf32>
            %gb1 = arith.addf %gb0, %dl : f32
            memref.store %gb1, %grad[%bi] : memref<4096xf32>

            scf.for %c = %c0 to %c24 step %c1 {
              %wi = arith.addi %wb, %c : index
              %iv = memref.load %d_act[%c] : memref<24xf32>
              %gw0 = memref.load %grad[%wi] : memref<4096xf32>
              %dg  = arith.mulf %dl, %iv : f32
              %gw1 = arith.addf %gw0, %dg : f32
              memref.store %gw1, %grad[%wi] : memref<4096xf32>
              %wv  = memref.load %w[%wi] : memref<4096xf32>
              %gi0 = memref.load %g_d24[%c] : memref<24xf32>
              %dgi = arith.mulf %dl, %wv : f32
              %gi1 = arith.addf %gi0, %dgi : f32
              memref.store %gi1, %g_d24[%c] : memref<24xf32>
            }
            scf.for %c = %c0 to %c11 step %c1 {
              %wi = arith.addi %wsb, %c : index
              %iv = memref.load %in11[%c] : memref<11xf32>
              %gw0 = memref.load %grad[%wi] : memref<4096xf32>
              %dg  = arith.mulf %dl, %iv : f32
              %gw1 = arith.addf %gw0, %dg : f32
              memref.store %gw1, %grad[%wi] : memref<4096xf32>
              %wv  = memref.load %w[%wi] : memref<4096xf32>
              %gi0 = memref.load %g_in11[%c] : memref<11xf32>
              %dgi = arith.mulf %dl, %wv : f32
              %gi1 = arith.addf %gi0, %dgi : f32
              memref.store %gi1, %g_in11[%c] : memref<11xf32>
            }
          }

          // Backward Dec L1 (11 -> 24)
          scf.for %o = %c0 to %c24 step %c1 {
            %go = memref.load %g_d24[%o] : memref<24xf32>
            %pr = memref.load %d_pre[%o] : memref<24xf32>
            %dv = func.call @na_silu_deriv(%pr) : (f32) -> f32
            %dl = arith.mulf %go, %dv : f32
            %bi = arith.addi %c968, %o : index
            %gb0 = memref.load %grad[%bi] : memref<4096xf32>
            %gb1 = arith.addf %gb0, %dl : f32
            memref.store %gb1, %grad[%bi] : memref<4096xf32>
            %o11 = arith.muli %o, %c11 : index
            %wb = arith.addi %c704, %o11 : index
            scf.for %c = %c0 to %c11 step %c1 {
              %wi = arith.addi %wb, %c : index
              %iv = memref.load %in11[%c] : memref<11xf32>
              %gw0 = memref.load %grad[%wi] : memref<4096xf32>
              %dg  = arith.mulf %dl, %iv : f32
              %gw1 = arith.addf %gw0, %dg : f32
              memref.store %gw1, %grad[%wi] : memref<4096xf32>
              %wv  = memref.load %w[%wi] : memref<4096xf32>
              %gi0 = memref.load %g_in11[%c] : memref<11xf32>
              %dgi = arith.mulf %dl, %wv : f32
              %gi1 = arith.addf %gi0, %dgi : f32
              memref.store %gi1, %g_in11[%c] : memref<11xf32>
            }
          }

          // Accumulate gradients into g_z2[0..5] and g_z1[q1p, 0..2]
          scf.for %c = %c0 to %c6 step %c1 {
            %gv = memref.load %g_in11[%c] : memref<11xf32>
            %o0 = memref.load %g_z2[%c] : memref<6xf32>
            %n0 = arith.addf %o0, %gv : f32
            memref.store %n0, %g_z2[%c] : memref<6xf32>
          }
          scf.for %c = %c0 to %c3 step %c1 {
            %di = arith.addi %c6, %c : index
            %gv0 = memref.load %g_in11[%di] : memref<11xf32>
            %gv  = arith.mulf %gv0, %m1_f : f32
            %zi = arith.addi %z1o, %c : index
            %o0 = memref.load %g_z1[%zi] : memref<12xf32>
            %n0 = arith.addf %o0, %gv : f32
            memref.store %n0, %g_z1[%zi] : memref<12xf32>
          }

          // Backward Enc S0 (6 -> 16 -> 2) with STE + area-weighted L1 rate penalty (24x)
          scf.for %c = %c0 to %c16 step %c1 { memref.store %f0, %g_s0_16[%c] : memref<16xf32> }
          scf.for %o = %c0 to %c2 step %c1 {
            %di = arith.addi %c9, %o : index
            %go0 = memref.load %g_in11[%di] : memref<11xf32>
            %go  = arith.mulf %go0, %m0_f : f32
            %zh = memref.load %in11[%di] : memref<11xf32>
            %zn = arith.cmpf olt, %zh, %f0 : f32
            %zs = arith.select %zn, %fn1, %f1 : f32
            %rp0 = arith.mulf %lam_s0, %zs : f32
            %rp  = arith.mulf %rp0, %m0_f : f32
            %dl = arith.addf %go, %rp : f32
            %bi = arith.addi %c144, %o : index
            %gb0 = memref.load %grad[%bi] : memref<4096xf32>
            %gb1 = arith.addf %gb0, %dl : f32
            memref.store %gb1, %grad[%bi] : memref<4096xf32>
            %o16 = arith.muli %o, %c16 : index
            %wb = arith.addi %c112, %o16 : index
            scf.for %c = %c0 to %c16 step %c1 {
              %wi = arith.addi %wb, %c : index
              %iv = memref.load %s0_act[%c] : memref<16xf32>
              %gw0 = memref.load %grad[%wi] : memref<4096xf32>
              %dg  = arith.mulf %dl, %iv : f32
              %gw1 = arith.addf %gw0, %dg : f32
              memref.store %gw1, %grad[%wi] : memref<4096xf32>
              %wv  = memref.load %w[%wi] : memref<4096xf32>
              %gi0 = memref.load %g_s0_16[%c] : memref<16xf32>
              %dgi = arith.mulf %dl, %wv : f32
              %gi1 = arith.addf %gi0, %dgi : f32
              memref.store %gi1, %g_s0_16[%c] : memref<16xf32>
            }
          }
          scf.for %o = %c0 to %c16 step %c1 {
            %go = memref.load %g_s0_16[%o] : memref<16xf32>
            %pr = memref.load %s0_pre[%o] : memref<16xf32>
            %dv = func.call @na_silu_deriv(%pr) : (f32) -> f32
            %dl = arith.mulf %go, %dv : f32
            %bi = arith.addi %c96, %o : index
            %gb0 = memref.load %grad[%bi] : memref<4096xf32>
            %gb1 = arith.addf %gb0, %dl : f32
            memref.store %gb1, %grad[%bi] : memref<4096xf32>
            %wb = arith.muli %o, %c6 : index
            scf.for %c = %c0 to %c6 step %c1 {
              %wi = arith.addi %wb, %c : index
              %qi = arith.addi %qbo, %c : index
              %mi = arith.addi %q1o, %c : index
              %v0 = memref.load %q0_all[%qi] : memref<96xf32>
              %v1 = memref.load %q1_all[%mi] : memref<24xf32>
              %iv = arith.subf %v0, %v1 : f32
              %gw0 = memref.load %grad[%wi] : memref<4096xf32>
              %dg  = arith.mulf %dl, %iv : f32
              %gw1 = arith.addf %gw0, %dg : f32
              memref.store %gw1, %grad[%wi] : memref<4096xf32>
            }
          }

          %ncl = arith.addf %cl, %q_mse : f32
          scf.yield %ncl : f32
        }

        // Backward Enc S1 (4 mid tokens, 6 -> 16 -> 3)
        scf.for %q1p = %c0 to %c4 step %c1 {
          %qo = arith.muli %q1p, %c6 : index
          %ho = arith.muli %q1p, %c16 : index
          %zo = arith.muli %q1p, %c3 : index
          scf.for %c = %c0 to %c16 step %c1 { memref.store %f0, %g_s1_16[%c] : memref<16xf32> }
          scf.for %o = %c0 to %c3 step %c1 {
            %zi = arith.addi %zo, %o : index
            %go = memref.load %g_z1[%zi] : memref<12xf32>
            %zh = memref.load %z1_hat[%zi] : memref<12xf32>
            %zn = arith.cmpf olt, %zh, %f0 : f32
            %zs = arith.select %zn, %fn1, %f1 : f32
            %rp0 = arith.mulf %lam_s1, %zs : f32
            %rp  = arith.mulf %rp0, %m1_f : f32
            %dl = arith.addf %go, %rp : f32
            %bi = arith.addi %c320, %o : index
            %gb0 = memref.load %grad[%bi] : memref<4096xf32>
            %gb1 = arith.addf %gb0, %dl : f32
            memref.store %gb1, %grad[%bi] : memref<4096xf32>
            %o16 = arith.muli %o, %c16 : index
            %wb = arith.addi %c272, %o16 : index
            scf.for %c = %c0 to %c16 step %c1 {
              %wi = arith.addi %wb, %c : index
              %hi = arith.addi %ho, %c : index
              %iv = memref.load %s1_act[%hi] : memref<64xf32>
              %gw0 = memref.load %grad[%wi] : memref<4096xf32>
              %dg  = arith.mulf %dl, %iv : f32
              %gw1 = arith.addf %gw0, %dg : f32
              memref.store %gw1, %grad[%wi] : memref<4096xf32>
              %wv  = memref.load %w[%wi] : memref<4096xf32>
              %gi0 = memref.load %g_s1_16[%c] : memref<16xf32>
              %dgi = arith.mulf %dl, %wv : f32
              %gi1 = arith.addf %gi0, %dgi : f32
              memref.store %gi1, %g_s1_16[%c] : memref<16xf32>
            }
          }
          scf.for %o = %c0 to %c16 step %c1 {
            %go = memref.load %g_s1_16[%o] : memref<16xf32>
            %hi = arith.addi %ho, %o : index
            %pr = memref.load %s1_pre[%hi] : memref<64xf32>
            %dv = func.call @na_silu_deriv(%pr) : (f32) -> f32
            %dl = arith.mulf %go, %dv : f32
            %bi = arith.addi %c256, %o : index
            %gb0 = memref.load %grad[%bi] : memref<4096xf32>
            %gb1 = arith.addf %gb0, %dl : f32
            memref.store %gb1, %grad[%bi] : memref<4096xf32>
            %o6 = arith.muli %o, %c6 : index
            %wb = arith.addi %c160, %o6 : index
            scf.for %c = %c0 to %c6 step %c1 {
              %wi = arith.addi %wb, %c : index
              %qi = arith.addi %qo, %c : index
              %v1 = memref.load %q1_all[%qi] : memref<24xf32>
              %v2 = memref.load %q2_in[%c]   : memref<6xf32>
              %iv = arith.subf %v1, %v2 : f32
              %gw0 = memref.load %grad[%wi] : memref<4096xf32>
              %dg  = arith.mulf %dl, %iv : f32
              %gw1 = arith.addf %gw0, %dg : f32
              memref.store %gw1, %grad[%wi] : memref<4096xf32>
            }
          }
        }

        // Backward A->V Cross-Modal FiLM (2496..2555) + Enc S2 (6 -> 24 -> 6)
        scf.for %c = %c0 to %c24 step %c1 { memref.store %f0, %g_s2_24[%c] : memref<24xf32> }
        scf.for %o = %c0 to %c6 step %c1 {
          %go0 = memref.load %g_z2[%o] : memref<6xf32>
          %zh  = memref.load %z2_hat[%o] : memref<6xf32>
          %zn  = arith.cmpf olt, %zh, %f0 : f32
          %zs  = arith.select %zn, %fn1, %f1 : f32
          %rp  = arith.mulf %lambda_r, %zs : f32
          %gzt = arith.addf %go0, %rp : f32

          // FiLM gradients: zt = z0 * (1 + tanh(gv)) + tanh(bv)
          %z0  = memref.load %z2_raw[%o] : memref<6xf32>
          %gp  = memref.load %gam_pre[%o] : memref<6xf32>
          %bp  = memref.load %bet_pre[%o] : memref<6xf32>
          %g1  = memref.load %gam_val[%o] : memref<6xf32>
          %tdg = func.call @na_tanh_deriv(%gp) : (f32) -> f32
          %tdb = func.call @na_tanh_deriv(%bp) : (f32) -> f32
          %dg_0 = arith.mulf %gzt, %z0 : f32
          %dg_v = arith.mulf %dg_0, %tdg : f32
          %db_v = arith.mulf %gzt, %tdb : f32

          %bgi = arith.addi %c2520, %o : index
          %bbi = arith.addi %c2550, %o : index
          %gbg0 = memref.load %grad[%bgi] : memref<4096xf32>
          %gbg1 = arith.addf %gbg0, %dg_v : f32
          memref.store %gbg1, %grad[%bgi] : memref<4096xf32>
          %gbb0 = memref.load %grad[%bbi] : memref<4096xf32>
          %gbb1 = arith.addf %gbb0, %db_v : f32
          memref.store %gbb1, %grad[%bbi] : memref<4096xf32>
          %o4 = arith.muli %o, %c4 : index
          %wgb = arith.addi %c2496, %o4 : index
          %wbb = arith.addi %c2526, %o4 : index
          scf.for %c = %c0 to %c4 step %c1 {
            %ga = memref.load %g_a[%c] : memref<8xf32>
            %gi = arith.addi %wgb, %c : index
            %bi = arith.addi %wbb, %c : index
            %gg0 = memref.load %grad[%gi] : memref<4096xf32>
            %dgg = arith.mulf %dg_v, %ga : f32
            %gg1 = arith.addf %gg0, %dgg : f32
            memref.store %gg1, %grad[%gi] : memref<4096xf32>
            %gb0 = memref.load %grad[%bi] : memref<4096xf32>
            %dgb = arith.mulf %db_v, %ga : f32
            %gb1 = arith.addf %gb0, %dgb : f32
            memref.store %gb1, %grad[%bi] : memref<4096xf32>
          }

          // Pass gradient into Enc S2 L2: dl = gzt * g1
          %local = arith.mulf %gzt, %g1 : f32
          %cross = memref.load %upstream[%o] : memref<8xf32>
          %dl = arith.addf %local, %cross : f32
          %bi2 = arith.addi %c664, %o : index
          %gb20 = memref.load %grad[%bi2] : memref<4096xf32>
          %gb21 = arith.addf %gb20, %dl : f32
          memref.store %gb21, %grad[%bi2] : memref<4096xf32>
          %o24 = arith.muli %o, %c24 : index
          %wb2 = arith.addi %c520, %o24 : index
          scf.for %c = %c0 to %c24 step %c1 {
            %wi = arith.addi %wb2, %c : index
            %iv = memref.load %s2_act[%c] : memref<24xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_s2_24[%c] : memref<24xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_s2_24[%c] : memref<24xf32>
          }
        }
        scf.for %o = %c0 to %c24 step %c1 {
          %go = memref.load %g_s2_24[%o] : memref<24xf32>
          %pr = memref.load %s2_pre[%o] : memref<24xf32>
          %dv = func.call @na_silu_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c496, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o6 = arith.muli %o, %c6 : index
          %wb = arith.addi %c352, %o6 : index
          scf.for %c = %c0 to %c6 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %q2_in[%c] : memref<6xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
          }
        }

        %c96_f = arith.constant 96.0 : f32
        %nl = arith.addf %bl, %cell_loss : f32
        %nc = arith.addf %bc, %c96_f : f32
        scf.yield %nl, %nc : f32, f32
      }
      scf.yield %yl, %yc : f32, f32
    }

    %cs = arith.maximumf %tot_cnt, %f1 : f32
    %inv_c = arith.divf %f1, %cs : f32
    scf.for %i = %c0 to %c4096 step %c1 {
      %g = memref.load %grad[%i] : memref<4096xf32>
      %gn = arith.mulf %g, %inv_c : f32
      memref.store %gn, %grad[%i] : memref<4096xf32>
    }
    %mean_l = arith.mulf %tot_loss, %inv_c : f32
    return %mean_l : f32
  }

  // ---------------------------------------------------------------------------
  // 3. End-to-End 2-Scale Audio + V->A FiLM Analytical Backpropagation + STE
  //    Trains ALL of: Audio Enc S0, Enc S2, V->A FiLM, and Audio Dec + Skip!
  // ---------------------------------------------------------------------------
  func.func @aaa10_train_step_audio(
      %pcm_in: memref<1073741824xi16>,
      %g_v: memref<8xf32>,
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %n_frames: i64, %ch: i64,
      %qs2: f32, %qs0: f32, %lambda_r: f32, %upstream: memref<8xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c8 = arith.constant 8 : index
    %c12 = arith.constant 12 : index
    %c16 = arith.constant 16 : index
    %c1728 = arith.constant 1728 : index
    %c1792 = arith.constant 1792 : index
    %c1808 = arith.constant 1808 : index
    %c1872 = arith.constant 1872 : index
    %c1920 = arith.constant 1920 : index
    %c1968 = arith.constant 1968 : index
    %c1980 = arith.constant 1980 : index
    %c2004 = arith.constant 2004 : index
    %c2048 = arith.constant 2048 : index
    %c2144 = arith.constant 2144 : index
    %c2160 = arith.constant 2160 : index
    %c2224 = arith.constant 2224 : index
    %c2228 = arith.constant 2228 : index
    %c2560 = arith.constant 2560 : index
    %c2584 = arith.constant 2584 : index
    %c2588 = arith.constant 2588 : index
    %c2612 = arith.constant 2612 : index
    %c4096 = arith.constant 4096 : index

    %f0 = arith.constant 0.0 : f32
    %f025 = arith.constant 0.25 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %fn1 = arith.constant -1.0 : f32
    %finv32k = arith.constant 3.0517578125e-05 : f32
    %fmins = arith.constant 1.0e-04 : f32

    %q2s = arith.maximumf %qs2, %fmins : f32
    %q0s = arith.maximumf %qs0, %fmins : f32
    %iq2 = arith.divf %f1, %q2s : f32
    %iq0 = arith.divf %f1, %q0s : f32

    %nf = arith.index_cast %n_frames : i64 to index
    %chi = arith.index_cast %ch : i64 to index
    %is_st = arith.cmpi uge, %chi, %c2 : index
    // Repeat the final valid sample via the bounds clamps below.
    %nf_plus = arith.addi %nf, %c8 : index
    %nf_round = arith.subi %nf_plus, %c1 : index
    %n_tok = arith.divui %nf_round, %c8 : index
    %nfm1 = arith.subi %nf, %c1 : index

    %gam_pre = memref.alloca() : memref<4xf32>
    %bet_pre = memref.alloca() : memref<4xf32>
    %gam_val = memref.alloca() : memref<4xf32>
    %bet_val = memref.alloca() : memref<4xf32>
    %p_all   = memref.alloca() : memref<16xf32> // 4 pairs x 4
    %c4a     = memref.alloca() : memref<4xf32>
    %s2_pre  = memref.alloca() : memref<16xf32>
    %s2_act  = memref.alloca() : memref<16xf32>
    %z2_raw  = memref.alloca() : memref<4xf32>
    %z2_hat  = memref.alloca() : memref<4xf32>
    %s0_pre  = memref.alloca() : memref<12xf32>
    %s0_act  = memref.alloca() : memref<12xf32>
    %in6     = memref.alloca() : memref<6xf32>
    %d_pre   = memref.alloca() : memref<16xf32>
    %d_act   = memref.alloca() : memref<16xf32>
    %g_in6   = memref.alloca() : memref<6xf32>
    %g_d16   = memref.alloca() : memref<16xf32>
    %g_z2    = memref.alloca() : memref<4xf32>
    %g_s0_12 = memref.alloca() : memref<12xf32>
    %g_s2_16 = memref.alloca() : memref<16xf32>

    scf.for %i = %c0 to %c4096 step %c1 { memref.store %f0, %grad[%i] : memref<4096xf32> }

    // V->A FiLM (6 -> 4)
    scf.for %o = %c0 to %c4 step %c1 {
      %o6 = arith.muli %o, %c6 : index
      %wgb = arith.addi %c2560, %o6 : index
      %wbb = arith.addi %c2588, %o6 : index
      %bgi = arith.addi %c2584, %o : index
      %bbi = arith.addi %c2612, %o : index
      %bg0 = memref.load %w[%bgi] : memref<4096xf32>
      %bb0 = memref.load %w[%bbi] : memref<4096xf32>
      %gv, %bv = scf.for %c = %c0 to %c6 step %c1 iter_args(%sg = %bg0, %sb = %bb0) -> (f32, f32) {
        %gi = arith.addi %wgb, %c : index
        %bi = arith.addi %wbb, %c : index
        %wg = memref.load %w[%gi] : memref<4096xf32>
        %wb = memref.load %w[%bi] : memref<4096xf32>
        %v0 = memref.load %g_v[%c] : memref<8xf32>
        %pg = arith.mulf %wg, %v0 : f32
        %pb = arith.mulf %wb, %v0 : f32
        %ng = arith.addf %sg, %pg : f32
        %nb = arith.addf %sb, %pb : f32
        scf.yield %ng, %nb : f32, f32
      }
      %gt = func.call @na_tanh_r(%gv) : (f32) -> f32
      %bt = func.call @na_tanh_r(%bv) : (f32) -> f32
      %g1 = arith.addf %f1, %gt : f32
      memref.store %gv, %gam_pre[%o] : memref<4xf32>
      memref.store %bv, %bet_pre[%o] : memref<4xf32>
      memref.store %g1, %gam_val[%o] : memref<4xf32>
      memref.store %bt, %bet_val[%o] : memref<4xf32>
    }

    %tot_loss, %tot_cnt = scf.for %t = %c0 to %n_tok step %c1
        iter_args(%al = %f0, %ac = %f0) -> (f32, f32) {
      %t8 = arith.muli %t, %c8 : index
      scf.for %c = %c0 to %c4 step %c1 {
        memref.store %f0, %c4a[%c]  : memref<4xf32>
        memref.store %f0, %g_z2[%c] : memref<4xf32>
      }

      // Load 4 fine pairs + compute S2 average
      scf.for %k = %c0 to %c4 step %c1 {
        %k2 = arith.muli %k, %c2 : index
        %i0_r = arith.addi %t8, %k2 : index
        %i1_r = arith.addi %i0_r, %c1 : index
        %i0 = arith.minui %i0_r, %nfm1 : index
        %i1 = arith.minui %i1_r, %nfm1 : index
        %idx0 = arith.muli %i0, %chi : index
        %idx1 = arith.muli %i1, %chi : index
        %l0s = memref.load %pcm_in[%idx0] : memref<1073741824xi16>
        %l1s = memref.load %pcm_in[%idx1] : memref<1073741824xi16>
        %r0s = scf.if %is_st -> (i16) {
          %ri = arith.addi %idx0, %c1 : index
          %rv = memref.load %pcm_in[%ri] : memref<1073741824xi16>
          scf.yield %rv : i16
        } else { scf.yield %l0s : i16 }
        %r1s = scf.if %is_st -> (i16) {
          %ri = arith.addi %idx1, %c1 : index
          %rv = memref.load %pcm_in[%ri] : memref<1073741824xi16>
          scf.yield %rv : i16
        } else { scf.yield %l1s : i16 }
        %l0i = arith.extsi %l0s : i16 to i32
        %l1i = arith.extsi %l1s : i16 to i32
        %r0i = arith.extsi %r0s : i16 to i32
        %r1i = arith.extsi %r1s : i16 to i32
        %l0f = arith.sitofp %l0i : i32 to f32
        %l1f = arith.sitofp %l1i : i32 to f32
        %r0f = arith.sitofp %r0i : i32 to f32
        %r1f = arith.sitofp %r1i : i32 to f32
        %v0  = arith.mulf %l0f, %finv32k : f32
        %v1  = arith.mulf %l1f, %finv32k : f32
        %v2  = arith.mulf %r0f, %finv32k : f32
        %v3  = arith.mulf %r1f, %finv32k : f32
        %ko  = arith.muli %k, %c4 : index
        %ko1 = arith.addi %ko, %c1 : index
        %ko2 = arith.addi %ko, %c2 : index
        %ko3 = arith.addi %ko, %c3 : index
        memref.store %v0, %p_all[%ko]  : memref<16xf32>
        memref.store %v1, %p_all[%ko1] : memref<16xf32>
        memref.store %v2, %p_all[%ko2] : memref<16xf32>
        memref.store %v3, %p_all[%ko3] : memref<16xf32>
        scf.for %c = %c0 to %c4 step %c1 {
          %si = arith.addi %ko, %c : index
          %iv = memref.load %p_all[%si] : memref<16xf32>
          %ov = memref.load %c4a[%c] : memref<4xf32>
          %sv = arith.mulf %iv, %f025 : f32
          %nv = arith.addf %ov, %sv : f32
          memref.store %nv, %c4a[%c] : memref<4xf32>
        }
      }

      // Forward Audio Enc S2 (4 -> 16 -> 4) + V->A FiLM + STE(q2s)
      scf.for %o = %c0 to %c16 step %c1 {
        %bi = arith.addi %c1792, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o4 = arith.muli %o, %c4 : index
        %wb = arith.addi %c1728, %o4 : index
        %acc = scf.for %c = %c0 to %c4 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %c4a[%c] : memref<4xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ao = func.call @na_silu_r(%acc) : (f32) -> f32
        memref.store %acc, %s2_pre[%o] : memref<16xf32>
        memref.store %ao,  %s2_act[%o] : memref<16xf32>
      }
      scf.for %o = %c0 to %c4 step %c1 {
        %bi = arith.addi %c1872, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c1808, %o16 : index
        %z0 = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %s2_act[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        memref.store %z0, %z2_raw[%o] : memref<4xf32>
        %g1 = memref.load %gam_val[%o] : memref<4xf32>
        %b1 = memref.load %bet_val[%o] : memref<4xf32>
        %zm = arith.mulf %z0, %g1 : f32
        %zt = arith.addf %zm, %b1 : f32
        %sc = arith.mulf %zt, %iq2 : f32
        %ng = arith.cmpf olt, %sc, %f0 : f32
        %rb = arith.select %ng, %fn05, %f05 : f32
        %rn = arith.addf %sc, %rb : f32
        %qi = arith.fptosi %rn : f32 to i32
        %qf = arith.sitofp %qi : i32 to f32
        %zh = arith.mulf %qf, %q2s : f32
        memref.store %zh, %z2_hat[%o] : memref<4xf32>
      }

      // 4 fine pairs: Enc S0 + Dec Synthesis + Backprop
      %tok_mse = scf.for %k = %c0 to %c4 step %c1 iter_args(%tm = %f0) -> (f32) {
        %ko = arith.muli %k, %c4 : index
        scf.for %o = %c0 to %c12 step %c1 {
          %bi = arith.addi %c1968, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o4 = arith.muli %o, %c4 : index
          %wb = arith.addi %c1920, %o4 : index
          %acc = scf.for %c = %c0 to %c4 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %si = arith.addi %ko, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %p_all[%si] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %acc, %s0_pre[%o] : memref<12xf32>
          memref.store %ao,  %s0_act[%o] : memref<12xf32>
        }
        scf.for %c = %c0 to %c4 step %c1 {
          %zv = memref.load %z2_hat[%c] : memref<4xf32>
          memref.store %zv, %in6[%c] : memref<6xf32>
        }
        scf.for %o = %c0 to %c2 step %c1 {
          %bi = arith.addi %c2004, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o12 = arith.muli %o, %c12 : index
          %wb = arith.addi %c1980, %o12 : index
          %zt = scf.for %c = %c0 to %c12 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %s0_act[%c] : memref<12xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %sc = arith.mulf %zt, %iq0 : f32
          %ng = arith.cmpf olt, %sc, %f0 : f32
          %rb = arith.select %ng, %fn05, %f05 : f32
          %rn = arith.addf %sc, %rb : f32
          %qi = arith.fptosi %rn : f32 to i32
          %qf = arith.sitofp %qi : i32 to f32
          %zh = arith.mulf %qf, %q0s : f32
          %di = arith.addi %c4, %o : index
          memref.store %zh, %in6[%di] : memref<6xf32>
        }

        // Forward Audio Dec (6 -> 16 -> 4 + skip)
        scf.for %o = %c0 to %c16 step %c1 {
          %bi = arith.addi %c2144, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o6 = arith.muli %o, %c6 : index
          %wb = arith.addi %c2048, %o6 : index
          %acc = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %in6[%c] : memref<6xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %acc, %d_pre[%o] : memref<16xf32>
          memref.store %ao,  %d_act[%o] : memref<16xf32>
        }
        scf.for %c = %c0 to %c6  step %c1 { memref.store %f0, %g_in6[%c] : memref<6xf32> }
        scf.for %c = %c0 to %c16 step %c1 { memref.store %f0, %g_d16[%c] : memref<16xf32> }

        %pmse = scf.for %o = %c0 to %c4 step %c1 iter_args(%am = %f0) -> (f32) {
          %bi = arith.addi %c2224, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c2160, %o16 : index
          %acc0 = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %d_act[%c] : memref<16xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %o6 = arith.muli %o, %c6 : index
          %wsb = arith.addi %c2228, %o6 : index
          %acc = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %acc0) -> (f32) {
            %wi = arith.addi %wsb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %in6[%c] : memref<6xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ap  = func.call @na_tanh_r(%acc) : (f32) -> f32
          %ti  = arith.addi %ko, %o : index
          %at  = memref.load %p_all[%ti] : memref<16xf32>
          %err = arith.subf %ap, %at : f32
          %e2  = arith.mulf %err, %err : f32
          %td  = func.call @na_tanh_deriv(%acc) : (f32) -> f32
          %dl  = arith.mulf %err, %td : f32

          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          scf.for %c = %c0 to %c16 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %d_act[%c] : memref<16xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_d16[%c] : memref<16xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_d16[%c] : memref<16xf32>
          }
          scf.for %c = %c0 to %c6 step %c1 {
            %wi = arith.addi %wsb, %c : index
            %iv = memref.load %in6[%c] : memref<6xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_in6[%c] : memref<6xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_in6[%c] : memref<6xf32>
          }
          %nm = arith.addf %am, %e2 : f32
          scf.yield %nm : f32
        }

        // Backward Audio Dec L1 (6 -> 16)
        scf.for %o = %c0 to %c16 step %c1 {
          %go = memref.load %g_d16[%o] : memref<16xf32>
          %pr = memref.load %d_pre[%o] : memref<16xf32>
          %dv = func.call @na_silu_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c2144, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o6 = arith.muli %o, %c6 : index
          %wb = arith.addi %c2048, %o6 : index
          scf.for %c = %c0 to %c6 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %in6[%c] : memref<6xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_in6[%c] : memref<6xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_in6[%c] : memref<6xf32>
          }
        }
        scf.for %c = %c0 to %c4 step %c1 {
          %gv = memref.load %g_in6[%c] : memref<6xf32>
          %o0 = memref.load %g_z2[%c] : memref<4xf32>
          %n0 = arith.addf %o0, %gv : f32
          memref.store %n0, %g_z2[%c] : memref<4xf32>
        }

        // Backward Audio Enc S0 (4 -> 12 -> 2)
        scf.for %c = %c0 to %c12 step %c1 { memref.store %f0, %g_s0_12[%c] : memref<12xf32> }
        scf.for %o = %c0 to %c2 step %c1 {
          %di = arith.addi %c4, %o : index
          %go = memref.load %g_in6[%di] : memref<6xf32>
          %zh = memref.load %in6[%di] : memref<6xf32>
          %zn = arith.cmpf olt, %zh, %f0 : f32
          %zs = arith.select %zn, %fn1, %f1 : f32
          %rp = arith.mulf %lambda_r, %zs : f32
          %dl = arith.addf %go, %rp : f32
          %bi = arith.addi %c2004, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o12 = arith.muli %o, %c12 : index
          %wb = arith.addi %c1980, %o12 : index
          scf.for %c = %c0 to %c12 step %c1 {
            %wi = arith.addi %wb, %c : index
            %iv = memref.load %s0_act[%c] : memref<12xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
            %wv  = memref.load %w[%wi] : memref<4096xf32>
            %gi0 = memref.load %g_s0_12[%c] : memref<12xf32>
            %dgi = arith.mulf %dl, %wv : f32
            %gi1 = arith.addf %gi0, %dgi : f32
            memref.store %gi1, %g_s0_12[%c] : memref<12xf32>
          }
        }
        scf.for %o = %c0 to %c12 step %c1 {
          %go = memref.load %g_s0_12[%o] : memref<12xf32>
          %pr = memref.load %s0_pre[%o] : memref<12xf32>
          %dv = func.call @na_silu_deriv(%pr) : (f32) -> f32
          %dl = arith.mulf %go, %dv : f32
          %bi = arith.addi %c1968, %o : index
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
          %o4 = arith.muli %o, %c4 : index
          %wb = arith.addi %c1920, %o4 : index
          scf.for %c = %c0 to %c4 step %c1 {
            %wi = arith.addi %wb, %c : index
            %si = arith.addi %ko, %c : index
            %iv = memref.load %p_all[%si] : memref<16xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
          }
        }
        %ntm = arith.addf %tm, %pmse : f32
        scf.yield %ntm : f32
      }

      // Backward V->A Cross-Modal FiLM (2560..2615) + Audio Enc S2 (4 -> 16 -> 4)
      scf.for %c = %c0 to %c16 step %c1 { memref.store %f0, %g_s2_16[%c] : memref<16xf32> }
      scf.for %o = %c0 to %c4 step %c1 {
        %go0 = memref.load %g_z2[%o] : memref<4xf32>
        %zh  = memref.load %z2_hat[%o] : memref<4xf32>
        %zn  = arith.cmpf olt, %zh, %f0 : f32
        %zs  = arith.select %zn, %fn1, %f1 : f32
        %rp  = arith.mulf %lambda_r, %zs : f32
        %local = arith.addf %go0, %rp : f32
        %cross = memref.load %upstream[%o] : memref<8xf32>
        %gzt = arith.addf %local, %cross : f32

        %z0  = memref.load %z2_raw[%o] : memref<4xf32>
        %gp  = memref.load %gam_pre[%o] : memref<4xf32>
        %bp  = memref.load %bet_pre[%o] : memref<4xf32>
        %g1  = memref.load %gam_val[%o] : memref<4xf32>
        %tdg = func.call @na_tanh_deriv(%gp) : (f32) -> f32
        %tdb = func.call @na_tanh_deriv(%bp) : (f32) -> f32
        %dg0 = arith.mulf %gzt, %z0 : f32
        %dgv = arith.mulf %dg0, %tdg : f32
        %dbv = arith.mulf %gzt, %tdb : f32

        %bgi = arith.addi %c2584, %o : index
        %bbi = arith.addi %c2612, %o : index
        %gbg0 = memref.load %grad[%bgi] : memref<4096xf32>
        %gbg1 = arith.addf %gbg0, %dgv : f32
        memref.store %gbg1, %grad[%bgi] : memref<4096xf32>
        %gbb0 = memref.load %grad[%bbi] : memref<4096xf32>
        %gbb1 = arith.addf %gbb0, %dbv : f32
        memref.store %gbb1, %grad[%bbi] : memref<4096xf32>
        %o6 = arith.muli %o, %c6 : index
        %wgb = arith.addi %c2560, %o6 : index
        %wbb = arith.addi %c2588, %o6 : index
        scf.for %c = %c0 to %c6 step %c1 {
          %v0 = memref.load %g_v[%c] : memref<8xf32>
          %gi = arith.addi %wgb, %c : index
          %bi = arith.addi %wbb, %c : index
          %gg0 = memref.load %grad[%gi] : memref<4096xf32>
          %dgg = arith.mulf %dgv, %v0 : f32
          %gg1 = arith.addf %gg0, %dgg : f32
          memref.store %gg1, %grad[%gi] : memref<4096xf32>
          %gb0 = memref.load %grad[%bi] : memref<4096xf32>
          %dgb = arith.mulf %dbv, %v0 : f32
          %gb1 = arith.addf %gb0, %dgb : f32
          memref.store %gb1, %grad[%bi] : memref<4096xf32>
        }

        %dl = arith.mulf %gzt, %g1 : f32
        %bi2 = arith.addi %c1872, %o : index
        %gb20 = memref.load %grad[%bi2] : memref<4096xf32>
        %gb21 = arith.addf %gb20, %dl : f32
        memref.store %gb21, %grad[%bi2] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb2 = arith.addi %c1808, %o16 : index
        scf.for %c = %c0 to %c16 step %c1 {
          %wi = arith.addi %wb2, %c : index
          %iv = memref.load %s2_act[%c] : memref<16xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
          %wv  = memref.load %w[%wi] : memref<4096xf32>
          %gi0 = memref.load %g_s2_16[%c] : memref<16xf32>
          %dgi = arith.mulf %dl, %wv : f32
          %gi1 = arith.addf %gi0, %dgi : f32
          memref.store %gi1, %g_s2_16[%c] : memref<16xf32>
        }
      }
      scf.for %o = %c0 to %c16 step %c1 {
        %go = memref.load %g_s2_16[%o] : memref<16xf32>
        %pr = memref.load %s2_pre[%o] : memref<16xf32>
        %dv = func.call @na_silu_deriv(%pr) : (f32) -> f32
        %dl = arith.mulf %go, %dv : f32
        %bi = arith.addi %c1792, %o : index
        %gb0 = memref.load %grad[%bi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %dl : f32
        memref.store %gb1, %grad[%bi] : memref<4096xf32>
        %o4 = arith.muli %o, %c4 : index
        %wb = arith.addi %c1728, %o4 : index
        scf.for %c = %c0 to %c4 step %c1 {
          %wi = arith.addi %wb, %c : index
          %iv = memref.load %c4a[%c] : memref<4xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %dl, %iv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
        }
      }

      %f16 = arith.constant 16.0 : f32
      %nl = arith.addf %al, %tok_mse : f32
      %nc = arith.addf %ac, %f16 : f32
      scf.yield %nl, %nc : f32, f32
    }

    %cs = arith.maximumf %tot_cnt, %f1 : f32
    %inv_c = arith.divf %f1, %cs : f32
    scf.for %i = %c0 to %c4096 step %c1 {
      %g = memref.load %grad[%i] : memref<4096xf32>
      %gn = arith.mulf %g, %inv_c : f32
      memref.store %gn, %grad[%i] : memref<4096xf32>
    }
    %mean_l = arith.mulf %tot_loss, %inv_c : f32
    return %mean_l : f32
  }

  // ---------------------------------------------------------------------------
  // 4. Temporal projection and recurrence loss (trains w[1450..1496])
  //    Minimizes ||z2_cur - (Wp * z2_prev + bp)||^2 + S1/S0 temporal decay loss!
  // ---------------------------------------------------------------------------
  func.func @aaa10_train_step_gru_bptt(
      %z2_prev: memref<1073741824xf32>,
      %z2_cur: memref<1073741824xf32>,
      %z1_prev: memref<1073741824xf32>,
      %z1_cur: memref<1073741824xf32>,
      %z0_prev: memref<1073741824xf32>,
      %z0_cur: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %n2: i64, %n1: i64, %n0: i64) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c6 = arith.constant 6 : index
    %c1450 = arith.constant 1450 : index
    %c1486 = arith.constant 1486 : index
    %c1492 = arith.constant 1492 : index
    %c1495 = arith.constant 1495 : index
    %c4096 = arith.constant 4096 : index
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32

    scf.for %i = %c0 to %c4096 step %c1 { memref.store %f0, %grad[%i] : memref<4096xf32> }

    %n2i = arith.index_cast %n2 : i64 to index
    %n1i = arith.index_cast %n1 : i64 to index
    %n0i = arith.index_cast %n0 : i64 to index

    // Train Wp[6x6] & bp[6] on (z2_prev -> z2_cur)
    %l2 = scf.for %t = %c0 to %n2i step %c1 iter_args(%al = %f0) -> (f32) {
      %off = arith.muli %t, %c6 : index
      %tl = scf.for %o = %c0 to %c6 step %c1 iter_args(%bl = %al) -> (f32) {
        %bpi = arith.addi %c1486, %o : index
        %bpv = memref.load %w[%bpi] : memref<4096xf32>
        %o6  = arith.muli %o, %c6 : index
        %wpb = arith.addi %c1450, %o6 : index
        %zp  = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bpv) -> (f32) {
          %wi = arith.addi %wpb, %c : index
          %pi = arith.addi %off, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %pv = memref.load %z2_prev[%pi] : memref<1073741824xf32>
          %pr = arith.mulf %wv, %pv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %zi  = arith.addi %off, %o : index
        %zc  = memref.load %z2_cur[%zi] : memref<1073741824xf32>
        %err = arith.subf %zp, %zc : f32
        %e2  = arith.mulf %err, %err : f32
        %gb0 = memref.load %grad[%bpi] : memref<4096xf32>
        %gb1 = arith.addf %gb0, %err : f32
        memref.store %gb1, %grad[%bpi] : memref<4096xf32>
        scf.for %c = %c0 to %c6 step %c1 {
          %wi = arith.addi %wpb, %c : index
          %pi = arith.addi %off, %c : index
          %pv = memref.load %z2_prev[%pi] : memref<1073741824xf32>
          %gw0 = memref.load %grad[%wi] : memref<4096xf32>
          %dg  = arith.mulf %err, %pv : f32
          %gw1 = arith.addf %gw0, %dg : f32
          memref.store %gw1, %grad[%wi] : memref<4096xf32>
        }
        %nl = arith.addf %bl, %e2 : f32
        scf.yield %nl : f32
      }
      scf.yield %tl : f32
    }

    // Train alpha_s1[3] (1492..1494) & alpha_s0[2] (1495..1496)
    scf.for %t = %c0 to %n1i step %c1 {
      %off = arith.muli %t, %c3 : index
      scf.for %c = %c0 to %c3 step %c1 {
        %ai = arith.addi %c1492, %c : index
        %al = memref.load %w[%ai] : memref<4096xf32>
        %zi = arith.addi %off, %c : index
        %pv = memref.load %z1_prev[%zi] : memref<1073741824xf32>
        %cv = memref.load %z1_cur[%zi] : memref<1073741824xf32>
        %pr = arith.mulf %al, %pv : f32
        %er = arith.subf %pr, %cv : f32
        %dg = arith.mulf %er, %pv : f32
        %g0 = memref.load %grad[%ai] : memref<4096xf32>
        %g1 = arith.addf %g0, %dg : f32
        memref.store %g1, %grad[%ai] : memref<4096xf32>
      }
    }
    scf.for %t = %c0 to %n0i step %c1 {
      %off = arith.muli %t, %c2 : index
      scf.for %c = %c0 to %c2 step %c1 {
        %ai = arith.addi %c1495, %c : index
        %al = memref.load %w[%ai] : memref<4096xf32>
        %zi = arith.addi %off, %c : index
        %pv = memref.load %z0_prev[%zi] : memref<1073741824xf32>
        %cv = memref.load %z0_cur[%zi] : memref<1073741824xf32>
        %pr = arith.mulf %al, %pv : f32
        %er = arith.subf %pr, %cv : f32
        %dg = arith.mulf %er, %pv : f32
        %g0 = memref.load %grad[%ai] : memref<4096xf32>
        %g1 = arith.addf %g0, %dg : f32
        memref.store %g1, %grad[%ai] : memref<4096xf32>
      }
    }

    %n2_f0 = arith.sitofp %n2 : i64 to f32
    %n2_f  = arith.maximumf %n2_f0, %f1 : f32
    %inv2  = arith.divf %f1, %n2_f : f32
    %c42   = arith.constant 42 : index
    scf.for %k = %c0 to %c42 step %c1 {
      %i = arith.addi %c1450, %k : index
      %g = memref.load %grad[%i] : memref<4096xf32>
      %gn = arith.mulf %g, %inv2 : f32
      memref.store %gn, %grad[%i] : memref<4096xf32>
    }
    %n1_f0 = arith.sitofp %n1 : i64 to f32
    %n1_f  = arith.maximumf %n1_f0, %f1 : f32
    %inv1  = arith.divf %f1, %n1_f : f32
    scf.for %k = %c0 to %c3 step %c1 {
      %i = arith.addi %c1492, %k : index
      %g = memref.load %grad[%i] : memref<4096xf32>
      %gn = arith.mulf %g, %inv1 : f32
      memref.store %gn, %grad[%i] : memref<4096xf32>
    }
    %n0_f0 = arith.sitofp %n0 : i64 to f32
    %n0_f  = arith.maximumf %n0_f0, %f1 : f32
    %inv0  = arith.divf %f1, %n0_f : f32
    scf.for %k = %c0 to %c2 step %c1 {
      %i = arith.addi %c1495, %k : index
      %g = memref.load %grad[%i] : memref<4096xf32>
      %gn = arith.mulf %g, %inv0 : f32
      memref.store %gn, %grad[%i] : memref<4096xf32>
    }
    %mean_l2 = arith.mulf %l2, %inv2 : f32
    return %mean_l2 : f32
  }

  // ---------------------------------------------------------------------------
  // 5. 3-Output Neural Entropy MLP P_psi Analytical NLL + BCE Training
  //    Trains ALL 3 outputs (mu, sigma, occ_logit) on I-frame, P-frame, AND Audio!
  // ---------------------------------------------------------------------------
  func.func @aaa10_train_step_entropy(
      %q_in: memref<1073741824xi16>,
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %n_tok: i64, %lw: i64, %ch: i64, %is_inter: i64) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c3968 = arith.constant 3968 : index
    %c4032 = arith.constant 4032 : index
    %c4040 = arith.constant 4040 : index
    %c4048 = arith.constant 4048 : index
    %c4056 = arith.constant 4056 : index
    %c4064 = arith.constant 4064 : index
    %c4065 = arith.constant 4065 : index
    %c4066 = arith.constant 4066 : index
    %c99   = arith.constant 99 : index

    %f0 = arith.constant 0.0 : f32
    %f01 = arith.constant 0.1 : f32
    %f0125 = arith.constant 0.125 : f32
    %f0004 = arith.constant 0.004 : f32
    %f008  = arith.constant 0.08 : f32
    %f1 = arith.constant 1.0 : f32
    %fn1 = arith.constant -1.0 : f32
    %f64 = arith.constant 64.0 : f32

    scf.for %k = %c0 to %c99 step %c1 {
      %idx = arith.addi %c3968, %k : index
      memref.store %f0, %grad[%idx] : memref<4096xf32>
    }

    %nt  = arith.index_cast %n_tok : i64 to index
    %lwi = arith.index_cast %lw : i64 to index
    %nc  = arith.index_cast %ch : i64 to index
    %inter_f = arith.sitofp %is_inter : i64 to f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %is_c3 = arith.cmpi eq, %nc, %c3 : index
    %is_c2 = arith.cmpi eq, %nc, %c2 : index
    %is_c4 = arith.cmpi eq, %nc, %c4 : index
    %sc0 = arith.select %is_c3, %f05, %f0 : f32
    %sc1 = arith.select %is_c2, %f1, %sc0 : f32
    %scale_id = arith.select %is_c4, %fn05, %sc1 : f32

    %ctx8  = memref.alloca() : memref<8xf32>
    %h_pre = memref.alloca() : memref<8xf32>
    %h_act = memref.alloca() : memref<8xf32>

    %tot_nll, %tot_cnt = scf.for %t = %c0 to %nt step %c1
        iter_args(%al = %f0, %ac = %f0) -> (f32, f32) {
      %off = arith.muli %t, %nc : index
      %has_l = arith.cmpi ugt, %t, %c0 : index
      %has_t = arith.cmpi uge, %t, %lwi : index
      %c0_16 = arith.constant 0 : i16
      %tok_or = scf.for %k = %c0 to %nc step %c1 iter_args(%ac16 = %c0_16) -> (i16) {
        %ki = arith.addi %off, %k : index
        %kv = memref.load %q_in[%ki] : memref<1073741824xi16>
        %no = arith.ori %ac16, %kv : i16
        scf.yield %no : i16
      }
      %tok_is_nz = arith.cmpi ne, %tok_or, %c0_16 : i16
      %y_tok_occ = arith.select %tok_is_nz, %f1, %f0 : f32

      %tl, %tc = scf.for %c = %c0 to %nc step %c1 iter_args(%bl = %al, %bc = %ac) -> (f32, f32) {
        %ql = scf.if %has_l -> (f32) {
          %tm1 = arith.subi %t, %c1 : index
          %lo  = arith.muli %tm1, %nc : index
          %li  = arith.addi %lo, %c : index
          %v16 = memref.load %q_in[%li] : memref<1073741824xi16>
          %v32 = arith.extsi %v16 : i16 to i32
          %vf  = arith.sitofp %v32 : i32 to f32
          scf.yield %vf : f32
        } else { scf.yield %f0 : f32 }
        %qt = scf.if %has_t -> (f32) {
          %tt = arith.subi %t, %lwi : index
          %to = arith.muli %tt, %nc : index
          %ti = arith.addi %to, %c : index
          %v16 = memref.load %q_in[%ti] : memref<1073741824xi16>
          %v32 = arith.extsi %v16 : i16 to i32
          %vf  = arith.sitofp %v32 : i32 to f32
          scf.yield %vf : f32
        } else { scf.yield %f0 : f32 }

        %qls = arith.mulf %ql, %f01 : f32
        %qts = arith.mulf %qt, %f01 : f32
        %aql = math.absf %qls : f32
        %aqt = math.absf %qts : f32
        %ci32 = arith.index_cast %c : index to i32
        %cf  = arith.sitofp %ci32 : i32 to f32
        %cn  = arith.mulf %cf, %f0125 : f32
        %ql_nz = arith.cmpf one, %ql, %f0 : f32
        %qt_nz = arith.cmpf one, %qt, %f0 : f32
        %qln_f = arith.select %ql_nz, %f05, %f0 : f32
        %qtn_f = arith.select %qt_nz, %f05, %f0 : f32
        %nbr_act = arith.addf %qln_f, %qtn_f : f32
        memref.store %qls, %ctx8[%c0] : memref<8xf32>
        memref.store %qts, %ctx8[%c1] : memref<8xf32>
        memref.store %aql, %ctx8[%c2] : memref<8xf32>
        memref.store %aqt, %ctx8[%c3] : memref<8xf32>
        memref.store %scale_id, %ctx8[%c4] : memref<8xf32>
        memref.store %nbr_act,  %ctx8[%c5] : memref<8xf32>
        memref.store %cn,  %ctx8[%c6] : memref<8xf32>
        memref.store %inter_f, %ctx8[%c7] : memref<8xf32>

        scf.for %j = %c0 to %c8 step %c1 {
          %bj = arith.addi %c4032, %j : index
          %bv = memref.load %w[%bj] : memref<4096xf32>
          %j8 = arith.muli %j, %c8 : index
          %wb = arith.addi %c3968, %j8 : index
          %acc = scf.for %k = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %k : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %ctx8[%k] : memref<8xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @na_silu_r(%acc) : (f32) -> f32
          memref.store %acc, %h_pre[%j] : memref<8xf32>
          memref.store %ao,  %h_act[%j] : memref<8xf32>
        }

        %bmu = memref.load %w[%c4064] : memref<4096xf32>
        %bsg = memref.load %w[%c4065] : memref<4096xf32>
        %boc = memref.load %w[%c4066] : memref<4096xf32>
        %mu, %sr, %ol = scf.for %j = %c0 to %c8 step %c1
            iter_args(%sm = %bmu, %ss = %bsg, %so = %boc) -> (f32, f32, f32) {
          %hv = memref.load %h_act[%j] : memref<8xf32>
          %im = arith.addi %c4040, %j : index
          %is = arith.addi %c4048, %j : index
          %io = arith.addi %c4056, %j : index
          %wm = memref.load %w[%im] : memref<4096xf32>
          %ws = memref.load %w[%is] : memref<4096xf32>
          %wo = memref.load %w[%io] : memref<4096xf32>
          %pm = arith.mulf %wm, %hv : f32
          %ps = arith.mulf %ws, %hv : f32
          %po = arith.mulf %wo, %hv : f32
          %sm1 = arith.addf %sm, %pm : f32
          %ss1 = arith.addf %ss, %ps : f32
          %so1 = arith.addf %so, %po : f32
          scf.yield %sm1, %ss1, %so1 : f32, f32, f32
        }

        %sr_p  = arith.maximumf %sr, %f0 : f32
        %sr_a  = math.absf %sr : f32
        %sr_d  = arith.addf %f1, %sr_a : f32
        %sr_d2 = arith.mulf %sr_d, %sr_d : f32
        %sr_tl = arith.divf %f008, %sr_d2 : f32
        %sp    = arith.addf %sr_p, %sr_tl : f32
        %sg0   = arith.addf %f0004, %sp : f32
        %sg1   = arith.maximumf %sg0, %f0004 : f32
        %sig   = arith.minimumf %sg1, %f64 : f32
        %occp  = func.call @na_sigmoid_r(%ol) : (f32) -> f32

        %zi = arith.addi %off, %c : index
        %q16 = memref.load %q_in[%zi] : memref<1073741824xi16>
        %q32 = arith.extsi %q16 : i16 to i32
        %qf  = arith.sitofp %q32 : i32 to f32
        %c0_32 = arith.constant 0 : i32
        %is_nz = arith.cmpi ne, %q32, %c0_32 : i32
        %y_occ = arith.select %is_nz, %f1, %f0 : f32

        // Exact Laplacian NLL grads for mu & sigma + BCE grad (occp - y_occ) for occ_logit!
        %diff  = arith.subf %qf, %mu : f32
        %adif  = math.absf %diff : f32
        %dneg  = arith.cmpf olt, %diff, %f0 : f32
        %dsgn  = arith.select %dneg, %fn1, %f1 : f32
        %inv_s = arith.divf %f1, %sig : f32
        %n_sg  = arith.subf %f0, %dsgn : f32
        %g_mu  = arith.mulf %n_sg, %inv_s : f32

        %ad_s  = arith.mulf %adif, %inv_s : f32
        %om_r  = arith.subf %f1, %ad_s : f32
        %g_sig = arith.mulf %om_r, %inv_s : f32
        %sr_pos = arith.cmpf ogt, %sr, %f0 : f32
        %f01_d = arith.constant 0.1 : f32
        %dsp   = arith.select %sr_pos, %f1, %f01_d : f32
        %g_sr   = arith.mulf %g_sig, %dsp : f32
        %is_c0  = arith.cmpi eq, %c, %c0 : index
        %g_ol0  = arith.subf %occp, %y_tok_occ : f32
        %g_ol   = arith.select %is_c0, %g_ol0, %f0 : f32

        %gbm0 = memref.load %grad[%c4064] : memref<4096xf32>
        %gbm1 = arith.addf %gbm0, %g_mu : f32
        memref.store %gbm1, %grad[%c4064] : memref<4096xf32>
        %gbs0 = memref.load %grad[%c4065] : memref<4096xf32>
        %gbs1 = arith.addf %gbs0, %g_sr : f32
        memref.store %gbs1, %grad[%c4065] : memref<4096xf32>
        %gbo0 = memref.load %grad[%c4066] : memref<4096xf32>
        %gbo1 = arith.addf %gbo0, %g_ol : f32
        memref.store %gbo1, %grad[%c4066] : memref<4096xf32>

        scf.for %j = %c0 to %c8 step %c1 {
          %hv = memref.load %h_act[%j] : memref<8xf32>
          %im = arith.addi %c4040, %j : index
          %is = arith.addi %c4048, %j : index
          %io = arith.addi %c4056, %j : index
          %gwm0 = memref.load %grad[%im] : memref<4096xf32>
          %dwm  = arith.mulf %g_mu, %hv : f32
          %gwm1 = arith.addf %gwm0, %dwm : f32
          memref.store %gwm1, %grad[%im] : memref<4096xf32>
          %gws0 = memref.load %grad[%is] : memref<4096xf32>
          %dws  = arith.mulf %g_sr, %hv : f32
          %gws1 = arith.addf %gws0, %dws : f32
          memref.store %gws1, %grad[%is] : memref<4096xf32>
          %gwo0 = memref.load %grad[%io] : memref<4096xf32>
          %dwo  = arith.mulf %g_ol, %hv : f32
          %gwo1 = arith.addf %gwo0, %dwo : f32
          memref.store %gwo1, %grad[%io] : memref<4096xf32>

          %wm = memref.load %w[%im] : memref<4096xf32>
          %ws = memref.load %w[%is] : memref<4096xf32>
          %wo = memref.load %w[%io] : memref<4096xf32>
          %gh0 = arith.mulf %g_mu, %wm : f32
          %gh1 = arith.mulf %g_sr, %ws : f32
          %gh2 = arith.mulf %g_ol, %wo : f32
          %gha = arith.addf %gh0, %gh1 : f32
          %gh  = arith.addf %gha, %gh2 : f32
          %hp  = memref.load %h_pre[%j] : memref<8xf32>
          %dh  = func.call @na_silu_deriv(%hp) : (f32) -> f32
          %dl  = arith.mulf %gh, %dh : f32
          %bj  = arith.addi %c4032, %j : index
          %gb0 = memref.load %grad[%bj] : memref<4096xf32>
          %gb1 = arith.addf %gb0, %dl : f32
          memref.store %gb1, %grad[%bj] : memref<4096xf32>
          %j8  = arith.muli %j, %c8 : index
          %wb  = arith.addi %c3968, %j8 : index
          scf.for %k = %c0 to %c8 step %c1 {
            %wi = arith.addi %wb, %k : index
            %iv = memref.load %ctx8[%k] : memref<8xf32>
            %gw0 = memref.load %grad[%wi] : memref<4096xf32>
            %dg  = arith.mulf %dl, %iv : f32
            %gw1 = arith.addf %gw0, %dg : f32
            memref.store %gw1, %grad[%wi] : memref<4096xf32>
          }
        }

        %nll_p = arith.addf %sig, %ad_s : f32
        %nl = arith.addf %bl, %nll_p : f32
        %nc2 = arith.addf %bc, %f1 : f32
        scf.yield %nl, %nc2 : f32, f32
      }
      scf.yield %tl, %tc : f32, f32
    }

    %cs = arith.maximumf %tot_cnt, %f1 : f32
    %inv_c = arith.divf %f1, %cs : f32
    scf.for %k = %c0 to %c99 step %c1 {
      %idx = arith.addi %c3968, %k : index
      %g = memref.load %grad[%idx] : memref<4096xf32>
      %gn = arith.mulf %g, %inv_c : f32
      memref.store %gn, %grad[%idx] : memref<4096xf32>
    }
    %mean_nll = arith.mulf %tot_nll, %inv_c : f32
    return %mean_nll : f32
  }

  // ---------------------------------------------------------------------------
  // 6. Multi-Agent Nash Equilibrium Encoder & Decoder Controllers
  // ---------------------------------------------------------------------------
  func.func @aaa_nash_encoder_step(
      %state: memref<16xf32>,
      %client_pref_qp: memref<1024xf32>,
      %client_load: memref<1024xf32>,
      %num_clients: i64,
      %enc_load: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0_64 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f32
    %f030 = arith.constant 0.30 : f32
    %f035 = arith.constant 0.35 : f32
    %f065 = arith.constant 0.65 : f32
    %f10 = arith.constant 10.0 : f32
    %f256 = arith.constant 256.0 : f32
    %f200 = arith.constant 200.0 : f32

    %qp_cur = memref.load %state[%c0] : memref<16xf32>
    %has_c  = arith.cmpi sgt, %num_clients, %c0_64 : i64
    %nc_idx = arith.index_cast %num_clients : i64 to index

    %br_qp = scf.if %has_c -> (f32) {
      %sum_q, %max_l = scf.for %i = %c0 to %nc_idx step %c1 iter_args(%sq = %f0, %ml = %f0) -> (f32, f32) {
        %cq = memref.load %client_pref_qp[%i] : memref<1024xf32>
        %cl = memref.load %client_load[%i] : memref<1024xf32>
        %nsq = arith.addf %sq, %cq : f32
        %nml = arith.maximumf %ml, %cl : f32
        scf.yield %nsq, %nml : f32, f32
      }
      %ncf = arith.sitofp %num_clients : i64 to f32
      %avg_q = arith.divf %sum_q, %ncf : f32
      %peak_l = arith.maximumf %max_l, %enc_load : f32
      %ov = arith.subf %peak_l, %f030 : f32
      %ovp = arith.maximumf %ov, %f0 : f32
      %pen = arith.mulf %ovp, %f200 : f32
      %q1 = arith.addf %avg_q, %pen : f32
      scf.yield %q1 : f32
    } else {
      %ov = arith.subf %enc_load, %f030 : f32
      %ovp = arith.maximumf %ov, %f0 : f32
      %pen = arith.mulf %ovp, %f200 : f32
      %q1 = arith.addf %qp_cur, %pen : f32
      scf.yield %q1 : f32
    }

    %t0 = arith.mulf %f065, %qp_cur : f32
    %t1 = arith.mulf %f035, %br_qp : f32
    %q_next0 = arith.addf %t0, %t1 : f32
    %q_next1 = arith.maximumf %q_next0, %f10 : f32
    %q_next  = arith.minimumf %q_next1, %f256 : f32
    %diff = arith.subf %q_next, %qp_cur : f32
    %gap  = math.absf %diff : f32

    memref.store %q_next, %state[%c0] : memref<16xf32>
    memref.store %gap,    %state[%c3] : memref<16xf32>
    return %gap : f32
  }

  func.func @aaa_nash_decoder_step(%dstate: memref<16xf32>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %f0 = arith.constant 0.0 : f32
    %f030 = arith.constant 0.30 : f32
    %f10 = arith.constant 10.0 : f32
    %f256 = arith.constant 256.0 : f32
    %f150 = arith.constant 150.0 : f32
    %f128 = arith.constant 128.0 : f32

    %qp = memref.load %dstate[%c0] : memref<16xf32>
    %ld = memref.load %dstate[%c2] : memref<16xf32>
    %ov = arith.subf %ld, %f030 : f32
    %ovp = arith.maximumf %ov, %f0 : f32
    %adj = arith.mulf %ovp, %f150 : f32
    %pq0 = arith.addf %qp, %adj : f32
    %pq1 = arith.maximumf %pq0, %f10 : f32
    %pq  = arith.minimumf %pq1, %f256 : f32
    memref.store %pq,   %dstate[%c3] : memref<16xf32>
    memref.store %f128, %dstate[%c4] : memref<16xf32>
    return
  }
}
