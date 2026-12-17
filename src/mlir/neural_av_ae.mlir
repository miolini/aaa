// Adaptive Audio-visual Autoencoder (AAA12) — True End-to-End Multi-Scale Hierarchical Joint A/V Neural Codec
// Pure MLIR (Zero classical wavelets, zero lifting, zero DCT, zero 3x3 CNNs, zero block splitting, zero libm)
//
// Architecture (fits in 4096 float32 = 16 KB, L1 & GPU shared-memory resident):
//   - Freestanding C1-smooth nonlinearities: tanh_r(x), sigmoid_r(x), silu_r(x)
//   - 3-Scale Hierarchical Full-Frame Video Neural Autoencoder:
//       Scale 2 (H/8 x W/8, 6 ch): Coarse neural encoder MLP (6->24->6) + Residual GRU + A->V FiLM
//       Scale 1 (H/4 x W/4, 3 ch): Mid neural encoder MLP (6->16->3) + learned temporal recurrence
//       Scale 0 (H/2 x W/2, 2 ch): Fine neural encoder MLP (6->16->2) + learned temporal recurrence
//     Decoder Synthesis D^V_phi (11->24->6 + linear skip):
//       Synthesizes every 2x2 quad [Y00,Y01,Y10,Y11,U,V] from centered-bilinear S2+S1 + fine S0!
//   - 2-Scale Hierarchical Native-Rate Audio Neural Autoencoder (44.1 / 48 kHz):
//       Scale 2 (N/8, 4 ch): Coarse 1D MLP (4->16->4) + V->A FiLM
//       Scale 0 (N/2, 2 ch): Fine 1D MLP (4->12->2)
//     Decoder Synthesis D^A_phi (6->16->4 + linear skip):
//       Synthesizes every 2-frame stereo/mono quad [L0,L1,R0,R1] from interpolated S2 + fine S0!
//   - 3-Output Learned Neural Entropy MLP P_psi (8->8->SiLU->3: mu, sigma, occ_logit)
//
// Exact Parameter Map in memref<4096xf32>:
//   [   0..  159] Video Enc S0 (6->16->2): W1[96]=0..95, b1[16]=96..111, W2[32]=112..143, b2[2]=144..145
//   [ 160..  351] Video Enc S1 (6->16->3): W1[96]=160..255, b1[16]=256..271, W2[48]=272..319, b2[3]=320..322
//   [ 352..  703] Video Enc S2 (6->24->6): W1[144]=352..495, b1[24]=496..519, W2[144]=520..663, b2[6]=664..669
//   [ 704.. 1215] Video Dec    (11->24->6+skip): W1[264]=704..967, b1[24]=968..991, W2[144]=992..1135, b2[6]=1136..1141, Ws[66]=1142..1207
//   [1216.. 1727] Shared Residual GRU (6->6): Wu[36]=1216, Uu[36]=1252, bu[6]=1288, Wr[36]=1294, Ur[36]=1330, br[6]=1366,
//                                             Wh[36]=1372, Uh[36]=1408, bh[6]=1444, Wp[36]=1450, bp[6]=1486,
//                                             alpha_s1[3]=1492..1494, alpha_s0[2]=1495..1496
//   [1728.. 2495] Audio 2-Scale AE:
//                 Enc S2 (4->16->4): W1[64]=1728, b1[16]=1792, W2[64]=1808, b2[4]=1872
//                 Enc S0 (4->12->2): W1[48]=1920, b1[12]=1968, W2[24]=1980, b2[2]=2004
//                 Dec    (6->16->4+skip): W1[96]=2048, b1[16]=2144, W2[64]=2160, b2[4]=2224, Ws[24]=2228..2251
//   [2496.. 2687] Bidirectional Cross-Modal FiLM:
//                 A->V (4->6): Wg[24]=2496, bg[6]=2520, Wb[24]=2526, bb[6]=2550
//                 V->A (6->4): Wg[24]=2560, bg[4]=2584, Wb[24]=2588, bb[4]=2612
//   [3400..3443] RGB and PCM analysis splines
//   [3455..3599] KAN marker and 6 x 4 x 6 spline coefficients
//   [3600..3839] Bidirectional coupling splines
//   [3840..3959] PCM synthesis splines
//   [3968.. 4095] Learned Neural Entropy MLP P_psi (8->8->3): W1[64]=3968, b1[8]=4032, W2[24]=4040, b2[3]=4064

module {
  // Online binary neuron for reference symbols. The logit adds a shared
  // context bias and a channel weight. A quadratic sigmoid maps Q12
  // logits to range probabilities. Both endpoints take identical integer
  // gradient steps on the integrated sigmoid loss after observing each bit.
  func.func @aaa_ref_predict(%state: memref<128xi32>, %ctx: i64, %ch: i64) -> i32 {
    %i = arith.index_cast %ctx : i64 to index
    %j = arith.index_cast %ch : i64 to index
    %b = memref.load %state[%i] : memref<128xi32>
    %w = memref.load %state[%j] : memref<128xi32>
    %x = arith.addi %b, %w : i32
    %zero = arith.constant 0 : i32
    %one = arith.constant 4096 : i32
    %shift = arith.constant 13 : i32
    %neg = arith.subi %zero, %x : i32
    %abs = arith.maxsi %neg, %x : i32
    %gap = arith.subi %one, %abs : i32
    %d = arith.maxsi %gap, %zero : i32
    %sq = arith.muli %d, %d : i32
    %tail = arith.shrui %sq, %shift : i32
    %floor = arith.constant 2 : i32
    %low = arith.maxsi %tail, %floor : i32
    %high = arith.subi %one, %low : i32
    %pos = arith.cmpi sge, %x, %zero : i32
    %p = arith.select %pos, %high, %low : i32
    return %p : i32
  }

  func.func @aaa_ref_learn(%state: memref<128xi32>, %ctx: i64, %ch: i64, %p: i32, %bit: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 4096 : i32
    %minus = arith.constant -4096 : i32
    %is0 = arith.cmpi eq, %bit, %zero : i32
    %target = arith.select %is0, %one, %zero : i32
    %error = arith.subi %target, %p : i32
    %eight = arith.constant 8 : i32
    %thirtytwo = arith.constant 32 : i32
    %db = arith.divsi %error, %thirtytwo : i32
    %dw = arith.divsi %error, %eight : i32
    %i = arith.index_cast %ctx : i64 to index
    %j = arith.index_cast %ch : i64 to index
    %b = memref.load %state[%i] : memref<128xi32>
    %w = memref.load %state[%j] : memref<128xi32>
    %nb = arith.addi %b, %db : i32
    %nw = arith.addi %w, %dw : i32
    %bt = arith.minsi %nb, %one : i32
    %wt = arith.minsi %nw, %one : i32
    %bb = arith.maxsi %bt, %minus : i32
    %ww = arith.maxsi %wt, %minus : i32
    memref.store %bb, %state[%i] : memref<128xi32>
    memref.store %ww, %state[%j] : memref<128xi32>
    return
  }
  // Causal KAN over the complete coupled code. The previous ten symbols
  // drive 100 linear spline edges. Knots span [-64,64] at spacing sixteen.
  // Every attempt starts from the same committed state. A reference frame
  // transmits absolute symbols and resets all learned edges for late peers.
  func.func @aaa_joint_kan(%q: memref<10xi16>, %prev: memref<910xf32>,
      %next: memref<910xf32>, %key: i64, %decode: i64) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %nine = arith.constant 9 : index
    %ten = arith.constant 10 : index
    %end = arith.constant 910 : index
    %nil = arith.constant 0 : i64
    %reset = arith.cmpi ne, %key, %nil : i64
    %read = arith.cmpi ne, %decode, %nil : i64
    %z = arith.constant 0.0 : f32
    %unit = arith.constant 1.0 : f32
    %offset = arith.constant 4.0 : f32
    %scale = arith.constant 0.0625 : f32
    %limit = arith.constant 8.0 : f32
    %seven = arith.constant 7 : index
    %rate = arith.constant 0.03125 : f32
    %lo = arith.constant -8.0 : f32
    scf.if %reset {
      scf.for %j = %ten to %end step %one {
        memref.store %z, %next[%j] : memref<910xf32>
      }
      scf.for %j = %zero to %ten step %one {
        %s = memref.load %q[%j] : memref<10xi16>
        %x = arith.sitofp %s : i16 to f32
        memref.store %x, %next[%j] : memref<910xf32>
      }
    } else {
      %bins = memref.alloca() : memref<10xindex>
      %frac = memref.alloca() : memref<10xf32>
      scf.for %i = %zero to %ten step %one {
        %x = memref.load %prev[%i] : memref<910xf32>
        %u = arith.mulf %x, %scale : f32
        %v = arith.addf %u, %offset : f32
        %t0 = arith.maximumf %v, %z : f32
        %t = arith.minimumf %t0, %limit : f32
        %ix = arith.fptoui %t : f32 to i32
        %k = arith.index_cast %ix : i32 to index
        %left = arith.minui %k, %seven : index
        %l = arith.index_cast %left : index to i32
        %lf = arith.uitofp %l : i32 to f32
        %f = arith.subf %t, %lf : f32
        %row = arith.muli %i, %nine : index
        %pos = arith.addi %row, %left : index
        %first = arith.muli %pos, %ten : index
        %base = arith.addi %first, %ten : index
        memref.store %base, %bins[%i] : memref<10xindex>
        memref.store %f, %frac[%i] : memref<10xf32>
      }
      %skip = vector.load %prev[%zero] : memref<910xf32>, vector<10xf32>
      %pred = scf.for %i = %zero to %ten step %one iter_args(%sum = %skip) -> vector<10xf32> {
        %a = memref.load %bins[%i] : memref<10xindex>
        %b = arith.addi %a, %ten : index
        %f = memref.load %frac[%i] : memref<10xf32>
        %fv = vector.broadcast %f : f32 to vector<10xf32>
        %p = vector.load %prev[%a] : memref<910xf32>, vector<10xf32>
        %q1 = vector.load %prev[%b] : memref<910xf32>, vector<10xf32>
        %d = arith.subf %q1, %p : vector<10xf32>
        %t = arith.mulf %d, %fv : vector<10xf32>
        %edge = arith.addf %p, %t : vector<10xf32>
        %s = arith.addf %sum, %edge : vector<10xf32>
        scf.yield %s : vector<10xf32>
      }
      %round = math.round %pred : vector<10xf32>
      %wide = arith.fptosi %round : vector<10xf32> to vector<10xi32>
      %guess = arith.trunci %wide : vector<10xi32> to vector<10xi16>
      %input = vector.load %q[%zero] : memref<10xi16>, vector<10xi16>
      %restored = arith.addi %input, %guess : vector<10xi16>
      %residual = arith.subi %input, %guess : vector<10xi16>
      %target = arith.select %read, %restored, %input : vector<10xi16>
      %wire = arith.select %read, %restored, %residual : vector<10xi16>
      vector.store %wire, %q[%zero] : memref<10xi16>, vector<10xi16>
      %truth = arith.sitofp %target : vector<10xi16> to vector<10xf32>
      vector.store %truth, %next[%zero] : memref<910xf32>, vector<10xf32>
      %err = arith.subf %truth, %pred : vector<10xf32>
      %min = vector.broadcast %lo : f32 to vector<10xf32>
      %max = vector.broadcast %limit : f32 to vector<10xf32>
      %lower = arith.maximumf %err, %min : vector<10xf32>
      %grad = arith.minimumf %lower, %max : vector<10xf32>
      scf.for %i = %ten to %end step %ten {
        %value = vector.load %prev[%i] : memref<910xf32>, vector<10xf32>
        vector.store %value, %next[%i] : memref<910xf32>, vector<10xf32>
      }
      scf.for %i = %zero to %ten step %one {
        %a = memref.load %bins[%i] : memref<10xindex>
        %b = arith.addi %a, %ten : index
        %f = memref.load %frac[%i] : memref<10xf32>
        %g = arith.subf %unit, %f : f32
        %lr = arith.mulf %rate, %g : f32
        %rr = arith.mulf %rate, %f : f32
        %lv = vector.broadcast %lr : f32 to vector<10xf32>
        %rv = vector.broadcast %rr : f32 to vector<10xf32>
        %dl = arith.mulf %grad, %lv : vector<10xf32>
        %dr = arith.mulf %grad, %rv : vector<10xf32>
        %p = vector.load %prev[%a] : memref<910xf32>, vector<10xf32>
        %r = vector.load %prev[%b] : memref<910xf32>, vector<10xf32>
        %pl = arith.addf %p, %dl : vector<10xf32>
        %pr = arith.addf %r, %dr : vector<10xf32>
        vector.store %pl, %next[%a] : memref<910xf32>, vector<10xf32>
        vector.store %pr, %next[%b] : memref<910xf32>, vector<10xf32>
      }
    }
    return
  }

  // Per channel analysis spline. The video grid uses inner knots at
  // +/-0.25 and outer knots at +/-1 with a fixed zero. The audio grid
  // uses five equally spaced knots. Both match the corresponding
  // synthesis basis so the decoder loss can supervise analysis online.
  func.func private @analysis_edge(%x: f32, %w: memref<4096xf32>, %c: index, %audio: i1) -> f32 {
    %tag = arith.constant 3455 : index
    %m = memref.load %w[%tag] : memref<4096xf32>
    %magic = arith.constant -1234.5 : f32
    %enabled = arith.cmpf oeq, %m, %magic : f32
    %result = scf.if %enabled -> f32 {
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %four = arith.constant 4 : index
      %a = arith.constant 3424 : index
      %v = arith.constant 3400 : index
      %z = arith.constant 0.0 : f32
      %u = arith.constant 1.0 : f32
      %p, %q, %l, %r = scf.if %audio -> (index, index, f32, f32) {
        %i, %j, %fl, %fr = func.call @cross_basis(%x, %a, %c) : (f32, index, index) -> (index, index, f32, f32)
        scf.yield %i, %j, %fl, %fr : index, index, f32, f32
      } else {
        %off = arith.muli %c, %four : index
        %base = arith.addi %v, %off : index
        %positive = arith.addi %base, %two : index
        %neg = arith.cmpf olt, %x, %z : f32
        %i = arith.select %neg, %base, %positive : index
        %j = arith.addi %i, %one : index
        %fourf = arith.constant 4.0 : f32
        %three = arith.constant 3.0 : f32
        %ax = math.absf %x : f32
        %clip = arith.minimumf %ax, %u : f32
        %s = arith.mulf %clip, %fourf : f32
        %d = arith.subf %s, %u : f32
        %t = arith.maximumf %d, %z : f32
        %outer = arith.divf %t, %three : f32
        %b = arith.minimumf %s, %u : f32
        %inner = arith.subf %b, %outer : f32
        %fl = arith.select %neg, %outer, %inner : f32
        %fr = arith.select %neg, %inner, %outer : f32
        scf.yield %i, %j, %fl, %fr : index, index, f32, f32
      }
      %left = memref.load %w[%p] : memref<4096xf32>
      %right = memref.load %w[%q] : memref<4096xf32>
      %dl = arith.mulf %left, %l : f32
      %dr = arith.mulf %right, %r : f32
      %delta = arith.addf %dl, %dr : f32
      %out = arith.addf %x, %delta : f32
      scf.yield %out : f32
    } else {
      scf.yield %x : f32
    }
    return %result : f32
  }

  // Each directional map has 24 edges and five knots per edge.
  // Keep endpoint values constant beyond the grid. A single interpolation
  // routine serves analysis, inverse synthesis, and the online gradient.
  func.func private @cross_basis(%x: f32, %start: index, %edge: index) -> (index, index, f32, f32) {
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %five = arith.constant 5 : index
    %offset = arith.muli %edge, %five : index
    %p = arith.addi %start, %offset : index
    %zero = arith.constant 0.0 : f32
    %unit = arith.constant 1.0 : f32
    %two = arith.constant 2.0 : f32
    %four = arith.constant 4.0 : f32
    %s = arith.mulf %x, %four : f32
    %v = arith.addf %s, %two : f32
    %lo = arith.maximumf %v, %zero : f32
    %z = arith.minimumf %lo, %four : f32
    %n = arith.fptoui %z : f32 to i32
    %k = arith.index_cast %n : i32 to index
    %i = arith.minui %k, %three : index
    %j = arith.index_cast %i : index to i32
    %f = arith.sitofp %j : i32 to f32
    %right = arith.subf %z, %f : f32
    %left = arith.subf %unit, %right : f32
    %l = arith.addi %p, %i : index
    %r = arith.addi %l, %one : index
    return %l, %r, %left, %right : index, index, f32, f32
  }

  // Reversible coupling for the ten coordinates at the same timestamp.
  // The knots are transient. Only accepted reconstructed symbols train
  // the two maps, so no encoder only statistics reach the receiver.
  func.func private @joint_layer(%h: memref<10xf32>, %w: memref<4096xf32>,
      %src: index, %dst: index, %cols: index, %rows: index, %base: index, %gain: f32, %learn: i1) {
    %zero = arith.constant 0 : index
    %a0 = arith.constant 2496 : index
    %ab = arith.constant 3600 : index
    %ba = arith.constant 3720 : index
    %forward = arith.cmpi eq, %base, %a0 : index
    %start = arith.select %forward, %ab, %ba : index
    %one = arith.constant 1 : index
    %nil = arith.constant 0.0 : f32
    %lr = arith.constant 0.03125 : f32
    %max = arith.constant 0.5 : f32
    %min = arith.constant -0.5 : f32
    scf.for %r = %zero to %rows step %one {
      %row = arith.muli %r, %cols : index
      %p = arith.addi %base, %row : index
      %k = arith.remui %r, %cols : index
      %idx = arith.addi %src, %k : index
      %skip = memref.load %h[%idx] : memref<10xf32>
      %dot, %spline = scf.for %c = %zero to %cols step %one iter_args(%acc = %skip, %sum = %nil) -> (f32, f32) {
        %i = arith.addi %src, %c : index
        %j = arith.addi %p, %c : index
        %x = memref.load %h[%i] : memref<10xf32>
        %a = memref.load %w[%j] : memref<4096xf32>
        %v = arith.mulf %a, %x : f32
        %s = arith.addf %acc, %v : f32
        %edge = arith.addi %row, %c : index
        %l, %u, %fl, %fu = func.call @cross_basis(%x, %start, %edge) : (f32, index, index) -> (index, index, f32, f32)
        %wl = memref.load %w[%l] : memref<4096xf32>
        %wu = memref.load %w[%u] : memref<4096xf32>
        %vl = arith.mulf %fl, %wl : f32
        %vu = arith.mulf %fu, %wu : f32
        %out = arith.addf %vl, %vu : f32
        %next = arith.addf %sum, %out : f32
        scf.yield %s, %next : f32, f32
      }
      %linear = func.call @tanh_r(%dot) : (f32) -> f32
      %y = arith.addf %linear, %spline : f32
      %d = arith.mulf %gain, %y : f32
      %o = arith.addi %dst, %r : index
      %b = memref.load %h[%o] : memref<10xf32>
      %z = arith.addf %b, %d : f32
      memref.store %z, %h[%o] : memref<10xf32>
      scf.if %learn {
        // In inverse order b is the coded residual. Minimize its squared
        // magnitude for each conditional map, holding the source fixed.
        %step = arith.mulf %lr, %b : f32
        scf.for %c = %zero to %cols step %one {
          %i = arith.addi %src, %c : index
          %x = memref.load %h[%i] : memref<10xf32>
          %edge = arith.addi %row, %c : index
          %l, %u, %fl, %fu = func.call @cross_basis(%x, %start, %edge) : (f32, index, index) -> (index, index, f32, f32)
          %wl = memref.load %w[%l] : memref<4096xf32>
          %wu = memref.load %w[%u] : memref<4096xf32>
          %dl = arith.mulf %step, %fl : f32
          %du = arith.mulf %step, %fu : f32
          %al = arith.subf %wl, %dl : f32
          %au = arith.subf %wu, %du : f32
          %bl = arith.maximumf %al, %min : f32
          %bu = arith.maximumf %au, %min : f32
          %cl = arith.minimumf %bl, %max : f32
          %cu = arith.minimumf %bu, %max : f32
          memref.store %cl, %w[%l] : memref<4096xf32>
          memref.store %cu, %w[%u] : memref<4096xf32>
        }
      }
    }
    return
  }

  func.func @aaa_cross_commit(%q: memref<910xf32>, %w: memref<4096xf32>) {
    %h = memref.alloca() : memref<10xf32>
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %six = arith.constant 6 : index
    %ten = arith.constant 10 : index
    %va = arith.constant 2560 : index
    %av = arith.constant 2496 : index
    %gain = arith.constant -0.5 : f32
    %step = arith.constant 0.015625 : f32
    %train = arith.constant true
    scf.for %i = %z to %ten step %one {
      %a = memref.load %q[%i] : memref<910xf32>
      %x = arith.mulf %a, %step : f32
      memref.store %x, %h[%i] : memref<10xf32>
    }
    func.call @joint_layer(%h,%w,%z,%six,%six,%four,%va,%gain,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    func.call @joint_layer(%h,%w,%six,%z,%four,%six,%av,%gain,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    return
  }

  // Measure all ten reconstructed means in latent units. Coordinate
  // descent selects a vector through the nonlinear inverse, rather than
  // rounding ten independent coordinates and ignoring their interaction.
  func.func private @joint_error(%q: memref<10xi16>, %w: memref<4096xf32>,
      %target: memref<10xf32>, %h: memref<10xf32>) -> f32 {
    func.call @aaa_joint_decode(%q,%w,%h) : (memref<10xi16>,memref<4096xf32>,memref<10xf32>) -> ()
    %z = arith.constant 0 : index
    %x = vector.load %h[%z] : memref<10xf32>, vector<10xf32>
    %y = vector.load %target[%z] : memref<10xf32>, vector<10xf32>
    %d = arith.subf %x, %y : vector<10xf32>
    %sq = arith.mulf %d, %d : vector<10xf32>
    %sum = vector.reduction <add>, %sq : vector<10xf32> into f32
    return %sum : f32
  }

  // Decode the shared vector and invert the softsign summaries, bounding the inverse near saturation.
  func.func @aaa_joint_decode(%q: memref<10xi16>, %w: memref<4096xf32>, %h: memref<10xf32>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %six = arith.constant 6 : index
    %ten = arith.constant 10 : index
    %train = arith.constant false
    %va = arith.constant 2560 : index
    %av = arith.constant 2496 : index
    %gain = arith.constant -0.5 : f32
    %step = arith.constant 0.015625 : f32
    %unity = arith.constant 1.0 : f32
    %eps = arith.constant 0.125 : f32
    scf.for %i = %z to %ten step %one {
      %a = memref.load %q[%i] : memref<10xi16>
      %f = arith.sitofp %a : i16 to f32
      %x = arith.mulf %f, %step : f32
      memref.store %x, %h[%i] : memref<10xf32>
    }
    func.call @joint_layer(%h,%w,%z,%six,%six,%four,%va,%gain,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    func.call @joint_layer(%h,%w,%six,%z,%four,%six,%av,%gain,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    scf.for %i = %z to %ten step %one {
      %x = memref.load %h[%i] : memref<10xf32>
      %a = math.absf %x : f32
      %d = arith.subf %unity, %a : f32
      %den = arith.maximumf %d, %eps : f32
      %mean = arith.divf %x, %den : f32
      memref.store %mean, %h[%i] : memref<10xf32>
    }
    return
  }

  func.func @aaa_joint_encode(%v: memref<8xf32>, %a: memref<8xf32>,
      %w: memref<4096xf32>, %q: memref<10xi16>, %h: memref<10xf32>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %six = arith.constant 6 : index
    %ten = arith.constant 10 : index
    %train = arith.constant false
    %va = arith.constant 2560 : index
    %av = arith.constant 2496 : index
    %gain = arith.constant 0.5 : f32
    %scale = arith.constant 64.0 : f32
    %neg = arith.constant -0.5 : f32
    %zero = arith.constant 0.0 : f32
    %target = memref.alloca() : memref<10xf32>
    scf.for %i = %z to %six step %one {
      %x = memref.load %v[%i] : memref<8xf32>
      memref.store %x, %h[%i] : memref<10xf32>
    }
    scf.for %i = %z to %four step %one {
      %j = arith.addi %six, %i : index
      %x = memref.load %a[%i] : memref<8xf32>
      memref.store %x, %h[%j] : memref<10xf32>
    }
    %unit = arith.constant 1.0 : f32
    %eps = arith.constant 0.125 : f32
    scf.for %i = %z to %ten step %one {
      %x = memref.load %h[%i] : memref<10xf32>
      %abs = math.absf %x : f32
      %d = arith.subf %unit, %abs : f32
      %den = arith.maximumf %d, %eps : f32
      %mean = arith.divf %x, %den : f32
      memref.store %mean, %target[%i] : memref<10xf32>
    }
    func.call @joint_layer(%h,%w,%six,%z,%four,%six,%av,%gain,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    func.call @joint_layer(%h,%w,%z,%six,%six,%four,%va,%gain,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    scf.for %i = %z to %ten step %one {
      %x = memref.load %h[%i] : memref<10xf32>
      %f = arith.mulf %x, %scale : f32
      %lt = arith.cmpf olt, %f, %zero : f32
      %b = arith.select %lt, %neg, %gain : f32
      %r = arith.addf %f, %b : f32
      %s = arith.fptosi %r : f32 to i16
      memref.store %s, %q[%i] : memref<10xi16>
    }
    %best0 = func.call @joint_error(%q,%w,%target,%h) : (memref<10xi16>,memref<4096xf32>,memref<10xf32>,memref<10xf32>) -> f32
    %inc = arith.constant 1 : i16
    %best = scf.for %i = %z to %ten step %one iter_args(%score = %best0) -> f32 {
      %original = memref.load %q[%i] : memref<10xi16>
      %up = arith.addi %original, %inc : i16
      %down = arith.subi %original, %inc : i16
      memref.store %up, %q[%i] : memref<10xi16>
      %a1 = func.call @joint_error(%q,%w,%target,%h) : (memref<10xi16>,memref<4096xf32>,memref<10xf32>,memref<10xf32>) -> f32
      memref.store %down, %q[%i] : memref<10xi16>
      %a2 = func.call @joint_error(%q,%w,%target,%h) : (memref<10xi16>,memref<4096xf32>,memref<10xf32>,memref<10xf32>) -> f32
      %first = arith.cmpf olt, %a1, %score : f32
      %winner = arith.select %first, %up, %original : i16
      %low = arith.minimumf %a1, %score : f32
      %second = arith.cmpf olt, %a2, %low : f32
      %choice = arith.select %second, %down, %winner : i16
      %cost = arith.minimumf %a2, %low : f32
      memref.store %choice, %q[%i] : memref<10xi16>
      scf.yield %cost : f32
    }
    func.call @aaa_joint_decode(%q,%w,%h) : (memref<10xi16>,memref<4096xf32>,memref<10xf32>) -> ()
    return
  }

  // Apply the common code to every coordinate of a full feature tensor.
  func.func @aaa_joint_shift(%x: memref<1073741824xf32>, %out: memref<1073741824xf32>,
      %h: memref<10xf32>, %n: i64, %channels: i64, %start: i64, %sign: f32) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %m = arith.index_cast %n : i64 to index
    %nc = arith.index_cast %channels : i64 to index
    %base = arith.index_cast %start : i64 to index
    scf.for %i = %z to %m step %one {
      %row = arith.muli %i, %nc : index
      scf.for %c = %z to %nc step %one {
        %j = arith.addi %row, %c : index
        %k = arith.addi %base, %c : index
        %a = memref.load %x[%j] : memref<1073741824xf32>
        %b = memref.load %h[%k] : memref<10xf32>
        %d = arith.mulf %b, %sign : f32
        %v = arith.addf %a, %d : f32
        memref.store %v, %out[%j] : memref<1073741824xf32>
      }
    }
    return
  }
  // ---------------------------------------------------------------------------
  // Freestanding C1-Smooth Nonlinearities (Zero libm, bit-exact CPU / GPU / WASM)
  // ---------------------------------------------------------------------------
  func.func private @tanh_r(%x: f32) -> f32 {
    %f1 = arith.constant 1.0 : f32
    %ax = math.absf %x : f32
    %d  = arith.addf %f1, %ax : f32
    %r  = arith.divf %x, %d : f32
    return %r : f32
  }

  func.func private @sigmoid_r(%x: f32) -> f32 {
    %f05 = arith.constant 0.5 : f32
    %f1  = arith.constant 1.0 : f32
    %t   = func.call @tanh_r(%x) : (f32) -> f32
    %s   = arith.addf %f1, %t : f32
    %r   = arith.mulf %f05, %s : f32
    return %r : f32
  }

  func.func private @silu_r(%x: f32) -> f32 {
    %s = func.call @sigmoid_r(%x) : (f32) -> f32
    %r = arith.mulf %x, %s : f32
    return %r : f32
  }

  func.func private @init_rand(%state: i32) -> (i32, f32) {
    %mul = arith.constant 1664525 : i32
    %inc = arith.constant 1013904223 : i32
    %msk = arith.constant 65535 : i32
    %c16 = arith.constant 16 : i32
    %fhalf = arith.constant 32768.0 : f32
    %finv  = arith.constant 3.0517578125e-05 : f32
    %s1 = arith.muli %state, %mul : i32
    %s2 = arith.addi %s1, %inc : i32
    %sh = arith.shrui %s2, %c16 : i32
    %lo = arith.andi %sh, %msk : i32
    %lf = arith.sitofp %lo : i32 to f32
    %c  = arith.subf %lf, %fhalf : f32
    %u  = arith.mulf %c, %finv : f32
    return %s2, %u : i32, f32
  }

  // ---------------------------------------------------------------------------
  // 1. Initialize AAA10 Weights (Xavier + Structured Skip/GRU Init)
  // ---------------------------------------------------------------------------
  func.func @aaa10_init_weights(%w: memref<4096xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c8 = arith.constant 8 : index
    %c11 = arith.constant 11 : index
    %c12 = arith.constant 12 : index
    %c16 = arith.constant 16 : index
    %c24 = arith.constant 24 : index
    %c4096 = arith.constant 4096 : index

    %f0 = arith.constant 0.0 : f32
    %f015 = arith.constant 0.15 : f32
    %f05 = arith.constant 0.5 : f32
    %f09 = arith.constant 0.9 : f32
    %f098 = arith.constant 0.98 : f32
    %f1 = arith.constant 1.0 : f32
    %f15 = arith.constant 3.0 : f32
    %seed0 = arith.constant 20261010 : i32

    %sf = scf.for %i = %c0 to %c4096 step %c1 iter_args(%st = %seed0) -> (i32) {
      %sn, %u = func.call @init_rand(%st) : (i32) -> (i32, f32)
      %v = arith.mulf %u, %f015 : f32
      memref.store %v, %w[%i] : memref<4096xf32>
      scf.yield %sn : i32
    }

    // Zero all biases cleanly
    %c96 = arith.constant 96 : index
    %c144 = arith.constant 144 : index
    %c256 = arith.constant 256 : index
    %c320 = arith.constant 320 : index
    %c496 = arith.constant 496 : index
    %c664 = arith.constant 664 : index
    %c968 = arith.constant 968 : index
    %c1136 = arith.constant 1136 : index
    %c1142 = arith.constant 1142 : index
    %c1792 = arith.constant 1792 : index
    %c1872 = arith.constant 1872 : index
    %c1968 = arith.constant 1968 : index
    %c2004 = arith.constant 2004 : index
    %c2144 = arith.constant 2144 : index
    %c2224 = arith.constant 2224 : index
    %c2228 = arith.constant 2228 : index
    %c2496 = arith.constant 2496 : index
    %c4032 = arith.constant 4032 : index
    %c4064 = arith.constant 4064 : index
    %c4065 = arith.constant 4065 : index
    %c4066 = arith.constant 4066 : index

    scf.for %i = %c0 to %c16 step %c1 {
      %a = arith.addi %c96, %i : index
      %b = arith.addi %c256, %i : index
      %c = arith.addi %c1792, %i : index
      %d = arith.addi %c2144, %i : index
      memref.store %f0, %w[%a] : memref<4096xf32>
      memref.store %f0, %w[%b] : memref<4096xf32>
      memref.store %f0, %w[%c] : memref<4096xf32>
      memref.store %f0, %w[%d] : memref<4096xf32>
    }
    scf.for %i = %c0 to %c24 step %c1 {
      %a = arith.addi %c496, %i : index
      %b = arith.addi %c968, %i : index
      memref.store %f0, %w[%a] : memref<4096xf32>
      memref.store %f0, %w[%b] : memref<4096xf32>
    }
    scf.for %i = %c0 to %c12 step %c1 {
      %a = arith.addi %c1968, %i : index
      memref.store %f0, %w[%a] : memref<4096xf32>
    }
    scf.for %i = %c0 to %c6 step %c1 {
      %a = arith.addi %c664, %i : index
      %b = arith.addi %c1136, %i : index
      memref.store %f0, %w[%a] : memref<4096xf32>
      memref.store %f0, %w[%b] : memref<4096xf32>
    }
    scf.for %i = %c0 to %c4 step %c1 {
      %a = arith.addi %c1872, %i : index
      %b = arith.addi %c2224, %i : index
      memref.store %f0, %w[%a] : memref<4096xf32>
      memref.store %f0, %w[%b] : memref<4096xf32>
    }
    scf.for %i = %c0 to %c3 step %c1 {
      %a = arith.addi %c320, %i : index
      memref.store %f0, %w[%a] : memref<4096xf32>
    }
    scf.for %i = %c0 to %c2 step %c1 {
      %a = arith.addi %c144, %i : index
      %b = arith.addi %c2004, %i : index
      memref.store %f0, %w[%a] : memref<4096xf32>
      memref.store %f0, %w[%b] : memref<4096xf32>
    }

    // Initialize Video Dec skip Ws[6x11] (1142..1207): identity on S2[0..5] for fast initial convergence
    scf.for %o = %c0 to %c6 step %c1 {
      %o11 = arith.muli %o, %c11 : index
      %rb  = arith.addi %c1142, %o11 : index
      scf.for %c = %c0 to %c11 step %c1 {
        %wi = arith.addi %rb, %c : index
        %eq = arith.cmpi eq, %o, %c : index
        %vl = arith.select %eq, %f05, %f0 : f32
        memref.store %vl, %w[%wi] : memref<4096xf32>
      }
    }
    // Initialize Audio Dec skip Ws[4x6] (2228..2251): identity on S2[0..3]
    scf.for %o = %c0 to %c4 step %c1 {
      %o6 = arith.muli %o, %c6 : index
      %rb = arith.addi %c2228, %o6 : index
      scf.for %c = %c0 to %c6 step %c1 {
        %wi = arith.addi %rb, %c : index
        %eq = arith.cmpi eq, %o, %c : index
        %vl = arith.select %eq, %f05, %f0 : f32
        memref.store %vl, %w[%wi] : memref<4096xf32>
      }
    }

    // Initialize Residual GRU (1216..1496): Wp = 0.98*I, bu = 1.5, Wh/Uh = 0, alpha_s1/s0 = 0.9
    %c1216 = arith.constant 1216 : index
    %c280  = arith.constant 280 : index
    scf.for %k = %c0 to %c280 step %c1 {
      %idx = arith.addi %c1216, %k : index
      memref.store %f0, %w[%idx] : memref<4096xf32>
    }
    %c1288 = arith.constant 1288 : index
    %c1366 = arith.constant 1366 : index
    %c1450 = arith.constant 1450 : index
    scf.for %i = %c0 to %c6 step %c1 {
      %iu = arith.addi %c1288, %i : index
      %ir = arith.addi %c1366, %i : index
      memref.store %f15, %w[%iu] : memref<4096xf32>
      memref.store %f05, %w[%ir] : memref<4096xf32>
      %i6 = arith.muli %i, %c6 : index
      %ii = arith.addi %i6, %i : index
      %ip = arith.addi %c1450, %ii : index
      memref.store %f098, %w[%ip] : memref<4096xf32>
    }
    %c1492 = arith.constant 1492 : index
    %c5    = arith.constant 5 : index
    scf.for %k = %c0 to %c5 step %c1 {
      %idx = arith.addi %c1492, %k : index
      memref.store %f09, %w[%idx] : memref<4096xf32>
    }

    // Initialize Bidirectional Cross-Modal FiLM (2496..2615) to 0 (identity until trained)
    %c120 = arith.constant 120 : index
    scf.for %k = %c0 to %c120 step %c1 {
      %idx = arith.addi %c2496, %k : index
      memref.store %f0, %w[%idx] : memref<4096xf32>
    }

    // Initialize Neural Entropy MLP P_psi (3968..4066)
    scf.for %k = %c0 to %c8 step %c1 {
      %bi = arith.addi %c4032, %k : index
      memref.store %f0, %w[%bi] : memref<4096xf32>
    }
    memref.store %f0,  %w[%c4064] : memref<4096xf32> // mu bias = 0
    memref.store %f05, %w[%c4065] : memref<4096xf32> // sigma bias = 0.5
    memref.store %f0,  %w[%c4066] : memref<4096xf32> // occ_logit bias = 0
    return
  }

  // Helper: sample exact 4x4 S1 quad mean at clamped (y1, x1)
  func.func private @sample_q1_mean(
      %y_in: memref<1073741824xi8>, %u_in: memref<1073741824xi8>, %v_in: memref<1073741824xi8>,
      %y1: index, %x1: index, %pwi: index, %uwi: index, %out6: memref<6xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f025 = arith.constant 0.25 : f32
    %finv128 = arith.constant 0.0078125 : f32
    scf.for %c = %c0 to %c6 step %c1 { memref.store %f0, %out6[%c] : memref<6xf32> }
    %uy0 = arith.muli %y1, %c2 : index
    %ux0 = arith.muli %x1, %c2 : index
    %py0 = arith.muli %y1, %c4 : index
    %px0 = arith.muli %x1, %c4 : index
    scf.for %dy = %c0 to %c2 step %c1 {
      %uy = arith.addi %uy0, %dy : index
      %ur = arith.muli %uy, %uwi : index
      %dy2 = arith.muli %dy, %c2 : index
      %yy0 = arith.addi %py0, %dy2 : index
      %yy1 = arith.addi %yy0, %c1 : index
      %yr0 = arith.muli %yy0, %pwi : index
      %yr1 = arith.muli %yy1, %pwi : index
      scf.for %dx = %c0 to %c2 step %c1 {
        %ux = arith.addi %ux0, %dx : index
        %ui = arith.addi %ur, %ux : index
        %dx2 = arith.muli %dx, %c2 : index
        %xx0 = arith.addi %px0, %dx2 : index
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
        %s00 = arith.subf %m00, %f1 : f32
        %s01 = arith.subf %m01, %f1 : f32
        %s10 = arith.subf %m10, %f1 : f32
        %s11 = arith.subf %m11, %f1 : f32
        %su  = arith.subf %mu,  %f1 : f32
        %sv  = arith.subf %mv,  %f1 : f32
        %o0 = memref.load %out6[%c0] : memref<6xf32>
        %o1 = memref.load %out6[%c1] : memref<6xf32>
        %o2 = memref.load %out6[%c2] : memref<6xf32>
        %o3 = memref.load %out6[%c3] : memref<6xf32>
        %o4 = memref.load %out6[%c4] : memref<6xf32>
        %o5 = memref.load %out6[%c5] : memref<6xf32>
        %p0 = arith.mulf %s00, %f025 : f32
        %p1 = arith.mulf %s01, %f025 : f32
        %p2 = arith.mulf %s10, %f025 : f32
        %p3 = arith.mulf %s11, %f025 : f32
        %p4 = arith.mulf %su,  %f025 : f32
        %p5 = arith.mulf %sv,  %f025 : f32
        %r0 = arith.addf %o0, %p0 : f32
        %r1 = arith.addf %o1, %p1 : f32
        %r2 = arith.addf %o2, %p2 : f32
        %r3 = arith.addf %o3, %p3 : f32
        %r4 = arith.addf %o4, %p4 : f32
        %r5 = arith.addf %o5, %p5 : f32
        memref.store %r0, %out6[%c0] : memref<6xf32>
        memref.store %r1, %out6[%c1] : memref<6xf32>
        memref.store %r2, %out6[%c2] : memref<6xf32>
        memref.store %r3, %out6[%c3] : memref<6xf32>
        memref.store %r4, %out6[%c4] : memref<6xf32>
        memref.store %r5, %out6[%c5] : memref<6xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 2. Full-Frame 3-Scale Video Neural Encoder Strip (rows [ly_s .. ly_e) at S2)
  //    Directly encodes full resolution planar RGB into:
  //      z2_out[lh*lw*6]     (H/8 x W/8, 6 ch)
  //      z1_out[2*lh*2*lw*3] (H/4 x W/4, 3 ch)
  //      z0_out[4*lh*4*lw*2] (H/2 x W/2, 2 ch)
  // ---------------------------------------------------------------------------
  func.func @aaa10_video_enc_strip(
      %y_in: memref<1073741824xi8>,
      %u_in: memref<1073741824xi8>,
      %v_in: memref<1073741824xi8>,
      %w: memref<4096xf32>,
      %z2_out: memref<1073741824xf32>,
      %z1_out: memref<1073741824xf32>,
      %z0_out: memref<1073741824xf32>,
      %pw: i64, %ph: i64, %ly_s: i64, %ly_e: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c8 = arith.constant 8 : index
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

    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f025 = arith.constant 0.25 : f32
    %finv128 = arith.constant 0.0078125 : f32

    %pwi = arith.index_cast %pw : i64 to index
    %phi = arith.index_cast %ph : i64 to index
    %uwi = arith.divui %pwi, %c2 : index
    %w1  = arith.divui %pwi, %c4 : index
    %h1  = arith.divui %phi, %c4 : index
    %w2  = arith.divui %pwi, %c8 : index
    %lys = arith.index_cast %ly_s : i64 to index
    %lye = arith.index_cast %ly_e : i64 to index

    // Hoisted L1 scratch buffers (ZERO allocations inside loops!)
    %q0_all = memref.alloca() : memref<96xf32> // 4x4 of 6-dim S0 quads
    %q1     = memref.alloca() : memref<24xf32> // 2x2 of 6-dim S1 averages
    %q2     = memref.alloca() : memref<6xf32>  // 6-dim S2 average
    %q1_nb  = memref.alloca() : memref<6xf32>  // neighbor S1 for continuous bilinear S0 residual
    %q1_bl  = memref.alloca() : memref<6xf32>  // exact centered-bilinear S1 prediction at (uy, ux)
    %h16    = memref.alloca() : memref<16xf32>
    %h24    = memref.alloca() : memref<24xf32>

    scf.for %ly = %lys to %lye step %c1 {
      %py0 = arith.muli %ly, %c8 : index
      %uy0 = arith.muli %ly, %c4 : index
      %y1b = arith.muli %ly, %c2 : index
      %r2  = arith.muli %ly, %w2 : index

      scf.for %lx = %c0 to %w2 step %c1 {
        %px0 = arith.muli %lx, %c8 : index
        %ux0 = arith.muli %lx, %c4 : index
        %x1b = arith.muli %lx, %c2 : index

        // Zero S1 & S2 accumulators
        scf.for %k = %c0 to %c24 step %c1 { memref.store %f0, %q1[%k] : memref<24xf32> }
        scf.for %k = %c0 to %c6  step %c1 { memref.store %f0, %q2[%k] : memref<6xf32> }

        // 1. Scale 0 (4x4 quads at H/2 x W/2) + accumulate S1 (2x2)
        scf.for %sy = %c0 to %c4 step %c1 {
          %uy = arith.addi %uy0, %sy : index
          %ur = arith.muli %uy, %uwi : index
          %sy2 = arith.muli %sy, %c2 : index
          %yy0 = arith.addi %py0, %sy2 : index
          %yy1 = arith.addi %yy0, %c1 : index
          %yr0 = arith.muli %yy0, %pwi : index
          %yr1 = arith.muli %yy1, %pwi : index
          %q1y = arith.divui %sy, %c2 : index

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

            %n00 = arith.subf %m00, %f1 : f32
            %n01 = arith.subf %m01, %f1 : f32
            %n10 = arith.subf %m10, %f1 : f32
            %n11 = arith.subf %m11, %f1 : f32
            %nu  = arith.subf %mu,  %f1 : f32
            %nv  = arith.subf %mv,  %f1 : f32

            %s4y = arith.muli %sy, %c4 : index
            %qp0 = arith.addi %s4y, %sx : index
            %qbo = arith.muli %qp0, %c6 : index
            %qo1 = arith.addi %qbo, %c1 : index
            %qo2 = arith.addi %qbo, %c2 : index
            %qo3 = arith.addi %qbo, %c3 : index
            %qo4 = arith.addi %qbo, %c4 : index
            %qo5 = arith.addi %qbo, %c5 : index
            memref.store %n00, %q0_all[%qbo] : memref<96xf32>
            memref.store %n01, %q0_all[%qo1] : memref<96xf32>
            memref.store %n10, %q0_all[%qo2] : memref<96xf32>
            memref.store %n11, %q0_all[%qo3] : memref<96xf32>
            memref.store %nu,  %q0_all[%qo4] : memref<96xf32>
            memref.store %nv,  %q0_all[%qo5] : memref<96xf32>

            // Accumulate into S1 quadrant (q1y, q1x)
            %q1x = arith.divui %sx, %c2 : index
            %q1p0 = arith.muli %q1y, %c2 : index
            %q1p  = arith.addi %q1p0, %q1x : index
            %q1o  = arith.muli %q1p, %c6 : index
            scf.for %c = %c0 to %c6 step %c1 {
              %qi = arith.addi %q1o, %c : index
              %si = arith.addi %qbo, %c : index
              %ov = memref.load %q1[%qi] : memref<24xf32>
              %iv = memref.load %q0_all[%si] : memref<96xf32>
              %sv = arith.mulf %iv, %f025 : f32
              %nv2 = arith.addf %ov, %sv : f32
              memref.store %nv2, %q1[%qi] : memref<24xf32>
            }
          }
        }

        // Accumulate S2 (mean of 4 S1 quadrants) before residual centering
        scf.for %q1p = %c0 to %c4 step %c1 {
          %qo = arith.muli %q1p, %c6 : index
          scf.for %c = %c0 to %c6 step %c1 {
            %qi = arith.addi %qo, %c : index
            %iv = memref.load %q1[%qi] : memref<24xf32>
            %ov = memref.load %q2[%c]  : memref<6xf32>
            %sv = arith.mulf %iv, %f025 : f32
            %nv2 = arith.addf %ov, %sv : f32
            memref.store %nv2, %q2[%c] : memref<6xf32>
          }
        }

        // 1b. Scale 0 Fine Residual Encoder MLP (6 -> 16 -> 2) on Continuous Centered-Bilinear (q0 - bilinear(q1))
        %f075 = arith.constant 0.75 : f32
        %h1m1 = arith.subi %h1, %c1 : index
        %w1m1 = arith.subi %w1, %c1 : index
        scf.for %sy = %c0 to %c4 step %c1 {
          %uy = arith.addi %uy0, %sy : index
          %ur = arith.muli %uy, %uwi : index
          %q1y = arith.divui %sy, %c2 : index
          %y1_cur = arith.addi %y1b, %q1y : index
          %sy_lo = arith.remui %sy, %c2 : index
          %is_top = arith.cmpi eq, %sy_lo, %c0 : index
          %y1_p = arith.cmpi ugt, %y1_cur, %c0 : index
          %y1_m = arith.subi %y1_cur, %c1 : index
          %y1_prev = arith.select %y1_p, %y1_m, %c0 : index
          %y1_n = arith.cmpi ult, %y1_cur, %h1m1 : index
          %y1_a = arith.addi %y1_cur, %c1 : index
          %y1_next = arith.select %y1_n, %y1_a, %h1m1 : index
          %y1_nbr = arith.select %is_top, %y1_prev, %y1_next : index
          %s4y = arith.muli %sy, %c4 : index
          scf.for %sx = %c0 to %c4 step %c1 {
            %ux = arith.addi %ux0, %sx : index
            %ui = arith.addi %ur, %ux : index
            %qp0 = arith.addi %s4y, %sx : index
            %qbo = arith.muli %qp0, %c6 : index
            %q1x = arith.divui %sx, %c2 : index
            %x1_cur = arith.addi %x1b, %q1x : index
            %sx_lo = arith.remui %sx, %c2 : index
            %is_lft = arith.cmpi eq, %sx_lo, %c0 : index
            %x1_p = arith.cmpi ugt, %x1_cur, %c0 : index
            %x1_m = arith.subi %x1_cur, %c1 : index
            %x1_prev = arith.select %x1_p, %x1_m, %c0 : index
            %x1_n = arith.cmpi ult, %x1_cur, %w1m1 : index
            %x1_a = arith.addi %x1_cur, %c1 : index
            %x1_next = arith.select %x1_n, %x1_a, %w1m1 : index
            %x1_nbr = arith.select %is_lft, %x1_prev, %x1_next : index

            %q1p0 = arith.muli %q1y, %c2 : index
            %q1p  = arith.addi %q1p0, %q1x : index
            %q1o  = arith.muli %q1p, %c6 : index
            // Exact centered-bilinear q1 prediction: 0.5625*q1(y1,x1) + 0.1875*q1(y1,xn) + 0.1875*q1(yn,x1) + 0.0625*q1(yn,xn)
            %f5625 = arith.constant 0.5625 : f32
            %f1875 = arith.constant 0.1875 : f32
            %f0625 = arith.constant 0.0625 : f32
            scf.for %c = %c0 to %c6 step %c1 {
              %mi = arith.addi %q1o, %c : index
              %v00 = memref.load %q1[%mi] : memref<24xf32>
              %p00 = arith.mulf %v00, %f5625 : f32
              memref.store %p00, %q1_bl[%c] : memref<6xf32>
            }
            func.call @sample_q1_mean(%y_in, %u_in, %v_in, %y1_cur, %x1_nbr, %pwi, %uwi, %q1_nb) : (memref<1073741824xi8>, memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, memref<6xf32>) -> ()
            scf.for %c = %c0 to %c6 step %c1 {
              %ov = memref.load %q1_bl[%c] : memref<6xf32>
              %nv = memref.load %q1_nb[%c] : memref<6xf32>
              %pr = arith.mulf %nv, %f1875 : f32
              %sm = arith.addf %ov, %pr : f32
              memref.store %sm, %q1_bl[%c] : memref<6xf32>
            }
            func.call @sample_q1_mean(%y_in, %u_in, %v_in, %y1_nbr, %x1_cur, %pwi, %uwi, %q1_nb) : (memref<1073741824xi8>, memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, memref<6xf32>) -> ()
            scf.for %c = %c0 to %c6 step %c1 {
              %ov = memref.load %q1_bl[%c] : memref<6xf32>
              %nv = memref.load %q1_nb[%c] : memref<6xf32>
              %pr = arith.mulf %nv, %f1875 : f32
              %sm = arith.addf %ov, %pr : f32
              memref.store %sm, %q1_bl[%c] : memref<6xf32>
            }
            func.call @sample_q1_mean(%y_in, %u_in, %v_in, %y1_nbr, %x1_nbr, %pwi, %uwi, %q1_nb) : (memref<1073741824xi8>, memref<1073741824xi8>, memref<1073741824xi8>, index, index, index, index, memref<6xf32>) -> ()
            scf.for %c = %c0 to %c6 step %c1 {
              %ov = memref.load %q1_bl[%c] : memref<6xf32>
              %nv = memref.load %q1_nb[%c] : memref<6xf32>
              %pr = arith.mulf %nv, %f0625 : f32
              %sm = arith.addf %ov, %pr : f32
              memref.store %sm, %q1_bl[%c] : memref<6xf32>
            }

            scf.for %o = %c0 to %c16 step %c1 {
              %bi = arith.addi %c96, %o : index
              %bval = memref.load %w[%bi] : memref<4096xf32>
              %wb = arith.muli %o, %c6 : index
              %acc = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bval) -> (f32) {
                %wi = arith.addi %wb, %c : index
                %si = arith.addi %qbo, %c : index
                %wv = memref.load %w[%wi] : memref<4096xf32>
                %v0 = memref.load %q0_all[%si] : memref<96xf32>
                %v1 = memref.load %q1_bl[%c]   : memref<6xf32>
                %iv = arith.subf %v0, %v1 : f32
                %pr = arith.mulf %wv, %iv : f32
                %ns = arith.addf %s, %pr : f32
                scf.yield %ns : f32
              }
              %ao = func.call @silu_r(%acc) : (f32) -> f32
              memref.store %ao, %h16[%o] : memref<16xf32>
            }
            %z0_off = arith.muli %ui, %c2 : index
            scf.for %o = %c0 to %c2 step %c1 {
              %bi = arith.addi %c144, %o : index
              %bval = memref.load %w[%bi] : memref<4096xf32>
              %o16 = arith.muli %o, %c16 : index
              %wb = arith.addi %c112, %o16 : index
              %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bval) -> (f32) {
                %wi = arith.addi %wb, %c : index
                %wv = memref.load %w[%wi] : memref<4096xf32>
                %iv = memref.load %h16[%c] : memref<16xf32>
                %pr = arith.mulf %wv, %iv : f32
                %ns = arith.addf %s, %pr : f32
                scf.yield %ns : f32
              }
              %dst = arith.addi %z0_off, %o : index
              memref.store %acc, %z0_out[%dst] : memref<1073741824xf32>
            }
          }
        }

        // 2. Scale 1 Mid Residual Encoder MLP (2x2 mid tokens at H/4 x W/4, 3 ch) on (q1 - q2_mean)
        scf.for %q1y = %c0 to %c2 step %c1 {
          %y1 = arith.addi %y1b, %q1y : index
          %r1 = arith.muli %y1, %w1 : index
          scf.for %q1x = %c0 to %c2 step %c1 {
            %x1 = arith.addi %x1b, %q1x : index
            %p1 = arith.addi %r1, %x1 : index
            %z1_off = arith.muli %p1, %c3 : index
            %qp0 = arith.muli %q1y, %c2 : index
            %qp  = arith.addi %qp0, %q1x : index
            %qo  = arith.muli %qp, %c6 : index

            // Scale-1 Mid Encoder MLP (6 -> 16 -> 3) on zero-mean (q1 - q2)
            scf.for %o = %c0 to %c16 step %c1 {
              %bi = arith.addi %c256, %o : index
              %bval = memref.load %w[%bi] : memref<4096xf32>
              %o6 = arith.muli %o, %c6 : index
              %wb = arith.addi %c160, %o6 : index
              %acc = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bval) -> (f32) {
                %wi = arith.addi %wb, %c : index
                %qi = arith.addi %qo, %c : index
                %wv = memref.load %w[%wi] : memref<4096xf32>
                %v1 = memref.load %q1[%qi] : memref<24xf32>
                %v2 = memref.load %q2[%c]  : memref<6xf32>
                %iv = arith.subf %v1, %v2  : f32
                %pr = arith.mulf %wv, %iv : f32
                %ns = arith.addf %s, %pr : f32
                scf.yield %ns : f32
              }
              %ao = func.call @silu_r(%acc) : (f32) -> f32
              memref.store %ao, %h16[%o] : memref<16xf32>
            }
            scf.for %o = %c0 to %c3 step %c1 {
              %bi = arith.addi %c320, %o : index
              %bval = memref.load %w[%bi] : memref<4096xf32>
              %o16 = arith.muli %o, %c16 : index
              %wb = arith.addi %c272, %o16 : index
              %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bval) -> (f32) {
                %wi = arith.addi %wb, %c : index
                %wv = memref.load %w[%wi] : memref<4096xf32>
                %iv = memref.load %h16[%c] : memref<16xf32>
                %pr = arith.mulf %wv, %iv : f32
                %ns = arith.addf %s, %pr : f32
                scf.yield %ns : f32
              }
              %dst = arith.addi %z1_off, %o : index
              memref.store %acc, %z1_out[%dst] : memref<1073741824xf32>
            }
          }
        }

        // 3. Scale 2 (Coarse token at H/8 x W/8, 6 ch: 6 -> 24 -> 6)
        %p2 = arith.addi %r2, %lx : index
        %z2_off = arith.muli %p2, %c6 : index
        scf.for %o = %c0 to %c24 step %c1 {
          %bi = arith.addi %c496, %o : index
          %bval = memref.load %w[%bi] : memref<4096xf32>
          %o6 = arith.muli %o, %c6 : index
          %wb = arith.addi %c352, %o6 : index
          %acc = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bval) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %q2[%c] : memref<6xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @silu_r(%acc) : (f32) -> f32
          memref.store %ao, %h24[%o] : memref<24xf32>
        }
        scf.for %o = %c0 to %c6 step %c1 {
          %bi = arith.addi %c664, %o : index
          %bval = memref.load %w[%bi] : memref<4096xf32>
          %o24 = arith.muli %o, %c24 : index
          %wb = arith.addi %c520, %o24 : index
          %acc = scf.for %c = %c0 to %c24 step %c1 iter_args(%s = %bval) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %h24[%c] : memref<24xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %dst = arith.addi %z2_off, %o : index
          %visual = arith.constant false
          %feature = func.call @analysis_edge(%acc, %w, %o, %visual) : (f32, memref<4096xf32>, index, i1) -> f32
          memref.store %feature, %z2_out[%dst] : memref<1073741824xf32>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 3. Global Nonlinear Summary Pool (for Bidirectional Cross-Modal FiLM)
  // ---------------------------------------------------------------------------
  func.func @aaa10_pool_summary(
      %z_in: memref<1073741824xf32>,
      %n_tok: i64, %ch: i64,
      %g_out: memref<8xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1_i64 = arith.constant 1 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %nt = arith.index_cast %n_tok : i64 to index
    %nc = arith.index_cast %ch : i64 to index
    %ntf0 = arith.sitofp %n_tok : i64 to f32
    %ntf  = arith.maximumf %ntf0, %f1 : f32
    %inv  = arith.divf %f1, %ntf : f32

    scf.for %c = %c0 to %nc step %c1 {
      %sum = scf.for %t = %c0 to %nt step %c1 iter_args(%a = %f0) -> (f32) {
        %o0 = arith.muli %t, %nc : index
        %oi = arith.addi %o0, %c : index
        %v  = memref.load %z_in[%oi] : memref<1073741824xf32>
        %na = arith.addf %a, %v : f32
        scf.yield %na : f32
      }
      %m = arith.mulf %sum, %inv : f32
      %s = func.call @tanh_r(%m) : (f32) -> f32
      memref.store %s, %g_out[%c] : memref<8xf32>
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 4. Scale-2 Coarse Bottleneck: A->V FiLM + Residual GRU (6 ch) + Quantize
  // ---------------------------------------------------------------------------
  func.func @aaa10_gru_enc_s2(
      %z_in: memref<1073741824xf32>,
      %g_a: memref<8xf32>,
      %h_prev: memref<1073741824xf32>,
      %h_next: memref<1073741824xf32>,
      %q_out: memref<1073741824xi16>,
      %w: memref<4096xf32>,
      %t_s: i64, %t_e: i64, %qstep: f32, %is_key: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c1216 = arith.constant 1216 : index
    %c1252 = arith.constant 1252 : index
    %c1288 = arith.constant 1288 : index
    %c1294 = arith.constant 1294 : index
    %c1330 = arith.constant 1330 : index
    %c1366 = arith.constant 1366 : index
    %c1372 = arith.constant 1372 : index
    %c1408 = arith.constant 1408 : index
    %c1444 = arith.constant 1444 : index
    %c1450 = arith.constant 1450 : index
    %c1486 = arith.constant 1486 : index
    %c2496 = arith.constant 2496 : index
    %c2520 = arith.constant 2520 : index
    %c2526 = arith.constant 2526 : index
    %c2550 = arith.constant 2550 : index
    %c0_64 = arith.constant 0 : i64

    %f0 = arith.constant 0.0 : f32
    %f01 = arith.constant 0.1 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %fminq = arith.constant -2047.0 : f32
    %fmaxq = arith.constant 2047.0 : f32
    %fmins = arith.constant 1.0e-04 : f32
    %qs = arith.maximumf %qstep, %fmins : f32
    %inv_qs = arith.divf %f1, %qs : f32

    %ts = arith.index_cast %t_s : i64 to index
    %te = arith.index_cast %t_e : i64 to index
    %key_b = arith.cmpi ne, %is_key, %c0_64 : i64

    %gam = memref.alloca() : memref<6xf32>
    %bet = memref.alloca() : memref<6xf32>
    %hp  = memref.alloca() : memref<6xf32>
    %zh  = memref.alloca() : memref<6xf32>
    %rg  = memref.alloca() : memref<6xf32>

    // Compute A->V Cross-Modal FiLM (gamma, beta) once per frame strip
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
      %gt = func.call @tanh_r(%gv) : (f32) -> f32
      %bt = func.call @tanh_r(%bv) : (f32) -> f32
      %g1 = arith.addf %f1, %gt : f32
      memref.store %g1, %gam[%o] : memref<6xf32>
      memref.store %bt, %bet[%o] : memref<6xf32>
    }

    scf.for %t = %ts to %te step %c1 {
      %off = arith.muli %t, %c6 : index
      scf.for %c = %c0 to %c6 step %c1 {
        %hv = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %hi = arith.addi %off, %c : index
          %v  = memref.load %h_prev[%hi] : memref<1073741824xf32>
          scf.yield %v : f32
        }
        memref.store %hv, %hp[%c] : memref<6xf32>
      }

      // FiLM modulation + GRU prediction + residual quantization
      scf.for %o = %c0 to %c6 step %c1 {
        %zi = arith.addi %off, %o : index
        %z0 = memref.load %z_in[%zi] : memref<1073741824xf32>
        %g1 = memref.load %gam[%o] : memref<6xf32>
        %b1 = memref.load %bet[%o] : memref<6xf32>
        %zm = arith.mulf %z0, %g1 : f32
        %zt = arith.addf %zm, %b1 : f32

        %zpred = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %bpi = arith.addi %c1486, %o : index
          %bpv = memref.load %w[%bpi] : memref<4096xf32>
          %o6  = arith.muli %o, %c6 : index
          %wpb = arith.addi %c1450, %o6 : index
          %zp  = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bpv) -> (f32) {
            %wi = arith.addi %wpb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %hv = memref.load %hp[%c] : memref<6xf32>
            %pr = arith.mulf %wv, %hv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          scf.yield %zp : f32
        }
        %res = arith.subf %zt, %zpred : f32
        %sc  = arith.mulf %res, %inv_qs : f32
        %c1f = arith.maximumf %sc, %fminq : f32
        // A wider zero interval reduces small recurrent corrections in S2.
        %bounded = arith.minimumf %c1f, %fmaxq : f32
        %absq = math.absf %bounded : f32
        %deadzone = arith.constant 0.75 : f32
        %small = arith.cmpf olt, %absq, %deadzone : f32
        %c2f = arith.select %small, %f0, %bounded : f32
        %neg = arith.cmpf olt, %c2f, %f0 : f32
        %rb  = arith.select %neg, %fn05, %f05 : f32
        %rn  = arith.addf %c2f, %rb : f32
        %qi32 = arith.fptosi %rn : f32 to i32
        %qi16 = arith.trunci %qi32 : i32 to i16
        memref.store %qi16, %q_out[%zi] : memref<1073741824xi16>

        %qf = arith.sitofp %qi32 : i32 to f32
        %dq = arith.mulf %qf, %qs : f32
        %zhat = arith.addf %zpred, %dq : f32
        memref.store %zhat, %zh[%o] : memref<6xf32>
      }

      // Residual GRU hidden state update -> h_next
      scf.for %o = %c0 to %c6 step %c1 {
        %o6 = arith.muli %o, %c6 : index
        %wrb = arith.addi %c1294, %o6 : index
        %urb = arith.addi %c1330, %o6 : index
        %bri = arith.addi %c1366, %o : index
        %brv = memref.load %w[%bri] : memref<4096xf32>
        %ra = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %brv) -> (f32) {
          %wi = arith.addi %wrb, %c : index
          %ui = arith.addi %urb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %uv = memref.load %w[%ui] : memref<4096xf32>
          %zv = memref.load %zh[%c] : memref<6xf32>
          %hv = memref.load %hp[%c] : memref<6xf32>
          %p1 = arith.mulf %wv, %zv : f32
          %p2 = arith.mulf %uv, %hv : f32
          %ps = arith.addf %p1, %p2 : f32
          %ns = arith.addf %s, %ps : f32
          scf.yield %ns : f32
        }
        %rv = func.call @sigmoid_r(%ra) : (f32) -> f32
        %hv0 = memref.load %hp[%o] : memref<6xf32>
        %rh = arith.mulf %rv, %hv0 : f32
        memref.store %rh, %rg[%o] : memref<6xf32>
      }
      scf.for %o = %c0 to %c6 step %c1 {
        %o6 = arith.muli %o, %c6 : index
        %wub = arith.addi %c1216, %o6 : index
        %uub = arith.addi %c1252, %o6 : index
        %bui = arith.addi %c1288, %o : index
        %buv = memref.load %w[%bui] : memref<4096xf32>
        %whb = arith.addi %c1372, %o6 : index
        %uhb = arith.addi %c1408, %o6 : index
        %bhi = arith.addi %c1444, %o : index
        %bhv = memref.load %w[%bhi] : memref<4096xf32>
        %ua, %ha = scf.for %c = %c0 to %c6 step %c1 iter_args(%su = %buv, %sh = %bhv) -> (f32, f32) {
          %wui = arith.addi %wub, %c : index
          %uui = arith.addi %uub, %c : index
          %whi = arith.addi %whb, %c : index
          %uhi = arith.addi %uhb, %c : index
          %wuv = memref.load %w[%wui] : memref<4096xf32>
          %uuv = memref.load %w[%uui] : memref<4096xf32>
          %whv = memref.load %w[%whi] : memref<4096xf32>
          %uhv = memref.load %w[%uhi] : memref<4096xf32>
          %zv  = memref.load %zh[%c] : memref<6xf32>
          %hv  = memref.load %hp[%c] : memref<6xf32>
          %rhv = memref.load %rg[%c] : memref<6xf32>
          %pu1 = arith.mulf %wuv, %zv : f32
          %pu2 = arith.mulf %uuv, %hv : f32
          %su1 = arith.addf %su, %pu1 : f32
          %sun = arith.addf %su1, %pu2 : f32
          %ph1 = arith.mulf %whv, %zv : f32
          %ph2 = arith.mulf %uhv, %rhv : f32
          %sh1 = arith.addf %sh, %ph1 : f32
          %shn = arith.addf %sh1, %ph2 : f32
          scf.yield %sun, %shn : f32, f32
        }
        %ut = func.call @sigmoid_r(%ua) : (f32) -> f32
        %ht_nl = func.call @tanh_r(%ha) : (f32) -> f32
        %ht_d = arith.mulf %ht_nl, %f01 : f32
        %zh0 = memref.load %zh[%o] : memref<6xf32>
        %ht  = arith.addf %zh0, %ht_d : f32
        %omu = arith.subf %f1, %ut : f32
        %hp0 = memref.load %hp[%o] : memref<6xf32>
        %t1  = arith.mulf %omu, %hp0 : f32
        %t2  = arith.mulf %ut, %ht : f32
        %hn_p = arith.addf %t1, %t2 : f32
        %hn  = arith.select %key_b, %zh0, %hn_p : f32
        %zi  = arith.addi %off, %o : index
        memref.store %hn, %h_next[%zi] : memref<1073741824xf32>
      }
    }
    return
  }

  // Exact matching Scale-2 Decoder GRU (q_in -> z2_hat + h_next)
  func.func @aaa10_gru_dec_s2(
      %q_in: memref<1073741824xi16>,
      %h_prev: memref<1073741824xf32>,
      %h_next: memref<1073741824xf32>,
      %z_out: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %t_s: i64, %t_e: i64, %qstep: f32, %is_key: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c6 = arith.constant 6 : index
    %c1216 = arith.constant 1216 : index
    %c1252 = arith.constant 1252 : index
    %c1288 = arith.constant 1288 : index
    %c1294 = arith.constant 1294 : index
    %c1330 = arith.constant 1330 : index
    %c1366 = arith.constant 1366 : index
    %c1372 = arith.constant 1372 : index
    %c1408 = arith.constant 1408 : index
    %c1444 = arith.constant 1444 : index
    %c1450 = arith.constant 1450 : index
    %c1486 = arith.constant 1486 : index
    %c0_64 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f32
    %f01 = arith.constant 0.1 : f32
    %f1 = arith.constant 1.0 : f32

    %ts = arith.index_cast %t_s : i64 to index
    %te = arith.index_cast %t_e : i64 to index
    %key_b = arith.cmpi ne, %is_key, %c0_64 : i64

    %hp = memref.alloca() : memref<6xf32>
    %zh = memref.alloca() : memref<6xf32>
    %rg = memref.alloca() : memref<6xf32>

    scf.for %t = %ts to %te step %c1 {
      %off = arith.muli %t, %c6 : index
      scf.for %c = %c0 to %c6 step %c1 {
        %hv = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %hi = arith.addi %off, %c : index
          %v  = memref.load %h_prev[%hi] : memref<1073741824xf32>
          scf.yield %v : f32
        }
        memref.store %hv, %hp[%c] : memref<6xf32>
      }
      scf.for %o = %c0 to %c6 step %c1 {
        %zpred = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %bpi = arith.addi %c1486, %o : index
          %bpv = memref.load %w[%bpi] : memref<4096xf32>
          %o6  = arith.muli %o, %c6 : index
          %wpb = arith.addi %c1450, %o6 : index
          %zp  = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %bpv) -> (f32) {
            %wi = arith.addi %wpb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %hv = memref.load %hp[%c] : memref<6xf32>
            %pr = arith.mulf %wv, %hv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          scf.yield %zp : f32
        }
        %zi = arith.addi %off, %o : index
        %qi16 = memref.load %q_in[%zi] : memref<1073741824xi16>
        %qi32 = arith.extsi %qi16 : i16 to i32
        %qf   = arith.sitofp %qi32 : i32 to f32
        %dq   = arith.mulf %qf, %qstep : f32
        %zhat = arith.addf %zpred, %dq : f32
        memref.store %zhat, %zh[%o] : memref<6xf32>
        memref.store %zhat, %z_out[%zi] : memref<1073741824xf32>
      }
      scf.for %o = %c0 to %c6 step %c1 {
        %o6 = arith.muli %o, %c6 : index
        %wrb = arith.addi %c1294, %o6 : index
        %urb = arith.addi %c1330, %o6 : index
        %bri = arith.addi %c1366, %o : index
        %brv = memref.load %w[%bri] : memref<4096xf32>
        %ra = scf.for %c = %c0 to %c6 step %c1 iter_args(%s = %brv) -> (f32) {
          %wi = arith.addi %wrb, %c : index
          %ui = arith.addi %urb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %uv = memref.load %w[%ui] : memref<4096xf32>
          %zv = memref.load %zh[%c] : memref<6xf32>
          %hv = memref.load %hp[%c] : memref<6xf32>
          %p1 = arith.mulf %wv, %zv : f32
          %p2 = arith.mulf %uv, %hv : f32
          %ps = arith.addf %p1, %p2 : f32
          %ns = arith.addf %s, %ps : f32
          scf.yield %ns : f32
        }
        %rv = func.call @sigmoid_r(%ra) : (f32) -> f32
        %hv0 = memref.load %hp[%o] : memref<6xf32>
        %rh = arith.mulf %rv, %hv0 : f32
        memref.store %rh, %rg[%o] : memref<6xf32>
      }
      scf.for %o = %c0 to %c6 step %c1 {
        %o6 = arith.muli %o, %c6 : index
        %wub = arith.addi %c1216, %o6 : index
        %uub = arith.addi %c1252, %o6 : index
        %bui = arith.addi %c1288, %o : index
        %buv = memref.load %w[%bui] : memref<4096xf32>
        %whb = arith.addi %c1372, %o6 : index
        %uhb = arith.addi %c1408, %o6 : index
        %bhi = arith.addi %c1444, %o : index
        %bhv = memref.load %w[%bhi] : memref<4096xf32>
        %ua, %ha = scf.for %c = %c0 to %c6 step %c1 iter_args(%su = %buv, %sh = %bhv) -> (f32, f32) {
          %wui = arith.addi %wub, %c : index
          %uui = arith.addi %uub, %c : index
          %whi = arith.addi %whb, %c : index
          %uhi = arith.addi %uhb, %c : index
          %wuv = memref.load %w[%wui] : memref<4096xf32>
          %uuv = memref.load %w[%uui] : memref<4096xf32>
          %whv = memref.load %w[%whi] : memref<4096xf32>
          %uhv = memref.load %w[%uhi] : memref<4096xf32>
          %zv  = memref.load %zh[%c] : memref<6xf32>
          %hv  = memref.load %hp[%c] : memref<6xf32>
          %rhv = memref.load %rg[%c] : memref<6xf32>
          %pu1 = arith.mulf %wuv, %zv : f32
          %pu2 = arith.mulf %uuv, %hv : f32
          %su1 = arith.addf %su, %pu1 : f32
          %sun = arith.addf %su1, %pu2 : f32
          %ph1 = arith.mulf %whv, %zv : f32
          %ph2 = arith.mulf %uhv, %rhv : f32
          %sh1 = arith.addf %sh, %ph1 : f32
          %shn = arith.addf %sh1, %ph2 : f32
          scf.yield %sun, %shn : f32, f32
        }
        %ut = func.call @sigmoid_r(%ua) : (f32) -> f32
        %ht_nl = func.call @tanh_r(%ha) : (f32) -> f32
        %ht_d = arith.mulf %ht_nl, %f01 : f32
        %zh0 = memref.load %zh[%o] : memref<6xf32>
        %ht  = arith.addf %zh0, %ht_d : f32
        %omu = arith.subf %f1, %ut : f32
        %hp0 = memref.load %hp[%o] : memref<6xf32>
        %t1  = arith.mulf %omu, %hp0 : f32
        %t2  = arith.mulf %ut, %ht : f32
        %hn_p = arith.addf %t1, %t2 : f32
        %hn  = arith.select %key_b, %zh0, %hn_p : f32
        %zi  = arith.addi %off, %o : index
        memref.store %hn, %h_next[%zi] : memref<1073741824xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 5. Generic Temporal Residual Quantize / Dequantize for S1 (3ch) & S0 (2ch)
  //    Uses learned per-channel temporal decay alpha[ch] from w[alpha_off..].
  // ---------------------------------------------------------------------------
  func.func @aaa10_rec_quant_enc(
      %z_in: memref<1073741824xf32>,
      %z_prev: memref<1073741824xf32>,
      %z_next: memref<1073741824xf32>,
      %q_out: memref<1073741824xi16>,
      %w: memref<4096xf32>,
      %alpha_off: i64, %ch: i64,
      %t_s: i64, %t_e: i64, %qstep: f32, %is_key: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_64 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f1 = arith.constant 1.0 : f32
    %fminq = arith.constant -2047.0 : f32
    %fmaxq = arith.constant 2047.0 : f32
    %fmins = arith.constant 1.0e-04 : f32
    %qs = arith.maximumf %qstep, %fmins : f32
    %inv_qs = arith.divf %f1, %qs : f32

    %ao = arith.index_cast %alpha_off : i64 to index
    %nc = arith.index_cast %ch : i64 to index
    %ts = arith.index_cast %t_s : i64 to index
    %te = arith.index_cast %t_e : i64 to index
    %key_b = arith.cmpi ne, %is_key, %c0_64 : i64

    scf.for %t = %ts to %te step %c1 {
      %base = arith.muli %t, %nc : index
      scf.for %c = %c0 to %nc step %c1 {
        %zi = arith.addi %base, %c : index
        %zt = memref.load %z_in[%zi] : memref<1073741824xf32>
        %ai = arith.addi %ao, %c : index
        %al = memref.load %w[%ai] : memref<4096xf32>
        %zp = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %pv = memref.load %z_prev[%zi] : memref<1073741824xf32>
          %pr = arith.mulf %al, %pv : f32
          scf.yield %pr : f32
        }
        %res = arith.subf %zt, %zp : f32
        %sc  = arith.mulf %res, %inv_qs : f32
        %c1f = arith.maximumf %sc, %fminq : f32
        %c2f = arith.minimumf %c1f, %fmaxq : f32
        %neg = arith.cmpf olt, %c2f, %f0 : f32
        %rb  = arith.select %neg, %fn05, %f05 : f32
        %rn  = arith.addf %c2f, %rb : f32
        %qi32 = arith.fptosi %rn : f32 to i32
        %qi16 = arith.trunci %qi32 : i32 to i16
        memref.store %qi16, %q_out[%zi] : memref<1073741824xi16>
        %qf = arith.sitofp %qi32 : i32 to f32
        %dq = arith.mulf %qf, %qs : f32
        %zh = arith.addf %zp, %dq : f32
        memref.store %zh, %z_next[%zi] : memref<1073741824xf32>
      }
    }
    return
  }

  func.func @aaa10_rec_quant_dec(
      %q_in: memref<1073741824xi16>,
      %z_prev: memref<1073741824xf32>,
      %z_next: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %alpha_off: i64, %ch: i64,
      %t_s: i64, %t_e: i64, %qstep: f32, %is_key: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_64 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f32
    %ao = arith.index_cast %alpha_off : i64 to index
    %nc = arith.index_cast %ch : i64 to index
    %ts = arith.index_cast %t_s : i64 to index
    %te = arith.index_cast %t_e : i64 to index
    %key_b = arith.cmpi ne, %is_key, %c0_64 : i64

    scf.for %t = %ts to %te step %c1 {
      %base = arith.muli %t, %nc : index
      scf.for %c = %c0 to %nc step %c1 {
        %zi = arith.addi %base, %c : index
        %ai = arith.addi %ao, %c : index
        %al = memref.load %w[%ai] : memref<4096xf32>
        %zp = scf.if %key_b -> (f32) {
          scf.yield %f0 : f32
        } else {
          %pv = memref.load %z_prev[%zi] : memref<1073741824xf32>
          %pr = arith.mulf %al, %pv : f32
          scf.yield %pr : f32
        }
        %qi16 = memref.load %q_in[%zi] : memref<1073741824xi16>
        %qi32 = arith.extsi %qi16 : i16 to i32
        %qf   = arith.sitofp %qi32 : i32 to f32
        %dq   = arith.mulf %qf, %qstep : f32
        %zh   = arith.addf %zp, %dq : f32
        memref.store %zh, %z_next[%zi] : memref<1073741824xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 6. Full-Frame 3-Scale Nonlinear Video Synthesis Decoder Strip (D^V_phi)
  //    Synthesizes every 2x2 quad [Y00,Y01,Y10,Y11,U,V] via 11->24->6+skip MLP!
  //    Full Nyquist spatial bandwidth, zero block edges, ~68 MACs/pixel!
  // ---------------------------------------------------------------------------
  func.func @aaa10_video_dec_strip(
      %z2_in: memref<1073741824xf32>,
      %z1_in: memref<1073741824xf32>,
      %z0_in: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %y_out: memref<1073741824xi8>,
      %u_out: memref<1073741824xi8>,
      %v_out: memref<1073741824xi8>,
      %pw: i64, %ph: i64, %ly_s: i64, %ly_e: i64) {
    %off = arith.constant false
    %no_loss = arith.constant 0.0 : f32
    %mom = memref.alloca() : memref<15xf64>
    %coef = memref.alloca() : memref<9xf32>
    func.call @video_synthesis(%z2_in, %z1_in, %z0_in, %w, %y_out, %u_out, %v_out, %pw, %ph, %ly_s, %ly_e, %off, %w, %no_loss, %no_loss, %off, %mom, %coef) : (memref<1073741824xf32>, memref<1073741824xf32>, memref<1073741824xf32>, memref<4096xf32>, memref<1073741824xi8>, memref<1073741824xi8>, memref<1073741824xi8>, i64, i64, i64, i64, i1, memref<4096xf32>, f32, f32, i1, memref<15xf64>, memref<9xf32>) -> ()
    return
  }

  // Count exact RGB endpoints over a complete plane. They carry no
  // information about contrast beyond the representable range.
  func.func private @endpoint_count(%plane: memref<1073741824xi8>, %size: i64) -> i64 {
    %n = arith.index_cast %size : i64 to index
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %init = arith.constant 0 : i64
    %inc = arith.constant 1 : i8
    %two = arith.constant 2 : i8
    %count = scf.for %i = %zero to %n step %one iter_args(%acc = %init) -> i64 {
      %x = memref.load %plane[%i] : memref<1073741824xi8>
      %next = arith.addi %x, %inc : i8
      %rail = arith.cmpi ult, %next, %two : i8
      %hit = arith.extui %rail : i1 to i64
      %total = arith.addi %acc, %hit : i64
      scf.yield %total : i64
    }
    return %count : i64
  }

  // Keep robust sample supervision alone when at least a quarter of
  // channel values are saturated. Global correlation can then reward
  // separation of clipped regions at the expense of midtone detail.
  func.func @aaa_rgb_support(%g: memref<1073741824xi8>, %b: memref<1073741824xi8>,
      %r: memref<1073741824xi8>, %n: i64) -> i1 {
    %ng = func.call @endpoint_count(%g, %n) : (memref<1073741824xi8>, i64) -> i64
    %nb = func.call @endpoint_count(%b, %n) : (memref<1073741824xi8>, i64) -> i64
    %nr = func.call @endpoint_count(%r, %n) : (memref<1073741824xi8>, i64) -> i64
    %gb = arith.addi %ng, %nb : i64
    %hits = arith.addi %gb, %nr : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %total = arith.muli %n, %three : i64
    %scaled = arith.muli %hits, %four : i64
    %ok = arith.cmpi ult, %scaled, %total : i64
    return %ok : i1
  }

  // Accumulate sufficient statistics across a complete native color plane.
  // The four lanes are existing synthesis outputs. Each sample contributes once.
  func.func private @plane_stats(%p: vector<4xf32>, %t: vector<4xf32>, %s: memref<15xf64>, %base: index) {
    %pred = arith.extf %p : vector<4xf32> to vector<4xf64>
    %ref = arith.extf %t : vector<4xf32> to vector<4xf64>
    %pp = arith.mulf %pred, %pred : vector<4xf64>
    %tt = arith.mulf %ref, %ref : vector<4xf64>
    %pt = arith.mulf %pred, %ref : vector<4xf64>
    %c0 = arith.constant 0 : index
    %idx0 = arith.addi %base, %c0 : index
    %sum0 = vector.reduction <add>, %pred : vector<4xf64> into f64
    %old0 = memref.load %s[%idx0] : memref<15xf64>
    %next0 = arith.addf %old0, %sum0 : f64
    memref.store %next0, %s[%idx0] : memref<15xf64>
    %c1 = arith.constant 1 : index
    %idx1 = arith.addi %base, %c1 : index
    %sum1 = vector.reduction <add>, %ref : vector<4xf64> into f64
    %old1 = memref.load %s[%idx1] : memref<15xf64>
    %next1 = arith.addf %old1, %sum1 : f64
    memref.store %next1, %s[%idx1] : memref<15xf64>
    %c2 = arith.constant 2 : index
    %idx2 = arith.addi %base, %c2 : index
    %sum2 = vector.reduction <add>, %pp : vector<4xf64> into f64
    %old2 = memref.load %s[%idx2] : memref<15xf64>
    %next2 = arith.addf %old2, %sum2 : f64
    memref.store %next2, %s[%idx2] : memref<15xf64>
    %c3 = arith.constant 3 : index
    %idx3 = arith.addi %base, %c3 : index
    %sum3 = vector.reduction <add>, %tt : vector<4xf64> into f64
    %old3 = memref.load %s[%idx3] : memref<15xf64>
    %next3 = arith.addf %old3, %sum3 : f64
    memref.store %next3, %s[%idx3] : memref<15xf64>
    %c4 = arith.constant 4 : index
    %idx4 = arith.addi %base, %c4 : index
    %sum4 = vector.reduction <add>, %pt : vector<4xf64> into f64
    %old4 = memref.load %s[%idx4] : memref<15xf64>
    %next4 = arith.addf %old4, %sum4 : f64
    memref.store %next4, %s[%idx4] : memref<15xf64>
    return
  }

  // Minimize -lambda * Vt * cov(p,t) / sqrt(Vp * Vt) with population
  // moments and a 1/64 variance floor added to each variance. Return the
  // gradient times the sample count as a*p + b*t + d for each RGB plane.
  // Scaling by target variance attenuates low contrast gradients.
  func.func @aaa_rgb_coefficients(%s: memref<15xf64>, %out: memref<9xf32>, %n: i64,
      %corrWeight: f64) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %four = arith.constant 4 : index
    %five = arith.constant 5 : index
    %unit = arith.constant 1.0 : f64
    %eps = arith.constant 0.015625 : f64
    %size = arith.sitofp %n : i64 to f64
    %scale = arith.divf %unit, %size : f64
    scf.for %c = %zero to %three step %one {
      %base = arith.muli %c, %five : index
      %i0 = arith.addi %base, %zero : index
      %s0 = memref.load %s[%i0] : memref<15xf64>
      %mp = arith.mulf %s0, %scale : f64
      %i1 = arith.addi %base, %one : index
      %s1 = memref.load %s[%i1] : memref<15xf64>
      %mt = arith.mulf %s1, %scale : f64
      %i2 = arith.addi %base, %two : index
      %s2 = memref.load %s[%i2] : memref<15xf64>
      %pp = arith.mulf %s2, %scale : f64
      %i3 = arith.addi %base, %three : index
      %s3 = memref.load %s[%i3] : memref<15xf64>
      %tt = arith.mulf %s3, %scale : f64
      %i4 = arith.addi %base, %four : index
      %s4 = memref.load %s[%i4] : memref<15xf64>
      %pt = arith.mulf %s4, %scale : f64
      %p2 = arith.mulf %mp, %mp : f64
      %t2 = arith.mulf %mt, %mt : f64
      %cross = arith.mulf %mp, %mt : f64
      %pc = arith.subf %pp, %p2 : f64
      %tc = arith.subf %tt, %t2 : f64
      %cov = arith.subf %pt, %cross : f64
      %vp = arith.addf %pc, %eps : f64
      %vt = arith.addf %tc, %eps : f64
      %relative = arith.divf %vt, %vp : f64
      %r = math.sqrt %relative : f64
      %ratio = arith.divf %cov, %vp : f64
      %corr = arith.mulf %corrWeight, %r : f64
      %a = arith.mulf %corr, %ratio : f64
      %b = arith.negf %corr : f64
      %ap = arith.mulf %a, %mp : f64
      %bt = arith.mulf %b, %mt : f64
      %ab = arith.addf %ap, %bt : f64
      %d = arith.negf %ab : f64
      %start = arith.muli %c, %three : index
      %f0 = arith.truncf %a : f64 to f32
      %o0 = arith.addi %start, %zero : index
      memref.store %f0, %out[%o0] : memref<9xf32>
      %f1 = arith.truncf %b : f64 to f32
      %o1 = arith.addi %start, %one : index
      memref.store %f1, %out[%o1] : memref<9xf32>
      %f2 = arith.truncf %d : f64 to f32
      %o2 = arith.addi %start, %two : index
      memref.store %f2, %out[%o2] : memref<9xf32>
    }
    return
  }

  func.func private @plane_grad(%p: vector<4xf32>, %t: vector<4xf32>, %out: memref<9xf32>, %base: index) -> vector<4xf32> {
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %i1 = arith.addi %base, %one : index
    %i2 = arith.addi %base, %two : index
    %a = memref.load %out[%base] : memref<9xf32>
    %b = memref.load %out[%i1] : memref<9xf32>
    %d = memref.load %out[%i2] : memref<9xf32>
    %av = vector.broadcast %a : f32 to vector<4xf32>
    %bv = vector.broadcast %b : f32 to vector<4xf32>
    %dv = vector.broadcast %d : f32 to vector<4xf32>
    %ap = arith.mulf %av, %p : vector<4xf32>
    %bt = arith.mulf %bv, %t : vector<4xf32>
    %ab = arith.addf %ap, %bt : vector<4xf32>
    %g = arith.addf %ab, %dv : vector<4xf32>
    return %g : vector<4xf32>
  }



  // Backpropagate through the native synthesis on selected complete
  // frames. The encoder supplies the actual quantized decoder inputs.
  func.func @aaa10_video_gradient(%z2: memref<1073741824xf32>, %z1: memref<1073741824xf32>,
      %z0: memref<1073741824xf32>, %w: memref<4096xf32>, %y: memref<1073741824xi8>,
      %u: memref<1073741824xi8>, %v: memref<1073741824xi8>, %pw: i64, %ph: i64, %grad: memref<4096xf32>, %density: f32) {
    // With less than two nominal bits per coarse activation, retain
    // quadratic supervision to avoid suppressing rare, large responses.
    %cutoff = arith.constant 0.25 : f32
    %none = arith.constant 0.0 : f32
    // Keep the robust contribution smaller while green weights are tied.
    %one = arith.constant 1.0 : f32
    %light = arith.constant 0.125 : f32
    %full = arith.constant 0.5 : f32
    %tied = arith.cmpf olt, %density, %one : f32
    %strength = arith.select %tied, %light, %full : f32
    %enough = arith.cmpf oge, %density, %cutoff : f32
    %weight = arith.select %enough, %strength, %none : f32
    // Compensate for contrast lost to sparse quantization in the loss
    // only. Use the larger gain where full feedback is active but the
    // synthesis knots have not entered the fast learning band.
    %belowFast = arith.cmpf olt, %density, %full : f32
    %strong = arith.andi %enough, %belowFast : i1
    // Sparse gradients use longer KAN momentum. Compensate more in
    // the slower knot band and taper the target for the faster band.
    %slowGain = arith.constant 1.25 : f32
    %fastGain = arith.constant 0.625 : f32
    %sparseGain = arith.select %strong, %slowGain, %fastGain : f32
    %sparseChain = arith.andi %enough, %tied : i1
    %gain = arith.select %sparseChain, %sparseGain, %full : f32
    // Keep the original targets in the second sparse reference band.
    %ultra = arith.cmpf olt, %density, %light : f32
    %enabled = arith.ori %ultra, %enough : i1
    %contrast = arith.select %enabled, %gain, %none : f32
    %on = arith.constant true
    %zero = arith.constant 0 : i64
    %eight = arith.constant 8 : i64
    %rows = arith.divui %ph, %eight : i64
    %mom = memref.alloca() : memref<15xf64>
    %coef = memref.alloca() : memref<9xf32>
    %idx0 = arith.constant 0 : index
    %reset = arith.constant dense<0.0> : vector<15xf64>
    vector.store %reset, %mom[%idx0] : memref<15xf64>, vector<15xf64>
    %off = arith.constant false
    %pixels = arith.muli %pw, %ph : i64
    %support = func.call @aaa_rgb_support(%y, %u, %v, %pixels) : (memref<1073741824xi8>, memref<1073741824xi8>, memref<1073741824xi8>, i64) -> i1
    scf.if %support {
      %corrWeight = arith.constant 0.5 : f64
      // Observe the same frozen reconstruction before backpropagation.
      func.call @video_synthesis(%z2, %z1, %z0, %w, %y, %u, %v, %pw, %ph, %zero, %rows, %on, %grad, %none, %none, %on, %mom, %coef) : (memref<1073741824xf32>, memref<1073741824xf32>, memref<1073741824xf32>, memref<4096xf32>, memref<1073741824xi8>, memref<1073741824xi8>, memref<1073741824xi8>, i64, i64, i64, i64, i1, memref<4096xf32>, f32, f32, i1, memref<15xf64>, memref<9xf32>) -> ()
      func.call @aaa_rgb_coefficients(%mom, %coef, %pixels, %corrWeight) : (memref<15xf64>, memref<9xf32>, i64, f64) -> ()
    } else {
      %empty = arith.constant dense<0.0> : vector<9xf32>
      vector.store %empty, %coef[%idx0] : memref<9xf32>, vector<9xf32>
    }
    func.call @video_synthesis(%z2, %z1, %z0, %w, %y, %u, %v, %pw, %ph, %zero, %rows, %on, %grad, %weight, %contrast, %off, %mom, %coef) : (memref<1073741824xf32>, memref<1073741824xf32>, memref<1073741824xf32>, memref<4096xf32>, memref<1073741824xi8>, memref<1073741824xi8>, memref<1073741824xi8>, i64, i64, i64, i64, i1, memref<4096xf32>, f32, f32, i1, memref<15xf64>, memref<9xf32>) -> ()
    return
  }

  // Compute the channel mean in the same units as the RGB loss.
  func.func private @rgb_mean(%plane: memref<1073741824xi8>, %size: i64) -> f32 {
    %n = arith.index_cast %size : i64 to index
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %init = arith.constant 0 : i64
    %sum = scf.for %i = %zero to %n step %one iter_args(%acc = %init) -> i64 {
      %x = memref.load %plane[%i] : memref<1073741824xi8>
      %wide = arith.extui %x : i8 to i64
      %total = arith.addi %acc, %wide : i64
      scf.yield %total : i64
    }
    %mid = arith.constant 128 : i64
    %scale = arith.muli %size, %mid : i64
    %centered = arith.subi %sum, %scale : i64
    %num = arith.sitofp %centered : i64 to f32
    %den = arith.sitofp %scale : i64 to f32
    %mean = arith.divf %num, %den : f32
    return %mean : f32
  }

  func.func private @video_synthesis(%z2_in: memref<1073741824xf32>, %z1_in: memref<1073741824xf32>,
      %z0_in: memref<1073741824xf32>, %w: memref<4096xf32>, %y_out: memref<1073741824xi8>,
      %u_out: memref<1073741824xi8>, %v_out: memref<1073741824xi8>,
      %pw: i64, %ph: i64, %ly_s: i64, %ly_e: i64, %fit: i1, %grad: memref<4096xf32>, %loss_weight: f32, %contrast: f32,
      %collect: i1, %mom: memref<15xf64>, %coef: memref<9xf32>) {
    %noGain = arith.constant 0.0 : f32
    %boost = arith.cmpf ogt, %contrast, %noGain : f32
    %measure = arith.andi %fit, %boost : i1
    %gm, %bm, %rm = scf.if %measure -> (f32, f32, f32) {
      %size = arith.muli %pw, %ph : i64
      %g = func.call @rgb_mean(%y_out, %size) : (memref<1073741824xi8>, i64) -> f32
      %b = func.call @rgb_mean(%u_out, %size) : (memref<1073741824xi8>, i64) -> f32
      %r = func.call @rgb_mean(%v_out, %size) : (memref<1073741824xi8>, i64) -> f32
      scf.yield %g, %b, %r : f32, f32, f32
    } else {
      %z = arith.constant 0.0 : f32
      scf.yield %z, %z, %z : f32, f32, f32
    }
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c8 = arith.constant 8 : index
    %c9 = arith.constant 9 : index
    %c11 = arith.constant 11 : index
    %c24 = arith.constant 24 : index
    %c704 = arith.constant 704 : index
    %c968 = arith.constant 968 : index
    %c992 = arith.constant 992 : index
    %c1136 = arith.constant 1136 : index
    %c1142 = arith.constant 1142 : index

    %f0 = arith.constant 0.0 : f32
    %f0125 = arith.constant 0.125 : f32
    %f025 = arith.constant 0.25 : f32
    %f0375 = arith.constant 0.375 : f32
    %f05 = arith.constant 0.5 : f32
    %f075 = arith.constant 0.75 : f32
    %f1 = arith.constant 1.0 : f32
    %f128 = arith.constant 128.0 : f32
    %f255 = arith.constant 255.0 : f32

    %pwi = arith.index_cast %pw : i64 to index
    %phi = arith.index_cast %ph : i64 to index
    %uwi = arith.divui %pwi, %c2 : index
    %w1  = arith.divui %pwi, %c4 : index
    %h1  = arith.divui %phi, %c4 : index
    %w2  = arith.divui %pwi, %c8 : index
    %h2  = arith.divui %phi, %c8 : index
    %w1m1 = arith.subi %w1, %c1 : index
    %h1m1 = arith.subi %h1, %c1 : index
    %w2m1 = arith.subi %w2, %c1 : index
    %h2m1 = arith.subi %h2, %c1 : index
    %lys = arith.index_cast %ly_s : i64 to index
    %lye = arith.index_cast %ly_e : i64 to index

    %in11 = memref.alloca() : memref<11xf32>
    %dx9  = memref.alloca() : memref<9xf32>
    %dy9  = memref.alloca() : memref<9xf32>
    %h24  = memref.alloca() : memref<24xf32>
    %out6 = memref.alloca() : memref<6xf32>
    %f00625_d = arith.constant 0.0625 : f32
    %fn00625_d = arith.constant -0.0625 : f32
    %f0125_d  = arith.constant 0.125 : f32
    %fn0125_d = arith.constant -0.125 : f32

    // Transpose once per worker invocation. SIMD lanes own independent
    // neurons so the reduction order of each dot product stays unchanged.
    %hidden = memref.alloca() : memref<264xf32>
    scf.for %c = %c0 to %c11 step %c1 {
      %dst = arith.muli %c, %c24 : index
      %src = arith.addi %c, %c704 : index
      scf.for %o = %c0 to %c24 step %c1 {
        %row = arith.muli %o, %c11 : index
        %wi = arith.addi %src, %row : index
        %di = arith.addi %dst, %o : index
        %v = memref.load %w[%wi] : memref<4096xf32>
        memref.store %v, %hidden[%di] : memref<264xf32>
      }
    }
    %output = memref.alloca() : memref<144xf32>
    scf.for %c = %c0 to %c24 step %c1 {
      %dst = arith.muli %c, %c6 : index
      %src = arith.addi %c, %c992 : index
      scf.for %o = %c0 to %c6 step %c1 {
        %row = arith.muli %o, %c24 : index
        %wi = arith.addi %src, %row : index
        %di = arith.addi %dst, %o : index
        %v = memref.load %w[%wi] : memref<4096xf32>
        memref.store %v, %output[%di] : memref<144xf32>
      }
    }
    %skip = memref.alloca() : memref<66xf32>
    scf.for %c = %c0 to %c11 step %c1 {
      %dst = arith.muli %c, %c6 : index
      %src = arith.addi %c, %c1142 : index
      scf.for %o = %c0 to %c6 step %c1 {
        %row = arith.muli %o, %c11 : index
        %wi = arith.addi %src, %row : index
        %di = arith.addi %dst, %o : index
        %v = memref.load %w[%wi] : memref<4096xf32>
        memref.store %v, %skip[%di] : memref<66xf32>
      }
    }
    %hb = vector.load %w[%c968] : memref<4096xf32>, vector<24xf32>
    %ob = vector.load %w[%c1136] : memref<4096xf32>, vector<6xf32>
    %marker = arith.constant 3455 : index
    %analysisBase = arith.constant 3400 : index
    %analysisEnd = arith.constant 3424 : index
    %kanBase = arith.constant 3456 : index
    %kanEnd = arith.constant 3600 : index
    %tag = memref.load %w[%marker] : memref<4096xf32>
    %magic = arith.constant -1234.5 : f32
    %kan = arith.cmpf oeq, %tag, %magic : f32
    %basis = memref.alloca() : memref<24xf32>
    %centered = memref.alloca() : memref<66xf32>
    %c1208 = arith.constant 1208 : index
    scf.if %fit {
      scf.if %kan {
        scf.for %i = %analysisBase to %analysisEnd step %c1 {
          memref.store %f0, %grad[%i] : memref<4096xf32>
        }
        scf.for %i = %kanBase to %kanEnd step %c1 {
          memref.store %f0, %grad[%i] : memref<4096xf32>
        }
      }
      scf.for %i = %c704 to %c1208 step %c1 {
        memref.store %f0, %grad[%i] : memref<4096xf32>
      }
    }
    %ones = arith.constant dense<1.0> : vector<24xf32>
    %half = arith.constant dense<0.5> : vector<24xf32>
    %ones6 = arith.constant dense<1.0> : vector<6xf32>
    %signX = arith.constant dense<[-1.0, 1.0, -1.0, 1.0, 0.0, 0.0]> : vector<6xf32>
    %signY = arith.constant dense<[-1.0, -1.0, 1.0, 1.0, 0.0, 0.0]> : vector<6xf32>
    scf.for %ly = %lys to %lye step %c1 {
      %is_ly0 = arith.cmpi eq, %ly, %c0 : index
      %lym1 = arith.subi %ly, %c1 : index
      %ly_p = arith.select %is_ly0, %c0, %lym1 : index
      %ly1  = arith.addi %ly, %c1 : index
      %ly_n = arith.minui %ly1, %h2m1 : index
      %r2c  = arith.muli %ly, %w2 : index
      %r2p  = arith.muli %ly_p, %w2 : index
      %r2n  = arith.muli %ly_n, %w2 : index
      %py0  = arith.muli %ly, %c8 : index
      %uy0  = arith.muli %ly, %c4 : index
      %y1b  = arith.muli %ly, %c2 : index

      scf.for %lx = %c0 to %w2 step %c1 {
        %is_lx0 = arith.cmpi eq, %lx, %c0 : index
        %lxm1 = arith.subi %lx, %c1 : index
        %lx_p = arith.select %is_lx0, %c0, %lxm1 : index
        %lx1  = arith.addi %lx, %c1 : index
        %lx_n = arith.minui %lx1, %w2m1 : index
        %px0  = arith.muli %lx, %c8 : index
        %ux0  = arith.muli %lx, %c4 : index
        %x1b  = arith.muli %lx, %c2 : index

        scf.for %sy = %c0 to %c4 step %c1 {
          %use_py2 = arith.cmpi ult, %sy, %c2 : index
          %r2_nb = arith.select %use_py2, %r2p, %r2n : index
          %sy_e0 = arith.cmpi eq, %sy, %c0 : index
          %sy_e3 = arith.cmpi eq, %sy, %c3 : index
          %sy_ou = arith.ori %sy_e0, %sy_e3 : i1
          %wy2   = arith.select %sy_ou, %f0375, %f0125 : f32
          %omy2  = arith.subf %f1, %wy2 : f32

          // Scale 1 centered bilinear indices
          %q1y = arith.divui %sy, %c2 : index
          %y1c = arith.addi %y1b, %q1y : index
          %sy_odd = arith.remui %sy, %c2 : index
          %use_py1 = arith.cmpi eq, %sy_odd, %c0 : index
          %is_y1_0 = arith.cmpi eq, %y1c, %c0 : index
          %y1m1 = arith.subi %y1c, %c1 : index
          %y1p  = arith.select %is_y1_0, %c0, %y1m1 : index
          %y1p1 = arith.addi %y1c, %c1 : index
          %y1n  = arith.minui %y1p1, %h1m1 : index
          %y1_nb = arith.select %use_py1, %y1p, %y1n : index
          %r1c   = arith.muli %y1c, %w1 : index
          %r1_nb = arith.muli %y1_nb, %w1 : index

          %uy = arith.addi %uy0, %sy : index
          %ur = arith.muli %uy, %uwi : index
          %sy2 = arith.muli %sy, %c2 : index
          %yy0 = arith.addi %py0, %sy2 : index
          %yy1 = arith.addi %yy0, %c1 : index
          %yr0 = arith.muli %yy0, %pwi : index
          %yr1 = arith.muli %yy1, %pwi : index

          scf.for %sx = %c0 to %c4 step %c1 {
            %use_px2 = arith.cmpi ult, %sx, %c2 : index
            %lx_nb = arith.select %use_px2, %lx_p, %lx_n : index
            %sx_e0 = arith.cmpi eq, %sx, %c0 : index
            %sx_e3 = arith.cmpi eq, %sx, %c3 : index
            %sx_ou = arith.ori %sx_e0, %sx_e3 : i1
            %wx2   = arith.select %sx_ou, %f0375, %f0125 : f32
            %omx2  = arith.subf %f1, %wx2 : f32

            %w2_00 = arith.mulf %omy2, %omx2 : f32
            %w2_01 = arith.mulf %omy2, %wx2  : f32
            %w2_10 = arith.mulf %wy2,  %omx2 : f32
            %w2_11 = arith.mulf %wy2,  %wx2  : f32
            %a2_00 = arith.addi %r2c,  %lx    : index
            %a2_01 = arith.addi %r2c,  %lx_nb : index
            %a2_10 = arith.addi %r2_nb, %lx    : index
            %a2_11 = arith.addi %r2_nb, %lx_nb : index
            %o2_00 = arith.muli %a2_00, %c6 : index
            %o2_01 = arith.muli %a2_01, %c6 : index
            %o2_10 = arith.muli %a2_10, %c6 : index
            %o2_11 = arith.muli %a2_11, %c6 : index

            %sx2_s = arith.select %use_px2, %fn00625_d, %f00625_d : f32
            %sy2_s = arith.select %use_py2, %fn00625_d, %f00625_d : f32
            scf.for %c = %c0 to %c6 step %c1 {
              %k00 = arith.addi %o2_00, %c : index
              %k01 = arith.addi %o2_01, %c : index
              %k10 = arith.addi %o2_10, %c : index
              %k11 = arith.addi %o2_11, %c : index
              %v00 = memref.load %z2_in[%k00] : memref<1073741824xf32>
              %v01 = memref.load %z2_in[%k01] : memref<1073741824xf32>
              %v10 = memref.load %z2_in[%k10] : memref<1073741824xf32>
              %v11 = memref.load %z2_in[%k11] : memref<1073741824xf32>
              %p00 = arith.mulf %v00, %w2_00 : f32
              %p01 = arith.mulf %v01, %w2_01 : f32
              %p10 = arith.mulf %v10, %w2_10 : f32
              %p11 = arith.mulf %v11, %w2_11 : f32
              %sa  = arith.addf %p00, %p01 : f32
              %sb  = arith.addf %p10, %p11 : f32
              %sc  = arith.addf %sa,  %sb  : f32
              memref.store %sc, %in11[%c] : memref<11xf32>
              // Exact sub-pixel continuous bilinear derivative (eliminates 2x2 staircasing!)
              %dx0 = arith.subf %v01, %v00 : f32
              %dx1 = arith.subf %v11, %v10 : f32
              %gx0 = arith.mulf %dx0, %omy2 : f32
              %gx1 = arith.mulf %dx1, %wy2  : f32
              %gxa = arith.addf %gx0, %gx1  : f32
              %gx  = arith.mulf %gxa, %sx2_s : f32
              %dy0 = arith.subf %v10, %v00 : f32
              %dy1 = arith.subf %v11, %v01 : f32
              %gy0 = arith.mulf %dy0, %omx2 : f32
              %gy1 = arith.mulf %dy1, %wx2  : f32
              %gya = arith.addf %gy0, %gy1  : f32
              %gy  = arith.mulf %gya, %sy2_s : f32
              memref.store %gx, %dx9[%c] : memref<9xf32>
              memref.store %gy, %dy9[%c] : memref<9xf32>
            }

            // Scale 1 centered bilinear interpolation (weights 0.75 / 0.25)
            %q1x = arith.divui %sx, %c2 : index
            %x1c = arith.addi %x1b, %q1x : index
            %sx_odd = arith.remui %sx, %c2 : index
            %use_px1 = arith.cmpi eq, %sx_odd, %c0 : index
            %is_x1_0 = arith.cmpi eq, %x1c, %c0 : index
            %x1m1 = arith.subi %x1c, %c1 : index
            %x1p  = arith.select %is_x1_0, %c0, %x1m1 : index
            %x1p1 = arith.addi %x1c, %c1 : index
            %x1n  = arith.minui %x1p1, %w1m1 : index
            %x1_nb = arith.select %use_px1, %x1p, %x1n : index
            %a1_00 = arith.addi %r1c,  %x1c   : index
            %a1_01 = arith.addi %r1c,  %x1_nb : index
            %a1_10 = arith.addi %r1_nb, %x1c   : index
            %a1_11 = arith.addi %r1_nb, %x1_nb : index
            %o1_00 = arith.muli %a1_00, %c3 : index
            %o1_01 = arith.muli %a1_01, %c3 : index
            %o1_10 = arith.muli %a1_10, %c3 : index
            %o1_11 = arith.muli %a1_11, %c3 : index
            %w1_00 = arith.mulf %f075, %f075 : f32
            %w1_01 = arith.mulf %f075, %f025 : f32
            %w1_11 = arith.mulf %f025, %f025 : f32

            %sx1_s = arith.select %use_px1, %fn0125_d, %f0125_d : f32
            %sy1_s = arith.select %use_py1, %fn0125_d, %f0125_d : f32
            scf.for %c = %c0 to %c3 step %c1 {
              %k00 = arith.addi %o1_00, %c : index
              %k01 = arith.addi %o1_01, %c : index
              %k10 = arith.addi %o1_10, %c : index
              %k11 = arith.addi %o1_11, %c : index
              %v00 = memref.load %z1_in[%k00] : memref<1073741824xf32>
              %v01 = memref.load %z1_in[%k01] : memref<1073741824xf32>
              %v10 = memref.load %z1_in[%k10] : memref<1073741824xf32>
              %v11 = memref.load %z1_in[%k11] : memref<1073741824xf32>
              %p00 = arith.mulf %v00, %w1_00 : f32
              %p01 = arith.mulf %v01, %w1_01 : f32
              %p10 = arith.mulf %v10, %w1_01 : f32
              %p11 = arith.mulf %v11, %w1_11 : f32
              %sa  = arith.addf %p00, %p01 : f32
              %sb  = arith.addf %p10, %p11 : f32
              %sc  = arith.addf %sa,  %sb  : f32
              %dst = arith.addi %c6, %c : index
              memref.store %sc, %in11[%dst] : memref<11xf32>
              %dx0 = arith.subf %v01, %v00 : f32
              %dx1 = arith.subf %v11, %v10 : f32
              %gx0 = arith.mulf %dx0, %f075 : f32
              %gx1 = arith.mulf %dx1, %f025 : f32
              %gxa = arith.addf %gx0, %gx1  : f32
              %gx  = arith.mulf %gxa, %sx1_s : f32
              %dy0 = arith.subf %v10, %v00 : f32
              %dy1 = arith.subf %v11, %v01 : f32
              %gy0 = arith.mulf %dy0, %f075 : f32
              %gy1 = arith.mulf %dy1, %f025 : f32
              %gya = arith.addf %gy0, %gy1  : f32
              %gy  = arith.mulf %gya, %sy1_s : f32
              memref.store %gx, %dx9[%dst] : memref<9xf32>
              memref.store %gy, %dy9[%dst] : memref<9xf32>
            }

            // Scale 0 fine latent (2 ch at exact quad ui)
            %ux = arith.addi %ux0, %sx : index
            %ui = arith.addi %ur, %ux : index
            %o0 = arith.muli %ui, %c2 : index
            %o01 = arith.addi %o0, %c1 : index
            %z0a = memref.load %z0_in[%o0]  : memref<1073741824xf32>
            %z0b = memref.load %z0_in[%o01] : memref<1073741824xf32>
            %c10 = arith.constant 10 : index
            memref.store %z0a, %in11[%c9]  : memref<11xf32>
            memref.store %z0b, %in11[%c10] : memref<11xf32>

            // Synthesis Decoder MLP (11 -> 24 -> 6 + linear skip)
            %hiddenSum = scf.for %c = %c0 to %c11 step %c1 iter_args(%s = %hb) -> (vector<24xf32>) {
              %wi = arith.muli %c, %c24 : index
              %wv = vector.load %hidden[%wi] : memref<264xf32>, vector<24xf32>
              %iv = memref.load %in11[%c] : memref<11xf32>
              %x = vector.broadcast %iv : f32 to vector<24xf32>
              %prod = arith.mulf %wv, %x : vector<24xf32>
              %next = arith.addf %s, %prod : vector<24xf32>
              scf.yield %next : vector<24xf32>
            }
            %absH = math.absf %hiddenSum : vector<24xf32>
            %denH = arith.addf %ones, %absH : vector<24xf32>
            %soft = arith.divf %hiddenSum, %denH : vector<24xf32>
            %shift = arith.addf %ones, %soft : vector<24xf32>
            %gate = arith.mulf %half, %shift : vector<24xf32>
            %act = arith.mulf %hiddenSum, %gate : vector<24xf32>
            vector.store %act, %h24[%c0] : memref<24xf32>, vector<24xf32>
            %outputSum = scf.for %c = %c0 to %c24 step %c1 iter_args(%s = %ob) -> (vector<6xf32>) {
              %wi = arith.muli %c, %c6 : index
              %wv = vector.load %output[%wi] : memref<144xf32>, vector<6xf32>
              %iv = memref.load %h24[%c] : memref<24xf32>
              %x = vector.broadcast %iv : f32 to vector<6xf32>
              %prod = arith.mulf %wv, %x : vector<6xf32>
              %next = arith.addf %s, %prod : vector<6xf32>
              scf.yield %next : vector<6xf32>
            }
            // Four green logits and two independent blue and red base logits.
            %sum6 = scf.for %c = %c0 to %c11 step %c1 iter_args(%s = %outputSum) -> (vector<6xf32>) {
              %wi = arith.muli %c, %c6 : index
              %wv = vector.load %skip[%wi] : memref<66xf32>, vector<6xf32>
              %iv = memref.load %in11[%c] : memref<11xf32>
              %x = vector.broadcast %iv : f32 to vector<6xf32>
              %coarse = arith.cmpi ult, %c, %c9 : index
              %center = scf.if %coarse -> (vector<6xf32>) {
                %dx = memref.load %dx9[%c] : memref<9xf32>
                %dy = memref.load %dy9[%c] : memref<9xf32>
                %vx = vector.broadcast %dx : f32 to vector<6xf32>
                %vy = vector.broadcast %dy : f32 to vector<6xf32>
                %tx = arith.mulf %signX, %vx : vector<6xf32>
                %ty = arith.mulf %signY, %vy : vector<6xf32>
                %delta = arith.addf %tx, %ty : vector<6xf32>
                %adjusted = arith.addf %x, %delta : vector<6xf32>
                scf.yield %adjusted : vector<6xf32>
              } else {
                scf.yield %x : vector<6xf32>
              }
              scf.if %fit {
                vector.store %center, %centered[%wi] : memref<66xf32>, vector<6xf32>
              }
              %prod = arith.mulf %wv, %center : vector<6xf32>
              %next = arith.addf %s, %prod : vector<6xf32>
              scf.yield %next : vector<6xf32>
            }
            // Residual KAN: one degree-one spline per coarse input and
            // output pair. Knots at -1, -0.25, 0, 0.25, 1, fixed zero
            // origin and constant tails. Basis values are shared across
            // outputs, but every edge learns its own four knot values.
            %logits = scf.if %kan -> (vector<6xf32>) {
              %fourK = arith.constant 4.0 : f32
              %threeK = arith.constant 3.0 : f32
              scf.for %j = %c0 to %c6 step %c1 {
                %v = memref.load %in11[%j] : memref<11xf32>
                %absK = math.absf %v : f32
                %lim = arith.minimumf %absK, %f1 : f32
                %u = arith.mulf %lim, %fourK : f32
                %d = arith.subf %u, %f1 : f32
                %t = arith.maximumf %d, %f0 : f32
                %outer = arith.divf %t, %threeK : f32
                %clip = arith.minimumf %u, %f1 : f32
                %inner = arith.subf %clip, %outer : f32
                %neg = arith.cmpf olt, %v, %f0 : f32
                %a = arith.select %neg, %outer, %f0 : f32
                %b = arith.select %neg, %inner, %f0 : f32
                %c = arith.select %neg, %f0, %inner : f32
                %e = arith.select %neg, %f0, %outer : f32
                %idx = arith.muli %j, %c4 : index
                %b1 = arith.addi %idx, %c1 : index
                %b2 = arith.addi %idx, %c2 : index
                %b3 = arith.addi %idx, %c3 : index
                memref.store %a, %basis[%idx] : memref<24xf32>
                memref.store %b, %basis[%b1] : memref<24xf32>
                memref.store %c, %basis[%b2] : memref<24xf32>
                memref.store %e, %basis[%b3] : memref<24xf32>
              }
              %sumK = scf.for %j = %c0 to %c24 step %c1 iter_args(%acc = %sum6) -> (vector<6xf32>) {
                %off = arith.muli %j, %c6 : index
                %idx = arith.addi %kanBase, %off : index
                %k = vector.load %w[%idx] : memref<4096xf32>, vector<6xf32>
                %val = memref.load %basis[%j] : memref<24xf32>
                %v = vector.broadcast %val : f32 to vector<6xf32>
                %part = arith.mulf %k, %v : vector<6xf32>
                %next = arith.addf %acc, %part : vector<6xf32>
                scf.yield %next : vector<6xf32>
              }
              scf.yield %sumK : vector<6xf32>
            } else {
              scf.yield %sum6 : vector<6xf32>
            }
            %abs6 = math.absf %logits : vector<6xf32>
            %den6 = arith.addf %ones6, %abs6 : vector<6xf32>
            %result = arith.divf %logits, %den6 : vector<6xf32>
            vector.store %result, %out6[%c0] : memref<6xf32>, vector<6xf32>

            // Shared spatial logits plus independent full resolution RGB heads.
            %sx2 = arith.muli %sx, %c2 : index
            %xx0 = arith.addi %px0, %sx2 : index
            %xx1 = arith.addi %xx0, %c1 : index
            %p0 = memref.load %out6[%c0] : memref<6xf32>
            %p1 = memref.load %out6[%c1] : memref<6xf32>
            %p2 = memref.load %out6[%c2] : memref<6xf32>
            %p3 = memref.load %out6[%c3] : memref<6xf32>
            %y00_a = arith.mulf %p0, %f128 : f32
            %y00_b = arith.addf %y00_a, %f128 : f32
            %y00_c = arith.addf %y00_b, %f05 : f32
            %y00_d = arith.maximumf %y00_c, %f0 : f32
            %y00_e = arith.minimumf %y00_d, %f255 : f32
            %y00_i = arith.fptosi %y00_e : f32 to i32
            %y00_8 = arith.trunci %y00_i : i32 to i8

            %y01_a = arith.mulf %p1, %f128 : f32
            %y01_b = arith.addf %y01_a, %f128 : f32
            %y01_c = arith.addf %y01_b, %f05 : f32
            %y01_d = arith.maximumf %y01_c, %f0 : f32
            %y01_e = arith.minimumf %y01_d, %f255 : f32
            %y01_i = arith.fptosi %y01_e : f32 to i32
            %y01_8 = arith.trunci %y01_i : i32 to i8

            %y10_a = arith.mulf %p2, %f128 : f32
            %y10_b = arith.addf %y10_a, %f128 : f32
            %y10_c = arith.addf %y10_b, %f05 : f32
            %y10_d = arith.maximumf %y10_c, %f0 : f32
            %y10_e = arith.minimumf %y10_d, %f255 : f32
            %y10_i = arith.fptosi %y10_e : f32 to i32
            %y10_8 = arith.trunci %y10_i : i32 to i8

            %y11_a = arith.mulf %p3, %f128 : f32
            %y11_b = arith.addf %y11_a, %f128 : f32
            %y11_c = arith.addf %y11_b, %f05 : f32
            %y11_d = arith.maximumf %y11_c, %f0 : f32
            %y11_e = arith.minimumf %y11_d, %f255 : f32
            %y11_i = arith.fptosi %y11_e : f32 to i32
            %y11_8 = arith.trunci %y11_i : i32 to i8

            %green = vector.shuffle %logits, %logits [0, 1, 2, 3] : vector<6xf32>, vector<6xf32>
            %sumG = vector.reduction <add>, %green : vector<4xf32> into f32
            %quarterRGB = arith.constant 0.25 : f32
            %meanG = arith.mulf %sumG, %quarterRGB : f32
            %baseG = vector.broadcast %meanG : f32 to vector<4xf32>
            %spatial = arith.subf %green, %baseG : vector<4xf32>
            %rgbOne = arith.constant dense<1.0> : vector<4xf32>
            %rgbScale = arith.constant dense<128.0> : vector<4xf32>
            %rgbRound = arith.constant dense<128.5> : vector<4xf32>
            %rgbZero = arith.constant dense<0.0> : vector<4xf32>
            %rgbMax = arith.constant dense<255.0> : vector<4xf32>
            %ubase = vector.shuffle %logits, %logits [4, 4, 4, 4] : vector<6xf32>, vector<6xf32>
            %ulogit = arith.addf %ubase, %spatial : vector<4xf32>
            %uabs = math.absf %ulogit : vector<4xf32>
            %uden = arith.addf %uabs, %rgbOne : vector<4xf32>
            %upred = arith.divf %ulogit, %uden : vector<4xf32>
            %uwide = arith.mulf %upred, %rgbScale : vector<4xf32>
            %uround = arith.addf %uwide, %rgbRound : vector<4xf32>
            %upos = arith.maximumf %uround, %rgbZero : vector<4xf32>
            %ubyte = arith.minimumf %upos, %rgbMax : vector<4xf32>
            %ubytes = arith.fptoui %ubyte : vector<4xf32> to vector<4xi8>
            %vbase = vector.shuffle %logits, %logits [5, 5, 5, 5] : vector<6xf32>, vector<6xf32>
            %vlogit = arith.addf %vbase, %spatial : vector<4xf32>
            %vabs = math.absf %vlogit : vector<4xf32>
            %vden = arith.addf %vabs, %rgbOne : vector<4xf32>
            %vpred = arith.divf %vlogit, %vden : vector<4xf32>
            %vwide = arith.mulf %vpred, %rgbScale : vector<4xf32>
            %vround = arith.addf %vwide, %rgbRound : vector<4xf32>
            %vpos = arith.maximumf %vround, %rgbZero : vector<4xf32>
            %vbyte = arith.minimumf %vpos, %rgbMax : vector<4xf32>
            %vbytes = arith.fptoui %vbyte : vector<4xf32> to vector<4xi8>
            %iy00 = arith.addi %yr0, %xx0 : index
            %iy01 = arith.addi %yr0, %xx1 : index
            %iy10 = arith.addi %yr1, %xx0 : index
            %iy11 = arith.addi %yr1, %xx1 : index
            scf.if %fit {
              %t0 = memref.load %y_out[%iy00] : memref<1073741824xi8>
              %t1 = memref.load %y_out[%iy01] : memref<1073741824xi8>
              %t2 = memref.load %y_out[%iy10] : memref<1073741824xi8>
              %t3 = memref.load %y_out[%iy11] : memref<1073741824xi8>
              %r0 = vector.broadcast %t0 : i8 to vector<6xi8>
              %r1 = vector.insert %t1, %r0[1] : i8 into vector<6xi8>
              %r2 = vector.insert %t2, %r1[2] : i8 into vector<6xi8>
              %r3 = vector.insert %t3, %r2[3] : i8 into vector<6xi8>
              %target = arith.uitofp %r3 : vector<6xi8> to vector<6xf32>
              %unit = arith.constant dense<0.0078125> : vector<6xf32>
              %scaled = arith.mulf %target, %unit : vector<6xf32>
              // Each target is t + contrast * (t - frame mean).
              // Do not round or clamp the floating point loss targets.
              %gtarget = arith.subf %scaled, %ones6 : vector<6xf32>
              %urow00 = vector.load %u_out[%iy00] : memref<1073741824xi8>, vector<2xi8>
              %urow10 = vector.load %u_out[%iy10] : memref<1073741824xi8>, vector<2xi8>
              %uraw = vector.shuffle %urow00, %urow10 [0, 1, 2, 3] : vector<2xi8>, vector<2xi8>
              %ufloat = arith.uitofp %uraw : vector<4xi8> to vector<4xf32>
              %uscaled = arith.divf %ufloat, %rgbScale : vector<4xf32>
              %btarget = arith.subf %uscaled, %rgbOne : vector<4xf32>
              %vrow00 = vector.load %v_out[%iy00] : memref<1073741824xi8>, vector<2xi8>
              %vrow10 = vector.load %v_out[%iy10] : memref<1073741824xi8>, vector<2xi8>
              %vraw = vector.shuffle %vrow00, %vrow10 [0, 1, 2, 3] : vector<2xi8>, vector<2xi8>
              %vfloat = arith.uitofp %vraw : vector<4xi8> to vector<4xf32>
              %vscaled = arith.divf %vfloat, %rgbScale : vector<4xf32>
              %rtarget = arith.subf %vscaled, %rgbOne : vector<4xf32>
              %gpred4 = vector.shuffle %result, %result [0, 1, 2, 3] : vector<6xf32>, vector<6xf32>
              %gt4 = vector.shuffle %gtarget, %gtarget [0, 1, 2, 3] : vector<6xf32>, vector<6xf32>
              scf.if %collect {
                %redStat = arith.constant 10 : index
                func.call @plane_stats(%gpred4, %gt4, %mom, %c0) : (vector<4xf32>, vector<4xf32>, memref<15xf64>, index) -> ()
                func.call @plane_stats(%upred, %btarget, %mom, %c5) : (vector<4xf32>, vector<4xf32>, memref<15xf64>, index) -> ()
                func.call @plane_stats(%vpred, %rtarget, %mom, %redStat) : (vector<4xf32>, vector<4xf32>, memref<15xf64>, index) -> ()
              } else {
                %gmu = vector.broadcast %gm : f32 to vector<6xf32>
                %gac = arith.subf %gtarget, %gmu : vector<6xf32>
                %ggain = vector.broadcast %contrast : f32 to vector<6xf32>
                %geffect = arith.mulf %gac, %ggain : vector<6xf32>
                %norm = arith.addf %gtarget, %geffect : vector<6xf32>
                %err = arith.subf %result, %norm : vector<6xf32>
                %abs = math.absf %result : vector<6xf32>
                %d = arith.subf %ones6, %abs : vector<6xf32>
                %der = arith.mulf %d, %d : vector<6xf32>
                // Charbonnier loss on normalized native reconstruction errors.
                %epsilon2 = arith.constant dense<0.00390625> : vector<6xf32>
                %err2 = arith.mulf %err, %err : vector<6xf32>
                %smooth = arith.addf %err2, %epsilon2 : vector<6xf32>
                %length = math.sqrt %smooth : vector<6xf32>
                %robust = arith.divf %err, %length : vector<6xf32>
                %gain = vector.broadcast %loss_weight : f32 to vector<6xf32>
                %term = arith.mulf %gain, %robust : vector<6xf32>
                %blend = arith.addf %err, %term : vector<6xf32>
                %extra0 = func.call @plane_grad(%gpred4, %gt4, %coef, %c0) : (vector<4xf32>, vector<4xf32>, memref<9xf32>, index) -> vector<4xf32>
                %extra1 = func.call @plane_grad(%upred, %btarget, %coef, %c3) : (vector<4xf32>, vector<4xf32>, memref<9xf32>, index) -> vector<4xf32>
                %extra2 = func.call @plane_grad(%vpred, %rtarget, %coef, %c6) : (vector<4xf32>, vector<4xf32>, memref<9xf32>, index) -> vector<4xf32>
                %greenExtra = vector.shuffle %extra0, %extra0 [0, 1, 2, 3, 0, 1] : vector<4xf32>, vector<4xf32>
                %greenLoss = arith.addf %blend, %greenExtra : vector<6xf32>
                %greenDelta = arith.mulf %greenLoss, %der : vector<6xf32>
                %eps4 = arith.constant dense<0.00390625> : vector<4xf32>
                %gain4 = vector.broadcast %loss_weight : f32 to vector<4xf32>
                %bmu = vector.broadcast %bm : f32 to vector<4xf32>
                %bac = arith.subf %btarget, %bmu : vector<4xf32>
                %bgain = vector.broadcast %contrast : f32 to vector<4xf32>
                %beffect = arith.mulf %bac, %bgain : vector<4xf32>
                %unorm = arith.addf %btarget, %beffect : vector<4xf32>
                %uerr = arith.subf %upred, %unorm : vector<4xf32>
                %uerr2 = arith.mulf %uerr, %uerr : vector<4xf32>
                %usmooth = arith.addf %uerr2, %eps4 : vector<4xf32>
                %ulen = math.sqrt %usmooth : vector<4xf32>
                %urobust = arith.divf %uerr, %ulen : vector<4xf32>
                %uterm = arith.mulf %gain4, %urobust : vector<4xf32>
                %ublend = arith.addf %uerr, %uterm : vector<4xf32>
                %uden2 = arith.mulf %uden, %uden : vector<4xf32>
                %blueLoss = arith.addf %ublend, %extra1 : vector<4xf32>
                %ugrad = arith.divf %blueLoss, %uden2 : vector<4xf32>
                %usumGrad = vector.reduction <add>, %ugrad : vector<4xf32> into f32
                %umeanGrad = arith.mulf %usumGrad, %quarterRGB : f32
                %rmu = vector.broadcast %rm : f32 to vector<4xf32>
                %rac = arith.subf %rtarget, %rmu : vector<4xf32>
                %rgain = vector.broadcast %contrast : f32 to vector<4xf32>
                %reffect = arith.mulf %rac, %rgain : vector<4xf32>
                %vnorm = arith.addf %rtarget, %reffect : vector<4xf32>
                %verr = arith.subf %vpred, %vnorm : vector<4xf32>
                %verr2 = arith.mulf %verr, %verr : vector<4xf32>
                %vsmooth = arith.addf %verr2, %eps4 : vector<4xf32>
                %vlen = math.sqrt %vsmooth : vector<4xf32>
                %vrobust = arith.divf %verr, %vlen : vector<4xf32>
                %vterm = arith.mulf %gain4, %vrobust : vector<4xf32>
                %vblend = arith.addf %verr, %vterm : vector<4xf32>
                %vden2 = arith.mulf %vden, %vden : vector<4xf32>
                %redLoss = arith.addf %vblend, %extra2 : vector<4xf32>
                %vgrad = arith.divf %redLoss, %vden2 : vector<4xf32>
                %vsumGrad = vector.reduction <add>, %vgrad : vector<4xf32> into f32
                %vmeanGrad = arith.mulf %vsumGrad, %quarterRGB : f32
                %brGrad = arith.addf %ugrad, %vgrad : vector<4xf32>
                %brAvg = arith.addf %umeanGrad, %vmeanGrad : f32
                %brMean = vector.broadcast %brAvg : f32 to vector<4xf32>
                %brAC = arith.subf %brGrad, %brMean : vector<4xf32>
                %q4 = vector.broadcast %quarterRGB : f32 to vector<4xf32>
                %brShare = arith.mulf %brAC, %q4 : vector<4xf32>
                %extra6 = vector.shuffle %brShare, %brShare [0, 1, 2, 3, 0, 0] : vector<4xf32>, vector<4xf32>
                %withAC = arith.addf %greenDelta, %extra6 : vector<6xf32>
                %withB = vector.insert %umeanGrad, %withAC[4] : f32 into vector<6xf32>
                %delta = vector.insert %vmeanGrad, %withB[5] : f32 into vector<6xf32>
                scf.if %kan {
                  scf.for %j = %c0 to %c24 step %c1 {
                    %off = arith.muli %j, %c6 : index
                    %idx = arith.addi %kanBase, %off : index
                    %v = memref.load %basis[%j] : memref<24xf32>
                    %bc = vector.broadcast %v : f32 to vector<6xf32>
                    %part = arith.mulf %bc, %delta : vector<6xf32>
                    %prev = vector.load %grad[%idx] : memref<4096xf32>, vector<6xf32>
                    %next = arith.addf %prev, %part : vector<6xf32>
                    vector.store %next, %grad[%idx] : memref<4096xf32>, vector<6xf32>
                  }
                }
                %oldb = vector.load %grad[%c1136] : memref<4096xf32>, vector<6xf32>
                %newb = arith.addf %oldb, %delta : vector<6xf32>
                vector.store %newb, %grad[%c1136] : memref<4096xf32>, vector<6xf32>
                // Backpropagate through both paths at the actual synthesis coordinates.
                %zeros = arith.constant dense<0.0> : vector<24xf32>
                %up = scf.for %o = %c0 to %c6 step %c1 iter_args(%acc = %zeros) -> (vector<24xf32>) {
                  %row = arith.muli %o, %c24 : index
                  %base = arith.addi %row, %c992 : index
                  %s = vector.extract %delta[%o] : f32 from vector<6xf32>
                  %v = vector.broadcast %s : f32 to vector<24xf32>
                  %old = vector.load %grad[%base] : memref<4096xf32>, vector<24xf32>
                  %prod = arith.mulf %act, %v : vector<24xf32>
                  %next = arith.addf %old, %prod : vector<24xf32>
                  vector.store %next, %grad[%base] : memref<4096xf32>, vector<24xf32>
                  %off = arith.muli %o, %c11 : index
                  %start = arith.addi %off, %c1142 : index
                  scf.for %i = %c0 to %c11 step %c1 {
                    %ci = arith.muli %i, %c6 : index
                    %loc = arith.addi %ci, %o : index
                    %x = memref.load %centered[%loc] : memref<66xf32>
                    %wi = arith.addi %start, %i : index
                    %g = memref.load %grad[%wi] : memref<4096xf32>
                    %p = arith.mulf %s, %x : f32
                    %ng = arith.addf %g, %p : f32
                    memref.store %ng, %grad[%wi] : memref<4096xf32>
                  }
                  %weights = vector.load %w[%base] : memref<4096xf32>, vector<24xf32>
                  %part = arith.mulf %weights, %v : vector<24xf32>
                  %sum = arith.addf %acc, %part : vector<24xf32>
                  scf.yield %sum : vector<24xf32>
                }
                // Derivative of x * (1 + x / (1 + abs(x))) / 2.
                %slope = arith.divf %soft, %denH : vector<24xf32>
                %extra = arith.mulf %half, %slope : vector<24xf32>
                %jac = arith.addf %gate, %extra : vector<24xf32>
                %dh = arith.mulf %up, %jac : vector<24xf32>
                // Backpropagate the RGB residual through the spline and SiLU
                // branches at each reconstructed coordinate. The skip path
                // is linear and can be accumulated after spatial reduction.
                scf.if %kan {
                  %thirds = arith.constant 0.75 : f32
                  %quarterF = arith.constant 0.25 : f32
                  %zero6 = arith.constant dense<0.0> : vector<6xf32>
                  scf.for %c = %c0 to %c6 step %c1 {
                    %hx = arith.muli %c, %c24 : index
                    %hw = vector.load %hidden[%hx] : memref<264xf32>, vector<24xf32>
                    %hv = arith.mulf %hw, %dh : vector<24xf32>
                    %hiddenGrad = vector.reduction <add>, %hv : vector<24xf32> into f32
                    %x = memref.load %in11[%c] : memref<11xf32>
                    %mag = math.absf %x : f32
                    %negative = arith.cmpf olt, %x, %f0 : f32
                    %inner = arith.cmpf olt, %mag, %quarterF : f32
                    %active = arith.cmpf olt, %mag, %f1 : f32
                    %off = arith.muli %c, %c4 : index
                    %side = arith.select %negative, %c0, %c2 : index
                    %pair = arith.addi %off, %side : index
                    %stride = arith.muli %pair, %c6 : index
                    %left = arith.addi %kanBase, %stride : index
                    %right = arith.addi %left, %c6 : index
                    %a = vector.load %w[%left] : memref<4096xf32>, vector<6xf32>
                    %b = vector.load %w[%right] : memref<4096xf32>, vector<6xf32>
                    %negB = arith.subf %zero6, %b : vector<6xf32>
                    %center = arith.select %negative, %negB, %a : vector<6xf32>
                    %outer = arith.subf %b, %a : vector<6xf32>
                    %diff = arith.select %inner, %center, %outer : vector<6xf32>
                    %dx = arith.select %inner, %quarterF, %thirds : f32
                    %weighted = arith.mulf %diff, %delta : vector<6xf32>
                    %sum = vector.reduction <add>, %weighted : vector<6xf32> into f32
                    %raw = arith.divf %sum, %dx : f32
                    %splineGrad = arith.select %active, %raw, %f0 : f32
                    %gx = arith.addf %hiddenGrad, %splineGrad : f32
                    %vec = vector.broadcast %gx : f32 to vector<4xf32>
                    %values = vector.load %basis[%off] : memref<24xf32>, vector<4xf32>
                    %update = arith.mulf %values, %vec : vector<4xf32>
                    %dst = arith.addi %analysisBase, %off : index
                    %old = vector.load %grad[%dst] : memref<4096xf32>, vector<4xf32>
                    %next = arith.addf %old, %update : vector<4xf32>
                    vector.store %next, %grad[%dst] : memref<4096xf32>, vector<4xf32>
                  }
                }
                %bh = vector.load %grad[%c968] : memref<4096xf32>, vector<24xf32>
                %nh = arith.addf %bh, %dh : vector<24xf32>
                vector.store %nh, %grad[%c968] : memref<4096xf32>, vector<24xf32>
                %inputs = vector.load %in11[%c0] : memref<11xf32>, vector<11xf32>
                scf.for %j = %c0 to %c24 step %c1 {
                  %r = arith.muli %j, %c11 : index
                  %idx = arith.addi %r, %c704 : index
                  %hj = vector.extract %dh[%j] : f32 from vector<24xf32>
                  %hv = vector.broadcast %hj : f32 to vector<11xf32>
                  %p = arith.mulf %hv, %inputs : vector<11xf32>
                  %prev = vector.load %grad[%idx] : memref<4096xf32>, vector<11xf32>
                  %updated = arith.addf %prev, %p : vector<11xf32>
                  vector.store %updated, %grad[%idx] : memref<4096xf32>, vector<11xf32>
                }
              }
            } else {
              memref.store %y00_8, %y_out[%iy00] : memref<1073741824xi8>
              memref.store %y01_8, %y_out[%iy01] : memref<1073741824xi8>
              memref.store %y10_8, %y_out[%iy10] : memref<1073741824xi8>
              memref.store %y11_8, %y_out[%iy11] : memref<1073741824xi8>
              %urow00 = vector.shuffle %ubytes, %ubytes [0, 1] : vector<4xi8>, vector<4xi8>
              vector.store %urow00, %u_out[%iy00] : memref<1073741824xi8>, vector<2xi8>
              %urow10 = vector.shuffle %ubytes, %ubytes [2, 3] : vector<4xi8>, vector<4xi8>
              vector.store %urow10, %u_out[%iy10] : memref<1073741824xi8>, vector<2xi8>
              %vrow00 = vector.shuffle %vbytes, %vbytes [0, 1] : vector<4xi8>, vector<4xi8>
              vector.store %vrow00, %v_out[%iy00] : memref<1073741824xi8>, vector<2xi8>
              %vrow10 = vector.shuffle %vbytes, %vbytes [2, 3] : vector<4xi8>, vector<4xi8>
              vector.store %vrow10, %v_out[%iy10] : memref<1073741824xi8>, vector<2xi8>
            }
          }
        }
      }
    }
    scf.if %fit {
      %pixels = arith.muli %pw, %ph : i64
      %nf = arith.sitofp %pixels : i64 to f32
      %four = arith.constant 4.0 : f32
      %scale = arith.divf %four, %nf : f32
      scf.if %kan {
        scf.for %j = %analysisBase to %analysisEnd step %c1 {
          %g = memref.load %grad[%j] : memref<4096xf32>
          %mean = arith.mulf %scale, %g : f32
          memref.store %mean, %grad[%j] : memref<4096xf32>
        }
        scf.for %j = %kanBase to %kanEnd step %c1 {
          %g = memref.load %grad[%j] : memref<4096xf32>
          %mean = arith.mulf %scale, %g : f32
          memref.store %mean, %grad[%j] : memref<4096xf32>
        }
      }
      scf.for %j = %c704 to %c1208 step %c1 {
        %g = memref.load %grad[%j] : memref<4096xf32>
        %mean = arith.mulf %scale, %g : f32
        memref.store %mean, %grad[%j] : memref<4096xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 7. 2-Scale Native-Rate Audio Neural Encoder + V->A FiLM (N/8 4ch + N/2 2ch)
  // ---------------------------------------------------------------------------
  func.func @aaa10_audio_enc(
      %pcm_in: memref<1073741824xi16>,
      %g_v: memref<8xf32>,
      %w: memref<4096xf32>,
      %za2_out: memref<1073741824xf32>,
      %za0_out: memref<1073741824xf32>,
      %n_frames: i64, %ch: i64) {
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
    %c2560 = arith.constant 2560 : index
    %c2584 = arith.constant 2584 : index
    %c2588 = arith.constant 2588 : index
    %c2612 = arith.constant 2612 : index

    %f0 = arith.constant 0.0 : f32
    %f025 = arith.constant 0.25 : f32
    %f1 = arith.constant 1.0 : f32
    %finv32k = arith.constant 3.0517578125e-05 : f32

    %nf = arith.index_cast %n_frames : i64 to index
    %chi = arith.index_cast %ch : i64 to index
    %is_st = arith.cmpi uge, %chi, %c2 : index
    // Repeat the final valid sample via the bounds clamps below.
    %nf_plus = arith.addi %nf, %c8 : index
    %nf_round = arith.subi %nf_plus, %c1 : index
    %n_tok = arith.divui %nf_round, %c8 : index
    %nfm1 = arith.subi %nf, %c1 : index

    %in4 = memref.alloca() : memref<4xf32>
    %c4a = memref.alloca() : memref<4xf32>
    %h12 = memref.alloca() : memref<12xf32>
    %h16 = memref.alloca() : memref<16xf32>
    %gam = memref.alloca() : memref<4xf32>
    %bet = memref.alloca() : memref<4xf32>

    // V->A Cross-Modal FiLM (6 -> 4)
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
      %gt = func.call @tanh_r(%gv) : (f32) -> f32
      %bt = func.call @tanh_r(%bv) : (f32) -> f32
      %g1 = arith.addf %f1, %gt : f32
      memref.store %g1, %gam[%o] : memref<4xf32>
      memref.store %bt, %bet[%o] : memref<4xf32>
    }

    scf.for %t = %c0 to %n_tok step %c1 {
      %t8 = arith.muli %t, %c8 : index
      %t4 = arith.muli %t, %c4 : index
      scf.for %c = %c0 to %c4 step %c1 { memref.store %f0, %c4a[%c] : memref<4xf32> }

      // 4 fine pairs (N/2, 2 ch)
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
        %x0 = arith.mulf %l0f, %finv32k : f32
        %x1 = arith.mulf %l1f, %finv32k : f32
        %x2 = arith.mulf %r0f, %finv32k : f32
        %x3 = arith.mulf %r1f, %finv32k : f32
        memref.store %x0, %in4[%c0] : memref<4xf32>
        memref.store %x1, %in4[%c1] : memref<4xf32>
        memref.store %x2, %in4[%c2] : memref<4xf32>
        memref.store %x3, %in4[%c3] : memref<4xf32>

        scf.for %c = %c0 to %c4 step %c1 {
          %ov = memref.load %c4a[%c] : memref<4xf32>
          %iv = memref.load %in4[%c] : memref<4xf32>
          %sv = arith.mulf %iv, %f025 : f32
          %nv = arith.addf %ov, %sv : f32
          memref.store %nv, %c4a[%c] : memref<4xf32>
        }

        // Audio Enc S0 (4 -> 12 -> 2)
        scf.for %o = %c0 to %c12 step %c1 {
          %bi = arith.addi %c1968, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o4 = arith.muli %o, %c4 : index
          %wb = arith.addi %c1920, %o4 : index
          %acc = scf.for %c = %c0 to %c4 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %in4[%c] : memref<4xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %ao = func.call @silu_r(%acc) : (f32) -> f32
          memref.store %ao, %h12[%o] : memref<12xf32>
        }
        %tk = arith.addi %t4, %k : index
        %o0 = arith.muli %tk, %c2 : index
        scf.for %o = %c0 to %c2 step %c1 {
          %bi = arith.addi %c2004, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o12 = arith.muli %o, %c12 : index
          %wb = arith.addi %c1980, %o12 : index
          %acc = scf.for %c = %c0 to %c12 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %h12[%c] : memref<12xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %s, %pr : f32
            scf.yield %ns : f32
          }
          %dst = arith.addi %o0, %o : index
          memref.store %acc, %za0_out[%dst] : memref<1073741824xf32>
        }
      }

      // Audio Enc S2 (4 -> 16 -> 4) + V->A FiLM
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
        %ao = func.call @silu_r(%acc) : (f32) -> f32
        memref.store %ao, %h16[%o] : memref<16xf32>
      }
      scf.for %o = %c0 to %c4 step %c1 {
        %bi = arith.addi %c1872, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o16 = arith.muli %o, %c16 : index
        %wb = arith.addi %c1808, %o16 : index
        %acc = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
          %wi = arith.addi %wb, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %h16[%c] : memref<16xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %g1 = memref.load %gam[%o] : memref<4xf32>
        %b1 = memref.load %bet[%o] : memref<4xf32>
        %fm0 = arith.mulf %acc, %g1 : f32
        %fm  = arith.addf %fm0, %b1 : f32
        %dst = arith.addi %t4, %o : index
        %audio = arith.constant true
        %feature = func.call @analysis_edge(%fm, %w, %o, %audio) : (f32, memref<4096xf32>, index, i1) -> f32
        memref.store %feature, %za2_out[%dst] : memref<1073741824xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 8. 2-Scale Native-Rate Audio Nonlinear Synthesis Decoder (D^A_phi: 6->16->4+skip)
  // ---------------------------------------------------------------------------
  func.func @aaa10_audio_dec(
      %za2_in: memref<1073741824xf32>,
      %za0_in: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %pcm_out: memref<1073741824xi16>,
      %n_frames: i64, %ch: i64) {
    %off = arith.constant 0 : i64
    func.call @audio_synthesis(%za2_in, %za0_in, %w, %pcm_out, %n_frames, %ch, %off) : (memref<1073741824xf32>, memref<1073741824xf32>, memref<4096xf32>, memref<1073741824xi16>, i64, i64, i64) -> ()
    return
  }

  // Differentiate the actual synthesis network on accepted joint codes.
  // A positive valid count selects training and excludes transport padding.
  func.func @aaa10_fit_audio(%za2_in: memref<1073741824xf32>, %za0_in: memref<1073741824xf32>,
      %w: memref<4096xf32>, %source: memref<1073741824xi16>, %n_frames: i64, %ch: i64, %valid: i64) {
    func.call @audio_synthesis(%za2_in, %za0_in, %w, %source, %n_frames, %ch, %valid) : (memref<1073741824xf32>, memref<1073741824xf32>, memref<4096xf32>, memref<1073741824xi16>, i64, i64, i64) -> ()
    return
  }

  func.func private @audio_synthesis(%za2_in: memref<1073741824xf32>, %za0_in: memref<1073741824xf32>,
      %w: memref<4096xf32>, %pcm_out: memref<1073741824xi16>, %n_frames: i64, %ch: i64, %valid: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c2048 = arith.constant 2048 : index
    %c2144 = arith.constant 2144 : index
    %c2160 = arith.constant 2160 : index
    %c2224 = arith.constant 2224 : index
    %c2228 = arith.constant 2228 : index

    %f0125 = arith.constant 0.125 : f32
    %f0375 = arith.constant 0.375 : f32
    %f1 = arith.constant 1.0 : f32
    %f32k = arith.constant 32767.0 : f32
    %fn32k = arith.constant -32768.0 : f32

    %nf = arith.index_cast %n_frames : i64 to index
    %chi = arith.index_cast %ch : i64 to index
    %is_st = arith.cmpi uge, %chi, %c2 : index
    %n_tok = arith.divui %nf, %c8 : index
    %ntm1 = arith.subi %n_tok, %c1 : index

    %in6  = memref.alloca() : memref<6xf32>
    %h16  = memref.alloca() : memref<16xf32>
    %out4 = memref.alloca() : memref<4xf32>
    %limit = arith.index_cast %valid : i64 to index
    %train = arith.cmpi ugt, %limit, %c0 : index
    %c64 = arith.constant 64 : index
    %c68 = arith.constant 68 : index
    %c92 = arith.constant 92 : index
    %zero = arith.constant 0.0 : f32
    %grad = memref.alloca() : memref<92xf32>
    %audioBase = arith.constant 3840 : index
    %knots = arith.constant 120 : index
    %tagIndex = arith.constant 3455 : index
    %tagValue = arith.constant -1234.5 : f32
    %tag = memref.load %w[%tagIndex] : memref<4096xf32>
    %useKan = arith.cmpf oeq, %tag, %tagValue : f32
    %sgrad = memref.alloca() : memref<120xf32>
    scf.if %train {
      scf.for %j = %c0 to %knots step %c1 {
        memref.store %zero, %sgrad[%j] : memref<120xf32>
      }
    }
    scf.if %train {
      scf.for %i = %c0 to %c92 step %c1 {
        memref.store %zero, %grad[%i] : memref<92xf32>
      }
    }

    scf.for %t = %c0 to %n_tok step %c1 {
      %is_t0 = arith.cmpi eq, %t, %c0 : index
      %tm1 = arith.subi %t, %c1 : index
      %tp  = arith.select %is_t0, %c0, %tm1 : index
      %t1  = arith.addi %t, %c1 : index
      %tn  = arith.minui %t1, %ntm1 : index
      %o2c = arith.muli %t, %c4 : index
      %o2p = arith.muli %tp, %c4 : index
      %o2n = arith.muli %tn, %c4 : index
      %t8  = arith.muli %t, %c8 : index
      %t4  = arith.muli %t, %c4 : index

      scf.for %k = %c0 to %c4 step %c1 {
        %use_p = arith.cmpi ult, %k, %c2 : index
        %o2_nb = arith.select %use_p, %o2p, %o2n : index
        %ke0 = arith.cmpi eq, %k, %c0 : index
        %ke3 = arith.cmpi eq, %k, %c3 : index
        %kou = arith.ori %ke0, %ke3 : i1
        %wt  = arith.select %kou, %f0375, %f0125 : f32
        %om  = arith.subf %f1, %wt : f32

        scf.for %c = %c0 to %c4 step %c1 {
          %i0 = arith.addi %o2c, %c : index
          %i1 = arith.addi %o2_nb, %c : index
          %v0 = memref.load %za2_in[%i0] : memref<1073741824xf32>
          %v1 = memref.load %za2_in[%i1] : memref<1073741824xf32>
          %a0 = arith.mulf %v0, %om : f32
          %a1 = arith.mulf %v1, %wt : f32
          %av = arith.addf %a0, %a1 : f32
          memref.store %av, %in6[%c] : memref<6xf32>
        }
        %tk  = arith.addi %t4, %k : index
        %o0  = arith.muli %tk, %c2 : index
        %o01 = arith.addi %o0, %c1 : index
        %z0a = memref.load %za0_in[%o0]  : memref<1073741824xf32>
        %z0b = memref.load %za0_in[%o01] : memref<1073741824xf32>
        memref.store %z0a, %in6[%c4] : memref<6xf32>
        memref.store %z0b, %in6[%c5] : memref<6xf32>

        // Audio Dec MLP (6 -> 16 -> 4 + linear skip)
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
          %ao = func.call @silu_r(%acc) : (f32) -> f32
          memref.store %ao, %h16[%o] : memref<16xf32>
        }
        scf.for %o = %c0 to %c4 step %c1 {
          %bi = arith.addi %c2224, %o : index
          %bv = memref.load %w[%bi] : memref<4096xf32>
          %o16 = arith.muli %o, %c16 : index
          %wb = arith.addi %c2160, %o16 : index
          %acc0 = scf.for %c = %c0 to %c16 step %c1 iter_args(%s = %bv) -> (f32) {
            %wi = arith.addi %wb, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %h16[%c] : memref<16xf32>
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
          %logit = scf.if %useKan -> f32 {
            %total = scf.for %c = %c0 to %c6 step %c1 iter_args(%sum = %acc) -> f32 {
              %x = memref.load %in6[%c] : memref<6xf32>
              %edge = arith.addi %o6, %c : index
              %l, %u, %fl, %fu = func.call @cross_basis(%x, %audioBase, %edge) : (f32, index, index) -> (index, index, f32, f32)
              %lo = memref.load %w[%l] : memref<4096xf32>
              %hi = memref.load %w[%u] : memref<4096xf32>
              %a = arith.mulf %lo, %fl : f32
              %b = arith.mulf %hi, %fu : f32
              %e = arith.addf %a, %b : f32
              %y = arith.addf %sum, %e : f32
              scf.yield %y : f32
            }
            scf.yield %total : f32
          } else {
            scf.yield %acc : f32
          }
          %av = func.call @tanh_r(%logit) : (f32) -> f32
          memref.store %av, %out4[%o] : memref<4xf32>
        }

        %l0 = memref.load %out4[%c0] : memref<4xf32>
        %l1 = memref.load %out4[%c1] : memref<4xf32>
        %r0 = memref.load %out4[%c2] : memref<4xf32>
        %r1 = memref.load %out4[%c3] : memref<4xf32>

        %s0_a = arith.mulf %l0, %f32k : f32
        %s0_b = arith.maximumf %s0_a, %fn32k : f32
        %s0_c = arith.minimumf %s0_b, %f32k : f32
        %s0_i = arith.fptosi %s0_c : f32 to i32
        %s0_16 = arith.trunci %s0_i : i32 to i16

        %s1_a = arith.mulf %l1, %f32k : f32
        %s1_b = arith.maximumf %s1_a, %fn32k : f32
        %s1_c = arith.minimumf %s1_b, %f32k : f32
        %s1_i = arith.fptosi %s1_c : f32 to i32
        %s1_16 = arith.trunci %s1_i : i32 to i16

        %s2_a = arith.mulf %r0, %f32k : f32
        %s2_b = arith.maximumf %s2_a, %fn32k : f32
        %s2_c = arith.minimumf %s2_b, %f32k : f32
        %s2_i = arith.fptosi %s2_c : f32 to i32
        %s2_16 = arith.trunci %s2_i : i32 to i16

        %s3_a = arith.mulf %r1, %f32k : f32
        %s3_b = arith.maximumf %s3_a, %fn32k : f32
        %s3_c = arith.minimumf %s3_b, %f32k : f32
        %s3_i = arith.fptosi %s3_c : f32 to i32
        %s3_16 = arith.trunci %s3_i : i32 to i16

        %k2 = arith.muli %k, %c2 : index
        %f0_i = arith.addi %t8, %k2 : index
        %f1_i = arith.addi %f0_i, %c1 : index
        %p0_i = arith.muli %f0_i, %chi : index
        %p1_i = arith.muli %f1_i, %chi : index
        scf.if %train {
          // Outputs are ordered L0, L1, R0, R1. Mono supervises L only.
          %outputs = arith.select %is_st, %c4, %c2 : index
          scf.for %o = %c0 to %outputs step %c1 {
            %side = arith.divui %o, %c2 : index
            %phase = arith.remui %o, %c2 : index
            %frame = arith.addi %f0_i, %phase : index
            %real = arith.cmpi ult, %frame, %limit : index
            scf.if %real {
              %row = arith.muli %frame, %chi : index
              %addr = arith.addi %row, %side : index
              %sample = memref.load %pcm_out[%addr] : memref<1073741824xi16>
              %sf = arith.sitofp %sample : i16 to f32
              %target = arith.divf %sf, %f32k : f32
              %pred = memref.load %out4[%o] : memref<4xf32>
              %err = arith.subf %target, %pred : f32
              %abs = math.absf %pred : f32
              %d = arith.subf %f1, %abs : f32
              %der = arith.mulf %d, %d : f32
              %delta = arith.mulf %err, %der : f32
              %bidx = arith.addi %c64, %o : index
              %g = memref.load %grad[%bidx] : memref<92xf32>
              %gb = arith.addf %g, %delta : f32
              memref.store %gb, %grad[%bidx] : memref<92xf32>
              %base = arith.muli %o, %c16 : index
              %v = vector.broadcast %delta : f32 to vector<16xf32>
              %hidden = vector.load %h16[%c0] : memref<16xf32>, vector<16xf32>
              %old = vector.load %grad[%base] : memref<92xf32>, vector<16xf32>
              %prod = arith.mulf %v, %hidden : vector<16xf32>
              %next = arith.addf %old, %prod : vector<16xf32>
              vector.store %next, %grad[%base] : memref<92xf32>, vector<16xf32>
              %skip = arith.muli %o, %c6 : index
              %start = arith.addi %c68, %skip : index
              scf.for %j = %c0 to %c6 step %c1 {
                %idx = arith.addi %start, %j : index
                %x = memref.load %in6[%j] : memref<6xf32>
                %sg = memref.load %grad[%idx] : memref<92xf32>
                %p = arith.mulf %x, %delta : f32
                %sn = arith.addf %sg, %p : f32
                memref.store %sn, %grad[%idx] : memref<92xf32>
                scf.if %useKan {
                  %edge = arith.addi %skip, %j : index
                  %l, %u, %fl, %fu = func.call @cross_basis(%x, %c0, %edge) : (f32, index, index) -> (index, index, f32, f32)
                  %lo = memref.load %sgrad[%l] : memref<120xf32>
                  %hi = memref.load %sgrad[%u] : memref<120xf32>
                  %dl = arith.mulf %delta, %fl : f32
                  %du = arith.mulf %delta, %fu : f32
                  %nl = arith.addf %lo, %dl : f32
                  %nu = arith.addf %hi, %du : f32
                  memref.store %nl, %sgrad[%l] : memref<120xf32>
                  memref.store %nu, %sgrad[%u] : memref<120xf32>
                }
              }
            }
          }
        } else {
          memref.store %s0_16, %pcm_out[%p0_i] : memref<1073741824xi16>
          memref.store %s1_16, %pcm_out[%p1_i] : memref<1073741824xi16>
          scf.if %is_st {
            %pr0 = arith.addi %p0_i, %c1 : index
            %pr1 = arith.addi %p1_i, %c1 : index
            memref.store %s2_16, %pcm_out[%pr0] : memref<1073741824xi16>
            memref.store %s3_16, %pcm_out[%pr1] : memref<1073741824xi16>
          }
        }
      }
    }
    scf.if %train {
      %count = arith.sitofp %valid : i64 to f32
      %lr = arith.constant 0.25 : f32
      %rate = arith.divf %lr, %count : f32
      scf.if %useKan {
        %alpha = arith.constant 0.0625 : f32
        %step = arith.mulf %rate, %alpha : f32
        // The audio skip uses [output, feature]. Propagate the PCM loss
        // on the same five knot basis as the coarse analysis channels.
        %analysis = arith.constant 3424 : index
        %five = arith.constant 5 : index
        %thirty = arith.constant 30 : index
        %twenty = arith.constant 20 : index
        scf.for %j = %c0 to %twenty step %c1 {
          %c = arith.divui %j, %five : index
          %col = arith.addi %c2228, %c : index
          %total = scf.for %o = %c0 to %c4 step %c1 iter_args(%sum = %zero) -> f32 {
            %off = arith.muli %o, %thirty : index
            %gi = arith.addi %off, %j : index
            %row = arith.muli %o, %c6 : index
            %wi = arith.addi %row, %col : index
            %g = memref.load %sgrad[%gi] : memref<120xf32>
            %s = memref.load %w[%wi] : memref<4096xf32>
            %prod = arith.mulf %g, %s : f32
            %plus = arith.addf %sum, %prod : f32
            scf.yield %plus : f32
          }
          %idx = arith.addi %analysis, %j : index
          %old = memref.load %w[%idx] : memref<4096xf32>
          %diff = arith.mulf %total, %step : f32
          %new = arith.addf %old, %diff : f32
          memref.store %new, %w[%idx] : memref<4096xf32>
        }
        scf.for %j = %c0 to %knots step %c1 {
          %idx = arith.addi %audioBase, %j : index
          %old = memref.load %w[%idx] : memref<4096xf32>
          %g = memref.load %sgrad[%j] : memref<120xf32>
          %diff = arith.mulf %g, %step : f32
          %next = arith.addf %old, %diff : f32
          memref.store %next, %w[%idx] : memref<4096xf32>
        }
      }
      scf.for %j = %c0 to %c92 step %c1 {
        %idx = arith.addi %j, %c2160 : index
        %param = memref.load %w[%idx] : memref<4096xf32>
        %g = memref.load %grad[%j] : memref<92xf32>
        %change = arith.mulf %rate, %g : f32
        %updated = arith.addf %param, %change : f32
        memref.store %updated, %w[%idx] : memref<4096xf32>
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 9. 3-Output Learned Neural Entropy MLP P_psi (8 -> 8 -> SiLU -> 3)
  //    Outputs: [mu, sigma in [0.004, 64.0], occ_prob in [0.001, 0.999]]
  // ---------------------------------------------------------------------------
  func.func @aaa10_entropy_mlp_eval(
      %ctx8: memref<8xf32>,
      %w: memref<4096xf32>,
      %out3: memref<3xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c3968 = arith.constant 3968 : index
    %c4032 = arith.constant 4032 : index
    %c4040 = arith.constant 4040 : index
    %c4048 = arith.constant 4048 : index
    %c4056 = arith.constant 4056 : index
    %c4064 = arith.constant 4064 : index
    %c4065 = arith.constant 4065 : index
    %c4066 = arith.constant 4066 : index
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f0004 = arith.constant 0.004 : f32
    %f008  = arith.constant 0.08 : f32
    %f64   = arith.constant 64.0 : f32

    %hid = memref.alloca() : memref<8xf32>
    scf.for %o = %c0 to %c8 step %c1 {
      %bi = arith.addi %c4032, %o : index
      %bv = memref.load %w[%bi] : memref<4096xf32>
      %o8 = arith.muli %o, %c8 : index
      %wb = arith.addi %c3968, %o8 : index
      %acc = scf.for %c = %c0 to %c8 step %c1 iter_args(%s = %bv) -> (f32) {
        %wi = arith.addi %wb, %c : index
        %wv = memref.load %w[%wi] : memref<4096xf32>
        %iv = memref.load %ctx8[%c] : memref<8xf32>
        %pr = arith.mulf %wv, %iv : f32
        %ns = arith.addf %s, %pr : f32
        scf.yield %ns : f32
      }
      %ao = func.call @silu_r(%acc) : (f32) -> f32
      memref.store %ao, %hid[%o] : memref<8xf32>
    }

    %bmu = memref.load %w[%c4064] : memref<4096xf32>
    %bsg = memref.load %w[%c4065] : memref<4096xf32>
    %boc = memref.load %w[%c4066] : memref<4096xf32>
    %mu, %sr, %ol = scf.for %c = %c0 to %c8 step %c1
        iter_args(%sm = %bmu, %ss = %bsg, %so = %boc) -> (f32, f32, f32) {
      %hv = memref.load %hid[%c] : memref<8xf32>
      %im = arith.addi %c4040, %c : index
      %is = arith.addi %c4048, %c : index
      %io = arith.addi %c4056, %c : index
      %wm = memref.load %w[%im] : memref<4096xf32>
      %ws = memref.load %w[%is] : memref<4096xf32>
      %wo = memref.load %w[%io] : memref<4096xf32>
      %pm = arith.mulf %wm, %hv : f32
      %ps = arith.mulf %ws, %hv : f32
      %po = arith.mulf %wo, %hv : f32
      %nm = arith.addf %sm, %pm : f32
      %ns = arith.addf %ss, %ps : f32
      %no = arith.addf %so, %po : f32
      scf.yield %nm, %ns, %no : f32, f32, f32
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
    %occ_p = func.call @sigmoid_r(%ol) : (f32) -> f32

    memref.store %mu,    %out3[%c0] : memref<3xf32>
    memref.store %sig,   %out3[%c1] : memref<3xf32>
    memref.store %occ_p, %out3[%c2] : memref<3xf32>
    return
  }

  // ---------------------------------------------------------------------------
  // 12. Continuous Full-Frame Neural STN Latent Warping (Zero Blocks, Zero 3x3 CNN)
  //     Bilinearly warps src[lh*lw*ch] by continuous sub-pixel flow (fx, fy) into dst.
  // ---------------------------------------------------------------------------
  func.func @aaa10_stn_warp_scale(
      %src: memref<1073741824xf32>,
      %dst: memref<1073741824xf32>,
      %lw: i64, %lh: i64, %ch: i64,
      %fx: f32, %fy: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1_i64 = arith.constant 1 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %lwi = arith.index_cast %lw : i64 to index
    %lhi = arith.index_cast %lh : i64 to index
    %nci = arith.index_cast %ch : i64 to index
    %w_m1 = arith.subi %lwi, %c1 : index
    %h_m1 = arith.subi %lhi, %c1 : index
    %wm1_i = arith.subi %lw, %c1_i64 : i64
    %hm1_i = arith.subi %lh, %c1_i64 : i64
    %wm1_f = arith.sitofp %wm1_i : i64 to f32
    %hm1_f = arith.sitofp %hm1_i : i64 to f32
    scf.for %y = %c0 to %lhi step %c1 {
      %yi = arith.index_cast %y : index to i32
      %yf = arith.sitofp %yi : i32 to f32
      %sy0 = arith.addf %yf, %fy : f32
      %sy1 = arith.maximumf %sy0, %f0 : f32
      %sy  = arith.minimumf %sy1, %hm1_f : f32
      %y0_i = arith.fptosi %sy : f32 to i32
      %y0_f = arith.sitofp %y0_i : i32 to f32
      %wy   = arith.subf %sy, %y0_f : f32
      %omy  = arith.subf %f1, %wy : f32
      %y0   = arith.index_cast %y0_i : i32 to index
      %y0p1 = arith.addi %y0, %c1 : index
      %y1_ok = arith.cmpi ult, %y0p1, %lhi : index
      %y1   = arith.select %y1_ok, %y0p1, %h_m1 : index
      %r0   = arith.muli %y0, %lwi : index
      %r1   = arith.muli %y1, %lwi : index
      %dr   = arith.muli %y, %lwi : index
      scf.for %x = %c0 to %lwi step %c1 {
        %xi = arith.index_cast %x : index to i32
        %xf = arith.sitofp %xi : i32 to f32
        %sx0 = arith.addf %xf, %fx : f32
        %sx1 = arith.maximumf %sx0, %f0 : f32
        %sx  = arith.minimumf %sx1, %wm1_f : f32
        %x0_i = arith.fptosi %sx : f32 to i32
        %x0_f = arith.sitofp %x0_i : i32 to f32
        %wx   = arith.subf %sx, %x0_f : f32
        %omx  = arith.subf %f1, %wx : f32
        %x0   = arith.index_cast %x0_i : i32 to index
        %x0p1 = arith.addi %x0, %c1 : index
        %x1_ok = arith.cmpi ult, %x0p1, %lwi : index
        %x1   = arith.select %x1_ok, %x0p1, %w_m1 : index

        %w00 = arith.mulf %omy, %omx : f32
        %w01 = arith.mulf %omy, %wx  : f32
        %w10 = arith.mulf %wy,  %omx : f32
        %w11 = arith.mulf %wy,  %wx  : f32

        %p00 = arith.addi %r0, %x0 : index
        %p01 = arith.addi %r0, %x1 : index
        %p10 = arith.addi %r1, %x0 : index
        %p11 = arith.addi %r1, %x1 : index
        %dp  = arith.addi %dr, %x  : index
        %b00 = arith.muli %p00, %nci : index
        %b01 = arith.muli %p01, %nci : index
        %b10 = arith.muli %p10, %nci : index
        %b11 = arith.muli %p11, %nci : index
        %db  = arith.muli %dp,  %nci : index

        scf.for %c = %c0 to %nci step %c1 {
          %i00 = arith.addi %b00, %c : index
          %i01 = arith.addi %b01, %c : index
          %i10 = arith.addi %b10, %c : index
          %i11 = arith.addi %b11, %c : index
          %v00 = memref.load %src[%i00] : memref<1073741824xf32>
          %v01 = memref.load %src[%i01] : memref<1073741824xf32>
          %v10 = memref.load %src[%i10] : memref<1073741824xf32>
          %v11 = memref.load %src[%i11] : memref<1073741824xf32>
          %t0 = arith.mulf %v00, %w00 : f32
          %t1 = arith.mulf %v01, %w01 : f32
          %t2 = arith.mulf %v10, %w10 : f32
          %t3 = arith.mulf %v11, %w11 : f32
          %s0 = arith.addf %t0, %t1 : f32
          %s1 = arith.addf %t2, %t3 : f32
          %sm = arith.addf %s0, %s1 : f32
          %di = arith.addi %db, %c : index
          memref.store %sm, %dst[%di] : memref<1073741824xf32>
        }
      }
    }
    return
  }

  // ---------------------------------------------------------------------------
  // 13. Continuous Full-Frame Neural STN Flow Estimation (Coarse Basin + Gauss-Newton)
  //     Estimates sub-pixel global latent translation (tx, ty) minimizing
  //     ||z2_cur(x,y) - bilinear(h_prev, x+tx, y+ty)||^2. Returns 1 if warp saves >=8%.
  // ---------------------------------------------------------------------------
  func.func @aaa10_stn_estimate_flow(
      %z2_cur: memref<1073741824xf32>,
      %h_prev: memref<1073741824xf32>,
      %w2: i64, %h2: i64,
      %out_fxy: memref<2xf32>) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c1_i64 = arith.constant 1 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f2 = arith.constant 2.0 : f32
    %f05 = arith.constant 0.5 : f32
    %fn05 = arith.constant -0.5 : f32
    %f092 = arith.constant 0.92 : f32
    %feps = arith.constant 1.0e-03 : f32
    %fbig = arith.constant 1.0e+30 : f32
    %fmaxf = arith.constant 8.0 : f32
    %fminf = arith.constant -8.0 : f32

    %w2i = arith.index_cast %w2 : i64 to index
    %h2i = arith.index_cast %h2 : i64 to index
    %wm1 = arith.subi %w2i, %c1 : index
    %hm1 = arith.subi %h2i, %c1 : index
    %wm1_i = arith.subi %w2, %c1_i64 : i64
    %hm1_i = arith.subi %h2, %c1_i64 : i64
    %wm1_f = arith.sitofp %wm1_i : i64 to f32
    %hm1_f = arith.sitofp %hm1_i : i64 to f32

    // 1. Coarse 5x5 basin search over dx, dy in {-2, -1, 0, 1, 2} (subsampled stride 4)
    %z_mse, %b_mse, %b_tx, %b_ty = scf.for %iy = %c0 to %c5 step %c1
        iter_args(%zm0 = %fbig, %bm0 = %fbig, %btx0 = %f0, %bty0 = %f0) -> (f32, f32, f32, f32) {
      %iy32 = arith.index_cast %iy : index to i32
      %iyf  = arith.sitofp %iy32 : i32 to f32
      %dy   = arith.subf %iyf, %f2 : f32
      %zm1, %bm1, %btx1, %bty1 = scf.for %ix = %c0 to %c5 step %c1
          iter_args(%zm = %zm0, %bm = %bm0, %btx = %btx0, %bty = %bty0) -> (f32, f32, f32, f32) {
        %ix32 = arith.index_cast %ix : index to i32
        %ixf  = arith.sitofp %ix32 : i32 to f32
        %dx   = arith.subf %ixf, %f2 : f32
        %mse = scf.for %y = %c4 to %hm1 step %c4 iter_args(%ay = %f0) -> (f32) {
          %yi = arith.index_cast %y : index to i32
          %yf = arith.sitofp %yi : i32 to f32
          %sy0 = arith.addf %yf, %dy : f32
          %sy1 = arith.maximumf %sy0, %f0 : f32
          %sy  = arith.minimumf %sy1, %hm1_f : f32
          %syi = arith.fptosi %sy : f32 to i32
          %syx = arith.index_cast %syi : i32 to index
          %r_c = arith.muli %y, %w2i : index
          %r_p = arith.muli %syx, %w2i : index
          %ym = scf.for %x = %c4 to %wm1 step %c4 iter_args(%ax = %ay) -> (f32) {
            %xi = arith.index_cast %x : index to i32
            %xf = arith.sitofp %xi : i32 to f32
            %sx0 = arith.addf %xf, %dx : f32
            %sx1 = arith.maximumf %sx0, %f0 : f32
            %sx  = arith.minimumf %sx1, %wm1_f : f32
            %sxi = arith.fptosi %sx : f32 to i32
            %sxx = arith.index_cast %sxi : i32 to index
            %pc  = arith.addi %r_c, %x : index
            %pp  = arith.addi %r_p, %sxx : index
            %bc  = arith.muli %pc, %c6 : index
            %bp  = arith.muli %pp, %c6 : index
            %cm = scf.for %c = %c0 to %c6 step %c1 iter_args(%ac = %ax) -> (f32) {
              %ic = arith.addi %bc, %c : index
              %ip = arith.addi %bp, %c : index
              %vc = memref.load %z2_cur[%ic] : memref<1073741824xf32>
              %vp = memref.load %h_prev[%ip] : memref<1073741824xf32>
              %df = arith.subf %vc, %vp : f32
              %e2 = arith.mulf %df, %df : f32
              %na = arith.addf %ac, %e2 : f32
              scf.yield %na : f32
            }
            scf.yield %cm : f32
          }
          scf.yield %ym : f32
        }
        %is_z1 = arith.cmpi eq, %iy, %c2 : index
        %is_z2 = arith.cmpi eq, %ix, %c2 : index
        %is_z  = arith.andi %is_z1, %is_z2 : i1
        %zm_n  = arith.select %is_z, %mse, %zm : f32
        %bet   = arith.cmpf olt, %mse, %bm : f32
        %bm_n  = arith.select %bet, %mse, %bm : f32
        %btx_n = arith.select %bet, %dx, %btx : f32
        %bty_n = arith.select %bet, %dy, %bty : f32
        scf.yield %zm_n, %bm_n, %btx_n, %bty_n : f32, f32, f32, f32
      }
      scf.yield %zm1, %bm1, %btx1, %bty1 : f32, f32, f32, f32
    }

    // 2. 5 Continuous Sub-Pixel STN Gauss-Newton Refinement Steps
    %tx_f, %ty_f, %fin_mse = scf.for %it = %c0 to %c5 step %c1
        iter_args(%tx = %b_tx, %ty = %b_ty, %fm = %b_mse) -> (f32, f32, f32) {
      %jxx, %jxy, %jyy, %rx, %ry, %cmse = scf.for %y = %c4 to %hm1 step %c4
          iter_args(%a0 = %feps, %a1 = %f0, %a2 = %feps, %a3 = %f0, %a4 = %f0, %a5 = %f0)
          -> (f32, f32, f32, f32, f32, f32) {
        %yi = arith.index_cast %y : index to i32
        %yf = arith.sitofp %yi : i32 to f32
        %sy0 = arith.addf %yf, %ty : f32
        %sy1 = arith.maximumf %sy0, %f0 : f32
        %sy  = arith.minimumf %sy1, %hm1_f : f32
        %y0i = arith.fptosi %sy : f32 to i32
        %y0f = arith.sitofp %y0i : i32 to f32
        %wy  = arith.subf %sy, %y0f : f32
        %omy = arith.subf %f1, %wy : f32
        %y0  = arith.index_cast %y0i : i32 to index
        %y0p = arith.addi %y0, %c1 : index
        %yok = arith.cmpi ult, %y0p, %h2i : index
        %y1  = arith.select %yok, %y0p, %hm1 : index
        %r0  = arith.muli %y0, %w2i : index
        %r1  = arith.muli %y1, %w2i : index
        %rc  = arith.muli %y,  %w2i : index

        %b0, %b1, %b2, %b3, %b4, %b5 = scf.for %x = %c4 to %wm1 step %c4
            iter_args(%s0 = %a0, %s1 = %a1, %s2 = %a2, %s3 = %a3, %s4 = %a4, %s5 = %a5)
            -> (f32, f32, f32, f32, f32, f32) {
          %xi = arith.index_cast %x : index to i32
          %xf = arith.sitofp %xi : i32 to f32
          %sx0 = arith.addf %xf, %tx : f32
          %sx1 = arith.maximumf %sx0, %f0 : f32
          %sx  = arith.minimumf %sx1, %wm1_f : f32
          %x0i = arith.fptosi %sx : f32 to i32
          %x0f = arith.sitofp %x0i : i32 to f32
          %wx  = arith.subf %sx, %x0f : f32
          %omx = arith.subf %f1, %wx : f32
          %x0  = arith.index_cast %x0i : i32 to index
          %x0p = arith.addi %x0, %c1 : index
          %xok = arith.cmpi ult, %x0p, %w2i : index
          %x1  = arith.select %xok, %x0p, %wm1 : index

          %p00 = arith.addi %r0, %x0 : index
          %p01 = arith.addi %r0, %x1 : index
          %p10 = arith.addi %r1, %x0 : index
          %p11 = arith.addi %r1, %x1 : index
          %pc  = arith.addi %rc, %x  : index
          %b00 = arith.muli %p00, %c6 : index
          %b01 = arith.muli %p01, %c6 : index
          %b10 = arith.muli %p10, %c6 : index
          %b11 = arith.muli %p11, %c6 : index
          %bc  = arith.muli %pc,  %c6 : index
          %w00 = arith.mulf %omy, %omx : f32
          %w01 = arith.mulf %omy, %wx  : f32
          %w10 = arith.mulf %wy,  %omx : f32
          %w11 = arith.mulf %wy,  %wx  : f32

          %c0v, %c1v, %c2v, %c3v, %c4v, %c5v = scf.for %c = %c0 to %c6 step %c1
              iter_args(%q0 = %s0, %q1 = %s1, %q2 = %s2, %q3 = %s3, %q4 = %s4, %q5 = %s5)
              -> (f32, f32, f32, f32, f32, f32) {
            %i00 = arith.addi %b00, %c : index
            %i01 = arith.addi %b01, %c : index
            %i10 = arith.addi %b10, %c : index
            %i11 = arith.addi %b11, %c : index
            %ic  = arith.addi %bc,  %c : index
            %v00 = memref.load %h_prev[%i00] : memref<1073741824xf32>
            %v01 = memref.load %h_prev[%i01] : memref<1073741824xf32>
            %v10 = memref.load %h_prev[%i10] : memref<1073741824xf32>
            %v11 = memref.load %h_prev[%i11] : memref<1073741824xf32>
            %vc  = memref.load %z2_cur[%ic]  : memref<1073741824xf32>
            %p0 = arith.mulf %v00, %w00 : f32
            %p1 = arith.mulf %v01, %w01 : f32
            %p2 = arith.mulf %v10, %w10 : f32
            %p3 = arith.mulf %v11, %w11 : f32
            %sa = arith.addf %p0, %p1 : f32
            %sb = arith.addf %p2, %p3 : f32
            %vp = arith.addf %sa, %sb : f32
            %err = arith.subf %vp, %vc : f32
            %e2  = arith.mulf %err, %err : f32
            // Exact bilinear spatial derivatives d(vp)/dx and d(vp)/dy
            %dx0 = arith.subf %v01, %v00 : f32
            %dx1 = arith.subf %v11, %v10 : f32
            %gx0 = arith.mulf %dx0, %omy : f32
            %gx1 = arith.mulf %dx1, %wy  : f32
            %gx  = arith.addf %gx0, %gx1 : f32
            %dy0 = arith.subf %v10, %v00 : f32
            %dy1 = arith.subf %v11, %v01 : f32
            %gy0 = arith.mulf %dy0, %omx : f32
            %gy1 = arith.mulf %dy1, %wx  : f32
            %gy  = arith.addf %gy0, %gy1 : f32
            %gxx = arith.mulf %gx, %gx : f32
            %gxy = arith.mulf %gx, %gy : f32
            %gyy = arith.mulf %gy, %gy : f32
            %erx = arith.mulf %err, %gx : f32
            %ery = arith.mulf %err, %gy : f32
            %nq0 = arith.addf %q0, %gxx : f32
            %nq1 = arith.addf %q1, %gxy : f32
            %nq2 = arith.addf %q2, %gyy : f32
            %nq3 = arith.addf %q3, %erx : f32
            %nq4 = arith.addf %q4, %ery : f32
            %nq5 = arith.addf %q5, %e2  : f32
            scf.yield %nq0, %nq1, %nq2, %nq3, %nq4, %nq5 : f32, f32, f32, f32, f32, f32
          }
          scf.yield %c0v, %c1v, %c2v, %c3v, %c4v, %c5v : f32, f32, f32, f32, f32, f32
        }
        scf.yield %b0, %b1, %b2, %b3, %b4, %b5 : f32, f32, f32, f32, f32, f32
      }
      %d0 = arith.mulf %jxx, %jyy : f32
      %d1 = arith.mulf %jxy, %jxy : f32
      %dt0 = arith.subf %d0, %d1 : f32
      %dt  = arith.maximumf %dt0, %feps : f32
      %idt = arith.divf %f1, %dt : f32
      %nx0 = arith.mulf %jyy, %rx : f32
      %nx1 = arith.mulf %jxy, %ry : f32
      %nx2 = arith.subf %nx1, %nx0 : f32
      %ddx0 = arith.mulf %nx2, %idt : f32
      %ddx1 = arith.maximumf %ddx0, %fn05 : f32
      %ddx  = arith.minimumf %ddx1, %f05 : f32
      %ny0 = arith.mulf %jxx, %ry : f32
      %ny1 = arith.mulf %jxy, %rx : f32
      %ny2 = arith.subf %ny1, %ny0 : f32
      %ddy0 = arith.mulf %ny2, %idt : f32
      %ddy1 = arith.maximumf %ddy0, %fn05 : f32
      %ddy  = arith.minimumf %ddy1, %f05 : f32
      %tx1 = arith.addf %tx, %ddx : f32
      %ty1 = arith.addf %ty, %ddy : f32
      %tx2 = arith.maximumf %tx1, %fminf : f32
      %txn = arith.minimumf %tx2, %fmaxf : f32
      %ty2 = arith.maximumf %ty1, %fminf : f32
      %tyn = arith.minimumf %ty2, %fmaxf : f32
      scf.yield %txn, %tyn, %cmse : f32, f32, f32
    }

    %thresh = arith.mulf %z_mse, %f092 : f32
    %use_w  = arith.cmpf olt, %fin_mse, %thresh : f32
    %fx_out = arith.select %use_w, %tx_f, %f0 : f32
    %fy_out = arith.select %use_w, %ty_f, %f0 : f32
    memref.store %fx_out, %out_fxy[%c0] : memref<2xf32>
    memref.store %fy_out, %out_fxy[%c1] : memref<2xf32>
    %c1_32 = arith.constant 1 : i32
    %c0_32 = arith.constant 0 : i32
    %ret   = arith.select %use_w, %c1_32, %c0_32 : i32
    return %ret : i32
  }
  // Continuous latent queries. Each coarse channel has an independent
  // residual neuron for space and time. Its correction vanishes at both
  // endpoints and on a constant field, regardless of adaptation state.
  func.func private @field_mix(%a: f32, %b: f32, %t: f32,
      %net: memref<36xf32>, %base: index, %learned: i1) -> f32 {
    %one = arith.constant 1.0 : f32
    %d = arith.subf %b, %a : f32
    %td = arith.mulf %t, %d : f32
    %linear = arith.addf %a, %td : f32
    %value = scf.if %learned -> (f32) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %j = arith.addi %base, %c1 : index
      %k = arith.addi %base, %c2 : index
      %w = memref.load %net[%base] : memref<36xf32>
      %bias = memref.load %net[%j] : memref<36xf32>
      %gain = memref.load %net[%k] : memref<36xf32>
      %sum = arith.addf %a, %b : f32
      %p = arith.mulf %sum, %w : f32
      %x = arith.addf %p, %bias : f32
      %h = func.call @tanh_r(%x) : (f32) -> f32
      %response = arith.mulf %h, %gain : f32
      %u = arith.subf %one, %t : f32
      %window = arith.mulf %t, %u : f32
      %delta = math.absf %d : f32
      %bound = arith.mulf %delta, %window : f32
      %adj = arith.mulf %response, %bound : f32
      %y = arith.addf %linear, %adj : f32
      scf.yield %y : f32
    } else {
      scf.yield %linear : f32
    }
    return %value : f32
  }

  // SGD on observed midpoints. Differentiate the squared prediction error
  // through softsign and constrain the gain to keep every query in range.
  func.func private @field_update(%a: f32, %b: f32, %target: f32,
      %net: memref<36xf32>, %i: index) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %one = arith.constant 1.0 : f32
    %neg = arith.constant -1.0 : f32
    %quarter = arith.constant 0.25 : f32
    %half = arith.constant 0.5 : f32
    %lr = arith.constant 0.01 : f32
    %j = arith.addi %i, %c1 : index
    %k = arith.addi %i, %c2 : index
    %w = memref.load %net[%i] : memref<36xf32>
    %bias = memref.load %net[%j] : memref<36xf32>
    %gain = memref.load %net[%k] : memref<36xf32>
    %s = arith.addf %a, %b : f32
    %p = arith.mulf %s, %w : f32
    %x = arith.addf %p, %bias : f32
    %h = func.call @tanh_r(%x) : (f32) -> f32
    %d = arith.subf %b, %a : f32
    %ad = math.absf %d : f32
    %bound = arith.mulf %ad, %quarter : f32
    %mid = arith.mulf %s, %half : f32
    %out = arith.mulf %gain, %h : f32
    %corr = arith.mulf %bound, %out : f32
    %pred = arith.addf %mid, %corr : f32
    %err = arith.subf %pred, %target : f32
    %e = arith.mulf %err, %lr : f32
    %ds = arith.mulf %e, %bound : f32
    %dg = arith.mulf %ds, %h : f32
    %ah = math.absf %h : f32
    %q = arith.subf %one, %ah : f32
    %der = arith.mulf %q, %q : f32
    %dh = arith.mulf %ds, %gain : f32
    %db = arith.mulf %dh, %der : f32
    %dw = arith.mulf %db, %s : f32
    %w1 = arith.subf %w, %dw : f32
    %w2 = arith.maximumf %w1, %neg : f32
    %w3 = arith.minimumf %w2, %one : f32
    memref.store %w3, %net[%i] : memref<36xf32>
    %bias1 = arith.subf %bias, %db : f32
    %bias2 = arith.maximumf %bias1, %neg : f32
    %bias3 = arith.minimumf %bias2, %one : f32
    memref.store %bias3, %net[%j] : memref<36xf32>
    %gain1 = arith.subf %gain, %dg : f32
    %gain2 = arith.maximumf %gain1, %neg : f32
    %gain3 = arith.minimumf %gain2, %one : f32
    memref.store %gain3, %net[%k] : memref<36xf32>
    return
  }

  func.func @aaa_field_fit(%net: memref<36xf32>,
      %older: memref<1073741824xf32>, %prev: memref<1073741824xf32>,
      %cur: memref<1073741824xf32>, %width: i64, %height: i64, %frame: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c6 = arith.constant 6 : index
    %c18 = arith.constant 18 : index
    %c36 = arith.constant 36 : index
    %zero = arith.constant 0 : i64
    %two = arith.constant 2 : i64
    %init = arith.cmpi eq, %frame, %zero : i64
    %temporal = arith.cmpi uge, %frame, %two : i64
    scf.if %init {
      %f0 = arith.constant 0.0 : f32
      %seed = arith.constant 0.5 : f32
      scf.for %i = %c0 to %c36 step %c1 {
        %r = arith.remui %i, %c3 : index
        %first = arith.cmpi eq, %r, %c0 : index
        %v = arith.select %first, %seed, %f0 : f32
        memref.store %v, %net[%i] : memref<36xf32>
      }
    }
    %w = arith.index_cast %width : i64 to index
    %h = arith.index_cast %height : i64 to index
    %stride = arith.muli %w, %c6 : index
    %wm = arith.subi %w, %c1 : index
    %hm = arith.subi %h, %c1 : index
    scf.for %y = %c1 to %hm step %c1 {
      %row = arith.muli %y, %w : index
      scf.for %x = %c1 to %wm step %c1 {
        %pos = arith.addi %row, %x : index
        %start = arith.muli %pos, %c6 : index
        scf.for %c = %c0 to %c6 step %c1 {
          %i = arith.addi %start, %c : index
          %base = arith.muli %c, %c3 : index
          %target = memref.load %cur[%i] : memref<1073741824xf32>
          %lc6 = arith.subi %i, %c6 : index
          %rc6 = arith.addi %i, %c6 : index
          %ac6 = memref.load %cur[%lc6] : memref<1073741824xf32>
          %bc6 = memref.load %cur[%rc6] : memref<1073741824xf32>
          func.call @field_update(%ac6, %bc6, %target, %net, %base) : (f32, f32, f32, memref<36xf32>, index) -> ()
          %lstride = arith.subi %i, %stride : index
          %rstride = arith.addi %i, %stride : index
          %astride = memref.load %cur[%lstride] : memref<1073741824xf32>
          %bstride = memref.load %cur[%rstride] : memref<1073741824xf32>
          func.call @field_update(%astride, %bstride, %target, %net, %base) : (f32, f32, f32, memref<36xf32>, index) -> ()
          scf.if %temporal {
            %old = memref.load %older[%i] : memref<1073741824xf32>
            %last = memref.load %prev[%i] : memref<1073741824xf32>
            %tbase = arith.addi %base, %c18 : index
            func.call @field_update(%old, %target, %last, %net, %tbase) : (f32, f32, f32, memref<36xf32>, index) -> ()
          }
        }
      }
    }
    return
  }

  // Evaluate a complete target feature plane at pixel center coordinates.
  // Flow is expressed in source latent units, from current to previous.
  func.func @aaa_field_grid(%prev: memref<1073741824xf32>,
      %cur: memref<1073741824xf32>, %dst: memref<1073741824xf32>,
      %net: memref<36xf32>, %width: i64, %height: i64, %channels: i64,
      %pitch: i64, %rowStart: i64, %ye: i64, %sx: f32, %sy: f32,
      %t: f32, %fx: f32, %fy: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c6 = arith.constant 6 : index
    %c18 = arith.constant 18 : index
    %zero = arith.constant 0.0 : f32
    %half = arith.constant 0.5 : f32
    %one = arith.constant 1.0 : f32
    %nc = arith.index_cast %channels : i64 to index
    %learn = arith.cmpi eq, %nc, %c6 : index
    %rows = arith.index_cast %rowStart : i64 to index
    %end = arith.index_cast %ye : i64 to index
    %dw = arith.index_cast %pitch : i64 to index
    %u = arith.subf %t, %one : f32
    %at_end = arith.cmpf oeq, %t, %one : f32
    %nx = arith.index_cast %width : i64 to index
    %lastx = arith.subi %nx, %c1 : index
    %limx = arith.index_cast %lastx : index to i32
    %maxx = arith.sitofp %limx : i32 to f32
    %ax = arith.mulf %fx, %t : f32
    %bx = arith.mulf %fx, %u : f32
    %ny = arith.index_cast %height : i64 to index
    %lasty = arith.subi %ny, %c1 : index
    %limy = arith.index_cast %lasty : index to i32
    %maxy = arith.sitofp %limy : i32 to f32
    %ay = arith.mulf %fy, %t : f32
    %by = arith.mulf %fy, %u : f32
    scf.for %y = %rows to %end step %c1 {
      %row = arith.muli %y, %dw : index
      scf.for %x = %c0 to %dw step %c1 {
        %pos = arith.addi %row, %x : index
        %offset = arith.muli %pos, %nc : index
        %xi = arith.index_cast %x : index to i32
        %xf = arith.sitofp %xi : i32 to f32
        %xc = arith.addf %xf, %half : f32
        %xs = arith.mulf %xc, %sx : f32
        %xp = arith.subf %xs, %half : f32
        %axp = arith.addf %xp, %ax : f32
        %bxp = arith.addf %xp, %bx : f32
        %yi = arith.index_cast %y : index to i32
        %yf = arith.sitofp %yi : i32 to f32
        %yc = arith.addf %yf, %half : f32
        %ys = arith.mulf %yc, %sy : f32
        %yp = arith.subf %ys, %half : f32
        %ayp = arith.addf %yp, %ay : f32
        %byp = arith.addf %yp, %by : f32
        scf.for %c = %c0 to %nc step %c1 {
          %base = arith.muli %c, %c3 : index
          %bval = func.call @field_lookup(%cur, %net, %nx, %lastx, %lasty, %maxx, %maxy, %nc, %c, %base, %learn, %bxp, %byp) : (memref<1073741824xf32>, memref<36xf32>, index, index, index, f32, f32, index, index, index, i1, f32, f32) -> f32
          %val = scf.if %at_end -> (f32) {
            scf.yield %bval : f32
          } else {
            %aval = func.call @field_lookup(%prev, %net, %nx, %lastx, %lasty, %maxx, %maxy, %nc, %c, %base, %learn, %axp, %ayp) : (memref<1073741824xf32>, memref<36xf32>, index, index, index, f32, f32, index, index, index, i1, f32, f32) -> f32
            %tb = arith.addi %base, %c18 : index
            %mixed = func.call @field_mix(%aval, %bval, %t, %net, %tb, %learn) : (f32, f32, f32, memref<36xf32>, index, i1) -> f32
            scf.yield %mixed : f32
          }
          %out = arith.addi %offset, %c : index
          memref.store %val, %dst[%out] : memref<1073741824xf32>
        }
      }
    }
    return
  }

  func.func private @field_lookup(%z: memref<1073741824xf32>, %net: memref<36xf32>,
      %nx: index, %lastx: index, %lasty: index, %maxx: f32, %maxy: f32,
      %nc: index, %c: index, %base: index, %learn: i1, %x: f32, %y: f32) -> f32 {
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1 : index
    %xlo = arith.maximumf %x, %zero : f32
    %xf = arith.minimumf %xlo, %maxx : f32
    %xi = arith.fptosi %xf : f32 to i32
    %x0 = arith.index_cast %xi : i32 to index
    %xn = arith.addi %x0, %one : index
    %x1 = arith.minui %xn, %lastx : index
    %xb = arith.sitofp %xi : i32 to f32
    %dx = arith.subf %xf, %xb : f32
    %ylo = arith.maximumf %y, %zero : f32
    %yf = arith.minimumf %ylo, %maxy : f32
    %yi = arith.fptosi %yf : f32 to i32
    %y0 = arith.index_cast %yi : i32 to index
    %yn = arith.addi %y0, %one : index
    %y1 = arith.minui %yn, %lasty : index
    %yb = arith.sitofp %yi : i32 to f32
    %dy = arith.subf %yf, %yb : f32
    %r0 = arith.muli %y0, %nx : index
    %p00 = arith.addi %r0, %x0 : index
    %b00 = arith.muli %p00, %nc : index
    %i00 = arith.addi %b00, %c : index
    %v00 = memref.load %z[%i00] : memref<1073741824xf32>
    %p01 = arith.addi %r0, %x1 : index
    %b01 = arith.muli %p01, %nc : index
    %i01 = arith.addi %b01, %c : index
    %v01 = memref.load %z[%i01] : memref<1073741824xf32>
    %m0 = func.call @field_mix(%v00, %v01, %dx, %net, %base, %learn) : (f32, f32, f32, memref<36xf32>, index, i1) -> f32
    %r1 = arith.muli %y1, %nx : index
    %p10 = arith.addi %r1, %x0 : index
    %b10 = arith.muli %p10, %nc : index
    %i10 = arith.addi %b10, %c : index
    %v10 = memref.load %z[%i10] : memref<1073741824xf32>
    %p11 = arith.addi %r1, %x1 : index
    %b11 = arith.muli %p11, %nc : index
    %i11 = arith.addi %b11, %c : index
    %v11 = memref.load %z[%i11] : memref<1073741824xf32>
    %m1 = func.call @field_mix(%v10, %v11, %dx, %net, %base, %learn) : (f32, f32, f32, memref<36xf32>, index, i1) -> f32
    %result = func.call @field_mix(%m0, %m1, %dy, %net, %base, %learn) : (f32, f32, f32, memref<36xf32>, index, i1) -> f32
    return %result : f32
  }
}
