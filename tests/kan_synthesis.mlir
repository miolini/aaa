module {
  // Parallel evaluation at all three reachable locations per learned edge.
  // Store in the same axis, trit, output order as the frozen decoder.
  func.func @kn_prepare(%raw: memref<81xf64>, %table: memref<81xf64>, %cols: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %nine = arith.constant 9 : index
    %span = arith.constant 27 : index
    %q = arith.constant 0.25 : f64
    %p = arith.constant 0.75 : f64
    scf.parallel (%axis,%c) = (%z,%z) to (%three,%cols) step (%one,%one) {
      %row = arith.muli %axis, %cols : index
      %id = arith.addi %row, %c : index
      %i = arith.muli %id, %three : index
      %j = arith.addi %i, %one : index
      %k = arith.addi %i, %two : index
      %a = memref.load %raw[%i] : memref<81xf64>
      %b = memref.load %raw[%j] : memref<81xf64>
      %d = memref.load %raw[%k] : memref<81xf64>
      %center = arith.mulf %b, %p : f64
      %left = arith.mulf %a, %q : f64
      %right = arith.mulf %d, %q : f64
      %lo = arith.addf %left, %center : f64
      %hi = arith.addf %center, %right : f64
      %base = arith.muli %axis, %span : index
      %x = arith.addi %base, %c : index
      %y = arith.addi %x, %nine : index
      %w = arith.addi %y, %nine : index
      memref.store %lo, %table[%x] : memref<81xf64>
      memref.store %b, %table[%y] : memref<81xf64>
      memref.store %hi, %table[%w] : memref<81xf64>
      scf.reduce
    }
    return
  }

  // Signed amplitude spline difference. Each native sample uses both
  // sides of its own channel's nine learned knots.
  func.func private @kn_span(%sample: i16, %knots: memref<18xf64>, %channel: index) -> f64 {
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %nine = arith.constant 9 : index
    %zero = arith.constant 0.0 : f64
    %unit = arith.constant 1.0 : f64
    %scale = arith.constant 0.000244140625 : f64
    %end = arith.constant 4.0 : f64
    %last = arith.constant 3 : i64
    %s = arith.sitofp %sample : i16 to f64
    %u = arith.mulf %s, %scale : f64
    %neg = arith.cmpf olt, %u, %zero : f64
    %flip = arith.negf %u : f64
    %mag = arith.select %neg, %flip, %u : f64
    %over = arith.cmpf ogt, %mag, %end : f64
    %v = arith.select %over, %end, %mag : f64
    %bin = arith.fptoui %v : f64 to i64
    %tail = arith.cmpi ugt, %bin, %last : i64
    %k = arith.select %tail, %last, %bin : i64
    %idx = arith.index_cast %k : i64 to index
    %origin = arith.uitofp %k : i64 to f64
    %r = arith.subf %v, %origin : f64
    %l = arith.subf %unit, %r : f64
    %base = arith.muli %channel, %nine : index
    %mid = arith.addi %base, %four : index
    %a = arith.addi %mid, %idx : index
    %b = arith.addi %a, %one : index
    %c = arith.subi %mid, %idx : index
    %d = arith.subi %c, %one : index
    %x = memref.load %knots[%a] : memref<18xf64>
    %y = memref.load %knots[%b] : memref<18xf64>
    %w = memref.load %knots[%c] : memref<18xf64>
    %z = memref.load %knots[%d] : memref<18xf64>
    %xl = arith.mulf %x, %l : f64
    %yr = arith.mulf %y, %r : f64
    %wl = arith.mulf %w, %l : f64
    %zr = arith.mulf %z, %r : f64
    %pos = arith.addf %xl, %yr : f64
    %opp = arith.addf %wl, %zr : f64
    %gap = arith.subf %pos, %opp : f64
    %minus = arith.negf %gap : f64
    %span = arith.select %neg, %minus, %gap : f64
    return %span : f64
  }

  func.func @kn_amplitude(%pcm: memref<131072xi16>, %knots: memref<18xf64>,
      %delta: memref<131072xf64>, %n: index, %ch: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    scf.parallel (%i) = (%z) to (%n) step (%one) {
      %lane = arith.remui %i, %ch : index
      %v = memref.load %pcm[%i] : memref<131072xi16>
      %s = func.call @kn_span(%v, %knots, %lane) : (i16, memref<18xf64>, index) -> f64
      memref.store %s, %delta[%i] : memref<131072xf64>
      scf.reduce
    }
    return
  }

  // Round to nearest, ties to even, on a bounded magnitude. No device
  // math library or implicit floating point environment is required.
  func.func private @kn_round(%v: f64, %limit: f64) -> i32 {
    %one = arith.constant 1 : i32
    %half = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %hi = arith.cmpf ogt, %v, %limit : f64
    %t = arith.select %hi, %limit, %v : f64
    %pos = arith.cmpf ogt, %t, %zero : f64
    %x = arith.select %pos, %t, %zero : f64
    %k = arith.fptoui %x : f64 to i32
    %base = arith.uitofp %k : i32 to f64
    %frac = arith.subf %x, %base : f64
    %tie = arith.cmpf oeq, %frac, %half : f64
    %up = arith.cmpf ogt, %frac, %half : f64
    %bit = arith.andi %k, %one : i32
    %odd = arith.cmpi eq, %bit, %one : i32
    %increase = arith.andi %tie, %odd : i1
    %inc = arith.ori %up, %increase : i1
    %carry = arith.extui %inc : i1 to i32
    %result = arith.addi %k, %carry : i32
    return %result : i32
  }

  // Operate in place on a complete native plane after the mean reduction.
  func.func @kn_plane(%pixels: memref<8294400xi8>, %area: index, %gain: f64, %shift: f64) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %max = arith.constant 255.0 : f64
    scf.parallel (%i) = (%z) to (%area) step (%one) {
      %p = memref.load %pixels[%i] : memref<8294400xi8>
      %x = arith.uitofp %p : i8 to f64
      %scaled = arith.mulf %x, %gain : f64
      %v = arith.addf %scaled, %shift : f64
      %rounded = func.call @kn_round(%v, %max) : (f64, f64) -> i32
      %out = arith.trunci %rounded : i32 to i8
      memref.store %out, %pixels[%i] : memref<8294400xi8>
      scf.reduce
    }
    return
  }

  // Fuse trit expansion and all readout reductions, one writer per output.
  func.func @kn_decode(%table: memref<81xf64>, %words: memref<303xi8>,
      %heads: memref<2727xf64>, %frames: index, %cols: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %six = arith.constant 6 : index
    %nine = arith.constant 9 : index
    %zero = arith.constant 0.0 : f64
    scf.parallel (%i,%c) = (%z,%z) to (%frames,%cols) step (%one,%one) {
      %w = memref.load %words[%i] : memref<303xi8>
      %word = arith.index_castui %w : i8 to index
      %a = arith.divui %word, %nine : index
      %q = arith.divui %word, %three : index
      %m = arith.remui %q, %three : index
      %n = arith.remui %word, %three : index
      %b = arith.addi %m, %three : index
      %d = arith.addi %n, %six : index
      %x = arith.muli %a, %nine : index
      %y = arith.muli %b, %nine : index
      %u = arith.muli %d, %nine : index
      %p = arith.addi %x, %c : index
      %r = arith.addi %y, %c : index
      %s = arith.addi %u, %c : index
      %v = memref.load %table[%p] : memref<81xf64>
      %h = memref.load %table[%r] : memref<81xf64>
      %k = memref.load %table[%s] : memref<81xf64>
      %first = arith.addf %zero, %v : f64
      %sum = arith.addf %first, %h : f64
      %total = arith.addf %sum, %k : f64
      %row = arith.muli %i, %nine : index
      %target = arith.addi %row, %c : index
      memref.store %total, %heads[%target] : memref<2727xf64>
      scf.reduce
    }
    return
  }

  // Full PCM frame. Keep signed magnitude rounding symmetric until saturation.
  func.func @kn_pcm(%pcm: memref<8192xi16>, %knots: memref<18xf64>,
      %head: memref<9xf64>, %n: index, %ch: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = arith.constant 7 : index
    %nil = arith.constant 0 : i32
    %zero = arith.constant 0.0 : f64
    %norm = arith.constant 0.000030517578125 : f64
    %four = arith.constant 4.0 : f64
    %half = arith.constant 0.5 : f64
    %max = arith.constant 32767.0 : f64
    %scale = arith.constant 32768.0 : f64
    scf.parallel (%i) = (%z) to (%n) step (%one) {
      %lane = arith.remui %i, %ch : index
      %id = arith.addi %seven, %lane : index
      %gain = memref.load %head[%id] : memref<9xf64>
      %v = memref.load %pcm[%i] : memref<8192xi16>
      %span = func.call @kn_span(%v, %knots, %lane) : (i16, memref<18xf64>, index) -> f64
      %raw = arith.sitofp %v : i16 to f64
      %x = arith.mulf %raw, %norm : f64
      %base = arith.mulf %x, %four : f64
      %m = arith.mulf %base, %gain : f64
      %res = arith.mulf %span, %half : f64
      %shift = arith.addf %m, %res : f64
      %y = arith.addf %x, %shift : f64
      %a = arith.mulf %y, %scale : f64
      %neg = arith.cmpf olt, %a, %zero : f64
      %b = arith.negf %a : f64
      %abs = arith.select %neg, %b, %a : f64
      %limit = arith.select %neg, %scale, %max : f64
      %r = func.call @kn_round(%abs, %limit) : (f64, f64) -> i32
      %minus = arith.subi %nil, %r : i32
      %signed = arith.select %neg, %minus, %r : i32
      %out = arith.trunci %signed : i32 to i16
      memref.store %out, %pcm[%i] : memref<8192xi16>
      scf.reduce
    }
    return
  }
}
