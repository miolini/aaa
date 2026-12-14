  // First six coordinates are visual, the remaining four are the audio
  // preactivations. Use the encoder's exact gain and shift projection.
  func.func private @film_values(%input: memref<12xf32>, %w: memref<4096xf32>,
                                %gamma: memref<4xf32>, %beta: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c2560 = arith.constant 2560 : index
    %c2584 = arith.constant 2584 : index
    %c2588 = arith.constant 2588 : index
    %c2612 = arith.constant 2612 : index
    %f1 = arith.constant 1.0 : f32
    %gam = memref.alloca() : memref<4xf32>
    %bet = memref.alloca() : memref<4xf32>
    %g_v = memref.alloca() : memref<8xf32>
    %rgb = vector.load %input[%c0] : memref<12xf32>, vector<6xf32>
    vector.store %rgb, %g_v[%c0] : memref<8xf32>, vector<6xf32>
    // INSERT MODULATION
    memref.copy %gam, %gamma : memref<4xf32> to memref<4xf32>
    memref.copy %bet, %beta : memref<4xf32> to memref<4xf32>
    return
  }

  func.func @edge_forward(%input: memref<12xf32>, %w: memref<4096xf32>, %output: memref<12xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %gam = memref.alloca() : memref<4xf32>
    %bet = memref.alloca() : memref<4xf32>
    func.call @film_values(%input,%w,%gam,%bet) : (memref<12xf32>,memref<4096xf32>,memref<4xf32>,memref<4xf32>) -> ()
    scf.for %o = %c0 to %c4 step %c1 {
      %pos = arith.addi %o, %c6 : index
      %acc = memref.load %input[%pos] : memref<12xf32>
      %a = memref.load %gam[%o] : memref<4xf32>
      %b = memref.load %bet[%o] : memref<4xf32>
      %s = arith.mulf %acc, %a : f32
      %fm = arith.addf %s, %b : f32
      %audio = arith.constant true
      %y = func.call @analysis_edge(%fm,%w,%o,%audio) : (f32,memref<4096xf32>,index,i1) -> f32
      memref.store %y, %output[%o] : memref<12xf32>
    }
    return
  }

  func.func @edge_backward(%input: memref<12xf32>, %w: memref<4096xf32>, %output: memref<12xf32>, %seed: memref<12xf32>, %g: memref<12xf32>) {
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %four = arith.constant 4.0 : f32
    %half = arith.constant 0.5 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %gain = arith.constant 2560 : index
    %bias = arith.constant 2588 : index
    %edge = arith.constant 3424 : index
    %gam = memref.alloca() : memref<4xf32>
    %bet = memref.alloca() : memref<4xf32>
    func.call @film_values(%input,%w,%gam,%bet) : (memref<12xf32>,memref<4096xf32>,memref<4xf32>,memref<4xf32>) -> ()
    scf.for %i = %c0 to %c6 step %c1 {
      memref.store %zero, %g[%i] : memref<12xf32>
    }
    scf.for %o = %c0 to %c4 step %c1 {
      %pos = arith.addi %o, %c6 : index
      %x = memref.load %input[%pos] : memref<12xf32>
      %a = memref.load %gam[%o] : memref<4xf32>
      %b = memref.load %bet[%o] : memref<4xf32>
      %s = arith.mulf %x, %a : f32
      %fm = arith.addf %s, %b : f32
      %l, %r, %fl, %fr = func.call @cross_basis(%fm,%edge,%o) : (f32,index,index) -> (index,index,f32,f32)
      %wl = memref.load %w[%l] : memref<4096xf32>
      %wr = memref.load %w[%r] : memref<4096xf32>
      %diff = arith.subf %wr, %wl : f32
      %abs = math.absf %fm : f32
      %inside = arith.cmpf olt, %abs, %half : f32
      %scale = arith.select %inside, %four, %zero : f32
      %spline = arith.mulf %scale, %diff : f32
      %slope = arith.addf %one, %spline : f32
      %dy = memref.load %seed[%o] : memref<12xf32>
      %dz = arith.mulf %dy, %slope : f32
      %dx = arith.mulf %dz, %a : f32
      memref.store %dx, %g[%pos] : memref<12xf32>
      %gt = arith.subf %a, %one : f32
      %ga = math.absf %gt : f32
      %ba = math.absf %b : f32
      %ag = arith.subf %one, %ga : f32
      %ab = arith.subf %one, %ba : f32
      %dg = arith.mulf %ag, %ag : f32
      %db = arith.mulf %ab, %ab : f32
      %dgx = arith.mulf %dg, %x : f32
      %row = arith.muli %o, %c6 : index
      scf.for %i = %c0 to %c6 step %c1 {
        %off = arith.addi %row, %i : index
        %gp = arith.addi %off, %gain : index
        %bp = arith.addi %off, %bias : index
        %gw = memref.load %w[%gp] : memref<4096xf32>
        %bw = memref.load %w[%bp] : memref<4096xf32>
        %gv = arith.mulf %gw, %dgx : f32
        %bv = arith.mulf %bw, %db : f32
        %v = arith.addf %gv, %bv : f32
        %dv = arith.mulf %v, %dz : f32
        %old = memref.load %g[%i] : memref<12xf32>
        %next = arith.addf %old, %dv : f32
        memref.store %next, %g[%i] : memref<12xf32>
      }
    }
    return
  }
