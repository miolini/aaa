  func.func @edge_forward(%input: memref<12xf32>, %w: memref<4096xf32>, %output: memref<12xf32>) {
    %in6 = memref.alloca() : memref<6xf32>
    %out4 = memref.alloca() : memref<4xf32>
    %h16 = memref.alloca() : memref<16xf32>
    %audioBase = arith.constant 3840 : index
    %useKan = arith.constant true
    // INSERT PCM CONSTANTS
    %v = vector.load %input[%c0] : memref<12xf32>, vector<6xf32>
    vector.store %v, %in6[%c0] : memref<6xf32>, vector<6xf32>
    // INSERT PCM FORWARD
    %pred = vector.load %out4[%c0] : memref<4xf32>, vector<4xf32>
    vector.store %pred, %output[%c0] : memref<12xf32>, vector<4xf32>
    return
  }

  // Differentiate the four normalized samples before PCM packing.
  // Include both the spline and the rational SiLU path to the input.
  func.func @edge_backward(%input: memref<12xf32>, %w: memref<4096xf32>, %output: memref<12xf32>, %seed: memref<12xf32>, %g: memref<12xf32>) {
    // INSERT PCM CONSTANTS
    %base = arith.constant 3840 : index
    %zero = arith.constant 0.0 : f32
    %unit = arith.constant 1.0 : f32
    %half = arith.constant 0.5 : f32
    %four = arith.constant 4.0 : f32
    %d = memref.alloca() : memref<4xf32>
    scf.for %o = %c0 to %c4 step %c1 {
      %y = memref.load %output[%o] : memref<12xf32>
      %dy = memref.load %seed[%o] : memref<12xf32>
      %a = math.absf %y : f32
      %s = arith.subf %unit, %a : f32
      %jac = arith.mulf %s, %s : f32
      %dl = arith.mulf %dy, %jac : f32
      memref.store %dl, %d[%o] : memref<4xf32>
    }
    scf.for %i = %c0 to %c6 step %c1 {
      %x = memref.load %input[%i] : memref<12xf32>
      %a = math.absf %x : f32
      %inside = arith.cmpf olt, %a, %half : f32
      %scale = arith.select %inside, %four, %zero : f32
      %dx = scf.for %o = %c0 to %c4 step %c1 iter_args(%sum = %zero) -> f32 {
        %row = arith.muli %o, %c6 : index
        %edge = arith.addi %row, %i : index
        %pos = arith.addi %edge, %c2228 : index
        %skip = memref.load %w[%pos] : memref<4096xf32>
        %l, %r, %fl, %fr = func.call @cross_basis(%x,%base,%edge) : (f32,index,index) -> (index,index,f32,f32)
        %left = memref.load %w[%l] : memref<4096xf32>
        %right = memref.load %w[%r] : memref<4096xf32>
        %diff = arith.subf %right, %left : f32
        %spline = arith.mulf %diff, %scale : f32
        %slope = arith.addf %skip, %spline : f32
        %dl = memref.load %d[%o] : memref<4xf32>
        %v = arith.mulf %dl, %slope : f32
        %next = arith.addf %sum, %v : f32
        scf.yield %next : f32
      }
      memref.store %dx, %g[%i] : memref<12xf32>
    }
    scf.for %j = %c0 to %c16 step %c1 {
      %bi = arith.addi %c2144, %j : index
      %bias = memref.load %w[%bi] : memref<4096xf32>
      %row = arith.muli %j, %c6 : index
      %start = arith.addi %c2048, %row : index
      %a = scf.for %i = %c0 to %c6 step %c1 iter_args(%sum = %bias) -> f32 {
        %wi = arith.addi %start, %i : index
        %coef = memref.load %w[%wi] : memref<4096xf32>
        %x = memref.load %input[%i] : memref<12xf32>
        %v = arith.mulf %coef, %x : f32
        %next = arith.addf %sum, %v : f32
        scf.yield %next : f32
      }
      %dh = scf.for %o = %c0 to %c4 step %c1 iter_args(%sum = %zero) -> f32 {
        %r = arith.muli %o, %c16 : index
        %p = arith.addi %r, %c2160 : index
        %wi = arith.addi %p, %j : index
        %coef = memref.load %w[%wi] : memref<4096xf32>
        %dl = memref.load %d[%o] : memref<4xf32>
        %v = arith.mulf %coef, %dl : f32
        %next = arith.addf %sum, %v : f32
        scf.yield %next : f32
      }
      %gate = func.call @sigmoid_r(%a) : (f32) -> f32
      %aa = math.absf %a : f32
      %den = arith.addf %unit, %aa : f32
      %square = arith.mulf %den, %den : f32
      %part = arith.divf %a, %square : f32
      %term = arith.mulf %half, %part : f32
      %slope = arith.addf %gate, %term : f32
      %da = arith.mulf %dh, %slope : f32
      scf.for %i = %c0 to %c6 step %c1 {
        %wi = arith.addi %start, %i : index
        %coef = memref.load %w[%wi] : memref<4096xf32>
        %old = memref.load %g[%i] : memref<12xf32>
        %dx = arith.mulf %coef, %da : f32
        %new = arith.addf %old, %dx : f32
        memref.store %new, %g[%i] : memref<12xf32>
      }
    }
    return
  }
