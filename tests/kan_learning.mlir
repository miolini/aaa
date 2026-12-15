module {
  // Packed KN41 head gradient. Caller supplies dL per head output after
  // differentiating synthesis. KN42's bypass has zero derivative.
  func.func @kn_reduce(%words: memref<303xi8>, %dy: memref<2727xf64>,
      %dw: memref<81xf64>, %frames: index, %cols: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %nine = arith.constant 9 : index
    %skip = arith.constant 54 : index
    %zero = arith.constant 0.0 : f64
    %q = arith.constant 0.25 : f64
    %u = arith.constant 1.0 : f64
    %t = arith.constant 0.75 : f64
    %size = arith.muli %cols, %nine : index
    // A single writer owns each knot. Frame order matches a serial scatter.
    scf.parallel (%i) = (%z) to (%size) step (%one) {
      %k = arith.remui %i, %three : index
      %edge = arith.divui %i, %three : index
      %c = arith.remui %edge, %cols : index
      %axis = arith.divui %edge, %cols : index
      %a = arith.cmpi eq, %axis, %z : index
      %b = arith.cmpi eq, %axis, %one : index
      %last = arith.select %b, %three, %one : index
      %div = arith.select %a, %nine, %last : index
      %mid = arith.cmpi eq, %k, %one : index
      %sum = scf.for %f = %z to %frames step %one iter_args(%acc = %zero) -> (f64) {
        %byte = memref.load %words[%f] : memref<303xi8>
        %w = arith.index_castui %byte : i8 to index
        %active = arith.cmpi ult, %w, %skip : index
        %d = arith.divui %w, %div : index
        %x = arith.remui %d, %three : index
        %exact = arith.cmpi eq, %x, %one : index
        %match = arith.cmpi eq, %k, %x : index
        %central = arith.select %exact, %u, %t : f64
        %outer = arith.select %match, %q, %zero : f64
        %basis = arith.select %mid, %central, %outer : f64
        %nz = arith.cmpf ogt, %basis, %zero : f64
        %hit = arith.andi %nz, %active : i1
        %next = scf.if %hit -> (f64) {
          %start = arith.muli %f, %nine : index
          %idx = arith.addi %start, %c : index
          %y = memref.load %dy[%idx] : memref<2727xf64>
          %delta = arith.mulf %basis, %y : f64
          %s = arith.addf %acc, %delta : f64
          scf.yield %s : f64
        } else {
          scf.yield %acc : f64
        }
        scf.yield %next : f64
      }
      memref.store %sum, %dw[%i] : memref<81xf64>
      scf.reduce
    }
    return
  }
  func.func @kn_moments(
      %grad: memref<4096xf32>,
      %m: memref<4096xf32>,
      %v: memref<4096xf32>,
      %lo: index, %hi: index, %long: i1) {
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
    %gc_hi = arith.constant 2.0 : f32
    %gc_lo = arith.constant -2.0 : f32

    scf.parallel (%i) = (%lo) to (%hi) step (%c1) {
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
      }
      scf.reduce
    }
    return
  }
  // Per tile fault bitmap. Evaluate the unscaled gradient before clipping.
  func.func @kn_check(%g: memref<4096xf32>, %scale: f32, %bad: memref<64xi32>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %n = arith.constant 64 : index
    %ok = arith.constant 0 : i32
    %inf = arith.constant 0x7F800000 : f32
    scf.parallel (%i) = (%z) to (%n) step (%one) {
      %lo = arith.muli %i, %n : index
      %hi = arith.addi %lo, %n : index
      %flag = scf.for %j = %lo to %hi step %one iter_args(%acc = %ok) -> (i32) {
        %x = memref.load %g[%j] : memref<4096xf32>
        %y = arith.mulf %x, %scale : f32
        %a = math.absf %y : f32
        %badval = arith.cmpf uge, %a, %inf : f32
        %bit = arith.extui %badval : i1 to i32
        %next = arith.ori %acc, %bit : i32
        scf.yield %next : i32
      }
      memref.store %flag, %bad[%i] : memref<64xi32>
      scf.reduce
    }
    return
  }
  // Run once per buffer. The entire flag vector must be stable across
  // all four launches. A retry always reloads live state unconditionally.
  func.func @kn_transfer(%live: memref<4096xf32>, %scratch: memref<4096xf32>,
      %flags: memref<64xi32>, %commit: i1) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %width = arith.constant 64 : index
    %clear = arith.constant 0 : i32
    scf.parallel (%t) = (%z) to (%width) step (%one) {
      %base = arith.muli %t, %width : index
      %hi = arith.addi %base, %width : index
      scf.if %commit {
        %bad = scf.for %j = %z to %width step %one iter_args(%x = %clear) -> (i32) {
          %y = memref.load %flags[%j] : memref<64xi32>
          %next = arith.ori %x, %y : i32
          scf.yield %next : i32
        }
        %ok = arith.cmpi eq, %bad, %clear : i32
        scf.if %ok {
          scf.for %i = %base to %hi step %one {
            %v = memref.load %scratch[%i] : memref<4096xf32>
            memref.store %v, %live[%i] : memref<4096xf32>
          }
        }
      } else {
        scf.for %i = %base to %hi step %one {
          %v = memref.load %live[%i] : memref<4096xf32>
          memref.store %v, %scratch[%i] : memref<4096xf32>
        }
      }
      scf.reduce
    }
    return
  }
}
