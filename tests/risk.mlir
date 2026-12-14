module {
  // Causal first absolute moment. One linear spline for each coordinate.
  // Bound the input to [0,1] and train the two participating knots only
  // after returning the estimate from the preceding state.
  func.func @risk_step(%bank: memref<50xf32>, %lane: index, %u: f32,
      %target: f32, %reset: i64, %initial: f32) -> f32 {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %five = arith.constant 5 : index
    %i0 = arith.constant 0 : i64
    %nil = arith.constant 0.0 : f32
    %unit = arith.constant 1.0 : f32
    %gain = arith.constant 4.0 : f32
    %lr = arith.constant 0.125 : f32
    %start = arith.muli %lane, %five : index
    %ref = arith.cmpi ne, %reset, %i0 : i64
    scf.if %ref {
      scf.for %j = %z to %five step %one {
        %k = arith.addi %start, %j : index
        memref.store %initial, %bank[%k] : memref<50xf32>
      }
    }
    %lo = arith.maximumf %nil, %u : f32
    %x = arith.minimumf %lo, %unit : f32
    %v = arith.mulf %x, %gain : f32
    %idx = arith.fptoui %v : f32 to i32
    %pos = arith.index_cast %idx : i32 to index
    %i = arith.minui %three, %pos : index
    %j = arith.index_cast %i : index to i32
    %jf = arith.uitofp %j : i32 to f32
    %r = arith.subf %v, %jf : f32
    %l = arith.subf %unit, %r : f32
    %a = arith.addi %start, %i : index
    %b = arith.addi %a, %one : index
    %wl = memref.load %bank[%a] : memref<50xf32>
    %wr = memref.load %bank[%b] : memref<50xf32>
    %p = arith.mulf %wl, %l : f32
    %q = arith.mulf %wr, %r : f32
    %estimate = arith.addf %p, %q : f32
    %e = arith.subf %target, %estimate : f32
    %step = arith.mulf %e, %lr : f32
    %dl = arith.mulf %l, %step : f32
    %dr = arith.mulf %r, %step : f32
    %al = arith.addf %wl, %dl : f32
    %ar = arith.addf %wr, %dr : f32
    %pl = arith.maximumf %al, %nil : f32
    %pr = arith.maximumf %ar, %nil : f32
    memref.store %pl, %bank[%a] : memref<50xf32>
    memref.store %pr, %bank[%b] : memref<50xf32>
    return %estimate : f32
  }
}
