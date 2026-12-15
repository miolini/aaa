// The first edge layer receives scaled G, B, R and native PCM RMS.
// One basis is shared by all three outgoing learned functions.
module {
  func.func @analysis_basis(%x: memref<1212xf64>, %k: memref<1212xi64>,
      %left: memref<1212xf64>, %right: memref<1212xf64>,
      %count: index, %policy: i64) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %zero = arith.constant 0.0 : f64
    %unit = arith.constant 1.0 : f64
    %two = arith.constant 2.0 : f64
    %high = arith.constant 8.0 : f64
    %last = arith.constant 7 : i64
    %soft = arith.constant 22 : i64
    %tails = arith.cmpi eq, %policy, %soft : i64
    scf.parallel (%i) = (%z) to (%count) step (%one) {
      %v = memref.load %x[%i] : memref<1212xf64>
      %pos = arith.cmpf ogt, %v, %zero : f64
      %p = arith.select %pos, %v, %zero : f64
      %above = arith.cmpf ogt, %p, %high : f64
      %u = arith.select %above, %high, %p : f64
      %raw = arith.fptoui %u : f64 to i64
      %end = arith.cmpi ugt, %raw, %last : i64
      %j = arith.select %end, %last, %raw : i64
      %base = arith.uitofp %j : i64 to f64
      %core = arith.subf %u, %base : f64
      %dist = arith.subf %v, %u : f64
      %neg = arith.negf %dist : f64
      %abs = arith.select %pos, %dist, %neg : f64
      %twice = arith.mulf %abs, %two : f64
      %den = arith.addf %twice, %unit : f64
      %extra = arith.divf %dist, %den : f64
      %shift = arith.select %tails, %extra, %zero : f64
      %r = arith.addf %core, %shift : f64
      %l = arith.subf %unit, %r : f64
      memref.store %j, %k[%i] : memref<1212xi64>
      memref.store %l, %left[%i] : memref<1212xf64>
      memref.store %r, %right[%i] : memref<1212xf64>
      scf.reduce
    }
    return
  }

  // Fourth input is the frame's native waveform RMS. It has a separate
  // learned edge into each of the same three outputs as the RGB lanes.
  func.func @analysis_edges(%k: memref<1212xi64>, %left: memref<1212xf64>,
      %right: memref<1212xf64>, %theta: memref<512xf64>,
      %edges: memref<3636xf64>, %frames: index, %active: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %four = arith.constant 4 : index
    %nine = arith.constant 9 : index
    scf.parallel (%f,%lane,%out) = (%z,%z,%z) to (%frames,%active,%three) step (%one,%one,%one) {
      %row = arith.muli %f, %four : index
      %id = arith.addi %row, %lane : index
      %v = memref.load %k[%id] : memref<1212xi64>
      %j = arith.index_cast %v : i64 to index
      %l = memref.load %left[%id] : memref<1212xf64>
      %r = memref.load %right[%id] : memref<1212xf64>
      %start = arith.muli %lane, %three : index
      %edge = arith.addi %start, %out : index
      %off = arith.muli %edge, %nine : index
      %i = arith.addi %off, %j : index
      %next = arith.addi %i, %one : index
      %a = memref.load %theta[%i] : memref<512xf64>
      %b = memref.load %theta[%next] : memref<512xf64>
      %p = arith.mulf %a, %l : f64
      %q = arith.mulf %b, %r : f64
      %y = arith.addf %p, %q : f64
      %base = arith.muli %id, %three : index
      %dst = arith.addi %base, %out : index
      memref.store %y, %edges[%dst] : memref<3636xf64>
      scf.reduce
    }
    return
  }

  // One writer per latent component. Keep the original floating point
  // reduction order independent of warp width and device scheduling.
  func.func @analysis_reduce(%edges: memref<3636xf64>, %latent: memref<909xf64>,
      %frames: index, %active: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %twelve = arith.constant 12 : index
    %zero = arith.constant 0.0 : f64
    scf.parallel (%f,%axis) = (%z,%z) to (%frames,%three) step (%one,%one) {
      %base = arith.muli %f, %twelve : index
      %col = arith.addi %base, %axis : index
      %sum = scf.for %i = %z to %active step %one iter_args(%s = %zero) -> f64 {
        %stride = arith.muli %i, %three : index
        %j = arith.addi %col, %stride : index
        %v = memref.load %edges[%j] : memref<3636xf64>
        %next = arith.addf %s, %v : f64
        scf.yield %next : f64
      }
      %row = arith.muli %f, %three : index
      %dst = arith.addi %row, %axis : index
      memref.store %sum, %latent[%dst] : memref<909xf64>
      scf.reduce
    }
    return
  }

  // Packed full GBR frame. Parallel lanes stride over each entire plane.
  // Launch the final reduction only after the partial sums are visible.
  func.func @plane_sum(%rgb: memref<24883200xi8>, %partial: memref<768xi64>, %area: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %lanes = arith.constant 256 : index
    %zero = arith.constant 0 : i64
    scf.parallel (%c,%i) = (%z,%z) to (%three,%lanes) step (%one,%one) {
      %offset = arith.muli %c, %area : index
      %s = scf.for %k = %i to %area step %lanes iter_args(%acc = %zero) -> i64 {
        %p = arith.addi %offset, %k : index
        %v = memref.load %rgb[%p] : memref<24883200xi8>
        %w = arith.extui %v : i8 to i64
        %next = arith.addi %acc, %w : i64
        scf.yield %next : i64
      }
      %row = arith.muli %c, %lanes : index
      %p = arith.addi %row, %i : index
      memref.store %s, %partial[%p] : memref<768xi64>
      scf.reduce
    }
    return
  }

  func.func @plane_mean(%partial: memref<768xi64>, %mean: memref<3xf64>, %area: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %lanes = arith.constant 256 : index
    %zero = arith.constant 0 : i64
    %n = arith.index_cast %area : index to i64
    %den = arith.uitofp %n : i64 to f64
    scf.parallel (%c) = (%z) to (%three) step (%one) {
      %row = arith.muli %c, %lanes : index
      %s = scf.for %i = %z to %lanes step %one iter_args(%acc = %zero) -> i64 {
        %p = arith.addi %row, %i : index
        %v = memref.load %partial[%p] : memref<768xi64>
        %next = arith.addi %acc, %v : i64
        scf.yield %next : i64
      }
      %num = arith.uitofp %s : i64 to f64
      %v = arith.divf %num, %den : f64
      memref.store %v, %mean[%c] : memref<3xf64>
      scf.reduce
    }
    return
  }

  // Evaluate learned activations directly into each projected coordinate.
  // No global edge tensor or interdependent writes are needed.
  func.func @analysis_project(%k: memref<1212xi64>, %left: memref<1212xf64>,
      %right: memref<1212xf64>, %theta: memref<512xf64>,
      %zout: memref<909xf64>, %frames: index, %active: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %four = arith.constant 4 : index
    %nine = arith.constant 9 : index
    %zero = arith.constant 0.0 : f64
    scf.parallel (%f,%out) = (%z,%z) to (%frames,%three) step (%one,%one) {
      %row = arith.muli %f, %four : index
      %sum = scf.for %lane = %z to %active step %one iter_args(%s = %zero) -> f64 {
        %id = arith.addi %row, %lane : index
        %v = memref.load %k[%id] : memref<1212xi64>
        %j = arith.index_cast %v : i64 to index
        %l = memref.load %left[%id] : memref<1212xf64>
        %r = memref.load %right[%id] : memref<1212xf64>
        %start = arith.muli %lane, %three : index
        %edge = arith.addi %start, %out : index
        %off = arith.muli %edge, %nine : index
        %i = arith.addi %off, %j : index
        %next = arith.addi %i, %one : index
        %a = memref.load %theta[%i] : memref<512xf64>
        %b = memref.load %theta[%next] : memref<512xf64>
        %p = arith.mulf %a, %l : f64
        %q = arith.mulf %b, %r : f64
        %y = arith.addf %p, %q : f64
        %acc = arith.addf %s, %y : f64
        scf.yield %acc : f64
      }
      %base = arith.muli %f, %three : index
      %dst = arith.addi %base, %out : index
      memref.store %sum, %zout[%dst] : memref<909xf64>
      scf.reduce
    }
    return
  }

  // Match the shared fitted origin and per lane range policies in flow.
  func.func @analysis_center(%src: memref<1212xf64>, %dst: memref<1212xf64>,
      %theta: memref<512xf64>, %mid: memref<4xf64>, %expand: memref<4xf64>,
      %frames: index, %active: index, %policy: i64) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %slot = arith.constant 297 : index
    %nil = arith.constant 0.0 : f64
    %center = arith.constant 4.0 : f64
    %two = arith.constant 2 : i64
    %seven = arith.constant 7 : i64
    %shared = arith.cmpi eq, %policy, %two : i64
    %range = arith.cmpi eq, %policy, %seven : i64
    scf.parallel (%f,%lane) = (%z,%z) to (%frames,%active) step (%one,%one) {
      %row = arith.muli %f, %four : index
      %i = arith.addi %row, %lane : index
      %v = memref.load %src[%i] : memref<1212xf64>
      %origin = memref.load %theta[%slot] : memref<512xf64>
      %shift = arith.select %shared, %origin, %nil : f64
      %fixed = arith.subf %v, %shift : f64
      %m = memref.load %mid[%lane] : memref<4xf64>
      %a = memref.load %expand[%lane] : memref<4xf64>
      %delta = arith.subf %fixed, %m : f64
      %prod = arith.mulf %delta, %a : f64
      %wide = arith.addf %prod, %center : f64
      %result = arith.select %range, %wide, %fixed : f64
      memref.store %result, %dst[%i] : memref<1212xf64>
      scf.reduce
    }
    return
  }
}
