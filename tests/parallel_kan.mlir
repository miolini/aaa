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
}
