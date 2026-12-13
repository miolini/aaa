// Two learned univariate spline edges summed in log odds space. The inputs
// are a Q12 neural prior and a causal exponential history of observed bits.
// Each network starts at identity. No labels are available to prediction.
module {
  func.func private @edge(%s: memref<19xf32>, %base: index, %x: f32, %step: f32) -> f32 {
    %one = arith.constant 1 : index
    %unit = arith.constant 1.0 : f32
    %eight = arith.constant 8.0 : f32
    %seven = arith.constant 7 : i32
    %t = arith.mulf %x, %eight : f32
    %i = arith.fptosi %t : f32 to i32
    %lo = arith.minsi %i, %seven : i32
    %k = arith.index_cast %lo : i32 to index
    %a = arith.addi %base, %k : index
    %b = arith.addi %a, %one : index
    %left = arith.sitofp %lo : i32 to f32
    %f = arith.subf %t, %left : f32
    %g = arith.subf %unit, %f : f32
    %u = memref.load %s[%a] : memref<19xf32>
    %v = memref.load %s[%b] : memref<19xf32>
    %l = arith.mulf %g, %u : f32
    %r = arith.mulf %f, %v : f32
    %y = arith.addf %l, %r : f32
    %du = arith.mulf %step, %g : f32
    %dv = arith.mulf %step, %f : f32
    %p = arith.addf %u, %du : f32
    %q = arith.addf %v, %dv : f32
    memref.store %p, %s[%a] : memref<19xf32>
    memref.store %q, %s[%b] : memref<19xf32>
    return %y : f32
  }

  func.func @prior_spline(%s: memref<19xf32>, %zero: i32, %label: i32, %prediction: i32) -> i32 {
    %z = arith.constant 0 : index
    %second = arith.constant 9 : index
    %memory = arith.constant 18 : index
    %none = arith.constant 0 : i32
    %train = arith.cmpi sge, %label, %none : i32
    %unit = arith.constant 1.0 : f32
    %half = arith.constant 0.5 : f32
    %nil = arith.constant 0.0 : f32
    %scale = arith.constant 4096.0 : f32
    %rate = arith.constant 0.125 : f32
    %p = arith.sitofp %zero : i32 to f32
    %q = arith.divf %p, %scale : f32
    %x = arith.subf %unit, %q : f32
    %history = memref.load %s[%memory] : memref<19xf32>
    %step = scf.if %train -> f32 {
      // Negative cross entropy gradient wrt the summed logit.
      %v = arith.sitofp %prediction : i32 to f32
      %p0 = arith.divf %v, %scale : f32
      %p1 = arith.subf %unit, %p0 : f32
      %y = arith.sitofp %label : i32 to f32
      %diff = arith.subf %y, %p1 : f32
      %d = arith.mulf %rate, %diff : f32
      %change = arith.subf %y, %history : f32
      %move = arith.mulf %change, %rate : f32
      %next = arith.addf %history, %move : f32
      memref.store %next, %s[%memory] : memref<19xf32>
      scf.yield %d : f32
    } else {
      scf.yield %nil : f32
    }
    %a = func.call @edge(%s, %z, %x, %step) : (memref<19xf32>, index, f32, f32) -> f32
    %b = func.call @edge(%s, %second, %history, %step) : (memref<19xf32>, index, f32, f32) -> f32
    %result = scf.if %train -> i32 {
      scf.yield %none : i32
    } else {
      %offset = arith.addf %a, %b : f32
      %gain = math.exp %offset : f32
      %m = arith.mulf %x, %gain : f32
      %den = arith.addf %q, %m : f32
      %out = arith.divf %p, %den : f32
      %biased = arith.addf %out, %half : f32
      %int = arith.fptosi %biased : f32 to i32
      %min = arith.constant 1 : i32
      %max = arith.constant 4095 : i32
      %low = arith.maxsi %int, %min : i32
      %bounded = arith.minsi %low, %max : i32
      scf.yield %bounded : i32
    }
    return %result : i32
  }
}
