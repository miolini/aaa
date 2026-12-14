  // Compact cubic transitions centered on the real S2 decision boundaries.
  // Return reconstruction, input slope and step slope. Positive q only.
  func.func @relax_s2(%res: f32, %q: f32, %radius: f32, %out: memref<3xf32>) {
    %zero = arith.constant 0.0 : f32
    %unit = arith.constant 1.0 : f32
    %two = arith.constant 2.0 : f32
    %three = arith.constant 3.0 : f32
    %six = arith.constant 6.0 : f32
    %half = arith.constant 0.5 : f32
    %zone = arith.constant 0.75 : f32
    %cap = arith.constant 2047.0 : f32
    %small = arith.constant 0.00048828125 : f32
    %wide = arith.constant 0.25 : f32
    %r0 = arith.maximumf %radius, %small : f32
    %r = arith.minimumf %r0, %wide : f32
    %width = arith.mulf %two, %r : f32
    %sc = arith.divf %res, %q : f32
    %a = math.absf %sc : f32
    %x = arith.minimumf %a, %cap : f32
    %bin = math.floor %x : f32
    %empty = arith.cmpf oeq, %bin, %zero : f32
    %next = arith.addf %bin, %half : f32
    %threshold = arith.select %empty, %zone, %next : f32
    %offset = arith.subf %x, %threshold : f32
    %u = arith.divf %offset, %width : f32
    %v = arith.addf %u, %half : f32
    %low = arith.maximumf %v, %zero : f32
    %t = arith.minimumf %low, %unit : f32
    %twice = arith.mulf %two, %t : f32
    %factor = arith.subf %three, %twice : f32
    %square = arith.mulf %t, %t : f32
    %s = arith.mulf %square, %factor : f32
    %value = arith.addf %bin, %s : f32
    %sym = math.copysign %value, %sc : f32
    %result = arith.mulf %q, %sym : f32
    %other = arith.subf %unit, %t : f32
    %p = arith.mulf %t, %other : f32
    %ds = arith.mulf %p, %six : f32
    %dx = arith.divf %ds, %width : f32
    %term = arith.mulf %sc, %dx : f32
    %dq = arith.subf %sym, %term : f32
    %i = arith.constant 0 : index
    %j = arith.constant 1 : index
    %k = arith.constant 2 : index
    memref.store %result, %out[%i] : memref<3xf32>
    memref.store %dx, %out[%j] : memref<3xf32>
    memref.store %dq, %out[%k] : memref<3xf32>
    return
  }
