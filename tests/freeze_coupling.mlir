    %first = arith.constant 3600 : index
    %last = arith.constant 3840 : index
    %nil = arith.constant 0.0 : f32
    %start = arith.constant true
    %train = scf.for %k = %first to %last step %one iter_args(%empty = %start) -> i1 {
      %v = memref.load %w[%k] : memref<4096xf32>
      %eq = arith.cmpf oeq, %v, %nil : f32
      %all = arith.andi %empty, %eq : i1
      scf.yield %all : i1
    }
