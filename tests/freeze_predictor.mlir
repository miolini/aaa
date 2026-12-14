    %start = arith.constant true
    %train = scf.for %k = %ten to %end step %one iter_args(%empty = %start) -> i1 {
      %v = memref.load %prev[%k] : memref<910xf32>
      %eq = arith.cmpf oeq, %v, %z : f32
      %all = arith.andi %empty, %eq : i1
      scf.yield %all : i1
    }
    %frozenRate = arith.constant 0.03125 : f32
    %rate = arith.select %train, %frozenRate, %z : f32
