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
}
