module {
  // Parallel evaluation at all three reachable locations per learned edge.
  // Store in the same axis, trit, output order as the frozen decoder.
  func.func @kn_prepare(%raw: memref<81xf64>, %table: memref<81xf64>, %cols: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %nine = arith.constant 9 : index
    %span = arith.constant 27 : index
    %q = arith.constant 0.25 : f64
    %p = arith.constant 0.75 : f64
    scf.parallel (%axis,%c) = (%z,%z) to (%three,%cols) step (%one,%one) {
      %row = arith.muli %axis, %cols : index
      %id = arith.addi %row, %c : index
      %i = arith.muli %id, %three : index
      %j = arith.addi %i, %one : index
      %k = arith.addi %i, %two : index
      %a = memref.load %raw[%i] : memref<81xf64>
      %b = memref.load %raw[%j] : memref<81xf64>
      %d = memref.load %raw[%k] : memref<81xf64>
      %center = arith.mulf %b, %p : f64
      %left = arith.mulf %a, %q : f64
      %right = arith.mulf %d, %q : f64
      %lo = arith.addf %left, %center : f64
      %hi = arith.addf %center, %right : f64
      %base = arith.muli %axis, %span : index
      %x = arith.addi %base, %c : index
      %y = arith.addi %x, %nine : index
      %w = arith.addi %y, %nine : index
      memref.store %lo, %table[%x] : memref<81xf64>
      memref.store %b, %table[%y] : memref<81xf64>
      memref.store %hi, %table[%w] : memref<81xf64>
      scf.reduce
    }
    return
  }
}
