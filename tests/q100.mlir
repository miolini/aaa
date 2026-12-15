// A causal two input KAN per partially decoded byte prefix. Each edge
// has nine signed knots. All updates use deterministic integer arithmetic.
module {
  func.func private @edge(%w: memref<4608xi16>, %base: index, %x: i32,
      %error: i32) -> i32 {
    %z = arith.constant 0 : i32
    %u = arith.constant 1 : index
    %seven = arith.constant 7 : i32
    %five = arith.constant 5 : i32
    %one = arith.constant 32 : i32
    %unit = arith.constant 2048 : i32
    %min = arith.constant -16384 : i32
    %max = arith.constant 16384 : i32
    %bin = arith.shrui %x,%five : i32
    %j = arith.minui %bin,%seven : i32
    %pos = arith.index_castui %j : i32 to index
    %a = arith.addi %base,%pos : index
    %b = arith.addi %a,%u : index
    %offset = arith.shli %j,%five : i32
    %r = arith.subi %x,%offset : i32
    %l = arith.subi %one,%r : i32
    %w0 = memref.load %w[%a] : memref<4608xi16>
    %w1 = memref.load %w[%b] : memref<4608xi16>
    %p = arith.extsi %w0 : i16 to i32
    %q = arith.extsi %w1 : i16 to i32
    %v0 = arith.muli %l,%p : i32
    %v1 = arith.muli %r,%q : i32
    %out = arith.addi %v0,%v1 : i32
    %train = arith.cmpi ne,%error,%z : i32
    scf.if %train {
      %g0 = arith.muli %l,%error : i32
      %g1 = arith.muli %r,%error : i32
      %d0 = arith.divsi %g0,%unit : i32
      %d1 = arith.divsi %g1,%unit : i32
      %x0 = arith.addi %p,%d0 : i32
      %x1 = arith.addi %q,%d1 : i32
      %l0 = arith.maxsi %x0,%min : i32
      %l1 = arith.maxsi %x1,%min : i32
      %c0 = arith.minsi %l0,%max : i32
      %c1 = arith.minsi %l1,%max : i32
      %a0 = arith.trunci %c0 : i32 to i16
      %a1 = arith.trunci %c1 : i32 to i16
      memref.store %a0,%w[%a] : memref<4608xi16>
      memref.store %a1,%w[%b] : memref<4608xi16>
    }
    return %out : i32
  }

  func.func @q100_kan(%model: memref<4608xi16>,%prefix: index,%prev: i32,%pop: i32,%error: i32) -> i32 {
    %pitch = arith.constant 18 : index
    %size = arith.constant 9 : index
    %start = arith.muli %prefix,%pitch : index
    %other = arith.addi %start,%size : index
    %origin = arith.constant 0 : i32
    %scale = arith.constant 7 : i32
    %eight = arith.constant 8 : i32
    %offset = arith.constant 32 : i32
    %absent = arith.cmpi eq,%prev,%origin : i32
    %t = arith.muli %prev,%scale : i32
    %bin = arith.divui %t,%eight : i32
    %positive = arith.addi %bin,%offset : i32
    %x = arith.select %absent,%origin,%positive : i32
    %y = arith.muli %pop,%eight : i32
    %a = func.call @edge(%model,%start,%x,%error) : (memref<4608xi16>,index,i32,i32) -> i32
    %b = func.call @edge(%model,%other,%y,%error) : (memref<4608xi16>,index,i32,i32) -> i32
    %sum = arith.addi %a,%b : i32
    %mid = arith.constant 2048 : i32
    %peak = arith.constant 2047 : i32
    %k = arith.constant 8192 : i32
    %mag = math.absi %sum : i32
    %den = arith.addi %mag,%k : i32
    %num = arith.muli %sum,%peak : i32
    %d = arith.divsi %num,%den : i32
    %prob = arith.addi %mid,%d : i32
    return %prob : i32
  }
}
