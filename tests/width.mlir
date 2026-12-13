// Reproduce the dynamic flattened index calculation in aaa_joint_shift.
// The boundary case tests offset arithmetic only, with no dereference.
module {
  func.func @row_offset(%r: i64, %stride: i64, %lane: i64) -> i64 {
    %i = arith.index_cast %r : i64 to index
    %nc = arith.index_cast %stride : i64 to index
    %c = arith.index_cast %lane : i64 to index
    %row = arith.muli %i, %nc : index
    %p = arith.addi %row, %c : index
    %out = arith.index_cast %p : index to i64
    return %out : i64
  }
  func.func @main() -> i32 {
    %r = arith.constant 65536 : i64
    %s = arith.constant 65537 : i64
    %c = arith.constant 5 : i64
    %expected = arith.constant 4295032837 : i64
    %v = func.call @row_offset(%r, %s, %c) : (i64,i64,i64) -> i64
    %bad = arith.cmpi ne, %v, %expected : i64
    %code = arith.extui %bad : i1 to i32
    return %code : i32
  }
}
