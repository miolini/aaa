// Pure MLIR SIMD smoke kernel verifying bare-ptr memref ABI & ARM64 NEON vectorization
module {
  func.func @aaa_smoke_vec_add(
      %a: memref<1073741824xf32>,
      %b: memref<1073741824xf32>,
      %out: memref<1073741824xf32>,
      %n: i64) {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %ni = arith.index_cast %n : i64 to index
    %scale = arith.constant dense<2.0> : vector<4xf32>
    scf.for %i = %c0 to %ni step %c4 {
      %va = vector.load %a[%i] : memref<1073741824xf32>, vector<4xf32>
      %vb = vector.load %b[%i] : memref<1073741824xf32>, vector<4xf32>
      %prod = arith.mulf %va, %scale : vector<4xf32>
      %sum = arith.addf %prod, %vb : vector<4xf32>
      vector.store %sum, %out[%i] : memref<1073741824xf32>, vector<4xf32>
    }
    return
  }
}
