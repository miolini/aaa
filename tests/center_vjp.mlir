  // Pull a continuous origin back through joint_mean and softsign pool.
  // The auxiliary summary cotangent can include contributions from the
  // other modality. No derivative through discrete symbol selection.
  func.func @center_backward(%pooled: memref<8xf32>, %aux: memref<10xf32>,
      %dy: memref<1073741824xf32>, %dx: memref<1073741824xf32>,
      %n: i64, %channels: i64, %start: i64) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %nil = arith.constant 0.0 : f32
    %unit = arith.constant 1.0 : f32
    %eps = arith.constant 0.125 : f32
    %cap = arith.constant 8.0 : f32
    %size = arith.index_cast %n : i64 to index
    %cols = arith.index_cast %channels : i64 to index
    %base = arith.index_cast %start : i64 to index
    %f = arith.uitofp %n : i64 to f32
    %count = arith.maximumf %f, %unit : f32
    scf.for %c = %z to %cols step %one {
      %sum = scf.for %i = %z to %size step %one iter_args(%s = %nil) -> f32 {
        %row = arith.muli %i, %cols : index
        %p = arith.addi %row, %c : index
        %v = memref.load %dy[%p] : memref<1073741824xf32>
        %t = arith.addf %s, %v : f32
        scf.yield %t : f32
      }
      %k = arith.addi %base, %c : index
      %dg = memref.load %aux[%k] : memref<10xf32>
      %x = memref.load %pooled[%c] : memref<8xf32>
      %a = math.absf %x : f32
      %d = arith.subf %unit, %a : f32
      %slope = arith.mulf %d, %d : f32
      %outer = arith.cmpf ole, %d, %eps : f32
      %clipped = arith.mulf %slope, %cap : f32
      %jac = arith.select %outer, %clipped, %unit : f32
      %other = arith.mulf %slope, %dg : f32
      %origin = arith.mulf %sum, %jac : f32
      %delta = arith.subf %other, %origin : f32
      %shared = arith.divf %delta, %count : f32
      scf.for %i = %z to %size step %one {
        %row = arith.muli %i, %cols : index
        %p = arith.addi %row, %c : index
        %v = memref.load %dy[%p] : memref<1073741824xf32>
        %grad = arith.addf %v, %shared : f32
        memref.store %grad, %dx[%p] : memref<1073741824xf32>
      }
    }
    return
  }

  // Reference loss in double precision on the actual centered features.
  func.func @center_loss(%input: memref<1073741824xf32>, %scratch: memref<1073741824xf32>,
      %dy: memref<1073741824xf32>, %aux: memref<10xf32>, %pooled: memref<8xf32>,
      %n: i64, %channels: i64, %start: i64) -> f64 {
    %h = memref.alloca() : memref<10xf32>
    %neg = arith.constant -1.0 : f32
    %zero = arith.constant 0.0 : f64
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %size = arith.index_cast %n : i64 to index
    %cols = arith.index_cast %channels : i64 to index
    %base = arith.index_cast %start : i64 to index
    func.call @aaa10_pool_summary(%input,%n,%channels,%pooled) : (memref<1073741824xf32>,i64,i64,memref<8xf32>) -> ()
    %extra = scf.for %c = %z to %cols step %one iter_args(%sum = %zero) -> f64 {
      %x = memref.load %pooled[%c] : memref<8xf32>
      %k = arith.addi %base, %c : index
      %m = func.call @joint_mean(%x) : (f32) -> f32
      memref.store %m, %h[%k] : memref<10xf32>
      %a = memref.load %aux[%k] : memref<10xf32>
      %xd = arith.extf %x : f32 to f64
      %ad = arith.extf %a : f32 to f64
      %v = arith.mulf %xd, %ad : f64
      %s = arith.addf %sum, %v : f64
      scf.yield %s : f64
    }
    func.call @aaa_joint_shift(%input,%scratch,%h,%n,%channels,%start,%neg) : (memref<1073741824xf32>,memref<1073741824xf32>,memref<10xf32>,i64,i64,i64,f32) -> ()
    %len = arith.muli %size, %cols : index
    %loss = scf.for %j = %z to %len step %one iter_args(%sum = %extra) -> f64 {
      %v = memref.load %scratch[%j] : memref<1073741824xf32>
      %a = memref.load %dy[%j] : memref<1073741824xf32>
      %vd = arith.extf %v : f32 to f64
      %ad = arith.extf %a : f32 to f64
      %term = arith.mulf %vd, %ad : f64
      %s = arith.addf %sum, %term : f64
      scf.yield %s : f64
    }
    return %loss : f64
  }
