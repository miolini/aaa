  // Test six additive logits and all twelve continuous RGB responses.
  func.func @edge_forward(%input: memref<12xf32>, %w: memref<4096xf32>, %output: memref<12xf32>) {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %index = arith.constant 1136 : index
    %ones6 = arith.constant dense<1.0> : vector<6xf32>
    %bias = vector.load %w[%index] : memref<4096xf32>, vector<6xf32>
    %x = vector.load %input[%c0] : memref<12xf32>, vector<6xf32>
    %logits = arith.addf %x, %bias : vector<6xf32>
    // INSERT RGB MAP
    %gp = vector.shuffle %result, %result [0, 1, 2, 3] : vector<6xf32>, vector<6xf32>
    vector.store %gp, %output[%c0] : memref<12xf32>, vector<4xf32>
    vector.store %upred, %output[%c4] : memref<12xf32>, vector<4xf32>
    vector.store %vpred, %output[%c8] : memref<12xf32>, vector<4xf32>
    return
  }

  func.func @edge_backward(%input: memref<12xf32>, %w: memref<4096xf32>, %output: memref<12xf32>, %seed: memref<12xf32>, %g: memref<12xf32>) {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %index = arith.constant 1136 : index
    %ones6 = arith.constant dense<1.0> : vector<6xf32>
    %bias = vector.load %w[%index] : memref<4096xf32>, vector<6xf32>
    %x = vector.load %input[%c0] : memref<12xf32>, vector<6xf32>
    %logits = arith.addf %x, %bias : vector<6xf32>
    // INSERT RGB MAP
    // The fitter averages blue and red over the four spatial outputs.
    // Cancel that objective weight for a unit derivative at each sample.
    %four = arith.constant dense<4.0> : vector<4xf32>
    %ngb6 = vector.load %seed[%c0] : memref<12xf32>, vector<6xf32>
    %du = vector.load %seed[%c4] : memref<12xf32>, vector<4xf32>
    %dv = vector.load %seed[%c8] : memref<12xf32>, vector<4xf32>
    %nub = arith.mulf %du, %four : vector<4xf32>
    %nvb = arith.mulf %dv, %four : vector<4xf32>
    // INSERT RGB BACKWARD
    vector.store %delta, %g[%c0] : memref<12xf32>, vector<6xf32>
    return
  }
