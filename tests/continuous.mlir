  // Alternate continuous path for a captured joint state. Do not
  // commit predictor, decoder or optimizer state in this probe.
  func.func @roundtrip(%input: memref<10xf32>, %w: memref<4096xf32>,
                       %coded: memref<10xf32>, %restored: memref<10xf32>) {
    %z = arith.constant 0 : index
    %four = arith.constant 4 : index
    %six = arith.constant 6 : index
    %va = arith.constant 2560 : index
    %av = arith.constant 2496 : index
    %positive = arith.constant 0.5 : f32
    %negative = arith.constant -0.5 : f32
    %train = arith.constant false
    memref.copy %input, %coded : memref<10xf32> to memref<10xf32>
    func.call @joint_layer(%coded,%w,%six,%z,%four,%six,%av,%positive,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    func.call @joint_layer(%coded,%w,%z,%six,%six,%four,%va,%positive,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    memref.copy %coded, %restored : memref<10xf32> to memref<10xf32>
    func.call @joint_layer(%restored,%w,%z,%six,%six,%four,%va,%negative,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    func.call @joint_layer(%restored,%w,%six,%z,%four,%six,%av,%negative,%train) : (memref<10xf32>,memref<4096xf32>,index,index,index,index,index,f32,i1) -> ()
    return
  }
