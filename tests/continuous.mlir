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

  // Separate the original nearest integer estimate from the joint
  // coordinate search, on identical continuous features and weights.
  func.func @rounding(%x: memref<10xf32>, %coded: memref<10xf32>, %w: memref<4096xf32>,
                      %target: memref<10xf32>, %plain: memref<10xf32>) {
    %q = memref.alloca() : memref<10xi16>
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %ten = arith.constant 10 : index
    %scale = arith.constant 64.0 : f32
    %half = arith.constant 0.5 : f32
    %neg = arith.constant -0.5 : f32
    %zero = arith.constant 0.0 : f32
    scf.for %i = %z to %ten step %one {
      %v = memref.load %x[%i] : memref<10xf32>
      %mean = func.call @joint_mean(%v) : (f32) -> f32
      memref.store %mean, %target[%i] : memref<10xf32>
      %mixed = memref.load %coded[%i] : memref<10xf32>
      %f = arith.mulf %mixed, %scale : f32
      %lt = arith.cmpf olt, %f, %zero : f32
      %bias = arith.select %lt, %neg, %half : f32
      %r = arith.addf %f, %bias : f32
      %s = arith.fptosi %r : f32 to i16
      memref.store %s, %q[%i] : memref<10xi16>
    }
    func.call @aaa_joint_decode(%q,%w,%plain) : (memref<10xi16>,memref<4096xf32>,memref<10xf32>) -> ()
    return
  }

  // Recover inputs to both commit directions. joint_prefix expands q
  // and changes only lanes 6 through 9 before the second map sees them.
  func.func @exposure(%q: memref<10xi16>, %w: memref<4096xf32>,
                      %segments: memref<10xi32>, %basis: memref<10xf32>) {
    %h = memref.alloca() : memref<10xf32>
    func.call @joint_prefix(%q,%w,%h) : (memref<10xi16>,memref<4096xf32>,memref<10xf32>) -> ()
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %ten = arith.constant 10 : index
    scf.for %i = %z to %ten step %one {
      %x = memref.load %h[%i] : memref<10xf32>
      %l, %r, %a, %b = func.call @cross_basis(%x,%z,%z) : (f32,index,index) -> (index,index,f32,f32)
      %index = arith.index_cast %l : index to i32
      memref.store %index, %segments[%i] : memref<10xi32>
      memref.store %b, %basis[%i] : memref<10xf32>
    }
    return
  }
