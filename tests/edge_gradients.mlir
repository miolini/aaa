  // Compare the full input Jacobian against the production forward slice.
  // Probe either side of every zero, inner segment and constant tail.
  func.func @check_edges(%w: memref<4096xf32>, %n: index, %m: index) -> f32 {
    %x = memref.alloca() : memref<12xf32>
    %y = memref.alloca() : memref<12xf32>
    %seed = memref.alloca() : memref<12xf32>
    %g = memref.alloca() : memref<12xf32>
    %hi = memref.alloca() : memref<12xf32>
    %lo = memref.alloca() : memref<12xf32>
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %count = arith.constant 48 : index
    %jump = arith.constant 17 : index
    %nil = arith.constant 0.0 : f32
    %unit = arith.constant 1.0 : f32
    %step = arith.constant 0.03125 : f32
    %shift = arith.constant 0.734375 : f32
    %h = arith.constant 0.000244140625 : f32
    %scale = arith.constant 2048.0 : f32
    %peak = scf.for %k = %z to %count step %one iter_args(%old = %nil) -> f32 {
      scf.for %j = %z to %n step %one {
        %move = arith.muli %j, %jump : index
        %offset = arith.addi %k, %move : index
        %p = arith.remui %offset, %count : index
        %pi = arith.index_cast %p : index to i32
        %f = arith.sitofp %pi : i32 to f32
        %v = arith.mulf %f, %step : f32
        %a = arith.subf %v, %shift : f32
        memref.store %a, %x[%j] : memref<12xf32>
      }
      func.call @edge_forward(%x,%w,%y) : (memref<12xf32>,memref<4096xf32>,memref<12xf32>) -> ()
      %row = scf.for %r = %z to %m step %one iter_args(%mr = %old) -> f32 {
        scf.for %i = %z to %m step %one {
          %eq = arith.cmpi eq, %i, %r : index
          %val = arith.select %eq, %unit, %nil : f32
          memref.store %val, %seed[%i] : memref<12xf32>
        }
        func.call @edge_backward(%x,%w,%y,%seed,%g) : (memref<12xf32>,memref<4096xf32>,memref<12xf32>,memref<12xf32>,memref<12xf32>) -> ()
        %col = scf.for %i = %z to %n step %one iter_args(%mc = %mr) -> f32 {
          %v = memref.load %x[%i] : memref<12xf32>
          %up = arith.addf %v, %h : f32
          %down = arith.subf %v, %h : f32
          memref.store %up, %x[%i] : memref<12xf32>
          func.call @edge_forward(%x,%w,%hi) : (memref<12xf32>,memref<4096xf32>,memref<12xf32>) -> ()
          memref.store %down, %x[%i] : memref<12xf32>
          func.call @edge_forward(%x,%w,%lo) : (memref<12xf32>,memref<4096xf32>,memref<12xf32>) -> ()
          memref.store %v, %x[%i] : memref<12xf32>
          %a = memref.load %hi[%r] : memref<12xf32>
          %b = memref.load %lo[%r] : memref<12xf32>
          %delta = arith.subf %a, %b : f32
          %fd = arith.mulf %delta, %scale : f32
          %exact = memref.load %g[%i] : memref<12xf32>
          %error = arith.subf %fd, %exact : f32
          %abs = math.absf %error : f32
          %max = arith.maximumf %mc, %abs : f32
          scf.yield %max : f32
        }
        scf.yield %col : f32
      }
      scf.yield %row : f32
    }
    return %peak : f32
  }
