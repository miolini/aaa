  // Transpose the derivative of a shear in joint_layer. The additive
  // destination already has its cotangent. Accumulate into the source.
  func.func private @shear_back(%h: memref<10xf32>, %w: memref<4096xf32>,
      %g: memref<10xf32>, %src: index, %dst: index, %cols: index, %rows: index,
      %base: index, %start: index, %gain: f32) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %unit = arith.constant 1.0 : f32
    %nil = arith.constant 0.0 : f32
    %half = arith.constant 0.5 : f32
    %four = arith.constant 4.0 : f32
    scf.for %r = %z to %rows step %one {
      %row = arith.muli %r, %cols : index
      %p = arith.addi %base, %row : index
      %k = arith.remui %r, %cols : index
      %idx = arith.addi %src, %k : index
      %skip = memref.load %h[%idx] : memref<10xf32>
      %dot = scf.for %c = %z to %cols step %one iter_args(%acc = %skip) -> f32 {
        %i = arith.addi %src, %c : index
        %j = arith.addi %p, %c : index
        %x = memref.load %h[%i] : memref<10xf32>
        %a = memref.load %w[%j] : memref<4096xf32>
        %v = arith.mulf %a, %x : f32
        %s = arith.addf %acc, %v : f32
        scf.yield %s : f32
      }
      %o = arith.addi %dst, %r : index
      %out = memref.load %g[%o] : memref<10xf32>
      %dy = arith.mulf %out, %gain : f32
      %ad = math.absf %dot : f32
      %d = arith.addf %unit, %ad : f32
      %den = arith.mulf %d, %d : f32
      %ds = arith.divf %dy, %den : f32
      scf.for %c = %z to %cols step %one {
        %i = arith.addi %src, %c : index
        %j = arith.addi %p, %c : index
        %x = memref.load %h[%i] : memref<10xf32>
        %a = memref.load %w[%j] : memref<4096xf32>
        %same = arith.cmpi eq, %c, %k : index
        %id = arith.select %same, %unit, %nil : f32
        %m = arith.addf %a, %id : f32
        %linear = arith.mulf %ds, %m : f32
        %edge = arith.addi %row, %c : index
        %l, %u, %fl, %fu = func.call @cross_basis(%x, %start, %edge) : (f32, index, index) -> (index, index, f32, f32)
        %wl = memref.load %w[%l] : memref<4096xf32>
        %wu = memref.load %w[%u] : memref<4096xf32>
        %delta = arith.subf %wu, %wl : f32
        %ax = math.absf %x : f32
        %in = arith.cmpf olt, %ax, %half : f32
        %scale = arith.select %in, %four, %nil : f32
        %slope = arith.mulf %scale, %delta : f32
        %curve = arith.mulf %dy, %slope : f32
        %add = arith.addf %curve, %linear : f32
        %old = memref.load %g[%i] : memref<10xf32>
        %new = arith.addf %old, %add : f32
        memref.store %new, %g[%i] : memref<10xf32>
      }
    }
    return
  }

  // Both directions see the same intermediate coordinates. The second
  // shear reads the first six coded values, the first reads the last four
  // original values. Pass the cotangent in place in reverse execution order.
  func.func @coupling_back(%x: memref<10xf32>, %y: memref<10xf32>,
                           %w: memref<4096xf32>, %g: memref<10xf32>, %inverse: i64) {
    %z = arith.constant 0 : index
    %four = arith.constant 4 : index
    %six = arith.constant 6 : index
    %av = arith.constant 2496 : index
    %va = arith.constant 2560 : index
    %ab = arith.constant 3600 : index
    %ba = arith.constant 3720 : index
    %pos = arith.constant 0.5 : f32
    %neg = arith.constant -0.5 : f32
    %zero = arith.constant 0 : i64
    %inv = arith.cmpi ne, %inverse, %zero : i64
    scf.if %inv {
      func.call @shear_back(%x,%w,%g,%six,%z,%four,%six,%av,%ab,%neg) : (memref<10xf32>,memref<4096xf32>,memref<10xf32>,index,index,index,index,index,index,f32) -> ()
      func.call @shear_back(%y,%w,%g,%z,%six,%six,%four,%va,%ba,%neg) : (memref<10xf32>,memref<4096xf32>,memref<10xf32>,index,index,index,index,index,index,f32) -> ()
    } else {
      func.call @shear_back(%y,%w,%g,%z,%six,%six,%four,%va,%ba,%pos) : (memref<10xf32>,memref<4096xf32>,memref<10xf32>,index,index,index,index,index,index,f32) -> ()
      func.call @shear_back(%x,%w,%g,%six,%z,%four,%six,%av,%ab,%pos) : (memref<10xf32>,memref<4096xf32>,memref<10xf32>,index,index,index,index,index,index,f32) -> ()
    }
    return
  }
