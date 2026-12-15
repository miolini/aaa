// Native RGB calibration. Encoder only statistics indexed by channel,
// native coordinate and joint synthesis value. No reduced image exists.
module {
  func.func @v100_observe(%src: memref<24883200xi8>,%base: memref<24883200xi8>,%w: index,%h: index,
                          %hist: memref<3x256x3840xi32>,%pairs: memref<3x256x3840x2xi32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %one = arith.constant 1 : i32
    %area = arith.muli %w,%h : index
    scf.for %c = %z to %nc step %u {
      %off = arith.muli %c,%area : index
      scf.for %y = %z to %h step %u {
        %row = arith.muli %y,%w : index
        %start = arith.addi %row,%off : index
        scf.for %x = %z to %w step %u {
          %i = arith.addi %start,%x : index
          %a = memref.load %src[%i] : memref<24883200xi8>
          %b = memref.load %base[%i] : memref<24883200xi8>
          %t = arith.index_castui %a : i8 to index
          %j = arith.index_castui %b : i8 to index
          %v = arith.extui %a : i8 to i32
          %cnt = memref.load %hist[%c,%t,%x] : memref<3x256x3840xi32>
          %n = memref.load %pairs[%c,%j,%x,%z] : memref<3x256x3840x2xi32>
          %s = memref.load %pairs[%c,%j,%x,%u] : memref<3x256x3840x2xi32>
          %more = arith.addi %cnt,%one : i32
          %mass = arith.addi %n,%one : i32
          %sum = arith.addi %s,%v : i32
          memref.store %more,%hist[%c,%t,%x] : memref<3x256x3840xi32>
          memref.store %mass,%pairs[%c,%j,%x,%z] : memref<3x256x3840x2xi32>
          memref.store %sum,%pairs[%c,%j,%x,%u] : memref<3x256x3840x2xi32>
        }
      }
    }
    return
  }

  // A redescending loss prevents occasional foreground activations
  // from pulling the native position spline away from a flat field.
  func.func @v100_fit(%hist: memref<3x256x3840xi32>,%pairs: memref<3x256x3840x2xi32>,
                      %w: index,%axis: memref<3x3840xi8>,%knots: memref<3x65xi16>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %size = arith.constant 256 : index
    %mid = arith.constant 32 : index
    %nodes = arith.constant 65 : index
    %passes = arith.constant 9 : index
    %steps = arith.constant 16 : index
    %prior = arith.constant 128.0 : f32
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %wide = arith.constant 65536.0 : f32
    %decay = arith.constant 0.25 : f32
    %low = arith.constant -255.0 : f32
    %high = arith.constant 255.0 : f32
    %curve = memref.alloca() : memref<65xf32>
    %grad = memref.alloca() : memref<65xf32>
    %norm = memref.alloca() : memref<65xf32>
    %bias = arith.constant 256 : index
    %domain = arith.constant 513 : index
    %last = arith.constant 64 : index
    scf.for %c = %z to %nc step %u {
      scf.for %x = %z to %w step %u {
        %knot,%end = scf.for %i = %z to %passes step %u iter_args(%k = %prior,%scale = %wide) -> (f32,f32) {
          %g,%m = scf.for %j = %z to %size step %u iter_args(%a = %zero,%b = %one) -> (f32,f32) {
            %n = memref.load %hist[%c,%j,%x] : memref<3x256x3840xi32>
            %nf = arith.sitofp %n : i32 to f32
            %ji = arith.index_cast %j : index to i32
            %v = arith.sitofp %ji : i32 to f32
            %e = arith.subf %v,%k : f32
            %ee = arith.mulf %e,%e : f32
            %den = arith.addf %scale,%ee : f32
            %p = arith.divf %scale,%den : f32
            %weight = arith.mulf %nf,%p : f32
            %inc = arith.mulf %e,%weight : f32
            %da = arith.addf %a,%inc : f32
            %db = arith.addf %b,%weight : f32
            scf.yield %da,%db : f32,f32
          }
          %delta = arith.divf %g,%m : f32
          %next = arith.addf %k,%delta : f32
          %level = arith.mulf %scale,%decay : f32
          scf.yield %next,%level : f32,f32
        }
        %b = func.call @byte(%knot) : (f32) -> i8
        memref.store %b,%axis[%c,%x] : memref<3x3840xi8>
      }
      scf.for %i = %z to %nodes step %u {
        memref.store %zero,%curve[%i] : memref<65xf32>
      }
      // Learn an activation of the signed prediction error about the
      // transmitted center. The center knot is fixed at exactly zero.
      scf.for %it = %z to %steps step %u {
        scf.for %i = %z to %nodes step %u {
          memref.store %zero,%grad[%i] : memref<65xf32>
          memref.store %one,%norm[%i] : memref<65xf32>
        }
        scf.for %j = %z to %size step %u {
          %pos = arith.addi %j,%bias : index
          scf.for %x = %z to %w step %u {
            %cnt = memref.load %pairs[%c,%j,%x,%z] : memref<3x256x3840x2xi32>
            %nz = arith.constant 0 : i32
            %used = arith.cmpi ne,%cnt,%nz : i32
            scf.if %used {
              %n = arith.sitofp %cnt : i32 to f32
              %s = memref.load %pairs[%c,%j,%x,%u] : memref<3x256x3840x2xi32>
              %target = arith.sitofp %s : i32 to f32
              %code = memref.load %axis[%c,%x] : memref<3x3840xi8>
              %v = arith.index_castui %code : i8 to index
              %center = arith.uitofp %code : i8 to f32
              %ii = arith.subi %pos,%v : index
              %p,%l,%r = func.call @basis(%ii,%domain,%last) : (index,index,index) -> (index,f32,f32)
              %q = arith.addi %p,%u : index
              %a = memref.load %curve[%p] : memref<65xf32>
              %b = memref.load %curve[%q] : memref<65xf32>
              %a0 = arith.mulf %l,%a : f32
              %b0 = arith.mulf %r,%b : f32
              %d = arith.addf %a0,%b0 : f32
              %response = arith.addf %center,%d : f32
              %pred = arith.mulf %response,%n : f32
              %err = arith.subf %target,%pred : f32
              %dl = arith.mulf %l,%err : f32
              %dr = arith.mulf %r,%err : f32
              %ml = arith.mulf %l,%n : f32
              %mr = arith.mulf %r,%n : f32
              %ga = memref.load %grad[%p] : memref<65xf32>
              %gb = memref.load %grad[%q] : memref<65xf32>
              %ma = memref.load %norm[%p] : memref<65xf32>
              %mb = memref.load %norm[%q] : memref<65xf32>
              %na = arith.addf %ga,%dl : f32
              %nb = arith.addf %gb,%dr : f32
              %va = arith.addf %ma,%ml : f32
              %vb = arith.addf %mb,%mr : f32
              memref.store %na,%grad[%p] : memref<65xf32>
              memref.store %nb,%grad[%q] : memref<65xf32>
              memref.store %va,%norm[%p] : memref<65xf32>
              memref.store %vb,%norm[%q] : memref<65xf32>
            }
          }
        }
        scf.for %i = %z to %nodes step %u {
          %g = memref.load %grad[%i] : memref<65xf32>
          %m = memref.load %norm[%i] : memref<65xf32>
          %old = memref.load %curve[%i] : memref<65xf32>
          %inc = arith.divf %g,%m : f32
          %raw = arith.addf %old,%inc : f32
          %bottom = arith.maximumf %low,%raw : f32
          %cap = arith.minimumf %high,%bottom : f32
          %pin = arith.cmpi eq,%i,%mid : index
          %v = arith.select %pin,%zero,%cap : f32
          memref.store %v,%curve[%i] : memref<65xf32>
          %value = func.call @q3(%v) : (f32) -> i16
          memref.store %value,%knots[%c,%i] : memref<3x65xi16>
        }
      }
    }
    return
  }

  func.func @v100_apply(%base: memref<24883200xi8>,%w: index,%h: index,
                        %axis: memref<3x3840xi8>,%knots: memref<3x65xi16>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %span = arith.constant 513 : index
    %last = arith.constant 64 : index
    %bias = arith.constant 256 : index
    %scale = arith.constant 0.125 : f32
    %area = arith.muli %w,%h : index
    %lut = memref.alloca() : memref<513xf32>
    scf.for %c = %z to %nc step %u {
      %off = arith.muli %area,%c : index
      scf.for %i = %z to %span step %u {
        %p,%l,%r = func.call @basis(%i,%span,%last) : (index,index,index) -> (index,f32,f32)
        %q = arith.addi %p,%u : index
        %a = memref.load %knots[%c,%p] : memref<3x65xi16>
        %b = memref.load %knots[%c,%q] : memref<3x65xi16>
        %af = arith.sitofp %a : i16 to f32
        %bf = arith.sitofp %b : i16 to f32
        %left = arith.mulf %l,%af : f32
        %right = arith.mulf %r,%bf : f32
        %sum = arith.addf %left,%right : f32
        %d = arith.mulf %scale,%sum : f32
        memref.store %d,%lut[%i] : memref<513xf32>
      }
      scf.for %y = %z to %h step %u {
        %row = arith.muli %y,%w : index
        %start = arith.addi %row,%off : index
        scf.for %x = %z to %w step %u {
          %i = arith.addi %start,%x : index
          %b = memref.load %base[%i] : memref<24883200xi8>
          %a = memref.load %axis[%c,%x] : memref<3x3840xi8>
          %j = arith.index_castui %b : i8 to index
          %k = arith.index_castui %a : i8 to index
          %p = arith.addi %j,%bias : index
          %idx = arith.subi %p,%k : index
          %d = memref.load %lut[%idx] : memref<513xf32>
          %value = arith.uitofp %a : i8 to f32
          %adj = arith.addf %value,%d : f32
          %out = func.call @byte(%adj) : (f32) -> i8
          memref.store %out,%base[%i] : memref<24883200xi8>
        }
      }
    }
    return
  }
}
