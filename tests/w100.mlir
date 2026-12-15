// W100. A multiplicative KAN branch of the joint decoder. Each hidden
// neuron learns a univariate spline of native x, multiplied by its y
// basis response. Adjacent responses overlap. Every pixel supervises
// every active path. No frames or PCM tensors are subsampled.
module {
  func.func @w_sum(%src: memref<24883200xi8>, %base: memref<24883200xi8>,
                   %size: index, %sum: memref<24883200xf32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    scf.for %i = %z to %size step %u {
      %s = memref.load %src[%i] : memref<24883200xi8>
      %b = memref.load %base[%i] : memref<24883200xi8>
      %sf = arith.uitofp %s : i8 to f32
      %bf = arith.uitofp %b : i8 to f32
      %d = arith.subf %sf,%bf : f32
      %old = memref.load %sum[%i] : memref<24883200xf32>
      %new = arith.addf %old,%d : f32
      memref.store %new,%sum[%i] : memref<24883200xf32>
    }
    return
  }

  // Half open coordinates keep the final right knot addressable.
  func.func private @basis(%i: index,%size: index,%count: index) -> (index,f32,f32) {
    %one = arith.constant 1.0 : f32
    %u = arith.constant 1 : index
    %last = arith.subi %count,%u : index
    %pos = arith.muli %i,%last : index
    %k = arith.divui %pos,%size : index
    %r = arith.remui %pos,%size : index
    %ri = arith.index_cast %r : index to i32
    %si = arith.index_cast %size : index to i32
    %rf = arith.uitofp %ri : i32 to f32
    %sf = arith.uitofp %si : i32 to f32
    %b = arith.divf %rf,%sf : f32
    %a = arith.subf %one,%b : f32
    return %k,%a,%b : index,f32,f32
  }

  func.func private @back(%g: memref<1048576xf32>,%m: memref<1048576xf32>,
                          %i: index,%a: f32,%e: f32,%weight: f32) {
    %prev = memref.load %g[%i] : memref<1048576xf32>
    %mass = memref.load %m[%i] : memref<1048576xf32>
    %d = arith.mulf %a,%e : f32
    %next = arith.addf %prev,%d : f32
    %weighted = arith.mulf %a,%weight : f32
    %s = arith.addf %mass,%weighted : f32
    memref.store %next,%g[%i] : memref<1048576xf32>
    memref.store %s,%m[%i] : memref<1048576xf32>
    return
  }

  // Full batch gradient on the residual of the frozen joint state.
  // Pooling the gradients over time before optimization is exact for
  // the preclamp quadratic objective. In shared mode the same holds
  // for pooling the three RGB gradients.
  func.func @w_edges(%sum: memref<24883200xf32>,%out: memref<24883200xi16>,
                     %q: memref<3145728xi8>,%w: index,%h: index,%n: index,
                     %nx: index,%ny: index,%planes: index,%step: index,
                     %reg: index,%p: memref<1048576xf32>,%g: memref<1048576xf32>,
                     %m: memref<1048576xf32>,%fit: i1,%tone: i1,%hits: memref<232704xi32>,%totals: memref<232704xi32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %three = arith.constant 3 : index
    %epochs = arith.constant 8 : index
    %zero = arith.constant 0.0 : f32
    %tiny = arith.constant 0.00001 : f32
    %low = arith.constant -127.0 : f32
    %high = arith.constant 127.0 : f32
    %area = arith.muli %w,%h : index
    %len = arith.muli %nx,%ny : index
    %shared = arith.cmpi eq,%planes,%u : index
    %div = arith.select %shared,%three,%u : index
    %count = arith.muli %n,%div : index
    %ci = arith.index_cast %count : index to i32
    %nf = arith.uitofp %ci : i32 to f32
    %ri = arith.index_cast %reg : index to i32
    %rf = arith.uitofp %ri : i32 to f32
    %sixteen = arith.constant 16.0 : f32
    %ratio = arith.divf %rf,%sixteen : f32
    %denom = arith.mulf %nf,%ratio : f32
    %si = arith.index_cast %step : index to i32
    %sf = arith.uitofp %si : i32 to f32
    %iters = arith.select %fit,%epochs,%z : index
    scf.for %c = %z to %planes step %u {
      %first = arith.muli %c,%area : index
      %offset = arith.muli %c,%len : index
      scf.if %fit {
        scf.for %i = %z to %area step %u {
          %j = arith.addi %first,%i : index
          %a = memref.load %sum[%j] : memref<24883200xf32>
          %target = scf.if %tone -> f32 {
            %raw = memref.load %totals[%j] : memref<232704xi32>
            %float = arith.sitofp %raw : i32 to f32
            scf.yield %float : f32
          } else {
            scf.yield %a : f32
          }
          %s = scf.if %shared -> f32 {
            %b = arith.addi %j,%area : index
            %d = arith.addi %b,%area : index
            %v = memref.load %sum[%b] : memref<24883200xf32>
            %r = memref.load %sum[%d] : memref<24883200xf32>
            %av = arith.addf %a,%v : f32
            %avr = arith.addf %av,%r : f32
            scf.yield %avr : f32
          } else {
            scf.yield %target : f32
          }
          %mean = arith.divf %s,%denom : f32
          memref.store %mean,%sum[%j] : memref<24883200xf32>
        }
        scf.for %i = %z to %len step %u {
          memref.store %zero,%p[%i] : memref<1048576xf32>
        }
      }
      // The last pass evaluates the serialized knots in both modes.
      %end = arith.addi %iters,%u : index
      scf.for %t = %z to %end step %u {
        %train = arith.cmpi ult,%t,%iters : index
        scf.for %i = %z to %len step %u {
          scf.if %train {
            memref.store %zero,%g[%i] : memref<1048576xf32>
            memref.store %tiny,%m[%i] : memref<1048576xf32>
          } else {
            %j = arith.addi %offset,%i : index
            scf.if %fit {
              %a = memref.load %p[%i] : memref<1048576xf32>
              %b = arith.divf %a,%sf : f32
              %l = arith.maxnumf %b,%low : f32
              %v = arith.minnumf %l,%high : f32
              %r = math.roundeven %v : f32
              %code = arith.fptosi %r : f32 to i8
              memref.store %code,%q[%j] : memref<3145728xi8>
            }
            %code = memref.load %q[%j] : memref<3145728xi8>
            %f = arith.sitofp %code : i8 to f32
            %v = arith.mulf %f,%sf : f32
            memref.store %v,%p[%i] : memref<1048576xf32>
          }
        }
        scf.for %y = %z to %h step %u {
          %row = arith.muli %y,%w : index
          %start = arith.addi %first,%row : index
          %j,%v0,%v1 = func.call @basis(%y,%h,%ny) : (index,index,index) -> (index,f32,f32)
          %left = arith.muli %j,%nx : index
          scf.for %x = %z to %w step %u {
            %i = arith.addi %start,%x : index
            %k,%x0,%x1 = func.call @basis(%x,%w,%nx) : (index,index,index) -> (index,f32,f32)
            %a = arith.addi %left,%k : index
            %b = arith.addi %a,%u : index
            %d = arith.addi %a,%nx : index
            %f = arith.addi %d,%u : index
            %pa = memref.load %p[%a] : memref<1048576xf32>
            %pb = memref.load %p[%b] : memref<1048576xf32>
            %pd = memref.load %p[%d] : memref<1048576xf32>
            %pf = memref.load %p[%f] : memref<1048576xf32>
            %aa = arith.mulf %pa,%x0 : f32
            %bb = arith.mulf %pb,%x1 : f32
            %dd = arith.mulf %pd,%x0 : f32
            %ff = arith.mulf %pf,%x1 : f32
            %e0 = arith.addf %aa,%bb : f32
            %e1 = arith.addf %dd,%ff : f32
            %r0 = arith.mulf %e0,%v0 : f32
            %r1 = arith.mulf %e1,%v1 : f32
            %pred = arith.addf %r0,%r1 : f32
            scf.if %train {
              %truth = memref.load %sum[%i] : memref<24883200xf32>
              %weight = scf.if %tone -> f32 {
                %hits_i = memref.load %hits[%i] : memref<232704xi32>
                %weight_i = arith.uitofp %hits_i : i32 to f32
                scf.yield %weight_i : f32
              } else {
                %unit = arith.constant 1.0 : f32
                scf.yield %unit : f32
              }
              %total = arith.mulf %pred,%weight : f32
              %e = arith.subf %truth,%total : f32
              %wa = arith.mulf %x0,%v0 : f32
              %wb = arith.mulf %x1,%v0 : f32
              %wd = arith.mulf %x0,%v1 : f32
              %wf = arith.mulf %x1,%v1 : f32
              func.call @back(%g,%m,%a,%wa,%e,%weight) : (memref<1048576xf32>,memref<1048576xf32>,index,f32,f32,f32) -> ()
              func.call @back(%g,%m,%b,%wb,%e,%weight) : (memref<1048576xf32>,memref<1048576xf32>,index,f32,f32,f32) -> ()
              func.call @back(%g,%m,%d,%wd,%e,%weight) : (memref<1048576xf32>,memref<1048576xf32>,index,f32,f32,f32) -> ()
              func.call @back(%g,%m,%f,%wf,%e,%weight) : (memref<1048576xf32>,memref<1048576xf32>,index,f32,f32,f32) -> ()
            } else {
              %r = math.roundeven %pred : f32
              %code = arith.fptosi %r : f32 to i16
              memref.store %code,%out[%i] : memref<24883200xi16>
            }
          }
        }
        scf.if %train {
          scf.for %i = %z to %len step %u {
            %a = memref.load %p[%i] : memref<1048576xf32>
            %b = memref.load %g[%i] : memref<1048576xf32>
            %d = memref.load %m[%i] : memref<1048576xf32>
            %delta = arith.divf %b,%d : f32
            %next = arith.addf %a,%delta : f32
            memref.store %next,%p[%i] : memref<1048576xf32>
          }
        }
      }
    }
    return
  }

  func.func @w_apply(%base: memref<24883200xi8>,%out: memref<24883200xi16>,
                     %area: index,%planes: index,%gain: index) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %three = arith.constant 3 : index
    %black = arith.constant 0 : i16
    %white = arith.constant 255 : i16
    %mid = arith.constant 128 : i16
    %g = arith.index_cast %gain : index to i16
    %half = arith.constant 32 : i16
    %shift = arith.constant 6 : i16
    %shared = arith.cmpi eq,%planes,%u : index
    scf.for %c = %z to %three step %u {
      %offset = arith.muli %c,%area : index
      %begin = arith.select %shared,%z,%offset : index
      scf.for %i = %z to %area step %u {
        %j = arith.addi %offset,%i : index
        %k = arith.addi %begin,%i : index
        %a = memref.load %base[%j] : memref<24883200xi8>
        %b = memref.load %out[%k] : memref<24883200xi16>
        %x = arith.extui %a : i8 to i16
        %dev = arith.subi %x,%mid : i16
        %a1 = arith.muli %dev,%g : i16
        %a2 = arith.addi %a1,%half : i16
        %boost = arith.shrsi %a2,%shift : i16
        %sum = arith.addi %x,%boost : i16
        %v = arith.addi %sum,%b : i16
        %l = arith.maxsi %v,%black : i16
        %r = arith.minsi %l,%white : i16
        %byte = arith.trunci %r : i16 to i8
        memref.store %byte,%base[%j] : memref<24883200xi8>
      }
    }
    return
  }

  // V100. All pixels with the same (channel, time, activation) have
  // identical Jacobians. Accumulate their exact integer statistics.
  func.func @v_frame(%src: memref<24883200xi8>, %base: memref<24883200xi8>,
                     %hits: memref<232704xi32>,
                     %response: memref<24883200xi16>, %area: index, %t: index,
                     %n: index, %fit: i1, %gain: index, %totals: memref<232704xi32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %three = arith.constant 3 : index
    %levels = arith.constant 256 : index
    %one = arith.constant 1 : i32
    %zero = arith.constant 0 : i16
    %max = arith.constant 255 : i16
    %mid = arith.constant 128 : i16
    %half = arith.constant 32 : i16
    %shift = arith.constant 6 : i16
    %g = arith.index_cast %gain : index to i16
    scf.for %c = %z to %three step %u {
      %start = arith.muli %c,%area : index
      %row = arith.muli %c,%n : index
      %time = arith.addi %row,%t : index
      %offset = arith.muli %time,%levels : index
      scf.for %i = %z to %area step %u {
        %j = arith.addi %start,%i : index
        %b = memref.load %base[%j] : memref<24883200xi8>
        %bin = arith.index_castui %b : i8 to index
        %k = arith.addi %offset,%bin : index
        %x = arith.extui %b : i8 to i16
        scf.if %fit {
          %a = memref.load %src[%j] : memref<24883200xi8>
          %y = arith.extui %a : i8 to i16
          %diff = arith.subi %y,%x : i16
          %d = arith.extsi %diff : i16 to i32
          %bits = memref.load %totals[%k] : memref<232704xi32>
          %new = arith.addi %bits,%d : i32
          memref.store %new,%totals[%k] : memref<232704xi32>
          %count = memref.load %hits[%k] : memref<232704xi32>
          %next = arith.addi %count,%one : i32
          memref.store %next,%hits[%k] : memref<232704xi32>
        } else {
          %corr = memref.load %response[%k] : memref<24883200xi16>
          %dev = arith.subi %x,%mid : i16
          %prod = arith.muli %dev,%g : i16
          %round = arith.addi %prod,%half : i16
          %boost = arith.shrsi %round,%shift : i16
          %sum0 = arith.addi %x,%boost : i16
          %result = arith.addi %sum0,%corr : i16
          %lo = arith.maxsi %result,%zero : i16
          %clip = arith.minsi %lo,%max : i16
          %byte = arith.trunci %clip : i16 to i8
          memref.store %byte,%base[%j] : memref<24883200xi8>
        }
      }
    }
    return
  }
}
