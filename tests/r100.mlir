// Shared hidden coordinate activations fitted to the persistent error
// of the quantized joint decoder. Each horizontal and channel output
// learns a separate three knot spline of each signed hidden response.
module {
  func.func @r100_sum(%src: memref<24883200xi8>,%base: memref<24883200xi8>,
                       %n: index,%err: memref<24883200xf32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    scf.for %i = %z to %n step %u {
      %a = memref.load %src[%i] : memref<24883200xi8>
      %b = memref.load %base[%i] : memref<24883200xi8>
      %af = arith.uitofp %a : i8 to f32
      %bf = arith.uitofp %b : i8 to f32
      %e = arith.subf %af,%bf : f32
      %old = memref.load %err[%i] : memref<24883200xf32>
      %s = arith.addf %old,%e : f32
      memref.store %s,%err[%i] : memref<24883200xf32>
    }
    return
  }

  func.func private @signed(%v: f32) -> i8 {
    %lo = arith.constant -127.0 : f32
    %hi = arith.constant 127.0 : f32
    %l = arith.maxnumf %lo,%v : f32
    %r = arith.minnumf %hi,%l : f32
    %k = math.roundeven %r : f32
    %floor = arith.constant 4.0 : f32
    %zero = arith.constant 0.0 : f32
    %abs = math.absf %k : f32
    %keep = arith.cmpf oge,%abs,%floor : f32
    %val = arith.select %keep,%k,%zero : f32
    %q = arith.fptosi %val : f32 to i8
    return %q : i8
  }

  // Row and edge offsets for an evaluation at full native coordinates.
  func.func private @rpos(%y: index,%c: index,%w: index,%h: index) -> (index,index) {
    %stride = arith.constant 3840 : index
    %offset = arith.muli %c,%h : index
    %row = arith.addi %offset,%y : index
    %begin = arith.muli %row,%w : index
    %k = arith.muli %c,%stride : index
    return %begin,%k : index,index
  }

  // A constrained normalized gradient step from zero on each side of
  // the center. Select the signed coordinate by the loss reduction.
  func.func private @trial(%g: f32,%m: f32) -> (f32,f32) {
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %raw = arith.divf %g,%m : f32
    %a = arith.maxnumf %raw,%zero : f32
    %b = arith.minnumf %a,%one : f32
    %two = arith.addf %g,%g : f32
    %cost = arith.mulf %m,%b : f32
    %d = arith.subf %two,%cost : f32
    %gain = arith.mulf %d,%b : f32
    return %b,%gain : f32,f32
  }

  func.func @r100_fit(%err: memref<24883200xf32>,%w: index,%h: index,%n: index,
                       %bank: memref<5x25200xi8>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %steps = arith.constant 5 : index
    %size = arith.constant 11520 : index
    %left = arith.constant 2160 : index
    %right = arith.constant 13680 : index
    %zero = arith.constant 0.0 : f32
    %eps = arith.constant 0.0001 : f32
    %peak = arith.constant 127.0 : f32
    %iv = arith.constant 0.00787401575 : f32
    %ni = arith.index_cast %n : index to i32
    %nf = arith.sitofp %ni : i32 to f32
    %area = arith.muli %w,%h : index
    %len = arith.muli %area,%nc : index
    %pa = memref.alloca() : memref<11520xf32>
    %pb = memref.alloca() : memref<11520xf32>
    %da = memref.alloca() : memref<11520xf32>
    %db = memref.alloca() : memref<11520xf32>
    scf.for %i = %z to %len step %u {
      %v = memref.load %err[%i] : memref<24883200xf32>
      %d = arith.divf %v,%nf : f32
      memref.store %d,%err[%i] : memref<24883200xf32>
    }
    %maxrank = arith.constant 5 : index
    scf.for %r = %z to %maxrank step %u {
      // Bootstrap each new hidden edge on the largest unexplained
      // energy. No input positions are reserved for specific content.
      %row,%mass = scf.for %y = %z to %h step %u iter_args(%best = %z,%score = %zero) -> (index,f32) {
        %s = scf.for %c = %z to %nc step %u iter_args(%prev = %zero) -> (f32) {
          %i,%j = func.call @rpos(%y,%c,%w,%h) : (index,index,index,index) -> (index,index)
          %sum = scf.for %x = %z to %w step %u iter_args(%old = %prev) -> (f32) {
            %p = arith.addi %i,%x : index
            %e = memref.load %err[%p] : memref<24883200xf32>
            %sq = arith.mulf %e,%e : f32
            %next = arith.addf %old,%sq : f32
            scf.yield %next : f32
          }
          scf.yield %sum : f32
        }
        %win = arith.cmpf ogt,%s,%score : f32
        %pos = arith.select %win,%y,%best : index
        %value = arith.select %win,%s,%score : f32
        scf.yield %pos,%value : index,f32
      }
      scf.for %k = %z to %size step %u {
        memref.store %zero,%pa[%k] : memref<11520xf32>
        memref.store %zero,%pb[%k] : memref<11520xf32>
      }
      scf.for %c = %z to %nc step %u {
        %i,%j = func.call @rpos(%row,%c,%w,%h) : (index,index,index,index) -> (index,index)
        scf.for %x = %z to %w step %u {
          %p = arith.addi %i,%x : index
          %k = arith.addi %j,%x : index
          %e = memref.load %err[%p] : memref<24883200xf32>
          %ne = arith.negf %e : f32
          memref.store %e,%pa[%k] : memref<11520xf32>
          memref.store %ne,%pb[%k] : memref<11520xf32>
        }
      }
      scf.for %step = %z to %steps step %u {
        %aa,%bb = scf.for %k = %z to %size step %u iter_args(%a = %eps,%b = %eps) -> (f32,f32) {
          %l = memref.load %pa[%k] : memref<11520xf32>
          %v = memref.load %pb[%k] : memref<11520xf32>
          %la = arith.mulf %l,%l : f32
          %vb = arith.mulf %v,%v : f32
          %sa = arith.addf %a,%la : f32
          %sb = arith.addf %b,%vb : f32
          memref.store %zero,%da[%k] : memref<11520xf32>
          memref.store %zero,%db[%k] : memref<11520xf32>
          scf.yield %sa,%sb : f32,f32
        }
        %na,%nb = scf.for %y = %z to %h step %u iter_args(%ma = %eps,%mb = %eps) -> (f32,f32) {
          %ga,%gb = scf.for %c = %z to %nc step %u iter_args(%a = %zero,%b = %zero) -> (f32,f32) {
            %i,%j = func.call @rpos(%y,%c,%w,%h) : (index,index,index,index) -> (index,index)
            %sa,%sb = scf.for %x = %z to %w step %u iter_args(%oa = %a,%ob = %b) -> (f32,f32) {
              %p = arith.addi %i,%x : index
              %k = arith.addi %j,%x : index
              %e = memref.load %err[%p] : memref<24883200xf32>
              %l = memref.load %pa[%k] : memref<11520xf32>
              %v = memref.load %pb[%k] : memref<11520xf32>
              %dl = arith.mulf %l,%e : f32
              %dv = arith.mulf %v,%e : f32
              %al = arith.addf %oa,%dl : f32
              %bv = arith.addf %ob,%dv : f32
              scf.yield %al,%bv : f32,f32
            }
            scf.yield %sa,%sb : f32,f32
          }
          %ax,%ag = func.call @trial(%ga,%aa) : (f32,f32) -> (f32,f32)
          %bx,%bg = func.call @trial(%gb,%bb) : (f32,f32) -> (f32,f32)
          %neg = arith.cmpf ogt,%bg,%ag : f32
          %nx = arith.negf %bx : f32
          %selected = arith.select %neg,%nx,%ax : f32
          %scale = arith.mulf %selected,%peak : f32
          %q = func.call @signed(%scale) : (f32) -> i8
          memref.store %q,%bank[%r,%y] : memref<5x25200xi8>
          %qf = arith.sitofp %q : i8 to f32
          %act = arith.mulf %qf,%iv : f32
          %val = math.absf %act : f32
          %sq = arith.mulf %val,%val : f32
          %a0 = arith.select %neg,%zero,%sq : f32
          %b0 = arith.select %neg,%sq,%zero : f32
          %a1 = arith.addf %ma,%a0 : f32
          %b1 = arith.addf %mb,%b0 : f32
          %d = arith.select %neg,%db,%da : memref<11520xf32>
          scf.for %c = %z to %nc step %u {
            %i,%j = func.call @rpos(%y,%c,%w,%h) : (index,index,index,index) -> (index,index)
            scf.for %x = %z to %w step %u {
              %p = arith.addi %i,%x : index
              %k = arith.addi %j,%x : index
              %e = memref.load %err[%p] : memref<24883200xf32>
              %old = memref.load %d[%k] : memref<11520xf32>
              %grad = arith.mulf %e,%val : f32
              %s = arith.addf %old,%grad : f32
              memref.store %s,%d[%k] : memref<11520xf32>
            }
          }
          scf.yield %a1,%b1 : f32,f32
        }
        scf.for %k = %z to %size step %u {
          %a = memref.load %da[%k] : memref<11520xf32>
          %b = memref.load %db[%k] : memref<11520xf32>
          %l = arith.divf %a,%na : f32
          %v = arith.divf %b,%nb : f32
          %qa = func.call @signed(%l) : (f32) -> i8
          %qb = func.call @signed(%v) : (f32) -> i8
          %ia = arith.addi %k,%left : index
          %ib = arith.addi %k,%right : index
          memref.store %qa,%bank[%r,%ia] : memref<5x25200xi8>
          memref.store %qb,%bank[%r,%ib] : memref<5x25200xi8>
          %s = arith.sitofp %qa : i8 to f32
          %t = arith.sitofp %qb : i8 to f32
          memref.store %s,%pa[%k] : memref<11520xf32>
          memref.store %t,%pb[%k] : memref<11520xf32>
        }
      }
      scf.for %y = %z to %h step %u {
        %q = memref.load %bank[%r,%y] : memref<5x25200xi8>
        %qf = arith.sitofp %q : i8 to f32
        %v = arith.mulf %qf,%iv : f32
        %neg = arith.cmpf olt,%v,%zero : f32
        %amp = math.absf %v : f32
        %d = arith.select %neg,%pb,%pa : memref<11520xf32>
        scf.for %c = %z to %nc step %u {
          %i,%j = func.call @rpos(%y,%c,%w,%h) : (index,index,index,index) -> (index,index)
          scf.for %x = %z to %w step %u {
            %p = arith.addi %i,%x : index
            %k = arith.addi %j,%x : index
            %e = memref.load %err[%p] : memref<24883200xf32>
            %a = memref.load %d[%k] : memref<11520xf32>
            %response = arith.mulf %a,%amp : f32
            %delta = arith.subf %e,%response : f32
            memref.store %delta,%err[%p] : memref<24883200xf32>
          }
        }
      }
    }
    return
  }

  func.func @r100_apply(%dest: memref<24883200xi8>,%w: index,%h: index,
                         %rank: index,%bank: memref<5x25200xi8>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %left = arith.constant 2160 : index
    %right = arith.constant 13680 : index
    %zero = arith.constant 0 : i8
    %iv = arith.constant 0.00787401575 : f32
    scf.for %r = %z to %rank step %u {
      scf.for %y = %z to %h step %u {
        %q = memref.load %bank[%r,%y] : memref<5x25200xi8>
        %active = arith.cmpi ne,%q,%zero : i8
        scf.if %active {
          %qf = arith.sitofp %q : i8 to f32
          %v = arith.mulf %qf,%iv : f32
          %amp = math.absf %v : f32
          %neg = arith.cmpi slt,%q,%zero : i8
          %start = arith.select %neg,%right,%left : index
          scf.for %c = %z to %nc step %u {
            %i,%j = func.call @rpos(%y,%c,%w,%h) : (index,index,index,index) -> (index,index)
            %base = arith.addi %j,%start : index
            scf.for %x = %z to %w step %u {
              %p = arith.addi %i,%x : index
              %k = arith.addi %base,%x : index
              %e = memref.load %dest[%p] : memref<24883200xi8>
              %a = memref.load %bank[%r,%k] : memref<5x25200xi8>
              %ef = arith.uitofp %e : i8 to f32
              %af = arith.sitofp %a : i8 to f32
              %d = arith.mulf %af,%amp : f32
              %value = arith.addf %ef,%d : f32
              %code = func.call @byte(%value) : (f32) -> i8
              memref.store %code,%dest[%p] : memref<24883200xi8>
            }
          }
        }
      }
    }
    return
  }
}
