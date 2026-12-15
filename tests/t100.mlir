// T100. Learn coordinate responses conditioned on time and the joint code.
// Accumulate exact axis gradients from native pixels. No image resampling.
module {
  func.func @t100_observe(%ref: memref<24883200xi8>,%base: memref<24883200xi8>,
      %w: index,%h: index,%obs: memref<303x3x6000xf32>,%frame: index) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %a = arith.muli %w,%h : index
    %zero = arith.constant 0 : i32
    %acc = memref.alloca() : memref<3840xi32>
    %wi = arith.index_cast %w : index to i32
    %hi = arith.index_cast %h : index to i32
    %fw = arith.sitofp %wi : i32 to f32
    %fh = arith.sitofp %hi : i32 to f32
    scf.for %c = %z to %c3 step %u {
      %off = arith.muli %a,%c : index
      scf.for %x = %z to %w step %u {
        memref.store %zero,%acc[%x] : memref<3840xi32>
      }
      %whole = scf.for %y = %z to %h step %u iter_args(%total = %zero) -> i32 {
        %row = arith.muli %w,%y : index
        %p = arith.addi %off,%row : index
        %sum = scf.for %x = %z to %w step %u iter_args(%s = %zero) -> i32 {
          %i = arith.addi %p,%x : index
          %r = memref.load %ref[%i] : memref<24883200xi8>
          %b = memref.load %base[%i] : memref<24883200xi8>
          %ri = arith.extui %r : i8 to i32
          %bi = arith.extui %b : i8 to i32
          %d = arith.subi %ri,%bi : i32
          %v = memref.load %acc[%x] : memref<3840xi32>
          %new = arith.addi %v,%d : i32
          memref.store %new,%acc[%x] : memref<3840xi32>
          %t = arith.addi %s,%d : i32
          scf.yield %t : i32
        }
        %j = arith.addi %y,%w : index
        %val = arith.sitofp %sum : i32 to f32
        %avg = arith.divf %val,%fw : f32
        memref.store %avg,%obs[%frame,%c,%j] : memref<303x3x6000xf32>
        %next = arith.addi %total,%sum : i32
        scf.yield %next : i32
      }
      // The maximum absolute sum is 3840 * 2160 * 255 < 2^31.
      %s = arith.sitofp %whole : i32 to f32
      %pixels = arith.mulf %fw,%fh : f32
      %bias = arith.divf %s,%pixels : f32
      scf.for %x = %z to %w step %u {
        %v = memref.load %acc[%x] : memref<3840xi32>
        %val = arith.sitofp %v : i32 to f32
        %avg = arith.divf %val,%fh : f32
        %center = arith.subf %avg,%bias : f32
        memref.store %center,%obs[%frame,%c,%x] : memref<303x3x6000xf32>
      }
    }
    return
  }

  // A learned time response plus a learned joint code response at
  // every coordinate knot. Code 36 is reserved for AA12 bypass.
  func.func private @condition(%frame: index,%n: index,%words: memref<303xi8>,
      %id: memref<4xindex>,%gain: memref<4xf32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %last = arith.constant 64 : index
    %base = arith.constant 65 : index
    %span = arith.constant 37 : index
    %nine = arith.constant 9 : index
    %skip = arith.constant 36 : index
    %b = arith.constant 100 : index
    %k = arith.constant 33 : index
    %pass = arith.constant 99 : index
    %word = memref.load %words[%frame] : memref<303xi8>
    %val = arith.index_castui %word : i8 to index
    %v = arith.remui %val,%b : index
    %code = arith.remui %v,%k : index
    %bypass = arith.cmpi eq,%v,%pass : index
    %x = arith.select %bypass,%skip,%code : index
    %i,%l,%r = func.call @basis(%frame,%n,%last) : (index,index,index) -> (index,f32,f32)
    %j,%a,%d = func.call @basis(%x,%span,%nine) : (index,index,index) -> (index,f32,f32)
    %ii = arith.addi %i,%u : index
    %p = arith.addi %j,%base : index
    %q = arith.addi %p,%u : index
    memref.store %i,%id[%z] : memref<4xindex>
    memref.store %ii,%id[%u] : memref<4xindex>
    memref.store %p,%id[%two] : memref<4xindex>
    memref.store %q,%id[%three] : memref<4xindex>
    memref.store %l,%gain[%z] : memref<4xf32>
    memref.store %r,%gain[%u] : memref<4xf32>
    memref.store %a,%gain[%two] : memref<4xf32>
    memref.store %d,%gain[%three] : memref<4xf32>
    return
  }

  func.func private @position(%x: index,%w: index,%h: index) -> (index,f32,f32) {
    %z = arith.constant 0 : index
    %a = arith.constant 88 : index
    %b = arith.constant 48 : index
    %s = arith.constant 89 : index
    %y = arith.cmpi uge,%x,%w : index
    %base = arith.select %y,%s,%z : index
    %last = arith.select %y,%b,%a : index
    %size = arith.select %y,%h,%w : index
    %row = arith.subi %x,%w : index
    %i = arith.select %y,%row,%x : index
    %j,%l,%r = func.call @basis(%i,%size,%last) : (index,index,index) -> (index,f32,f32)
    %p = arith.addi %base,%j : index
    return %p,%l,%r : index,f32,f32
  }

  func.func @t100_fit(%obs: memref<303x3x6000xf32>,%words: memref<303xi8>,
      %w: index,%h: index,%n: index,%out: memref<75x3x138xi8>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %four = arith.constant 4 : index
    %bins = arith.constant 138 : index
    %nodes = arith.constant 75 : index
    %steps = arith.constant 24 : index
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %rate = arith.constant 0.46875 : f32
    %lo = arith.constant -127.0 : f32
    %hi = arith.constant 127.0 : f32
    %unit = arith.constant 0.5 : f32
    %width = arith.addi %w,%h : index
    %id = memref.alloca() : memref<4xindex>
    %g = memref.alloca() : memref<4xf32>
    %net = memref.alloca() : memref<75x3x138xf32>
    %grad = memref.alloca() : memref<75x3x138xf32>
    %mass = memref.alloca() : memref<75x3x138xf32>
    %curve = memref.alloca() : memref<138xf32>
    %dw = memref.alloca() : memref<138xf32>
    %m = memref.alloca() : memref<138xf32>
    scf.for %j = %z to %nodes step %u {
      scf.for %c = %z to %nc step %u {
        scf.for %i = %z to %bins step %u {
          memref.store %zero,%net[%j,%c,%i] : memref<75x3x138xf32>
        }
      }
    }
    scf.for %step = %z to %steps step %u {
      scf.for %j = %z to %nodes step %u {
        scf.for %c = %z to %nc step %u {
          scf.for %i = %z to %bins step %u {
            memref.store %zero,%grad[%j,%c,%i] : memref<75x3x138xf32>
            memref.store %one,%mass[%j,%c,%i] : memref<75x3x138xf32>
          }
        }
      }
      scf.for %f = %z to %n step %u {
        func.call @condition(%f,%n,%words,%id,%g) : (index,index,memref<303xi8>,memref<4xindex>,memref<4xf32>) -> ()
        scf.for %c = %z to %nc step %u {
          scf.for %i = %z to %bins step %u {
            %v = scf.for %k = %z to %four step %u iter_args(%a = %zero) -> f32 {
              %j = memref.load %id[%k] : memref<4xindex>
              %s = memref.load %g[%k] : memref<4xf32>
              %p = memref.load %net[%j,%c,%i] : memref<75x3x138xf32>
              %b = arith.mulf %s,%p : f32
              %t = arith.addf %a,%b : f32
              scf.yield %t : f32
            }
            memref.store %v,%curve[%i] : memref<138xf32>
            memref.store %zero,%dw[%i] : memref<138xf32>
            memref.store %zero,%m[%i] : memref<138xf32>
          }
          scf.for %x = %z to %width step %u {
            %p,%l,%r = func.call @position(%x,%w,%h) : (index,index,index) -> (index,f32,f32)
            %q = arith.addi %p,%u : index
            %a = memref.load %curve[%p] : memref<138xf32>
            %b = memref.load %curve[%q] : memref<138xf32>
            %left = arith.mulf %l,%a : f32
            %right = arith.mulf %r,%b : f32
            %pred = arith.addf %left,%right : f32
            %target = memref.load %obs[%f,%c,%x] : memref<303x3x6000xf32>
            %e = arith.subf %target,%pred : f32
            %a0 = memref.load %dw[%p] : memref<138xf32>
            %a1 = memref.load %dw[%q] : memref<138xf32>
            %b0 = memref.load %m[%p] : memref<138xf32>
            %b1 = memref.load %m[%q] : memref<138xf32>
            %d0 = arith.mulf %l,%e : f32
            %d1 = arith.mulf %r,%e : f32
            %c0 = arith.addf %a0,%d0 : f32
            %c1 = arith.addf %a1,%d1 : f32
            %m0 = arith.addf %b0,%l : f32
            %m1 = arith.addf %b1,%r : f32
            memref.store %c0,%dw[%p] : memref<138xf32>
            memref.store %c1,%dw[%q] : memref<138xf32>
            memref.store %m0,%m[%p] : memref<138xf32>
            memref.store %m1,%m[%q] : memref<138xf32>
          }
          scf.for %k = %z to %four step %u {
            %j = memref.load %id[%k] : memref<4xindex>
            %s = memref.load %g[%k] : memref<4xf32>
            scf.for %i = %z to %bins step %u {
              %a = memref.load %dw[%i] : memref<138xf32>
              %b = memref.load %m[%i] : memref<138xf32>
              %da = arith.mulf %s,%a : f32
              %db = arith.mulf %s,%b : f32
              %a0 = memref.load %grad[%j,%c,%i] : memref<75x3x138xf32>
              %b0 = memref.load %mass[%j,%c,%i] : memref<75x3x138xf32>
              %a1 = arith.addf %a0,%da : f32
              %b1 = arith.addf %b0,%db : f32
              memref.store %a1,%grad[%j,%c,%i] : memref<75x3x138xf32>
              memref.store %b1,%mass[%j,%c,%i] : memref<75x3x138xf32>
            }
          }
        }
      }
      scf.for %j = %z to %nodes step %u {
        scf.for %c = %z to %nc step %u {
          scf.for %i = %z to %bins step %u {
            %a = memref.load %grad[%j,%c,%i] : memref<75x3x138xf32>
            %b = memref.load %mass[%j,%c,%i] : memref<75x3x138xf32>
            %old = memref.load %net[%j,%c,%i] : memref<75x3x138xf32>
            %d = arith.divf %a,%b : f32
            %delta = arith.mulf %rate,%d : f32
            %v = arith.addf %old,%delta : f32
            memref.store %v,%net[%j,%c,%i] : memref<75x3x138xf32>
            %scaled = arith.mulf %unit,%v : f32
            %low = arith.maxnumf %lo,%scaled : f32
            %clipped = arith.minnumf %hi,%low : f32
            %rounded = math.roundeven %clipped : f32
            %code = arith.fptosi %rounded : f32 to i8
            memref.store %code,%out[%j,%c,%i] : memref<75x3x138xi8>
          }
        }
      }
    }
    return
  }

  func.func @t100_apply(%rgb: memref<24883200xi8>,%words: memref<303xi8>,
      %w: index,%h: index,%n: index,%weights: memref<75x3x138xi8>,%frame: index,%mode: index) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %four = arith.constant 4 : index
    %bins = arith.constant 138 : index
    %zero = arith.constant 0.0 : f32
    %max = arith.constant 255.0 : f32
    %half = arith.constant 0.5 : f32
    %g32 = arith.index_cast %mode : index to i32
    %gf = arith.sitofp %g32 : i32 to f32
    %scale = arith.mulf %half,%gf : f32
    %width = arith.addi %w,%h : index
    %area = arith.muli %w,%h : index
    %id = memref.alloca() : memref<4xindex>
    %g = memref.alloca() : memref<4xf32>
    %curve = memref.alloca() : memref<138xf32>
    %v = memref.alloca() : memref<6000xf32>
    func.call @condition(%frame,%n,%words,%id,%g) : (index,index,memref<303xi8>,memref<4xindex>,memref<4xf32>) -> ()
    scf.for %c = %z to %nc step %u {
      scf.for %i = %z to %bins step %u {
        %sum = scf.for %k = %z to %four step %u iter_args(%a = %zero) -> f32 {
          %j = memref.load %id[%k] : memref<4xindex>
          %s = memref.load %g[%k] : memref<4xf32>
          %p = memref.load %weights[%j,%c,%i] : memref<75x3x138xi8>
          %q = arith.sitofp %p : i8 to f32
          %b = arith.mulf %s,%q : f32
          %t = arith.addf %a,%b : f32
          scf.yield %t : f32
        }
        %value = arith.mulf %sum,%scale : f32
        memref.store %value,%curve[%i] : memref<138xf32>
      }
      scf.for %x = %z to %width step %u {
        %p,%l,%r = func.call @position(%x,%w,%h) : (index,index,index) -> (index,f32,f32)
        %q = arith.addi %p,%u : index
        %a = memref.load %curve[%p] : memref<138xf32>
        %b = memref.load %curve[%q] : memref<138xf32>
        %left = arith.mulf %l,%a : f32
        %right = arith.mulf %r,%b : f32
        %pred = arith.addf %left,%right : f32
        memref.store %pred,%v[%x] : memref<6000xf32>
      }
      %off = arith.muli %area,%c : index
      scf.for %y = %z to %h step %u {
        %row = arith.muli %y,%w : index
        %start = arith.addi %off,%row : index
        %j = arith.addi %w,%y : index
        %dy = memref.load %v[%j] : memref<6000xf32>
        scf.for %x = %z to %w step %u {
          %idx = arith.addi %start,%x : index
          %dx = memref.load %v[%x] : memref<6000xf32>
          %d = arith.addf %dx,%dy : f32
          %p = memref.load %rgb[%idx] : memref<24883200xi8>
          %q = arith.uitofp %p : i8 to f32
          %raw = arith.addf %q,%d : f32
          %low = arith.maxnumf %zero,%raw : f32
          %high = arith.minnumf %max,%low : f32
          %round = math.roundeven %high : f32
          %out = arith.fptoui %round : f32 to i8
          memref.store %out,%rgb[%idx] : memref<24883200xi8>
        }
      }
    }
    return
  }
}
