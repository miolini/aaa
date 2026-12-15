// Entire native RGB planes supervise a shared tensor product of linear
// spline edges. Positions span both endpoints. There is no image pyramid.
module {
  func.func private @basis(%i: index, %n: index, %last: index) -> (index, f32, f32) {
    %one = arith.constant 1 : index
    %u = arith.constant 1.0 : f32
    %m = arith.subi %n, %one : index
    %x = arith.muli %i, %last : index
    %j = arith.divui %x, %m : index
    %end = arith.subi %last, %one : index
    %k = arith.minui %j, %end : index
    %p = arith.muli %k, %m : index
    %d = arith.subi %x, %p : index
    %a = arith.index_cast %d : index to i32
    %b = arith.index_cast %m : index to i32
    %r = arith.sitofp %a : i32 to f32
    %s = arith.sitofp %b : i32 to f32
    %right = arith.divf %r, %s : f32
    %left = arith.subf %u, %right : f32
    return %k, %left, %right : index, f32, f32
  }
  func.func private @error(%s: memref<24883200xi8>, %p: memref<24883200xi8>, %i: index) -> f32 {
    %a = memref.load %s[%i] : memref<24883200xi8>
    %b = memref.load %p[%i] : memref<24883200xi8>
    %x = arith.extui %a : i8 to i32
    %y = arith.extui %b : i8 to i32
    %d = arith.subi %x, %y : i32
    %v = arith.sitofp %d : i32 to f32
    return %v : f32
  }
  func.func private @acc(%a: memref<18000xf32>, %i: index, %v: f32, %b: f32) {
    %old = memref.load %a[%i] : memref<18000xf32>
    %step = arith.mulf %b, %v : f32
    %new = arith.addf %old, %step : f32
    memref.store %new, %a[%i] : memref<18000xf32>
    return
  }
  func.func @field_gradient(%s: memref<24883200xi8>, %p: memref<24883200xi8>,
      %w: index, %h: index, %f: index, %n: index, %grad: memref<18000xf32>,
      %mass: memref<18000xf32>, %target: memref<1515xf32>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %four = arith.constant 4 : index
    %five = arith.constant 5 : index
    %lastX = arith.constant 79 : index
    %lastY = arith.constant 44 : index
    %nx = arith.constant 80 : index
    %len = arith.constant 3600 : index
    %zero = arith.constant 0.0 : f32
    %half = arith.constant 0.5 : f32
    %quarter = arith.constant 0.25 : f32
    %area = arith.muli %w, %h : index
    %sz = arith.index_cast %area : index to i32
    %cnt = arith.sitofp %sz : i32 to f32
    %xi = memref.alloca() : memref<3840xindex>
    %xl = memref.alloca() : memref<3840xf32>
    %xr = memref.alloca() : memref<3840xf32>
    %row = memref.alloca() : memref<80xf32>
    %norm = memref.alloca() : memref<80xf32>
    %frame = memref.alloca() : memref<18000xf32>
    %weight = memref.alloca() : memref<18000xf32>
    scf.for %i = %z to %len step %one {
      memref.store %zero, %frame[%i] : memref<18000xf32>
      memref.store %zero, %weight[%i] : memref<18000xf32>
    }
    scf.for %i = %z to %nx step %one {
      memref.store %zero, %norm[%i] : memref<80xf32>
    }
    scf.for %x = %z to %w step %one {
      %k, %l, %r = func.call @basis(%x, %w, %lastX) : (index,index,index) -> (index,f32,f32)
      memref.store %k, %xi[%x] : memref<3840xindex>
      memref.store %l, %xl[%x] : memref<3840xf32>
      memref.store %r, %xr[%x] : memref<3840xf32>
      %j = arith.addi %k, %one : index
      %a = memref.load %norm[%k] : memref<80xf32>
      %b = memref.load %norm[%j] : memref<80xf32>
      %aa = arith.addf %a, %l : f32
      %bb = arith.addf %b, %r : f32
      memref.store %aa, %norm[%k] : memref<80xf32>
      memref.store %bb, %norm[%j] : memref<80xf32>
    }
    %sg, %sb, %sr = scf.for %y = %z to %h step %one iter_args(%g = %zero, %b = %zero, %r = %zero) -> (f32,f32,f32) {
      %off = arith.muli %y, %w : index
      scf.for %j = %z to %nx step %one {
        memref.store %zero, %row[%j] : memref<80xf32>
      }
      %rg, %rb, %rr = scf.for %x = %z to %w step %one iter_args(%u = %zero, %v = %zero, %t = %zero) -> (f32,f32,f32) {
        %i = arith.addi %off, %x : index
        %j = arith.addi %i, %area : index
        %k = arith.addi %j, %area : index
        %dg = func.call @error(%s,%p,%i) : (memref<24883200xi8>,memref<24883200xi8>,index) -> f32
        %db = func.call @error(%s,%p,%j) : (memref<24883200xi8>,memref<24883200xi8>,index) -> f32
        %dr = func.call @error(%s,%p,%k) : (memref<24883200xi8>,memref<24883200xi8>,index) -> f32
        %ac = arith.addf %db, %dr : f32
        %a = arith.mulf %ac, %quarter : f32
        %m = arith.mulf %dg, %half : f32
        %grad0 = arith.addf %a, %m : f32
        %ix = memref.load %xi[%x] : memref<3840xindex>
        %jx = arith.addi %ix, %one : index
        %l = memref.load %xl[%x] : memref<3840xf32>
        %right = memref.load %xr[%x] : memref<3840xf32>
        %lo = memref.load %row[%ix] : memref<80xf32>
        %hi = memref.load %row[%jx] : memref<80xf32>
        %dl = arith.mulf %l, %grad0 : f32
        %dh = arith.mulf %right, %grad0 : f32
        %lp = arith.addf %lo, %dl : f32
        %hp = arith.addf %hi, %dh : f32
        memref.store %lp, %row[%ix] : memref<80xf32>
        memref.store %hp, %row[%jx] : memref<80xf32>
        %ng = arith.addf %u, %dg : f32
        %nb = arith.addf %v, %db : f32
        %nr = arith.addf %t, %dr : f32
        scf.yield %ng, %nb, %nr : f32,f32,f32
      }
      %iy, %yl, %yr = func.call @basis(%y,%h,%lastY) : (index,index,index) -> (index,f32,f32)
      %base = arith.muli %iy, %nx : index
      scf.for %x = %z to %nx step %one {
        %i = arith.addi %base, %x : index
        %j = arith.addi %i, %nx : index
        %v = memref.load %row[%x] : memref<80xf32>
        %a = memref.load %norm[%x] : memref<80xf32>
        func.call @acc(%frame,%i,%v,%yl) : (memref<18000xf32>,index,f32,f32) -> ()
        func.call @acc(%frame,%j,%v,%yr) : (memref<18000xf32>,index,f32,f32) -> ()
        func.call @acc(%weight,%i,%a,%yl) : (memref<18000xf32>,index,f32,f32) -> ()
        func.call @acc(%weight,%j,%a,%yr) : (memref<18000xf32>,index,f32,f32) -> ()
      }
      %ng = arith.addf %g, %rg : f32
      %nb = arith.addf %b, %rb : f32
      %nr = arith.addf %r, %rr : f32
      scf.yield %ng,%nb,%nr : f32,f32,f32
    }
    %mg = arith.divf %sg, %cnt : f32
    %mb = arith.divf %sb, %cnt : f32
    %mr = arith.divf %sr, %cnt : f32
    %start = arith.muli %f, %five : index
    %p1 = arith.addi %start, %one : index
    %p2 = arith.addi %start, %two : index
    memref.store %mg, %target[%start] : memref<1515xf32>
    memref.store %mb, %target[%p1] : memref<1515xf32>
    memref.store %mr, %target[%p2] : memref<1515xf32>
    %sum = arith.addf %mb, %mr : f32
    %g0 = arith.mulf %mg, %half : f32
    %b0 = arith.mulf %sum, %quarter : f32
    %mean = arith.addf %g0, %b0 : f32
    %it, %tl, %tr = func.call @basis(%f,%n,%four) : (index,index,index) -> (index,f32,f32)
    %top = arith.muli %it, %len : index
    scf.for %i = %z to %len step %one {
      %a = arith.addi %top, %i : index
      %b = arith.addi %a, %len : index
      %u = memref.load %frame[%i] : memref<18000xf32>
      %m = memref.load %weight[%i] : memref<18000xf32>
      %dc = arith.mulf %m, %mean : f32
      %v = arith.subf %u, %dc : f32
      func.call @acc(%grad,%a,%v,%tl) : (memref<18000xf32>,index,f32,f32) -> ()
      func.call @acc(%grad,%b,%v,%tr) : (memref<18000xf32>,index,f32,f32) -> ()
      func.call @acc(%mass,%a,%m,%tl) : (memref<18000xf32>,index,f32,f32) -> ()
      func.call @acc(%mass,%b,%m,%tr) : (memref<18000xf32>,index,f32,f32) -> ()
    }
    return
  }
  // Each observation chooses one scalar bottleneck for all five learned
  // edges. A channel is never assigned a separate index or budget.
  func.func private @response(%w: memref<45xf32>, %code: index, %c: index) -> f32 {
    %count = arith.constant 33 : index
    %last = arith.constant 8 : index
    %stride = arith.constant 5 : index
    %ix, %l, %r = func.call @basis(%code,%count,%last) : (index,index,index) -> (index,f32,f32)
    %off = arith.muli %ix, %stride : index
    %a = arith.addi %off, %c : index
    %b = arith.addi %a, %stride : index
    %u = memref.load %w[%a] : memref<45xf32>
    %v = memref.load %w[%b] : memref<45xf32>
    %x = arith.mulf %l, %u : f32
    %y = arith.mulf %r, %v : f32
    %p = arith.addf %x, %y : f32
    return %p : f32
  }

  func.func @joint_fit100(%data: memref<1515xf32>, %knots: memref<45xf32>, %words: memref<303xi8>, %n: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %five = arith.constant 5 : index
    %eight = arith.constant 8 : index
    %steps = arith.constant 41 : index
    %size = arith.constant 45 : index
    %count = arith.constant 33 : index
    %zero = arith.constant 0.0 : f32
    %eps = arith.constant 0.01 : f32
    %rate = arith.constant 0.9 : f32
    %scale = arith.constant 4.0 : f32
    %max = arith.constant 1.0e+12 : f32
    %dw = memref.alloca() : memref<45xf32>
    %mass = memref.alloca() : memref<45xf32>
    scf.for %j = %z to %size step %one {
      %k = arith.divui %j, %five : index
      %ki = arith.index_cast %k : index to i32
      %kf = arith.sitofp %ki : i32 to f32
      %d = arith.subf %kf, %scale : f32
      %a = arith.mulf %d, %scale : f32
      memref.store %a, %knots[%j] : memref<45xf32>
    }
    scf.for %step = %z to %steps step %one {
      scf.for %j = %z to %size step %one {
        memref.store %zero, %dw[%j] : memref<45xf32>
        memref.store %eps, %mass[%j] : memref<45xf32>
      }
      scf.for %i = %z to %n step %one {
        %start = arith.muli %i, %five : index
        %best, %loss = scf.for %v = %z to %count step %one iter_args(%old = %z, %min = %max) -> (index,f32) {
          %cost = scf.for %c = %z to %five step %one iter_args(%s = %zero) -> (f32) {
            %p = func.call @response(%knots,%v,%c) : (memref<45xf32>,index,index) -> f32
            %index = arith.addi %start, %c : index
            %gt = memref.load %data[%index] : memref<1515xf32>
            %diff = arith.subf %p, %gt : f32
            %sq = arith.mulf %diff, %diff : f32
            %next = arith.addf %s, %sq : f32
            scf.yield %next : f32
          }
          %win = arith.cmpf olt, %cost, %min : f32
          %idx = arith.select %win, %v, %old : index
          %val = arith.minimumf %cost, %min : f32
          scf.yield %idx,%val : index,f32
        }
        %byte = arith.index_cast %best : index to i8
        memref.store %byte, %words[%i] : memref<303xi8>
        %k, %a, %b = func.call @basis(%best,%count,%eight) : (index,index,index) -> (index,f32,f32)
        %base = arith.muli %k, %five : index
        scf.for %c = %z to %five step %one {
          %p = func.call @response(%knots,%best,%c) : (memref<45xf32>,index,index) -> f32
          %at = arith.addi %start, %c : index
          %gt = memref.load %data[%at] : memref<1515xf32>
          %err = arith.subf %gt, %p : f32
          %j = arith.addi %base, %c : index
          %l = arith.addi %j, %five : index
          %dl = arith.mulf %a, %err : f32
          %dr = arith.mulf %b, %err : f32
          %g1 = memref.load %dw[%j] : memref<45xf32>
          %g2 = memref.load %dw[%l] : memref<45xf32>
          %d1 = arith.addf %g1, %dl : f32
          %d2 = arith.addf %g2, %dr : f32
          memref.store %d1, %dw[%j] : memref<45xf32>
          memref.store %d2, %dw[%l] : memref<45xf32>
          %m1 = memref.load %mass[%j] : memref<45xf32>
          %m2 = memref.load %mass[%l] : memref<45xf32>
          %n1 = arith.addf %m1, %a : f32
          %n2 = arith.addf %m2, %b : f32
          memref.store %n1, %mass[%j] : memref<45xf32>
          memref.store %n2, %mass[%l] : memref<45xf32>
        }
      }
      scf.for %i = %z to %size step %one {
        %m = memref.load %mass[%i] : memref<45xf32>
        %g = memref.load %dw[%i] : memref<45xf32>
        %v = memref.load %knots[%i] : memref<45xf32>
        %d = arith.divf %g, %m : f32
        %s = arith.mulf %rate, %d : f32
        %u = arith.addf %v, %s : f32
        memref.store %u, %knots[%i] : memref<45xf32>
      }
    }
    return
  }
  func.func @field_audio(%ref: memref<8192xi16>, %pcm: memref<8192xi16>, %frames: index, %ch: index,
      %f: index, %target: memref<1515xf32>, %head: memref<45xf32>, %code: index, %fit: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %five = arith.constant 5 : index
    %z = arith.constant 0.0 : f32
    %u = arith.constant 1.0 : f32
    %scale = arith.constant 32.0 : f32
    %lo = arith.constant -16.0 : f32
    %hi = arith.constant 16.0 : f32
    %min = arith.constant -32768.0 : f32
    %max = arith.constant 32767.0 : f32
    %prior = arith.constant 65536.0 : f32
    scf.for %c = %zero to %ch step %one {
      %out = arith.addi %c, %three : index
      scf.if %fit {
        // The scaled gradient of signed sample error at the identity.
        %g, %m = scf.for %j = %zero to %frames step %one iter_args(%a = %z, %b = %prior) -> (f32,f32) {
          %off = arith.muli %j, %ch : index
          %i = arith.addi %off, %c : index
          %x = memref.load %pcm[%i] : memref<8192xi16>
          %y = memref.load %ref[%i] : memref<8192xi16>
          %s = arith.sitofp %x : i16 to f32
          %t = arith.sitofp %y : i16 to f32
          %err = arith.subf %t, %s : f32
          %p = arith.mulf %s, %err : f32
          %q = arith.mulf %s, %s : f32
          %r = arith.addf %a, %p : f32
          %v = arith.addf %b, %q : f32
          scf.yield %r,%v : f32,f32
        }
        %rel = arith.divf %g, %m : f32
        %d = arith.mulf %scale, %rel : f32
        %a = arith.maximumf %lo, %d : f32
        %b = arith.minimumf %hi, %a : f32
        %base = arith.muli %f, %five : index
        %dst = arith.addi %base, %out : index
        memref.store %b, %target[%dst] : memref<1515xf32>
      } else {
        %gain = func.call @response(%head,%code,%out) : (memref<45xf32>,index,index) -> f32
        %low = arith.maximumf %gain, %lo : f32
        %val = arith.minimumf %low, %hi : f32
        %adj = arith.divf %val, %scale : f32
        %factor = arith.addf %u, %adj : f32
        scf.for %j = %zero to %frames step %one {
          %off = arith.muli %j, %ch : index
          %i = arith.addi %off, %c : index
          %x = memref.load %pcm[%i] : memref<8192xi16>
          %s = arith.sitofp %x : i16 to f32
          %pr = arith.mulf %s, %factor : f32
          %l = arith.maximumf %pr, %min : f32
          %clamp = arith.minimumf %l, %max : f32
          %round = math.roundeven %clamp : f32
          %sample = arith.fptosi %round : f32 to i16
          memref.store %sample, %pcm[%i] : memref<8192xi16>
        }
      }
    }
    return
  }

  func.func @field_output(%rgb: memref<24883200xi8>, %w: index, %h: index, %f: index, %n: index,
      %field: memref<18000xf32>, %head: memref<45xf32>, %code: index, %variant: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %four = arith.constant 4 : index
    %nx = arith.constant 80 : index
    %lastX = arith.constant 79 : index
    %lastY = arith.constant 44 : index
    %len = arith.constant 3600 : index
    %lo = arith.constant 0.0 : f32
    %hi = arith.constant 255.0 : f32
    %half = arith.constant 0.5 : f32
    %tmp = memref.alloca() : memref<3600xf32>
    %row = memref.alloca() : memref<80xf32>
    %index = memref.alloca() : memref<3840xindex>
    %frac = memref.alloca() : memref<3840xf32>
    %offset = memref.alloca() : memref<3xf32>
    %area = arith.muli %w, %h : index
    %kt, %a, %b = func.call @basis(%f,%n,%four) : (index,index,index) -> (index,f32,f32)
    %base = arith.muli %kt, %len : index
    scf.for %c = %zero to %three step %one {
      %dc = func.call @response(%head,%code,%c) : (memref<45xf32>,index,index) -> f32
      memref.store %dc, %offset[%c] : memref<3xf32>
    }
    scf.for %j = %zero to %len step %one {
      %i = arith.addi %base, %j : index
      %k = arith.addi %i, %len : index
      %u = memref.load %field[%i] : memref<18000xf32>
      %v = memref.load %field[%k] : memref<18000xf32>
      %l = arith.mulf %u, %a : f32
      %r = arith.mulf %v, %b : f32
      %sum = arith.addf %l, %r : f32
      memref.store %sum, %tmp[%j] : memref<3600xf32>
    }
    scf.for %x = %zero to %w step %one {
      %k, %l, %r = func.call @basis(%x,%w,%lastX) : (index,index,index) -> (index,f32,f32)
      memref.store %k, %index[%x] : memref<3840xindex>
      memref.store %r, %frac[%x] : memref<3840xf32>
    }
    scf.for %y = %zero to %h step %one {
      %iy, %yl, %yr = func.call @basis(%y,%h,%lastY) : (index,index,index) -> (index,f32,f32)
      %off = arith.muli %iy, %nx : index
      scf.for %x = %zero to %nx step %one {
        %i = arith.addi %off, %x : index
        %j = arith.addi %i, %nx : index
        %u = memref.load %tmp[%i] : memref<3600xf32>
        %v = memref.load %tmp[%j] : memref<3600xf32>
        %l = arith.mulf %u, %yl : f32
        %r = arith.mulf %v, %yr : f32
        %sum = arith.addf %l, %r : f32
        memref.store %sum, %row[%x] : memref<80xf32>
      }
      %start = arith.muli %y, %w : index
      scf.for %x = %zero to %w step %one {
        %i = memref.load %index[%x] : memref<3840xindex>
        %j = arith.addi %i, %one : index
        %u = memref.load %row[%i] : memref<80xf32>
        %v = memref.load %row[%j] : memref<80xf32>
        %r = memref.load %frac[%x] : memref<3840xf32>
        %d = arith.subf %v, %u : f32
        %l = arith.mulf %d, %r : f32
        %delta = arith.addf %u, %l : f32
        %idx = arith.addi %start, %x : index
        scf.for %c = %zero to %three step %one {
          %p = arith.muli %c, %area : index
          %k = arith.addi %p, %idx : index
          %byte = memref.load %rgb[%k] : memref<24883200xi8>
          %val = arith.uitofp %byte : i8 to f32
          %dc = memref.load %offset[%c] : memref<3xf32>
          %mid = arith.constant 128.0 : f32
          %slope = arith.constant 0.3125 : f32
          %ctr = arith.subf %val, %mid : f32
          %detail = arith.mulf %ctr, %slope : f32
          %adjust = arith.addf %val, %detail : f32
          %modulated = arith.mulf %delta, %half : f32
          %bump = arith.addf %adjust, %dc : f32
          %alt = arith.addf %bump, %modulated : f32
          %a0 = arith.addf %val, %dc : f32
          %plain = arith.addf %a0, %delta : f32
          // The third readout restricts the effect of the low frequency
          // field on titles where the existing edges already match.
          %gain = arith.constant 0.1875 : f32
          %mix = arith.constant 0.0625 : f32
          %high = arith.mulf %gain, %ctr : f32
          %partial = arith.mulf %mix, %delta : f32
          %bias = arith.mulf %half, %dc : f32
          %v0 = arith.addf %val, %high : f32
          %v1 = arith.addf %v0, %bias : f32
          %weak = arith.addf %v1, %partial : f32
          %boost = arith.cmpi eq, %variant, %one : index
          %normal = arith.cmpi eq, %variant, %zero : index
          %vp = arith.select %boost, %alt, %weak : f32
          %a1 = arith.select %normal, %plain, %vp : f32
          %z = arith.maximumf %lo, %a1 : f32
          %b0 = arith.minimumf %z, %hi : f32
          %round = arith.addf %b0, %half : f32
          %out = arith.fptoui %round : f32 to i8
          memref.store %out, %rgb[%k] : memref<24883200xi8>
        }
      }
    }
    return
  }
  // Each source value appears on one axis of a 768 by 768 matrix of
  // cooccurrences. The gradient later sums predicted spline responses
  // conditional on this input, including responses of the other inputs.
  func.func @color_observe(%ref: memref<24883200xi8>, %base: memref<24883200xi8>,
      %area: index, %pairs: memref<768x768xi64>, %sums: memref<768x3xi64>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %span = arith.constant 256 : index
    %u = arith.constant 1 : i64
    %index = memref.alloca() : memref<3xindex>
    %value = memref.alloca() : memref<3xi64>
    scf.for %i = %z to %area step %one {
      scf.for %c = %z to %three step %one {
        %off = arith.muli %c, %area : index
        %k = arith.addi %off, %i : index
        %v = memref.load %base[%k] : memref<24883200xi8>
        %r = memref.load %ref[%k] : memref<24883200xi8>
        %x = arith.extui %v : i8 to i64
        %y = arith.extui %r : i8 to i64
        %val = arith.index_cast %x : i64 to index
        %start = arith.muli %c, %span : index
        %p = arith.addi %start, %val : index
        %d = arith.subi %y, %x : i64
        memref.store %p, %index[%c] : memref<3xindex>
        memref.store %d, %value[%c] : memref<3xi64>
      }
      scf.for %a = %z to %three step %one {
        %x = memref.load %index[%a] : memref<3xindex>
        scf.for %b = %z to %three step %one {
          %y = memref.load %index[%b] : memref<3xindex>
          %d = memref.load %value[%b] : memref<3xi64>
          %cnt = memref.load %pairs[%x,%y] : memref<768x768xi64>
          %sum = memref.load %sums[%x,%b] : memref<768x3xi64>
          %plus = arith.addi %cnt, %u : i64
          %more = arith.addi %sum, %d : i64
          memref.store %plus, %pairs[%x,%y] : memref<768x768xi64>
          memref.store %more, %sums[%x,%b] : memref<768x3xi64>
        }
      }
    }
    return
  }
  // Residual parameterization of the three input by three output spline
  // layer. Expand the seventeen knots once for each possible byte input.
  func.func private @expand_color(%w: memref<51x3xf32>, %lut: memref<768x3xf32>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %n = arith.constant 768 : index
    %span = arith.constant 256 : index
    %k = arith.constant 17 : index
    %last = arith.constant 16 : index
    scf.for %i = %z to %n step %one {
      %v = arith.remui %i, %span : index
      %plane = arith.divui %i, %span : index
      %off = arith.muli %plane, %k : index
      %j, %l, %r = func.call @basis(%v,%span,%last) : (index,index,index) -> (index,f32,f32)
      %p = arith.addi %off, %j : index
      %q = arith.addi %p, %one : index
      scf.for %c = %z to %three step %one {
        %a = memref.load %w[%p,%c] : memref<51x3xf32>
        %b = memref.load %w[%q,%c] : memref<51x3xf32>
        %x = arith.mulf %a, %l : f32
        %y = arith.mulf %b, %r : f32
        %s = arith.addf %x, %y : f32
        memref.store %s, %lut[%i,%c] : memref<768x3xf32>
      }
    }
    return
  }
  // For a fixed input value i, sum_j count(i,j) * edge(j,c) is
  // exactly the sum of all predictions on pixels having that value.
  // Iterating on these statistics avoids replaying a multi GB clip per step.
  func.func @color_train(%pairs: memref<768x768xi64>, %sums: memref<768x3xi64>,
                         %model: memref<51x3xi16>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %steps = arith.constant 48 : index
    %nodes = arith.constant 51 : index
    %n = arith.constant 768 : index
    %span = arith.constant 256 : index
    %k = arith.constant 17 : index
    %last = arith.constant 16 : index
    %zero = arith.constant 0.0 : f32
    %prior = arith.constant 1024.0 : f32
    %lr = arith.constant 0.3125 : f32
    %scale = arith.constant 128.0 : f32
    %max = arith.constant 255.0 : f32
    %min = arith.constant -255.0 : f32
    %w = memref.alloca() : memref<51x3xf32>
    %dw = memref.alloca() : memref<51x3xf32>
    %mass = memref.alloca() : memref<51xf32>
    %table = memref.alloca() : memref<768x3xf32>
    scf.for %i = %z to %nodes step %one {
      scf.for %c = %z to %three step %one {
        memref.store %zero, %w[%i,%c] : memref<51x3xf32>
      }
    }
    scf.for %step = %z to %steps step %one {
      func.call @expand_color(%w,%table) : (memref<51x3xf32>,memref<768x3xf32>) -> ()
      scf.for %i = %z to %nodes step %one {
        memref.store %prior, %mass[%i] : memref<51xf32>
        scf.for %c = %z to %three step %one {
          memref.store %zero, %dw[%i,%c] : memref<51x3xf32>
        }
      }
      scf.for %i = %z to %n step %one {
        %v = arith.remui %i, %span : index
        %plane = arith.divui %i, %span : index
        %off = arith.muli %plane, %k : index
        %node, %l, %r = func.call @basis(%v,%span,%last) : (index,index,index) -> (index,f32,f32)
        %p = arith.addi %off, %node : index
        %q = arith.addi %p, %one : index
        %cnt = memref.load %pairs[%i,%i] : memref<768x768xi64>
        %t = arith.sitofp %cnt : i64 to f32
        %ml = arith.mulf %t, %l : f32
        %mr = arith.mulf %t, %r : f32
        %al = memref.load %mass[%p] : memref<51xf32>
        %ar = memref.load %mass[%q] : memref<51xf32>
        %bl = arith.addf %al, %ml : f32
        %br = arith.addf %ar, %mr : f32
        memref.store %bl, %mass[%p] : memref<51xf32>
        memref.store %br, %mass[%q] : memref<51xf32>
        scf.for %c = %z to %three step %one {
          %sum = memref.load %sums[%i,%c] : memref<768x3xi64>
          %goal = arith.sitofp %sum : i64 to f64
          %res = scf.for %j = %z to %n step %one iter_args(%e = %goal) -> (f64) {
            %hist = memref.load %pairs[%i,%j] : memref<768x768xi64>
            %val = memref.load %table[%j,%c] : memref<768x3xf32>
            %a = arith.sitofp %hist : i64 to f64
            %b = arith.extf %val : f32 to f64
            %d = arith.mulf %a, %b : f64
            %next = arith.subf %e, %d : f64
            scf.yield %next : f64
          }
          %err = arith.truncf %res : f64 to f32
          %dl = arith.mulf %l, %err : f32
          %dr = arith.mulf %r, %err : f32
          %a0 = memref.load %dw[%p,%c] : memref<51x3xf32>
          %a1 = memref.load %dw[%q,%c] : memref<51x3xf32>
          %b0 = arith.addf %a0, %dl : f32
          %b1 = arith.addf %a1, %dr : f32
          memref.store %b0, %dw[%p,%c] : memref<51x3xf32>
          memref.store %b1, %dw[%q,%c] : memref<51x3xf32>
        }
      }
      scf.for %i = %z to %nodes step %one {
        %m = memref.load %mass[%i] : memref<51xf32>
        %rate = arith.divf %lr, %m : f32
        scf.for %c = %z to %three step %one {
          %v = memref.load %w[%i,%c] : memref<51x3xf32>
          %d = memref.load %dw[%i,%c] : memref<51x3xf32>
          %delta = arith.mulf %rate, %d : f32
          %out = arith.addf %v, %delta : f32
          %low = arith.maximumf %min, %out : f32
          %bound = arith.minimumf %max, %low : f32
          memref.store %bound, %w[%i,%c] : memref<51x3xf32>
        }
      }
    }
    scf.for %i = %z to %nodes step %one {
      scf.for %c = %z to %three step %one {
        %w0 = memref.load %w[%i,%c] : memref<51x3xf32>
        %v = arith.mulf %scale, %w0 : f32
        %q = math.roundeven %v : f32
        %u = arith.fptosi %q : f32 to i16
        memref.store %u, %model[%i,%c] : memref<51x3xi16>
      }
    }
    return
  }
  // A choice of common response strength keeps the learned correction
  // from attenuating all three channels equally on the detailed frames.
  func.func @paint100(%rgb: memref<24883200xi8>, %area: index, %model: memref<51x3xi16>, %mode: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %nodes = arith.constant 51 : index
    %n = arith.constant 768 : index
    %span = arith.constant 256 : index
    %last = arith.constant 512 : index
    %max = arith.constant 255.0 : f32
    %zero = arith.constant 0.0 : f32
    %half = arith.constant 0.5 : f32
    %quarter = arith.constant 0.25 : f32
    %scale = arith.constant 128.0 : f32
    %u = arith.constant 1.0 : f32
    %strong = arith.constant 1.25 : f32
    %same = arith.cmpi eq, %mode, %one : index
    %high = arith.cmpi eq, %mode, %two : index
    %alt = arith.select %high, %strong, %half : f32
    %factor = arith.select %same, %u, %alt : f32
    %four = arith.constant 4 : index
    %five = arith.constant 5 : index
    %six = arith.constant 6 : index
    %seven = arith.constant 7 : index
    %active = arith.cmpi uge, %mode, %six : index
    %restore = arith.cmpi eq, %mode, %seven : index
    %bounded = arith.cmpi uge, %mode, %four : index
    %soft = arith.cmpi eq, %mode, %five : index
    %keep = arith.constant 0.625 : f32
    %power = arith.select %soft, %keep, %u : f32
    %w = memref.alloca() : memref<51x3xf32>
    %lut = memref.alloca() : memref<768x3xf32>
    scf.for %i = %z to %nodes step %one {
      scf.for %c = %z to %three step %one {
        %v = memref.load %model[%i,%c] : memref<51x3xi16>
        %f = arith.sitofp %v : i16 to f32
        %d = arith.divf %f, %scale : f32
        memref.store %d, %w[%i,%c] : memref<51x3xf32>
      }
    }
    func.call @expand_color(%w,%lut) : (memref<51x3xf32>,memref<768x3xf32>) -> ()
    scf.for %j = %z to %n step %one {
      %g = memref.load %lut[%j,%z] : memref<768x3xf32>
      %b = memref.load %lut[%j,%one] : memref<768x3xf32>
      %r = memref.load %lut[%j,%two] : memref<768x3xf32>
      %sum = arith.addf %b, %r : f32
      %a = arith.mulf %sum, %quarter : f32
      %v = arith.mulf %g, %half : f32
      %mean = arith.addf %a, %v : f32
      %mix = arith.mulf %mean, %factor : f32
      // Constrain the shared change in RGB. The high sensitivity of
      // green and low sensitivity of blue set the residual penalty.
      %wg = arith.constant 0.58 : f32
      %wb = arith.constant 0.12 : f32
      %wr = arith.constant 0.30 : f32
      %dg = arith.mulf %g, %wg : f32
      %db = arith.mulf %b, %wb : f32
      %dr = arith.mulf %r, %wr : f32
      %gb = arith.addf %dg, %db : f32
      %rgbDelta = arith.addf %gb, %dr : f32
      %common = arith.select %bounded, %rgbDelta, %mix : f32
      %idx = arith.divui %j, %span : index
      %val = arith.remui %j, %span : index
      %val32 = arith.index_cast %val : index to i32
      %skip = arith.sitofp %val32 : i32 to f32
      scf.for %c = %z to %three step %one {
        %a0 = memref.load %lut[%j,%c] : memref<768x3xf32>
        %offset = arith.subf %a0, %common : f32
        %delta = arith.mulf %offset, %power : f32
        %diag = arith.cmpi eq, %idx, %c : index
        %add = arith.select %diag, %skip, %zero : f32
        %edge = arith.addf %add, %delta : f32
        memref.store %edge, %lut[%j,%c] : memref<768x3xf32>
      }
    }
    %deltas = memref.alloca() : memref<3xf32>
    %adjusted = memref.alloca() : memref<3xf32>
    scf.for %i = %z to %area step %one {
      %j = arith.addi %i, %area : index
      %k = arith.addi %j, %area : index
      %green = memref.load %rgb[%i] : memref<24883200xi8>
      %blue = memref.load %rgb[%j] : memref<24883200xi8>
      %red = memref.load %rgb[%k] : memref<24883200xi8>
      %gi = arith.index_castui %green : i8 to index
      %bi = arith.index_castui %blue : i8 to index
      %ri = arith.index_castui %red : i8 to index
      %bl = arith.addi %bi, %span : index
      %re = arith.addi %ri, %last : index
      scf.for %c = %z to %three step %one {
        %g = memref.load %lut[%gi,%c] : memref<768x3xf32>
        %b = memref.load %lut[%bl,%c] : memref<768x3xf32>
        %r = memref.load %lut[%re,%c] : memref<768x3xf32>
        %p = arith.addf %g, %b : f32
        %q = arith.addf %p, %r : f32
        %x = arith.maximumf %q, %zero : f32
        %y = arith.minimumf %x, %max : f32
        memref.store %y, %adjusted[%c] : memref<3xf32>
        %off0 = arith.muli %c, %area : index
        %loc0 = arith.addi %i, %off0 : index
        %src = memref.load %rgb[%loc0] : memref<24883200xi8>
        %x0 = arith.uitofp %src : i8 to f32
        %diff = arith.subf %y, %x0 : f32
        memref.store %diff, %deltas[%c] : memref<3xf32>
      }
      // Recompute the residual after clamping each component. Only
      // saturation can break the first projection in exact arithmetic.
      %dg = memref.load %deltas[%z] : memref<3xf32>
      %db = memref.load %deltas[%one] : memref<3xf32>
      %dr = memref.load %deltas[%two] : memref<3xf32>
      %wg = arith.constant 0.58 : f32
      %wb = arith.constant 0.12 : f32
      %wr = arith.constant 0.30 : f32
      %gd = arith.mulf %dg, %wg : f32
      %bd = arith.mulf %db, %wb : f32
      %rd = arith.mulf %dr, %wr : f32
      %gb = arith.addf %gd, %bd : f32
      %shift = arith.addf %gb, %rd : f32
      %simple = arith.select %bounded, %shift, %zero : f32
      %corr = scf.if %active -> (f32) {
        // Preserve the shared response after saturation. Redistribute
        // only through components able to move in the required direction.
        // In the last variant a small detail gain follows the magnitude
        // of the predicted color residual, fading to zero at the identity.
        %magG = math.absf %dg : f32
        %magB = math.absf %db : f32
        %magR = math.absf %dr : f32
        %peak = arith.maximumf %magG, %magB : f32
        %mag = arith.maximumf %magR, %peak : f32
        %step = arith.constant 0.001953125 : f32
        %cap = arith.constant 0.125 : f32
        %gain0 = arith.mulf %mag, %step : f32
        %gain = arith.minimumf %gain0, %cap : f32
        %xg = arith.uitofp %green : i8 to f32
        %xb = arith.uitofp %blue : i8 to f32
        %xr = arith.uitofp %red : i8 to f32
        %xg0 = arith.mulf %xg, %wg : f32
        %xb0 = arith.mulf %xb, %wb : f32
        %xr0 = arith.mulf %xr, %wr : f32
        %pair = arith.addf %xg0, %xb0 : f32
        %level = arith.addf %pair, %xr0 : f32
        %centered = arith.subf %level, %scale : f32
        %boost = arith.mulf %centered, %gain : f32
        %target = arith.select %restore, %boost, %zero : f32
        %diff = arith.subf %shift, %target : f32
        %sub = arith.cmpf ogt, %diff, %zero : f32
        %stop = arith.select %sub, %zero, %max : f32
        %gv = memref.load %adjusted[%z] : memref<3xf32>
        %bv = memref.load %adjusted[%one] : memref<3xf32>
        %rv = memref.load %adjusted[%two] : memref<3xf32>
        %okG = arith.cmpf one, %gv, %stop : f32
        %okB = arith.cmpf one, %bv, %stop : f32
        %okR = arith.cmpf one, %rv, %stop : f32
        %ag = arith.select %okG, %wg, %zero : f32
        %ab = arith.select %okB, %wb, %zero : f32
        %ar = arith.select %okR, %wr, %zero : f32
        %agb = arith.addf %ag, %ab : f32
        %mass = arith.addf %agb, %ar : f32
        %den = arith.maximumf %mass, %wb : f32
        %value = arith.divf %diff, %den : f32
        scf.yield %value : f32
      } else {
        scf.yield %simple : f32
      }
      scf.for %c = %z to %three step %one {
        %raw = memref.load %adjusted[%c] : memref<3xf32>
        %value = arith.subf %raw, %corr : f32
        %low = arith.maximumf %zero, %value : f32
        %capped = arith.minimumf %max, %low : f32
        %round = arith.addf %capped, %half : f32
        %pixel = arith.fptoui %round : f32 to i8
        %off = arith.muli %c, %area : index
        %loc = arith.addi %i, %off : index
        memref.store %pixel, %rgb[%loc] : memref<24883200xi8>
      }
    }
    return
  }
}
