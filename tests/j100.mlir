// Adjoint of the x and y first degree spline bases. The last lane is
// support mass, so all four sums remain additive across native frames.
module {
  func.func @joint_moments(%rgb: memref<24883200xi8>, %w: index, %h: index,
                           %moment: memref<113597xvector<4xf32>>, %trajectory: memref<303x3xi16>, %frame: index, %align: i1) {
    %warp = func.call @motion(%trajectory,%frame) : (memref<303x3xi16>,index) -> vector<4xf32>
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %last = arith.constant 448 : index
    %ny = arith.constant 252 : index
    %nx = arith.constant 449 : index
    %len = arith.constant 113597 : index
    %one = arith.constant 1.0 : f32
    %zero = arith.constant dense<0.0> : vector<4xf32>
    %row = memref.alloca() : memref<449xvector<4xf32>>
    %at = memref.alloca() : memref<3840xindex>
    %right = memref.alloca() : memref<3840xf32>
    %area = arith.muli %w, %h : index
    scf.for %i = %z to %len step %u {
      memref.store %zero, %moment[%i] : memref<113597xvector<4xf32>>
    }
    scf.for %x = %z to %w step %u {
      %k, %l, %r = scf.if %align -> (index,f32,f32) {
        %pos, %a0, %b0, %gradient = func.call @coord(%x,%w,%last,%z,%warp) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
        scf.yield %pos, %a0, %b0 : index,f32,f32
      } else {
        %pos, %a0, %b0 = func.call @basis(%x,%w,%last) : (index,index,index) -> (index,f32,f32)
        scf.yield %pos, %a0, %b0 : index,f32,f32
      }
      memref.store %k, %at[%x] : memref<3840xindex>
      memref.store %r, %right[%x] : memref<3840xf32>
    }
    scf.for %y = %z to %h step %u {
      %off = arith.muli %y, %w : index
      scf.for %k = %z to %nx step %u {
        memref.store %zero, %row[%k] : memref<449xvector<4xf32>>
      }
      scf.for %x = %z to %w step %u {
        %i = arith.addi %off, %x : index
        %j = arith.addi %i, %area : index
        %k = arith.addi %j, %area : index
        %a = memref.load %rgb[%i] : memref<24883200xi8>
        %b = memref.load %rgb[%j] : memref<24883200xi8>
        %c = memref.load %rgb[%k] : memref<24883200xi8>
        %av = arith.uitofp %a : i8 to f32
        %bv = arith.uitofp %b : i8 to f32
        %cv = arith.uitofp %c : i8 to f32
        %v0 = vector.insert %av, %zero[0] : f32 into vector<4xf32>
        %v1 = vector.insert %bv, %v0[1] : f32 into vector<4xf32>
        %v2 = vector.insert %cv, %v1[2] : f32 into vector<4xf32>
        %v = vector.insert %one, %v2[3] : f32 into vector<4xf32>
        %p = memref.load %at[%x] : memref<3840xindex>
        %q = arith.addi %p, %u : index
        %f = memref.load %right[%x] : memref<3840xf32>
        %t = vector.broadcast %f : f32 to vector<4xf32>
        %r = arith.mulf %v, %t : vector<4xf32>
        %l = arith.subf %v, %r : vector<4xf32>
        %lp = memref.load %row[%p] : memref<449xvector<4xf32>>
        %rp = memref.load %row[%q] : memref<449xvector<4xf32>>
        %xl = arith.addf %lp, %l : vector<4xf32>
        %xr = arith.addf %rp, %r : vector<4xf32>
        memref.store %xl, %row[%p] : memref<449xvector<4xf32>>
        memref.store %xr, %row[%q] : memref<449xvector<4xf32>>
      }
      %iy, %ly, %ry = scf.if %align -> (index,f32,f32) {
        %pos, %a0, %b0, %gradient = func.call @coord(%y,%h,%ny,%u,%warp) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
        scf.yield %pos, %a0, %b0 : index,f32,f32
      } else {
        %pos, %a0, %b0 = func.call @basis(%y,%h,%ny) : (index,index,index) -> (index,f32,f32)
        scf.yield %pos, %a0, %b0 : index,f32,f32
      }
      %ty = vector.broadcast %ry : f32 to vector<4xf32>
      %base = arith.muli %iy, %nx : index
      scf.for %k = %z to %nx step %u {
        %p = arith.addi %base, %k : index
        %q = arith.addi %p, %nx : index
        %v = memref.load %row[%k] : memref<449xvector<4xf32>>
        %r = arith.mulf %v, %ty : vector<4xf32>
        %l = arith.subf %v, %r : vector<4xf32>
        %lp = memref.load %moment[%p] : memref<113597xvector<4xf32>>
        %rp = memref.load %moment[%q] : memref<113597xvector<4xf32>>
        %yl = arith.addf %lp, %l : vector<4xf32>
        %yr = arith.addf %rp, %r : vector<4xf32>
        memref.store %yl, %moment[%p] : memref<113597xvector<4xf32>>
        memref.store %yr, %moment[%q] : memref<113597xvector<4xf32>>
      }
    }
    return
  }

  // The three learned time splines steer the coordinate query itself.
  // tx and ty are offsets in fine knot units, z is displacement at x=448.
  func.func private @coord(%i: index, %n: index, %last: index, %axis: index, %w: vector<4xf32>) -> (index,f32,f32,f32) {
    %u = arith.constant 1 : index
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %half = arith.constant 0.5 : f32
    %width = arith.constant 448.0 : f32
    %height = arith.constant 252.0 : f32
    %radius = arith.constant 224.0 : f32
    %h = arith.cmpi eq, %axis, %u : index
    %extent = arith.select %h, %height, %width : f32
    %end = arith.subi %n, %u : index
    %ii = arith.index_cast %i : index to i32
    %nn = arith.index_cast %end : index to i32
    %ll = arith.index_cast %last : index to i32
    %a = arith.sitofp %ii : i32 to f32
    %b = arith.sitofp %nn : i32 to f32
    %limit = arith.sitofp %ll : i32 to f32
    %r = arith.divf %a, %b : f32
    %off = arith.subf %r, %half : f32
    %d = arith.mulf %off, %extent : f32
    %g = arith.divf %d, %radius : f32
    %dx = vector.extract %w[%axis] : f32 from vector<4xf32>
    %dz = vector.extract %w[2] : f32 from vector<4xf32>
    %p = arith.mulf %g, %dz : f32
    %m = arith.addf %p, %dx : f32
    %f = arith.divf %m, %extent : f32
    %q = arith.addf %r, %f : f32
    %x = arith.mulf %q, %limit : f32
    %e = arith.maximumf %zero, %x : f32
    %v = arith.minimumf %limit, %e : f32
    %j = arith.fptoui %v : f32 to i32
    %idx = arith.index_cast %j : i32 to index
    %top = arith.subi %last, %u : index
    %k = arith.minui %top, %idx : index
    %ik = arith.index_cast %k : index to i32
    %fk = arith.sitofp %ik : i32 to f32
    %right = arith.subf %v, %fk : f32
    %left = arith.subf %one, %right : f32
    return %k,%left,%right,%g : index,f32,f32,f32
  }

  func.func private @motion(%trajectory: memref<303x3xi16>, %t: index) -> vector<4xf32> {
    %zero = arith.constant dense<0.0> : vector<4xf32>
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %three = arith.constant 3 : index
    %scale = arith.constant 0.0078125 : f32
    %w = scf.for %i = %z to %three step %u iter_args(%r = %zero) -> (vector<4xf32>) {
      %v = memref.load %trajectory[%t,%i] : memref<303x3xi16>
      %a = arith.sitofp %v : i16 to f32
      %x = arith.mulf %a, %scale : f32
      %next = vector.insert %x, %r[%i] : f32 into vector<4xf32>
      scf.yield %next : vector<4xf32>
    }
    return %w : vector<4xf32>
  }
  // RGB gradient of the implicit field evaluated at each training support.
  func.func @joint_track(%anchor: memref<113597xvector<4xf32>>, %input: memref<113597xvector<4xf32>>,
                        %trajectory: memref<303x3xi16>, %f: index, %prior: index) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %three = arith.constant 3 : index
    %nx = arith.constant 449 : index
    %ny = arith.constant 253 : index
    %lx = arith.constant 448 : index
    %ly = arith.constant 252 : index
    %count = arith.constant 113597 : index
    %steps = arith.constant 11 : index
    %zero = arith.constant dense<0.0> : vector<4xf32>
    %reg = arith.constant dense<40000.0> : vector<4xf32>
    %rate = arith.constant dense<0.91> : vector<4xf32>
    %cap = arith.constant dense<[180.0,100.0,100.0,0.0]> : vector<4xf32>
    %neg = arith.negf %cap : vector<4xf32>
    %scale = arith.constant 128.0 : f32
    %same = arith.cmpi eq, %f, %prior : index
    scf.for %i = %z to %count step %u {
      %v = memref.load %input[%i] : memref<113597xvector<4xf32>>
      %mass = vector.shuffle %v, %v [3,3,3,3] : vector<4xf32>,vector<4xf32>
      %a = arith.divf %v, %mass : vector<4xf32>
      %val = vector.insert %scale, %a[3] : f32 into vector<4xf32>
      memref.store %val, %input[%i] : memref<113597xvector<4xf32>>
      scf.if %same {
        memref.store %val, %anchor[%i] : memref<113597xvector<4xf32>>
      }
    }
    %initial = func.call @motion(%trajectory,%prior) : (memref<303x3xi16>,index) -> vector<4xf32>
    %result = scf.for %it = %z to %steps step %u iter_args(%w = %initial) -> (vector<4xf32>) {
      %grad, %mass = scf.for %y = %z to %ny step %u iter_args(%v = %zero,%m = %reg) -> (vector<4xf32>,vector<4xf32>) {
        %k, %left, %right, %ry = func.call @coord(%y,%ny,%ly,%u,%w) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
        %y0 = arith.muli %k, %nx : index
        %y1 = arith.addi %y0, %nx : index
        %row = arith.muli %y, %nx : index
        %b = vector.broadcast %right : f32 to vector<4xf32>
        %yg = vector.broadcast %ry : f32 to vector<4xf32>
        %q, %p = scf.for %x = %z to %nx step %u iter_args(%s = %v,%m0 = %m) -> (vector<4xf32>,vector<4xf32>) {
          %j, %l, %r, %rx = func.call @coord(%x,%nx,%lx,%z,%w) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
          %i = arith.addi %row, %x : index
          %i0 = arith.addi %y0, %j : index
          %i1 = arith.addi %i0, %u : index
          %i2 = arith.addi %y1, %j : index
          %i3 = arith.addi %i2, %u : index
          %t = memref.load %input[%i] : memref<113597xvector<4xf32>>
          %a0 = memref.load %anchor[%i0] : memref<113597xvector<4xf32>>
          %a1 = memref.load %anchor[%i1] : memref<113597xvector<4xf32>>
          %a2 = memref.load %anchor[%i2] : memref<113597xvector<4xf32>>
          %a3 = memref.load %anchor[%i3] : memref<113597xvector<4xf32>>
          %a = vector.broadcast %r : f32 to vector<4xf32>
          %xg = vector.broadcast %rx : f32 to vector<4xf32>
          %top = arith.subf %a1, %a0 : vector<4xf32>
          %bot = arith.subf %a3, %a2 : vector<4xf32>
          %d = arith.subf %bot, %top : vector<4xf32>
          %xoff = arith.mulf %d, %b : vector<4xf32>
          %yoff = arith.mulf %d, %a : vector<4xf32>
          %gx = arith.addf %top, %xoff : vector<4xf32>
          %h = arith.subf %a2, %a0 : vector<4xf32>
          %gy = arith.addf %h, %yoff : vector<4xf32>
          %first = arith.mulf %gx, %xg : vector<4xf32>
          %second = arith.mulf %gy, %yg : vector<4xf32>
          %gz = arith.addf %first, %second : vector<4xf32>
          %sx = arith.mulf %top, %a : vector<4xf32>
          %sy = arith.mulf %gy, %b : vector<4xf32>
          %part = arith.addf %sx, %sy : vector<4xf32>
          %pred = arith.addf %a0, %part : vector<4xf32>
          %err = arith.subf %t, %pred : vector<4xf32>
          %dx = arith.mulf %err, %gx : vector<4xf32>
          %mx = arith.mulf %gx, %gx : vector<4xf32>
          %vx = vector.reduction <add>, %dx : vector<4xf32> into f32
          %ux = vector.reduction <add>, %mx : vector<4xf32> into f32
          %grad0 = vector.insert %vx, %zero[0] : f32 into vector<4xf32>
          %mass0 = vector.insert %ux, %zero[0] : f32 into vector<4xf32>
          %dy = arith.mulf %err, %gy : vector<4xf32>
          %my = arith.mulf %gy, %gy : vector<4xf32>
          %vy = vector.reduction <add>, %dy : vector<4xf32> into f32
          %uy = vector.reduction <add>, %my : vector<4xf32> into f32
          %grad1 = vector.insert %vy, %grad0[1] : f32 into vector<4xf32>
          %mass1 = vector.insert %uy, %mass0[1] : f32 into vector<4xf32>
          %dz = arith.mulf %err, %gz : vector<4xf32>
          %mz = arith.mulf %gz, %gz : vector<4xf32>
          %vz = vector.reduction <add>, %dz : vector<4xf32> into f32
          %uz = vector.reduction <add>, %mz : vector<4xf32> into f32
          %grad2 = vector.insert %vz, %grad1[2] : f32 into vector<4xf32>
          %mass2 = vector.insert %uz, %mass1[2] : f32 into vector<4xf32>
          %n = arith.addf %s, %grad2 : vector<4xf32>
          %wgt = arith.addf %m0, %mass2 : vector<4xf32>
          scf.yield %n, %wgt : vector<4xf32>,vector<4xf32>
        }
        scf.yield %q, %p : vector<4xf32>,vector<4xf32>
      }
      %diff = arith.divf %grad, %mass : vector<4xf32>
      %dw = arith.mulf %diff, %rate : vector<4xf32>
      %value = arith.addf %w, %dw : vector<4xf32>
      %low = arith.maximumf %value, %neg : vector<4xf32>
      %high = arith.minimumf %low, %cap : vector<4xf32>
      scf.yield %high : vector<4xf32>
    }
    scf.for %i = %z to %three step %u {
      %val = vector.extract %result[%i] : f32 from vector<4xf32>
      %v = arith.mulf %val, %scale : f32
      %a = math.roundeven %v : f32
      %b = arith.fptosi %a : f32 to i16
      memref.store %b, %trajectory[%f,%i] : memref<303x3xi16>
    }
    return
  }


  func.func private @scatter(%dst: memref<121100xvector<4xf32>>, %i: index, %v: vector<4xf32>, %w: f32) {
    %old = memref.load %dst[%i] : memref<121100xvector<4xf32>>
    %c = vector.broadcast %w : f32 to vector<4xf32>
    %add = arith.mulf %v, %c : vector<4xf32>
    %sum = arith.addf %old, %add : vector<4xf32>
    memref.store %sum, %dst[%i] : memref<121100xvector<4xf32>>
    return
  }

  // Transpose the nested spline evaluation. Each potential support is
  // aligned to a knot of the original training basis in both directions.
  func.func @joint_fold(%input: memref<113597xvector<4xf32>>, %out: memref<121100xvector<4xf32>>,
                        %nx: index, %ny: index, %nt: index, %t: index, %n: index) {
    %warp = arith.constant dense<0.0> : vector<4xf32>
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %w = arith.constant 449 : index
    %h = arith.constant 253 : index
    %sz = arith.constant 113597 : index
    %zero = arith.constant dense<0.0> : vector<4xf32>
    %one = arith.constant 1.0 : f32
    %lastx = arith.subi %nx, %u : index
    %lasty = arith.subi %ny, %u : index
    %lastt = arith.subi %nt, %u : index
    %plane = arith.muli %nx, %ny : index
    %again = arith.cmpi ugt, %nt, %u : index
    %t0, %tl, %tr = scf.if %again -> (index,f32,f32) {
      %a, %l, %r = func.call @basis(%t,%n,%lastt) : (index,index,index) -> (index,f32,f32)
      %base = arith.muli %a, %plane : index
      scf.yield %base,%l,%r : index,f32,f32
    } else {
      %f = arith.constant 0.0 : f32
      scf.yield %z,%one,%f : index,f32,f32
    }
    %base2 = arith.addi %t0, %plane : index
    %row = memref.alloca() : memref<449xvector<4xf32>>
    %idx = memref.alloca() : memref<449xindex>
    %r0 = memref.alloca() : memref<449xf32>
    scf.for %x = %z to %w step %u {
      %i, %l, %r, %glastx = func.call @coord(%x,%w,%lastx,%z,%warp) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
      memref.store %i, %idx[%x] : memref<449xindex>
      memref.store %r, %r0[%x] : memref<449xf32>
    }
    scf.for %y = %z to %h step %u {
      scf.for %i = %z to %nx step %u {
        memref.store %zero, %row[%i] : memref<449xvector<4xf32>>
      }
      %off = arith.muli %y, %w : index
      scf.for %x = %z to %w step %u {
        %k = arith.addi %off, %x : index
        %v = memref.load %input[%k] : memref<113597xvector<4xf32>>
        %i = memref.load %idx[%x] : memref<449xindex>
        %j = arith.addi %i, %u : index
        %r = memref.load %r0[%x] : memref<449xf32>
        %wt = vector.broadcast %r : f32 to vector<4xf32>
        %a = memref.load %row[%i] : memref<449xvector<4xf32>>
        %b = memref.load %row[%j] : memref<449xvector<4xf32>>
        %hi = arith.mulf %wt, %v : vector<4xf32>
        %lo = arith.subf %v, %hi : vector<4xf32>
        %ax = arith.addf %a, %lo : vector<4xf32>
        %bx = arith.addf %b, %hi : vector<4xf32>
        memref.store %ax, %row[%i] : memref<449xvector<4xf32>>
        memref.store %bx, %row[%j] : memref<449xvector<4xf32>>
      }
      %yi, %l, %r, %glasty = func.call @coord(%y,%h,%lasty,%u,%warp) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
      %yl = arith.mulf %l, %tl : f32
      %yr = arith.mulf %r, %tl : f32
      %vl = arith.mulf %l, %tr : f32
      %vr = arith.mulf %r, %tr : f32
      %yo = arith.muli %yi, %nx : index
      scf.for %x = %z to %nx step %u {
        %v = memref.load %row[%x] : memref<449xvector<4xf32>>
        %k = arith.addi %yo, %x : index
        %i = arith.addi %t0, %k : index
        %j = arith.addi %i, %nx : index
        func.call @scatter(%out,%i,%v,%yl) : (memref<121100xvector<4xf32>>,index,vector<4xf32>,f32) -> ()
        func.call @scatter(%out,%j,%v,%yr) : (memref<121100xvector<4xf32>>,index,vector<4xf32>,f32) -> ()
        scf.if %again {
          %p = arith.addi %base2, %k : index
          %q = arith.addi %p, %nx : index
          func.call @scatter(%out,%p,%v,%vl) : (memref<121100xvector<4xf32>>,index,vector<4xf32>,f32) -> ()
          func.call @scatter(%out,%q,%v,%vr) : (memref<121100xvector<4xf32>>,index,vector<4xf32>,f32) -> ()
        }
      }
    }
    return
  }

  // Differentiate the native squared error through overlapping hats.
  // B'B has a diagonal and two neighbors along each coordinate axis.
  func.func private @axis(%p: memref<121100xvector<4xf32>>,
                           %count: index, %stride: index, %len: index, %native: index, %boost: f32) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %passes = arith.constant 7 : index
    %zero = arith.constant 0.0 : f32
    %last = arith.subi %len, %u : index
    %a = memref.alloca() : memref<449xf32>
    %b = memref.alloca() : memref<449xf32>
    %mass = memref.alloca() : memref<449xf32>
    %tmp = memref.alloca() : memref<449xvector<4xf32>>
    scf.for %i = %z to %len step %u {
      memref.store %zero, %a[%i] : memref<449xf32>
      memref.store %zero, %b[%i] : memref<449xf32>
      memref.store %zero, %mass[%i] : memref<449xf32>
    }
    scf.for %i = %z to %native step %u {
      %k, %l, %r = func.call @basis(%i,%native,%last) : (index,index,index) -> (index,f32,f32)
      %j = arith.addi %k, %u : index
      %cross = arith.mulf %l, %r : f32
      %aa = memref.load %a[%j] : memref<449xf32>
      %bb = memref.load %b[%k] : memref<449xf32>
      %m0 = memref.load %mass[%k] : memref<449xf32>
      %m1 = memref.load %mass[%j] : memref<449xf32>
      %al = arith.addf %aa, %cross : f32
      %br = arith.addf %bb, %cross : f32
      %ml = arith.addf %m0, %l : f32
      %mr = arith.addf %m1, %r : f32
      memref.store %al, %a[%j] : memref<449xf32>
      memref.store %br, %b[%k] : memref<449xf32>
      memref.store %ml, %mass[%k] : memref<449xf32>
      memref.store %mr, %mass[%j] : memref<449xf32>
    }
    %pitch = arith.muli %len, %stride : index
    scf.for %o = %z to %count step %pitch {
      %end = arith.addi %o, %stride : index
      scf.for %start = %o to %end step %u {
        scf.for %j = %z to %len step %u {
          %step = arith.muli %j, %stride : index
          %idx = arith.addi %start, %step : index
          %v = memref.load %p[%idx] : memref<121100xvector<4xf32>>
          memref.store %v, %tmp[%j] : memref<449xvector<4xf32>>
        }
        scf.for %it = %z to %passes step %u {
          %first = memref.load %tmp[%z] : memref<449xvector<4xf32>>
          %unused = scf.for %j = %z to %len step %u iter_args(%prev = %first) -> (vector<4xf32>) {
            %step = arith.muli %j, %stride : index
            %idx = arith.addi %start, %step : index
            %next = arith.addi %j, %u : index
            %r = arith.minui %next, %last : index
            %x = memref.load %tmp[%j] : memref<449xvector<4xf32>>
            %after = memref.load %tmp[%r] : memref<449xvector<4xf32>>
            %v = memref.load %p[%idx] : memref<121100xvector<4xf32>>
            %l0 = memref.load %a[%j] : memref<449xf32>
            %r0 = memref.load %b[%j] : memref<449xf32>
            %m = memref.load %mass[%j] : memref<449xf32>
            %lf = arith.divf %l0, %m : f32
            %rf = arith.divf %r0, %m : f32
            %lv = vector.broadcast %lf : f32 to vector<4xf32>
            %rv = vector.broadcast %rf : f32 to vector<4xf32>
            %ld = arith.subf %x, %prev : vector<4xf32>
            %rd = arith.subf %x, %after : vector<4xf32>
            %dl = arith.mulf %ld, %lv : vector<4xf32>
            %dr = arith.mulf %rd, %rv : vector<4xf32>
            %d0 = arith.addf %dl, %dr : vector<4xf32>
            %scale = vector.broadcast %boost : f32 to vector<4xf32>
            %d = arith.mulf %scale, %d0 : vector<4xf32>
            %y = arith.addf %v, %d : vector<4xf32>
            memref.store %y, %tmp[%j] : memref<449xvector<4xf32>>
            scf.yield %x : vector<4xf32>
          }
        }
        scf.for %j = %z to %len step %u {
          %step = arith.muli %j, %stride : index
          %idx = arith.addi %start, %step : index
          %v = memref.load %tmp[%j] : memref<449xvector<4xf32>>
          memref.store %v, %p[%idx] : memref<121100xvector<4xf32>>
        }
      }
    }
    return
  }

  func.func @joint_target(%p: memref<121100xvector<4xf32>>, %nx: index, %ny: index, %nt: index,
                          %w: index, %h: index, %n: index, %boost: f32) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %zero = arith.constant dense<0.0> : vector<4xf32>
    %shift = arith.constant dense<128.0> : vector<4xf32>
    %plane = arith.muli %nx, %ny : index
    %count = arith.muli %plane, %nt : index
    %dyn = arith.cmpi ugt, %nt, %u : index
    scf.for %i = %z to %plane step %u {
      %sum = scf.for %j = %i to %count step %plane iter_args(%s = %zero) -> (vector<4xf32>) {
        %a = memref.load %p[%j] : memref<121100xvector<4xf32>>
        %next = arith.addf %s, %a : vector<4xf32>
        scf.yield %next : vector<4xf32>
      }
      %m = vector.shuffle %sum, %sum [3,3,3,3] : vector<4xf32>,vector<4xf32>
      %epsilon = arith.constant dense<0.0001> : vector<4xf32>
      %safe = arith.maximumf %epsilon, %m : vector<4xf32>
      %avg = arith.divf %sum, %safe : vector<4xf32>
      scf.if %dyn {
        %i1 = arith.addi %i, %count : index
        memref.store %avg, %p[%i1] : memref<121100xvector<4xf32>>
      }
      %ref = arith.select %dyn, %avg, %shift : vector<4xf32>
      scf.for %j = %i to %count step %plane {
        %a = memref.load %p[%j] : memref<121100xvector<4xf32>>
        %mass = vector.shuffle %a, %a [3,3,3,3] : vector<4xf32>,vector<4xf32>
        %den = arith.maximumf %epsilon, %mass : vector<4xf32>
        %v = arith.divf %a, %den : vector<4xf32>
        %has = arith.cmpf ogt, %mass, %epsilon : vector<4xf32>
        %delta = arith.subf %v, %ref : vector<4xf32>
        %d = arith.select %has, %delta, %zero : vector<4xi1>, vector<4xf32>
        memref.store %d, %p[%j] : memref<121100xvector<4xf32>>
      }
    }
    func.call @axis(%p,%count,%u,%nx,%w,%boost) : (memref<121100xvector<4xf32>>,index,index,index,index,f32) -> ()
    func.call @axis(%p,%count,%nx,%ny,%h,%boost) : (memref<121100xvector<4xf32>>,index,index,index,index,f32) -> ()
    scf.if %dyn {
      func.call @axis(%p,%count,%plane,%nt,%n,%boost) : (memref<121100xvector<4xf32>>,index,index,index,index,f32) -> ()
    }
    return
  }

  // Merge the static and temporal supports into a single chronological
  // latent index. Every sound and picture query uses this same sequence.
  func.func private @order(%i: index, %a: index, %count: index) -> index {
    %u = arith.constant 1 : index
    %b = arith.subi %count, %a : index
    %k = arith.addi %i, %u : index
    %p = arith.muli %i, %b : index
    %q = arith.muli %k, %b : index
    %j = arith.divui %p, %count : index
    %h = arith.divui %q, %count : index
    %s = arith.subi %i, %j : index
    %d = arith.addi %a, %j : index
    %low = arith.cmpi eq, %j, %h : index
    %id = arith.select %low, %s, %d : index
    return %id : index
  }

  func.func @joint_pcm(%pcm: memref<960000xi16>, %n: index, %ch: index,
                        %work: memref<121100xvector<4xf32>>, %data: memref<121100x8xf32>,
                        %a: index, %count: index, %train: i1) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %three = arith.constant 3 : index
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %lo = arith.constant -32768.0 : f32
    %hi = arith.constant 32767.0 : f32
    %last = arith.subi %count, %u : index
    %empty = arith.constant dense<0.0> : vector<4xf32>
    scf.for %c = %z to %ch step %u {
      %col = arith.addi %c, %three : index
      scf.if %train {
        scf.for %i = %z to %count step %u {
          memref.store %empty, %work[%i] : memref<121100xvector<4xf32>>
        }
        scf.for %i = %z to %n step %u {
          %o = arith.muli %i, %ch : index
          %idx = arith.addi %o, %c : index
          %s = memref.load %pcm[%idx] : memref<960000xi16>
          %x = arith.sitofp %s : i16 to f32
          %v0 = vector.insert %x, %empty[0] : f32 into vector<4xf32>
          %v = vector.insert %one, %v0[1] : f32 into vector<4xf32>
          %k, %l, %r = func.call @basis(%i,%n,%last) : (index,index,index) -> (index,f32,f32)
          %j = arith.addi %k, %u : index
          func.call @scatter(%work,%k,%v,%l) : (memref<121100xvector<4xf32>>,index,vector<4xf32>,f32) -> ()
          func.call @scatter(%work,%j,%v,%r) : (memref<121100xvector<4xf32>>,index,vector<4xf32>,f32) -> ()
        }
        scf.for %i = %z to %count step %u {
          %v = memref.load %work[%i] : memref<121100xvector<4xf32>>
          %s = vector.extract %v[0] : f32 from vector<4xf32>
          %m = vector.extract %v[1] : f32 from vector<4xf32>
          %val = arith.divf %s, %m : f32
          %j = func.call @order(%i,%a,%count) : (index,index,index) -> index
          memref.store %val, %data[%j,%col] : memref<121100x8xf32>
        }
      } else {
        scf.for %i = %z to %n step %u {
          %k, %l, %r = func.call @basis(%i,%n,%last) : (index,index,index) -> (index,f32,f32)
          %j = arith.addi %k, %u : index
          %left = func.call @order(%k,%a,%count) : (index,index,index) -> index
          %right = func.call @order(%j,%a,%count) : (index,index,index) -> index
          %x = memref.load %data[%left,%col] : memref<121100x8xf32>
          %y = memref.load %data[%right,%col] : memref<121100x8xf32>
          %a0 = arith.mulf %x, %l : f32
          %a1 = arith.mulf %y, %r : f32
          %val = arith.addf %a0, %a1 : f32
          %low = arith.maximumf %lo, %val : f32
          %clip = arith.minimumf %hi, %low : f32
          %round = math.roundeven %clip : f32
          %out = arith.fptosi %round : f32 to i16
          %o = arith.muli %i, %ch : index
          %idx = arith.addi %o, %c : index
          memref.store %out, %pcm[%idx] : memref<960000xi16>
        }
      }
    }
    return
  }
  // The temporal field also provides the prior for each fine edge.
  // Express its displacement from that prior before joint quantization.
  func.func @joint_focus(%p: memref<121100xvector<4xf32>>, %q: memref<121100xvector<4xf32>>, %n: index, %gain: f32,
                         %width: index, %height: index, %nx: index, %ny: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %lx = arith.subi %nx, %one : index
    %ly = arith.subi %ny, %one : index
    %level = arith.constant dense<128.0> : vector<4xf32>
    %amp = vector.broadcast %gain : f32 to vector<4xf32>
    scf.for %y = %zero to %height step %one {
      %j, %l, %r = func.call @basis(%y,%height,%ly) : (index,index,index) -> (index,f32,f32)
      %off = arith.muli %y, %width : index
      %a = arith.muli %j, %nx : index
      %pos = arith.addi %n, %a : index
      scf.for %x = %zero to %width step %one {
        %k, %la, %ra = func.call @basis(%x,%width,%lx) : (index,index,index) -> (index,f32,f32)
        %i = arith.addi %off, %x : index
        %x0 = arith.addi %pos, %k : index
        %x1 = arith.addi %x0, %one : index
        %x2 = arith.addi %x0, %nx : index
        %x3 = arith.addi %x2, %one : index
        %v0 = memref.load %q[%x0] : memref<121100xvector<4xf32>>
        %v1 = memref.load %q[%x1] : memref<121100xvector<4xf32>>
        %v2 = memref.load %q[%x2] : memref<121100xvector<4xf32>>
        %v3 = memref.load %q[%x3] : memref<121100xvector<4xf32>>
        %top = func.call @lerp4(%v0,%v1,%ra) : (vector<4xf32>,vector<4xf32>,f32) -> vector<4xf32>
        %bot = func.call @lerp4(%v2,%v3,%ra) : (vector<4xf32>,vector<4xf32>,f32) -> vector<4xf32>
        %mean = func.call @lerp4(%top,%bot,%r) : (vector<4xf32>,vector<4xf32>,f32) -> vector<4xf32>
        %prior = arith.subf %mean, %level : vector<4xf32>
        %val = memref.load %p[%i] : memref<121100xvector<4xf32>>
        %diff = arith.subf %val, %prior : vector<4xf32>
        %inc = arith.mulf %diff, %amp : vector<4xf32>
        %v = arith.addf %val, %inc : vector<4xf32>
        memref.store %v, %p[%i] : memref<121100xvector<4xf32>>
      }
    }
    return
  }


  func.func @joint_load(%src: memref<121100xvector<4xf32>>, %data: memref<121100x8xf32>,
                        %count: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %zero = arith.constant 0.0 : f32
    scf.for %i = %z to %count step %one {
      %vec = memref.load %src[%i] : memref<121100xvector<4xf32>>
      %v = vector.insert %zero, %vec[3] : f32 into vector<4xf32>
      vector.store %v, %data[%i,%z] : memref<121100x8xf32>, vector<4xf32>
    }
    return
  }


  // Adapt five analysis splines on the entire current bank. Fit the
  // signed square root response on its occupied support, preserving the
  // checkpoint prior at empty knots and fixing the central point at zero.
  func.func private @train_edge(%data: memref<121100x8xf32>, %count: index,
      %ag: f32, %w: memref<4096xf32>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %five = arith.constant 5 : index
    %epochs = arith.constant 7 : index
    %start = arith.constant 3400 : index
    %vg = arith.constant 0.0078125 : f32
    %half = arith.constant 0.5 : f32
    %zero = arith.constant 0.0 : f32
    %onef = arith.constant 1.0 : f32
    %lr = arith.constant 0.8 : f32
    %grad = memref.alloca() : memref<5xf32>
    %mass = memref.alloca() : memref<5xf32>
    scf.for %c = %z to %five step %one {
      %audio = arith.cmpi uge, %c, %three : index
      %scale = arith.select %audio, %ag, %vg : f32
      %off = arith.muli %c, %five : index
      %base = arith.addi %start, %off : index
      %center = arith.addi %base, %two : index
      memref.store %zero, %w[%center] : memref<4096xf32>
      scf.for %step = %z to %epochs step %one {
        scf.for %j = %z to %five step %one {
          memref.store %zero, %grad[%j] : memref<5xf32>
          memref.store %onef, %mass[%j] : memref<5xf32>
        }
        scf.for %i = %z to %count step %one {
          %v = memref.load %data[%i,%c] : memref<121100x8xf32>
          %x = arith.mulf %v, %scale : f32
          %ax = math.absf %x : f32
          %m = arith.minimumf %ax, %onef : f32
          %s = math.sqrt %m : f32
          %delta = arith.subf %s, %m : f32
          %neg = arith.negf %delta : f32
          %sign = arith.cmpf olt, %x, %zero : f32
          %target = arith.select %sign, %neg, %delta : f32
          %t = arith.mulf %x, %half : f32
          %j, %k, %l, %r = func.call @cross_basis(%t,%z,%z) : (f32,index,index) -> (index,index,f32,f32)
          %a = arith.addi %base, %j : index
          %b = arith.addi %base, %k : index
          %p = memref.load %w[%a] : memref<4096xf32>
          %q = memref.load %w[%b] : memref<4096xf32>
          %y0 = arith.mulf %p, %l : f32
          %y1 = arith.mulf %q, %r : f32
          %pred = arith.addf %y0, %y1 : f32
          %err = arith.subf %target, %pred : f32
          %ml = memref.load %mass[%j] : memref<5xf32>
          %gl = memref.load %grad[%j] : memref<5xf32>
          %dl = arith.mulf %err, %l : f32
          %nl = arith.addf %gl, %dl : f32
          %wl = arith.addf %ml, %l : f32
          memref.store %nl, %grad[%j] : memref<5xf32>
          memref.store %wl, %mass[%j] : memref<5xf32>
          %mr = memref.load %mass[%k] : memref<5xf32>
          %gr = memref.load %grad[%k] : memref<5xf32>
          %dr = arith.mulf %err, %r : f32
          %nr = arith.addf %gr, %dr : f32
          %wr = arith.addf %mr, %r : f32
          memref.store %nr, %grad[%k] : memref<5xf32>
          memref.store %wr, %mass[%k] : memref<5xf32>
        }
        scf.for %j = %z to %five step %one {
          %i = arith.addi %base, %j : index
          %g = memref.load %grad[%j] : memref<5xf32>
          %m = memref.load %mass[%j] : memref<5xf32>
          %v = memref.load %w[%i] : memref<4096xf32>
          %a = arith.divf %g, %m : f32
          %d = arith.mulf %a, %lr : f32
          %update = arith.addf %v, %d : f32
          %fixed = arith.cmpi eq, %j, %two : index
          %next = arith.select %fixed, %zero, %update : f32
          memref.store %next, %w[%i] : memref<4096xf32>
        }
      }
    }
    return
  }

  // Both the observations and the quantized hypotheses use the same trained space.
  func.func private @features(%v: vector<8xf32>, %weights: memref<4096xf32>, %ag: f32) -> vector<8xf32> {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %three = arith.constant 3 : index
    %five = arith.constant 5 : index
    %zero = arith.constant 0.0 : f32
    %blank = arith.constant dense<0.0> : vector<8xf32>
    %vg = arith.constant 0.0078125 : f32
    %skip = arith.constant 0.375 : f32
    %out = scf.for %j = %z to %five step %u iter_args(%vec = %blank) -> (vector<8xf32>) {
      %is_pcm = arith.cmpi uge, %j, %three : index
      %start = arith.constant 3400 : index
      %half = arith.constant 0.5 : f32
      %val = vector.extract %v[%j] : f32 from vector<8xf32>
      %scale = arith.select %is_pcm, %ag, %vg : f32
      %x = arith.mulf %val, %scale : f32
      %t = arith.mulf %x, %half : f32
      %l, %r, %a, %b = func.call @cross_basis(%t,%start,%j) : (f32,index,index) -> (index,index,f32,f32)
      %left = memref.load %weights[%l] : memref<4096xf32>
      %right = memref.load %weights[%r] : memref<4096xf32>
      %dl = arith.mulf %left, %a : f32
      %dr = arith.mulf %right, %b : f32
      %d = arith.addf %dl, %dr : f32
      %step = arith.mulf %d, %skip : f32
      %val2 = arith.addf %x, %step : f32
      %res = vector.insert %val2, %vec[%j] : f32 into vector<8xf32>
      scf.yield %res : vector<8xf32>
    }
    return %out : vector<8xf32>
  }

  func.func private @knots(%w: memref<193x8xf32>, %j: index) -> vector<8xf32> {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %size = arith.constant 256 : index
    %top = arith.constant 192 : index
    %i, %l, %r = func.call @basis(%j,%size,%top) : (index,index,index) -> (index,f32,f32)
    %k = arith.addi %i, %u : index
    %a = vector.load %w[%i,%z] : memref<193x8xf32>, vector<8xf32>
    %b = vector.load %w[%k,%z] : memref<193x8xf32>, vector<8xf32>
    %lv = vector.broadcast %l : f32 to vector<8xf32>
    %rv = vector.broadcast %r : f32 to vector<8xf32>
    %left = arith.mulf %a, %lv : vector<8xf32>
    %right = arith.mulf %b, %rv : vector<8xf32>
    %sum = arith.addf %left, %right : vector<8xf32>
    return %sum : vector<8xf32>
  }

  // A trainable spline for each of the five outputs. Each byte is
  // a common location on every curve. Fit in reconstruction units,
  // performing the final code search after rounding model parameters.
  func.func @joint_kan_fit(%data: memref<121100x8xf32>, %enc: memref<121100x8xf32>,
      %n: index, %w0: memref<4096xf32>, %gain: index, %bank: memref<193x5xi16>, %symbols: memref<121100xi8>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %four = arith.constant 4 : index
    %five = arith.constant 5 : index
    %size = arith.constant 256 : index
    %top = arith.constant 192 : index
    %nodes = arith.constant 193 : index
    %steps = arith.constant 28 : index
    %end = arith.addi %steps, %one : index
    %zero = arith.constant 0.0 : f32
    %u = arith.constant 1.0 : f32
    %eps = arith.constant 0.015625 : f32
    %den = arith.constant 128.0 : f32
    %half = arith.constant 0.5 : f32
    %lr = arith.constant 0.9375 : f32
    %lo = arith.constant -32768.0 : f32
    %hi = arith.constant 32767.0 : f32
    %vscale = arith.constant 64.0 : f32
    %blank = arith.constant dense<0.0> : vector<8xf32>
    %huge = arith.constant 1.0e+15 : f32
    %w = memref.alloca() : memref<193x8xf32>
    %dw = memref.alloca() : memref<193x8xf32>
    %m = memref.alloca() : memref<193xf32>
    %tab = memref.alloca() : memref<256x8xf32>
    %state = arith.constant 109 : index
    %sum = scf.for %i = %z to %n step %one iter_args(%s = %u) -> (f32) {
      %x = memref.load %data[%i,%three] : memref<121100x8xf32>
      %y = memref.load %data[%i,%four] : memref<121100x8xf32>
      %p = arith.mulf %x, %x : f32
      %q = arith.mulf %y, %y : f32
      %r = arith.addf %p, %q : f32
      %s1 = arith.addf %s, %r : f32
      scf.yield %s1 : f32
    }
    %ni = arith.index_cast %n : index to i32
    %nf = arith.sitofp %ni : i32 to f32
    %gi = arith.index_cast %gain : index to i32
    %g = arith.sitofp %gi : i32 to f32
    %mse = arith.divf %sum, %nf : f32
    %floor = arith.maximumf %mse, %u : f32
    %rms = math.sqrt %floor : f32
    %mag = arith.mulf %rms, %den : f32
    %ag = arith.divf %g, %mag : f32
    func.call @train_edge(%data,%n,%ag,%w0) : (memref<121100x8xf32>,index,f32,memref<4096xf32>) -> ()
    scf.for %i = %z to %n step %one {
      %x = vector.load %data[%i,%z] : memref<121100x8xf32>, vector<8xf32>
      %f = func.call @features(%x,%w0,%ag) : (vector<8xf32>,memref<4096xf32>,f32) -> vector<8xf32>
      vector.store %f, %enc[%i,%z] : memref<121100x8xf32>,vector<8xf32>
    }
    scf.for %i = %z to %nodes step %one {
      %a = arith.muli %i, %state : index
      %b = arith.remui %a, %nodes : index
      %p = arith.muli %b, %n : index
      %k = arith.divui %p, %nodes : index
      %x = vector.load %data[%k,%z] : memref<121100x8xf32>, vector<8xf32>
      vector.store %x, %w[%i,%z] : memref<193x8xf32>,vector<8xf32>
    }
    scf.for %step = %z to %end step %one {
      %last = arith.cmpi eq, %step, %steps : index
      scf.for %i = %z to %nodes step %one {
        vector.store %blank, %dw[%i,%z] : memref<193x8xf32>,vector<8xf32>
        memref.store %eps, %m[%i] : memref<193xf32>
        scf.if %last {
          scf.for %c = %z to %five step %one {
            %rgb = arith.cmpi ult, %c, %three : index
            %scale = arith.select %rgb, %vscale, %u : f32
            %v = memref.load %w[%i,%c] : memref<193x8xf32>
            %f = arith.mulf %v, %scale : f32
            %low = arith.maximumf %lo, %f : f32
            %clip = arith.minimumf %hi, %low : f32
            %round = math.roundeven %clip : f32
            %q = arith.fptosi %round : f32 to i16
            memref.store %q, %bank[%i,%c] : memref<193x5xi16>
            %back = arith.divf %round, %scale : f32
            memref.store %back, %w[%i,%c] : memref<193x8xf32>
          }
        }
      }
      scf.for %j = %z to %size step %one {
        %x = func.call @knots(%w,%j) : (memref<193x8xf32>,index) -> vector<8xf32>
        %f = func.call @features(%x,%w0,%ag) : (vector<8xf32>,memref<4096xf32>,f32) -> vector<8xf32>
        vector.store %f, %tab[%j,%z] : memref<256x8xf32>,vector<8xf32>
      }
      scf.for %i = %z to %n step %one {
        %gt = vector.load %enc[%i,%z] : memref<121100x8xf32>,vector<8xf32>
        %best, %loss = scf.for %j = %z to %size step %one iter_args(%id = %z, %min = %huge) -> (index,f32) {
          %x = vector.load %tab[%j,%z] : memref<256x8xf32>,vector<8xf32>
          %d = arith.subf %x, %gt : vector<8xf32>
          %sq = arith.mulf %d, %d : vector<8xf32>
          %cost = vector.reduction <add>, %sq : vector<8xf32> into f32
          %win = arith.cmpf olt, %cost, %min : f32
          %next = arith.select %win, %j, %id : index
          %val = arith.select %win, %cost, %min : f32
          scf.yield %next, %val : index,f32
        }
        %code = arith.index_cast %best : index to i8
        memref.store %code, %symbols[%i] : memref<121100xi8>
        %x = func.call @knots(%w,%best) : (memref<193x8xf32>,index) -> vector<8xf32>
        %target = vector.load %data[%i,%z] : memref<121100x8xf32>,vector<8xf32>
        %err = arith.subf %target, %x : vector<8xf32>
        %idx, %l, %r = func.call @basis(%best,%size,%top) : (index,index,index) -> (index,f32,f32)
        %next = arith.addi %idx, %one : index
        %left = vector.broadcast %l : f32 to vector<8xf32>
        %right = vector.broadcast %r : f32 to vector<8xf32>
        %dl = arith.mulf %err, %left : vector<8xf32>
        %dr = arith.mulf %err, %right : vector<8xf32>
        %a0 = vector.load %dw[%idx,%z] : memref<193x8xf32>,vector<8xf32>
        %a1 = vector.load %dw[%next,%z] : memref<193x8xf32>,vector<8xf32>
        %b0 = arith.addf %a0, %dl : vector<8xf32>
        %b1 = arith.addf %a1, %dr : vector<8xf32>
        vector.store %b0, %dw[%idx,%z] : memref<193x8xf32>,vector<8xf32>
        vector.store %b1, %dw[%next,%z] : memref<193x8xf32>,vector<8xf32>
        %m0 = memref.load %m[%idx] : memref<193xf32>
        %m1 = memref.load %m[%next] : memref<193xf32>
        %n0 = arith.addf %m0, %l : f32
        %n1 = arith.addf %m1, %r : f32
        memref.store %n0, %m[%idx] : memref<193xf32>
        memref.store %n1, %m[%next] : memref<193xf32>
      }
      scf.for %i = %z to %nodes step %one {
        %d = vector.load %dw[%i,%z] : memref<193x8xf32>,vector<8xf32>
        %x = vector.load %w[%i,%z] : memref<193x8xf32>,vector<8xf32>
        %mass = memref.load %m[%i] : memref<193xf32>
        %rate = arith.divf %lr, %mass : f32
        %vec = vector.broadcast %rate : f32 to vector<8xf32>
        %g0 = arith.mulf %vec, %d : vector<8xf32>
        %v = arith.addf %x, %g0 : vector<8xf32>
        vector.store %v, %w[%i,%z] : memref<193x8xf32>,vector<8xf32>
      }
    }
    return
  }
  func.func @joint_unpack(%data: memref<121100x8xf32>, %n: index, %bank: memref<193x5xi16>, %symbols: memref<121100xi8>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %five = arith.constant 5 : index
    %nodes = arith.constant 193 : index
    %u = arith.constant 1.0 : f32
    %scale = arith.constant 64.0 : f32
    %zero = arith.constant dense<0.0> : vector<8xf32>
    %w = memref.alloca() : memref<193x8xf32>
    scf.for %i = %z to %nodes step %one {
      vector.store %zero, %w[%i,%z] : memref<193x8xf32>,vector<8xf32>
      scf.for %c = %z to %five step %one {
        %q = memref.load %bank[%i,%c] : memref<193x5xi16>
        %f = arith.sitofp %q : i16 to f32
        %rgb = arith.cmpi ult, %c, %three : index
        %s = arith.select %rgb, %scale, %u : f32
        %v = arith.divf %f, %s : f32
        memref.store %v, %w[%i,%c] : memref<193x8xf32>
      }
    }
    scf.for %i = %z to %n step %one {
      %byte = memref.load %symbols[%i] : memref<121100xi8>
      %j = arith.index_castui %byte : i8 to index
      %v = func.call @knots(%w,%j) : (memref<193x8xf32>,index) -> vector<8xf32>
      vector.store %v, %data[%i,%z] : memref<121100x8xf32>,vector<8xf32>
    }
    return
  }
  func.func private @step(%r: f32, %s: f32) -> f32 {
    %lo = arith.constant 0.0 : f32
    %hi = arith.constant 1.0 : f32
    %half = arith.constant 0.5 : f32
    %d = arith.subf %r, %half : f32
    %w = arith.mulf %s, %d : f32
    %b = arith.addf %w, %half : f32
    %l = arith.maximumf %lo, %b : f32
    %x = arith.minimumf %hi, %l : f32
    return %x : f32
  }

  func.func private @lerp4(%a: vector<4xf32>, %b: vector<4xf32>, %r: f32) -> vector<4xf32> {
    %f = vector.broadcast %r : f32 to vector<4xf32>
    %d = arith.subf %b, %a : vector<4xf32>
    %p = arith.mulf %d, %f : vector<4xf32>
    %v = arith.addf %a, %p : vector<4xf32>
    return %v : vector<4xf32>
  }
  func.func private @query(%row: memref<449xvector<4xf32>>, %indices: memref<3840xindex>, %frac: memref<3840xf32>, %x: index) -> vector<4xf32> {
    %one = arith.constant 1 : index
    %i = memref.load %indices[%x] : memref<3840xindex>
    %j = arith.addi %i, %one : index
    %r = memref.load %frac[%x] : memref<3840xf32>
    %a = memref.load %row[%i] : memref<449xvector<4xf32>>
    %b = memref.load %row[%j] : memref<449xvector<4xf32>>
    %v = func.call @lerp4(%a,%b,%r) : (vector<4xf32>,vector<4xf32>,f32) -> vector<4xf32>
    return %v : vector<4xf32>
  }
  func.func @joint_picture(%data: memref<121100x8xf32>, %rgb: memref<24883200xi8>,
      %w: index, %h: index, %n: index, %frame: index, %ax: index, %ay: index,
      %bx: index, %by: index, %bt: index, %trajectory: memref<303x3xi16>, %s: f32, %boost: f32) {
    %warp = func.call @motion(%trajectory,%frame) : (memref<303x3xi16>,index) -> vector<4xf32>
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %zero = arith.constant dense<0.0> : vector<4xf32>
    %max = arith.constant dense<255.0> : vector<4xf32>
    %level = arith.constant dense<128.5> : vector<4xf32>
    %size = arith.muli %w, %h : index
    %a = arith.muli %ax, %ay : index
    %b = arith.muli %bx, %by : index
    %tx = arith.subi %ax, %u : index
    %ty = arith.subi %ay, %u : index
    %mx = arith.subi %bx, %u : index
    %my = arith.subi %by, %u : index
    %mt = arith.subi %bt, %u : index
    %ia = memref.alloca() : memref<3840xindex>
    %ib = memref.alloca() : memref<3840xindex>
    %fa = memref.alloca() : memref<3840xf32>
    %fb = memref.alloca() : memref<3840xf32>
    %ra = memref.alloca() : memref<449xvector<4xf32>>
    %rb = memref.alloca() : memref<449xvector<4xf32>>
    %temporal = memref.alloca() : memref<7232xvector<4xf32>>
    %k, %l, %r = func.call @basis(%frame,%n,%mt) : (index,index,index) -> (index,f32,f32)
    %to = arith.muli %k, %b : index
    %start = arith.addi %to, %a : index
    scf.for %i = %z to %b step %u {
      %j = arith.addi %start, %i : index
      %p = arith.addi %j, %b : index
      %v0 = vector.load %data[%j,%z] : memref<121100x8xf32>,vector<4xf32>
      %v1 = vector.load %data[%p,%z] : memref<121100x8xf32>,vector<4xf32>
      %v = func.call @lerp4(%v0,%v1,%r) : (vector<4xf32>,vector<4xf32>,f32) -> vector<4xf32>
      memref.store %v, %temporal[%i] : memref<7232xvector<4xf32>>
    }
    scf.for %x = %z to %w step %u {
      %i, %la, %linearxa, %gtx = func.call @coord(%x,%w,%tx,%z,%warp) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
      %xa = func.call @step(%linearxa,%s) : (f32,f32) -> f32
      %j, %lb, %linearxb, %gmx = func.call @coord(%x,%w,%mx,%z,%warp) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
      %xb = func.call @step(%linearxb,%s) : (f32,f32) -> f32
      memref.store %i, %ia[%x] : memref<3840xindex>
      memref.store %j, %ib[%x] : memref<3840xindex>
      memref.store %xa, %fa[%x] : memref<3840xf32>
      memref.store %xb, %fb[%x] : memref<3840xf32>
    }
    scf.for %y = %z to %h step %u {
      %off = arith.muli %y, %w : index
      %i, %la, %linearya, %gty = func.call @coord(%y,%h,%ty,%u,%warp) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
      %ya = func.call @step(%linearya,%s) : (f32,f32) -> f32
      %j, %lb, %linearyb, %gmy = func.call @coord(%y,%h,%my,%u,%warp) : (index,index,index,index,vector<4xf32>) -> (index,f32,f32,f32)
      %yb = func.call @step(%linearyb,%s) : (f32,f32) -> f32
      %o = arith.muli %i, %ax : index
      %p = arith.muli %j, %bx : index
      scf.for %x = %z to %ax step %u {
        %t = arith.addi %o, %x : index
        %b0 = arith.addi %t, %ax : index
        %v0 = vector.load %data[%t,%z] : memref<121100x8xf32>,vector<4xf32>
        %v1 = vector.load %data[%b0,%z] : memref<121100x8xf32>,vector<4xf32>
        %v = func.call @lerp4(%v0,%v1,%ya) : (vector<4xf32>,vector<4xf32>,f32) -> vector<4xf32>
        memref.store %v, %ra[%x] : memref<449xvector<4xf32>>
      }
      scf.for %x = %z to %bx step %u {
        %t = arith.addi %p, %x : index
        %b0 = arith.addi %t, %bx : index
        %v0 = memref.load %temporal[%t] : memref<7232xvector<4xf32>>
        %v1 = memref.load %temporal[%b0] : memref<7232xvector<4xf32>>
        %v = func.call @lerp4(%v0,%v1,%yb) : (vector<4xf32>,vector<4xf32>,f32) -> vector<4xf32>
        memref.store %v, %rb[%x] : memref<449xvector<4xf32>>
      }
      scf.for %x = %z to %w step %u {
        %v = func.call @query(%ra,%ia,%fa,%x) : (memref<449xvector<4xf32>>,memref<3840xindex>,memref<3840xf32>,index) -> vector<4xf32>
        %d = func.call @query(%rb,%ib,%fb,%x) : (memref<449xvector<4xf32>>,memref<3840xindex>,memref<3840xf32>,index) -> vector<4xf32>
        %sum0 = arith.addf %v, %d : vector<4xf32>
        %kappa = vector.broadcast %boost : f32 to vector<4xf32>
        %sum = arith.mulf %sum0, %kappa : vector<4xf32>
        %x0 = arith.addf %sum, %level : vector<4xf32>
        %low = arith.maximumf %zero, %x0 : vector<4xf32>
        %cap = arith.minimumf %max, %low : vector<4xf32>
        %out = arith.fptoui %cap : vector<4xf32> to vector<4xi8>
        %g = vector.extract %out[0] : i8 from vector<4xi8>
        %blue = vector.extract %out[1] : i8 from vector<4xi8>
        %red = vector.extract %out[2] : i8 from vector<4xi8>
        %idx = arith.addi %off, %x : index
        %idx1 = arith.addi %idx, %size : index
        %idx2 = arith.addi %idx1, %size : index
        memref.store %g, %rgb[%idx] : memref<24883200xi8>
        memref.store %blue, %rgb[%idx1] : memref<24883200xi8>
        memref.store %red, %rgb[%idx2] : memref<24883200xi8>
      }
    }
    return
  }
  // Backpropagate native sample error through the two neighboring
  // locations on the same chronological joint latent sequence. The
  // first pass accumulates dL/d(symbol response) and its support mass.
  func.func @joint_wave_fit(%pcm: memref<960000xi16>, %n: index, %ch: index,
       %work: memref<121100xvector<4xf32>>, %a: index, %count: index,
       %banks: memref<386x5xi16>, %symbols: memref<121100xi8>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %three = arith.constant 3 : index
    %nodes = arith.constant 193 : index
    %all = arith.constant 386 : index
    %top = arith.constant 192 : index
    %size = arith.constant 256 : index
    %last = arith.subi %count, %u : index
    %passes = arith.constant 15 : index
    %zero = arith.constant dense<0.0> : vector<4xf32>
    %eps = arith.constant 0.03125 : f32
    %rate = arith.constant 1.0 : f32
    %lo = arith.constant -32768.0 : f32
    %hi = arith.constant 32767.0 : f32
    %inf = arith.constant 1.0e+30 : f64
    %model = memref.alloca() : memref<386xf32>
    %grad = memref.alloca() : memref<386xvector<4xf32>>
    scf.for %c = %z to %ch step %u {
      %col = arith.addi %c, %three : index
      scf.for %k = %z to %all step %u {
        %v = memref.load %banks[%k,%col] : memref<386x5xi16>
        %x = arith.sitofp %v : i16 to f32
        memref.store %x, %model[%k] : memref<386xf32>
      }
      %opt = scf.for %iter = %z to %passes step %u iter_args(%best = %inf) -> (f64) {
        scf.for %k = %z to %all step %u {
          memref.store %zero, %grad[%k] : memref<386xvector<4xf32>>
        }
        scf.for %i = %z to %count step %u {
          %id = func.call @order(%i,%a,%count) : (index,index,index) -> index
          %q = memref.load %symbols[%id] : memref<121100xi8>
          %j = arith.index_castui %q : i8 to index
          %t, %l, %r = func.call @basis(%j,%size,%top) : (index,index,index) -> (index,f32,f32)
          %is0 = arith.cmpi ult, %id, %a : index
          %start = arith.select %is0, %z, %nodes : index
          %k = arith.addi %start, %t : index
          %p = arith.addi %k, %u : index
          %v = memref.load %model[%k] : memref<386xf32>
          %w = memref.load %model[%p] : memref<386xf32>
          %left = arith.mulf %v, %l : f32
          %right = arith.mulf %w, %r : f32
          %x = arith.addf %left, %right : f32
          %row = vector.insert %x, %zero[2] : f32 into vector<4xf32>
          memref.store %row, %work[%i] : memref<121100xvector<4xf32>>
        }
        %nothing = arith.constant 0.0 : f64
        %sse = scf.for %i = %z to %n step %u iter_args(%sum = %nothing) -> (f64) {
          %idx = arith.muli %ch, %i : index
          %offset = arith.addi %idx, %c : index
          %q = memref.load %pcm[%offset] : memref<960000xi16>
          %target = arith.sitofp %q : i16 to f32
          %k, %l, %r = func.call @basis(%i,%n,%last) : (index,index,index) -> (index,f32,f32)
          %p = arith.addi %k, %u : index
          %v = memref.load %work[%k] : memref<121100xvector<4xf32>>
          %w = memref.load %work[%p] : memref<121100xvector<4xf32>>
          %x = vector.extract %v[2] : f32 from vector<4xf32>
          %y = vector.extract %w[2] : f32 from vector<4xf32>
          %left = arith.mulf %x, %l : f32
          %right = arith.mulf %y, %r : f32
          %pred = arith.addf %left, %right : f32
          %rounded = math.roundeven %pred : f32
          %err = arith.subf %target, %rounded : f32
          %d = arith.extf %err : f32 to f64
          %sq = arith.mulf %d, %d : f64
          %next = arith.addf %sum, %sq : f64
          %e = vector.insert %err, %zero[0] : f32 into vector<4xf32>
          %g = vector.insert %rate, %e[1] : f32 into vector<4xf32>
          func.call @scatter(%work,%k,%g,%l) : (memref<121100xvector<4xf32>>,index,vector<4xf32>,f32) -> ()
          func.call @scatter(%work,%p,%g,%r) : (memref<121100xvector<4xf32>>,index,vector<4xf32>,f32) -> ()
          scf.yield %next : f64
        }
        // Pull the residual back through the active edge of each byte.
        scf.for %i = %z to %count step %u {
          %id = func.call @order(%i,%a,%count) : (index,index,index) -> index
          %q = memref.load %symbols[%id] : memref<121100xi8>
          %j = arith.index_castui %q : i8 to index
          %t, %l, %r = func.call @basis(%j,%size,%top) : (index,index,index) -> (index,f32,f32)
          %is0 = arith.cmpi ult, %id, %a : index
          %start = arith.select %is0, %z, %nodes : index
          %k = arith.addi %start, %t : index
          %p = arith.addi %k, %u : index
          %sample = memref.load %work[%i] : memref<121100xvector<4xf32>>
          %a0 = memref.load %grad[%k] : memref<386xvector<4xf32>>
          %b0 = memref.load %grad[%p] : memref<386xvector<4xf32>>
          %lv = vector.broadcast %l : f32 to vector<4xf32>
          %rv = vector.broadcast %r : f32 to vector<4xf32>
          %dl = arith.mulf %lv, %sample : vector<4xf32>
          %dr = arith.mulf %rv, %sample : vector<4xf32>
          %a1 = arith.addf %a0, %dl : vector<4xf32>
          %b1 = arith.addf %b0, %dr : vector<4xf32>
          memref.store %a1, %grad[%k] : memref<386xvector<4xf32>>
          memref.store %b1, %grad[%p] : memref<386xvector<4xf32>>
        }
        %win = arith.cmpf olt, %sse, %best : f64
        scf.for %k = %z to %all step %u {
          %v = memref.load %model[%k] : memref<386xf32>
          scf.if %win {
            %i = arith.fptosi %v : f32 to i16
            memref.store %i, %banks[%k,%col] : memref<386x5xi16>
          }
          %g = memref.load %grad[%k] : memref<386xvector<4xf32>>
          %err = vector.extract %g[0] : f32 from vector<4xf32>
          %m = vector.extract %g[1] : f32 from vector<4xf32>
          %mass = arith.addf %m, %eps : f32
          %delta = arith.divf %err, %mass : f32
          %step = arith.addf %v, %delta : f32
          %low = arith.maximumf %step, %lo : f32
          %cap = arith.minimumf %low, %hi : f32
          %new = math.roundeven %cap : f32
          memref.store %new, %model[%k] : memref<386xf32>
        }
        %min = arith.select %win, %sse, %best : f64
        scf.yield %min : f64
      }
    }
    return
  }

  // Evaluate the actual quantized synthesis network on the full native
  // RGB reference. Each SIMD lane spans the same continuous field.
  func.func private @native_loss(%data: memref<121100x8xf32>, %rgb: memref<24883200xi8>,
      %ref: memref<24883200xi8>, %w: index, %h: index, %n: index, %frame: index,
      %path: memref<303x3xi16>, %s: f32, %boost: f32, %ax: index, %ay: index, %bx: index, %by: index, %bt: index) -> i64 attributes {no_inline, passthrough = ["noinline"]} {
    func.call @joint_picture(%data,%rgb,%w,%h,%n,%frame,%ax,%ay,%bx,%by,%bt,%path,%s,%boost) : (memref<121100x8xf32>,memref<24883200xi8>,index,index,index,index,index,index,index,index,index,memref<303x3xi16>,f32,f32) -> ()
    %z = arith.constant 0 : index
    %lanes = arith.constant 16 : index
    %three = arith.constant 3 : index
    %zero = arith.constant 0 : i64
    %area = arith.muli %w,%h : index
    %size = arith.muli %area,%three : index
    %cost = scf.for %i = %z to %size step %lanes iter_args(%sum = %zero) -> i64 {
      %a = vector.load %rgb[%i] : memref<24883200xi8>,vector<16xi8>
      %b = vector.load %ref[%i] : memref<24883200xi8>,vector<16xi8>
      %x = arith.extui %a : vector<16xi8> to vector<16xi16>
      %y = arith.extui %b : vector<16xi8> to vector<16xi16>
      %diff = arith.subi %x,%y : vector<16xi16>
      %sq = arith.muli %diff,%diff : vector<16xi16>
      %wide = arith.extui %sq : vector<16xi16> to vector<16xi32>
      %err = vector.reduction <add>, %wide : vector<16xi32> into i32
      %cost1 = arith.extui %err : i32 to i64
      %next = arith.addi %sum,%cost1 : i64
      scf.yield %next : i64
    }
    return %cost : i64
  }

  // Fit a bounded proposal to three exact full frame losses.
  func.func private @propose(%a: i64, %b: i64, %init: i64, %v: i32,
      %lo: i32, %hi: i32, %step: f64) -> i16 {
    %unit = arith.constant 1.0 : f64
    %half = arith.constant 0.5 : f64
    %neg = arith.negf %step : f64
    %d = arith.subi %a,%b : i64
    %e0 = arith.subi %a,%init : i64
    %e1 = arith.subi %b,%init : i64
    %e = arith.addi %e0,%e1 : i64
    %grad = arith.sitofp %d : i64 to f64
    %diag = arith.sitofp %e : i64 to f64
    %mass = arith.maximumf %diag,%unit : f64
    %slope = arith.divf %grad,%mass : f64
    %delta = arith.mulf %slope,%half : f64
    %dv = arith.mulf %step,%delta : f64
    %low = arith.maximumf %neg,%dv : f64
    %clip = arith.minimumf %low,%step : f64
    %dx = math.roundeven %clip : f64
    %change = arith.fptosi %dx : f64 to i32
    %updated = arith.addi %v,%change : i32
    %clamped = arith.maxsi %lo,%updated : i32
    %value = arith.minsi %hi,%clamped : i32
    %param = arith.trunci %value : i32 to i16
    return %param : i16
  }

  // Symmetric coordinate derivatives and a diagonal curvature step.
  // Keep an exact integer objective. No update may increase RGB error.
  func.func @joint_refit(%data: memref<121100x8xf32>, %rgb: memref<24883200xi8>,
      %ref: memref<24883200xi8>, %w: index, %h: index, %n: index, %frame: index,
      %path: memref<303x3xi16>, %s: f32, %boost: f32, %radius: index, %ax: index, %ay: index, %bx: index, %by: index, %bt: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %min = arith.constant -32768 : i32
    %max = arith.constant 32767 : i32
    %r = arith.index_cast %radius : index to i32
    %step = arith.sitofp %r : i32 to f64
    %original = vector.load %path[%frame,%z] : memref<303x3xi16>,vector<3xi16>
    %init = func.call @native_loss(%data,%rgb,%ref,%w,%h,%n,%frame,%path,%s,%boost,%ax,%ay,%bx,%by,%bt) : (memref<121100x8xf32>,memref<24883200xi8>,memref<24883200xi8>,index,index,index,index,memref<303x3xi16>,f32,f32,index,index,index,index,index) -> i64
    %out, %best, %lowest = scf.for %j = %z to %three step %one iter_args(%pose = %original,%win = %original,%base = %init) -> (vector<3xi16>,vector<3xi16>,i64) {
      %q = vector.extract %original[%j] : i16 from vector<3xi16>
      %v = arith.extsi %q : i16 to i32
      %l0 = arith.subi %v,%r : i32
      %h0 = arith.addi %v,%r : i32
      %lo = arith.maxsi %l0,%min : i32
      %hi = arith.minsi %h0,%max : i32
      %l = arith.trunci %lo : i32 to i16
      %u = arith.trunci %hi : i32 to i16
      memref.store %l,%path[%frame,%j] : memref<303x3xi16>
      %a = func.call @native_loss(%data,%rgb,%ref,%w,%h,%n,%frame,%path,%s,%boost,%ax,%ay,%bx,%by,%bt) : (memref<121100x8xf32>,memref<24883200xi8>,memref<24883200xi8>,index,index,index,index,memref<303x3xi16>,f32,f32,index,index,index,index,index) -> i64
      memref.store %u,%path[%frame,%j] : memref<303x3xi16>
      %b = func.call @native_loss(%data,%rgb,%ref,%w,%h,%n,%frame,%path,%s,%boost,%ax,%ay,%bx,%by,%bt) : (memref<121100x8xf32>,memref<24883200xi8>,memref<24883200xi8>,index,index,index,index,memref<303x3xi16>,f32,f32,index,index,index,index,index) -> i64
      memref.store %q,%path[%frame,%j] : memref<303x3xi16>
      %param = func.call @propose(%a,%b,%init,%v,%lo,%hi,%step) : (i64,i64,i64,i32,i32,i32,f64) -> i16
      %next = vector.insert %param,%pose[%j] : i16 into vector<3xi16>
      %left = arith.cmpi ult, %a,%b : i64
      %sample = arith.select %left,%l,%u : i16
      %trial = vector.insert %sample,%original[%j] : i16 into vector<3xi16>
      %err = arith.minui %a,%b : i64
      %better = arith.cmpi ult,%err,%base : i64
      %p = arith.select %better,%trial,%win : vector<3xi16>
      %cost = arith.minui %err,%base : i64
      scf.yield %next,%p,%cost : vector<3xi16>,vector<3xi16>,i64
    }
    vector.store %out,%path[%frame,%z] : memref<303x3xi16>,vector<3xi16>
    %loss = func.call @native_loss(%data,%rgb,%ref,%w,%h,%n,%frame,%path,%s,%boost,%ax,%ay,%bx,%by,%bt) : (memref<121100x8xf32>,memref<24883200xi8>,memref<24883200xi8>,index,index,index,index,memref<303x3xi16>,f32,f32,index,index,index,index,index) -> i64
    %better = arith.cmpi ult,%loss,%lowest : i64
    %choice = arith.select %better,%out,%best : vector<3xi16>
    vector.store %choice,%path[%frame,%z] : memref<303x3xi16>,vector<3xi16>
    return
  }

  // Recompute the loss around each accepted coordinate before moving
  // to the next. Carry the exact error across successively finer sweeps.
  func.func @joint_descent(%data: memref<121100x8xf32>, %rgb: memref<24883200xi8>,
      %ref: memref<24883200xi8>, %w: index, %h: index, %n: index, %frame: index,
      %path: memref<303x3xi16>, %s: f32, %boost: f32, %radius: index, %ax: index, %ay: index, %bx: index, %by: index, %bt: index, %rounds: index) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %min = arith.constant -32768 : i32
    %max = arith.constant 32767 : i32
    %initial = func.call @native_loss(%data,%rgb,%ref,%w,%h,%n,%frame,%path,%s,%boost,%ax,%ay,%bx,%by,%bt) : (memref<121100x8xf32>,memref<24883200xi8>,memref<24883200xi8>,index,index,index,index,memref<303x3xi16>,f32,f32,index,index,index,index,index) -> i64
    %last, %cost = scf.for %pass = %z to %rounds step %one iter_args(%rad = %radius, %start = %initial) -> (index, i64) {
      %r = arith.index_cast %rad : index to i32
      %step = arith.sitofp %r : i32 to f64
      %end = scf.for %j = %z to %three step %one iter_args(%init = %start) -> i64 {
        %q = memref.load %path[%frame,%j] : memref<303x3xi16>
        %v = arith.extsi %q : i16 to i32
        %l0 = arith.subi %v,%r : i32
        %h0 = arith.addi %v,%r : i32
        %lo = arith.maxsi %l0,%min : i32
        %hi = arith.minsi %h0,%max : i32
        %l = arith.trunci %lo : i32 to i16
        %u = arith.trunci %hi : i32 to i16
        memref.store %l,%path[%frame,%j] : memref<303x3xi16>
        %a = func.call @native_loss(%data,%rgb,%ref,%w,%h,%n,%frame,%path,%s,%boost,%ax,%ay,%bx,%by,%bt) : (memref<121100x8xf32>,memref<24883200xi8>,memref<24883200xi8>,index,index,index,index,memref<303x3xi16>,f32,f32,index,index,index,index,index) -> i64
        memref.store %u,%path[%frame,%j] : memref<303x3xi16>
        %b = func.call @native_loss(%data,%rgb,%ref,%w,%h,%n,%frame,%path,%s,%boost,%ax,%ay,%bx,%by,%bt) : (memref<121100x8xf32>,memref<24883200xi8>,memref<24883200xi8>,index,index,index,index,memref<303x3xi16>,f32,f32,index,index,index,index,index) -> i64
        %param = func.call @propose(%a,%b,%init,%v,%lo,%hi,%step) : (i64,i64,i64,i32,i32,i32,f64) -> i16
        memref.store %param,%path[%frame,%j] : memref<303x3xi16>
        %fit = func.call @native_loss(%data,%rgb,%ref,%w,%h,%n,%frame,%path,%s,%boost,%ax,%ay,%bx,%by,%bt) : (memref<121100x8xf32>,memref<24883200xi8>,memref<24883200xi8>,index,index,index,index,memref<303x3xi16>,f32,f32,index,index,index,index,index) -> i64
        %left = arith.cmpi ult,%a,%b : i64
        %sample = arith.select %left,%l,%u : i16
        %edge = arith.minui %a,%b : i64
        %inside = arith.cmpi ule,%fit,%edge : i64
        %candidate = arith.select %inside,%param,%sample : i16
        %best = arith.minui %edge,%fit : i64
        %gain = arith.cmpi ult,%best,%init : i64
        %chosen = arith.select %gain,%candidate,%q : i16
        memref.store %chosen,%path[%frame,%j] : memref<303x3xi16>
        %next = arith.minui %best,%init : i64
        scf.yield %next : i64
      }
      %smaller = arith.shrui %rad,%one : index
      %nextRad = arith.maxui %one,%smaller : index
      scf.yield %nextRad,%end : index,i64
    }
    return
  }
}
