// Learn a continuous transverse coordinate from high confidence residuals
// of the joint field. Each native observation contributes to attention.
module {
  func.func @u100_moments(%ref: memref<24883200xi8>,%pred: memref<24883200xi8>,
                          %w: index,%h: index,%out: memref<3840xvector<4xf32>>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %a = arith.muli %w,%h : index
    %blank = arith.constant dense<0.0> : vector<4xf32>
    %base = arith.constant 0.0 : f32
    %three = arith.constant 3 : index
    %unit = arith.constant 0.000005086263 : f32
    %min = arith.constant 0.042 : f32
    scf.for %x = %z to %w step %u {
      memref.store %blank,%out[%x] : memref<3840xvector<4xf32>>
    }
    scf.for %y = %z to %h step %u {
      %yi = arith.index_cast %y : index to i32
      %yf = arith.sitofp %yi : i32 to f32
      %start = arith.muli %y,%w : index
      scf.for %x = %z to %w step %u {
        %i = arith.addi %start,%x : index
        %ss = scf.for %c = %z to %three step %u iter_args(%sum = %base) -> f32 {
          %off = arith.muli %c,%a : index
          %k = arith.addi %i,%off : index
          %raw = memref.load %ref[%k] : memref<24883200xi8>
          %val = memref.load %pred[%k] : memref<24883200xi8>
          %j = arith.uitofp %raw : i8 to f32
          %p = arith.uitofp %val : i8 to f32
          %d = arith.subf %j,%p : f32
          %e = arith.mulf %d,%d : f32
          %next = arith.addf %sum,%e : f32
          scf.yield %next : f32
        }
        %x2 = arith.mulf %ss,%unit : f32
        %sq = arith.mulf %x2,%x2 : f32
        %score = arith.mulf %sq,%sq : f32
        %hit = arith.cmpf ogt,%x2,%min : f32
        %f = arith.constant 1.0 : f32
        %mask = arith.select %hit,%f,%base : f32
        %mass = arith.mulf %mask,%score : f32
        %pos = arith.mulf %yf,%mass : f32
        %xx = arith.mulf %pos,%yf : f32
        %m0 = vector.insert %mass,%blank[0] : f32 into vector<4xf32>
        %m1 = vector.insert %pos,%m0[1] : f32 into vector<4xf32>
        %m2 = vector.insert %xx,%m1[2] : f32 into vector<4xf32>
        %obs = vector.insert %mask,%m2[3] : f32 into vector<4xf32>
        %old = memref.load %out[%x] : memref<3840xvector<4xf32>>
        %new = arith.addf %old,%obs : vector<4xf32>
        memref.store %new,%out[%x] : memref<3840xvector<4xf32>>
      }
    }
    return
  }

  // Fit two linear edge functions and a nonlinear min or max unit.
  // The intersection is a movable knot. The training split only seeds
  // the slopes. Both responses are evaluated over the complete axis.
  func.func private @line(%obs: memref<3840xvector<4xf32>>,%begin: index,%end: index) -> (f32,f32) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %steps = arith.constant 6 : index
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %eps = arith.constant 0.0000001 : f32
    %blank = arith.constant dense<0.0> : vector<4xf32>
    %initial = arith.constant 65536.0 : f32
    %decay = arith.constant 0.125 : f32
    %floor = arith.constant 2.25 : f32
    %a,%b,%unused = scf.for %k = %z to %steps step %u iter_args(%s = %zero,%t = %zero,%scale = %initial) -> (f32,f32,f32) {
      %first = arith.cmpi eq,%k,%z : index
      %tot,%cross = scf.for %i = %begin to %end step %u iter_args(%v = %blank,%m = %zero) -> (vector<4xf32>,f32) {
        %r = memref.load %obs[%i] : memref<3840xvector<4xf32>>
        %x = vector.extract %r[0] : f32 from vector<4xf32>
        %y = vector.extract %r[1] : f32 from vector<4xf32>
        %w = vector.extract %r[2] : f32 from vector<4xf32>
        %p = arith.mulf %s,%x : f32
        %q = arith.addf %p,%t : f32
        %err = arith.subf %y,%q : f32
        %ee = arith.mulf %err,%err : f32
        %den = arith.addf %scale,%ee : f32
        %conf = arith.divf %scale,%den : f32
        %factor = arith.select %first,%one,%conf : f32
        %g = arith.mulf %w,%factor : f32
        %dx = arith.mulf %x,%g : f32
        %xx = arith.mulf %x,%dx : f32
        %e = arith.mulf %g,%err : f32
        %xe = arith.mulf %dx,%err : f32
        %v0 = vector.insert %g,%blank[0] : f32 into vector<4xf32>
        %v1 = vector.insert %dx,%v0[1] : f32 into vector<4xf32>
        %v2 = vector.insert %xx,%v1[2] : f32 into vector<4xf32>
        %v3 = vector.insert %e,%v2[3] : f32 into vector<4xf32>
        %next = arith.addf %v,%v3 : vector<4xf32>
        %nextm = arith.addf %m,%xe : f32
        scf.yield %next,%nextm : vector<4xf32>,f32
      }
      // Center the input for a diagonal gradient step on slope and bias.
      %n = vector.extract %tot[0] : f32 from vector<4xf32>
      %x = vector.extract %tot[1] : f32 from vector<4xf32>
      %xx = vector.extract %tot[2] : f32 from vector<4xf32>
      %e = vector.extract %tot[3] : f32 from vector<4xf32>
      %safe = arith.maximumf %n,%one : f32
      %mean = arith.divf %x,%safe : f32
      %sq = arith.mulf %mean,%x : f32
      %delta = arith.subf %xx,%sq : f32
      %var = arith.maximumf %delta,%eps : f32
      %offset = arith.mulf %mean,%e : f32
      %grad = arith.subf %cross,%offset : f32
      %step = arith.divf %grad,%var : f32
      %min = arith.constant 0.01 : f32
      %good = arith.cmpf ogt,%var,%min : f32
      %ds = arith.select %good,%step,%zero : f32
      %norm = arith.divf %e,%safe : f32
      %bias = arith.mulf %mean,%ds : f32
      %dt = arith.subf %norm,%bias : f32
      %ss = arith.addf %s,%ds : f32
      %tt = arith.addf %t,%dt : f32
      %shrink = arith.mulf %scale,%decay : f32
      %sc = arith.maximumf %shrink,%floor : f32
      scf.yield %ss,%tt,%sc : f32,f32,f32
    }
    return %a,%b : f32,f32
  }

  func.func private @predict(%a: f32,%b: f32,%c: f32,%d: f32,%x: f32,%lower: i1) -> f32 {
    %ax = arith.mulf %a,%x : f32
    %cx = arith.mulf %c,%x : f32
    %y = arith.addf %ax,%b : f32
    %z = arith.addf %cx,%d : f32
    %min = arith.minimumf %y,%z : f32
    %max = arith.maximumf %y,%z : f32
    %v = arith.select %lower,%min,%max : f32
    return %v : f32
  }

  func.func private @q3(%v: f32) -> i16 {
    %s = arith.constant 8.0 : f32
    %lo = arith.constant -32767.0 : f32
    %hi = arith.constant 32767.0 : f32
    %t = arith.mulf %s,%v : f32
    %l = arith.maxnumf %t,%lo : f32
    %h = arith.minnumf %l,%hi : f32
    %r = math.roundeven %h : f32
    %q = arith.fptosi %r : f32 to i16
    return %q : i16
  }

  func.func @u100_path(%obs: memref<3840xvector<4xf32>>,%w: index,%model: memref<5xi16>) -> i32 {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %four = arith.constant 4 : index
    %splits = arith.constant 32 : index
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %eps = arith.constant 0.00001 : f32
    %min = arith.constant 0.02 : f32
    %threshold = arith.constant 196.0 : f32
    %radius = arith.constant 4.0 : f32
    %blank = arith.constant dense<0.0> : vector<4xf32>
    %last = arith.subi %w,%u : index
    %len = arith.index_cast %last : index to i32
    %width = arith.sitofp %len : i32 to f32
    scf.for %i = %z to %w step %u {
      %v = memref.load %obs[%i] : memref<3840xvector<4xf32>>
      %m = vector.extract %v[0] : f32 from vector<4xf32>
      %s = vector.extract %v[1] : f32 from vector<4xf32>
      %p = vector.extract %v[2] : f32 from vector<4xf32>
      %den = arith.maximumf %eps,%m : f32
      %y = arith.divf %s,%den : f32
      %yy = arith.mulf %y,%y : f32
      %a = arith.divf %p,%den : f32
      %var = arith.subf %a,%yy : f32
      %compact = arith.cmpf olt,%var,%threshold : f32
      %present = arith.cmpf ogt,%m,%min : f32
      %yes = arith.andi %compact,%present : i1
      %weight = arith.minimumf %one,%m : f32
      %conf = arith.select %yes,%weight,%zero : f32
      %j = arith.index_cast %i : index to i32
      %t = arith.sitofp %j : i32 to f32
      %x = arith.divf %t,%width : f32
      %r = vector.insert %x,%blank[0] : f32 into vector<4xf32>
      %g = vector.insert %y,%r[1] : f32 into vector<4xf32>
      %b = vector.insert %conf,%g[2] : f32 into vector<4xf32>
      memref.store %b,%obs[%i] : memref<3840xvector<4xf32>>
    }
    %none = arith.constant false
    %best,%a,%b,%c,%d,%low = scf.for %i = %z to %splits step %u iter_args(%score = %zero,%aa = %zero,%bb = %zero,%cc = %zero,%dd = %zero,%ll = %none) -> (f32,f32,f32,f32,f32,i1) {
      %v = arith.muli %w,%i : index
      %split = arith.divui %v,%splits : index
      %linear = arith.cmpi eq,%i,%z : index
      %end = arith.select %linear,%w,%split : index
      %p,%q = func.call @line(%obs,%z,%end) : (memref<3840xvector<4xf32>>,index,index) -> (f32,f32)
      %r,%s = func.call @line(%obs,%split,%w) : (memref<3840xvector<4xf32>>,index,index) -> (f32,f32)
      %lower = arith.cmpf ogt,%p,%r : f32
      %sum = scf.for %j = %z to %w step %u iter_args(%acc = %zero) -> f32 {
        %o = memref.load %obs[%j] : memref<3840xvector<4xf32>>
        %x = vector.extract %o[0] : f32 from vector<4xf32>
        %y = vector.extract %o[1] : f32 from vector<4xf32>
        %mass = vector.extract %o[2] : f32 from vector<4xf32>
        %pred = func.call @predict(%p,%q,%r,%s,%x,%lower) : (f32,f32,f32,f32,f32,i1) -> f32
        %e = arith.subf %pred,%y : f32
        %e2 = arith.mulf %e,%e : f32
        %den = arith.addf %e2,%radius : f32
        %fit = arith.divf %mass,%den : f32
        %next = arith.addf %acc,%fit : f32
        scf.yield %next : f32
      }
      %win = arith.cmpf ogt,%sum,%score : f32
      %sa = arith.select %win,%p,%aa : f32
      %sb = arith.select %win,%q,%bb : f32
      %sc = arith.select %win,%r,%cc : f32
      %sd = arith.select %win,%s,%dd : f32
      %sl = arith.select %win,%lower,%ll : i1
      %total = arith.maximumf %sum,%score : f32
      scf.yield %total,%sa,%sb,%sc,%sd,%sl : f32,f32,f32,f32,f32,i1
    }
    %a0 = func.call @q3(%a) : (f32) -> i16
    %a1 = func.call @q3(%b) : (f32) -> i16
    %a2 = func.call @q3(%c) : (f32) -> i16
    %a3 = func.call @q3(%d) : (f32) -> i16
    %a4 = arith.extui %low : i1 to i16
    memref.store %a0,%model[%z] : memref<5xi16>
    memref.store %a1,%model[%u] : memref<5xi16>
    memref.store %a2,%model[%two] : memref<5xi16>
    memref.store %a3,%model[%three] : memref<5xi16>
    memref.store %a4,%model[%four] : memref<5xi16>
    %minscore = arith.constant 0.01 : f32
    %required = arith.mulf %width,%minscore : f32
    %ok = arith.cmpf ogt,%best,%required : f32
    %active = arith.extui %ok : i1 to i32
    return %active : i32
  }

  func.func private @center(%model: memref<5xi16>,%x: index,%w: index) -> f32 {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %four = arith.constant 4 : index
    %v = vector.load %model[%z] : memref<5xi16>,vector<4xi16>
    %k = arith.sitofp %v : vector<4xi16> to vector<4xf32>
    %a = vector.extract %k[0] : f32 from vector<4xf32>
    %b = vector.extract %k[1] : f32 from vector<4xf32>
    %c = vector.extract %k[2] : f32 from vector<4xf32>
    %d = vector.extract %k[3] : f32 from vector<4xf32>
    %bit = memref.load %model[%four] : memref<5xi16>
    %low = arith.trunci %bit : i16 to i1
    %last = arith.subi %w,%u : index
    %ii = arith.index_cast %x : index to i32
    %nn = arith.index_cast %last : index to i32
    %i = arith.sitofp %ii : i32 to f32
    %n = arith.sitofp %nn : i32 to f32
    %r = arith.divf %i,%n : f32
    %q = func.call @predict(%a,%b,%c,%d,%r,%low) : (f32,f32,f32,f32,f32,i1) -> f32
    %s = arith.constant 0.125 : f32
    %y = arith.mulf %q,%s : f32
    return %y : f32
  }

  func.func private @byte(%x: f32) -> i8 {
    %lo = arith.constant 0.0 : f32
    %hi = arith.constant 255.0 : f32
    %l = arith.maxnumf %lo,%x : f32
    %h = arith.minnumf %hi,%l : f32
    %r = math.roundeven %h : f32
    %v = arith.fptoui %r : f32 to i8
    return %v : i8
  }

  // Supervise three color splines on the learned continuous locus.
  func.func @u100_color(%src: memref<24883200xi8>,%w: index,%h: index,
                        %model: memref<5xi16>,%bank: memref<33x3xi8>) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %k = arith.constant 33 : index
    %end = arith.constant 32 : index
    %steps = arith.constant 12 : index
    %zero = arith.constant 0.0 : f32
    %eps = arith.constant 0.001 : f32
    %area = arith.muli %w,%h : index
    %last = arith.subi %h,%u : index
    %top = arith.index_cast %last : index to i32
    %hi = arith.sitofp %top : i32 to f32
    %curve = memref.alloca() : memref<33xf32>
    %grad = memref.alloca() : memref<33xf32>
    %mass = memref.alloca() : memref<33xf32>
    %row = memref.alloca() : memref<3840xindex>
    scf.for %x = %z to %w step %u {
      %c = func.call @center(%model,%x,%w) : (memref<5xi16>,index,index) -> f32
      %y0 = arith.maximumf %zero,%c : f32
      %y1 = arith.minimumf %hi,%y0 : f32
      %y2 = math.roundeven %y1 : f32
      %y3 = arith.fptoui %y2 : f32 to i32
      %y = arith.index_cast %y3 : i32 to index
      %base = arith.muli %y,%w : index
      %idx = arith.addi %base,%x : index
      memref.store %idx,%row[%x] : memref<3840xindex>
    }
    scf.for %ch = %z to %nc step %u {
      %off = arith.muli %ch,%area : index
      scf.for %j = %z to %k step %u {
        memref.store %zero,%curve[%j] : memref<33xf32>
      }
      scf.for %step = %z to %steps step %u {
        scf.for %j = %z to %k step %u {
          memref.store %zero,%grad[%j] : memref<33xf32>
          memref.store %eps,%mass[%j] : memref<33xf32>
        }
        scf.for %x = %z to %w step %u {
          %pos = memref.load %row[%x] : memref<3840xindex>
          %idx = arith.addi %off,%pos : index
          %byte = memref.load %src[%idx] : memref<24883200xi8>
          %target = arith.uitofp %byte : i8 to f32
          %p,%l,%r = func.call @basis(%x,%w,%end) : (index,index,index) -> (index,f32,f32)
          %q = arith.addi %p,%u : index
          %a = memref.load %curve[%p] : memref<33xf32>
          %b = memref.load %curve[%q] : memref<33xf32>
          %av = arith.mulf %a,%l : f32
          %bv = arith.mulf %b,%r : f32
          %pred = arith.addf %av,%bv : f32
          %err = arith.subf %target,%pred : f32
          %da = arith.mulf %l,%err : f32
          %db = arith.mulf %r,%err : f32
          %ga = memref.load %grad[%p] : memref<33xf32>
          %gb = memref.load %grad[%q] : memref<33xf32>
          %ma = memref.load %mass[%p] : memref<33xf32>
          %mb = memref.load %mass[%q] : memref<33xf32>
          %na = arith.addf %ga,%da : f32
          %nb = arith.addf %gb,%db : f32
          %va = arith.addf %ma,%l : f32
          %vb = arith.addf %mb,%r : f32
          memref.store %na,%grad[%p] : memref<33xf32>
          memref.store %nb,%grad[%q] : memref<33xf32>
          memref.store %va,%mass[%p] : memref<33xf32>
          memref.store %vb,%mass[%q] : memref<33xf32>
        }
        scf.for %j = %z to %k step %u {
          %g = memref.load %grad[%j] : memref<33xf32>
          %m = memref.load %mass[%j] : memref<33xf32>
          %d = arith.divf %g,%m : f32
          %old = memref.load %curve[%j] : memref<33xf32>
          %new = arith.addf %old,%d : f32
          memref.store %new,%curve[%j] : memref<33xf32>
        }
      }
      scf.for %j = %z to %k step %u {
        %v = memref.load %curve[%j] : memref<33xf32>
        %code = func.call @byte(%v) : (f32) -> i8
        memref.store %code,%bank[%j,%ch] : memref<33x3xi8>
      }
    }
    return
  }

  // Learn the bounded readout response at native distances from the
  // hidden coordinate, using the rounded color and joint prediction.
  func.func @u100_mix(%src: memref<24883200xi8>,%dst: memref<24883200xi8>,%w: index,%h: index,
                      %model: memref<5xi16>,%bank: memref<33x3xi8>,%gate: memref<33xi8>,%train: i1) {
    %z = arith.constant 0 : index
    %u = arith.constant 1 : index
    %nc = arith.constant 3 : index
    %last = arith.constant 32 : index
    %nodes = arith.constant 33 : index
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %max = arith.constant 255.0 : f32
    %limit = arith.constant 32.5 : f32
    %area = arith.muli %w,%h : index
    %hi = arith.index_cast %h : index to i32
    %bound = arith.sitofp %hi : i32 to f32
    %grad = memref.alloca() : memref<33xf32>
    %mass = memref.alloca() : memref<33xf32>
    scf.for %j = %z to %nodes step %u {
      memref.store %zero,%grad[%j] : memref<33xf32>
      memref.store %one,%mass[%j] : memref<33xf32>
    }
    scf.for %x = %z to %w step %u {
      %center = func.call @center(%model,%x,%w) : (memref<5xi16>,index,index) -> f32
      %l0 = arith.subf %center,%limit : f32
      %h0 = arith.addf %center,%limit : f32
      %l1 = arith.maximumf %zero,%l0 : f32
      %h1 = arith.maximumf %zero,%h0 : f32
      %l2 = arith.minimumf %bound,%l1 : f32
      %h2 = arith.minimumf %bound,%h1 : f32
      %h3 = math.ceil %h2 : f32
      %li = arith.fptoui %l2 : f32 to i32
      %ri = arith.fptoui %h3 : f32 to i32
      %start = arith.index_cast %li : i32 to index
      %end = arith.index_cast %ri : i32 to index
      %p,%l,%r = func.call @basis(%x,%w,%last) : (index,index,index) -> (index,f32,f32)
      %q = arith.addi %p,%u : index
      scf.for %ch = %z to %nc step %u {
        %off = arith.muli %ch,%area : index
        %a = memref.load %bank[%p,%ch] : memref<33x3xi8>
        %b = memref.load %bank[%q,%ch] : memref<33x3xi8>
        %v0 = arith.uitofp %a : i8 to f32
        %v1 = arith.uitofp %b : i8 to f32
        %vl = arith.mulf %v0,%l : f32
        %vr = arith.mulf %v1,%r : f32
        %color = arith.addf %vl,%vr : f32
        scf.for %y = %start to %end step %u {
          %yi = arith.index_cast %y : index to i32
          %yf = arith.sitofp %yi : i32 to f32
          %d = arith.subf %yf,%center : f32
          %dist = math.absf %d : f32
          %hit = arith.cmpf olt,%dist,%limit : f32
          scf.if %hit {
            %t = math.roundeven %dist : f32
            %k = arith.fptoui %t : f32 to i32
            %j = arith.index_cast %k : i32 to index
            %row = arith.muli %y,%w : index
            %base = arith.addi %row,%off : index
            %i = arith.addi %base,%x : index
            %b0 = memref.load %dst[%i] : memref<24883200xi8>
            %old = arith.uitofp %b0 : i8 to f32
            %delta = arith.subf %color,%old : f32
            scf.if %train {
              %raw = memref.load %src[%i] : memref<24883200xi8>
              %target = arith.uitofp %raw : i8 to f32
              %error = arith.subf %target,%old : f32
              %grad0 = arith.mulf %delta,%error : f32
              %mass0 = arith.mulf %delta,%delta : f32
              %da = memref.load %grad[%j] : memref<33xf32>
              %db = memref.load %mass[%j] : memref<33xf32>
              %ga = arith.addf %da,%grad0 : f32
              %gb = arith.addf %db,%mass0 : f32
              memref.store %ga,%grad[%j] : memref<33xf32>
              memref.store %gb,%mass[%j] : memref<33xf32>
            } else {
              %coef = memref.load %gate[%j] : memref<33xi8>
              %val = arith.uitofp %coef : i8 to f32
              %weight = arith.divf %val,%max : f32
              %shift = arith.mulf %weight,%delta : f32
              %new = arith.addf %old,%shift : f32
              %out = func.call @byte(%new) : (f32) -> i8
              memref.store %out,%dst[%i] : memref<24883200xi8>
            }
          }
        }
      }
    }
    scf.if %train {
      scf.for %i = %z to %nodes step %u {
        %g = memref.load %grad[%i] : memref<33xf32>
        %norm = memref.load %mass[%i] : memref<33xf32>
        %step = arith.divf %g,%norm : f32
        %value = arith.mulf %max,%step : f32
        %code = func.call @byte(%value) : (f32) -> i8
        memref.store %code,%gate[%i] : memref<33xi8>
      }
    }
    return
  }
}
