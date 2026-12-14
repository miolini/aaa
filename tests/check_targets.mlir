module {
  func.func private @policy(%loss_weight: f32, %qs: f32, %fit: i1, %boost: i1) -> (i1, f32) {
    %noGain = arith.constant 0.0 : f32
    // insert gates here
    return %measure, %deadzone : i1, f32
  }
  // Evaluate all three training fragments on the same probe.
  func.func private @probe(%x: f32, %contrast: f32) -> (f32, f32, f32) {
    %gtarget = vector.broadcast %x : f32 to vector<6xf32>
    %geffect = vector.broadcast %contrast : f32 to vector<6xf32>
    %btarget = vector.broadcast %x : f32 to vector<4xf32>
    %beffect = vector.broadcast %contrast : f32 to vector<4xf32>
    %rtarget = vector.broadcast %x : f32 to vector<4xf32>
    %reffect = vector.broadcast %contrast : f32 to vector<4xf32>
    // insert RGB targets here
    %g = vector.extract %norm[5] : f32 from vector<6xf32>
    %b = vector.extract %unorm[3] : f32 from vector<4xf32>
    %r = vector.extract %vnorm[0] : f32 from vector<4xf32>
    return %g, %b, %r : f32, f32, f32
  }
  func.func @main() -> i32 {
    %start = arith.constant 0 : i32
    %step = arith.constant 1 : i32
    %end = arith.constant 65537 : i32
    %zero = arith.constant 0.0 : f32
    %scale = arith.constant 4096.0 : f32
    %limit = arith.constant 1.0625 : f32
    %one = arith.constant 1.0 : f32
    %bound = arith.constant 0.000244140625 : f32
    %on = arith.constant true
    %last, %pass = scf.for %i = %start to %end step %step iter_args(%old = %zero, %ok = %on) -> (f32, i1) : i32 {
      %f = arith.sitofp %i : i32 to f32
      %x = arith.divf %f, %scale : f32
      %n = arith.negf %x : f32
      %g, %b, %r = func.call @probe(%x, %zero) : (f32, f32) -> (f32, f32, f32)
      %ng, %nb, %nr = func.call @probe(%n, %zero) : (f32, f32) -> (f32, f32, f32)
      %neg = arith.negf %g : f32
      %delta = arith.subf %g, %old : f32
      %inside = arith.cmpf ole, %x, %one : f32
      %id = arith.cmpf oeq, %g, %x : f32
      %tail = arith.cmpf ogt, %g, %one : f32
      %valid = arith.select %inside, %id, %tail : i1
      %begin = arith.andi %ok, %valid : i1
      %check0 = arith.cmpf oeq, %b, %g : f32
      %test0 = arith.andi %begin, %check0 : i1
      %check1 = arith.cmpf oeq, %r, %g : f32
      %test1 = arith.andi %test0, %check1 : i1
      %check2 = arith.cmpf oeq, %ng, %neg : f32
      %test2 = arith.andi %test1, %check2 : i1
      %check3 = arith.cmpf oeq, %nb, %neg : f32
      %test3 = arith.andi %test2, %check3 : i1
      %check4 = arith.cmpf oeq, %nr, %neg : f32
      %test4 = arith.andi %test3, %check4 : i1
      %check8 = arith.cmpf oge, %delta, %zero : f32
      %test8 = arith.andi %test4, %check8 : i1
      %check9 = arith.cmpf ole, %delta, %bound : f32
      %test9 = arith.andi %test8, %check9 : i1
      %check10 = arith.cmpf ole, %g, %limit : f32
      %test10 = arith.andi %test9, %check10 : i1
      scf.yield %g, %test10 : f32, i1
    }
    %off = arith.constant false
    %ceiling = arith.constant 15.999755859375 : f32
    %below = arith.constant 15.99951171875 : f32
    %expectedWide = arith.constant 1.1875 : f32
    %expectedRegular = arith.constant 0.75 : f32
    %a, %wide = func.call @policy(%zero, %ceiling, %on, %on) : (f32,f32,i1,i1) -> (i1,f32)
    %b0, %usual = func.call @policy(%one, %below, %on, %on) : (f32,f32,i1,i1) -> (i1,f32)
    %c, %z1 = func.call @policy(%zero, %ceiling, %off, %on) : (f32,f32,i1,i1) -> (i1,f32)
    %d, %z2 = func.call @policy(%zero, %ceiling, %on, %off) : (f32,f32,i1,i1) -> (i1,f32)
    %bc = arith.ori %b0, %c : i1
    %bcd = arith.ori %bc, %d : i1
    %validGate = arith.select %bcd, %off, %a : i1
    %q0 = arith.cmpf oeq, %wide, %expectedWide : f32
    %q1 = arith.cmpf oeq, %usual, %expectedRegular : f32
    %q = arith.andi %q0, %q1 : i1
    %good = arith.andi %validGate, %q : i1
    // Exactly representable point. A steeper smooth tail can still pass the bounds.
    %expectedShoulder = arith.constant 1.03125 : f32
    %boost = arith.constant 0.0625 : f32
    %shoulder, %sb, %sr = func.call @probe(%one, %boost) : (f32, f32) -> (f32, f32, f32)
    %greenOK = arith.cmpf oeq, %shoulder, %expectedShoulder : f32
    %blueOK = arith.cmpf oeq, %sb, %expectedShoulder : f32
    %redOK = arith.cmpf oeq, %sr, %expectedShoulder : f32
    %otherOK = arith.andi %blueOK, %redOK : i1
    %shoulderOK = arith.andi %greenOK, %otherOK : i1
    // Cross both independent decisions so a change to one cannot mask the other.
    %center, %low = func.call @policy(%zero, %below, %on, %on) : (f32,f32,i1,i1) -> (i1,f32)
    %robust, %high = func.call @policy(%one, %ceiling, %on, %on) : (f32,f32,i1,i1) -> (i1,f32)
    %centering = arith.select %robust, %off, %center : i1
    %lowOK = arith.cmpf oeq, %low, %expectedRegular : f32
    %highOK = arith.cmpf oeq, %high, %expectedWide : f32
    %zonesOK = arith.andi %lowOK, %highOK : i1
    %crossOK = arith.andi %zonesOK, %centering : i1
    %samplesOK = arith.andi %shoulderOK, %pass : i1
    %policyOK = arith.andi %crossOK, %good : i1
    %all = arith.andi %policyOK, %samplesOK : i1
    %rc = arith.select %all, %start, %step : i32
    return %rc : i32
  }
}
