; Full plane values are expectations over the entire native RGB tensor.
; Predictions use a centered response per channel, with learned gain
; and shift from the same vector of decoded RGB and PCM observations.
define internal double @objective(i64 %mode,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first) {
entry:
  switch i64 %mode,label %invalid [
    i64 0,label %brightness
    i64 1,label %variance
    i64 2,label %covariance
    i64 3,label %correlation
    i64 4,label %highlights
    i64 5,label %flicker
    i64 6,label %difference
    i64 7,label %novelty
    i64 8,label %pumping
    i64 9,label %texture
    i64 10,label %robust
    i64 11,label %balance
    i64 12,label %channel_precision
    i64 13,label %color_drift
    i64 14,label %settling
  ]
settling:
  %val14 = call double @channel_loss(ptr @settling,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val14
color_drift:
  %val13 = call double @channel_loss(ptr @color_drift,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val13
channel_precision:
  %val12 = call double @channel_loss(ptr @channel_precision,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val12
balance:
  %val11 = call double @channel_loss(ptr @balance,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val11
robust:
  %val10 = call double @channel_loss(ptr @robust,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val10
texture:
  %val9 = call double @channel_loss(ptr @texture,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val9
pumping:
  %val8 = call double @channel_loss(ptr @pumping,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val8
novelty:
  %val7 = call double @channel_loss(ptr @novelty,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val7
difference:
  %val6 = call double @channel_loss(ptr @difference,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val6
flicker:
  %val5 = call double @channel_loss(ptr @flicker,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val5
highlights:
  %val4 = call double @channel_loss(ptr @highlights,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val4
correlation:
  %val3 = call double @correlation(ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val3
covariance:
  %val2 = call double @channel_loss(ptr @covariance,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val2
variance:
  %val1 = call double @channel_loss(ptr @variance,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first)
  ret double %val1
invalid:
  call void @exit(i32 2)
  unreachable
brightness:
  %x0 = call double @value(ptr %r,i64 7)
  %target0 = call double @value(ptr %r,i64 8)
  %shift0 = call double @value(ptr %y,i64 0)
  %out0 = fadd double %x0,%shift0
  %err0 = fsub double %out0,%target0
  %dst0 = getelementptr double,ptr %d,i64 0
  %x1 = call double @value(ptr %r,i64 25)
  %target1 = call double @value(ptr %r,i64 26)
  %shift1 = call double @value(ptr %y,i64 1)
  %out1 = fadd double %x1,%shift1
  %err1 = fsub double %out1,%target1
  %dst1 = getelementptr double,ptr %d,i64 1
  %x2 = call double @value(ptr %r,i64 43)
  %target2 = call double @value(ptr %r,i64 44)
  %shift2 = call double @value(ptr %y,i64 2)
  %out2 = fadd double %x2,%shift2
  %err2 = fsub double %out2,%target2
  %dst2 = getelementptr double,ptr %d,i64 2
  %pair = fadd double %err0,%err1
  %sum = fadd double %pair,%err2
  %mean = fdiv double %sum,3.0
  %squared = fmul double %mean,%mean
  %value = fmul double %squared,0.5
  %slope = fdiv double %mean,3.0
  store double %slope,ptr %dst0
  store double %slope,ptr %dst1
  store double %slope,ptr %dst2
  ret double %value
}

; p and q start at adjacent planes, g and h at their shifts, a and b
; at the corresponding derivatives. Gains follow shifts by three.
define internal double @channel_loss(ptr %fn,ptr %r,ptr %y,ptr %d,i64 %i,i64 %first) {
entry:
  br label %loop
loop:
  %c = phi i64 [0,%entry],[%cn,%loop]
  %sum = phi double [0.0,%entry],[%sn,%loop]
  %cn = add i64 %c,1
  %last = icmp eq i64 %cn,3
  %neighbor = select i1 %last,i64 0,i64 %cn
  %index = mul i64 %c,18
  %adj = mul i64 %neighbor,18
  %planes = getelementptr double,ptr %r,i64 7
  %p = getelementptr double,ptr %planes,i64 %index
  %q = getelementptr double,ptr %planes,i64 %adj
  %g = getelementptr double,ptr %y,i64 %c
  %h = getelementptr double,ptr %y,i64 %neighbor
  %a = getelementptr double,ptr %d,i64 %c
  %b = getelementptr double,ptr %d,i64 %neighbor
  %v = call double %fn(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %c)
  %sn = fadd double %sum,%v
  br i1 %last,label %done,label %loop
done:
  ret double %sn
}

define internal double @centered(ptr %p,ptr %q,i64 %j,i64 %pair) {
  %x = call double @value(ptr %p,i64 %j)
  %y = call double @value(ptr %q,i64 %j)
  %xy = call double @value(ptr %p,i64 %pair)
  %product = fmul double %x,%y
  %out = fsub double %xy,%product
  ret double %out
}
define internal double @gain(ptr %p) {
  %delta = call double @value(ptr %p,i64 3)
  %g = fadd double 1.0,%delta
  ret double %g
}
define internal double @half_square(double %x) {
  %sq = fmul double %x,%x
  %out = fmul double %sq,0.5
  ret double %out
}

define internal double @variance(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %y = call double @centered(ptr %p,ptr %p,i64 1,i64 3)
  %m = call double @gain(ptr %g)
  %s = fmul double %x,%m
  %correct = fmul double %s,%m
  %diff = fsub double %correct,%y
  %residual = fmul double %diff,4.0
  %scale = fmul double %s,8.0
  %deriv = fmul double %residual,%scale
  %dst = getelementptr double,ptr %a,i64 3
  call void @accum(ptr %dst,double %deriv)
  %v = call double @half_square(double %residual)
  ret double %v
}

define internal double @covariance(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @centered(ptr %p,ptr %q,i64 0,i64 5)
  %y = call double @centered(ptr %p,ptr %q,i64 1,i64 6)
  %m = call double @gain(ptr %g)
  %n = call double @gain(ptr %h)
  %s = fmul double %x,%m
  %t = fmul double %x,%n
  %correct = fmul double %s,%n
  %diff = fsub double %correct,%y
  %residual = fmul double %diff,4.0
  %scale = fmul double %residual,4.0
  %da = fmul double %scale,%t
  %db = fmul double %scale,%s
  %pa = getelementptr double,ptr %a,i64 3
  %pb = getelementptr double,ptr %b,i64 3
  call void @accum(ptr %pa,double %da)
  call void @accum(ptr %pb,double %db)
  %v = call double @half_square(double %residual)
  ret double %v
}
declare void @exit(i32) noreturn

define internal double @correlation(ptr %r,ptr %y,ptr %d,i64 %i,i64 %first) {
entry:
  ; Global centering over all three native color planes.
  br label %means
means:
  %c = phi i64 [0,%entry],[%next,%means]
  %sx = phi double [0.0,%entry],[%ax,%means]
  %sy = phi double [0.0,%entry],[%ay,%means]
  %offset = mul i64 %c,18
  %base = add i64 %offset,7
  %p = getelementptr double,ptr %r,i64 %base
  %mu = call double @value(ptr %p,i64 0)
  %bias = call double @value(ptr %y,i64 %c)
  %mx = fadd double %mu,%bias
  %my = call double @value(ptr %p,i64 1)
  %ax = fadd double %sx,%mx
  %ay = fadd double %sy,%my
  %next = add i64 %c,1
  %done = icmp eq i64 %next,3
  br i1 %done,label %prepare,label %means
prepare:
  %avgX = fdiv double %ax,3.0
  %avgY = fdiv double %ay,3.0
  %scratch = alloca [12 x double]
  br label %stats
stats:
  %j = phi i64 [0,%prepare],[%jn,%stats]
  %vx = phi double [0x3F847AE147AE147B,%prepare],[%vxn,%stats]
  %vy = phi double [0x3F847AE147AE147B,%prepare],[%vyn,%stats]
  %cov = phi double [0.0,%prepare],[%cn,%stats]
  %off = mul i64 %j,18
  %start = add i64 %off,7
  %q = getelementptr double,ptr %r,i64 %start
  %mean = call double @value(ptr %q,i64 0)
  %target = call double @value(ptr %q,i64 1)
  %b = call double @value(ptr %y,i64 %j)
  %m = fadd double %mean,%b
  %dx = fsub double %m,%avgX
  %dy = fsub double %target,%avgY
  %gptr = getelementptr double,ptr %y,i64 %j
  %gain = call double @gain(ptr %gptr)
  %xx = call double @centered(ptr %q,ptr %q,i64 0,i64 2)
  %yy = call double @centered(ptr %q,ptr %q,i64 1,i64 3)
  %mxy = call double @value(ptr %q,i64 4)
  %product = fmul double %mean,%target
  %xy = fsub double %mxy,%product
  %dcx = fmul double %dx,%dx
  %dcy = fmul double %dy,%dy
  %dcxy = fmul double %dx,%dy
  %gx = fmul double %gain,%xx
  %ggx = fmul double %gain,%gx
  %gxy = fmul double %gain,%xy
  %cx = fadd double %dcx,%ggx
  %cy = fadd double %dcy,%yy
  %cxy = fadd double %dcxy,%gxy
  %vxn = fadd double %vx,%cx
  %vyn = fadd double %vy,%cy
  %cn = fadd double %cov,%cxy
  %ix = add i64 %j,3
  %px = getelementptr double,ptr %scratch,i64 %j
  %py = getelementptr double,ptr %px,i64 6
  %pg = getelementptr double,ptr %scratch,i64 %ix
  %pc = getelementptr double,ptr %pg,i64 6
  store double %dx,ptr %px
  store double %dy,ptr %py
  store double %gx,ptr %pg
  store double %xy,ptr %pc
  %jn = add i64 %j,1
  %end = icmp eq i64 %jn,3
  br i1 %end,label %normalize,label %stats
normalize:
  %mul = fmul double %vxn,%vyn
  %den = call double @llvm.sqrt.f64(double %mul)
  %rho = fdiv double %cn,%den
  %ratio = fdiv double %cn,%vxn
  %diff = fsub double 1.0,%rho
  %loss = fmul double %diff,0.015625
  %factor = fdiv double 0.015625,%den
  br label %gradients
gradients:
  %k = phi i64 [0,%normalize],[%kn,%gradients]
  %kc = add i64 %k,6
  %dv = call double @value(ptr %scratch,i64 %k)
  %dc = call double @value(ptr %scratch,i64 %kc)
  %direct = fmul double %dv,%ratio
  %error = fsub double %direct,%dc
  %grad = fmul double %error,%factor
  %dest = getelementptr double,ptr %d,i64 %k
  store double %grad,ptr %dest
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,6
  br i1 %last,label %finish,label %gradients
finish:
  ret double %loss
}

; Third and fourth central moments from exact raw full plane powers.
define internal {double,double} @tails(ptr %p,i64 %which) {
  %j = add i64 %which,2
  %k = add i64 %which,7
  %l = add i64 %which,13
  %u = call double @value(ptr %p,i64 %which)
  %v = call double @value(ptr %p,i64 %j)
  %w = call double @value(ptr %p,i64 %k)
  %z = call double @value(ptr %p,i64 %l)
  %uu = fmul double %u,%u
  %uuu = fmul double %uu,%u
  %uv = fmul double %u,%v
  %t = fmul double %uv,3.0
  %a = fsub double %w,%t
  %b = fmul double %uuu,2.0
  %m3 = fadd double %a,%b
  %uw = fmul double %u,%w
  %quad = fmul double %uw,4.0
  %uuv = fmul double %uv,%u
  %six = fmul double %uuv,6.0
  %u4 = fmul double %uuu,%u
  %three = fmul double %u4,3.0
  %c = fsub double %z,%quad
  %d = fadd double %c,%six
  %m4 = fsub double %d,%three
  %fst = insertvalue {double,double} poison,double %m3,0
  %snd = insertvalue {double,double} %fst,double %m4,1
  ret {double,double} %snd
}

define internal double @highlights(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call {double,double} @tails(ptr %p,i64 0)
  %y = call {double,double} @tails(ptr %p,i64 1)
  %mx = call double @value(ptr %p,i64 0)
  %my = call double @value(ptr %p,i64 1)
  %sx = extractvalue {double,double} %x,0
  %sy = extractvalue {double,double} %y,0
  %kx = extractvalue {double,double} %x,1
  %ky = extractvalue {double,double} %y,1
  %raw = fmul double %my,%sy
  %target = fadd double %raw,%ky
  %bias = load double,ptr %g
  %mean = fadd double %mx,%bias
  %gain = call double @gain(ptr %g)
  %g2 = fmul double %gain,%gain
  %g3 = fmul double %g2,%gain
  %t = fmul double %mean,%sx
  %u = fmul double %gain,%kx
  %pair = fadd double %t,%u
  %weighted = fmul double %pair,%g3
  %err = fsub double %weighted,%target
  %scaled = fmul double %err,4.0
  %slope = fmul double %scaled,4.0
  %dm = fmul double %g3,%sx
  %db = fmul double %dm,%slope
  call void @accum(ptr %a,double %db)
  %v = fmul double %pair,3.0
  %w = fadd double %v,%u
  %dg = fmul double %w,%g2
  %grad = fmul double %dg,%slope
  %dst = getelementptr double,ptr %a,i64 3
  call void @accum(ptr %dst,double %grad)
  %loss = call double @half_square(double %scaled)
  ret double %loss
}

define internal double @flicker(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
entry:
  %boundary = icmp eq i64 %i,%first
  br i1 %boundary,label %initial,label %pair
initial:
  ret double 0.0
pair:
  %prev = getelementptr double,ptr %p,i64 -58
  %old = getelementptr double,ptr %g,i64 -7
  %back = getelementptr double,ptr %a,i64 -7
  %mx = call double @value(ptr %p,i64 0)
  %my = call double @value(ptr %p,i64 1)
  %px = call double @value(ptr %prev,i64 0)
  %py = call double @value(ptr %prev,i64 1)
  %b1 = load double,ptr %g
  %b0 = load double,ptr %old
  %now = fadd double %mx,%b1
  %then = fadd double %px,%b0
  %dx = fsub double %now,%then
  %dy = fsub double %my,%py
  %e = fsub double %dx,%dy
  %neg = fneg double %e
  call void @accum(ptr %a,double %e)
  call void @accum(ptr %back,double %neg)
  %loss = call double @half_square(double %e)
  ret double %loss
}

define internal double @difference(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
entry:
  %boundary = icmp eq i64 %i,%first
  br i1 %boundary,label %initial,label %pair
initial:
  ret double 0.0
pair:
  %prev = getelementptr double,ptr %p,i64 -58
  %old = getelementptr double,ptr %g,i64 -7
  %back = getelementptr double,ptr %a,i64 -7
  %mx = call double @value(ptr %p,i64 0)
  %my = call double @value(ptr %p,i64 1)
  %px = call double @value(ptr %prev,i64 0)
  %py = call double @value(ptr %prev,i64 1)
  %b1 = load double,ptr %g
  %b0 = load double,ptr %old
  %now = fadd double %mx,%b1
  %then = fadd double %px,%b0
  %dx = fsub double %now,%then
  %dy = fsub double %my,%py
  %vx = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %ux = call double @centered(ptr %prev,ptr %prev,i64 0,i64 2)
  %link = call double @centered(ptr %p,ptr %prev,i64 0,i64 9)
  %m = call double @gain(ptr %g)
  %n = call double @gain(ptr %old)
  %newVar = fmul double %m,%vx
  %oldVar = fmul double %n,%ux
  %newCross = fmul double %n,%link
  %oldCross = fmul double %m,%link
  %cur = fsub double %newVar,%newCross
  %prior = fsub double %oldVar,%oldCross
  %un = fmul double %m,%cur
  %uo = fmul double %n,%prior
  %spread = fadd double %un,%uo
  %d2 = fmul double %dx,%dx
  %prediction = fadd double %spread,%d2
  %second = call double @value(ptr %p,i64 3)
  %lastSecond = call double @value(ptr %prev,i64 3)
  %overlap = call double @value(ptr %p,i64 10)
  %both = fadd double %second,%lastSecond
  %twice = fmul double %overlap,2.0
  %target = fsub double %both,%twice
  %err = fsub double %prediction,%target
  %s = fmul double %err,2.0
  %db = fmul double %s,%dx
  %dn = fneg double %db
  %dg = fmul double %s,%cur
  %dh = fmul double %s,%prior
  %da = getelementptr double,ptr %a,i64 3
  %db0 = getelementptr double,ptr %back,i64 3
  call void @accum(ptr %a,double %db)
  call void @accum(ptr %back,double %dn)
  call void @accum(ptr %da,double %dg)
  call void @accum(ptr %db0,double %dh)
  %loss = call double @half_square(double %err)
  ret double %loss
}

define internal double @novelty(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
entry:
  %boundary = icmp eq i64 %i,%first
  br i1 %boundary,label %initial,label %pair
initial:
  ret double 0.0
pair:
  %prev = getelementptr double,ptr %p,i64 -58
  %old = getelementptr double,ptr %g,i64 -7
  %back = getelementptr double,ptr %a,i64 -7
  %mx = call double @value(ptr %p,i64 0)
  %my = call double @value(ptr %p,i64 1)
  %px = call double @value(ptr %prev,i64 0)
  %py = call double @value(ptr %prev,i64 1)
  %b1 = load double,ptr %g
  %b0 = load double,ptr %old
  %now = fadd double %mx,%b1
  %then = fadd double %px,%b0
  %dx = fsub double %now,%then
  %dy = fsub double %my,%py
  %second = call double @value(ptr %p,i64 3)
  %lastSecond = call double @value(ptr %prev,i64 3)
  %overlap = call double @value(ptr %p,i64 10)
  %both = fadd double %second,%lastSecond
  %twice = fmul double %overlap,2.0
  %target = fsub double %both,%twice
  %den = fadd double %target,0x3F847AE147AE147B
  %ratio = fdiv double %target,%den
  %up = fmul double %ratio,3.0
  %weight = fadd double %up,1.0
  %e = fsub double %dx,%dy
  %grad = fmul double %e,%weight
  %neg = fneg double %grad
  call void @accum(ptr %a,double %grad)
  call void @accum(ptr %back,double %neg)
  %sq = call double @half_square(double %e)
  %loss = fmul double %sq,%weight
  ret double %loss
}

define internal double @pumping(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
entry:
  %boundary = icmp eq i64 %i,%first
  br i1 %boundary,label %initial,label %pair
initial:
  ret double 0.0
pair:
  %prev = getelementptr double,ptr %p,i64 -58
  %old = getelementptr double,ptr %g,i64 -7
  %back = getelementptr double,ptr %a,i64 -7
  %vx = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %ux = call double @centered(ptr %prev,ptr %prev,i64 0,i64 2)
  %vy = call double @centered(ptr %p,ptr %p,i64 1,i64 3)
  %uy = call double @centered(ptr %prev,ptr %prev,i64 1,i64 3)
  %m = call double @gain(ptr %g)
  %n = call double @gain(ptr %old)
  %s = fmul double %m,%vx
  %t = fmul double %n,%ux
  %nowVar = fmul double %s,%m
  %prevVar = fmul double %t,%n
  %change = fsub double %nowVar,%prevVar
  %reference = fsub double %vy,%uy
  %residual = fsub double %change,%reference
  %scaled = fmul double %residual,4.0
  %weight = fmul double %scaled,8.0
  %da = fmul double %weight,%s
  %db = fmul double %weight,%t
  %neg = fneg double %db
  %dst = getelementptr double,ptr %a,i64 3
  %src = getelementptr double,ptr %back,i64 3
  call void @accum(ptr %dst,double %da)
  call void @accum(ptr %src,double %neg)
  %loss = call double @half_square(double %scaled)
  ret double %loss
}

define internal double @texture(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @value(ptr %p,i64 0)
  %y = call double @value(ptr %p,i64 1)
  %bias = load double,ptr %g
  %mu = fadd double %x,%bias
  %err = fsub double %mu,%y
  %gain = call double @gain(ptr %g)
  %vx = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %vy = call double @centered(ptr %p,ptr %p,i64 1,i64 3)
  %product = fmul double %x,%y
  %xy = call double @value(ptr %p,i64 4)
  %cov = fsub double %xy,%product
  %s = fmul double %gain,%vx
  %dg = fsub double %s,%cov
  %sub = fsub double %dg,%cov
  %term = fmul double %sub,%gain
  %var = fadd double %term,%vy
  %err2 = fmul double %err,%err
  %mse = fadd double %var,%err2
  %dst = getelementptr double,ptr %a,i64 3
  ; Inverse contrast rescales high residual texture without singular
  ; weights on perfectly flat source planes.
  %soft = fadd double %vy,0.015625
  %root = call double @llvm.sqrt.f64(double %soft)
  %weight = fdiv double 0.125,%root
  %db = fmul double %weight,%err
  %grad = fmul double %weight,%dg
  call void @accum(ptr %a,double %db)
  call void @accum(ptr %dst,double %grad)
  %cost = fmul double %weight,%mse
  %loss = fmul double %cost,0.5
  ret double %loss
}

define internal double @robust(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @value(ptr %p,i64 0)
  %y = call double @value(ptr %p,i64 1)
  %bias = load double,ptr %g
  %mu = fadd double %x,%bias
  %err = fsub double %mu,%y
  %gain = call double @gain(ptr %g)
  %vx = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %vy = call double @centered(ptr %p,ptr %p,i64 1,i64 3)
  %product = fmul double %x,%y
  %xy = call double @value(ptr %p,i64 4)
  %cov = fsub double %xy,%product
  %s = fmul double %gain,%vx
  %dg = fsub double %s,%cov
  %sub = fsub double %dg,%cov
  %term = fmul double %sub,%gain
  %var = fadd double %term,%vy
  %err2 = fmul double %err,%err
  %mse = fadd double %var,%err2
  %dst = getelementptr double,ptr %a,i64 3
  %x2 = call double @value(ptr %p,i64 2)
  %y2 = call double @value(ptr %p,i64 3)
  %cross = fmul double %xy,2.0
  %sum = fadd double %x2,%y2
  %raw = fsub double %sum,%cross
  ; Contract a pseudo-Huber shoulder for a high-error observation.
  ; The original residual is fixed throughout optimization.
  %severity = fmul double %raw,16.0
  %factor = fadd double %severity,1.0
  %width2 = fdiv double 0.0625,%factor
  %relative = fdiv double %mse,%width2
  %sum1 = fadd double %relative,1.0
  %root = call double @llvm.sqrt.f64(double %sum1)
  %db = fdiv double %err,%root
  %grad = fdiv double %dg,%root
  call void @accum(ptr %a,double %db)
  call void @accum(ptr %dst,double %grad)
  %den = fadd double %root,1.0
  %cost = fdiv double %mse,%den
  ret double %cost
}

define internal double @balance(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @value(ptr %p,i64 0)
  %y = call double @value(ptr %p,i64 1)
  %bias = load double,ptr %g
  %mu = fadd double %x,%bias
  %err = fsub double %mu,%y
  %gain = call double @gain(ptr %g)
  %vx = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %vy = call double @centered(ptr %p,ptr %p,i64 1,i64 3)
  %product = fmul double %x,%y
  %xy = call double @value(ptr %p,i64 4)
  %cov = fsub double %xy,%product
  %s = fmul double %gain,%vx
  %dg = fsub double %s,%cov
  %sub = fsub double %dg,%cov
  %term = fmul double %sub,%gain
  %var = fadd double %term,%vy
  %err2 = fmul double %err,%err
  %mse = fadd double %var,%err2
  %dst = getelementptr double,ptr %a,i64 3
  ; Equalize structural and sample gradient magnitudes at identity.
  ; Both gradients live in the same centered shift and gain coordinates.
  %rawbias = fsub double %x,%y
  %rawgain = fsub double %vx,%cov
  %db2 = fmul double %rawbias,%rawbias
  %dg2 = fmul double %rawgain,%rawgain
  %norm2 = fadd double %db2,%dg2
  %sampleNorm = call double @llvm.sqrt.f64(double %norm2)
  %delta = fsub double %vx,%vy
  %vv = fmul double %delta,%vx
  %initial = fmul double %vv,2.0
  %abs = call double @llvm.fabs.f64(double %initial)
  %floor = call double @llvm.maxnum.f64(double %abs,double 0.0009765625)
  %ratio = fdiv double %sampleNorm,%floor
  %lambda = call double @llvm.minnum.f64(double %ratio,double 8.0)
  %predVar = fmul double %s,%gain
  %gap = fsub double %predVar,%vy
  %weighted = fmul double %gap,%lambda
  %chain = fmul double %s,2.0
  %extra = fmul double %weighted,%chain
  %grad = fadd double %dg,%extra
  call void @accum(ptr %a,double %err)
  call void @accum(ptr %dst,double %grad)
  %structure = fmul double %weighted,%gap
  %total = fadd double %mse,%structure
  %loss = fmul double %total,0.5
  ret double %loss
}

; Fit three channel noise scales by minimizing Gaussian negative
; log likelihood at the unadjusted response, using training rows only.
@noise = internal global [3 x double] zeroinitializer
define internal void @fit_noise(i64 %count) {
entry:
  %n = uitofp i64 %count to double
  br label %color
color:
  %c = phi i64 [0,%entry],[%cn,%finish]
  %plane = mul i64 %c,18
  %offset = add i64 %plane,7
  br label %row
row:
  %i = phi i64 [0,%color],[%next,%row]
  %s = phi double [0.0,%color],[%total,%row]
  %p = getelementptr [58 x double],ptr @rows,i64 %i,i64 %offset
  %x = call double @value(ptr %p,i64 2)
  %y = call double @value(ptr %p,i64 3)
  %xy = call double @value(ptr %p,i64 4)
  %both = fadd double %x,%y
  %cross = fmul double %xy,2.0
  %square = fsub double %both,%cross
  %total = fadd double %s,%square
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%count
  br i1 %end,label %finish,label %row
finish:
  %mse = fdiv double %total,%n
  %safe = call double @llvm.maxnum.f64(double %mse,double 0.015625)
  %weight = fdiv double 0.015625,%safe
  %dst = getelementptr double,ptr @noise,i64 %c
  store double %weight,ptr %dst
  %cn = add i64 %c,1
  %last = icmp eq i64 %cn,3
  br i1 %last,label %done,label %color
done:
  ret void
}

define internal double @channel_precision(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @value(ptr %p,i64 0)
  %y = call double @value(ptr %p,i64 1)
  %bias = load double,ptr %g
  %mu = fadd double %x,%bias
  %err = fsub double %mu,%y
  %gain = call double @gain(ptr %g)
  %vx = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %vy = call double @centered(ptr %p,ptr %p,i64 1,i64 3)
  %product = fmul double %x,%y
  %xy = call double @value(ptr %p,i64 4)
  %cov = fsub double %xy,%product
  %s = fmul double %gain,%vx
  %dg = fsub double %s,%cov
  %sub = fsub double %dg,%cov
  %term = fmul double %sub,%gain
  %var = fadd double %term,%vy
  %err2 = fmul double %err,%err
  %mse = fadd double %var,%err2
  %dst = getelementptr double,ptr %a,i64 3
  %weight = call double @value(ptr @noise,i64 %lane)
  %db = fmul double %weight,%err
  %grad = fmul double %weight,%dg
  call void @accum(ptr %a,double %db)
  call void @accum(ptr %dst,double %grad)
  %cost = fmul double %weight,%mse
  %loss = fmul double %cost,0.5
  ret double %loss
}

define internal double @plane_error(ptr %p,ptr %g) {
  %x = load double,ptr %p
  %y = call double @value(ptr %p,i64 1)
  %bias = load double,ptr %g
  %pred = fadd double %x,%bias
  %residual = fsub double %pred,%y
  ret double %residual
}

define internal double @color_drift(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %ref = load i64,ptr @anchor
  %dist = sub i64 %ref,%i
  %row = mul i64 %dist,58
  %adjust = mul i64 %dist,7
  %left = getelementptr double,ptr %p,i64 %row
  %right = getelementptr double,ptr %q,i64 %row
  %l = getelementptr double,ptr %g,i64 %adjust
  %r = getelementptr double,ptr %h,i64 %adjust
  %dl = getelementptr double,ptr %a,i64 %adjust
  %dr = getelementptr double,ptr %b,i64 %adjust
  %u = call double @plane_error(ptr %p,ptr %g)
  %v = call double @plane_error(ptr %q,ptr %h)
  %u0 = call double @plane_error(ptr %left,ptr %l)
  %v0 = call double @plane_error(ptr %right,ptr %r)
  %now = fsub double %u,%v
  %then = fsub double %u0,%v0
  %gap = fsub double %now,%then
  %norm = fmul double %gap,0.5
  %grad = fmul double %norm,0.5
  %opp = fneg double %grad
  call void @accum(ptr %a,double %grad)
  call void @accum(ptr %b,double %opp)
  call void @accum(ptr %dl,double %opp)
  call void @accum(ptr %dr,double %grad)
  %cost = call double @half_square(double %norm)
  ret double %cost
}

define internal double @settling(ptr %p,ptr %q,ptr %g,ptr %h,ptr %a,ptr %b,i64 %i,i64 %first,i64 %lane) {
  %x = call double @value(ptr %p,i64 0)
  %y = call double @value(ptr %p,i64 1)
  %bias = load double,ptr %g
  %mu = fadd double %x,%bias
  %err = fsub double %mu,%y
  %gain = call double @gain(ptr %g)
  %vx = call double @centered(ptr %p,ptr %p,i64 0,i64 2)
  %vy = call double @centered(ptr %p,ptr %p,i64 1,i64 3)
  %product = fmul double %x,%y
  %xy = call double @value(ptr %p,i64 4)
  %cov = fsub double %xy,%product
  %s = fmul double %gain,%vx
  %dg = fsub double %s,%cov
  %sub = fsub double %dg,%cov
  %term = fmul double %sub,%gain
  %var = fadd double %term,%vy
  %err2 = fmul double %err,%err
  %mse = fadd double %var,%err2
  %dst = getelementptr double,ptr %a,i64 3
  ; Only the reset packet and its first five successors contribute.
  %flag = getelementptr i64,ptr @reset,i64 %i
  %k = load i64,ptr %flag
  %key = icmp eq i64 %k,1
  %last = load i64,ptr @anchor
  %origin = select i1 %key,i64 %i,i64 %last
  %realp = getelementptr i64,ptr @reset,i64 %origin
  %actual = load i64,ptr %realp
  %valid = icmp eq i64 %actual,1
  %age = sub i64 %i,%origin
  %young = icmp ult i64 %age,6
  %active = and i1 %valid,%young
  %weight = select i1 %active,double 1.0,double 0.0
  %db = fmul double %weight,%err
  %grad = fmul double %weight,%dg
  call void @accum(ptr %a,double %db)
  call void @accum(ptr %dst,double %grad)
  %cost = fmul double %weight,%mse
  %loss = fmul double %cost,0.5
  ret double %loss
}
