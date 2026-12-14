; Only training uses auxiliary losses. Frozen code selection and all
; published comparisons use the same native half squared error.
define internal {double,double} @wave_objective(i64 %mode,double %x,double %target,double %e) {
entry:
  %plain = call double @half_square(double %e)
  switch i64 %mode,label %mse [
    i64 60,label %quiet
    i64 61,label %robust
    i64 63,label %peaks
  ]
quiet:
  %power = fmul double %target,%target
  %r = fmul double %power,1024.0
  %den = fadd double %r,1.0
  %weight = fdiv double 1.0,%den
  %boost = fadd double %weight,1.0
  %q = fmul double %plain,%boost
  %dq = fmul double %e,%boost
  br label %finish
robust:
  %twice = fmul double %plain,512.0
  %u = fadd double %twice,1.0
  %root = call double @llvm.sqrt.f64(double %u)
  %rden = fadd double %root,1.0
  %rsq = fmul double %e,%e
  %rloss = fdiv double %rsq,%rden
  %rg = fdiv double %e,%root
  br label %finish
peaks:
  %four = fmul double %plain,%plain
  %quartic = fmul double %four,2.0
  %penalty = fadd double %plain,%quartic
  %cube = fmul double %e,%plain
  %extra = fmul double %cube,4.0
  %peakGrad = fadd double %e,%extra
  br label %finish
mse:
  br label %finish
finish:
  %loss = phi double [%penalty,%peaks],[%rloss,%robust],[%plain,%mse],[%q,%quiet]
  %grad = phi double [%peakGrad,%peaks],[%rg,%robust],[%e,%mse],[%dq,%quiet]
  %a = insertvalue {double,double} poison,double %loss,0
  %b = insertvalue {double,double} %a,double %grad,1
  ret {double,double} %b
}

; One entire native frame at a time, never a short audio window.
@waveSamples = internal global [8192 x double] zeroinitializer
@waveTarget = internal global [8192 x double] zeroinitializer
@waveGrad = internal global [8192 x double] zeroinitializer

define internal double @buffer_loss(i64 %mode,i64 %ch,i64 %len) {
entry:
  %edges = icmp ugt i64 %len,%ch
  br i1 %edges,label %choose,label %empty
choose:
  switch i64 %mode,label %empty [
    i64 64,label %diff
    i64 65,label %stat65
    i64 66,label %stat66
    i64 67,label %stat67
    i64 68,label %stat68
  ]
stat65:
  %v65 = call double @dc_penalty(i64 %ch,i64 %len)
  ret double %v65
stat66:
  %v66 = call double @lag_one(i64 %ch,i64 %len)
  ret double %v66
stat67:
  %v67 = call double @balance_loss(i64 %ch,i64 %len)
  ret double %v67
stat68:
  %v68 = call double @correlation_loss(i64 %ch,i64 %len)
  ret double %v68
empty:
  ret double 0.0
diff:
  %v = call double @slope_cost(i64 %ch,i64 %len)
  ret double %v
}

; Half square of same channel first difference error with weight 1/4.
; Return twice loss, matching the per sample accumulator in wave_frame.
define internal double @slope_cost(i64 %ch,i64 %len) {
entry:
  br label %loop
loop:
  %j = phi i64 [%ch,%entry],[%next,%loop]
  %s = phi double [0.0,%entry],[%total,%loop]
  %i = sub i64 %j,%ch
  %a = call double @value(ptr @waveSamples,i64 %i)
  %b = call double @value(ptr @waveSamples,i64 %j)
  %c = call double @value(ptr @waveTarget,i64 %i)
  %d = call double @value(ptr @waveTarget,i64 %j)
  %from = fsub double %a,%c
  %to = fsub double %b,%d
  %e = fsub double %to,%from
  %g = fmul double %e,0.25
  %ng = fneg double %g
  %p = getelementptr double,ptr @waveGrad,i64 %i
  %q = getelementptr double,ptr @waveGrad,i64 %j
  call void @accum(ptr %p,double %ng)
  call void @accum(ptr %q,double %g)
  %cost = fmul double %e,%g
  %total = fadd double %s,%cost
  %next = add i64 %j,1
  %last = icmp eq i64 %next,%len
  br i1 %last,label %done,label %loop
done:
  ret double %total
}

; Optional readout of one training statistic on frozen predictions.
@metricId = internal global i64 0
@metricSum = internal global double 0.0
@metricEnv = private constant [11 x i8] c"WAVE_AUDIT\00"
declare i32 @atoi(ptr)
define internal void @choose_stat() {
  %s = call ptr @getenv(ptr @metricEnv)
  %ok = icmp ne ptr %s,null
  br i1 %ok,label %parse,label %done
parse:
  %a = call i32 @atoi(ptr %s)
  %b = zext i32 %a to i64
  store i64 %b,ptr @metricId
  br label %done
done:
  ret void
}
define internal void @read_stat(i64 %ch,i64 %n,double %inv) {
  %id = load i64,ptr @metricId
  %on = icmp ne i64 %id,0
  %report = load i1,ptr @reporting
  %live = and i1 %on,%report
  br i1 %live,label %stat,label %exit
stat:
  %value = call double @buffer_loss(i64 %id,i64 %ch,i64 %n)
  %mean = fmul double %value,%inv
  call void @accum(ptr @metricSum,double %mean)
  br label %exit
exit:
  ret void
}

; Penalize the squared accumulated signed error per native channel
; normalized by length, independent of interleaving.
define internal double @dc_penalty(i64 %ch,i64 %len) {
entry:
  %count = udiv i64 %len,%ch
  %nf = uitofp i64 %count to double
  br label %outer
outer:
  %c = phi i64 [0,%entry],[%cn,%advance]
  %sum = phi double [0.0,%entry],[%all,%advance]
  br label %loop
loop:
  %j = phi i64 [%c,%outer],[%next,%loop]
  %s = phi double [0.0,%outer],[%total,%loop]
  %x = call double @value(ptr @waveSamples,i64 %j)
  %t = call double @value(ptr @waveTarget,i64 %j)
  %e = fsub double %x,%t
  %total = fadd double %s,%e
  %next = add i64 %j,%ch
  %last = icmp uge i64 %next,%len
  br i1 %last,label %der,label %loop
der:
  %mean = fdiv double %total,%nf
  %cost = fmul double %mean,%total
  %all = fadd double %cost,%sum
  br label %apply
apply:
  %k = phi i64 [%c,%der],[%kn,%apply]
  %p = getelementptr double,ptr @waveGrad,i64 %k
  call void @accum(ptr %p,double %mean)
  %kn = add i64 %k,%ch
  %end = icmp uge i64 %kn,%len
  br i1 %end,label %advance,label %apply
advance:
  %cn = add i64 %c,1
  %done = icmp eq i64 %cn,%ch
  br i1 %done,label %finish,label %outer
finish:
  ret double %all
}

; Uncentered lag one autocorrelation. Never join channels or
; include a previous frame. Scale the squared moment mismatch by 16.
define internal double @lag_one(i64 %ch,i64 %len) {
entry:
  %count = sub i64 %len,%ch
  %nf = uitofp i64 %count to double
  br label %loop
loop:
  %j = phi i64 [%ch,%entry],[%next,%loop]
  %s = phi double [0.0,%entry],[%total,%loop]
  %i = sub i64 %j,%ch
  %a = call double @value(ptr @waveSamples,i64 %i)
  %b = call double @value(ptr @waveSamples,i64 %j)
  %c = call double @value(ptr @waveTarget,i64 %i)
  %d = call double @value(ptr @waveTarget,i64 %j)
  %p = fmul double %a,%b
  %q = fmul double %c,%d
  %diff = fsub double %p,%q
  %total = fadd double %s,%diff
  %next = add i64 %j,1
  %last = icmp eq i64 %next,%len
  br i1 %last,label %scale,label %loop
scale:
  %mean = fdiv double %total,%nf
  %g = fmul double %mean,16.0
  %cost = fmul double %g,%total
  br label %der
der:
  %k = phi i64 [%ch,%scale],[%kn,%der]
  %prev = sub i64 %k,%ch
  %l = call double @value(ptr @waveSamples,i64 %prev)
  %r = call double @value(ptr @waveSamples,i64 %k)
  %dl = fmul double %g,%r
  %dr = fmul double %g,%l
  %lp = getelementptr double,ptr @waveGrad,i64 %prev
  %rp = getelementptr double,ptr @waveGrad,i64 %k
  call void @accum(ptr %lp,double %dl)
  call void @accum(ptr %rp,double %dr)
  %kn = add i64 %k,1
  %end = icmp eq i64 %kn,%len
  br i1 %end,label %done,label %der
done:
  ret double %cost
}

; Whole native stereo second moments in channel order.
define internal {double,double,double} @stereo_stats(ptr %src,i64 %n) {
entry:
  %count = uitofp i64 %n to double
  %norm = fdiv double 2.0,%count
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %a = phi double [0.0,%entry],[%an,%loop]
  %b = phi double [0.0,%entry],[%bn,%loop]
  %c = phi double [0.0,%entry],[%cn,%loop]
  %j = add i64 %i,1
  %l = call double @value(ptr %src,i64 %i)
  %r = call double @value(ptr %src,i64 %j)
  %ll = fmul double %l,%l
  %rr = fmul double %r,%r
  %lr = fmul double %l,%r
  %an = fadd double %a,%ll
  %bn = fadd double %b,%rr
  %cn = fadd double %c,%lr
  %next = add i64 %i,2
  %last = icmp eq i64 %next,%n
  br i1 %last,label %end,label %loop
end:
  %left = fmul double %an,%norm
  %right = fmul double %bn,%norm
  %joint = fmul double %cn,%norm
  %u = insertvalue {double,double,double} poison,double %left,0
  %v = insertvalue {double,double,double} %u,double %right,1
  %w = insertvalue {double,double,double} %v,double %joint,2
  ret {double,double,double} %w
}

define internal double @balance_loss(i64 %ch,i64 %n) {
  %pair = icmp eq i64 %ch,2
  br i1 %pair,label %stats,label %skip
skip:
  ret double 0.0
stats:
  %x = call {double,double,double} @stereo_stats(ptr @waveSamples,i64 %n)
  %y = call {double,double,double} @stereo_stats(ptr @waveTarget,i64 %n)
  %l = extractvalue {double,double,double} %x,0
  %r = extractvalue {double,double,double} %x,1
  %a = extractvalue {double,double,double} %y,0
  %b = extractvalue {double,double,double} %y,1
  %diff = fsub double %l,%r
  %want = fsub double %a,%b
  %err = fsub double %diff,%want
  %coeff = fmul double %err,8.0
  %grad = fmul double %coeff,4.0
  %avg = fmul double %coeff,%err
  %nf = uitofp i64 %n to double
  %loss = fmul double %avg,%nf
  br label %loop
loop:
  %i = phi i64 [0,%stats],[%next,%loop]
  %j = add i64 %i,1
  %p = call double @value(ptr @waveSamples,i64 %i)
  %q = call double @value(ptr @waveSamples,i64 %j)
  %dl = fmul double %p,%grad
  %dr0 = fmul double %q,%grad
  %dr = fneg double %dr0
  %lp = getelementptr double,ptr @waveGrad,i64 %i
  %rp = getelementptr double,ptr @waveGrad,i64 %j
  call void @accum(ptr %lp,double %dl)
  call void @accum(ptr %rp,double %dr)
  %next = add i64 %i,2
  %end = icmp eq i64 %next,%n
  br i1 %end,label %done,label %loop
done:
  ret double %loss
}

define internal {double,double,double} @similarity(ptr %src,i64 %n) {
  %x = call {double,double,double} @stereo_stats(ptr %src,i64 %n)
  %l = extractvalue {double,double,double} %x,0
  %r = extractvalue {double,double,double} %x,1
  %c = extractvalue {double,double,double} %x,2
  %a = fadd double %l,0.000244140625
  %b = fadd double %r,0.000244140625
  %p = fmul double %a,%b
  %norm = call double @llvm.sqrt.f64(double %p)
  %value = fdiv double %c,%norm
  %left = fdiv double %c,%a
  %right = fdiv double %c,%b
  %u = insertvalue {double,double,double} poison,double %value,0
  %v = insertvalue {double,double,double} %u,double %left,1
  %w = insertvalue {double,double,double} %v,double %right,2
  ret {double,double,double} %w
}
define internal double @correlation_loss(i64 %ch,i64 %n) {
  %pair = icmp eq i64 %ch,2
  br i1 %pair,label %stats,label %skip
skip:
  ret double 0.0
stats:
  %x = call {double,double,double} @similarity(ptr @waveSamples,i64 %n)
  %y = call {double,double,double} @similarity(ptr @waveTarget,i64 %n)
  %a = extractvalue {double,double,double} %x,0
  %b = extractvalue {double,double,double} %y,0
  %ul = extractvalue {double,double,double} %x,1
  %ur = extractvalue {double,double,double} %x,2
  %p = call {double,double,double} @stereo_stats(ptr @waveSamples,i64 %n)
  %l = extractvalue {double,double,double} %p,0
  %r = extractvalue {double,double,double} %p,1
  %lo = fadd double %l,0.000244140625
  %ro = fadd double %r,0.000244140625
  %both = fmul double %lo,%ro
  %norm = call double @llvm.sqrt.f64(double %both)
  %err = fsub double %a,%b
  %g = fmul double %err,0.000244140625
  %twice = fmul double %g,2.0
  %scale = fdiv double %twice,%norm
  %sq = fmul double %g,%err
  %nf = uitofp i64 %n to double
  %cost = fmul double %sq,%nf
  br label %loop
loop:
  %i = phi i64 [0,%stats],[%next,%loop]
  %j = add i64 %i,1
  %left = call double @value(ptr @waveSamples,i64 %i)
  %right = call double @value(ptr @waveSamples,i64 %j)
  %pl = fmul double %left,%ul
  %pr = fmul double %right,%ur
  %cl = fsub double %right,%pl
  %cr = fsub double %left,%pr
  %dl = fmul double %cl,%scale
  %dr = fmul double %cr,%scale
  %lp = getelementptr double,ptr @waveGrad,i64 %i
  %rp = getelementptr double,ptr @waveGrad,i64 %j
  call void @accum(ptr %lp,double %dl)
  call void @accum(ptr %rp,double %dr)
  %next = add i64 %i,2
  %end = icmp eq i64 %next,%n
  br i1 %end,label %done,label %loop
done:
  ret double %cost
}
