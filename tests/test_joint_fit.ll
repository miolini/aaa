define i32 @main() {
  %a = call double @lag(i64 0,double 2.0)
  %b = call double @lag(i64 0,double 2.0)
  %c = call double @lag(i64 0,double -2.0)
  %d = call double @lag(i64 0,double 0.0)
  %e = call double @lag(i64 0,double 0.0)
  %f = call double @lag(i64 0,double 1.0)
  %g = call double @lag(i64 1,double 1.0)
  %u = fcmp oeq double %a,2.0
  %v = fcmp oeq double %b,3.5
  %w = fcmp oeq double %c,-2.0
  %x = fcmp oeq double %d,0.0
  %y = fcmp oeq double %e,0.0
  %z = fcmp oeq double %f,1.0
  %fresh = fcmp oeq double %g,1.0
  %i = and i1 %u,%v
  %j = and i1 %w,%x
  %k = and i1 %y,%z
  %l = and i1 %i,%j
  %m = and i1 %k,%fresh
  %lag = and i1 %l,%m
  ; A held PCM outlier cannot affect the prefix. A constant lane
  ; retains a finite full width support.
  %sample = getelementptr [58 x double],ptr @rows,i64 1,i64 2
  %outside = getelementptr [58 x double],ptr @rows,i64 2,i64 2
  store double 0.5,ptr %sample
  store double 1.0,ptr %outside
  call void @preflight(i64 2)
  %mid = call double @value(ptr @midpoint,i64 3)
  %factor = call double @value(ptr @expansion,i64 3)
  %constant = call double @value(ptr @expansion,i64 0)
  %center = fcmp oeq double %mid,8.0
  %inside = fcmp oeq double %factor,0.375
  %stable = fcmp oeq double %constant,0.75
  %ab = and i1 %center,%inside
  %range_ok = and i1 %ab,%stable
  %range = and i1 %lag,%range_ok
  %lptr = getelementptr double,ptr @theta,i64 297
  %rptr = getelementptr double,ptr @theta,i64 298
  store double 15.0,ptr %lptr
  store double -15.0,ptr %rptr
  %lo = call double @position(i64 0,i64 1,double 0.0,i1 false)
  %hi = call double @position(i64 0,i64 2,double 0.0,i1 false)
  %span = fsub double %hi,%lo
  %gap = fcmp ogt double %span,0.25
  %mapped = call double @relocate(i64 0,double 1.5,double 0.0,i1 false)
  %equal = fcmp oeq double %mapped,1.5
  %order_ok = and i1 %gap,%equal
  %order = and i1 %range,%order_ok
  %negative = call double @proximal(double -0.5,double 0.125)
  %positive = call double @proximal(double 0.5,double 0.125)
  %zero = call double @proximal(double 0.125,double 0.125)
  %s1 = fcmp oeq double %negative,-0.375
  %s2 = fcmp oeq double %positive,0.375
  %s3 = fcmp oeq double %zero,0.0
  %both = and i1 %s1,%s2
  %prox_ok = and i1 %both,%s3
  %prox = and i1 %order,%prox_ok
  call void @occupancy(i64 2)
  %dense = call double @redistribute(i64 0,double 3.0)
  %broad = call double @redistribute(i64 3,double 3.0)
  %last = call double @redistribute(i64 3,double 8.0)
  %ga = fcmp oeq double %dense,2.90625
  %gb = fcmp oeq double %broad,3.03125
  %gc = fcmp oeq double %last,8.0
  %gd = and i1 %ga,%gb
  %grid_ok = and i1 %gc,%gd
  %grid = and i1 %prox,%grid_ok
  %buffer = alloca [2 x double]
  %delta = getelementptr [58 x double],ptr @rows,i64 2,i64 9
  store double 0.0009765625,ptr %delta
  call void @trace_lag(i64 1,i64 1,ptr %buffer,i1 false)
  call void @trace_lag(i64 2,i64 1,ptr %buffer,i1 false)
  %lead = call double @value(ptr %buffer,i64 0)
  %trail = call double @value(ptr %buffer,i64 1)
  %la = fcmp oeq double %lead,0.0
  %lb = fcmp oeq double %trail,2.0
  %lc = and i1 %la,%lb
  %flag = getelementptr i64,ptr @reset,i64 2
  store i64 1,ptr %flag
  call void @trace_lag(i64 2,i64 1,ptr %buffer,i1 false)
  %clear = call double @value(ptr %buffer,i64 1)
  %ld = fcmp oeq double %clear,0.0
  %lagpair_ok = and i1 %lc,%ld
  %lagpair = and i1 %grid,%lagpair_ok
  store i64 17,ptr @setting
  %blue = getelementptr double,ptr @pred,i64 1
  store double -8.0,ptr @pred
  store double 8.0,ptr %blue
  call void @neutral_limit(i64 0,i1 false)
  %black = load double,ptr @pred
  %white = load double,ptr %blue
  %range_bias = fsub double %white,%black
  %limited = fcmp olt double %range_bias,0.03125
  %positiveSpan = fcmp ogt double %range_bias,0.031
  %color_ok = and i1 %limited,%positiveSpan
  %color = and i1 %lagpair,%color_ok
  ; Unit step in one source plane after two identical frames.
  %planes = getelementptr [58 x double],ptr @rows,i64 2,i64 10
  store double 1.0,ptr %planes
  %follow = getelementptr [58 x double],ptr @rows,i64 3,i64 10
  store double 1.0,ptr %follow
  %link = getelementptr double,ptr %follow,i64 7
  store double 1.0,ptr %link
  call void @cuts(i64 4)
  %quiet = call double @value(ptr @rarity,i64 0)
  %jump = call double @value(ptr @rarity,i64 2)
  %tail = call double @value(ptr @rarity,i64 3)
  %increased = fcmp ogt double %jump,%tail
  %decay = fcmp ogt double %tail,%quiet
  %cut_ok = and i1 %increased,%decay
  %cut = and i1 %color,%cut_ok
  ; Measured stereo sample extents from the last three presentations.
  store i64 19,ptr @setting
  %f0 = getelementptr [58 x double],ptr @rows,i64 0,i64 1
  %f1 = getelementptr [58 x double],ptr @rows,i64 1,i64 1
  %f2 = getelementptr [58 x double],ptr @rows,i64 2,i64 1
  store double 2940.0,ptr %f0
  store double 7920.0,ptr %f1
  store double 8192.0,ptr %f2
  call void @duration(i64 3)
  %w0 = call double @value(ptr @rarity,i64 0)
  %w1 = call double @value(ptr @rarity,i64 1)
  %w2 = call double @value(ptr @rarity,i64 2)
  %d1 = fmul double %w1,19052.0
  %d2 = fmul double %w2,19052.0
  %e1 = fsub double %d1,23760.0
  %e2 = fsub double %d2,24576.0
  %a1 = call double @llvm.fabs.f64(double %e1)
  %a2 = call double @llvm.fabs.f64(double %e2)
  %err = fadd double %a1,%a2
  %valid = fcmp olt double %err,1.0e-9
  %down = fcmp olt double %w0,1.0
  %duration_ok = and i1 %valid,%down
  %duration = and i1 %cut,%duration_ok
  store i64 22,ptr @setting
  %one = getelementptr double,ptr @theta,i64 1
  %eight = getelementptr double,ptr @theta,i64 8
  store double 1.0,ptr %one
  store double 1.0,ptr %eight
  %below = call double @spline(i64 0,double -0.5,double 0.0,i1 false)
  %above = call double @spline(i64 0,double 8.5,double 0.0,i1 false)
  %far = call double @spline(i64 0,double 1000000.0,double 0.0,i1 false)
  %slope = call double @spline(i64 0,double 8.5,double 1.0,i1 true)
  %highGrad = call double @value(ptr @adj,i64 8)
  %lowGrad = call double @value(ptr @adj,i64 7)
  %b0 = fcmp oeq double %below,-0.25
  %b1 = fcmp oeq double %above,1.25
  %b2 = fcmp olt double %far,1.5
  %b3 = fcmp oeq double %slope,0.25
  %b4 = fcmp oeq double %highGrad,1.25
  %b5 = fcmp oeq double %lowGrad,-0.25
  %b6 = and i1 %b0,%b1
  %b7 = and i1 %b2,%b3
  %b8 = and i1 %b4,%b5
  %b9 = and i1 %b6,%b7
  %bound_ok = and i1 %b9,%b8
  %bound = and i1 %duration,%bound_ok
  store i64 23,ptr @setting
  %nearby = call double @relocate(i64 0,double 1.5,double 1.0,i1 true)
  %da = call double @value(ptr @adj,i64 297)
  %db = call double @value(ptr @adj,i64 298)
  %leftok = fcmp oeq double %da,-0.0078125
  %rightok = fcmp oeq double %db,-0.0078125
  %midok = fcmp oeq double %nearby,1.5
  %bothok = and i1 %leftok,%rightok
  %near_ok = and i1 %bothok,%midok
  %near = and i1 %bound,%near_ok
  %plus = call i1 @monotone(double 6.0)
  %minus = call i1 @monotone(double -6.0)
  %curve_ok = and i1 %plus,%minus
  %curve = and i1 %near,%curve_ok
  %status = select i1 %curve,i32 0,i32 1
  ret i32 %status
}

define internal i1 @monotone(double %q) {
entry:
  %neg = fneg double %q
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %prev = phi double [-1.0,%entry],[%y,%advance]
  %f = uitofp i64 %i to double
  %x = fdiv double %f,1024.0
  %y = call double @compand(double %x,double %q,double 0.0,i1 false,i64 0)
  %z = call double @compand(double %y,double %neg,double 0.0,i1 false,i64 0)
  %diff = fsub double %z,%x
  %abs = call double @llvm.fabs.f64(double %diff)
  %accurate = fcmp olt double %abs,1.0e-10
  %ordered = fcmp ogt double %y,%prev
  %ok = and i1 %ordered,%accurate
  br i1 %ok,label %advance,label %fail
advance:
  %next = add i64 %i,1
  %done = icmp eq i64 %next,8193
  br i1 %done,label %finish,label %loop
finish:
  %end = fcmp oeq double %y,8.0
  ret i1 %end
fail:
  ret i1 false
}
