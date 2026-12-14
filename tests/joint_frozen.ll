; Frozen KAN simplification. Negative references disable an edge.
@frozen = internal global i1 false
@edges = internal global [33 x i64] zeroinitializer
@reduced = internal global double 0.0

define internal i1 @present(i64 %edge) {
  %audio = call double @value(ptr @rows,i64 1)
  %sound = fcmp ogt double %audio,0.0
  %decoder = icmp uge i64 %edge,12
  %analysisAudio = icmp uge i64 %edge,9
  %relative = sub i64 %edge,12
  %out = urem i64 %relative,7
  %readAudio = icmp eq i64 %out,6
  %pcm = select i1 %decoder,i1 %readAudio,i1 %analysisAudio
  %rgb = xor i1 %pcm,true
  %live = or i1 %rgb,%sound
  ret i1 %live
}

define internal double @read_frozen(i64 %offset,double %v) {
  %edge = udiv i64 %offset,9
  %id = load i64,ptr @setting
  %compact = icmp uge i64 %id,53
  %decoder = icmp uge i64 %edge,12
  %use = and i1 %compact,%decoder
  br i1 %use,label %small,label %mapped
small:
  %value = call double @distilled(i64 %edge,double %v)
  ret double %value
mapped:
  %p = getelementptr i64,ptr @edges,i64 %edge
  %key = load i64,ptr %p
  %skip = icmp slt i64 %key,0
  br i1 %skip,label %zero,label %eval
zero:
  ret double 0.0
eval:
  %k = mul i64 %key,9
  %result = call double @spline(i64 %k,double %v,double 0.0,i1 false)
  ret double %result
}

define internal void @simplify(i64 %mode,i64 %split) {
entry:
  %prune = icmp eq i64 %mode,51
  %shared = icmp eq i64 %mode,52
  %compress = icmp uge i64 %mode,53
  %refs = or i1 %prune,%shared
  %on = or i1 %refs,%compress
  br i1 %on,label %init,label %exit
init:
  %j = phi i64 [0,%entry],[%jn,%init]
  %index = getelementptr i64,ptr @edges,i64 %j
  store i64 %j,ptr %index
  %jn = add i64 %j,1
  %ready = icmp eq i64 %jn,33
  br i1 %ready,label %start,label %init
start:
  %reference = call double @evaluate(i64 0,i64 %split,i1 false)
  store i1 true,ptr @frozen
  br i1 %prune,label %loop,label %other
other:
  br i1 %shared,label %dict,label %distill
distill:
  call void @distill_grid()
  %extra = icmp uge i64 %mode,54
  br i1 %extra,label %pack,label %exit
pack:
  call void @allocate_knots(i64 %mode)
  ret void
dict:
  call void @share_edges(i64 %split,double %reference)
  ret void
loop:
  %edge = phi i64 [32,%start],[%next,%advance]
  %loss = phi double [%reference,%start],[%best,%advance]
  %live = call i1 @present(i64 %edge)
  br i1 %live,label %test,label %advance
test:
  %key = getelementptr i64,ptr @edges,i64 %edge
  store i64 -1,ptr %key
  %trial = call double @evaluate(i64 0,i64 %split,i1 false)
  %ok = fcmp ole double %trial,%loss
  %save = select i1 %ok,i64 -1,i64 %edge
  store i64 %save,ptr %key
  %n = uitofp i1 %ok to double
  call void @accum(ptr @reduced,double %n)
  %accepted = select i1 %ok,double %trial,double %loss
  br label %advance
advance:
  %best = phi double [%loss,%loop],[%accepted,%test]
  %next = sub i64 %edge,1
  %end = icmp eq i64 %edge,0
  br i1 %end,label %exit,label %loop
exit:
  ret void
}

; Consider only earlier dictionary roots in the same layer. Traverse
; in ascending order, so fitted references cannot become chains.
define internal void @share_edges(i64 %split,double %base) {
entry:
  br label %outer
outer:
  %edge = phi i64 [0,%entry],[%more,%advance]
  %loss = phi double [%base,%entry],[%accepted,%advance]
  %live = call i1 @present(i64 %edge)
  %analysis = icmp ult i64 %edge,12
  %start = select i1 %analysis,i64 0,i64 12
  %any = icmp ugt i64 %edge,%start
  %try = and i1 %live,%any
  %key = getelementptr i64,ptr @edges,i64 %edge
  br i1 %try,label %search,label %advance
search:
  %j = phi i64 [%start,%outer],[%next,%continue]
  %root = getelementptr i64,ptr @edges,i64 %j
  %index = load i64,ptr %root
  %direct = icmp eq i64 %index,%j
  %exists = call i1 @present(i64 %j)
  %valid = and i1 %direct,%exists
  br i1 %valid,label %measure,label %continue
measure:
  store i64 %j,ptr %key
  %error = call double @evaluate(i64 0,i64 %split,i1 false)
  %good = fcmp ole double %error,%loss
  br i1 %good,label %save,label %continue
continue:
  store i64 %edge,ptr %key
  %next = add i64 %j,1
  %last = icmp eq i64 %next,%edge
  br i1 %last,label %advance,label %search
save:
  call void @accum(ptr @reduced,double 1.0)
  br label %advance
advance:
  %accepted = phi double [%loss,%outer],[%loss,%continue],[%error,%save]
  %more = add i64 %edge,1
  %end = icmp eq i64 %more,33
  br i1 %end,label %done,label %outer
done:
  ret void
}

; A fixed step trit can reach exactly three points of each output
; spline. Sample the trained function at these coordinates once.
@small_grid = internal global [21 x [3 x double]] zeroinitializer
define internal void @distill_grid() {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %edge = add i64 %i,12
  %base = mul i64 %edge,9
  %p = getelementptr [3 x double],ptr @small_grid,i64 %i
  %q = getelementptr double,ptr %p,i64 1
  %r = getelementptr double,ptr %p,i64 2
  %a = call double @spline(i64 %base,double 3.75,double 0.0,i1 false)
  %b = call double @spline(i64 %base,double 4.0,double 0.0,i1 false)
  %c = call double @spline(i64 %base,double 4.25,double 0.0,i1 false)
  store double %a,ptr %p
  store double %b,ptr %q
  store double %c,ptr %r
  %next = add i64 %i,1
  %last = icmp eq i64 %next,21
  br i1 %last,label %done,label %loop
done:
  store double 63.0,ptr @reduced
  ret void
}

define internal double @distilled(i64 %edge,double %x) {
  %id = sub i64 %edge,12
  %p = getelementptr [3 x double],ptr @small_grid,i64 %id
  %negative = fcmp oeq double %x,3.75
  %positive = fcmp oeq double %x,4.25
  %center = fcmp oeq double %x,4.0
  %outer = or i1 %negative,%positive
  %valid = or i1 %outer,%center
  br i1 %valid,label %read,label %invalid
read:
  %last = select i1 %positive,i64 2,i64 1
  %k = select i1 %negative,i64 0,i64 %last
  %mode = load i64,ptr @setting
  %packed = icmp uge i64 %mode,54
  br i1 %packed,label %smaller,label %original
smaller:
  %compressed = call double @read_compact(i64 %id,i64 %k)
  ret double %compressed
original:
  %v = call double @value(ptr %p,i64 %k)
  ret double %v
invalid:
  call void @exit(i32 1)
  unreachable
}

; Per output, keep all six endpoints but only two center ordinates.
; A two bit selector identifies the edge with interpolated midpoint.
@compact_data = internal global [7 x [8 x double]] zeroinitializer
@omitted = internal global [7 x i8] zeroinitializer

define internal double @midpoint_error(i64 %edge) {
  %p = getelementptr [3 x double],ptr @small_grid,i64 %edge
  %l = call double @value(ptr %p,i64 0)
  %c = call double @value(ptr %p,i64 1)
  %r = call double @value(ptr %p,i64 2)
  %sum = fadd double %l,%r
  %mid = fmul double %sum,0.5
  %delta = fsub double %c,%mid
  %v = call double @llvm.fabs.f64(double %delta)
  ret double %v
}

define internal void @allocate_knots(i64 %mode) {
entry:
  %fixed = icmp eq i64 %mode,54
  br label %outer
outer:
  %j = phi i64 [0,%entry],[%jn,%advance]
  %a = add i64 %j,7
  %b = add i64 %j,14
  %x = call double @midpoint_error(i64 %j)
  %y = call double @midpoint_error(i64 %a)
  %z = call double @midpoint_error(i64 %b)
  %left = fcmp ole double %x,%y
  %idx = select i1 %left,i64 0,i64 1
  %low = select i1 %left,double %x,double %y
  %right = fcmp olt double %z,%low
  %min = select i1 %right,i64 2,i64 %idx
  %skip = select i1 %fixed,i64 0,i64 %min
  %dst = getelementptr [8 x double],ptr @compact_data,i64 %j
  %sel = getelementptr i8,ptr @omitted,i64 %j
  %key = trunc i64 %skip to i8
  store i8 %key,ptr %sel
  br label %copy
copy:
  %i = phi i64 [0,%outer],[%next,%move]
  %k = phi i64 [6,%outer],[%kn,%move]
  %off = mul i64 %i,7
  %id = add i64 %off,%j
  %p = getelementptr [3 x double],ptr @small_grid,i64 %id
  %l = call double @value(ptr %p,i64 0)
  %r = call double @value(ptr %p,i64 2)
  %u = getelementptr double,ptr %dst,i64 %i
  %h = getelementptr double,ptr %u,i64 3
  store double %l,ptr %u
  store double %r,ptr %h
  %drop = icmp eq i64 %skip,%i
  br i1 %drop,label %move,label %center
center:
  %m = call double @value(ptr %p,i64 1)
  %q = getelementptr double,ptr %dst,i64 %k
  store double %m,ptr %q
  %inc = add i64 %k,1
  br label %move
move:
  %kn = phi i64 [%inc,%center],[%k,%copy]
  %next = add i64 %i,1
  %end = icmp eq i64 %next,3
  br i1 %end,label %advance,label %copy
advance:
  %jn = add i64 %j,1
  %done = icmp eq i64 %jn,7
  br i1 %done,label %exit,label %outer
exit:
  store double 56.0,ptr @reduced
  ret void
}

define internal double @read_compact(i64 %edge,i64 %k) {
  %j = urem i64 %edge,7
  %i = udiv i64 %edge,7
  %p = getelementptr [8 x double],ptr @compact_data,i64 %j
  %addr = getelementptr double,ptr %p,i64 %i
  %l = call double @value(ptr %addr,i64 0)
  %r = call double @value(ptr %addr,i64 3)
  %middle = icmp eq i64 %k,1
  br i1 %middle,label %center,label %side
side:
  %first = icmp eq i64 %k,0
  %v = select i1 %first,double %l,double %r
  ret double %v
center:
  %sel = getelementptr i8,ptr @omitted,i64 %j
  %small = load i8,ptr %sel
  %skip = zext i8 %small to i64
  %omit = icmp eq i64 %i,%skip
  br i1 %omit,label %linear,label %stored
linear:
  %sum = fadd double %l,%r
  %mid = fmul double %sum,0.5
  ret double %mid
stored:
  %after = icmp ugt i64 %i,%skip
  %offset = select i1 %after,i64 5,i64 6
  %idx = add i64 %i,%offset
  %out = call double @value(ptr %p,i64 %idx)
  ret double %out
}
