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
  br i1 %prune,label %init,label %exit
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
  br label %loop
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
