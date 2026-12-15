; Offline joint analysis by synthesis. The input metrics are full frame
; scores for the base and both KN41 renderers, in matched ordinal order.
@routeFmt = private constant [4 x i8] c"%lf\00"
@routeOrig = internal global [8192 x i16] zeroinitializer
@routeBase = internal global [8192 x i16] zeroinitializer
@routeTrial = internal global [8192 x i16] zeroinitializer
@routeWeights = internal global [99 x double] zeroinitializer

define internal double @route_score() {
  %x = alloca double
  %n = call i32 (ptr,...) @scanf(ptr @routeFmt,ptr %x)
  %got = icmp eq i32 %n,1
  call void @require(i1 %got)
  %v = load double,ptr %x
  %lo = fcmp oge double %v,0.0
  %hi = fcmp ole double %v,100.0
  %valid = and i1 %lo,%hi
  call void @require(i1 %valid)
  ret double %v
}
define internal double @route_margin(double %v,double %g) {
  %a = call double @route_score()
  %b = call double @route_score()
  %dv = fsub double %a,%v
  %dg = fsub double %b,%g
  %less = fcmp olt double %dv,%dg
  %weak = select i1 %less,double %dv,double %dg
  %same = fcmp oge double %weak,0.0
  %joint = fadd double %dv,%dg
  %score = select i1 %same,double %joint,double %weak
  ret double %score
}
define internal i64 @signed_sample(ptr %p,i64 %i) {
  %q = getelementptr i16,ptr %p,i64 %i
  %s = load i16,ptr %q
  %x = sext i16 %s to i64
  ret i64 %x
}
define internal i64 @route_audio(ptr %ref,ptr %base,ptr %trial,i64 %n) {
entry:
  %size = mul i64 %n,2
  call void @get_data(ptr %ref,ptr @routeOrig,i64 %size)
  call void @get_data(ptr %base,ptr @routeBase,i64 %size)
  call void @get_data(ptr %trial,ptr @routeTrial,i64 %size)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%sample]
  %sum = phi i64 [0,%entry],[%acc,%sample]
  %end = icmp eq i64 %i,%n
  br i1 %end,label %done,label %sample
sample:
  %x = call i64 @signed_sample(ptr @routeOrig,i64 %i)
  %a = call i64 @signed_sample(ptr @routeBase,i64 %i)
  %b = call i64 @signed_sample(ptr @routeTrial,i64 %i)
  %da = sub i64 %x,%a
  %db = sub i64 %x,%b
  %s = mul i64 %da,%da
  %t = mul i64 %db,%db
  %delta = sub i64 %t,%s
  %acc = add i64 %sum,%delta
  %next = add i64 %i,1
  br label %loop
done:
  ret i64 %sum
}

@price = internal global [303 x i64] zeroinitializer
@benefit = internal global [303 x double] zeroinitializer
; Remove the weakest combined gain per extra squared sample error first.
; Only positive costs compete. The unmodified decode is always feasible.
define internal void @route_balance(i64 %frames,i64 %total) {
entry:
  br label %budget
budget:
  %debt = phi i64 [%total,%entry],[%left,%remove]
  %ok = icmp sle i64 %debt,0
  br i1 %ok,label %done,label %search
search:
  %i = phi i64 [0,%budget],[%next,%search]
  %victim = phi i64 [0,%budget],[%idx,%search]
  %weakest = phi double [201.0,%budget],[%updated,%search]
  %p = getelementptr i64,ptr @price,i64 %i
  %x = load i64,ptr %p
  %eligible = icmp sgt i64 %x,0
  %d = select i1 %eligible,i64 %x,i64 1
  %cost = sitofp i64 %d to double
  %b = getelementptr double,ptr @benefit,i64 %i
  %margin = load double,ptr %b
  %ratio = fdiv double %margin,%cost
  %less = fcmp olt double %ratio,%weakest
  %pick = and i1 %less,%eligible
  %idx = select i1 %pick,i64 %i,i64 %victim
  %updated = select i1 %pick,double %ratio,double %weakest
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%frames
  br i1 %end,label %remove,label %search
remove:
  %q = getelementptr i64,ptr @price,i64 %idx
  %refund = load i64,ptr %q
  %valid = icmp sgt i64 %refund,0
  call void @require(i1 %valid)
  store i64 0,ptr %q
  %w = getelementptr i8,ptr @words,i64 %idx
  store i8 54,ptr %w
  %left = sub i64 %debt,%refund
  br label %budget
done:
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %args = icmp eq i32 %argc,6
  call void @require(i1 %args)
  %input = call ptr @open_arg(ptr %argv,i64 1,ptr @rbWave)
  call void @get_data(ptr %input,ptr @modelHeader,i64 16)
  %tag = load i32,ptr @modelHeader
  %area = load i32,ptr getelementptr (i32,ptr @modelHeader,i64 1)
  %count = load i32,ptr getelementptr (i32,ptr @modelHeader,i64 2)
  %channels = load i32,ptr getelementptr (i32,ptr @modelHeader,i64 3)
  %id = icmp eq i32 %tag,825511499
  %am = sub i32 %area,1
  %nm = sub i32 %count,1
  %sizeok = icmp ult i32 %am,8294400
  %lenok = icmp ult i32 %nm,303
  %chok = icmp ule i32 %channels,2
  call void @require(i1 %id)
  call void @require(i1 %sizeok)
  call void @require(i1 %lenok)
  call void @require(i1 %chok)
  %frames = zext i32 %count to i64
  %ch = zext i32 %channels to i64
  %extra = mul i64 %ch,18
  %elements = add i64 %extra,63
  %bytes = mul i64 %elements,8
  %length = mul i64 %frames,2
  call void @get_data(ptr %input,ptr @routeWeights,i64 %bytes)
  call void @check_knots(ptr @routeWeights,i64 %elements)
  call void @get_data(ptr %input,ptr @extent16,i64 %length)
  call void @get_data(ptr %input,ptr @words,i64 %frames)
  call void @end_file(ptr %input,i1 true)
  %ref = call ptr @open_arg(ptr %argv,i64 2,ptr @rbWave)
  %base = call ptr @open_arg(ptr %argv,i64 3,ptr @rbWave)
  %trial = call ptr @open_arg(ptr %argv,i64 4,ptr @rbWave)
  %silent = icmp eq i64 %ch,0
  %divisor = select i1 %silent,i64 1,i64 %ch
  br label %frame
frame:
  %i = phi i64 [0,%entry],[%next,%frame]
  %total = phi i64 [0,%entry],[%sum,%frame]
  %q = getelementptr i16,ptr @extent16,i64 %i
  %s = load i16,ptr %q
  %n = zext i16 %s to i64
  %zero = icmp eq i64 %n,0
  %match = icmp eq i1 %zero,%silent
  %rem = urem i64 %n,%divisor
  %even = icmp eq i64 %rem,0
  %fits = icmp ule i64 %n,8192
  call void @require(i1 %match)
  call void @require(i1 %even)
  call void @require(i1 %fits)
  %p = getelementptr i8,ptr @words,i64 %i
  %word = load i8,ptr %p
  %legal = icmp ult i8 %word,27
  call void @require(i1 %legal)
  %v = call double @route_score()
  %g = call double @route_score()
  %full = call double @route_margin(double %v,double %g)
  %ac = call double @route_margin(double %v,double %g)
  %prefer = fcmp oge double %ac,%full
  %best = select i1 %prefer,double %ac,double %full
  %gain = fcmp ogt double %best,0.0
  %audio = call i64 @route_audio(ptr %ref,ptr %base,ptr %trial,i64 %n)
  %neutral = fcmp oeq double %best,0.0
  %improves = icmp slt i64 %audio,0
  %free = and i1 %neutral,%improves
  %use = or i1 %gain,%free
  %cost = select i1 %use,i64 %audio,i64 0
  %sum = add i64 %total,%cost
  %pr = getelementptr i64,ptr @price,i64 %i
  %bn = getelementptr double,ptr @benefit,i64 %i
  store i64 %cost,ptr %pr
  store double %best,ptr %bn
  %offset = select i1 %prefer,i8 27,i8 0
  %joint = add i8 %word,%offset
  %code = select i1 %use,i8 %joint,i8 54
  store i8 %code,ptr %p
  %next = add i64 %i,1
  %last = icmp eq i64 %next,%frames
  br i1 %last,label %tail,label %frame
tail:
  %c = call i32 @getchar()
  %lf = icmp eq i32 %c,10
  %sp = icmp eq i32 %c,32
  %ws = or i1 %lf,%sp
  br i1 %ws,label %tail,label %finish
finish:
  %end = icmp eq i32 %c,-1
  call void @require(i1 %end)
  call void @end_file(ptr %ref,i1 true)
  call void @end_file(ptr %base,i1 true)
  call void @end_file(ptr %trial,i1 true)
  call void @route_balance(i64 %frames,i64 %sum)
  %outslot = getelementptr ptr,ptr %argv,i64 5
  %path = load ptr,ptr %outslot
  call void @model_distinct(ptr %path,ptr null)
  br label %protect
protect:
  %arg = phi i64 [1,%finish],[%after,%protect]
  %slot = getelementptr ptr,ptr %argv,i64 %arg
  %in = load ptr,ptr %slot
  call void @model_distinct(ptr %path,ptr %in)
  %after = add i64 %arg,1
  %checked = icmp eq i64 %after,5
  br i1 %checked,label %publish,label %protect
publish:
  %out = call ptr @begin_stage(ptr %path)
  store i32 842288715,ptr @modelHeader
  call void @stage_data(ptr %out,ptr @modelHeader,i64 16)
  call void @stage_data(ptr %out,ptr @routeWeights,i64 %bytes)
  call void @stage_data(ptr %out,ptr @extent16,i64 %length)
  call void @stage_data(ptr %out,ptr @words,i64 %frames)
  call void @publish_stage(ptr %out,ptr %path)
  ret i32 0
}
