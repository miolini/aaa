@probeInput = internal global [3 x double] [double 3.8125,double 4.09375,double 4.21875]
@probeSeed = internal constant [3 x double] [double -0.5,double 0.75,double 1.25]
@probeDX = internal global [3 x double] zeroinitializer

define internal double @lift_probe(i1 %inv,i1 %back) {
  %x = alloca [3 x double]
  call void @llvm.memcpy.p0.p0.i64(ptr %x,ptr @probeInput,i64 24,i1 false)
  call void @lift(ptr %x,ptr null,i1 %inv,i1 false)
  %a = load double,ptr %x
  %b = call double @value(ptr %x,i64 1)
  %c = call double @value(ptr %x,i64 2)
  %p = fmul double %a,-0.5
  %q = fmul double %b,0.75
  %r = fmul double %c,1.25
  %pq = fadd double %p,%q
  %value = fadd double %pq,%r
  br i1 %back,label %grad,label %done
grad:
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @probeDX,ptr @probeSeed,i64 24,i1 false)
  call void @lift(ptr %x,ptr @probeDX,i1 %inv,i1 true)
  br label %done
done:
  ret double %value
}

define internal i1 @lift_check(i1 %inv) {
entry:
  %orig = call double @lift_probe(i1 %inv,i1 true)
  br label %loop
loop:
  %k = phi i64 [0,%entry],[%n,%next]
  %input = icmp ult i64 %k,3
  %param = add i64 %k,465
  %idx = select i1 %input,i64 %k,i64 %param
  %vars = select i1 %input,ptr @probeInput,ptr @theta
  %der = select i1 %input,ptr @probeDX,ptr @adj
  %df = call double @value(ptr %der,i64 %idx)
  %p = getelementptr double,ptr %vars,i64 %idx
  %x = load double,ptr %p
  %a = fadd double %x,0x3EB0000000000000
  %b = fsub double %x,0x3EB0000000000000
  store double %a,ptr %p
  %plus = call double @lift_probe(i1 %inv,i1 false)
  store double %b,ptr %p
  %minus = call double @lift_probe(i1 %inv,i1 false)
  store double %x,ptr %p
  %gap = fsub double %plus,%minus
  %num = fmul double %gap,524288.0
  %diff = fsub double %df,%num
  %abs = call double @llvm.fabs.f64(double %diff)
  %ok = fcmp olt double %abs,1.0e-7
  br i1 %ok,label %next,label %fail
next:
  %n = add i64 %k,1
  %end = icmp eq i64 %n,39
  br i1 %end,label %pass,label %loop
fail:
  ret i1 false
pass:
  ret i1 true
}

define i32 @main() {
entry:
  store i64 504,ptr @width
  call void @seed()
  %v = alloca [3 x double]
  %ref = alloca [3 x double]
  br label %mode
mode:
  %m = phi i64 [77,%entry],[%mn,%advance]
  store i64 %m,ptr @waveMode
  store i64 1,ptr @cycle
  %forward = call i1 @lift_check(i1 false)
  %inverse = call i1 @lift_check(i1 true)
  %both = and i1 %forward,%inverse
  br i1 %both,label %word,label %fail
word:
  %w = phi i8 [0,%mode],[%wn,%next]
  call void @unpack(i8 %w,ptr %ref,double 0.25)
  call void @llvm.memcpy.p0.p0.i64(ptr %v,ptr %ref,i64 24,i1 false)
  call void @lift(ptr %v,ptr null,i1 true,i1 false)
  call void @lift(ptr %v,ptr null,i1 false,i1 false)
  br label %check
check:
  %i = phi i64 [0,%word],[%inc,%good]
  %a = call double @value(ptr %ref,i64 %i)
  %b = call double @value(ptr %v,i64 %i)
  %d = fsub double %a,%b
  %err = call double @llvm.fabs.f64(double %d)
  %ok = fcmp olt double %err,1.0e-12
  br i1 %ok,label %good,label %fail
good:
  %inc = add i64 %i,1
  %last = icmp eq i64 %inc,3
  br i1 %last,label %next,label %check
next:
  %wn = add i8 %w,1
  %done = icmp eq i8 %wn,27
  br i1 %done,label %advance,label %word
advance:
  %mn = add i64 %m,1
  %final = icmp eq i64 %m,88
  br i1 %final,label %pass,label %mode
pass:
  call void @llvm.memset.p0.i64(ptr @theta,i8 0,i64 4096,i1 false)
  store double 0.5,ptr getelementptr (double,ptr @rows,i64 8)
  store double 0.125,ptr getelementptr (double,ptr @rows,i64 2)
  call void @start_joint(i64 82,i64 2)
  %red = call double @value(ptr @theta,i64 116)
  %pcm = call double @value(ptr @theta,i64 162)
  %rok = fcmp oeq double %red,0.25
  %pok = fcmp oeq double %pcm,-0.0625
  %initok = and i1 %rok,%pok
  br i1 %initok,label %limits,label %fail
limits:
  %cold = call double @warm_step(i64 83,i64 0,double 0.0,double 8.0)
  %hot = call double @warm_step(i64 83,i64 108,double 4.0,double 8.0)
  %moment = call double @value(ptr @warm,i64 108)
  %zero = fcmp oeq double %cold,0.0
  %finite = fcmp olt double %hot,2.0
  %right = fcmp oeq double %moment,0.03125
  %bothok = and i1 %zero,%finite
  %passwarm = and i1 %bothok,%right
  br i1 %passwarm,label %bounds,label %fail
bounds:
  store double 0.5,ptr getelementptr (double,ptr @warm,i64 467)
  store double 1.0,ptr getelementptr (double,ptr @warm,i64 297)
  call void @reload_prior(i64 84)
  %left = call double @value(ptr @warm,i64 108)
  %rightmost = call double @value(ptr @warm,i64 467)
  %gap = call double @value(ptr @warm,i64 297)
  %aok = fcmp oeq double %left,0.03125
  %bok = fcmp oeq double %rightmost,0.5
  %cok = fcmp oeq double %gap,0.0
  %ab = and i1 %aok,%bok
  %abc = and i1 %ab,%cok
  br i1 %abc,label %projection,label %fail
projection:
  %obs = alloca [4 x double]
  store [4 x double] [double 2.0,double 4.0,double 5.0,double 10.0],ptr %obs
  call void @sync_inputs(ptr %obs,i64 3,i64 86)
  %untouched = load double,ptr %obs
  call void @sync_inputs(ptr %obs,i64 4,i64 86)
  %scaled = load double,ptr %obs
  %peak = call double @value(ptr %obs,i64 3)
  %uok = fcmp oeq double %untouched,2.0
  %sok = fcmp oeq double %scaled,1.0
  %peakok = fcmp oeq double %peak,5.0
  %pair = and i1 %sok,%peakok
  %sync = and i1 %pair,%uok
  br i1 %sync,label %project,label %fail
project:
  store i64 87,ptr @waveMode
  call void @calibrate_ranges(i64 87,i64 1)
  %y = alloca [7 x double]
  %dy = alloca [7 x double]
  store [7 x double] zeroinitializer,ptr %y
  store [7 x double] zeroinitializer,ptr %dy
  %rad = load double,ptr @offsetRanges
  store double %rad,ptr %y
  store double 1.0,ptr %dy
  call void @bounded_offsets(ptr %y,ptr null,i64 7,i1 false)
  call void @bounded_offsets(ptr %y,ptr %dy,i64 7,i1 true)
  %out = load double,ptr %y
  %grad = load double,ptr %dy
  %half = fmul double %rad,0.5
  %valok = fcmp oeq double %out,%half
  %gradok = fcmp oeq double %grad,0.25
  %validrange = and i1 %valok,%gradok
  br i1 %validrange,label %cap,label %fail
cap:
  %reject = call i1 @keep_check(double 1.0,double 1.0,double 2.0,double 1.02,double 1.0)
  %replace = call i1 @keep_check(double 1.0,double 1.02,double 1.0,double 1.0,double 2.0)
  %retainOk = icmp ult i1 %reject,%replace
  br i1 %retainOk,label %tests,label %fail
tests:
  %pos = call double @project_lift(i64 81,i64 468,double 1.0)
  %neg = call double @project_lift(i64 81,i64 485,double -1.0)
  %free = call double @project_lift(i64 81,i64 467,double 1.0)
  %posok = fcmp oeq double %pos,0.00390625
  %negok = fcmp oeq double %neg,-0.00390625
  %freeok = fcmp oeq double %free,1.0
  %bounded = and i1 %posok,%negok
  %valid = and i1 %bounded,%freeok
  %rc = select i1 %valid,i32 0,i32 1
  ret i32 %rc
fail:
  ret i32 1
}
