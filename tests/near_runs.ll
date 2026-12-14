; Compare every time offset of two full frame latent trajectories.
; A candidate must meet the threshold at each step of a contiguous run.
@a = internal global [4096 x <6 x double>] zeroinitializer,align 64
@b = internal global [4096 x <6 x double>] zeroinitializer,align 64
@read = private constant [19 x i8] c"%lf%lf%lf%lf%lf%lf\00"
@line = private constant [15 x i8] c"%d\09%d\09%d\09%.9g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare i32 @getchar()
declare i32 @atoi(ptr)
declare double @llvm.vector.reduce.fadd.v6f64(double,<6 x double>)
declare double @llvm.sqrt.f64(double)
declare double @llvm.maximum.f64(double,double)

define internal i1 @load_rows(ptr %dest,i32 %count) {
entry:
  %u = sub i32 %count,1
  %ok = icmp ult i32 %u,4096
  br i1 %ok,label %row,label %bad
row:
  %i = phi i32 [0,%entry],[%inc,%next]
  %p = getelementptr <6 x double>,ptr %dest,i32 %i
  %p1 = getelementptr double,ptr %p,i32 1
  %p2 = getelementptr double,ptr %p,i32 2
  %p3 = getelementptr double,ptr %p,i32 3
  %p4 = getelementptr double,ptr %p,i32 4
  %p5 = getelementptr double,ptr %p,i32 5
  %n = call i32 (ptr,...) @scanf(ptr @read,ptr %p,ptr %p1,ptr %p2,ptr %p3,ptr %p4,ptr %p5)
  %full = icmp eq i32 %n,6
  %x = load <6 x double>,ptr %p
  %s = fmul <6 x double> %x,%x
  %d = call double @llvm.vector.reduce.fadd.v6f64(double 0.0,<6 x double> %s)
  %finite = fcmp ole double %d,6.0
  %good = and i1 %full,%finite
  br i1 %good,label %next,label %bad
next:
  %inc = add i32 %i,1
  %stop = icmp eq i32 %inc,%count
  br i1 %stop,label %done,label %row
done:
  ret i1 true
bad:
  ret i1 false
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %argcok = icmp eq i32 %argc,3
  br i1 %argcok,label %args,label %bad
args:
  %u = getelementptr ptr,ptr %argv,i32 1
  %v = getelementptr ptr,ptr %argv,i32 2
  %x = load ptr,ptr %u
  %y = load ptr,ptr %v
  %na = call i32 @atoi(ptr %x)
  %nb = call i32 @atoi(ptr %y)
  %va = call i1 @load_rows(ptr @a,i32 %na)
  %vb = call i1 @load_rows(ptr @b,i32 %nb)
  %loaded = and i1 %va,%vb
  %ch = call i32 @getchar()
  %lf = icmp eq i32 %ch,10
  %e = call i32 @getchar()
  %eof = icmp eq i32 %e,-1
  %clean = and i1 %lf,%eof
  %ok = and i1 %clean,%loaded
  %start = sub i32 1,%na
  br i1 %ok,label %offset,label %bad
offset:
  %k = phi i32 [%start,%args],[%kn,%more]
  %neg = icmp slt i32 %k,0
  %rev = sub i32 0,%k
  %ia = select i1 %neg,i32 %rev,i32 0
  %ib = select i1 %neg,i32 0,i32 %k
  br label %pair
pair:
  %i = phi i32 [%ia,%offset],[%in,%advance]
  %j = phi i32 [%ib,%offset],[%jn,%advance]
  %prior = phi i32 [0,%offset],[%run,%advance]
  %old = phi double [0.0,%offset],[%worst,%advance]
  %p = getelementptr <6 x double>,ptr @a,i32 %i
  %q = getelementptr <6 x double>,ptr @b,i32 %j
  %a = load <6 x double>,ptr %p
  %b = load <6 x double>,ptr %q
  %diff = fsub <6 x double> %a,%b
  %sq = fmul <6 x double> %diff,%diff
  %sum = call double @llvm.vector.reduce.fadd.v6f64(double 0.0,<6 x double> %sq)
  %mse = fdiv double %sum,6.0
  %near = fcmp ole double %mse,0x3ED0000000000000
  %n = add i32 %prior,1
  %run = select i1 %near,i32 %n,i32 0
  %high = call double @llvm.maximum.f64(double %old,double %mse)
  %worst = select i1 %near,double %high,double 0.0
  %in = add i32 %i,1
  %jn = add i32 %j,1
  %ea = icmp eq i32 %in,%na
  %eb = icmp eq i32 %jn,%nb
  %end = or i1 %ea,%eb
  %miss = xor i1 %near,true
  %closed = or i1 %miss,%end
  %length = select i1 %near,i32 %run,i32 %prior
  %long = icmp uge i32 %length,8
  %emit = and i1 %closed,%long
  br i1 %emit,label %report,label %advance
report:
  %after = select i1 %near,i32 %in,i32 %i
  %left = sub i32 %after,%length
  %right = add i32 %left,%k
  %peak = select i1 %near,double %worst,double %old
  %rms = call double @llvm.sqrt.f64(double %peak)
  call i32 (ptr,...) @printf(ptr @line,i32 %left,i32 %right,i32 %length,double %rms)
  br label %advance
advance:
  br i1 %end,label %more,label %pair
more:
  %kn = add i32 %k,1
  %done = icmp eq i32 %kn,%nb
  br i1 %done,label %finish,label %offset
finish:
  ret i32 0
bad:
  ret i32 1
}
