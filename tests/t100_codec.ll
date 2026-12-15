; T100 carries quantized decoder weights, a gain selector per observation
; and a complete Q100 stream. The inner K10C hash binds the joint codes.
declare void @t100_fit(ptr,ptr,i64,i64,i64,ptr)
declare void @t100_apply(ptr,ptr,i64,i64,i64,ptr,i64,i64)
declare i32 @strcmp(ptr,ptr)
@obs = internal global [5454000 x float] zeroinitializer,align 64
@joint = internal global [126250 x i8] zeroinitializer,align 64
@words = internal alias [303 x i8],getelementptr(i8,ptr @joint,i64 9732)
@buf = internal global [126250 x i8] zeroinitializer,align 64
@weights = internal alias [31050 x i8],getelementptr(i8,ptr @buf,i64 8)
@gates = internal alias [303 x i8],getelementptr(i8,ptr @buf,i64 31058)
@inner = internal alias i8,getelementptr(i8,ptr @buf,i64 31361)
@tag = internal constant [4 x i8] c"T100"
@cold = internal constant [4 x i8] c"Q100"
@fit = internal constant [4 x i8] c"fit\00"
@apply = internal constant [6 x i8] c"apply\00"
@extract = internal constant [8 x i8] c"extract\00"
@guard = internal constant [6 x i8] c"guard\00"

define internal i64 @read_checked(ptr %argv,i64 %arg,ptr %dest,i64 %cap,i64 %min) {
  %f = call ptr @open(ptr %argv,i64 %arg,ptr @rb)
  %len = call i64 @fread(ptr %dest,i64 1,i64 %cap,ptr %f)
  call void @finish(ptr %f,i1 true)
  %room = icmp uge i64 %len,%min
  call void @require(i1 %room)
  %pos = sub i64 %len,4
  %tail = getelementptr i8,ptr %dest,i64 %pos
  %expected = load i32,ptr %tail,align 1
  %actual = call i32 @aaa_checksum32(ptr %dest,i64 %pos)
  %intact = icmp eq i32 %expected,%actual
  call void @require(i1 %intact)
  ret i64 %len
}

define internal i64 @get(i64 %i) {
  %p = getelementptr i32,ptr @joint,i64 %i
  %x = load i32,ptr %p
  %v = zext i32 %x to i64
  ret i64 %v
}

define internal void @command(ptr %cmd,ptr %want) {
  %match = call i32 @strcmp(ptr %cmd,ptr %want)
  %ok = icmp eq i32 %match,0
  call void @require(i1 %ok)
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %a = icmp uge i32 %argc,3
  %b = icmp ule i32 %argc,6
  %ok = and i1 %a,%b
  call void @require(i1 %ok)
  %cmd = call ptr @arg(ptr %argv,i64 1)
  %out = call ptr @stdout_file()
  %magic = load i32,ptr @tag,align 1
  %enc = icmp eq i32 %argc,6
  br i1 %enc,label %new,label %old
new:
  call void @command(ptr %cmd,ptr @fit)
  %size = call i64 @read_checked(ptr %argv,i64 2,ptr @inner,i64 94885,i64 17)
  store i32 %magic,ptr @buf
  br label %header
old:
  %bytes = call i64 @read_checked(ptr %argv,i64 2,ptr @buf,i64 126250,i64 31382)
  %present = load i32,ptr @buf
  %valid = icmp eq i32 %magic,%present
  call void @require(i1 %valid)
  %innerlen = sub i64 %bytes,31365
  br label %header
header:
  %span = phi i64 [%size,%new],[%innerlen,%old]
  %actual = load i32,ptr @inner,align 1
  %q = load i32,ptr @cold,align 1
  %same = icmp eq i32 %actual,%q
  call void @require(i1 %same)
  %only = icmp eq i32 %argc,3
  br i1 %only,label %unwrap,label %state
unwrap:
  call void @command(ptr %cmd,ptr @extract)
  call void @write_exact(ptr %out,ptr @inner,i64 %span)
  br label %exit
state:
  %len = call i64 @read_checked(ptr %argv,i64 3,ptr @joint,i64 126250,i64 10421)
  %key = call i64 @get(i64 0)
  %known = icmp eq i64 %key,1127231819
  call void @require(i1 %known)
  %end = sub i64 %len,4
  %pos = getelementptr i8,ptr @joint,i64 %end
  %hash = load i32,ptr %pos,align 1
  %binding = getelementptr i8,ptr @buf,i64 4
  %w = call i64 @get(i64 4)
  %h = call i64 @get(i64 5)
  %n = call i64 @get(i64 9)
  call void @geometry(i64 %w,i64 %h,i64 %n)
  %pay = add i64 %span,31365
  %upper = mul i64 %n,1250
  %rate = mul i64 %pay,3
  %fits = icmp ule i64 %rate,%upper
  call void @require(i1 %fits)
  br i1 %enc,label %train,label %verify
train:
  store i32 %hash,ptr %binding
  %f = call ptr @open(ptr %argv,i64 4,ptr @rb)
  call void @read_exact(ptr %f,ptr @obs,i64 21816000)
  call void @finish(ptr %f,i1 true)
  %s = call ptr @arg(ptr %argv,i64 5)
  %gain = call i64 @decimal(ptr %s)
  %range = icmp ule i64 %gain,4
  call void @require(i1 %range)
  %val = trunc i64 %gain to i8
  call void @llvm.memset.p0.i64(ptr @gates,i8 %val,i64 %n,i1 false)
  call void @t100_fit(ptr @obs,ptr @words,i64 %w,i64 %h,i64 %n,ptr @weights)
  br label %emit
verify:
  %expected = load i32,ptr %binding
  %bound = icmp eq i32 %hash,%expected
  call void @require(i1 %bound)
  br label %validate
validate:
  %i = phi i64 [0,%verify],[%next,%validate]
  %p = getelementptr i8,ptr @gates,i64 %i
  %g = load i8,ptr %p
  %real = icmp ult i64 %i,%n
  %max = select i1 %real,i8 4,i8 0
  %good = icmp ule i8 %g,%max
  call void @require(i1 %good)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,303
  br i1 %done,label %dispatch,label %validate
dispatch:
  %select = icmp eq i32 %argc,5
  br i1 %select,label %choose,label %render
choose:
  call void @command(ptr %cmd,ptr @guard)
  %scores = call ptr @open(ptr %argv,i64 4,ptr @rb)
  call void @route(ptr %scores,i64 %n)
  call void @finish(ptr %scores,i1 true)
  br label %emit
render:
  call void @command(ptr %cmd,ptr @apply)
  %base = call ptr @fdopen(i32 0,ptr @rb)
  %opened = icmp ne ptr %base,null
  call void @require(i1 %opened)
  %area = mul i64 %w,%h
  %rgb = mul i64 %area,3
  br label %loop
loop:
  %j = phi i64 [0,%render],[%inc,%advance]
  call void @read_exact(ptr %base,ptr @plane,i64 %rgb)
  %gate = getelementptr i8,ptr @gates,i64 %j
  %v = load i8,ptr %gate
  %mode = zext i8 %v to i64
  %skip = icmp eq i8 %v,0
  br i1 %skip,label %advance,label %run
run:
  call void @t100_apply(ptr @plane,ptr @words,i64 %w,i64 %h,i64 %n,ptr @weights,i64 %j,i64 %mode)
  br label %advance
advance:
  call void @write_exact(ptr %out,ptr @plane,i64 %rgb)
  %inc = add i64 %j,1
  %last = icmp eq i64 %inc,%n
  br i1 %last,label %close,label %loop
close:
  call void @finish(ptr %base,i1 true)
  br label %exit
emit:
  %stop = sub i64 %pay,4
  %digest = call i32 @aaa_checksum32(ptr @buf,i64 %stop)
  %tail = getelementptr i8,ptr @buf,i64 %stop
  store i32 %digest,ptr %tail,align 1
  call void @write_exact(ptr %out,ptr @buf,i64 %pay)
  br label %exit
exit:
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
declare i32 @fscanf(ptr,ptr,...)
@fmt = internal constant [5 x i8] c"%lf \00"

define internal double @metric(ptr %fp,double %lo,double %hi) {
  %v = alloca double
  %n = call i32 (ptr,ptr,...) @fscanf(ptr %fp,ptr @fmt,ptr %v)
  %ok = icmp eq i32 %n,1
  call void @require(i1 %ok)
  %x = load double,ptr %v
  %low = fcmp oge double %x,%lo
  %high = fcmp ole double %x,%hi
  %good = and i1 %low,%high
  call void @require(i1 %good)
  ret double %x
}

; The first row is always the unchanged joint reconstruction. Never
; trade a loss on one metric for a gain on another against that row.
define internal void @route(ptr %table,i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %frame = uitofp i64 %i to double
  call double @metric(ptr %table,double %frame,double %frame)
  %v = call double @metric(ptr %table,double 0.0,double 100.0)
  %g = call double @metric(ptr %table,double 0.0,double 100.0)
  %m = call double @metric(ptr %table,double 0.0,double 65025.0)
  %s = call double @metric(ptr %table,double -1.0,double 1.0)
  %prior = fadd double %v,%g
  br label %trial
trial:
  %mode = phi i8 [1,%loop],[%more,%trial]
  %best = phi double [%prior,%loop],[%score,%trial]
  %pick = phi i8 [0,%loop],[%chosen,%trial]
  call double @metric(ptr %table,double %frame,double %frame)
  %vv = call double @metric(ptr %table,double 0.0,double 100.0)
  %gg = call double @metric(ptr %table,double 0.0,double 100.0)
  %mm = call double @metric(ptr %table,double 0.0,double 65025.0)
  %ss = call double @metric(ptr %table,double -1.0,double 1.0)
  %vok = fcmp oge double %vv,%v
  %gok = fcmp oge double %gg,%g
  %mok = fcmp ole double %mm,%m
  %sok = fcmp oge double %ss,%s
  %perceptual = and i1 %vok,%gok
  %rgb = and i1 %mok,%sok
  %all = and i1 %perceptual,%rgb
  %after = fadd double %vv,%gg
  %improved = fcmp ogt double %after,%best
  %use = and i1 %all,%improved
  %score = select i1 %use,double %after,double %best
  %chosen = select i1 %use,i8 %mode,i8 %pick
  %more = shl i8 %mode,1
  %end = icmp eq i8 %mode,4
  br i1 %end,label %advance,label %trial
advance:
  %p = getelementptr i8,ptr @gates,i64 %i
  store i8 %chosen,ptr %p
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %exit,label %loop
exit:
  ret void
}
