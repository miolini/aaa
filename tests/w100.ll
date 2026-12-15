; Full duration fit or replay of a W100 or V100 edge bank. On the wire the
; entire vector is E100(kind || edge bank || original joint latent state).
declare void @w_sum(ptr,ptr,i64,ptr)
declare void @w_edges(ptr,ptr,ptr,i64,i64,i64,i64,i64,i64,i64,i64,ptr,ptr,ptr,i1,i1,ptr,ptr)
declare void @v_frame(ptr,ptr,ptr,ptr,i64,i64,i64,i1,i64,ptr)
; Native geometry bounds 3 channels * 303 frames * 256 levels.
@hits = internal global [232704 x i32] zeroinitializer,align 64
@totals = internal global [232704 x i32] zeroinitializer,align 64
@tonecmd = private constant [5 x i8] c"tone\00"
declare void @w_apply(ptr,ptr,i64,i64,i64)
declare i32 @strcmp(ptr,ptr)
@training = private constant [4 x i8] c"fit\00"
@inference = private constant [6 x i8] c"apply\00"
@unpacking = private constant [6 x i8] c"split\00"
@header = internal global [9 x i32] [i32 808464727,i32 0,i32 0,i32 0,i32 0,i32 0,i32 0,i32 0,i32 0],align 8
@truth = internal global [24883200 x i8] zeroinitializer,align 64
@error_sum = internal global [24883200 x float] zeroinitializer,align 64
@prediction = internal global [24883200 x i16] zeroinitializer,align 64
@codes = internal global [3145728 x i8] zeroinitializer,align 64
@params = internal global [1048576 x float] zeroinitializer,align 64
@gradient = internal global [1048576 x float] zeroinitializer,align 64
@norms = internal global [1048576 x float] zeroinitializer,align 64

define internal i64 @field(i64 %idx) {
  %p = getelementptr i32,ptr @header,i64 %idx
  %a = load i32,ptr %p
  %v = zext i32 %a to i64
  ret i64 %v
}

define internal void @save(ptr %out,i64 %size) {
  call void @write_exact(ptr %out,ptr @header,i64 36)
  call void @write_exact(ptr %out,ptr @codes,i64 %size)
  ret void
}


; Require decimal controls. A misspelled gain must not silently select 0.
define internal i64 @number(ptr %text) {
entry:
  %ch = load i8,ptr %text
  %present = icmp ne i8 %ch,0
  call void @require(i1 %present)
  br label %loop
loop:
  %p = phi ptr [%text,%entry],[%next,%loop]
  %a = phi i64 [0,%entry],[%value,%loop]
  %v = load i8,ptr %p
  %digit = sub i8 %v,48
  %ok = icmp ult i8 %digit,10
  call void @require(i1 %ok)
  %d = zext i8 %digit to i64
  %t = mul i64 %a,10
  %value = add i64 %t,%d
  %fits = icmp ule i64 %value,3840
  call void @require(i1 %fits)
  %next = getelementptr i8,ptr %p,i64 1
  %c = load i8,ptr %next
  %end = icmp eq i8 %c,0
  br i1 %end,label %finish,label %loop
finish:
  ret i64 %value
}

; Match W100 to the embedded decoder before releasing either half.
; Decoder specific validation and checksums still run in the reader.
define internal void @crosscheck(i32 %tag,i64 %size,i64 %w,i64 %h,i64 %n) {
  %room = icmp uge i64 %size,48
  call void @require(i1 %room)
  %magic = load i32,ptr @plane
  %k = icmp eq i32 %tag,75
  %j = icmp eq i32 %tag,74
  %isj = icmp eq i32 %magic,808464714
  %isk = icmp eq i32 %magic,808464715
  %color = icmp eq i32 %magic,1127231819
  %anyk = or i1 %isk,%color
  %correct = select i1 %k,i1 %anyk,i1 %isj
  call void @require(i1 %correct)
  %wi = select i1 %k,i64 4,i64 1
  %hi = add i64 %wi,1
  %ni = select i1 %k,i64 9,i64 3
  %wp = getelementptr i32,ptr @plane,i64 %wi
  %hp = getelementptr i32,ptr @plane,i64 %hi
  %np = getelementptr i32,ptr @plane,i64 %ni
  %wa = load i32,ptr %wp
  %ha = load i32,ptr %hp
  %na = load i32,ptr %np
  %ww = zext i32 %wa to i64
  %hh = zext i32 %ha to i64
  %nn = zext i32 %na to i64
  %wc = icmp eq i64 %ww,%w
  %hc = icmp eq i64 %hh,%h
  %nc = icmp eq i64 %nn,%n
  call void @require(i1 %wc)
  call void @require(i1 %hc)
  call void @require(i1 %nc)
  %kb = icmp ugt i64 %size,26423
  %poses = mul i64 %n,6
  %plain = add i64 %poses,122526
  %jb = icmp eq i64 %size,%plain
  %bank = mul i64 %n,142
  %base = add i64 %plain,%bank
  %ext = sub i64 %size,%base
  %none = icmp eq i64 %ext,0
  %more = sub i64 %ext,11910
  %atmost = icmp ule i64 %more,126000
  %rest = urem i64 %more,25200
  %exact = icmp eq i64 %rest,0
  %layers = and i1 %atmost,%exact
  %ub = or i1 %none,%layers
  %ju = select i1 %j,i1 %jb,i1 %ub
  %length = select i1 %k,i1 %kb,i1 %ju
  call void @require(i1 %length)
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
  %min = icmp sge i32 %argc,3
  call void @require(i1 %min)
  %cmd = call ptr @arg(ptr %argv,i64 1)
  %a = call i32 @strcmp(ptr %cmd,ptr @training)
  %b = call i32 @strcmp(ptr %cmd,ptr @inference)
  %d = call i32 @strcmp(ptr %cmd,ptr @unpacking)
  %static = icmp eq i32 %a,0
  %vfit = call i32 @strcmp(ptr %cmd,ptr @tonecmd)
  %dynamic = icmp eq i32 %vfit,0
  %fit = or i1 %static,%dynamic
  %id = select i1 %dynamic,i32 808464726,i32 808464727
  store i32 %id,ptr @header
  %apply = icmp eq i32 %b,0
  %split = icmp eq i32 %d,0
  %known = or i1 %split,%apply
  %ok = or i1 %known,%fit
  call void @require(i1 %ok)
  %r = select i1 %split,i32 4,i32 3
  %want = select i1 %fit,i32 13,i32 %r
  %valid = icmp eq i32 %argc,%want
  call void @require(i1 %valid)
  %out = call ptr @fdopen(i32 1,ptr @wb)
  %good = icmp ne ptr %out,null
  call void @require(i1 %good)
  br i1 %fit,label %init,label %load
init:
  %i = phi i64 [1,%0],[%next,%init]
  %next = add i64 %i,1
  %str = call ptr @arg(ptr %argv,i64 %next)
  %v = call i64 @number(ptr %str)
  %word = trunc i64 %v to i32
  %p = getelementptr i32,ptr @header,i64 %i
  store i32 %word,ptr %p
  %more = icmp ult i64 %next,9
  br i1 %more,label %init,label %regularize
regularize:
  %value = call ptr @arg(ptr %argv,i64 10)
  %ratio = call i64 @number(ptr %value)
  %diff = sub i64 %ratio,16
  %reasonable = icmp ule i64 %diff,1008
  call void @require(i1 %reasonable)
  br label %shape
load:
  %fp = call ptr @open(ptr %argv,i64 2,ptr @rb)
  br i1 %split,label %tag,label %read
tag:
  %kind = call i32 @fgetc(ptr %fp)
  %k1 = icmp eq i32 %kind,75
  %k2 = icmp eq i32 %kind,74
  %k3 = icmp eq i32 %kind,85
  %kj = or i1 %k1,%k2
  %legal = or i1 %kj,%k3
  call void @require(i1 %legal)
  br label %read
read:
  %tagword = phi i32 [0,%load],[%kind,%tag]
  call void @read_exact(ptr %fp,ptr @header,i64 36)
  %magic = call i64 @field(i64 0)
  %wm = icmp eq i64 %magic,808464727
  %vm = icmp eq i64 %magic,808464726
  %recognized = or i1 %wm,%vm
  call void @require(i1 %recognized)
  br label %shape
shape:
  %tone = phi i1 [%dynamic,%regularize],[%vm,%read]
  %format = phi i32 [0,%regularize],[%tagword,%read]
  %file = phi ptr [null,%regularize],[%fp,%read]
  %reg = phi i64 [%ratio,%regularize],[16,%read]
  %w = call i64 @field(i64 1)
  %h = call i64 @field(i64 2)
  %n = call i64 @field(i64 3)
  call void @benchmark_geometry(i64 %w,i64 %h,i64 %n,i64 0)
  %nx = call i64 @field(i64 4)
  %ny = call i64 @field(i64 5)
  %planes = call i64 @field(i64 6)
  %step = call i64 @field(i64 7)
  %gain = call i64 @field(i64 8)
  %gok = icmp ule i64 %gain,64
  call void @require(i1 %gok)
  %xa = icmp uge i64 %nx,2
  %xb = icmp ule i64 %nx,%w
  %ya = icmp uge i64 %ny,2
  %yb = icmp ule i64 %ny,%h
  %xok = and i1 %xa,%xb
  %yok = and i1 %ya,%yb
  %both = and i1 %xok,%yok
  call void @require(i1 %both)
  %one = icmp eq i64 %planes,1
  %three = icmp eq i64 %planes,3
  %normal = or i1 %one,%three
  %bins = icmp ule i64 %nx,256
  %times = icmp ule i64 %ny,%n
  %dims = and i1 %bins,%times
  %validtone = and i1 %dims,%three
  %pok = select i1 %tone,i1 %validtone,i1 %normal
  %width = select i1 %tone,i64 256,i64 %w
  %height = select i1 %tone,i64 %n,i64 %h
  %count = select i1 %tone,i64 1,i64 %n
  call void @require(i1 %pok)
  %s = sub i64 %step,1
  %sok = icmp ult i64 %s,128
  call void @require(i1 %sok)
  %len = mul i64 %nx,%ny
  %bound = icmp ule i64 %len,1048576
  call void @require(i1 %bound)
  %size = mul i64 %len,%planes
  %area = mul i64 %w,%h
  %bytes = mul i64 %area,3
  br i1 %fit,label %inputs,label %restore
restore:
  call void @read_exact(ptr %file,ptr @codes,i64 %size)
  br i1 %split,label %extract,label %replay
extract:
  %raw = call i64 @fread(ptr @plane,i64 1,i64 16777216,ptr %file)
  call void @finish(ptr %file,i1 true)
  call void @crosscheck(i32 %format,i64 %raw,i64 %w,i64 %h,i64 %n)
  %weights = call ptr @open(ptr %argv,i64 3,ptr @wb)
  call void @save(ptr %weights,i64 %size)
  call void @finish(ptr %weights,i1 false)
  call void @write_exact(ptr %out,ptr @plane,i64 %raw)
  br label %done
replay:
  call void @finish(ptr %file,i1 true)
  %pipe = call ptr @fdopen(i32 0,ptr @rb)
  %live = icmp ne ptr %pipe,null
  call void @require(i1 %live)
  call void @w_edges(ptr @error_sum,ptr @prediction,ptr @codes,i64 %width,i64 %height,i64 %count,i64 %nx,i64 %ny,i64 %planes,i64 %step,i64 %reg,ptr @params,ptr @gradient,ptr @norms,i1 false,i1 %tone,ptr @hits,ptr @totals)
  br label %frame
inputs:
  %ref = call ptr @open(ptr %argv,i64 11,ptr @rb)
  %base = call ptr @open(ptr %argv,i64 12,ptr @rb)
  br label %frame
frame:
  %src = phi ptr [%ref,%inputs],[null,%replay],[%src,%advance]
  %in = phi ptr [%base,%inputs],[%pipe,%replay],[%in,%advance]
  %t = phi i64 [0,%inputs],[0,%replay],[%t1,%advance]
  call void @read_exact(ptr %in,ptr @plane,i64 %bytes)
  br i1 %fit,label %observe,label %emit
observe:
  call void @read_exact(ptr %src,ptr @truth,i64 %bytes)
  br i1 %tone,label %accumulate,label %spatial
accumulate:
  call void @v_frame(ptr @truth,ptr @plane,ptr @hits,ptr @prediction,i64 %area,i64 %t,i64 %n,i1 true,i64 %gain,ptr @totals)
  br label %advance
spatial:
  call void @w_sum(ptr @truth,ptr @plane,i64 %bytes,ptr @error_sum)
  br label %advance
emit:
  br i1 %tone,label %activation,label %fixed
activation:
  call void @v_frame(ptr @truth,ptr @plane,ptr @hits,ptr @prediction,i64 %area,i64 %t,i64 %n,i1 false,i64 %gain,ptr @totals)
  br label %write
fixed:
  call void @w_apply(ptr @plane,ptr @prediction,i64 %area,i64 %planes,i64 %gain)
  br label %write
write:
  call void @write_exact(ptr %out,ptr @plane,i64 %bytes)
  br label %advance
advance:
  %t1 = add i64 %t,1
  %continue = icmp ult i64 %t1,%n
  br i1 %continue,label %frame,label %end
end:
  call void @finish(ptr %in,i1 true)
  br i1 %fit,label %train,label %done
train:
  call void @finish(ptr %src,i1 true)
  call void @w_edges(ptr @error_sum,ptr @prediction,ptr @codes,i64 %width,i64 %height,i64 %count,i64 %nx,i64 %ny,i64 %planes,i64 %step,i64 %reg,ptr @params,ptr @gradient,ptr @norms,i1 true,i1 %tone,ptr @hits,ptr @totals)
  call void @save(ptr %out,i64 %size)
  br label %done
done:
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
