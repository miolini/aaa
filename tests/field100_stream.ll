; Modes by argc. Unpack checkpoint stream >AA12, decode checkpoint
; stream output.pcm >rgb, pack checkpoint AA12 gradients source.pcm
; base.pcm [--contrast | --limited | paired.scores] >stream.
; Extend checkpoint K100 statistics 0..7|paired.scores >K10C.
declare float @llvm.sqrt.f32(float)
declare float @llvm.fabs.f32(float)
declare float @llvm.roundeven.f32(float)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1)
declare void @field_output(ptr,i64,i64,i64,i64,ptr,ptr,i64,i64)
declare void @joint_fit100(ptr,ptr,ptr,i64)
declare void @field_audio(ptr,ptr,i64,i64,i64,ptr,ptr,i64,i1)
@wire = internal global [150000 x i8] zeroinitializer,align 64
@base = internal global [150000 x i8] zeroinitializer,align 64
@init = internal global [4096 x i32] zeroinitializer,align 64
@pcm = internal global [8192 x i16] zeroinitializer
@orig = internal global [8192 x i16] zeroinitializer
@signature = internal constant [4 x i8] c"K100"
@head = internal alias [45 x float], getelementptr (i8,ptr @wire,i64 9552)
@words = internal alias [303 x i8], getelementptr (i8,ptr @wire,i64 9732)

define internal i64 @load_file(ptr %argv,i64 %arg,ptr %buf) {
  %fp = call ptr @open(ptr %argv,i64 %arg,ptr @rb)
  %size = call i64 @fread(ptr %buf,i64 1,i64 145000,ptr %fp)
  call void @finish(ptr %fp,i1 true)
  ret i64 %size
}
define internal i64 @expand(i32 %index) {
  %i = zext i32 %index to i64
  %p = getelementptr i32,ptr @base,i64 %i
  %x = load i32,ptr %p
  %n = zext i32 %x to i64
  ret i64 %n
}
; A bit mask marks whole changed float words. Restoring against the
; wrong checkpoint fails before any reconstructed output is published.
define internal i64 @models(i1 %pack) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %pos = phi i64 [10035,%entry],[%offset,%advance]
  %j = lshr i64 %i,3
  %at = add i64 %j,40
  %p = getelementptr i8,ptr @wire,i64 %at
  %byte = load i8,ptr %p
  %lo = trunc i64 %i to i8
  %bit = and i8 %lo,7
  %m = shl i8 1,%bit
  %masked = and i8 %byte,%m
  %present = icmp ne i8 %masked,0
  %k = getelementptr i32,ptr @init,i64 %i
  %x = load i32,ptr %k
  %idx = add i64 %i,8
  %target = getelementptr i32,ptr @base,i64 %idx
  %y = load i32,ptr %target
  %changed = icmp ne i32 %x,%y
  %use = select i1 %pack,i1 %changed,i1 %present
  %dest = getelementptr i8,ptr @wire,i64 %pos
  br i1 %pack,label %store,label %read
store:
  %set = or i8 %byte,%m
  %out = select i1 %use,i8 %set,i8 %byte
  store i8 %out,ptr %p
  store i32 %y,ptr %dest,align 1
  br label %advance
read:
  %data = load i32,ptr %dest,align 1
  %orig = select i1 %use,i32 %data,i32 %x
  store i32 %orig,ptr %target
  br label %advance
advance:
  %inc = select i1 %use,i64 4,i64 0
  %offset = add i64 %pos,%inc
  %next = add i64 %i,1
  %last = icmp eq i64 %next,4096
  br i1 %last,label %done,label %loop
done:
  ret i64 %offset
}

define internal void @field(i1 %pack) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %half = lshr i64 %i,1
  %at = add i64 %half,552
  %p = getelementptr i8,ptr @wire,i64 %at
  %v = load i8,ptr %p
  %low = trunc i64 %i to i8
  %odd = and i8 %low,1
  %shift = shl i8 %odd,2
  %g = getelementptr float,ptr @grad,i64 %i
  br i1 %pack,label %encode,label %decode
encode:
  %m = getelementptr float,ptr @mass,i64 %i
  %weight = load float,ptr %m
  %valid = fcmp ogt float %weight,0.0
  call void @require(i1 %valid)
  %delta = load float,ptr %g
  %mean = fdiv float %delta,%weight
  %amp = call float @llvm.fabs.f32(float %mean)
  %finite = fcmp ole float %amp,520.0
  call void @require(i1 %finite)
  %scaled = fmul float %amp,0.5
  %root = call float @llvm.sqrt.f32(float %scaled)
  %round = call float @llvm.roundeven.f32(float %root)
  %r = fptoui float %round to i8
  %clip = icmp ugt i8 %r,7
  %q = select i1 %clip,i8 7,i8 %r
  %inv = sub i8 0,%q
  %neg = fcmp olt float %mean,0.0
  %code = select i1 %neg,i8 %inv,i8 %q
  %nib = and i8 %code,15
  %up = shl i8 %nib,%shift
  %byte = or i8 %up,%v
  store i8 %byte,ptr %p
  br label %advance
decode:
  %down = lshr i8 %v,%shift
  %val = trunc i8 %down to i4
  %signed = sext i4 %val to i32
  %u = sitofp i32 %signed to float
  %abs = call float @llvm.fabs.f32(float %u)
  %s = fmul float %abs,%u
  %knot = fmul float %s,2.0
  store float %knot,ptr %g
  br label %advance
advance:
  %next = add i64 %i,1
  %end = icmp eq i64 %next,18000
  br i1 %end,label %done,label %loop
done:
  ret void
}

define internal void @observe(ptr %argv,i1 %pack,i64 %size,i64 %w,i64 %h,i64 %n,i64 %ch,ptr %stdout) {
entry:
  %a = mul i64 %w,%h
  %bytes = mul i64 %a,3
  br i1 %pack,label %train,label %test
train:
  %orig = call ptr @open(ptr %argv,i64 4,ptr @rb)
  %dec = call ptr @open(ptr %argv,i64 5,ptr @rb)
  br label %loop
test:
  %hz = call i64 @expand(i32 5)
  %state = call ptr @prepare_context(i64 %w,i64 %h,i64 %hz,i64 %ch)
  %out = call ptr @open(ptr %argv,i64 3,ptr @newPCM)
  br label %loop
loop:
  %src = phi ptr [%orig,%train],[null,%test],[%src,%advance]
  %read = phi ptr [%dec,%train],[null,%test],[%read,%advance]
  %sink = phi ptr [null,%train],[%out,%test],[%sink,%advance]
  %ctx = phi ptr [null,%train],[%state,%test],[%ctx,%advance]
  %i = phi i64 [0,%train],[0,%test],[%next,%advance]
  %pos = phi i64 [16416,%train],[16416,%test],[%end,%advance]
  %head = add i64 %pos,16
  %fits = icmp ule i64 %head,%size
  call void @require(i1 %fits)
  %b = getelementptr i8,ptr @base,i64 %pos
  %flag = getelementptr i8,ptr %b,i64 1
  %flags = load i8,ptr %flag
  %pad = lshr i8 %flags,2
  %trim = and i8 %pad,7
  %sub = zext i8 %trim to i64
  %ap = getelementptr i8,ptr %b,i64 6
  %count = load i16,ptr %ap,align 1
  %total = zext i16 %count to i64
  %frames = sub i64 %total,%sub
  %limited = icmp ule i64 %frames,4096
  call void @require(i1 %limited)
  %length = mul i64 %frames,%ch
  %samples = shl i64 %length,1
  %lp = getelementptr i8,ptr %b,i64 12
  %len = load i32,ptr %lp,align 1
  %span = zext i32 %len to i64
  %end = add i64 %head,%span
  %valid = icmp ule i64 %end,%size
  call void @require(i1 %valid)
  br i1 %pack,label %measure,label %render
measure:
  call void @read_exact(ptr %read,ptr @pcm,i64 %samples)
  call void @read_exact(ptr %src,ptr @orig,i64 %samples)
  call void @field_audio(ptr @orig,ptr @pcm,i64 %frames,i64 %ch,i64 %i,ptr @target,ptr @head,i64 0,i1 true)
  br label %advance
render:
  %p = getelementptr i8,ptr @words,i64 %i
  %v = load i8,ptr %p
  %packet = add i64 %span,16
  call void @reconstruct(ptr %ctx,ptr %b,i64 %packet,i64 %a,i64 %frames,i64 %samples)
  %skip = icmp eq i8 %v,99
  br i1 %skip,label %relay,label %process
process:
  %which = urem i8 %v,33
  %mode = udiv i8 %v,33
  %variant = zext i8 %mode to i64
  %code = zext i8 %which to i64
  call void @field_audio(ptr @orig,ptr @pcm,i64 %frames,i64 %ch,i64 %i,ptr @target,ptr @head,i64 %code,i1 false)
  call void @field_output(ptr @plane,i64 %w,i64 %h,i64 %i,i64 %n,ptr @grad,ptr @head,i64 %code,i64 %variant)
  br label %relay
relay:
  call void @apply_color(i64 %i,i64 %a)
  call void @write_exact(ptr %sink,ptr @pcm,i64 %samples)
  call void @write_exact(ptr %stdout,ptr @plane,i64 %bytes)
  br label %advance
advance:
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %finish,label %loop
finish:
  %exact = icmp eq i64 %end,%size
  call void @require(i1 %exact)
  br i1 %pack,label %fit,label %close
fit:
  call void @finish(ptr %read,i1 true)
  call void @finish(ptr %src,i1 true)
  call void @joint_fit100(ptr @target,ptr @head,ptr @words,i64 %n)
  ret void
close:
  call void @aaa_ctx_destroy(ptr %ctx)
  call void @finish(ptr %sink,i1 false)
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %train = icmp eq i32 %argc,6
  %choose = icmp eq i32 %argc,7
  %pack = or i1 %train,%choose
  %render = icmp eq i32 %argc,4
  %simple = icmp eq i32 %argc,3
  %rich = or i1 %pack,%render
  %basic = or i1 %rich,%simple
  %color = icmp eq i32 %argc,5
  %args = or i1 %basic,%color
  call void @require(i1 %args)
  %weights = call ptr @open(ptr %argv,i64 1,ptr @rb)
  call void @read_exact(ptr %weights,ptr @init,i64 16384)
  call void @finish(ptr %weights,i1 true)
  %ck = call i32 @aaa_checksum32(ptr @init,i64 16384)
  %checkptr = getelementptr i8,ptr @wire,i64 4
  %hdr = getelementptr i8,ptr @wire,i64 8
  %tag = load i32,ptr @signature,align 1
  %stdout = call ptr @fdopen(i32 1,ptr @wb)
  %valid = icmp ne ptr %stdout,null
  call void @require(i1 %valid)
  br i1 %pack,label %encode,label %decode
encode:
  %raw = call i64 @load_file(ptr %argv,i64 2,ptr @base)
  %min = icmp ugt i64 %raw,16416
  call void @require(i1 %min)
  %fit = call ptr @open(ptr %argv,i64 3,ptr @rb)
  call void @read_exact(ptr %fit,ptr @grad,i64 72000)
  call void @read_exact(ptr %fit,ptr @mass,i64 72000)
  call void @read_exact(ptr %fit,ptr @target,i64 6060)
  call void @finish(ptr %fit,i1 true)
  store i32 %tag,ptr @wire
  store i32 %ck,ptr %checkptr
  call void @llvm.memcpy.p0.p0.i64(ptr %hdr,ptr @base,i64 32,i1 false)
  br label %header
decode:
  %len = call i64 @load_file(ptr %argv,i64 2,ptr @wire)
  %enough = icmp ugt i64 %len,10039
  call void @require(i1 %enough)
  %data = sub i64 %len,4
  %tail = getelementptr i8,ptr @wire,i64 %data
  %actual = call i32 @aaa_checksum32(ptr @wire,i64 %data)
  %expected = load i32,ptr %tail,align 1
  %intact = icmp eq i32 %actual,%expected
  call void @require(i1 %intact)
  %magic = load i32,ptr @wire
  %key = load i32,ptr %checkptr
  %is = icmp eq i32 %magic,%tag
  %same = icmp eq i32 %key,%ck
  %mark = load i32,ptr @painted,align 1
  %extra = icmp eq i32 %mark,%magic
  %known = or i1 %extra,%is
  %allowed = select i1 %color,i1 %is,i1 %known
  call void @require(i1 %allowed)
  call void @require(i1 %same)
  call void @llvm.memcpy.p0.p0.i64(ptr @base,ptr %hdr,i64 32,i1 false)
  br i1 %extra,label %readcolor,label %parsed
readcolor:
  %room = icmp ugt i64 %data,10417
  call void @require(i1 %room)
  %count = sub i64 %data,382
  %mp = getelementptr i8,ptr @wire,i64 %count
  call void @llvm.memcpy.p0.p0.i64(ptr @model100,ptr %mp,i64 306,i1 false)
  %rp = getelementptr i8,ptr %mp,i64 306
  call void @llvm.memcpy.p0.p0.i64(ptr @routes100,ptr %rp,i64 76,i1 false)
  br label %parsed
parsed:
  %body = phi i64 [%data,%decode],[%count,%readcolor]
  br label %validate
validate:
  %i = phi i64 [0,%parsed],[%inc,%validate]
  %p = getelementptr i8,ptr @words,i64 %i
  %word = load i8,ptr %p
  %wide = icmp uge i8 %word,100
  %legal = icmp ult i8 %word,200
  %ok = select i1 %wide,i1 %extra,i1 true
  call void @require(i1 %legal)
  call void @require(i1 %ok)
  %decoded = urem i8 %word,100
  store i8 %decoded,ptr %p
  %bit = select i1 %wide,i8 4,i8 0
  %high = getelementptr i8,ptr @high100,i64 %i
  store i8 %bit,ptr %high
  %inc = add i64 %i,1
  %end = icmp eq i64 %inc,303
  br i1 %end,label %headcheck,label %validate
headcheck:
  %j = phi i64 [0,%validate],[%nn,%headcheck]
  %vp = getelementptr float,ptr @head,i64 %j
  %v = load float,ptr %vp
  %mag = call float @llvm.fabs.f32(float %v)
  %bounded = fcmp ole float %mag,1024.0
  call void @require(i1 %bounded)
  %nn = add i64 %j,1
  %last = icmp eq i64 %nn,45
  br i1 %last,label %header,label %headcheck
header:
  %size = phi i64 [%raw,%encode],[%body,%headcheck]
  %received = phi i64 [0,%encode],[%data,%headcheck]
  %id = call i64 @expand(i32 0)
  %ver = call i64 @expand(i32 1)
  %w = call i64 @expand(i32 2)
  %h = call i64 @expand(i32 3)
  %fps = call i64 @expand(i32 4)
  %ch = call i64 @expand(i32 6)
  %n = call i64 @expand(i32 7)
  call void @geometry(i64 %w,i64 %h,i64 %n)
  %aa = icmp eq i64 %id,842088769
  %twelve = icmp eq i64 %ver,12
  %rate = icmp eq i64 %fps,30
  %channels = icmp ule i64 %ch,2
  call void @require(i1 %aa)
  call void @require(i1 %twelve)
  call void @require(i1 %rate)
  call void @require(i1 %channels)
  call void @field(i1 %pack)
  %offset = call i64 @models(i1 %pack)
  %start = select i1 %pack,i64 16416,i64 %offset
  %dest = select i1 %pack,i64 %offset,i64 16416
  %amount = sub i64 %size,%start
  %small = icmp ult i64 %amount,129000
  call void @require(i1 %small)
  %final = add i64 %amount,%dest
  %final_ok = icmp ule i64 %final,149996
  call void @require(i1 %final_ok)
  %wireEnd = select i1 %pack,i64 %final,i64 %received
  %serialized = add i64 %wireEnd,4
  %total = mul i64 %n,1250
  %limit = udiv i64 %total,3
  %fits = icmp ule i64 %serialized,%limit
  call void @require(i1 %fits)
  %basePos = getelementptr i8,ptr @base,i64 16416
  %wirePos = getelementptr i8,ptr @wire,i64 %offset
  br i1 %color,label %extend,label %dispatch
extend:
  call void @add_color(ptr %argv,ptr %stdout,i64 %size,i64 %n,i64 %limit)
  br label %done
dispatch:
  br i1 %pack,label %save,label %restore
save:
  call void @observe(ptr %argv,i1 true,i64 %size,i64 %w,i64 %h,i64 %n,i64 %ch,ptr %stdout)
  br i1 %choose,label %select,label %serialize
select:
  call void @route(ptr %argv,i64 %n)
  br label %serialize
serialize:
  call void @llvm.memcpy.p0.p0.i64(ptr %wirePos,ptr %basePos,i64 %amount,i1 false)
  %hash = call i32 @aaa_checksum32(ptr @wire,i64 %final)
  %hp = getelementptr i8,ptr @wire,i64 %final
  store i32 %hash,ptr %hp,align 1
  call void @write_exact(ptr %stdout,ptr @wire,i64 %serialized)
  br label %done
restore:
  call void @llvm.memcpy.p0.p0.i64(ptr %basePos,ptr %wirePos,i64 %amount,i1 false)
  br i1 %simple,label %send,label %synthesize
send:
  call void @write_exact(ptr %stdout,ptr @base,i64 %final)
  br label %done
synthesize:
  call void @observe(ptr %argv,i1 false,i64 %final,i64 %w,i64 %h,i64 %n,i64 %ch,ptr %stdout)
  br label %done
done:
  call void @finish(ptr %stdout,i1 false)
  ret i32 0
}
declare i32 @fscanf(ptr,ptr,...)
declare i32 @strcmp(ptr,ptr)
@fmt = internal constant [5 x i8] c"%lf \00"
@weak = internal constant [10 x i8] c"--limited\00"
@option = internal constant [11 x i8] c"--contrast\00"
define internal double @score(ptr %fp) {
  %score = call double @number(ptr %fp,double 100.0)
  ret double %score
}
define internal double @number(ptr %fp,double %limit) {
  %value = alloca double
  %got = call i32 (ptr,ptr,...) @fscanf(ptr %fp,ptr @fmt,ptr %value)
  %ok = icmp eq i32 %got,1
  call void @require(i1 %ok)
  %x = load double,ptr %value
  %lo = fcmp oge double %x,0.0
  %hi = fcmp ole double %x,%limit
  call void @require(i1 %lo)
  call void @require(i1 %hi)
  ret double %x
}
define internal double @utility(ptr %fp,double %x,double %y) {
  %a = call double @score(ptr %fp)
  %b = call double @score(ptr %fp)
  %v = fsub double %a,%x
  %n = fsub double %b,%y
  %good = fcmp oge double %v,0.0
  %safe = fcmp oge double %n,0.0
  %ok = and i1 %good,%safe
  %sum = fadd double %v,%n
  %value = select i1 %ok,double %sum,double -1.0
  ret double %value
}
define internal void @route(ptr %argv,i64 %n) {
entry:
  %arg = call ptr @arg(ptr %argv,i64 6)
  %eq = call i32 @strcmp(ptr %arg,ptr @option)
  %limit = call i32 @strcmp(ptr %arg,ptr @weak)
  %force = icmp eq i32 %limit,0
  %boost = icmp eq i32 %eq,0
  %probe = or i1 %force,%boost
  br i1 %probe,label %loop,label %read
read:
  %file = call ptr @file(ptr %arg,ptr @rb)
  br label %loop
loop:
  %fp = phi ptr [null,%entry],[%file,%read],[%fp,%save]
  %i = phi i64 [0,%entry],[0,%read],[%next,%save]
  %p = getelementptr i8,ptr @words,i64 %i
  %v = load i8,ptr %p
  %alt = add i8 %v,33
  %limited = add i8 %v,66
  %forced = select i1 %force,i8 %limited,i8 %alt
  br i1 %probe,label %save,label %choose
choose:
  %x = call double @score(ptr %fp)
  %y = call double @score(ptr %fp)
  %a = call double @utility(ptr %fp,double %x,double %y)
  %b = call double @utility(ptr %fp,double %x,double %y)
  %take = fcmp ogt double %b,%a
  %score = select i1 %take,double %b,double %a
  %word = select i1 %take,i8 %alt,i8 %v
  %c = call double @utility(ptr %fp,double %x,double %y)
  %better = fcmp ogt double %c,%score
  %selection = select i1 %better,i8 %limited,i8 %word
  %win = select i1 %better,double %c,double %score
  %valid = fcmp oge double %win,0.0
  %joint = select i1 %valid,i8 %selection,i8 99
  br label %save
save:
  %code = phi i8 [%forced,%loop],[%joint,%choose]
  store i8 %code,ptr %p
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %end,label %loop
end:
  br i1 %probe,label %finish,label %close
close:
  call void @finish(ptr %fp,i1 true)
  br label %finish
finish:
  ret void
}

@newPCM = internal constant [4 x i8] c"wbx\00"
declare i32 @aaa_checksum32(ptr,i64)
declare ptr @aaa_ctx_create(i64,i64,i64,i64,i64,i64,i64)
declare ptr @aaa_ctx_get_weights(ptr)
declare ptr @aaa_ctx_get_pcm(ptr)
declare i32 @aaa_ctx_get_last_aud_frames(ptr)
declare i32 @aaa_decode_frame(ptr,ptr,i64,float)
declare void @aaa_ctx_swap_ref(ptr)
declare void @aaa_ctx_destroy(ptr)
@packet = internal global [150000 x i8] zeroinitializer,align 64
define internal ptr @prepare_context(i64 %w,i64 %h,i64 %hz,i64 %ch) {
entry:
  %silent = icmp eq i64 %ch,0
  %zero = icmp eq i64 %hz,0
  %a = icmp eq i64 %hz,44100
  %b = icmp eq i64 %hz,48000
  %sound = or i1 %a,%b
  %valid = select i1 %silent,i1 %zero,i1 %sound
  call void @require(i1 %valid)
  br label %check
check:
  %i = phi i64 [8,%entry],[%next,%check]
  %p = getelementptr i32,ptr @base,i64 %i
  %u = load i32,ptr %p
  %v = and i32 %u,2147483647
  %ok = icmp ult i32 %v,2139095040
  call void @require(i1 %ok)
  %next = add i64 %i,1
  %last = icmp eq i64 %next,4104
  br i1 %last,label %make,label %check
make:
  %ctx = call ptr @aaa_ctx_create(i64 %w,i64 %h,i64 30,i64 %hz,i64 %ch,i64 3,i64 0)
  %allocated = icmp ne ptr %ctx,null
  call void @require(i1 %allocated)
  %wt = call ptr @aaa_ctx_get_weights(ptr %ctx)
  call void @llvm.memcpy.p0.p0.i64(ptr %wt,ptr getelementptr (i8,ptr @base,i64 32),i64 16384,i1 false)
  ret ptr %ctx
}
define internal void @reconstruct(ptr %ctx,ptr %b,i64 %len,i64 %area,i64 %frames,i64 %samples) {
entry:
  call void @llvm.memcpy.p0.p0.i64(ptr @packet,ptr %b,i64 %len,i1 false)
  %rc = call i32 @aaa_decode_frame(ptr %ctx,ptr @packet,i64 %len,float 0x3FC99999A0000000)
  %ok = icmp eq i32 %rc,0
  call void @require(i1 %ok)
  %g = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 10
  %blue = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 11
  %red = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 12
  %gp = load ptr,ptr %g
  %bp = load ptr,ptr %blue
  %rp = load ptr,ptr %red
  %x = getelementptr i8,ptr @plane,i64 %area
  %y = getelementptr i8,ptr %x,i64 %area
  call void @llvm.memcpy.p0.p0.i64(ptr @plane,ptr %gp,i64 %area,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %x,ptr %bp,i64 %area,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %y,ptr %rp,i64 %area,i1 false)
  %num = call i32 @aaa_ctx_get_last_aud_frames(ptr %ctx)
  %n = zext i32 %num to i64
  %exact = icmp eq i64 %n,%frames
  call void @require(i1 %exact)
  %ptr = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  call void @llvm.memcpy.p0.p0.i64(ptr @pcm,ptr %ptr,i64 %samples,i1 false)
  call void @aaa_ctx_swap_ref(ptr %ctx)
  ret void
}

; Each observation keeps its base code modulo 100. The hundreds digit
; supplies the upper mode bit. The other two bits are packed four per byte.
; They select how much of the learned common response is retained.
@painted = internal constant [4 x i8] c"K10C"
@model100 = internal global [153 x i16] zeroinitializer, align 64
@high100 = internal global [303 x i8] zeroinitializer
@routes100 = internal global [76 x i8] zeroinitializer
@pairs100 = internal global [589824 x i64] zeroinitializer, align 64
@sums100 = internal global [2304 x i64] zeroinitializer, align 64
declare void @color_train(ptr,ptr,ptr)
declare void @paint100(ptr,i64,ptr,i64)

define internal i8 @color_mode(i64 %i) {
  %off = lshr i64 %i,2
  %p = getelementptr i8,ptr @routes100,i64 %off
  %codes = load i8,ptr %p
  %lo = trunc i64 %i to i8
  %j = and i8 %lo,3
  %shift = shl i8 %j,1
  %word = lshr i8 %codes,%shift
  %bottom = and i8 %word,3
  %hp = getelementptr i8,ptr @high100,i64 %i
  %high = load i8,ptr %hp
  %mode = or i8 %high,%bottom
  ret i8 %mode
}
define internal void @apply_color(i64 %i,i64 %area) {
entry:
  %mode = call i8 @color_mode(i64 %i)
  %code = zext i8 %mode to i64
  %skip = icmp eq i8 %mode,0
  br i1 %skip,label %done,label %paint
paint:
  call void @paint100(ptr @plane,i64 %area,ptr @model100,i64 %code)
  br label %done
done:
  ret void
}

define internal void @add_color(ptr %argv,ptr %out,i64 %size,i64 %n,i64 %limit) {
entry:
  %total = add i64 %size,386
  %ok = icmp ule i64 %total,%limit
  call void @require(i1 %ok)
  %fp = call ptr @open(ptr %argv,i64 3,ptr @rb)
  call void @read_exact(ptr %fp,ptr @pairs100,i64 4718592)
  call void @read_exact(ptr %fp,ptr @sums100,i64 18432)
  call void @finish(ptr %fp,i1 true)
  %w = call i64 @expand(i32 2)
  %h = call i64 @expand(i32 3)
  %area = mul i64 %w,%h
  %pixels = mul i64 %area,%n
  call void @check_hist(i64 %pixels)
  call void @color_train(ptr @pairs100,ptr @sums100,ptr @model100)
  %arg = call ptr @arg(ptr %argv,i64 4)
  %a = load i8,ptr %arg
  %valid = icmp ne i8 %a,0
  call void @require(i1 %valid)
  %p = getelementptr i8,ptr %arg,i64 1
  %b = load i8,ptr %p
  %single = icmp eq i8 %b,0
  %id = sub i8 %a,48
  %legal = icmp ule i8 %id,7
  %force = and i1 %single,%legal
  br i1 %force,label %loop,label %read
read:
  %f = call ptr @file(ptr %arg,ptr @rb)
  br label %loop
loop:
  %file = phi ptr [null,%entry],[%f,%read],[%file,%pack]
  %i = phi i64 [0,%entry],[0,%read],[%next,%pack]
  br i1 %force,label %pack,label %select
select:
  %winner = call i8 @color_choice(ptr %file)
  br label %pack
pack:
  %v = phi i8 [%id,%loop],[%winner,%select]
  %index = lshr i64 %i,2
  %at = getelementptr i8,ptr @routes100,i64 %index
  %old = load i8,ptr %at
  %lo = trunc i64 %i to i8
  %j = and i8 %lo,3
  %shift = shl i8 %j,1
  %hi = icmp uge i8 %v,4
  %delta = select i1 %hi,i8 100,i8 0
  %wp = getelementptr i8,ptr @words,i64 %i
  %u = load i8,ptr %wp
  %joint = add i8 %u,%delta
  store i8 %joint,ptr %wp
  %part = and i8 %v,3
  %bits = shl i8 %part,%shift
  %new = or i8 %old,%bits
  store i8 %new,ptr %at
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %end,label %loop
end:
  br i1 %force,label %emit,label %close
close:
  call void @finish(ptr %file,i1 true)
  br label %emit
emit:
  %m = load i32,ptr @painted,align 1
  store i32 %m,ptr @wire
  %start = getelementptr i8,ptr @wire,i64 %size
  call void @llvm.memcpy.p0.p0.i64(ptr %start,ptr @model100,i64 306,i1 false)
  %r = getelementptr i8,ptr %start,i64 306
  call void @llvm.memcpy.p0.p0.i64(ptr %r,ptr @routes100,i64 76,i1 false)
  %endpos = add i64 %size,382
  %ck = call i32 @aaa_checksum32(ptr @wire,i64 %endpos)
  %tail = getelementptr i8,ptr @wire,i64 %endpos
  store i32 %ck,ptr %tail,align 1
  call void @write_exact(ptr %out,ptr @wire,i64 %total)
  ret void
}

; The selector sees the same score triple for the uncoupled skip and
; all seven fitted readouts. Never pay for contrast with higher RGB error.
define internal i8 @color_choice(ptr %file) {
entry:
  %base = call double @score(ptr %file)
  %neg = call double @score(ptr %file)
  %mse = call double @number(ptr %file,double 65025.0)
  br label %loop
loop:
  %i = phi i8 [1,%entry],[%next,%loop]
  %best = phi double [0.0,%entry],[%score,%loop]
  %error = phi double [%mse,%entry],[%e,%loop]
  %old = phi i8 [0,%entry],[%win,%loop]
  %gain = call double @utility(ptr %file,double %base,double %neg)
  %rgb = call double @number(ptr %file,double 65025.0)
  %lower = fcmp olt double %rgb,%error
  %safe = fcmp ole double %rgb,%mse
  %higher = fcmp ogt double %gain,%best
  %same = fcmp oeq double %gain,%best
  %tie = and i1 %same,%lower
  %better = or i1 %higher,%tie
  %take = and i1 %better,%safe
  %score = select i1 %take,double %gain,double %best
  %e = select i1 %take,double %rgb,double %error
  %win = select i1 %take,i8 %i,i8 %old
  %next = add i8 %i,1
  %end = icmp eq i8 %next,8
  br i1 %end,label %done,label %loop
done:
  ret i8 %win
}


; Reject truncated or inconsistent fits, including statistics computed
; at another geometry. Each native pixel contributes one value per plane.
define internal void @check_hist(i64 %pixels) {
entry:
  br label %row
row:
  %i = phi i64 [0,%entry],[%next,%advance]
  %subtotal = phi i64 [0,%entry],[%running,%advance]
  %off = mul i64 %i,768
  %diag = add i64 %off,%i
  %dp = getelementptr i64,ptr @pairs100,i64 %diag
  %count = load i64,ptr %dp
  %legal = icmp ule i64 %count,%pixels
  call void @require(i1 %legal)
  %max = mul i64 %count,255
  %min = sub i64 0,%max
  %base = mul i64 %i,3
  br label %axis
axis:
  %color = phi i64 [0,%row],[%another,%check]
  %j0 = shl i64 %color,8
  %limit = add i64 %j0,256
  %idx = add i64 %base,%color
  %p = getelementptr i64,ptr @sums100,i64 %idx
  %res = load i64,ptr %p
  %low = icmp sge i64 %res,%min
  %high = icmp sle i64 %res,%max
  call void @require(i1 %low)
  call void @require(i1 %high)
  br label %column
column:
  %j = phi i64 [%j0,%axis],[%inc,%column]
  %partial = phi i64 [0,%axis],[%sum,%column]
  %a = add i64 %off,%j
  %r = mul i64 %j,768
  %b = add i64 %r,%i
  %ap = getelementptr i64,ptr @pairs100,i64 %a
  %bp = getelementptr i64,ptr @pairs100,i64 %b
  %x = load i64,ptr %ap
  %y = load i64,ptr %bp
  %same = icmp eq i64 %x,%y
  %range = icmp ule i64 %x,%count
  call void @require(i1 %same)
  call void @require(i1 %range)
  %sum = add i64 %partial,%x
  %inc = add i64 %j,1
  %done = icmp eq i64 %inc,%limit
  br i1 %done,label %check,label %column
check:
  %match = icmp eq i64 %sum,%count
  call void @require(i1 %match)
  %another = add i64 %color,1
  %complete = icmp eq i64 %another,3
  br i1 %complete,label %advance,label %axis
advance:
  %total = add i64 %subtotal,%count
  %next = add i64 %i,1
  %mod = and i64 %next,255
  %boundary = icmp eq i64 %mod,0
  %full = icmp eq i64 %total,%pixels
  %allowed = select i1 %boundary,i1 %full,i1 true
  call void @require(i1 %allowed)
  %running = select i1 %boundary,i64 0,i64 %total
  %last = icmp eq i64 %next,768
  br i1 %last,label %end,label %row
end:
  ret void
}
