; Experimental native reconstruction from the base decode and a frozen
; joint KAN model. No reference, moments, labels or optimizer inputs.
@renderPlane = internal global [8294400 x i8] zeroinitializer, align 64
@renderHead = internal global [9 x double] zeroinitializer, align 64
@inputPipe = private constant [11 x i8] c"/dev/stdin\00"
@outputPipe = private constant [12 x i8] c"/dev/stdout\00"

@frozenHead = internal global [81 x double] zeroinitializer, align 64
@frozenAmp = internal global [20 x double] zeroinitializer, align 64
; The only legal arguments to a head edge are 3.75, 4 and 4.25.
; Store adjacent output responses for each axis and trit. Only the
; loader needs the wire order. Pad absent audio columns with zero.
define internal void @prepare_head(ptr %table,i64 %count) {
entry:
  %cols = udiv i64 %count,3
  %tmp = alloca [81 x double],align 64
  call void @llvm.memset.p0.i64(ptr %tmp,i8 0,i64 648,i1 false)
  br label %loop
loop:
  %k = phi i64 [0,%entry],[%next,%loop]
  %p = getelementptr [3 x double],ptr %table,i64 %k
  %lo = call double @frozen_interp(ptr %p,double 3.75,i64 3)
  %hi = call double @frozen_interp(ptr %p,double 4.25,i64 3)
  %mid = call double @value(ptr %p,i64 1)
  %axis = udiv i64 %k,%cols
  %column = urem i64 %k,%cols
  %row = getelementptr [27 x double],ptr %tmp,i64 %axis
  %a = getelementptr double,ptr %row,i64 %column
  %b = getelementptr double,ptr %a,i64 9
  %c = getelementptr double,ptr %a,i64 18
  store double %lo,ptr %a
  store double %mid,ptr %b
  store double %hi,ptr %c
  %next = add i64 %k,1
  %last = icmp eq i64 %next,%count
  br i1 %last,label %done,label %loop
done:
  call void @llvm.memcpy.p0.p0.i64(ptr %table,ptr %tmp,i64 648,i1 false)
  ret void
}
; Match the optimizer domain exactly. Ordered comparison excludes NaNs.
define internal void @check_knots(ptr readonly %p,i64 %n) {
entry:
  %empty = icmp eq i64 %n,0
  br i1 %empty,label %end,label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %v = call double @value(ptr %p,i64 %i)
  %mag = call double @llvm.fabs.f64(double %v)
  %ok = fcmp olt double %mag,16.0
  call void @require(i1 %ok)
  %next = add i64 %i,1
  %last = icmp eq i64 %next,%n
  br i1 %last,label %end,label %loop
end:
  ret void
}
; Frozen KN41 parameters occupy only the reachable intervals. After
; loading, model pointers are passed read only and never alias gradients.
define internal double @frozen_interp(ptr readonly %table,double %x,i64 %origin) {
  %basis = call %JointBasis @joint_basis(double %x)
  %i = extractvalue %JointBasis %basis,0
  %left = extractvalue %JointBasis %basis,1
  %right = extractvalue %JointBasis %basis,2
  %j = sub i64 %i,%origin
  %k = add i64 %j,1
  %a = call double @value(ptr %table,i64 %j)
  %b = call double @value(ptr %table,i64 %k)
  %p = fmul double %left,%a
  %q = fmul double %right,%b
  %r = fadd double %p,%q
  ret double %r
}
define internal void @require(i1 %ok) {
  br i1 %ok,label %pass,label %bad
pass:
  ret void
bad:
  call void @exit(i32 2)
  unreachable
}
define internal ptr @open_arg(ptr %argv,i64 %index,ptr %mode) {
  %slot = getelementptr ptr,ptr %argv,i64 %index
  %name = load ptr,ptr %slot
  %fp = call ptr @fopen(ptr %name,ptr %mode)
  %ok = icmp ne ptr %fp,null
  call void @require(i1 %ok)
  ret ptr %fp
}
define internal void @get_data(ptr %f,ptr %p,i64 %n) {
  %got = call i64 @fread(ptr %p,i64 1,i64 %n,ptr %f)
  %ok = icmp eq i64 %got,%n
  call void @require(i1 %ok)
  ret void
}
define internal void @end_file(ptr %f,i1 %input) {
  br i1 %input,label %check,label %finish
check:
  %byte = call i32 @fgetc(ptr %f)
  %error = call i32 @ferror(ptr %f)
  %end = icmp eq i32 %byte,-1
  %valid = icmp eq i32 %error,0
  %ok = and i1 %valid,%end
  call void @require(i1 %ok)
  br label %finish
finish:
  %rc = call i32 @fclose(ptr %f)
  %closed = icmp eq i32 %rc,0
  call void @require(i1 %closed)
  ret void
}

define internal void @render_rgb(ptr %src,ptr %dst,i64 %n,i64 %c,i1 %keep) {
entry:
  call void @get_data(ptr %src,ptr @renderPlane,i64 %n)
  br label %sum
sum:
  %i = phi i64 [0,%entry],[%inc,%sum]
  %s = phi i64 [0,%entry],[%total,%sum]
  %p = getelementptr i8,ptr @renderPlane,i64 %i
  %b = load i8,ptr %p
  %w = zext i8 %b to i64
  %total = add i64 %s,%w
  %inc = add i64 %i,1
  %last = icmp eq i64 %inc,%n
  br i1 %last,label %calibrate,label %sum
calibrate:
  %num = uitofp i64 %total to double
  %den = uitofp i64 %n to double
  %mean = fdiv double %num,%den
  %j = add i64 %c,3
  %bias = call double @value(ptr @renderHead,i64 %c)
  %contrast = call double @value(ptr @renderHead,i64 %j)
  %light = call double @value(ptr @renderHead,i64 6)
  %offset = fmul double %bias,255.0
  %center = fmul double %mean,%contrast
  %fullshift = fsub double %offset,%center
  %dc = fmul double %mean,%light
  %flatshift = fadd double %offset,%dc
  %shift = select i1 %keep,double %flatshift,double %fullshift
  %base = fadd double %contrast,1.0
  %fullgain = fadd double %base,%light
  %gain = select i1 %keep,double 1.0,double %fullgain
  call void @apply_plane(i64 %n,double %gain,double %shift)
  call void @put_data(ptr %dst,ptr @renderPlane,i64 %n)
  ret void
}
define internal void @apply_plane(i64 %n,double %gain,double %shift) {
entry:
  br label %apply
apply:
  %k = phi i64 [0,%entry],[%next,%apply]
  %ptr = getelementptr i8,ptr @renderPlane,i64 %k
  %v = load i8,ptr %ptr
  %x = uitofp i8 %v to double
  %a = fmul double %x,%gain
  %y = fadd double %a,%shift
  %q = call double @llvm.roundeven.f64(double %y)
  %out = call i8 @llvm.fptoui.sat.i8.f64(double %q)
  store i8 %out,ptr %ptr
  %next = add i64 %k,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %write,label %apply
write:
  ret void
}
define internal void @apply_wave(ptr %ampTable,i64 %n,i64 %ch) {
read:
  br label %loop
loop:
  %i = phi i64 [0,%read],[%next,%loop]
  %lane = urem i64 %i,%ch
  %x = call double @pcm_value(ptr @renderPlane,i64 %i)
  %u = fmul double %x,8.0
  %k = getelementptr [10 x double],ptr %ampTable,i64 %lane
  %span = call double @paired_span(ptr %k,double %u)
  %res = fmul double %span,0.5
  %j = add i64 %lane,7
  %gain = call double @value(ptr @renderHead,i64 %j)
  %v = fmul double %x,4.0
  %mod = fmul double %v,%gain
  %shift = fadd double %mod,%res
  %y = fadd double %x,%shift
  %amp = fmul double %y,32768.0
  %q = call double @llvm.roundeven.f64(double %amp)
  %out = call i16 @llvm.fptosi.sat.i16.f64(double %q)
  %p = getelementptr i16,ptr @renderPlane,i64 %i
  store i16 %out,ptr %p
  %next = add i64 %i,1
  %last = icmp eq i64 %next,%n
  br i1 %last,label %write,label %loop
write:
  ret void
}
declare i8 @llvm.fptoui.sat.i8.f64(double)
declare i16 @llvm.fptosi.sat.i16.f64(double)
; Load the active channel splines into adjacent positive and negative
; knots at equal radii. The center is shared by both signs.
define internal void @pair_amplitudes(ptr %f,i64 %ch) {
entry:
  %raw = alloca [18 x double]
  %bytes = mul i64 %ch,72
  call void @get_data(ptr %f,ptr %raw,i64 %bytes)
  %n = mul i64 %ch,9
  call void @check_knots(ptr %raw,i64 %n)
  call void @pack_amplitudes(ptr %raw,ptr @frozenAmp,i64 %ch)
  ret void
}

define internal void @pack_amplitudes(ptr %raw,ptr %pairs,i64 %ch) {
entry:
  %end = mul i64 %ch,5
  %empty = icmp eq i64 %ch,0
  br i1 %empty,label %done,label %loop
loop:
  %k = phi i64 [0,%entry],[%next,%loop]
  %lane = udiv i64 %k,5
  %j = urem i64 %k,5
  %off = mul i64 %lane,9
  %center = add i64 %off,4
  %a = add i64 %center,%j
  %b = sub i64 %center,%j
  %pos = call double @value(ptr %raw,i64 %a)
  %neg = call double @value(ptr %raw,i64 %b)
  %p = getelementptr [2 x double],ptr %pairs,i64 %k
  %q = getelementptr double,ptr %p,i64 1
  store double %pos,ptr %p
  store double %neg,ptr %q
  %next = add i64 %k,1
  %last = icmp eq i64 %next,%end
  br i1 %last,label %done,label %loop
done:
  ret void
}

define internal double @paired_span(ptr readonly align 16 %table,double %u) {
  %abs = call double @llvm.fabs.f64(double %u)
  %x = call double @llvm.minnum.f64(double %abs,double 4.0)
  %bin = fptoui double %x to i64
  %tail = icmp eq i64 %bin,4
  %k = select i1 %tail,i64 3,i64 %bin
  %origin = uitofp i64 %k to double
  %right = fsub double %x,%origin
  %left = fsub double 1.0,%right
  %p = getelementptr [2 x double],ptr %table,i64 %k
  %q = getelementptr double,ptr %p,i64 2
  %lo = load <2 x double>,ptr %p,align 16
  %hi = load <2 x double>,ptr %q,align 16
  %l = insertelement <2 x double> poison,double %left,i32 0
  %r = insertelement <2 x double> poison,double %right,i32 0
  %wl = shufflevector <2 x double> %l,<2 x double> poison,<2 x i32> zeroinitializer
  %wr = shufflevector <2 x double> %r,<2 x double> poison,<2 x i32> zeroinitializer
  %a = fmul <2 x double> %lo,%wl
  %b = fmul <2 x double> %hi,%wr
  %pair = fadd <2 x double> %a,%b
  %pos = extractelement <2 x double> %pair,i32 0
  %neg = extractelement <2 x double> %pair,i32 1
  %diff = fsub double %pos,%neg
  %flip = fneg double %diff
  %negative = fcmp olt double %u,0.0
  %span = select i1 %negative,double %flip,double %diff
  ret double %span
}

define internal void @render_pcm(ptr readonly %ampTable,ptr %src,ptr %dst,i64 %n,i64 %ch) {
entry:
  %empty = icmp eq i64 %n,0
  br i1 %empty,label %done,label %read
read:
  %size = mul i64 %n,2
  call void @get_data(ptr %src,ptr @renderPlane,i64 %size)
  call void @apply_wave(ptr %ampTable,i64 %n,i64 %ch)
  call void @put_data(ptr %dst,ptr @renderPlane,i64 %size)
  br label %done
done:
  ret void
}

define internal void @readout(ptr readonly %table,i8 %word) {
entry:
  %w = zext i8 %word to i64
  %hi = udiv i64 %w,9
  %div = udiv i64 %w,3
  %mid = urem i64 %div,3
  %lo = urem i64 %w,3
  %second = add i64 %mid,3
  %third = add i64 %lo,6
  %a = getelementptr [9 x double],ptr %table,i64 %hi
  %b = getelementptr [9 x double],ptr %table,i64 %second
  %c = getelementptr [9 x double],ptr %table,i64 %third
  %x = load <9 x double>,ptr %a,align 8
  %y = load <9 x double>,ptr %b,align 8
  %z = load <9 x double>,ptr %c,align 8
  ; Preserve the graph's axis order, including the initial positive zero.
  %s = fadd <9 x double> zeroinitializer,%x
  %t = fadd <9 x double> %s,%y
  %r = fadd <9 x double> %t,%z
  store <9 x double> %r,ptr @renderHead,align 64
  ret void
}

@routeKind = internal global [303 x i8] zeroinitializer
; A bypass word reproduces the complete underlying joint observation.
define internal void @relay(ptr %in,ptr %out,i64 %n) {
  call void @get_data(ptr %in,ptr @renderPlane,i64 %n)
  call void @put_data(ptr %out,ptr @renderPlane,i64 %n)
  ret void
}
@keepAC = private constant [14 x i8] c"JOINT_KEEP_AC\00"
define i32 @main(i32 %argc,ptr %argv) {
entry:
  %opt = call ptr @getenv(ptr @keepAC)
  %present = icmp ne ptr %opt,null
  br i1 %present,label %flag,label %argscheck
flag:
  %char = load i8,ptr %opt
  %one = icmp eq i8 %char,49
  call void @require(i1 %one)
  %tailp = getelementptr i8,ptr %opt,i64 1
  %nul = load i8,ptr %tailp
  %single = icmp eq i8 %nul,0
  call void @require(i1 %single)
  br label %argscheck
argscheck:
  %args = icmp eq i32 %argc,4
  call void @require(i1 %args)
  %f = call ptr @open_arg(ptr %argv,i64 1,ptr @rbWave)
  call void @get_data(ptr %f,ptr @modelHeader,i64 16)
  %magic = load i32,ptr @modelHeader
  %area = load i32,ptr getelementptr (i32,ptr @modelHeader,i64 1)
  %count = load i32,ptr getelementptr (i32,ptr @modelHeader,i64 2)
  %channels = load i32,ptr getelementptr (i32,ptr @modelHeader,i64 3)
  %old = icmp eq i32 %magic,825511499
  %routed = icmp eq i32 %magic,842288715
  %conflict = and i1 %present,%routed
  %allowed = xor i1 %conflict,true
  call void @require(i1 %allowed)
  %id = or i1 %old,%routed
  %bound = select i1 %routed,i8 55,i8 27
  %am = sub i32 %area,1
  %nm = sub i32 %count,1
  %sizeok = icmp ult i32 %am,8294400
  %lenok = icmp ult i32 %nm,303
  %chok = icmp ule i32 %channels,2
  call void @require(i1 %id)
  call void @require(i1 %sizeok)
  call void @require(i1 %lenok)
  call void @require(i1 %chok)
  %n = zext i32 %area to i64
  %frames = zext i32 %count to i64
  %ch = zext i32 %channels to i64
  %cols = add i64 %ch,7
  %edges = mul i64 %cols,3
  %headBytes = mul i64 %edges,24
  call void @get_data(ptr %f,ptr @frozenHead,i64 %headBytes)
  %headN = mul i64 %edges,3
  call void @check_knots(ptr @frozenHead,i64 %headN)
  call void @prepare_head(ptr @frozenHead,i64 %edges)
  br label %tail
tail:
  call void @pair_amplitudes(ptr %f,i64 %ch)
  %length = mul i64 %frames,2
  call void @get_data(ptr %f,ptr @extent16,i64 %length)
  call void @get_data(ptr %f,ptr @words,i64 %frames)
  call void @end_file(ptr %f,i1 true)
  %silent = icmp eq i64 %ch,0
  %div = select i1 %silent,i64 1,i64 %ch
  br label %check
check:
  %j = phi i64 [0,%tail],[%jn,%check]
  %wp = getelementptr i8,ptr @words,i64 %j
  %v = load i8,ptr %wp
  %valid = icmp ult i8 %v,%bound
  %kind = udiv i8 %v,27
  %trits = urem i8 %v,27
  %kp = getelementptr i8,ptr @routeKind,i64 %j
  store i8 %kind,ptr %kp
  store i8 %trits,ptr %wp
  %sp = getelementptr i16,ptr @extent16,i64 %j
  %extent = load i16,ptr %sp
  %ns = zext i16 %extent to i64
  %rem = urem i64 %ns,%div
  %aligned = icmp eq i64 %rem,0
  %zero = icmp eq i64 %ns,0
  %track = icmp eq i1 %zero,%silent
  %fits = icmp ule i64 %ns,8192
  call void @require(i1 %valid)
  call void @require(i1 %aligned)
  call void @require(i1 %track)
  call void @require(i1 %fits)
  %jn = add i64 %j,1
  %checked = icmp eq i64 %jn,%frames
  br i1 %checked,label %open,label %check
open:
  %audio = call ptr @open_arg(ptr %argv,i64 2,ptr @rbWave)
  %pcm = call ptr @open_arg(ptr %argv,i64 3,ptr @writeBin)
  %src = call ptr @fopen(ptr @inputPipe,ptr @rbWave)
  %dst = call ptr @fopen(ptr @outputPipe,ptr @writeBin)
  %inok = icmp ne ptr %src,null
  %outok = icmp ne ptr %dst,null
  call void @require(i1 %inok)
  call void @require(i1 %outok)
  br label %frame
frame:
  %i = phi i64 [0,%open],[%next,%advance]
  %w = getelementptr i8,ptr @words,i64 %i
  %word = load i8,ptr %w
  %q = getelementptr i16,ptr @extent16,i64 %i
  %num = load i16,ptr %q
  %samples = zext i16 %num to i64
  %choice = getelementptr i8,ptr @routeKind,i64 %i
  %which = load i8,ptr %choice
  %copy = icmp eq i8 %which,2
  br i1 %copy,label %passthrough,label %learned
passthrough:
  call void @relay(ptr %src,ptr %dst,i64 %n)
  call void @relay(ptr %src,ptr %dst,i64 %n)
  call void @relay(ptr %src,ptr %dst,i64 %n)
  %audioBytes = mul i64 %samples,2
  call void @relay(ptr %audio,ptr %pcm,i64 %audioBytes)
  br label %advance
learned:
  %preserve = icmp eq i8 %which,1
  %useAC = or i1 %present,%preserve
  call void @readout(ptr @frozenHead,i8 %word)
  call void @render_rgb(ptr %src,ptr %dst,i64 %n,i64 0,i1 %useAC)
  call void @render_rgb(ptr %src,ptr %dst,i64 %n,i64 1,i1 %useAC)
  call void @render_rgb(ptr %src,ptr %dst,i64 %n,i64 2,i1 %useAC)
  call void @render_pcm(ptr @frozenAmp,ptr %audio,ptr %pcm,i64 %samples,i64 %ch)
  br label %advance
advance:
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%frames
  br i1 %done,label %finish,label %frame
finish:
  call void @end_file(ptr %src,i1 true)
  call void @end_file(ptr %audio,i1 true)
  call void @end_file(ptr %dst,i1 false)
  call void @end_file(ptr %pcm,i1 false)
  ret i32 0
}
