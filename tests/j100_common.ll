; J100, little endian. Header fields are checked before using any stride.
@jwire = internal global [126250 x i8] zeroinitializer, align 64
@magic = internal constant [4 x i8] c"J100"
@static = internal alias [965 x i16],getelementptr(i8,ptr @jwire,i64 48)
@resid = internal alias [965 x i16],getelementptr(i8,ptr @jwire,i64 1978)
@tokens = internal alias [121088 x i8],getelementptr(i8,ptr @jwire,i64 3908)
@data = internal global [121100 x [8 x float]] zeroinitializer, align 64
@audio = internal global [960000 x i16] zeroinitializer, align 64
@scratch = internal global [121100 x <4 x float>] zeroinitializer, align 64
declare void @joint_pcm(ptr,i64,i64,ptr,ptr,i64,i64,i1)
define internal i64 @get(i64 %i) {
  %p = getelementptr i32,ptr @jwire,i64 %i
  %v = load i32,ptr %p
  %out = zext i32 %v to i64
  ret i64 %out
}
define internal void @put(i64 %i,i64 %x) {
  %p = getelementptr i32,ptr @jwire,i64 %i
  %v = trunc i64 %x to i32
  store i32 %v,ptr %p
  ret void
}

; All packed controls are integers. The training weights have no units
; of bits. Each selected byte still drives all five synthesis curves.
define internal void @controls(i64 %detail,i64 %focus,i64 %slope,i64 %contrast,i64 %gain) {
  %a = icmp ule i64 %detail,150
  %b = icmp ule i64 %focus,5000
  %c = icmp ule i64 %slope,32
  %d = icmp uge i64 %slope,1
  %e = icmp ule i64 %contrast,200
  %f = icmp uge i64 %contrast,50
  %g = icmp ule i64 %gain,128
  %h = icmp uge i64 %gain,1
  call void @require(i1 %a)
  call void @require(i1 %b)
  call void @require(i1 %c)
  call void @require(i1 %d)
  call void @require(i1 %e)
  call void @require(i1 %f)
  call void @require(i1 %g)
  call void @require(i1 %h)
  ret void
}
define internal float @fraction(i64 %x,float %den) {
  %v = uitofp i64 %x to float
  %r = fdiv float %v,%den
  ret float %r
}
; The first pass requires positive support. During camera alignment some
; knots can lie outside the observed field and have zero support.
define internal void @verify_moments(ptr %p,i1 %first) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%inc,%loop]
  %ptr = getelementptr <4 x float>,ptr %p,i64 %i
  %vec = load <4 x float>,ptr %ptr,align 16
  %mass = extractelement <4 x float> %vec,i32 3
  %size = fcmp ole float %mass,1.0e+7
  %active = fcmp oge float %mass,0.5
  %ok = select i1 %first,i1 %active,i1 true
  %bound = fmul float %mass,260.0
  %max = insertelement <4 x float> poison,float %bound,i32 0
  %m = shufflevector <4 x float> %max,<4 x float> poison,<4 x i32> zeroinitializer
  %l = fcmp oge <4 x float> %vec,zeroinitializer
  %u = fcmp ole <4 x float> %vec,%m
  %test = and <4 x i1> %l,%u
  %mask = bitcast <4 x i1> %test to i4
  %legal = icmp eq i4 %mask,-1
  call void @require(i1 %size)
  call void @require(i1 %ok)
  call void @require(i1 %legal)
  %inc = add i64 %i,1
  %done = icmp eq i64 %inc,113597
  br i1 %done,label %end,label %loop
end:
  ret void
}
define internal void @check(i64 %n,i64 %ch,i64 %hz,i64 %samples,i64 %count) {
  %silent = icmp eq i64 %ch,0
  %mono = icmp eq i64 %ch,1
  %stereo = icmp eq i64 %ch,2
  %hz0 = icmp eq i64 %hz,0
  %hz44 = icmp eq i64 %hz,44100
  %hz48 = icmp eq i64 %hz,48000
  %s0 = icmp eq i64 %samples,0
  %s44 = icmp eq i64 %samples,441000
  %s48 = icmp eq i64 %samples,480000
  %s45 = icmp eq i64 %samples,450526
  %long = icmp eq i64 %n,303
  %none = and i1 %s0,%hz0
  %m = and i1 %hz44,%s44
  %t = and i1 %hz48,%s48
  %r = and i1 %hz44,%s45
  %u = select i1 %long,i1 %r,i1 %t
  %pair = and i1 %stereo,%u
  %one = and i1 %mono,%m
  %two = and i1 %silent,%none
  %other = or i1 %one,%two
  %short = xor i1 %long,true
  %allowed = and i1 %short,%other
  %ok = or i1 %allowed,%pair
  call void @require(i1 %ok)
  %room = icmp ule i64 %count,121088
  call void @require(i1 %room)
  ret void
}
define internal ptr @stdout_file() {
  %f = call ptr @fdopen(i32 1,ptr @wb)
  %ok = icmp ne ptr %f,null
  call void @require(i1 %ok)
  ret ptr %f
}
define internal i64 @decimal(ptr %s) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%inc,%digit]
  %a = phi i64 [0,%entry],[%v,%digit]
  %p = getelementptr i8,ptr %s,i64 %i
  %c = load i8,ptr %p
  %end = icmp eq i8 %c,0
  br i1 %end,label %done,label %digit
digit:
  %d = sub i8 %c,48
  %ok = icmp ult i8 %d,10
  call void @require(i1 %ok)
  %len = icmp ult i64 %i,8
  call void @require(i1 %len)
  %x = zext i8 %d to i64
  %t = mul i64 %a,10
  %v = add i64 %t,%x
  %inc = add i64 %i,1
  br label %loop
done:
  %nonempty = icmp ne i64 %i,0
  call void @require(i1 %nonempty)
  ret i64 %a
}

; All layouts use exactly 118613 symbols. The temporal mean scratch
; ends at 109500 in M100, inside the existing 121100 entry workspace.
@motion_magic = internal constant [4 x [4 x i8]] [ [4 x i8] c"M100", [4 x i8] c"M101", [4 x i8] c"M102", [4 x i8] c"M103" ]
; Profile zero is J100. Temporal count plus its mean plane must fit
; 121100 entries, and a single plane must fit 7232 entries.
define internal <5 x i64> @joint_dims(i64 %profile) {
  %moving = icmp ne i64 %profile,0
  %dims = select i1 %moving, <5 x i64> <i64 131,i64 103,i64 73,i64 60,i64 24>, <5 x i64> <i64 449,i64 253,i64 33,i64 19,i64 8>
  %wide = icmp eq i64 %profile,2
  %fast = icmp eq i64 %profile,3
  %fine = icmp eq i64 %profile,4
  %a = select i1 %wide, <5 x i64> <i64 95,i64 75,i64 104,i64 67,i64 16>, <5 x i64> %dims
  %b = select i1 %fast, <5 x i64> <i64 103,i64 85,i64 49,i64 38,i64 59>, <5 x i64> %a
  %c = select i1 %fine, <5 x i64> <i64 284,i64 227,i64 65,i64 49,i64 17>, <5 x i64> %b
  ret <5 x i64> %c
}

; Share wire validation and joint KAN expansion across both native paths.
declare void @joint_unpack(ptr,i64,ptr,ptr)
define internal void @load_joint(ptr %argv) {
  call i64 @read_layout(ptr %argv,i1 false)
  ret void
}
define internal i64 @read_layout(ptr %argv,i1 %allow_motion) {
  %fp = call ptr @open(ptr %argv,i64 1,ptr @rb)
  %len = call i64 @fread(ptr @jwire,i64 1,i64 126250,ptr %fp)
  call void @finish(ptr %fp,i1 true)
  %layout = call i64 @validate_layout(i64 %len,i1 %allow_motion)
  ret i64 %layout
}
define internal void @validate_joint(i64 %len) {
  call i64 @validate_layout(i64 %len,i1 false)
  ret void
}
define internal i64 @validate_layout(i64 %len,i1 %allow_motion) {
  %magic = load i32,ptr @magic,align 1
  %tag = load i32,ptr @jwire
  %same = icmp eq i32 %tag,%magic
  %tags = load <4 x i32>,ptr @motion_magic,align 1
  %first = insertelement <4 x i32> poison,i32 %tag,i32 0
  %all = shufflevector <4 x i32> %first,<4 x i32> poison,<4 x i32> zeroinitializer
  %matches = icmp eq <4 x i32> %tags,%all
  %bits = bitcast <4 x i1> %matches to i4
  %moving = icmp ne i4 %bits,0
  %suffix = load i8,ptr getelementptr(i8,ptr @jwire,i64 3)
  %index = sub i8 %suffix,48
  %id = zext i8 %index to i64
  %ordinal = add i64 %id,1
  %layout = select i1 %same,i64 0,i64 %ordinal
  %enabled = and i1 %moving,%allow_motion
  %valid = or i1 %same,%enabled
  call void @require(i1 %valid)
  %w = call i64 @get(i64 1)
  %h = call i64 @get(i64 2)
  %n = call i64 @get(i64 3)
  %ch = call i64 @get(i64 4)
  %hz = call i64 @get(i64 5)
  %samples = call i64 @get(i64 6)
  %mode = call i64 @get(i64 7)
  %gain = call i64 @get(i64 8)
  %p = call i64 @get(i64 9)
  %q = call i64 @get(i64 10)
  %flag = call i64 @get(i64 11)
  call void @benchmark_geometry(i64 %w,i64 %h,i64 %n,i64 %ch)
  ; Fixed nested support counts. Header fields never determine an allocation.
  %dims = call <5 x i64> @joint_dims(i64 %layout)
  %ax = extractelement <5 x i64> %dims,i32 0
  %ay = extractelement <5 x i64> %dims,i32 1
  %bx = extractelement <5 x i64> %dims,i32 2
  %by = extractelement <5 x i64> %dims,i32 3
  %bt = extractelement <5 x i64> %dims,i32 4
  %a = mul i64 %ax,%ay
  %plane = mul i64 %bx,%by
  %b = mul i64 %plane,%bt
  %count = add i64 %a,%b
  call void @check(i64 %n,i64 %ch,i64 %hz,i64 %samples,i64 %count)
  %d2 = getelementptr [8 x float],ptr @data,i64 %a
  %second = getelementptr i8,ptr @tokens,i64 %a
  %path = add i64 %count,3909
  %trajectory = getelementptr i8,ptr @jwire,i64 %path
  %motionbytes = mul i64 %n,6
  %payload = add i64 %path,%motionbytes
  %total = add i64 %payload,4
  %tail = getelementptr i8,ptr @jwire,i64 %payload
  %ntsc = icmp eq i64 %n,303
  %cif = icmp eq i64 %w,352
  %long = or i1 %ntsc,%cif
  %num = select i1 %long,i64 30000,i64 30
  %den = select i1 %long,i64 1001,i64 1
  %sizeok = icmp eq i64 %total,%len
  %ok1 = icmp eq i64 %p,%num
  %ok2 = icmp eq i64 %q,%den
  %focus = lshr i64 %mode,16
  %detail = and i64 %mode,65535
  %contrast = lshr i64 %flag,16
  %slope = and i64 %flag,65535
  call void @controls(i64 %detail,i64 %focus,i64 %slope,i64 %contrast,i64 %gain)
  %boost = call float @fraction(i64 %contrast,float 100.0)
  %steep = uitofp i64 %slope to float
  %padding = getelementptr i8,ptr %trajectory,i64 -1
  %pad = load i8,ptr %padding
  %ok3 = icmp eq i8 %pad,0
  call void @require(i1 %sizeok)
  call void @require(i1 %ok1)
  call void @require(i1 %ok2)
  call void @require(i1 %ok3)
  %sum = call i32 @aaa_checksum32(ptr @jwire,i64 %payload)
  %v = load i32,ptr %tail,align 1
  %intact = icmp eq i32 %sum,%v
  call void @require(i1 %intact)
  call void @joint_unpack(ptr @data,i64 %a,ptr @static,ptr @tokens)
  call void @joint_unpack(ptr %d2,i64 %b,ptr @resid,ptr %second)
  ret i64 %layout
}
