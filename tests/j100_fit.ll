declare void @joint_fold(ptr,ptr,i64,i64,i64,i64,i64)
declare void @joint_target(ptr,i64,i64,i64,i64,i64,i64,float)
declare void @joint_focus(ptr,ptr,i64,float,i64,i64,i64,i64)
declare void @joint_load(ptr,ptr,i64)
declare void @joint_kan_fit(ptr,ptr,i64,ptr,i64,ptr,ptr)
declare void @joint_wave_fit(ptr,i64,i64,ptr,i64,i64,ptr,ptr)
@weights = internal global [4096 x float] zeroinitializer,align 64
@enc = internal global [121100 x [8 x float]] zeroinitializer,align 64
@adj = internal global [113597 x <4 x float>] zeroinitializer,align 64
@base = internal global [121100 x <4 x float>] zeroinitializer,align 64

define internal i64 @number(ptr %v,i64 %i) {
  %s = call ptr @arg(ptr %v,i64 %i)
  %x = call i64 @decimal(ptr %s)
  ret i64 %x
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %normal = icmp eq i32 %argc,15
  %moving = icmp eq i32 %argc,16
  %args = or i1 %normal,%moving
  call void @require(i1 %args)
  br i1 %moving,label %option,label %parse
option:
  %profile = call i64 @number(ptr %argv,i64 15)
  %slot = sub i64 %profile,1
  %known = icmp ult i64 %slot,4
  call void @require(i1 %known)
  br label %parse
parse:
  %layout = phi i64 [0,%entry],[%profile,%option]
  %w = call i64 @number(ptr %argv,i64 4)
  %h = call i64 @number(ptr %argv,i64 5)
  %n = call i64 @number(ptr %argv,i64 6)
  %ch = call i64 @number(ptr %argv,i64 7)
  %hz = call i64 @number(ptr %argv,i64 8)
  %detail = call i64 @number(ptr %argv,i64 9)
  %gain = call i64 @number(ptr %argv,i64 10)
  call void @benchmark_geometry(i64 %w,i64 %h,i64 %n,i64 %ch)
  %focus = call i64 @number(ptr %argv,i64 12)
  %slope = call i64 @number(ptr %argv,i64 13)
  %contrast = call i64 @number(ptr %argv,i64 14)
  call void @controls(i64 %detail,i64 %focus,i64 %slope,i64 %contrast,i64 %gain)
  %scale = call float @fraction(i64 %detail,float 100.0)
  %emphasis = call float @fraction(i64 %focus,float 1000.0)
  %upper = shl i64 %focus,16
  %mode = or i64 %detail,%upper
  %high = shl i64 %contrast,16
  %render = or i64 %high,%slope
  %model = call ptr @open(ptr %argv,i64 1,ptr @rb)
  call void @read_exact(ptr %model,ptr @weights,i64 16384)
  call void @finish(ptr %model,i1 true)
  br label %verify
verify:
  %k = phi i64 [3400,%parse],[%nk,%verify]
  %wp = getelementptr float,ptr @weights,i64 %k
  %x = load float,ptr %wp
  %finite = fcmp oge float %x,-64.0
  %small = fcmp ole float %x,64.0
  call void @require(i1 %finite)
  call void @require(i1 %small)
  %nk = add i64 %k,1
  %checked = icmp eq i64 %nk,3425
  br i1 %checked,label %start,label %verify
start:
  %pcm = call ptr @open(ptr %argv,i64 3,ptr @rb)
  %bytes = call i64 @fread(ptr @audio,i64 1,i64 1920000,ptr %pcm)
  call void @finish(ptr %pcm,i1 true)
  %silent = icmp eq i64 %ch,0
  %nc = select i1 %silent,i64 1,i64 %ch
  %samples16 = lshr i64 %bytes,1
  %samples = udiv i64 %samples16,%nc
  %ns = mul i64 %samples,%ch
  %expected = shl i64 %ns,1
  %complete = icmp eq i64 %expected,%bytes
  call void @require(i1 %complete)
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
  %curve = call ptr @open(ptr %argv,i64 11,ptr @rb)
  call void @read_exact(ptr %curve,ptr %trajectory,i64 %motionbytes)
  call void @finish(ptr %curve,i1 true)
  %fp = call ptr @open(ptr %argv,i64 2,ptr @rb)
  br label %loop
loop:
  %i = phi i64 [0,%start],[%inc,%loop]
  call void @read_exact(ptr %fp,ptr @adj,i64 1817552)
  call void @verify_moments(ptr @adj,i1 false)
  call void @joint_fold(ptr @adj,ptr @base,i64 %ax,i64 %ay,i64 1,i64 %i,i64 %n)
  call void @joint_fold(ptr @adj,ptr @scratch,i64 %bx,i64 %by,i64 %bt,i64 %i,i64 %n)
  %inc = add i64 %i,1
  %end = icmp eq i64 %inc,%n
  br i1 %end,label %solve,label %loop
solve:
  call void @finish(ptr %fp,i1 true)
  call void @joint_target(ptr @base,i64 %ax,i64 %ay,i64 1,i64 %w,i64 %h,i64 %n,float %scale)
  call void @joint_target(ptr @scratch,i64 %bx,i64 %by,i64 %bt,i64 %w,i64 %h,i64 %n,float %scale)
  call void @joint_focus(ptr @base,ptr @scratch,i64 %b,float %emphasis,i64 %ax,i64 %ay,i64 %bx,i64 %by)
  call void @joint_load(ptr @base,ptr @data,i64 %a)
  call void @joint_load(ptr @scratch,ptr %d2,i64 %b)
  call void @joint_pcm(ptr @audio,i64 %samples,i64 %ch,ptr @scratch,ptr @data,i64 %a,i64 %count,i1 true)
  call void @joint_kan_fit(ptr @data,ptr @enc,i64 %a,ptr @weights,i64 %gain,ptr @static,ptr @tokens)
  call void @joint_kan_fit(ptr %d2,ptr @enc,i64 %b,ptr @weights,i64 %gain,ptr @resid,ptr %second)
  ; Both contiguous banks are indexed by the original joint symbols.
  call void @joint_wave_fit(ptr @audio,i64 %samples,i64 %ch,ptr @scratch,i64 %a,i64 %count,ptr @static,ptr @tokens)
  %idx = sub i64 %layout,1
  %which = getelementptr [4 x i8],ptr @motion_magic,i64 %idx
  %kind = select i1 %moving,ptr %which,ptr @magic
  %tag = load i32,ptr %kind,align 1
  store i32 %tag,ptr @jwire
  call void @put(i64 1,i64 %w)
  call void @put(i64 2,i64 %h)
  call void @put(i64 3,i64 %n)
  call void @put(i64 4,i64 %ch)
  call void @put(i64 5,i64 %hz)
  call void @put(i64 6,i64 %samples)
  call void @put(i64 7,i64 %mode)
  call void @put(i64 8,i64 %gain)
  call void @put(i64 9,i64 %num)
  call void @put(i64 10,i64 %den)
  call void @put(i64 11,i64 %render)
  %sum = call i32 @aaa_checksum32(ptr @jwire,i64 %payload)
  store i32 %sum,ptr %tail,align 1
  %out = call ptr @stdout_file()
  call void @write_exact(ptr %out,ptr @jwire,i64 %total)
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
