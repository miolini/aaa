; Train using a checked joint vector and its complete source, or decode
; from the expanded weights and codes alone. All offsets are fixed.
declare void @joint_picture(ptr,ptr,i64,i64,i64,i64,i64,i64,i64,i64,i64,ptr,float,float)
declare void @u100_moments(ptr,ptr,i64,i64,ptr)
declare i32 @u100_path(ptr,i64,ptr)
declare void @u100_color(ptr,i64,i64,ptr,ptr)
declare void @u100_mix(ptr,ptr,i64,i64,ptr,ptr,ptr,i1)
declare i32 @strcmp(ptr,ptr)
declare void @v100_observe(ptr,ptr,i64,i64,ptr,ptr)
declare void @v100_fit(ptr,ptr,i64,ptr,ptr)
declare void @v100_apply(ptr,i64,i64,ptr,ptr)
declare void @r100_sum(ptr,ptr,i64,ptr)
declare void @r100_fit(ptr,i64,i64,i64,ptr)
declare void @r100_apply(ptr,i64,i64,i64,ptr)
@rankmode = internal constant [7 x i8] c"refine\00"
@errors = internal global [24883200 x float] zeroinitializer,align 64
@shared = internal global [126000 x i8] zeroinitializer,align 64
@calibmode = internal constant [10 x i8] c"calibrate\00"
@hist = internal global [2949120 x i32] zeroinitializer,align 64
@pairs = internal global [5898240 x i32] zeroinitializer,align 64
@axisgrid = internal global [11910 x i8] zeroinitializer,align 64
@edges = internal alias [195 x i16], ptr getelementptr (i8,ptr @axisgrid,i64 11520)
@exclusive = internal constant [4 x i8] c"wbx\00"
@fitmode = internal constant [4 x i8] c"fit\00"
@truth = internal global [24883200 x i8] zeroinitializer,align 64
@moments = internal global [3840 x <4 x float>] zeroinitializer,align 64
@bank = internal global [303 x [142 x i8]] zeroinitializer,align 64

; The signed hidden coordinate and its two independently trained
; endpoints use a symmetric range. Unused native positions are zero.
define internal void @check_rank(i64 %rank,i64 %w,i64 %h) {
entry:
  %size = mul i64 %rank,25200
  %none = icmp eq i64 %size,0
  br i1 %none,label %end,label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %p = getelementptr i8,ptr @shared,i64 %i
  %val = load i8,ptr %p
  %sym = icmp ne i8 %val,-128
  %slot = urem i64 %i,25200
  %vertical = icmp ult i64 %slot,2160
  %pos = sub i64 %slot,2160
  %col = urem i64 %pos,3840
  %xok = icmp ult i64 %col,%w
  %yok = icmp ult i64 %slot,%h
  %used = select i1 %vertical,i1 %yok,i1 %xok
  %zero = icmp eq i8 %val,0
  %valid = select i1 %used,i1 %sym,i1 %zero
  call void @require(i1 %valid)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%size
  br i1 %done,label %end,label %loop
end:
  ret void
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %train = icmp eq i32 %argc,4
  %read = icmp eq i32 %argc,3
  %args = or i1 %train,%read
  call void @require(i1 %args)
  %f = call ptr @open(ptr %argv,i64 1,ptr @rb)
  call void @read_exact(ptr %f,ptr @jwire,i64 48)
  %n = call i64 @get(i64 3)
  %long = icmp eq i64 %n,303
  %short = icmp eq i64 %n,300
  %either = or i1 %long,%short
  call void @require(i1 %either)
  %len = select i1 %long,i64 124344,i64 124326
  %amount = sub i64 %len,48
  %p = getelementptr i8,ptr @jwire,i64 48
  call void @read_exact(ptr %f,ptr %p,i64 %amount)
  call void @validate_joint(i64 %len)
  %total = mul i64 %n,142
  br i1 %train,label %fit,label %restore
fit:
  %cmd = call ptr @arg(ptr %argv,i64 3)
  %cmp = call i32 @strcmp(ptr %cmd,ptr @fitmode)
  %mode = icmp eq i32 %cmp,0
  %cmp2 = call i32 @strcmp(ptr %cmd,ptr @calibmode)
  %other = icmp eq i32 %cmp2,0
  %cmp3 = call i32 @strcmp(ptr %cmd,ptr @rankmode)
  %higher = icmp eq i32 %cmp3,0
  %old = or i1 %mode,%other
  %recognized = or i1 %old,%higher
  call void @require(i1 %recognized)
  %source = call ptr @open(ptr %argv,i64 2,ptr @rb)
  br i1 %mode,label %head,label %restore
restore:
  %input = phi ptr [null,%entry],[%source,%fit]
  %want = phi i1 [false,%entry],[%higher,%fit]
  call void @read_exact(ptr %f,ptr @bank,i64 %total)
  br label %check
check:
  %j = phi i64 [0,%restore],[%after,%check]
  %hptr = getelementptr [142 x i8],ptr @bank,i64 %j,i64 8
  %v = load i16,ptr %hptr,align 2
  %valid = icmp ule i16 %v,1
  call void @require(i1 %valid)
  %after = add i64 %j,1
  %end = icmp eq i64 %after,%n
  br i1 %end,label %extension,label %check
extension:
  %r = call i64 @fread(ptr @axisgrid,i64 1,i64 11910,ptr %f)
  %none = icmp eq i64 %r,0
  %full = icmp eq i64 %r,11910
  %wanted = select i1 %want,i1 %full,i1 %none
  %validext = or i1 %read,%wanted
  call void @require(i1 %validext)
  %exact = or i1 %none,%full
  call void @require(i1 %exact)
  %extent = call i64 @fread(ptr @shared,i64 1,i64 126000,ptr %f)
  %empty = icmp eq i64 %extent,0
  %multiple = urem i64 %extent,25200
  %integral = icmp eq i64 %multiple,0
  %hasaxis = and i1 %full,%read
  %present = and i1 %integral,%hasaxis
  %sizeok = or i1 %empty,%present
  call void @require(i1 %sizeok)
  %layers = udiv i64 %extent,25200
  %cal = and i1 %train,%none
  br label %verify
verify:
  %k = phi i64 [0,%extension],[%kn,%verify]
  %ptr = getelementptr i16,ptr @edges,i64 %k
  %e = load i16,ptr %ptr,align 2
  %center = urem i64 %k,65
  %pinned = icmp eq i64 %center,32
  %zero = icmp eq i16 %e,0
  %shift = add i16 %e,2040
  %bounded = icmp ule i16 %shift,4080
  %legal = select i1 %pinned,i1 %zero,i1 %bounded
  call void @require(i1 %legal)
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,195
  br i1 %last,label %head,label %verify
head:
  %ref = phi ptr [%source,%fit],[%input,%verify]
  %apply = phi i1 [false,%fit],[%full,%verify]
  %calibrate = phi i1 [false,%fit],[%cal,%verify]
  %refine = phi i1 [false,%fit],[%want,%verify]
  %rank = phi i64 [0,%fit],[%layers,%verify]
  call void @finish(ptr %f,i1 true)
  %w = call i64 @get(i64 1)
  %h = call i64 @get(i64 2)
  call void @check_rank(i64 %rank,i64 %w,i64 %h)
  %ch = call i64 @get(i64 4)
  %samples = call i64 @get(i64 6)
  %flag = call i64 @get(i64 11)
  %ax = add i64 0,449
  %ay = add i64 0,253
  %bx = add i64 0,33
  %by = add i64 0,19
  %bt = add i64 0,8
  %a = mul i64 %ax,%ay
  %plane = mul i64 %bx,%by
  %b = mul i64 %plane,%bt
  %count = add i64 %a,%b
  %path = add i64 %count,3909
  %trajectory = getelementptr i8,ptr @jwire,i64 %path
  %contrast = lshr i64 %flag,16
  %slope = and i64 %flag,65535
  %boost = call float @fraction(i64 %contrast,float 100.0)
  %steep = uitofp i64 %slope to float
  %out = call ptr @stdout_file()
  br i1 %train,label %begin,label %sound
sound:
  call void @joint_pcm(ptr @audio,i64 %samples,i64 %ch,ptr @scratch,ptr @data,i64 %a,i64 %count,i1 false)
  %bytes = mul i64 %samples,%ch
  %lenpcm = shl i64 %bytes,1
  %pcm = call ptr @open(ptr %argv,i64 2,ptr @exclusive)
  call void @write_exact(ptr %pcm,ptr @audio,i64 %lenpcm)
  call void @finish(ptr %pcm,i1 false)
  br label %begin
begin:
  %area = mul i64 %w,%h
  %size = mul i64 %area,3
  br label %loop
loop:
  %i = phi i64 [0,%begin],[%next,%nextframe]
  %row = getelementptr [142 x i8],ptr @bank,i64 %i
  %color = getelementptr i8,ptr %row,i64 10
  %gate = getelementptr i8,ptr %row,i64 109
  call void @joint_picture(ptr @data,ptr @plane,i64 %w,i64 %h,i64 %n,i64 %i,i64 %ax,i64 %ay,i64 %bx,i64 %by,i64 %bt,ptr %trajectory,float %steep,float %boost)
  br i1 %train,label %learn,label %display
learn:
  call void @read_exact(ptr %ref,ptr @truth,i64 %size)
  br i1 %refine,label %correct,label %simple
simple:
  br i1 %calibrate,label %collect,label %position
collect:
  call void @v100_observe(ptr @truth,ptr @plane,i64 %w,i64 %h,ptr @hist,ptr @pairs)
  br label %nextframe
position:
  call void @u100_moments(ptr @truth,ptr @plane,i64 %w,i64 %h,ptr @moments)
  %use = call i32 @u100_path(ptr @moments,i64 %w,ptr %row)
  %active = icmp ne i32 %use,0
  br i1 %active,label %adapt,label %idle
idle:
  call void @llvm.memset.p0.i64(ptr %row,i8 0,i64 142,i1 false)
  br label %nextframe
adapt:
  call void @u100_color(ptr @truth,i64 %w,i64 %h,ptr %row,ptr %color)
  call void @u100_mix(ptr @truth,ptr @plane,i64 %w,i64 %h,ptr %row,ptr %color,ptr %gate,i1 true)
  br label %nextframe
display:
  br i1 %apply,label %correct,label %picture
correct:
  call void @v100_apply(ptr @plane,i64 %w,i64 %h,ptr @axisgrid,ptr @edges)
  br label %picture
picture:
  call void @u100_mix(ptr @truth,ptr @plane,i64 %w,i64 %h,ptr %row,ptr %color,ptr %gate,i1 false)
  br i1 %refine,label %accumulate,label %synthesize
accumulate:
  call void @r100_sum(ptr @truth,ptr @plane,i64 %size,ptr @errors)
  br label %nextframe
synthesize:
  call void @r100_apply(ptr @plane,i64 %w,i64 %h,i64 %rank,ptr @shared)
  call void @write_exact(ptr %out,ptr @plane,i64 %size)
  br label %nextframe
nextframe:
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %stop,label %loop
stop:
  br i1 %train,label %emit,label %exit
emit:
  call void @finish(ptr %ref,i1 true)
  call void @write_exact(ptr %out,ptr @jwire,i64 %len)
  call void @write_exact(ptr %out,ptr @bank,i64 %total)
  br i1 %calibrate,label %finishfit,label %finishrank
finishfit:
  call void @v100_fit(ptr @hist,ptr @pairs,i64 %w,ptr @axisgrid,ptr @edges)
  call void @write_exact(ptr %out,ptr @axisgrid,i64 11910)
  br label %exit
finishrank:
  br i1 %refine,label %rankfit,label %exit
rankfit:
  call void @r100_fit(ptr @errors,i64 %w,i64 %h,i64 %n,ptr @shared)
  call void @write_exact(ptr %out,ptr @axisgrid,i64 11910)
  call void @write_exact(ptr %out,ptr @shared,i64 126000)
  br label %exit
exit:
  call void @finish(ptr %out,i1 false)
  ret i32 0
}
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
