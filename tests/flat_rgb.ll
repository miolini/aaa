; A0989. Count exact RGB plateaus on a fixed native 4 by 4 grid.
; Input is one complete pair of raw planar GBR frames.
@decoded = internal global [24883200 x i8] zeroinitializer,align 64
@fmt = internal constant [31 x i8] c"%llu %llu %llu %llu %llu %llu\0A\00"
declare i32 @printf(ptr,...)
declare i32 @strcmp(ptr,ptr)
declare i32 @llvm.abs.i32(i32,i1 immarg)
declare i32 @llvm.umax.i32(i32,i32)
declare i32 @llvm.umin.i32(i32,i32)
@hd = internal constant [5 x i8] c"1080\00"
@uhd = internal constant [5 x i8] c"2160\00"

; Return reference range, reconstruction range and total absolute error.
define internal <3 x i32> @component(i64 %base,i64 %width) {
entry:
  br label %sample
sample:
  %i = phi i64 [0,%entry],[%next,%sample]
  %rl = phi i32 [255,%entry],[%rmin,%sample]
  %rh = phi i32 [0,%entry],[%rmax,%sample]
  %dl = phi i32 [255,%entry],[%dmin,%sample]
  %dh = phi i32 [0,%entry],[%dmax,%sample]
  %e = phi i32 [0,%entry],[%sum,%sample]
  %y = lshr i64 %i,2
  %x = and i64 %i,3
  %row = mul i64 %y,%width
  %b = add i64 %row,%base
  %p = add i64 %b,%x
  %a = getelementptr i8,ptr @plane,i64 %p
  %z = getelementptr i8,ptr @decoded,i64 %p
  %r8 = load i8,ptr %a
  %d8 = load i8,ptr %z
  %r = zext i8 %r8 to i32
  %d = zext i8 %d8 to i32
  %rmin = call i32 @llvm.umin.i32(i32 %rl,i32 %r)
  %rmax = call i32 @llvm.umax.i32(i32 %rh,i32 %r)
  %dmin = call i32 @llvm.umin.i32(i32 %dl,i32 %d)
  %dmax = call i32 @llvm.umax.i32(i32 %dh,i32 %d)
  %diff = sub i32 %r,%d
  %abs = call i32 @llvm.abs.i32(i32 %diff,i1 false)
  %sum = add i32 %abs,%e
  %next = add i64 %i,1
  %done = icmp eq i64 %next,16
  br i1 %done,label %result,label %sample
result:
  %rr = sub i32 %rmax,%rmin
  %dr = sub i32 %dmax,%dmin
  %r0 = insertelement <3 x i32> poison,i32 %rr,i32 0
  %r1 = insertelement <3 x i32> %r0,i32 %dr,i32 1
  %r2 = insertelement <3 x i32> %r1,i32 %sum,i32 2
  ret <3 x i32> %r2
}

define i32 @main(i32 %argc,ptr %args) {
entry:
  %ok = icmp eq i32 %argc,4
  call void @require(i1 %ok)
  %s = call ptr @arg(ptr %args,i64 1)
  %a = call i32 @strcmp(ptr %s,ptr @hd)
  %b = call i32 @strcmp(ptr %s,ptr @uhd)
  %small = icmp eq i32 %a,0
  %large = icmp eq i32 %b,0
  %legal = or i1 %small,%large
  call void @require(i1 %legal)
  %width = select i1 %small,i64 1920,i64 3840
  %area = select i1 %small,i64 2073600,i64 8294400
  %size = mul i64 %area,3
  %rf = call ptr @open(ptr %args,i64 2,ptr @rb)
  call void @read_exact(ptr %rf,ptr @plane,i64 %size)
  call void @finish(ptr %rf,i1 true)
  %df = call ptr @open(ptr %args,i64 3,ptr @rb)
  call void @read_exact(ptr %df,ptr @decoded,i64 %size)
  call void @finish(ptr %df,i1 true)
  %count = lshr i64 %area,4
  %cols = lshr i64 %width,2
  %pitch = shl i64 %width,2
  br label %tile
tile:
  %t = phi i64 [0,%entry],[%nt,%tile]
  %busy = phi i64 [0,%entry],[%nb,%tile]
  %flat = phi i64 [0,%entry],[%nf,%tile]
  %lost = phi i64 [0,%entry],[%nl,%tile]
  %cost = phi i64 [0,%entry],[%nc,%tile]
  %all = phi i64 [0,%entry],[%na,%tile]
  %y = udiv i64 %t,%cols
  %x = urem i64 %t,%cols
  %row = mul i64 %y,%pitch
  %col = shl i64 %x,2
  %pg = add i64 %row,%col
  %pb = add i64 %pg,%area
  %pr = add i64 %pb,%area
  %g = call <3 x i32> @component(i64 %pg,i64 %width)
  %blue = call <3 x i32> @component(i64 %pb,i64 %width)
  %red = call <3 x i32> @component(i64 %pr,i64 %width)
  ; OR is sufficient for both the power of two threshold and zero test.
  %gb = or <3 x i32> %g,%blue
  %ranges = or <3 x i32> %gb,%red
  %rr = extractelement <3 x i32> %ranges,i32 0
  %dr = extractelement <3 x i32> %ranges,i32 1
  %detail = icmp uge i32 %rr,32
  %solid = icmp eq i32 %dr,0
  %gone = and i1 %detail,%solid
  %s1 = add <3 x i32> %g,%blue
  %s2 = add <3 x i32> %s1,%red
  %err = extractelement <3 x i32> %s2,i32 2
  %total = zext i32 %err to i64
  %part = select i1 %gone,i64 %total,i64 0
  %ib = zext i1 %detail to i64
  %iflat = zext i1 %solid to i64
  %il = zext i1 %gone to i64
  %nb = add i64 %busy,%ib
  %nf = add i64 %flat,%iflat
  %nl = add i64 %lost,%il
  %nc = add i64 %cost,%part
  %na = add i64 %all,%total
  %nt = add i64 %t,1
  %end = icmp eq i64 %nt,%count
  br i1 %end,label %report,label %tile
report:
  %rc = call i32 (ptr,...) @printf(ptr @fmt,i64 %count,i64 %nb,i64 %nf,i64 %nl,i64 %nc,i64 %na)
  %printed = icmp sgt i32 %rc,0
  call void @require(i1 %printed)
  ret i32 0
}
