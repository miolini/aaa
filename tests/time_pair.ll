; Compare signed temporal changes in two registered native GBR captures.
; A channel is stable within 3 levels, strongly changed from 32 onward.
@ref1 = internal global [24883200 x i8] zeroinitializer,align 64
@out0 = internal global [24883200 x i8] zeroinitializer,align 64
@out1 = internal global [24883200 x i8] zeroinitializer,align 64
@row_fmt = internal constant [36 x i8] c"%llu %llu %llu %llu %llu %llu %llu\0A\00"
declare i32 @printf(ptr,...)
declare i32 @strcmp(ptr,ptr)
declare i32 @llvm.abs.i32(i32,i1 immarg)
@hd_arg = internal constant [5 x i8] c"1080\00"
@uhd_arg = internal constant [5 x i8] c"2160\00"

define internal void @read_plane(ptr %args,i64 %pos,ptr %dst,i64 %len) {
  %fp = call ptr @open(ptr %args,i64 %pos,ptr @rb)
  call void @read_exact(ptr %fp,ptr %dst,i64 %len)
  call void @finish(ptr %fp,i1 true)
  ret void
}

define internal i32 @change(ptr %a,ptr %b,i64 %i) {
  %p = getelementptr i8,ptr %a,i64 %i
  %q = getelementptr i8,ptr %b,i64 %i
  %x = load i8,ptr %p
  %y = load i8,ptr %q
  %u = zext i8 %x to i32
  %v = zext i8 %y to i32
  %diff = sub i32 %v,%u
  ret i32 %diff
}

define i32 @main(i32 %argc,ptr %args) {
entry:
  %ok = icmp eq i32 %argc,6
  call void @require(i1 %ok)
  %s = call ptr @arg(ptr %args,i64 1)
  %a = call i32 @strcmp(ptr %s,ptr @hd_arg)
  %b = call i32 @strcmp(ptr %s,ptr @uhd_arg)
  %hd = icmp eq i32 %a,0
  %uhd = icmp eq i32 %b,0
  %legal = or i1 %hd,%uhd
  call void @require(i1 %legal)
  %len = select i1 %hd,i64 6220800,i64 24883200
  call void @read_plane(ptr %args,i64 2,ptr @plane,i64 %len)
  call void @read_plane(ptr %args,i64 3,ptr @ref1,i64 %len)
  call void @read_plane(ptr %args,i64 4,ptr @out0,i64 %len)
  call void @read_plane(ptr %args,i64 5,ptr @out1,i64 %len)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %stable = phi i64 [0,%entry],[%ns,%loop]
  %false = phi i64 [0,%entry],[%nf,%loop]
  %strong = phi i64 [0,%entry],[%nt,%loop]
  %missed = phi i64 [0,%entry],[%nm,%loop]
  %wrong = phi i64 [0,%entry],[%nw,%loop]
  %error = phi i64 [0,%entry],[%ne,%loop]
  %ref = call i32 @change(ptr @plane,ptr @ref1,i64 %i)
  %dec = call i32 @change(ptr @out0,ptr @out1,i64 %i)
  %r = call i32 @llvm.abs.i32(i32 %ref,i1 false)
  %d = call i32 @llvm.abs.i32(i32 %dec,i1 false)
  %quiet = icmp ule i32 %r,3
  %big = icmp uge i32 %d,32
  %spurious = and i1 %quiet,%big
  %loud = icmp uge i32 %r,32
  %flat = icmp ule i32 %d,3
  %lost = and i1 %loud,%flat
  %prod = mul i32 %ref,%dec
  %flip = icmp slt i32 %prod,0
  %pair = and i1 %loud,%big
  %reverse = and i1 %pair,%flip
  %e = sub i32 %ref,%dec
  %ae = call i32 @llvm.abs.i32(i32 %e,i1 false)
  %ds = zext i1 %quiet to i64
  %df = zext i1 %spurious to i64
  %dt = zext i1 %loud to i64
  %dm = zext i1 %lost to i64
  %dw = zext i1 %reverse to i64
  %de = zext i32 %ae to i64
  %ns = add i64 %stable,%ds
  %nf = add i64 %false,%df
  %nt = add i64 %strong,%dt
  %nm = add i64 %missed,%dm
  %nw = add i64 %wrong,%dw
  %ne = add i64 %error,%de
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%len
  br i1 %done,label %report,label %loop
report:
  %rc = call i32 (ptr,...) @printf(ptr @row_fmt,i64 %len,i64 %ns,i64 %nf,i64 %nt,i64 %nm,i64 %nw,i64 %ne)
  %success = icmp sgt i32 %rc,0
  call void @require(i1 %success)
  ret i32 0
}
