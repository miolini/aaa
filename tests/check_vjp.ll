; Linked after the record validation and continuous forward pass of joint_replay.
declare void @coupling_back(ptr,ptr,ptr,ptr,i64)
@report = private constant [17 x i8] c"%d\09%.9g\09%.9g\09%d\0A\00"

; A centered difference may straddle a knot in either shear. Use it only
; on single segments, including the constant extensions outside the grid.
define internal i1 @same_segment(float %a,float %b) {
  %lo = call float @llvm.minnum.f32(float %a,float %b)
  %hi = call float @llvm.maxnum.f32(float %a,float %b)
  %a4 = fmul float %lo,4.0
  %b4 = fmul float %hi,4.0
  %l = call float @llvm.floor.f32(float %a4)
  %r = call float @llvm.floor.f32(float %b4)
  %eq = fcmp oeq float %l,%r
  %left = fcmp olt float %hi,-5.0e-1
  %right = fcmp ogt float %lo,5.0e-1
  %out = or i1 %left,%right
  %same = or i1 %eq,%out
  ret i1 %same
}
declare float @llvm.floor.f32(float)
declare float @llvm.minnum.f32(float,float)
declare float @llvm.maxnum.f32(float,float)
declare float @llvm.maximum.f32(float,float)

define internal i1 @verify_coupling(ptr %x,ptr %w,ptr %y) {
entry:
  %rows = alloca [100 x float],align 16
  %tmp = alloca [10 x float],align 16
  %up = alloca [10 x float],align 16
  %dn = alloca [10 x float],align 16
  %scratch = alloca [10 x float],align 16
  br label %row
row:
  %j = phi i32 [0,%entry],[%jn,%nextrow]
  %invmax = phi float [0.0,%entry],[%im,%nextrow]
  %base = mul i32 %j,10
  %grad = getelementptr float,ptr %rows,i32 %base
  %seed = insertelement <10 x float> zeroinitializer,float 1.0,i32 %j
  store <10 x float> %seed,ptr %grad,align 4
  call void @coupling_back(ptr %x,ptr %y,ptr %w,ptr %grad,i64 0)
  call void @llvm.memcpy.p0.p0.i64(ptr %tmp,ptr %grad,i64 40,i1 false)
  call void @coupling_back(ptr %x,ptr %y,ptr %w,ptr %tmp,i64 1)
  %res = load <10 x float>,ptr %tmp,align 4
  %delta = fsub <10 x float> %res,%seed
  br label %check
check:
  %k = phi i32 [0,%row],[%kn,%check]
  %m = phi float [%invmax,%row],[%im,%check]
  %err = extractelement <10 x float> %delta,i32 %k
  %abs = call float @llvm.fabs.f32(float %err)
  %im = call float @llvm.maximum.f32(float %abs,float %m)
  %kn = add i32 %k,1
  %done = icmp eq i32 %kn,10
  br i1 %done,label %nextrow,label %check
nextrow:
  %jn = add i32 %j,1
  %end = icmp eq i32 %jn,10
  br i1 %end,label %col,label %row
col:
  %i = phi i32 [0,%nextrow],[%inc,%emitcol]
  %max = phi float [0.0,%nextrow],[%mx,%emitcol]
  %count = phi i32 [0,%nextrow],[%cnt,%emitcol]
  %pass = phi i1 [true,%nextrow],[%ok,%emitcol]
  call void @llvm.memcpy.p0.p0.i64(ptr %tmp,ptr %x,i64 40,i1 false)
  %at = getelementptr float,ptr %tmp,i32 %i
  %v = load float,ptr %at
  %plus = fadd float %v,0x3F30000000000000
  %minus = fsub float %v,0x3F30000000000000
  store float %plus,ptr %at
  call void @roundtrip(ptr %tmp,ptr %w,ptr %up,ptr %scratch)
  store float %minus,ptr %at
  call void @roundtrip(ptr %tmp,ptr %w,ptr %dn,ptr %scratch)
  %safe = call i1 @same_segment(float %plus,float %minus)
  %direct = icmp ult i32 %i,6
  %first = or i1 %direct,%safe
  br label %segments
segments:
  %s = phi i32 [0,%col],[%sn,%segments]
  %prev = phi i1 [%first,%col],[%valid,%segments]
  %p = getelementptr float,ptr %up,i32 %s
  %q = getelementptr float,ptr %dn,i32 %s
  %a = load float,ptr %p
  %b = load float,ptr %q
  %stable = call i1 @same_segment(float %a,float %b)
  %valid = and i1 %prev,%stable
  %sn = add i32 %s,1
  %last = icmp eq i32 %sn,6
  br i1 %last,label %diff,label %segments
diff:
  %r = phi i32 [0,%segments],[%rn,%diff]
  %old = phi float [%max,%segments],[%mx,%diff]
  %prior = phi i1 [%pass,%segments],[%ok,%diff]
  %ap = getelementptr float,ptr %up,i32 %r
  %bp = getelementptr float,ptr %dn,i32 %r
  %aa = load float,ptr %ap
  %bb = load float,ptr %bp
  %d = fsub float %aa,%bb
  %fd = fmul float %d,2048.0
  %offset = mul i32 %r,10
  %pos = add i32 %offset,%i
  %gp = getelementptr float,ptr %rows,i32 %pos
  %g = load float,ptr %gp
  %e = fsub float %g,%fd
  %absd = call float @llvm.fabs.f32(float %e)
  %ad = select i1 %valid,float %absd,float 0.0
  %bigger = fcmp ogt float %ad,%old
  %mx = select i1 %bigger,float %ad,float %old
  %small = fcmp olt float %ad,0x3F50000000000000
  %ok = and i1 %small,%prior
  %rn = add i32 %r,1
  %atend = icmp eq i32 %rn,10
  br i1 %atend,label %emitcol,label %diff
emitcol:
  %n = select i1 %valid,i32 10,i32 0
  %cnt = add i32 %count,%n
  %inc = add i32 %i,1
  %finish = icmp eq i32 %inc,10
  br i1 %finish,label %result,label %col
result:
  %md = fpext float %mx to double
  %id = fpext float %im to double
  %close = fcmp olt float %im,0x3EB0000000000000
  %both = and i1 %ok,%close
  %status = zext i1 %both to i32
  call i32 (ptr,...) @printf(ptr @report,i32 %cnt,double %md,double %id,i32 %status)
  ret i1 %both
}
