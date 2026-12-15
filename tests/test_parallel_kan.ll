declare void @analysis_basis(ptr,ptr,ptr,ptr,i64,i64)
@inputs = internal global [1212 x double] zeroinitializer
@basisBins = internal global [1212 x i64] zeroinitializer
@lefts = internal global [1212 x double] zeroinitializer
@rights = internal global [1212 x double] zeroinitializer

define internal void @assert_gpu(i1 %ok) {
  br i1 %ok,label %pass,label %bad
bad:
  call void @exit(i32 1)
  unreachable
pass:
  ret void
}

define internal void @check_basis(i64 %policy,i64 %n) {
entry:
  store i64 %policy,ptr @setting
  call void @analysis_basis(ptr @inputs,ptr @basisBins,ptr @lefts,ptr @rights,i64 %n,i64 %policy)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %x = call double @value(ptr @inputs,i64 %i)
  %b = call %JointBasis @joint_basis(double %x)
  %k = extractvalue %JointBasis %b,0
  %l = extractvalue %JointBasis %b,1
  %r = extractvalue %JointBasis %b,2
  %p = getelementptr i64,ptr @basisBins,i64 %i
  %g = load i64,ptr %p
  %a = call double @value(ptr @lefts,i64 %i)
  %d = call double @value(ptr @rights,i64 %i)
  %m = icmp eq i64 %k,%g
  %s = fcmp oeq double %l,%a
  %t = fcmp oeq double %r,%d
  call void @assert_gpu(i1 %m)
  call void @assert_gpu(i1 %s)
  call void @assert_gpu(i1 %t)
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%n
  br i1 %end,label %done,label %loop
done:
  ret void
}

define i32 @main() {
entry:
  call void @check_planes(i64 8294400)
  call void @check_planes(i64 2073600)
  call void @check_planes(i64 65537)
  call void @check_planes(i64 1)
  call void @seed()
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %step = sub i64 %i,96
  %real = sitofp i64 %step to double
  %v = fmul double %real,0.0078125
  %p = getelementptr double,ptr @inputs,i64 %i
  store double %v,ptr %p
  %next = add i64 %i,1
  %end = icmp eq i64 %next,1212
  br i1 %end,label %done,label %loop
done:
  call void @check_basis(i64 0,i64 1212)

  call void @check_edges(i64 3)
  call void @check_reduce(i64 3)
  call void @check_edges(i64 4)
  call void @check_reduce(i64 4)
  call void @check_basis(i64 22,i64 1212)
  call void @check_center(i64 0,i64 3)
  call void @check_center(i64 0,i64 4)
  call void @check_center(i64 2,i64 3)
  call void @check_center(i64 2,i64 4)
  call void @check_center(i64 7,i64 3)
  call void @check_center(i64 7,i64 4)

  call void @check_edges(i64 3)
  call void @check_reduce(i64 3)
  call void @check_edges(i64 4)
  call void @check_reduce(i64 4)
  call void @check_adjacent()
  ret i32 0
}

@pEdges = internal global [3636 x double] zeroinitializer
declare void @analysis_edges(ptr,ptr,ptr,ptr,ptr,i64,i64)
define internal void @check_edges(i64 %active) {
entry:
  ; Poison an absent waveform lane to expose accidental reads or writes.
  call void @llvm.memset.p0.i64(ptr @pEdges,i8 -1,i64 29088,i1 false)
  call void @analysis_edges(ptr @basisBins,ptr @lefts,ptr @rights,ptr @theta,ptr @pEdges,i64 303,i64 %active)
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %edge = urem i64 %i,12
  %lane = udiv i64 %edge,3
  %valid = icmp ult i64 %lane,%active
  %base = mul i64 %edge,9
  %index = udiv i64 %i,3
  %x = call double @value(ptr @inputs,i64 %index)
  %ref = call double @spline(i64 %base,double %x,double 0.0,i1 false)
  %v = call double @value(ptr @pEdges,i64 %i)
  %bits = bitcast double %v to i64
  %untouched = icmp eq i64 %bits,-1
  %equal = fcmp oeq double %ref,%v
  %ok = select i1 %valid,i1 %equal,i1 %untouched
  call void @assert_gpu(i1 %ok)
  %next = add i64 %i,1
  %end = icmp eq i64 %next,3636
  br i1 %end,label %done,label %loop
done:
  ret void
}

@pZ = internal global [909 x double] zeroinitializer
@fusedZ = internal global [909 x double] zeroinitializer
declare void @analysis_project(ptr,ptr,ptr,ptr,ptr,i64,i64)
declare void @analysis_reduce(ptr,ptr,i64,i64)
define internal void @check_reduce(i64 %active) {
entry:
  call void @analysis_reduce(ptr @pEdges,ptr @pZ,i64 303,i64 %active)
  call void @analysis_project(ptr @basisBins,ptr @lefts,ptr @rights,ptr @theta,ptr @fusedZ,i64 303,i64 %active)
  %ref = alloca [3 x double]
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %x = getelementptr [4 x double],ptr @inputs,i64 %i
  %y = getelementptr [3 x double],ptr @pZ,i64 %i
  call void @llvm.memset.p0.i64(ptr %ref,i8 0,i64 24,i1 false)
  call void @layer(i64 0,i64 3,i64 %active,i64 3,ptr %x,ptr %ref,ptr null,ptr null,i1 false)
  %a = load <3 x double>,ptr %ref,align 8
  %b = load <3 x double>,ptr %y,align 8
  %p = getelementptr [3 x double],ptr @fusedZ,i64 %i
  %v = load <3 x double>,ptr %p,align 8
  %same = fcmp oeq <3 x double> %v,%a
  %unfused = fcmp oeq <3 x double> %a,%b
  %matches = and <3 x i1> %same,%unfused
  %bits = bitcast <3 x i1> %matches to i3
  %ok = icmp eq i3 %bits,-1
  call void @assert_gpu(i1 %ok)
  %next = add i64 %i,1
  %end = icmp eq i64 %next,303
  br i1 %end,label %done,label %loop
done:
  ret void
}

@planeInput = internal global [24883200 x i8] zeroinitializer
@planePartial = internal global [768 x i64] zeroinitializer
@planeMean = internal global [3 x double] zeroinitializer
declare void @plane_sum(ptr,ptr,i64)
declare void @plane_mean(ptr,ptr,i64)
define internal void @check_planes(i64 %n) {
entry:
  %b = getelementptr i8,ptr @planeInput,i64 %n
  %r = getelementptr i8,ptr %b,i64 %n
  call void @llvm.memset.p0.i64(ptr @planeInput,i8 -1,i64 %n,i1 false)
  call void @llvm.memset.p0.i64(ptr %b,i8 0,i64 %n,i1 false)
  %last = sub i64 %n,1
  %end = getelementptr i8,ptr %b,i64 %last
  store i8 -7,ptr %end
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %s = phi i64 [0,%entry],[%sum,%loop]
  %v = trunc i64 %i to i8
  %x = xor i8 %v,73
  %p = getelementptr i8,ptr %r,i64 %i
  store i8 %x,ptr %p
  %w = zext i8 %x to i64
  %sum = add i64 %s,%w
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %check,label %loop
check:
  call void @plane_sum(ptr @planeInput,ptr @planePartial,i64 %n)
  call void @plane_mean(ptr @planePartial,ptr @planeMean,i64 %n)
  %num = uitofp i64 %sum to double
  %den = uitofp i64 %n to double
  %tail = fdiv double 249.0,%den
  %ramp = fdiv double %num,%den
  %green = call double @value(ptr @planeMean,i64 0)
  %blue = call double @value(ptr @planeMean,i64 1)
  %red = call double @value(ptr @planeMean,i64 2)
  %a = fcmp oeq double %green,255.0
  %d = fcmp oeq double %blue,%tail
  %e = fcmp oeq double %red,%ramp
  call void @assert_gpu(i1 %a)
  call void @assert_gpu(i1 %d)
  call void @assert_gpu(i1 %e)
  ret void
}

@pCentered = internal global [1212 x double] zeroinitializer
@pMid = internal constant [4 x double] [double 3.0,double 4.0,double 5.0,double 1.0]
@pExpand = internal constant [4 x double] [double 2.0,double 0.5,double 1.5,double 0.25]
declare void @analysis_center(ptr,ptr,ptr,ptr,ptr,i64,i64,i64)
define internal void @check_center(i64 %policy,i64 %active) {
entry:
  %origin = getelementptr double,ptr @theta,i64 297
  store double 0.375,ptr %origin
  call void @llvm.memset.p0.i64(ptr @pCentered,i8 -1,i64 9696,i1 false)
  call void @analysis_center(ptr @inputs,ptr @pCentered,ptr @theta,ptr @pMid,ptr @pExpand,i64 303,i64 %active,i64 %policy)
  %shift = icmp eq i64 %policy,2
  %range = icmp eq i64 %policy,7
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %lane = urem i64 %i,4
  %x = call double @value(ptr @inputs,i64 %i)
  %y = call double @value(ptr @pCentered,i64 %i)
  %m = call double @value(ptr @pMid,i64 %lane)
  %a = call double @value(ptr @pExpand,i64 %lane)
  %v = fsub double %x,0.375
  %delta = fsub double %x,%m
  %scaled = fmul double %delta,%a
  %wide = fadd double %scaled,4.0
  %basic = select i1 %shift,double %v,double %x
  %ref = select i1 %range,double %wide,double %basic
  %same = fcmp oeq double %ref,%y
  %bits = bitcast double %y to i64
  %absent = icmp eq i64 %bits,-1
  %used = icmp ult i64 %lane,%active
  %ok = select i1 %used,i1 %same,i1 %absent
  call void @assert_gpu(i1 %ok)
  %next = add i64 %i,1
  %end = icmp eq i64 %next,1212
  br i1 %end,label %done,label %loop
done:
  ret void
}

; Probe each representable neighbour on either side of all nine supports.
; Compare the support index with an integer oracle as well as joint_basis.
define internal void @check_adjacent() {
entry:
  br label %fill
fill:
  %i = phi i64 [0,%entry],[%next,%fill]
  %id = urem i64 %i,27
  %k = udiv i64 %id,3
  %which = urem i64 %id,3
  %delta = sub i64 %which,1
  %v = uitofp i64 %k to double
  %bits = bitcast double %v to i64
  %shift = add i64 %bits,%delta
  %first = icmp eq i64 %id,0
  %safe = select i1 %first,i64 -9223372036854775807,i64 %shift
  %p = getelementptr double,ptr @inputs,i64 %i
  store i64 %safe,ptr %p
  %next = add i64 %i,1
  %last = icmp eq i64 %next,1212
  br i1 %last,label %run,label %fill
run:
  call void @check_basis(i64 0,i64 1212)
  call void @check_edges(i64 4)
  call void @check_reduce(i64 4)
  call void @check_basis(i64 22,i64 1212)
  call void @check_edges(i64 4)
  call void @check_reduce(i64 4)
  br label %oracle
oracle:
  %j = phi i64 [0,%run],[%inc,%oracle]
  %t = urem i64 %j,27
  %a = udiv i64 %t,3
  %r = urem i64 %t,3
  %before = icmp eq i64 %r,0
  %positive = icmp ne i64 %a,0
  %left = and i1 %before,%positive
  %prev = sub i64 %a,1
  %q = select i1 %left,i64 %prev,i64 %a
  %edge = icmp eq i64 %q,8
  %expected = select i1 %edge,i64 7,i64 %q
  %at = getelementptr i64,ptr @basisBins,i64 %j
  %got = load i64,ptr %at
  %ok = icmp eq i64 %got,%expected
  call void @assert_gpu(i1 %ok)
  %inc = add i64 %j,1
  %end = icmp eq i64 %inc,1212
  br i1 %end,label %finish,label %oracle
finish:
  ret void
}
