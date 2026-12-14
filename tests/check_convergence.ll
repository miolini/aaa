; Evaluate the same lattice at each transition radius. Count ties apart
; from other deviations, since the cubic assigns half at an exact jump.
declare void @relax_s2(float,float,float,ptr)
declare float @hard(float)
declare float @llvm.fabs.f32(float)
declare double @llvm.fabs.f64(double)
declare i32 @printf(ptr,...)
@fmt = private constant [22 x i8] c"%.8f\09%d\09%d\09%.9f\09%.9f\0A\00"
define internal double @sweep(float %radius) {
entry:
  %tmp = alloca [3 x float]
  %gp = getelementptr float,ptr %tmp,i32 1
  br label %scan
scan:
  %k = phi i32 [-1048576,%entry],[%kn,%scan]
  %ties = phi i32 [0,%entry],[%nt,%scan]
  %other = phi i32 [0,%entry],[%nm,%scan]
  %total = phi double [0.0,%entry],[%sum,%scan]
  %weight = phi double [0.0,%entry],[%mass,%scan]
  %good = phi i1 [true,%entry],[%ok,%scan]
  %a = sitofp i32 %k to float
  %x = fmul float %a,0.001953125
  %ref = call float @hard(float %x)
  call void @relax_s2(float %x,float 1.0,float %radius,ptr %tmp)
  %y = load float,ptr %tmp
  %grad = load float,ptr %gp
  %diff = fsub float %y,%ref
  %err = call float @llvm.fabs.f32(float %diff)
  %tie = fcmp oeq float %err,0.5
  %nt0 = zext i1 %tie to i32
  %nt = add i32 %ties,%nt0
  %adjust = select i1 %tie,float 0.0,float %err
  %miss = fcmp ogt float %adjust,0.0
  %nm0 = zext i1 %miss to i32
  %nm = add i32 %other,%nm0
  %e = fpext float %adjust to double
  %sum = fadd double %total,%e
  %gd = fpext float %grad to double
  %mass = fadd double %weight,%gd
  %bounded = fcmp ole float %err,0.5
  %positive = fcmp oge float %grad,0.0
  %valid = and i1 %bounded,%positive
  %ok = and i1 %good,%valid
  %kn = add i32 %k,1
  %last = icmp eq i32 %k,1048576
  br i1 %last,label %finish,label %scan
finish:
  %integral = fmul double %mass,0.001953125
  %d = fsub double %integral,4094.0
  %abs = call double @llvm.fabs.f64(double %d)
  %within = fcmp olt double %abs,4.1
  %jumps = icmp eq i32 %nt,4094
  %check = and i1 %within,%jumps
  %pass = and i1 %check,%ok
  %rd = fpext float %radius to double
  call i32 (ptr,...) @printf(ptr @fmt,double %rd,i32 %nt,i32 %nm,double %sum,double %integral)
  %out = select i1 %pass,double %sum,double -1.0
  ret double %out
}

define i32 @main() {
  %a = call double @sweep(float 0.25)
  %b = call double @sweep(float 0.125)
  %c = call double @sweep(float 0.0625)
  %d = call double @sweep(float 0.03125)
  %p = fcmp ogt double %a,%b
  %q = fcmp ogt double %b,%c
  %r = fcmp ogt double %c,%d
  %s = fcmp oge double %d,0.0
  %u = and i1 %p,%q
  %v = and i1 %r,%s
  %ok = and i1 %u,%v
  %rc = select i1 %ok,i32 0,i32 1
  ret i32 %rc
}
