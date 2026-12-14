; Test both coordinate ranges, shared error, large means and in place use.
@x = internal global [128 x float] zeroinitializer
@t = internal global [128 x float] zeroinitializer
@dy = internal global [128 x float] zeroinitializer
@dx = internal global [128 x float] zeroinitializer
@aux = internal global [10 x float] [float -0.5,float 0.25,float 0.75,float -0.125,float 1.0,float -1.0,float 0.125,float 0.375,float -0.25,float -0.875]
@pooled = internal global [8 x float] zeroinitializer
@line = private constant [11 x i8] c"%lld\09%.9g\0A\00"
declare i32 @memcmp(ptr,ptr,i64)
declare i32 @printf(ptr,...)
declare double @center_loss(ptr,ptr,ptr,ptr,ptr,i64,i64,i64)
declare void @center_backward(ptr,ptr,ptr,ptr,i64,i64,i64)
declare double @llvm.fabs.f64(double)
declare double @llvm.maximum.f64(double,double)

define internal i1 @probe(i64 %n,i64 %c,i64 %start) {
  %len = mul i64 %n,%c
  br label %init
init:
  %j = phi i64 [0,%0],[%jn,%init]
  %cidx = urem i64 %j,%c
  %m = urem i64 %cidx,4
  %lo = icmp eq i64 %m,0
  %hi = icmp eq i64 %m,1
  %p = select i1 %lo,float -9.0,float 0.125
  %base = select i1 %hi,float 12.0,float %p
  %r = urem i64 %j,13
  %rf = uitofp i64 %r to float
  %v = fmul float %rf,0.0625
  %val = fadd float %base,%v
  %weight = fsub float %v,0.25
  %pos = getelementptr float,ptr @x,i64 %j
  %grad = getelementptr float,ptr @dy,i64 %j
  store float %val,ptr %pos
  store float %weight,ptr %grad
  %jn = add i64 %j,1
  %all = icmp eq i64 %jn,%len
  br i1 %all,label %back,label %init
back:
  call double @center_loss(ptr @x,ptr @t,ptr @dy,ptr @aux,ptr @pooled,i64 %n,i64 %c,i64 %start)
  call void @center_backward(ptr @pooled,ptr @aux,ptr @dy,ptr @dx,i64 %n,i64 %c,i64 %start)
  br label %loop
loop:
  %i = phi i64 [0,%back],[%next,%loop]
  %peak = phi double [0.0,%back],[%mx,%loop]
  %x = getelementptr float,ptr @x,i64 %i
  %a = load float,ptr %x
  %up = fadd float %a,0.0078125
  %dn = fsub float %a,0.0078125
  store float %up,ptr %x
  %plus = call double @center_loss(ptr @x,ptr @t,ptr @dy,ptr @aux,ptr @pooled,i64 %n,i64 %c,i64 %start)
  store float %dn,ptr %x
  %minus = call double @center_loss(ptr @x,ptr @t,ptr @dy,ptr @aux,ptr @pooled,i64 %n,i64 %c,i64 %start)
  store float %a,ptr %x
  %diff = fsub double %plus,%minus
  %fd = fmul double %diff,64.0
  %g = getelementptr float,ptr @dx,i64 %i
  %gf = load float,ptr %g
  %gd = fpext float %gf to double
  %err = fsub double %gd,%fd
  %abs = call double @llvm.fabs.f64(double %err)
  %mx = call double @llvm.maximum.f64(double %peak,double %abs)
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%len
  br i1 %done,label %alias,label %loop
alias:
  call double @center_loss(ptr @x,ptr @t,ptr @dy,ptr @aux,ptr @pooled,i64 %n,i64 %c,i64 %start)
  call void @center_backward(ptr @pooled,ptr @aux,ptr @dy,ptr @dy,i64 %n,i64 %c,i64 %start)
  %bytes = mul i64 %len,4
  %d = call i32 @memcmp(ptr @dx,ptr @dy,i64 %bytes)
  %same = icmp eq i32 %d,0
  %small = fcmp olt double %mx,0x3F50000000000000
  %ok = and i1 %same,%small
  call i32 (ptr,...) @printf(ptr @line,i64 %len,double %mx)
  ret i1 %ok
}

define i32 @main() {
  %v = call i1 @probe(i64 17,i64 6,i64 0)
  %a = call i1 @probe(i64 19,i64 4,i64 6)
  %one = call i1 @probe(i64 1,i64 6,i64 0)
  %two = call i1 @probe(i64 1,i64 4,i64 6)
  %ok = and i1 %v,%a
  %short = and i1 %one,%two
  %all = and i1 %ok,%short
  %rc = select i1 %all,i32 0,i32 1
  ret i32 %rc
}
