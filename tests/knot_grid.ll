; Quantize active analysis, RGB synthesis and PCM synthesis ordinates.
; Input is three fractional bit counts then ':' and one complete model.
@model = internal global [16385 x i8] zeroinitializer,align 16
@stdin = external global ptr
@stdout = external global ptr
@fmt = private constant [9 x i8] c"%d %d %d\00"
@row = private constant [25 x i8] c"%d %d %.12g %.12g %.12g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @dprintf(i32,ptr,...)
declare i32 @fgetc(ptr)
declare i64 @fread(ptr,i64,i64,ptr)
declare i64 @fwrite(ptr,i64,i64,ptr)
declare i32 @ferror(ptr)
declare i32 @feof(ptr)
declare i32 @fflush(ptr)
declare double @llvm.round.f64(double)
declare double @llvm.fabs.f64(double)
declare double @llvm.maxnum.f64(double,double)

define private i1 @project(i32 %start,i32 %end,i32 %bits) {
entry:
  %range = icmp ule i32 %bits,24
  br i1 %range,label %scale,label %bad
scale:
  %power = shl i32 1,%bits
  %grid = uitofp i32 %power to double
  %limit = fdiv double 0.5,%grid
  br label %loop
loop:
  %i = phi i32 [%start,%scale],[%next,%accept]
  %energy = phi double [0.0,%scale],[%en,%accept]
  %loss = phi double [0.0,%scale],[%ss,%accept]
  %max = phi double [0.0,%scale],[%hi,%accept]
  %p = getelementptr float,ptr @model,i32 %i
  %x = load float,ptr %p
  %v = fpext float %x to double
  %z = fmul double %v,%grid
  %integer = call double @llvm.round.f64(double %z)
  %plain = fdiv double %integer,%grid
  %y = fptrunc double %plain to float
  %back = fpext float %y to double
  %d = fsub double %back,%v
  %abs = call double @llvm.fabs.f64(double %d)
  %ok = fcmp ole double %abs,%limit
  br i1 %ok,label %accept,label %bad
accept:
  store float %y,ptr %p
  %sq = fmul double %v,%v
  %en = fadd double %sq,%energy
  %error = fmul double %d,%d
  %ss = fadd double %error,%loss
  %hi = call double @llvm.maxnum.f64(double %abs,double %max)
  %next = add i32 %i,1
  %more = icmp ult i32 %next,%end
  br i1 %more,label %loop,label %done
done:
  %n = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @row,i32 %start,i32 %bits,double %en,double %ss,double %hi)
  %sent = icmp sgt i32 %n,0
  ret i1 %sent
bad:
  ret i1 false
}
define i32 @main() {
entry:
  %a = alloca i32
  %b = alloca i32
  %c = alloca i32
  %r = call i32 (ptr,...) @scanf(ptr @fmt,ptr %a,ptr %b,ptr %c)
  %ok = icmp eq i32 %r,3
  %in = load ptr,ptr @stdin
  %ch = call i32 @fgetc(ptr %in)
  %colon = icmp eq i32 %ch,58
  %valid = and i1 %ok,%colon
  br i1 %valid,label %read,label %fail
read:
  %n = call i64 @fread(ptr @model,i64 1,i64 16385,ptr %in)
  %exact = icmp eq i64 %n,16384
  %eof = call i32 @feof(ptr %in)
  %err = call i32 @ferror(ptr %in)
  %e = icmp ne i32 %eof,0
  %clean = icmp eq i32 %err,0
  %end = and i1 %clean,%e
  %full = and i1 %end,%exact
  br i1 %full,label %apply,label %fail
apply:
  %ia = load i32,ptr %a
  %ib = load i32,ptr %b
  %ic = load i32,ptr %c
  %x = call i1 @project(i32 3400,i32 3444,i32 %ia)
  %y = call i1 @project(i32 3456,i32 3600,i32 %ib)
  %z = call i1 @project(i32 3840,i32 3960,i32 %ic)
  %xy = and i1 %x,%y
  %ready = and i1 %xy,%z
  br i1 %ready,label %emit,label %fail
emit:
  %out = load ptr,ptr @stdout
  %written = call i64 @fwrite(ptr @model,i64 1,i64 16384,ptr %out)
  %status = call i32 @fflush(ptr %out)
  %sent = icmp eq i64 %written,16384
  %flushed = icmp eq i32 %status,0
  %done = and i1 %sent,%flushed
  %rc = select i1 %done,i32 0,i32 1
  ret i32 %rc
fail:
  ret i32 1
}
