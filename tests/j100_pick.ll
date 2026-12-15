; Compare complete native decodes. Scores are not available at the receiver.
; Each record is VMAF, NEG, RGB PSNR, RGB SSIM, PCM PSNR (0 for silence).
declare i32 @fscanf(ptr,ptr,...)
declare i32 @putchar(i32)
@fmt = internal constant [5 x i8] c"%lf \00"

define internal double @utility(ptr %fp,ptr %ref,i1 %base) {
entry:
  %value = alloca double
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%inc,%loop]
  %ok = phi i1 [true,%entry],[%safe,%loop]
  %sum = phi double [0.0,%entry],[%add,%loop]
  %count = call i32 (ptr,ptr,...) @fscanf(ptr %fp,ptr @fmt,ptr %value)
  %valid = icmp eq i32 %count,1
  call void @require(i1 %valid)
  %x = load double,ptr %value
  %ssim = icmp eq i64 %i,3
  %metric = icmp ult i64 %i,2
  %max = select i1 %metric,double 100.0,double 160.0
  %limit = select i1 %ssim,double 1.0,double %max
  %min = select i1 %ssim,double -1.0,double 0.0
  %low = fcmp oge double %x,%min
  %high = fcmp ole double %x,%limit
  call void @require(i1 %low)
  call void @require(i1 %high)
  %addr = getelementptr double,ptr %ref,i64 %i
  %prior = load double,ptr %addr
  %y = select i1 %base,double %x,double %prior
  store double %y,ptr %addr
  %good = fcmp oge double %x,%y
  %safe = and i1 %ok,%good
  %weight = select i1 %metric,double %x,double 0.0
  %add = fadd double %sum,%weight
  %inc = add i64 %i,1
  %done = icmp eq i64 %inc,5
  br i1 %done,label %exit,label %loop
exit:
  %result = select i1 %safe,double %add,double -1.0
  ret double %result
}
@reference = internal global [5 x double] zeroinitializer
define i32 @main(i32 %argc,ptr %argv) {
  %args = icmp eq i32 %argc,2
  call void @require(i1 %args)
  %f = call ptr @open(ptr %argv,i64 1,ptr @rb)
  %base = call double @utility(ptr %f,ptr @reference,i1 true)
  %a = call double @utility(ptr %f,ptr @reference,i1 false)
  %b = call double @utility(ptr %f,ptr @reference,i1 false)
  call void @finish(ptr %f,i1 true)
  %win = fcmp ogt double %a,%base
  %best = select i1 %win,double %a,double %base
  %idx = select i1 %win,i32 49,i32 48
  %better = fcmp ogt double %b,%best
  %id = select i1 %better,i32 50,i32 %idx
  %r = call i32 @putchar(i32 %id)
  %success = icmp eq i32 %r,%id
  call void @require(i1 %success)
  ret i32 0
}
