; Linked only into the training observer. Hash exact binary32 words,
; including signed zeros, independently for each optimizer bank.
@trace_format = private constant [38 x i8] c"%lld\09%d\09%.9f\09%016llx\09%016llx\09%016llx\0A\00"
declare i32 @dprintf(i32,ptr,...)
declare void @aaa10_adam_step(ptr,ptr,ptr,ptr,float,i64)

define internal i64 @bank(ptr %p) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %h = phi i64 [-3750763034362895579,%entry],[%hash,%loop]
  %addr = getelementptr i32, ptr %p, i64 %i
  %bits = load i32, ptr %addr
  %word = zext i32 %bits to i64
  %mix = xor i64 %h, %word
  %hash = mul i64 %mix, 1099511628211
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, 4096
  br i1 %end, label %done, label %loop
done:
  ret i64 %hash
}

define void @trace_step(ptr %w,ptr %g,ptr %m,ptr %v,float %rate,i64 %step,i32 %site) {
  call void @aaa10_adam_step(ptr %w,ptr %g,ptr %m,ptr %v,float %rate,i64 %step)
  %r = fpext float %rate to double
  %wh = call i64 @bank(ptr %w)
  %mh = call i64 @bank(ptr %m)
  %vh = call i64 @bank(ptr %v)
  call i32 (i32,ptr,...) @dprintf(i32 2,ptr @trace_format,i64 %step,i32 %site,double %r,i64 %wh,i64 %mh,i64 %vh)
  ret void
}
