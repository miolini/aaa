; Individually subthreshold audio and visual jumps at frame 16.
; The isolated transient at 7 and slow ramp from 24 are not cuts.
@row = internal global [1548 x i8] zeroinitializer,align 16
@stdout = external global ptr
declare i64 @fwrite(ptr,i64,i64,ptr)
define i32 @main() {
entry:
  %file = load ptr,ptr @stdout
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  store i64 %i,ptr @row
  %flash = icmp eq i64 %i,7
  %cut = icmp uge i64 %i,16
  %ramp = icmp uge i64 %i,24
  %k = sub i64 %i,24
  %f = sitofp i64 %k to float
  %g = fmul float %f,0.03125
  %drift = select i1 %ramp,float %g,float 0.0
  %y = select i1 %cut,float 0.01171875,float 0.0
  %v = select i1 %flash,float 0.75,float %y
  store float %v,ptr getelementptr(i8,ptr @row,i64 8)
  store float %drift,ptr getelementptr(i8,ptr @row,i64 12)
  store float %y,ptr getelementptr(i8,ptr @row,i64 32)
  %write = call i64 @fwrite(ptr @row,i64 1548,i64 1,ptr %file)
  %next = add i64 %i,1
  %more = icmp ult i64 %next,40
  br i1 %more,label %loop,label %end
end:
  ret i32 0
}
