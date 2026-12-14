; RMS of both synchronized buffers, including the final uneven packet.
@rmsline = private constant [23 x i8] c"%lld %lld %.17g %.17g\0A\00"
define internal void @energy(ptr %x,ptr %y,i64 %frame,i64 %lo,i64 %hi) {
entry:
  br label %loop
loop:
  %i = phi i64 [%lo,%entry],[%next,%loop]
  %s = phi i64 [0,%entry],[%sn,%loop]
  %t = phi i64 [0,%entry],[%tn,%loop]
  %p = getelementptr i16,ptr %x,i64 %i
  %q = getelementptr i16,ptr %y,i64 %i
  %a = load i16,ptr %p
  %b = load i16,ptr %q
  %u = sext i16 %a to i64
  %v = sext i16 %b to i64
  %uu = mul i64 %u,%u
  %vv = mul i64 %v,%v
  %sn = add i64 %s,%uu
  %tn = add i64 %t,%vv
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%hi
  br i1 %done,label %finish,label %loop
finish:
  %n = sub i64 %hi,%lo
  %size = shl i64 %n,30
  %norm = uitofp i64 %size to double
  %source = uitofp i64 %sn to double
  %decoded = uitofp i64 %tn to double
  %sq1 = fdiv double %source,%norm
  %sq2 = fdiv double %decoded,%norm
  %r1 = call double @llvm.sqrt.f64(double %sq1)
  %r2 = call double @llvm.sqrt.f64(double %sq2)
  call i32 (ptr,...) @printf(ptr @rmsline,i64 %frame,i64 %n,double %r2,double %r1)
  ret void
}
