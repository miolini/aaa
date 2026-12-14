; Joint distortion labels use all native signed samples in the packet.
@packet = private constant [16 x i8] c"%llu %llu %.0f\0A\00"
define private void @packet_sse(ptr %x,ptr %y,i64 %frame,i64 %lo,i64 %hi) {
entry:
  br label %sample
sample:
  %i = phi i64 [%lo,%entry],[%step,%sample]
  %sse = phi i64 [0,%entry],[%sum,%sample]
  %p = getelementptr i16,ptr %x,i64 %i
  %q = getelementptr i16,ptr %y,i64 %i
  %a = load i16,ptr %p,align 2
  %b = load i16,ptr %q,align 2
  %u = sext i16 %a to i64
  %v = sext i16 %b to i64
  %diff = sub i64 %u,%v
  %sq = mul i64 %diff,%diff
  %sum = add i64 %sse,%sq
  %step = add i64 %i,1
  %more = icmp ult i64 %step,%hi
  br i1 %more,label %sample,label %done
done:
  %count = sub i64 %hi,%lo
  %f = uitofp i64 %sum to double
  call i32 (ptr,...) @printf(ptr @packet,i64 %frame,i64 %count,double %f)
  ret void
}
