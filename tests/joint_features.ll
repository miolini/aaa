; Optional additional analysis edges. Inputs may only use decoded
; observations at or before this frame, without crossing the split.
define internal void @features(i64 %i,i64 %first,ptr %x,ptr %z,ptr %dz,i1 %back) {
entry:
  %mode = load i64,ptr @setting
  %buf = alloca [3 x double],align 16
  %db = alloca [3 x double],align 16
  call void @llvm.memset.p0.i64(ptr %db,i8 0,i64 24,i1 false)
  switch i64 %mode,label %done [
    i64 11,label %pairs
  ]
pairs:
  %j = phi i64 [0,%entry],[%next,%pairs]
  %next = add i64 %j,1
  %last = icmp eq i64 %next,3
  %k = select i1 %last,i64 0,i64 %next
  %u = call double @value(ptr %x,i64 %j)
  %v = call double @value(ptr %x,i64 %k)
  %a = fsub double %u,4.0
  %b = fsub double %v,4.0
  %joint = fmul double %a,%b
  %quarter = fmul double %joint,0.25
  %product = fadd double %quarter,4.0
  %dst = getelementptr double,ptr %buf,i64 %j
  store double %product,ptr %dst
  br i1 %last,label %combine,label %pairs
combine:
  %count = phi i64 [3,%pairs]
  call void @layer(i64 297,i64 3,i64 %count,i64 3,ptr %buf,ptr %z,ptr %db,ptr %dz,i1 %back)
  br label %done
done:
  ret void
}
