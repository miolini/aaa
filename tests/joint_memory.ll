; The decoder recomputes the conditional grid center using only accepted
; reconstructions. Never carry a training value across a partition.
define internal i1 @has_grid(i64 %i,i64 %first,i64 %mode) {
  %relative = sub i64 %mode,40
  %active = icmp ule i64 %relative,1
  %inside = icmp ugt i64 %i,%first
  %flag = getelementptr i64,ptr @reset,i64 %i
  %key = load i64,ptr %flag
  %continue = icmp eq i64 %key,0
  %valid = and i1 %inside,%continue
  %result = and i1 %active,%valid
  ret i1 %result
}

define internal void @shift_grid(i64 %i,i64 %first,i64 %mode,ptr %z,i1 %decode) {
entry:
  %go = call i1 @has_grid(i64 %i,i64 %first,i64 %mode)
  br i1 %go,label %predict,label %done
predict:
  %prev = sub i64 %i,1
  %src = getelementptr [3 x double],ptr @latent,i64 %prev
  %shift = alloca [3 x double]
  call void @llvm.memset.p0.i64(ptr %shift,i8 0,i64 24,i1 false)
  call void @layer(i64 297,i64 3,i64 3,i64 3,ptr %src,ptr %shift,ptr null,ptr null,i1 false)
  br label %loop
loop:
  %j = phi i64 [0,%predict],[%next,%loop]
  %p = getelementptr double,ptr %z,i64 %j
  %v = load double,ptr %p
  %a = call double @value(ptr %shift,i64 %j)
  %minus = fneg double %a
  %bias = select i1 %decode,double %a,double %minus
  %out = fadd double %v,%bias
  store double %out,ptr %p
  %next = add i64 %j,1
  %end = icmp eq i64 %next,3
  br i1 %end,label %done,label %loop
done:
  ret void
}

; d(center + Q(input - center))/d(center) = 1 - surrogate slope.
@future = internal global [303 x [3 x double]] zeroinitializer

define internal void @grid_vjp(i64 %i,i64 %first,i64 %mode,ptr %dz,ptr %jac) {
  %unroll = icmp eq i64 %mode,41
  call void @grid_back(i64 %i,i64 %first,i64 %mode,ptr %dz,ptr %jac,i1 %unroll)
  br i1 %unroll,label %merge,label %exit
merge:
  ; Only the current loss can create a new time edge. The following
  ; frame's contribution trains local weights and terminates here.
  %incoming = getelementptr [3 x double],ptr @future,i64 %i
  call void @grid_back(i64 %i,i64 %first,i64 %mode,ptr %incoming,ptr %jac,i1 false)
  br label %loop
loop:
  %j = phi i64 [0,%merge],[%next,%loop]
  %v = call double @value(ptr %incoming,i64 %j)
  %p = getelementptr double,ptr %dz,i64 %j
  call void @accum(ptr %p,double %v)
  %next = add i64 %j,1
  %last = icmp eq i64 %next,3
  br i1 %last,label %exit,label %loop
exit:
  ret void
}

define internal void @grid_back(i64 %i,i64 %first,i64 %mode,ptr %dz,ptr %jac,i1 %unroll) {
entry:
  %go = call i1 @has_grid(i64 %i,i64 %first,i64 %mode)
  br i1 %go,label %prepare,label %done
prepare:
  %prev = sub i64 %i,1
  %src = getelementptr [3 x double],ptr @latent,i64 %prev
  %discard = alloca [3 x double]
  %past = getelementptr [3 x double],ptr @future,i64 %prev
  %dx = select i1 %unroll,ptr %past,ptr %discard
  %dy = alloca [3 x double]
  call void @llvm.memset.p0.i64(ptr %dx,i8 0,i64 24,i1 false)
  br label %loop
loop:
  %j = phi i64 [0,%prepare],[%next,%loop]
  %g = call double @value(ptr %dz,i64 %j)
  %m = call double @value(ptr %jac,i64 %j)
  %r = fsub double 1.0,%m
  %v = fmul double %g,%r
  %p = getelementptr double,ptr %dy,i64 %j
  store double %v,ptr %p
  %next = add i64 %j,1
  %end = icmp eq i64 %next,3
  br i1 %end,label %learn,label %loop
learn:
  call void @layer(i64 297,i64 3,i64 3,i64 3,ptr %src,ptr null,ptr %dx,ptr %dy,i1 true)
  br label %done
done:
  ret void
}
