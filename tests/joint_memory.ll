; The decoder recomputes the conditional grid center using only accepted
; reconstructions. Never carry a training value across a partition.
define internal i1 @has_grid(i64 %i,i64 %first,i64 %mode) {
  %relative = sub i64 %mode,40
  %active = icmp ule i64 %relative,5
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
  %both = call i1 @two_tracks(i64 %mode)
  br i1 %both,label %slow,label %ready
slow:
  %held = getelementptr [3 x double],ptr @slow_state,i64 %prev
  call void @layer(i64 378,i64 3,i64 3,i64 3,ptr %held,ptr %shift,ptr null,ptr null,i1 false)
  br label %ready
ready:
  call void @control_grid(i64 %mode,ptr %src,ptr %shift,i1 false)
  br label %loop
loop:
  %j = phi i64 [0,%ready],[%next,%loop]
  %p = getelementptr double,ptr %z,i64 %j
  %v = load double,ptr %p
  %predicted = call double @value(ptr %shift,i64 %j)
  %conf = call double @trust(i64 %prev,i64 %mode)
  %a = fmul double %predicted,%conf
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
  %raw = fmul double %g,%r
  %conf = call double @trust(i64 %prev,i64 %mode)
  %v = fmul double %raw,%conf
  %p = getelementptr double,ptr %dy,i64 %j
  store double %v,ptr %p
  %next = add i64 %j,1
  %end = icmp eq i64 %next,3
  br i1 %end,label %learn,label %loop
learn:
  call void @control_grid(i64 %mode,ptr %src,ptr %dy,i1 true)
  call void @layer(i64 297,i64 3,i64 3,i64 3,ptr %src,ptr null,ptr %dx,ptr %dy,i1 true)
  %both = call i1 @two_tracks(i64 %mode)
  br i1 %both,label %slow,label %done
slow:
  %held = getelementptr [3 x double],ptr @slow_state,i64 %prev
  call void @layer(i64 378,i64 3,i64 3,i64 3,ptr %held,ptr null,ptr %discard,ptr %dy,i1 true)
  br label %done
done:
  ret void
}

@slow_state = internal global [303 x [3 x double]] zeroinitializer
define internal i1 @two_tracks(i64 %mode) {
  %id = sub i64 %mode,42
  %on = icmp ule i64 %id,1
  ret i1 %on
}

; A separate learned readout of the slower signal. Both histories
; detach at the same boundary as the single scale control.
define internal void @save_slow(i64 %i,i64 %first,i64 %mode,ptr %z) {
entry:
  %on = call i1 @two_tracks(i64 %mode)
  br i1 %on,label %start,label %done
start:
  %go = call i1 @has_grid(i64 %i,i64 %first,i64 %mode)
  %dst = getelementptr [3 x double],ptr @slow_state,i64 %i
  br i1 %go,label %advance,label %init
init:
  call void @llvm.memcpy.p0.p0.i64(ptr %dst,ptr %z,i64 24,i1 false)
  br label %done
advance:
  %prev = sub i64 %i,1
  %last = getelementptr [3 x double],ptr @slow_state,i64 %prev
  %ref = getelementptr [58 x double],ptr @rows,i64 %first
  %row = getelementptr [58 x double],ptr @rows,i64 %i
  %samples = call double @value(ptr %row,i64 1)
  %nominal = call double @value(ptr %ref,i64 1)
  %time = call double @time_gain(double %samples,double %nominal)
  %timed = icmp eq i64 %mode,43
  %gain = select i1 %timed,double %time,double 0.125
  br label %loop
loop:
  %k = phi i64 [0,%advance],[%next,%loop]
  %old = call double @value(ptr %last,i64 %k)
  %new = call double @value(ptr %z,i64 %k)
  %distance = fsub double %new,%old
  %move = fmul double %distance,%gain
  %a = fadd double %old,%move
  %p = getelementptr double,ptr %dst,i64 %k
  store double %a,ptr %p
  %next = add i64 %k,1
  %end = icmp eq i64 %next,3
  br i1 %end,label %done,label %loop
done:
  ret void
}

declare double @llvm.pow.f64(double,double)
define internal double @time_gain(double %extent,double %nominal) {
  %valid = fcmp ogt double %nominal,0.0
  %has = fcmp ogt double %extent,0.0
  %ok = and i1 %valid,%has
  br i1 %ok,label %clock,label %fixed
clock:
  %ratio = fdiv double %extent,%nominal
  %keep = call double @llvm.pow.f64(double 0.875,double %ratio)
  %update = fsub double 1.0,%keep
  ret double %update
fixed:
  ret double 0.125
}

@certainty = internal global [303 x double] zeroinitializer
; Learn how likely this reconstruction was before ingesting its word.
; Keep confidence separate from the predictor weights.
define internal void @remember_probability(i64 %i,i64 %first,i64 %mode,i8 %byte) {
entry:
  %on = icmp eq i64 %mode,44
  br i1 %on,label %update,label %done
update:
  call void @prepare_price(i64 %i,i64 %first)
  %k = zext i8 %byte to i64
  %bits = call double @value(ptr @symbols,i64 %k)
  %minus = fneg double %bits
  %mass = call double @llvm.pow.f64(double 2.0,double %minus)
  %p = getelementptr double,ptr @certainty,i64 %i
  store double %mass,ptr %p
  call void @commit_price(i8 %byte)
  br label %done
done:
  ret void
}

define internal double @trust(i64 %prev,i64 %mode) {
  %on = icmp eq i64 %mode,44
  %p = call double @value(ptr @certainty,i64 %prev)
  %delta = fmul double %p,0.375
  %conf = fadd double %delta,0.875
  %gain = select i1 %on,double %conf,double 1.0
  ret double %gain
}

; Detached prior frame. The controlling KAN learns separately from the
; candidate KAN. Backward recomputes the candidate without changing state.
define internal i1 @gated_grid(i64 %mode) {
  %on = icmp eq i64 %mode,45
  ret i1 %on
}

define internal void @control_grid(i64 %mode,ptr %src,ptr %values,i1 %back) {
entry:
  %on = call i1 @gated_grid(i64 %mode)
  br i1 %on,label %prepare,label %end
prepare:
  %logits = alloca [3 x double]
  %orig = alloca [3 x double]
  %gateGrad = alloca [3 x double]
  %stub = alloca [3 x double]
  call void @llvm.memset.p0.i64(ptr %logits,i8 0,i64 24,i1 false)
  call void @layer(i64 378,i64 3,i64 3,i64 3,ptr %src,ptr %logits,ptr null,ptr null,i1 false)
  br i1 %back,label %replay,label %forward
replay:
  call void @llvm.memset.p0.i64(ptr %orig,i8 0,i64 24,i1 false)
  call void @layer(i64 297,i64 3,i64 3,i64 3,ptr %src,ptr %orig,ptr null,ptr null,i1 false)
  br label %forward
forward:
  %candidate = select i1 %back,ptr %orig,ptr %values
  br label %loop
loop:
  %j = phi i64 [0,%forward],[%next,%loop]
  %s = call double @value(ptr %logits,i64 %j)
  %v = call double @value(ptr %candidate,i64 %j)
  %p = getelementptr double,ptr %values,i64 %j
  %incoming = load double,ptr %p
  %neg = fmul double %s,-4.0
  %exp = call double @llvm.exp.f64(double %neg)
  %den = fadd double %exp,1.0
  %keep = fdiv double 1.0,%den
  %drop = fsub double 1.0,%keep
  %scale = fmul double %keep,2.0
  %result = fmul double %incoming,%scale
  store double %result,ptr %p
  %der = fmul double %result,%drop
  %g = fmul double %der,4.0
  %grad = fmul double %g,%v
  %q = getelementptr double,ptr %gateGrad,i64 %j
  store double %grad,ptr %q
  %next = add i64 %j,1
  %last = icmp eq i64 %next,3
  br i1 %last,label %finish,label %loop
finish:
  br i1 %back,label %reverse,label %end
reverse:
  call void @llvm.memset.p0.i64(ptr %stub,i8 0,i64 24,i1 false)
  call void @layer(i64 378,i64 3,i64 3,i64 3,ptr %src,ptr null,ptr %stub,ptr %gateGrad,i1 true)
  br label %end
end:
  ret void
}
