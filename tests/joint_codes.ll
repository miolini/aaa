; Experimental joint residual alphabet. Three signed ternary coordinates
; share a base 3 word, leaving five unused five bit patterns.
@quant_live = internal global i1 false
@cycle = internal global i64 0
@cycles = internal global i64 1
@raw_code = internal global [303 x [3 x double]] zeroinitializer
@words = internal global [303 x i8] zeroinitializer
@code_gradient = internal global [303 x [3 x double]] zeroinitializer
declare double @llvm.roundeven.f64(double)
declare double @llvm.floor.f64(double)

define internal double @straight(double %v,i64 %mode) {
  %mag = call double @llvm.fabs.f64(double %v)
  %inside = fcmp olt double %mag,1.0
  %control = icmp eq i64 %mode,25
  %allow = or i1 %control,%inside
  %slope = select i1 %allow,double 1.0,double 0.0
  ret double %slope
}

define internal void @unpack(i8 %word,ptr %z,double %step) {
entry:
  %valid = icmp ult i8 %word,27
  br i1 %valid,label %decode,label %fail
decode:
  %k = phi i64 [3,%entry],[%prev,%decode]
  %v = phi i8 [%word,%entry],[%rem,%decode]
  %prev = sub i64 %k,1
  %digit = urem i8 %v,3
  %rem = udiv i8 %v,3
  %q = sub i8 %digit,1
  %f = sitofp i8 %q to double
  %delta = fmul double %f,%step
  %x = fadd double %delta,4.0
  %dst = getelementptr double,ptr %z,i64 %prev
  store double %x,ptr %dst
  %last = icmp eq i64 %prev,0
  br i1 %last,label %end,label %decode
end:
  ret void
fail:
  call void @exit(i32 1)
  unreachable
}

define internal void @wire(i64 %i,i64 %first,ptr %z,ptr %dz,i1 %back) {
entry:
  %on = load i1,ptr @quant_live
  br i1 %on,label %setup,label %done
setup:
  %mode = load i64,ptr @setting
  %raw = getelementptr [3 x double],ptr @raw_code,i64 %i
  %jac = getelementptr [3 x double],ptr @code_gradient,i64 %i
  %slot = getelementptr i8,ptr @words,i64 %i
  br i1 %back,label %reverse,label %start
reverse:
  %j = phi i64 [0,%setup],[%jn,%reverse]
  %g = getelementptr double,ptr %dz,i64 %j
  %dy = load double,ptr %g
  %scale = call double @value(ptr %jac,i64 %j)
  %dx = fmul double %dy,%scale
  store double %dx,ptr %g
  %jn = add i64 %j,1
  %end = icmp eq i64 %jn,3
  br i1 %end,label %done,label %reverse
start:
  %step = fadd double 0.25,0.0
  br label %encode
encode:
  %k = phi i64 [0,%start],[%kn,%encode]
  %digits = phi i8 [0,%start],[%word,%encode]
  %a = call double @value(ptr %z,i64 %k)
  %delta = fsub double %a,4.0
  %v = fdiv double %delta,%step
  %p = getelementptr double,ptr %raw,i64 %k
  store double %v,ptr %p
  %slope = call double @straight(double %v,i64 %mode)
  %ptr = getelementptr double,ptr %jac,i64 %k
  store double %slope,ptr %ptr
  %blocked = fsub double 1.0,%slope
  call void @accum(ptr @probe,double %blocked)
  %low = call double @llvm.maxnum.f64(double %v,double -1.0)
  %x = call double @llvm.minnum.f64(double %low,double 1.0)
  %rounded = call double @llvm.roundeven.f64(double %x)
  %code = fptosi double %rounded to i8
  %digit = add i8 %code,1
  %prefix = mul i8 %digits,3
  %word = add i8 %prefix,%digit
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,3
  br i1 %last,label %emit,label %encode
emit:
  store i8 %word,ptr %slot
  call void @unpack(i8 %word,ptr %z,double %step)
  br label %done
done:
  ret void
}
