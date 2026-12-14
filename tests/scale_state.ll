; Independent recurrent scale memories, one per endpoint. A row of ten
; nonlinear edges predicts each scale before the current vector is read.
%Scale = type { [10 x double], [10 x [10 x [5 x double]]] }
@scale_out = private global %Scale zeroinitializer
@scale_in = private global %Scale zeroinitializer
@active_scale = private global ptr null

define private double @sigma_row(ptr %model,i64 %lane,double %step) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %sum = phi double [0.5,%entry],[%total,%loop]
  %p = getelementptr double,ptr %model,i64 %i
  %x = load double,ptr %p
  %d = fadd double %x,1.0
  %t = fdiv double %x,%d
  %u = fmul double %t,4.0
  %k = fptoui double %u to i64
  %index = uitofp i64 %k to double
  %r = fsub double %u,%index
  %l = fsub double 1.0,%r
  %a = getelementptr %Scale,ptr %model,i32 0,i32 1,i64 %lane,i64 %i,i64 %k
  %b = getelementptr double,ptr %a,i64 1
  %left = load double,ptr %a
  %right = load double,ptr %b
  %v0 = fmul double %left,%l
  %v1 = fmul double %right,%r
  %edge = fadd double %v0,%v1
  %total = fadd double %sum,%edge
  %s0 = fmul double %step,%l
  %s1 = fmul double %step,%r
  %w0 = fadd double %left,%s0
  %w1 = fadd double %right,%s1
  store double %w0,ptr %a
  store double %w1,ptr %b
  %next = add i64 %i,1
  %more = icmp ult i64 %next,10
  br i1 %more,label %loop,label %done
done:
  ret double %total
}

; Called by the test copy of the range coder only. The comparison arm
; and all references retain the exact checkpoint scales.
define float @predicted_sigma(i64 %lane,float %base) {
  %state = load ptr,ptr @active_scale
  %default = icmp eq ptr %state,null
  br i1 %default,label %keep,label %predict
keep:
  ret float %base
predict:
  %y = call double @sigma_row(ptr %state,i64 %lane,double 0.0)
  %lo = call double @llvm.maxnum.f64(double %y,double 0.125)
  %hi = call double @llvm.minnum.f64(double %lo,double 8.0)
  %out = fptrunc double %hi to float
  ret float %out
}

define private void @observe_scales(ptr %state,ptr %q) {
entry:
  %context = alloca [10 x double]
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %hat = call double @sigma_row(ptr %state,i64 %i,double 0.0)
  %p = getelementptr i16,ptr %q,i64 %i
  %raw = load i16,ptr %p,align 2
  %x = sitofp i16 %raw to double
  %mag = call double @llvm.fabs.f64(double %x)
  %target = call double @llvm.minnum.f64(double %mag,double 8.0)
  %err = fsub double %target,%hat
  %step = fmul double %err,0.015625
  call double @sigma_row(ptr %state,i64 %i,double %step)
  %oldp = getelementptr double,ptr %state,i64 %i
  %old = load double,ptr %oldp
  %delta = fsub double %target,%old
  %change = fmul double %delta,0.25
  %value = fadd double %old,%change
  %dst = getelementptr double,ptr %context,i64 %i
  store double %value,ptr %dst
  %next = add i64 %i,1
  %more = icmp ult i64 %next,10
  br i1 %more,label %loop,label %end
end:
  call void @llvm.memcpy.p0.p0.i64(ptr %state,ptr %context,i64 80,i1 false)
  ret void
}

declare i32 @partition(i32,i32)
declare i32 @llvm.ctlz.i32(i32,i1 immarg)
@mass_count = private global [2 x i64] zeroinitializer
@bit_count = private global [2 x i64] zeroinitializer

; Retain at least three significant bits of the less probable branch.
; Width is inferred independently from the causal neural CDF at each end.
define i32 @precision_split(i32 %range,i32 %p) {
entry:
  %mode = load i32,ptr @variant
  %state = load ptr,ptr @active_scale
  %off = icmp eq ptr %state,null
  %old = icmp ult i32 %mode,7
  %skip = or i1 %off,%old
  br i1 %skip,label %normal,label %adaptive
normal:
  %default = call i32 @partition(i32 %range,i32 %p)
  ret i32 %default
adaptive:
  %q = sub i32 4096,%p
  %left = icmp ult i32 %p,%q
  %small = select i1 %left,i32 %p,i32 %q
  %clz = call i32 @llvm.ctlz.i32(i32 %small,i1 false)
  %d = sub i32 29,%clz
  %exact = icmp slt i32 %d,1
  %drop = select i1 %exact,i32 0,i32 %d
  %bits = sub i32 12,%drop
  %step = shl i32 1,%drop
  %half = lshr i32 %step,1
  %rounded = add i32 %p,%half
  %mass = lshr i32 %rounded,%drop
  %receiver = icmp eq ptr %state,@scale_in
  %idx = zext i1 %receiver to i64
  %n = getelementptr i64,ptr @mass_count,i64 %idx
  %b = getelementptr i64,ptr @bit_count,i64 %idx
  %v = load i64,ptr %n
  %w = load i64,ptr %b
  %next = add i64 %v,1
  %width = zext i32 %bits to i64
  %total = add i64 %w,%width
  store i64 %next,ptr %n
  store i64 %total,ptr %b
  %units = lshr i32 %range,%bits
  %tiny = icmp eq i32 %units,0
  br i1 %tiny,label %narrow,label %multiply
multiply:
  %bound = mul i32 %units,%mass
  ret i32 %bound
narrow:
  %widen = shl i32 %mass,%drop
  %safe = call i32 @partition(i32 %range,i32 %widen)
  ret i32 %safe
}

@precision_line = private constant [20 x i8] c"CDF %lld %lld %lld\0A\00"
define private i1 @check_widths(i64 %frame) {
entry:
  %mode = load i32,ptr @variant
  %off = icmp ult i32 %mode,7
  br i1 %off,label %pass,label %check
check:
  %n1 = getelementptr i64,ptr @mass_count,i64 1
  %b1 = getelementptr i64,ptr @bit_count,i64 1
  %n = load i64,ptr @mass_count
  %b = load i64,ptr @bit_count
  %x = load i64,ptr %n1
  %y = load i64,ptr %b1
  %same = icmp eq i64 %n,%x
  %equal = icmp eq i64 %b,%y
  %valid = and i1 %same,%equal
  call i32 (ptr,...) @printf(ptr @precision_line,i64 %frame,i64 %n,i64 %b)
  store [2 x i64] zeroinitializer,ptr @mass_count
  store [2 x i64] zeroinitializer,ptr @bit_count
  ret i1 %valid
pass:
  ret i1 true
}
