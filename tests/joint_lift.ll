; In reverse mode the value buffer holds the output. Recover the input
; algebraically before visiting the preceding stage.
@liftState = internal global [303 x [3 x double]] zeroinitializer
define internal void @lift_edge(ptr %v,ptr %dv,i64 %a,i64 %b,i64 %base,i1 %inv,i1 %back) {
entry:
  %x = call double @value(ptr %v,i64 %a)
  %p = getelementptr double,ptr %v,i64 %b
  %y = load double,ptr %p
  %d = fsub double %x,4.0
  %u = fmul double %d,8.0
  %arg = fadd double %u,4.0
  %offset = add i64 %base,9
  %g = call double @spline(i64 %base,double %arg,double 0.0,i1 false)
  %s = call double @spline(i64 %offset,double %arg,double 0.0,i1 false)
  %abs = call double @llvm.fabs.f64(double %g)
  %den = fadd double %abs,1.0
  %unit = fdiv double %g,%den
  %half = fmul double %unit,0.5
  %gain = fadd double %half,1.0
  %shift = fmul double %s,0.25
  %cur = fsub double %y,4.0
  %scaled = fmul double %gain,%cur
  %fwd = fadd double %scaled,%shift
  %unshift = fsub double %cur,%shift
  %rev = fdiv double %unshift,%gain
  %undo = xor i1 %inv,%back
  %result = select i1 %undo,double %rev,double %fwd
  %out = fadd double %result,4.0
  store double %out,ptr %p
  br i1 %back,label %grad,label %end
grad:
  %dy = getelementptr double,ptr %dv,i64 %b
  %up = load double,ptr %dy
  %down = fdiv double %up,%gain
  %opposite = fneg double %down
  %weight = select i1 %inv,double %opposite,double %up
  %direct = fmul double %up,%gain
  %through = select i1 %inv,double %down,double %direct
  store double %through,ptr %dy
  %operand = select i1 %inv,double %cur,double %rev
  %product = fmul double %weight,%operand
  %top = fmul double %product,0.5
  %den2 = fmul double %den,%den
  %dg = fdiv double %top,%den2
  %ds = fmul double %weight,0.25
  %gx = call double @spline(i64 %base,double %arg,double %dg,i1 true)
  %sx = call double @spline(i64 %offset,double %arg,double %ds,i1 true)
  %both = fadd double %gx,%sx
  %dx = fmul double %both,8.0
  %da = getelementptr double,ptr %dv,i64 %a
  call void @accum(ptr %da,double %dx)
  br label %end
end:
  ret void
}

define internal void @lift(ptr %v,ptr %dv,i1 %inv,i1 %back) {
entry:
  %mode = load i64,ptr @waveMode
  %index = sub i64 %mode,77
  %enabled = icmp ule i64 %index,4
  br i1 %enabled,label %apply,label %done
apply:
  %alternate = icmp eq i64 %mode,78
  %frame = load i64,ptr @cycle
  %frozen = load i1,ptr @reporting
  %active = xor i1 %frozen,true
  %odd = trunc i64 %frame to i1
  %parity = and i1 %odd,%alternate
  %swap = and i1 %active,%parity
  %a = select i1 %swap,i64 2,i64 1
  %b = select i1 %swap,i64 1,i64 2
  %second = icmp uge i64 %mode,79
  %tie = icmp uge i64 %mode,80
  %slot = select i1 %tie,i64 468,i64 486
  %reverse = xor i1 %inv,%back
  %early = and i1 %second,%reverse
  br i1 %early,label %before,label %first
before:
  call void @lift_edge(ptr %v,ptr %dv,i64 0,i64 2,i64 %slot,i1 %inv,i1 %back)
  br label %first
first:
  call void @lift_edge(ptr %v,ptr %dv,i64 %a,i64 %b,i64 468,i1 %inv,i1 %back)
  %late = xor i1 %second,%early
  br i1 %late,label %after,label %done
after:
  call void @lift_edge(ptr %v,ptr %dv,i64 0,i64 2,i64 %slot,i1 %inv,i1 %back)
  br label %done
done:
  ret void
}

define internal void @lift_analysis(i64 %i,ptr %v,ptr %dv,i1 %back) {
entry:
  %mode = load i64,ptr @waveMode
  %index = sub i64 %mode,77
  %enabled = icmp ule i64 %index,4
  br i1 %enabled,label %apply,label %done
apply:
  %saved = getelementptr [3 x double],ptr @liftState,i64 %i
  %work = select i1 %back,ptr %saved,ptr %v
  call void @lift(ptr %work,ptr %dv,i1 false,i1 %back)
  br i1 %back,label %done,label %save
save:
  call void @llvm.memcpy.p0.p0.i64(ptr %saved,ptr %v,i64 24,i1 false)
  br label %done
done:
  ret void
}

define internal double @project_lift(i64 %mode,i64 %k,double %v) {
  %guard = icmp eq i64 %mode,81
  %lift = icmp uge i64 %k,468
  %active = and i1 %guard,%lift
  %lo = call double @llvm.maxnum.f64(double %v,double -0.00390625)
  %hi = call double @llvm.minnum.f64(double %lo,double 0.00390625)
  %ordered = fcmp ord double %v,%v
  %valid = and i1 %active,%ordered
  %result = select i1 %valid,double %hi,double %v
  ret double %result
}
