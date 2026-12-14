; Turn an audited joint packet trace into causal reference features.
; Each sequence starts at frame zero. Only the label sees the new cost.
@scanrow = private constant [24 x i8] c"%lf %lf %lf %lf %lf %lf\00"
@row = private constant [68 x i8] c"%.0f %.0f %.0f %.0f %.9g %.14g %.14g %.14g %.14g %.14g %.14g %.14g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare double @llvm.log2.f64(double)

define i32 @main() {
entry:
  %cp = alloca double
  %rp = alloca double
  %idxp = alloca double
  %flagp = alloca double
  %sizep = alloca double
  %qp = alloca double
  br label %read
read:
  %prior = phi double [0.0,%entry],[%last,%advance]
  %sum = phi double [0.0,%entry],[%update,%advance]
  %count = phi double [0.0,%entry],[%terms,%advance]
  %step = phi double [0.0,%entry],[%newq,%advance]
  %when = phi double [0.0,%entry],[%newidx,%advance]
  %prev = phi double [0.0,%entry],[%size,%advance]
  %rc = call i32 (ptr,...) @scanf(ptr @scanrow,ptr %cp,ptr %rp,ptr %idxp,ptr %flagp,ptr %sizep,ptr %qp)
  %end = icmp eq i32 %rc,-1
  br i1 %end,label %done,label %check
check:
  %complete = icmp eq i32 %rc,6
  br i1 %complete,label %load,label %bad
load:
  %c = load double,ptr %cp
  %r = load double,ptr %rp
  %idx = load double,ptr %idxp
  %flag = load double,ptr %flagp
  %size = load double,ptr %sizep
  %q = load double,ptr %qp
  %reset = fcmp oeq double %flag,1.0
  %later = fcmp ogt double %idx,0.0
  %valid = or i1 %later,%reset
  %rateok = fcmp ogt double %r,0.0
  %bytesok = fcmp ogt double %size,0.0
  %ok = and i1 %bytesok,%rateok
  %go = and i1 %valid,%ok
  br i1 %go,label %consider,label %bad
consider:
  %event = and i1 %later,%reset
  br i1 %event,label %history,label %advance
history:
  %have = fcmp ogt double %prior,0.0
  br i1 %have,label %emit,label %bad
emit:
  %anchor = fdiv double %sum,%count
  %target = fdiv double %size,%anchor
  %label = call double @llvm.log2.f64(double %target)
  %nominal = fdiv double %r,6.4e+04
  %ref = fdiv double %prior,1.048576e+06
  %lastpacket = fdiv double %prev,1.31072e+05
  %quant = fdiv double %step,5.24288e+05
  %gap = fsub double %idx,%when
  %distance = fdiv double %gap,8.192e+03
  %ratio = fdiv double %prior,%r
  %relative = fdiv double %ratio,2.048e+03
  %sent = call i32 (ptr,...) @printf(ptr @row,double %c,double %r,double %idx,double %size,double %anchor,double %label,double %nominal,double %ref,double %lastpacket,double %quant,double %distance,double %relative)
  %success = icmp sgt i32 %sent,0
  br i1 %success,label %advance,label %bad
advance:
  %fresh = fcmp oeq double %idx,0.0
  %base = select i1 %fresh,double 0.0,double %sum
  %n = select i1 %fresh,double 0.0,double %count
  %inc = uitofp i1 %reset to double
  %terms = fadd double %n,%inc
  %contribution = select i1 %reset,double %size,double 0.0
  %update = fadd double %base,%contribution
  %last = select i1 %reset,double %size,double %prior
  %newq = select i1 %reset,double %q,double %step
  %newidx = select i1 %reset,double %idx,double %when
  br label %read
bad:
  ret i32 1
done:
  ret i32 0
}
