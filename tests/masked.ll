; Isolated erasure training. The current target coordinate is never
; read by its predictor. Training receives the true code afterwards.
@recovery_mode = internal constant i32 0
@previous = private global [10 x i16] zeroinitializer,align 16
@model = private global [10 x [10 x [9 x double]]] zeroinitializer
@line = private constant [43 x i8] c"%lld %lld %lld %d %d %d %.12g %.12g %.12g\0A\00"
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
declare double @llvm.maxnum.f64(double,double)
declare double @llvm.minnum.f64(double,double)
declare double @llvm.round.f64(double)
declare i32 @dprintf(i32,ptr,...)

define private double @recover(ptr %code,ptr %past,i64 %absent,double %step) {
entry:
  %priorp = getelementptr i16,ptr %past,i64 %absent
  %priorcode = load i16,ptr %priorp
  %bias = sitofp i16 %priorcode to double
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %total = phi double [%bias,%entry],[%out,%advance]
  %hidden = icmp eq i64 %i,%absent
  br i1 %hidden,label %advance,label %edge
edge:
  %p = getelementptr i16,ptr %code,i64 %i
  %oldp = getelementptr i16,ptr %past,i64 %i
  %curr = load i16,ptr %p,align 2
  %old = load i16,ptr %oldp
  %a = sitofp i16 %curr to double
  %b = sitofp i16 %old to double
  %x = fsub double %a,%b
  ; Nonuniform signed grid. Preserve resolution around zero and keep
  ; the entire tail in the last interpolation interval.
  %mode = load i32,ptr @recovery_mode
  %dense = icmp uge i32 %mode,1
  %abs = call double @llvm.fabs.f64(double %x)
  %den = fadd double %abs,1.0
  %unit = fdiv double %x,%den
  %compact = fmul double %unit,4.0
  %wide = fmul double %x,0.5
  %scaled = select i1 %dense,double %compact,double %wide
  %shift = fadd double %scaled,4.0
  %high = call double @llvm.minnum.f64(double %shift,double 8.0)
  %z = call double @llvm.maxnum.f64(double %high,double 0.0)
  %ix = fptoui double %z to i64
  %last = icmp eq i64 %ix,8
  %k = select i1 %last,i64 7,i64 %ix
  %lo = uitofp i64 %k to double
  %r = fsub double %z,%lo
  %l = fsub double 1.0,%r
  %kp = getelementptr [10 x [10 x [9 x double]]],ptr @model,i64 0,i64 %absent,i64 %i,i64 %k
  %np = getelementptr double,ptr %kp,i64 1
  %u = load double,ptr %kp
  %v = load double,ptr %np
  %left = fmul double %u,%l
  %right = fmul double %v,%r
  %value = fadd double %left,%right
  %sum = fadd double %total,%value
  %d0 = fmul double %step,%l
  %d1 = fmul double %step,%r
  %f0 = fadd double %u,%d0
  %f1 = fadd double %v,%d1
  store double %f0,ptr %kp
  store double %f1,ptr %np
  br label %advance
advance:
  %out = phi double [%total,%loop],[%sum,%edge]
  %next = add i64 %i,1
  %more = icmp ult i64 %next,10
  br i1 %more,label %loop,label %done
done:
  ret double %out
}

define private double @damage(ptr %q,ptr %slot,i16 %symbol,ptr %reference) {
  %h = alloca [10 x float],align 16
  store i16 %symbol,ptr %slot,align 2
  call void @aaa_joint_decode(ptr %q,ptr @weights,ptr %h)
  %x = load <10 x float>,ptr %h,align 16
  %y = load <10 x float>,ptr %reference,align 4
  %error = fsub <10 x float> %x,%y
  %sq = fmul <10 x float> %error,%error
  %loss = call float @llvm.vector.reduce.fadd.v10f32(float 0.0,<10 x float> %sq)
  %s = fpext float %loss to double
  ret double %s
}
declare float @llvm.vector.reduce.fadd.v10f32(float,<10 x float>)


; Each slot holds previous and current ten component vectors.
@ring = private global [16 x [20 x i16]] zeroinitializer
@age = private global i64 0
@replay_line = private constant [23 x i8] c"REPLAY %lld %lld %lld\0A\00"

@rank_line = private constant [20 x i8] c"RANK %lld %.17g %d\0A\00"

; Sum errors across the entire embedding with a fixed model snapshot.
define private double @surprise(i64 %idx,i1 %squared) {
entry:
  %a = getelementptr [20 x i16],ptr @ring,i64 %idx
  %b = getelementptr i16,ptr %a,i64 10
  br label %loop
loop:
  %j = phi i64 [0,%entry],[%next,%loop]
  %acc = phi double [0.0,%entry],[%sum,%loop]
  %est = call double @recover(ptr %b,ptr %a,i64 %j,double 0.0)
  %p = getelementptr i16,ptr %b,i64 %j
  %v = load i16,ptr %p
  %y = sitofp i16 %v to double
  %e = fsub double %est,%y
  %abs = call double @llvm.fabs.f64(double %e)
  %square = fmul double %e,%e
  %term = select i1 %squared,double %square,double %abs
  %sum = fadd double %acc,%term
  %next = add i64 %j,1
  %more = icmp ult i64 %next,10
  br i1 %more,label %loop,label %done
done:
  ret double %sum
}

; Rank prior to updating. Resolve exact ties in observation order.
define private i1 @selected(ptr %scores,i64 %i) {
entry:
  %p = getelementptr double,ptr %scores,i64 %i
  %loss = load double,ptr %p
  br label %rank
rank:
  %k = phi i64 [0,%entry],[%next,%rank]
  %count = phi i64 [0,%entry],[%n,%rank]
  %q = getelementptr double,ptr %scores,i64 %k
  %other = load double,ptr %q
  %larger = fcmp ogt double %other,%loss
  %tie = fcmp oeq double %other,%loss
  %older = icmp ult i64 %k,%i
  %wins = and i1 %tie,%older
  %ahead = or i1 %larger,%wins
  %mode = load i32,ptr @recovery_mode
  %global = icmp eq i32 %mode,3
  %diff = xor i64 %k,%i
  %local = icmp ult i64 %diff,8
  %valid = or i1 %global,%local
  %beats = and i1 %valid,%ahead
  %inc = zext i1 %beats to i64
  %n = add i64 %count,%inc
  %next = add i64 %k,1
  %more = icmp ult i64 %next,16
  br i1 %more,label %rank,label %end
end:
  %quota = select i1 %global,i64 8,i64 4
  %priority = icmp ult i64 %n,%quota
  ; Avoid biasing the evaluation subset toward the easiest transitions.
  %check = icmp eq i32 %mode,5
  %mod4 = and i64 %n,3
  %update = icmp ne i64 %mod4,1
  %accept = select i1 %check,i1 %update,i1 %priority
  %bit = zext i1 %accept to i32
  call i32 (ptr,...) @printf(ptr @rank_line,i64 %i,double %loss,i32 %bit)
  ret i1 %accept
}

define private void @review(ptr %past,ptr %current) {
entry:
  br label %loop
loop:
  %lane = phi i64 [0,%entry],[%next,%loop]
  %estimate = call double @recover(ptr %current,ptr %past,i64 %lane,double 0.0)
  %p = getelementptr i16,ptr %current,i64 %lane
  %label = load i16,ptr %p,align 2
  %y = sitofp i16 %label to double
  %diff = fsub double %y,%estimate
  %low = call double @llvm.maxnum.f64(double %diff,double -4.0)
  %clip = call double @llvm.minnum.f64(double %low,double 4.0)
  %gain = fmul double %clip,0.015625
  call double @recover(ptr %current,ptr %past,i64 %lane,double %gain)
  %next = add i64 %lane,1
  %more = icmp ult i64 %next,10
  br i1 %more,label %loop,label %done
done:
  ret void
}

@guard_line = private constant [27 x i8] c"GUARD %lld %.17g %.17g %d\0A\00"

; Validate exclusively on examples omitted from this additional update.
define private double @validate(ptr %training) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%advance]
  %sum = phi double [0.0,%entry],[%loss,%advance]
  %p = getelementptr i1,ptr %training,i64 %i
  %used = load i1,ptr %p
  br i1 %used,label %advance,label %test
test:
  %error = call double @surprise(i64 %i,i1 false)
  %total = fadd double %sum,%error
  br label %advance
advance:
  %loss = phi double [%sum,%loop],[%total,%test]
  %next = add i64 %i,1
  %more = icmp ult i64 %next,16
  br i1 %more,label %loop,label %done
done:
  ret double %loss
}

@energy_line = private constant [27 x i8] c"ENERGY %lld %lld %.17g %d\0A\00"
define private i1 @remember(ptr %code,i64 %frame,i1 %reset) {
entry:
  %snapshot = alloca [900 x double]
  %training = alloca [16 x i1]
  %scores = alloca [16 x double]
  %version = load i32,ptr @recovery_mode
  %guarded = icmp eq i32 %version,5
  %growing = icmp uge i32 %version,6
  %energy = icmp eq i32 %version,7
  %offset = sub i32 %version,3
  %priority = icmp ult i32 %offset,3
  br i1 %reset,label %forget,label %record
forget:
  store i64 0,ptr @age
  call void @llvm.memset.p0.i64(ptr @ring,i8 0,i64 640,i1 false)
  ret i1 true
record:
  %old = load i64,ptr @age
  %new = add i64 %old,1
  store i64 %new,ptr @age
  %idx = and i64 %old,15
  %a = getelementptr [20 x i16],ptr @ring,i64 %idx
  %b = getelementptr i16,ptr %a,i64 10
  call void @llvm.memcpy.p0.p0.i64(ptr %a,ptr @previous,i64 20,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %b,ptr %code,i64 20,i1 false)
  %full = icmp eq i64 %idx,15
  %four = icmp eq i64 %new,4
  %eight = icmp eq i64 %new,8
  %boundary = or i1 %four,%eight
  %early = and i1 %boundary,%growing
  %ready = or i1 %full,%early
  %limit = add i64 %idx,1
  br i1 %ready,label %prepare,label %skip
prepare:
  br i1 %priority,label %score,label %start
score:
  %s = phi i64 [0,%prepare],[%sn,%score]
  %value = call double @surprise(i64 %s,i1 false)
  %p = getelementptr double,ptr %scores,i64 %s
  store double %value,ptr %p
  %sn = add i64 %s,1
  %again = icmp ult i64 %sn,16
  br i1 %again,label %score,label %start
start:
  br i1 %guarded,label %save,label %sweep
save:
  call void @llvm.memcpy.p0.p0.i64(ptr %snapshot,ptr @model,i64 7200,i1 false)
  br label %sweep
sweep:
  %fine = phi i1 [false,%start],[false,%save],[%fine,%advance],[true,%trigger]
  %i = phi i64 [0,%start],[0,%save],[%next,%advance],[0,%trigger]
  br i1 %priority,label %choose,label %learn
choose:
  %train = call i1 @selected(ptr %scores,i64 %i)
  %slot = getelementptr i1,ptr %training,i64 %i
  store i1 %train,ptr %slot
  br i1 %train,label %learn,label %advance
learn:
  %past = getelementptr [20 x i16],ptr @ring,i64 %i
  %current = getelementptr i16,ptr %past,i64 10
  call void @review(ptr %past,ptr %current)
  br label %advance
advance:
  %next = add i64 %i,1
  %more = icmp ult i64 %next,%limit
  br i1 %more,label %sweep,label %assess
assess:
  %firstpass = xor i1 %fine,true
  %measureNow = and i1 %energy,%firstpass
  br i1 %measureNow,label %measure,label %finish
measure:
  %index = phi i64 [0,%assess],[%inc,%measure]
  %acc = phi double [0.0,%assess],[%sum,%measure]
  %sq = call double @surprise(i64 %index,i1 true)
  %sum = fadd double %acc,%sq
  %inc = add i64 %index,1
  %remain = icmp ult i64 %inc,%limit
  br i1 %remain,label %measure,label %decide
decide:
  %units = uitofp i64 %limit to double
  %cut = fmul double %units,5.0
  %active = fcmp ogt double %sum,%cut
  %take = zext i1 %active to i32
  call i32 (ptr,...) @printf(ptr @energy_line,i64 %frame,i64 %limit,double %sum,i32 %take)
  br i1 %active,label %trigger,label %log
trigger:
  br label %sweep
finish:
  br i1 %guarded,label %baseline,label %log
baseline:
  %j = phi i64 [0,%finish],[%jn,%baseline]
  %total = phi double [0.0,%finish],[%loss,%baseline]
  %sample = getelementptr i1,ptr %training,i64 %j
  %used = load i1,ptr %sample
  %oldp = getelementptr double,ptr %scores,i64 %j
  %err = load double,ptr %oldp
  %delta = select i1 %used,double 0.0,double %err
  %loss = fadd double %total,%delta
  %jn = add i64 %j,1
  %another = icmp ult i64 %jn,16
  br i1 %another,label %baseline,label %validate
validate:
  %candidate = call double @validate(ptr %training)
  %keep = fcmp ole double %candidate,%loss
  %accepted = zext i1 %keep to i32
  call i32 (ptr,...) @printf(ptr @guard_line,i64 %frame,double %loss,double %candidate,i32 %accepted)
  br i1 %keep,label %log,label %rollback
rollback:
  call void @llvm.memcpy.p0.p0.i64(ptr @model,ptr %snapshot,i64 7200,i1 false)
  %diff = call i32 @memcmp(ptr @model,ptr %snapshot,i64 7200)
  %same = icmp eq i32 %diff,0
  %restored = call double @validate(ptr %training)
  %equal = fcmp oeq double %restored,%loss
  %valid = and i1 %same,%equal
  br i1 %valid,label %log,label %bad
bad:
  ret i1 false
log:
  %first = sub i64 %frame,%idx
  %n = call i32 (ptr,...) @printf(ptr @replay_line,i64 %frame,i64 %first,i64 %new)
  %ok = icmp sgt i32 %n,0
  ret i1 %ok
skip:
  ret i1 true
}

define private i1 @mask(ptr %q,ptr %h,i64 %key,i64 %frame) {
entry:
  %copy = alloca [10 x i16],align 16
  %reset = icmp ne i64 %key,0
  br i1 %reset,label %clear,label %loop
clear:
  call void @llvm.memset.p0.i64(ptr @previous,i8 0,i64 20,i1 false)
  call void @llvm.memset.p0.i64(ptr @model,i8 0,i64 7200,i1 false)
  br label %loop
loop:
  %j = phi i64 [0,%entry],[0,%clear],[%next,%advance]
  call void @llvm.memcpy.p0.p0.i64(ptr %copy,ptr %q,i64 20,i1 false)
  %slot = getelementptr i16,ptr %copy,i64 %j
  %label = load i16,ptr %slot,align 2
  store i16 -32768,ptr %slot,align 2
  %a = call double @recover(ptr %copy,ptr @previous,i64 %j,double 0.0)
  store i16 32767,ptr %slot,align 2
  %b = call double @recover(ptr %copy,ptr @previous,i64 %j,double 0.0)
  %blind = fcmp oeq double %a,%b
  br i1 %blind,label %evaluate,label %fail
evaluate:
  %round = call double @llvm.round.f64(double %a)
  %lo = call double @llvm.maxnum.f64(double %round,double -32768.0)
  %safe = call double @llvm.minnum.f64(double %lo,double 32767.0)
  %guess = fptosi double %safe to i16
  %pp = getelementptr i16,ptr @previous,i64 %j
  %last = load i16,ptr %pp
  %zero = call double @damage(ptr %copy,ptr %slot,i16 0,ptr %h)
  %hold = call double @damage(ptr %copy,ptr %slot,i16 %last,ptr %h)
  %fill = call double @damage(ptr %copy,ptr %slot,i16 %guess,ptr %h)
  %v = sext i16 %label to i32
  %w = sext i16 %last to i32
  %u = sext i16 %guess to i32
  %n = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @line,i64 %frame,i64 %key,i64 %j,i32 %v,i32 %w,i32 %u,double %zero,double %hold,double %fill)
  %sent = icmp sgt i32 %n,0
  br i1 %sent,label %advance,label %fail
advance:
  %truth = sitofp i16 %label to double
  %err = fsub double %truth,%a
  %floor = call double @llvm.maxnum.f64(double %err,double -4.0)
  %clip = call double @llvm.minnum.f64(double %floor,double 4.0)
  %step = fmul double %clip,0.03125
  call double @recover(ptr %copy,ptr @previous,i64 %j,double %step)
  %next = add i64 %j,1
  %more = icmp ult i64 %next,10
  br i1 %more,label %loop,label %done
done:
  %version = load i32,ptr @recovery_mode
  %buffered = icmp uge i32 %version,2
  br i1 %buffered,label %retain,label %finish
retain:
  %ok = call i1 @remember(ptr %q,i64 %frame,i1 %reset)
  br i1 %ok,label %finish,label %fail
finish:
  call void @llvm.memcpy.p0.p0.i64(ptr @previous,ptr %q,i64 20,i1 false)
  ret i1 true
fail:
  ret i1 false
}
