; A training epoch gives each observed motion stratum equal total mass.
; Class 0 denotes a validation example. Class 4 has no temporal predecessor
; and keeps its nominal weight, independent of the other stratum counts.
@classes = private global [4096 x i32] zeroinitializer
@counts = private global [5 x i64] zeroinitializer
@read_class = private constant [3 x i8] c"%d\00"
@emit_weight = private constant [7 x i8] c"%.15g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)

define i32 @main() {
entry:
  %p = alloca i32
  br label %read
read:
  %n = phi i64 [0,%entry],[%nn,%add]
  %bands = phi i64 [0,%entry],[%distinct,%add]
  %sum = phi i64 [0,%entry],[%total,%add]
  %result = call i32 (ptr,...) @scanf(ptr @read_class,ptr %p)
  %end = icmp eq i32 %result,-1
  br i1 %end,label %validate,label %check
check:
  %ok = icmp eq i32 %result,1
  %room = icmp ult i64 %n,4096
  %field = and i1 %room,%ok
  br i1 %field,label %type,label %bad
type:
  %c = load i32,ptr %p
  %valid = icmp ult i32 %c,5
  br i1 %valid,label %add,label %bad
add:
  %dest = getelementptr i32,ptr @classes,i64 %n
  store i32 %c,ptr %dest
  %freq = getelementptr i64,ptr @counts,i32 %c
  %old = load i64,ptr %freq
  %new = add i64 %old,1
  store i64 %new,ptr %freq
  %index = sub i32 %c,1
  %eligible = icmp ult i32 %index,3
  %fresh = icmp eq i64 %old,0
  %seen = and i1 %fresh,%eligible
  %inc = zext i1 %seen to i64
  %unit = zext i1 %eligible to i64
  %distinct = add i64 %bands,%inc
  %total = add i64 %sum,%unit
  %nn = add i64 %n,1
  br label %read
validate:
  %usable = icmp uge i64 %bands,2
  br i1 %usable,label %prepare,label %bad
prepare:
  %mass = uitofp i64 %sum to double
  %b = uitofp i64 %bands to double
  %goal = fdiv double %mass,%b
  br label %emit
emit:
  %i = phi i64 [0,%prepare],[%in,%advance]
  %ptr = getelementptr i32,ptr @classes,i64 %i
  %key = load i32,ptr %ptr
  %q = getelementptr i64,ptr @counts,i32 %key
  %count = load i64,ptr %q
  %size = uitofp i64 %count to double
  %weight = fdiv double %goal,%size
  %held = icmp eq i32 %key,0
  %cold = icmp eq i32 %key,4
  %train = select i1 %cold,double 1.0,double %weight
  %out = select i1 %held,double 0.0,double %train
  %rc = call i32 (ptr,...) @printf(ptr @emit_weight,double %out)
  %wrote = icmp sgt i32 %rc,0
  br i1 %wrote,label %advance,label %bad
advance:
  %in = add i64 %i,1
  %more = icmp ult i64 %in,%n
  br i1 %more,label %emit,label %done
done:
  ret i32 0
bad:
  ret i32 1
}
