; One client per process. At packet i forget i-30 before making an
; admission decision. Mandatory service always runs and can incur debt.
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
@ring = internal global [30 x i64] zeroinitializer
@input = private constant [25 x i8] c"%lld %lld %lld %lld %lld\00"
@output = private constant [41 x i8] c"%lld %lld %lld %lld %lld %lld %lld %lld\0A\00"
define i32 @main() {
entry:
  %ap = alloca i64
  %np = alloca i64
  %op = alloca i64
  %up = alloca i64
  %limitp = alloca i64
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%update]
  %guard = phi i64 [250000,%entry],[%peak,%update]
  %mean = phi i64 [0,%entry],[%average,%update]
  %estimate = phi i64 [33333333,%entry],[%forecast,%update]
  %history = phi i64 [0,%entry],[%total,%update]
  %rc = call i32 (ptr,...) @scanf(ptr @input,ptr %op,ptr %up,ptr %limitp,ptr %np,ptr %ap)
  %eof = icmp eq i32 %rc,-1
  %full = icmp eq i32 %rc,5
  br i1 %full,label %read,label %end
read:
  %ord = load i64,ptr %op
  %cpu = load i64,ptr %up
  %cap = load i64,ptr %limitp
  %seq = icmp eq i64 %ord,%i
  %bounded = icmp ule i64 %cpu,1000000000000
  %ceiling = icmp ule i64 %cap,1000000000000
  %range = and i1 %bounded,%ceiling
  %fields = and i1 %seq,%range
  %ns = load i64,ptr %np
  %ns0 = sub i64 %ns,1
  %limited = icmp ult i64 %ns0,1000000000000
  %timeok = and i1 %fields,%limited
  %audio = load i64,ptr %ap
  %nested = icmp ule i64 %audio,%ns
  %valid = and i1 %timeok,%nested
  br i1 %valid,label %update,label %error
update:
  %pos = urem i64 %i,30
  %slot = getelementptr i64,ptr @ring,i64 %pos
  %old = load i64,ptr %slot
  %used = sub i64 %history,%old
  %credit = sub i64 %cap,%used
  %room = icmp sgt i64 %credit,0
  %allowance = select i1 %room,i64 %credit,i64 0
  store i64 %cpu,ptr %slot
  %total = add i64 %used,%cpu
  %delta = sub i64 %total,%cap
  %over = icmp sgt i64 %delta,0
  %debt = select i1 %over,i64 %delta,i64 0
  ; Forecast before incorporating the observation under test.
  %slack = sub i64 33333333,%estimate
  %prior = mul i64 %estimate,3
  %combined = add i64 %prior,%ns
  %rounded = add i64 %combined,2
  %forecast = lshr i64 %rounded,2
  ; A decaying peak replaces the audio component of the joint forecast.
  %has = icmp ne i64 %audio,0
  %reserve = select i1 %has,i64 %guard,i64 0
  %other = sub i64 %estimate,%mean
  %cost = add i64 %other,%reserve
  %free = sub i64 33333333,%cost
  %positive = icmp sgt i64 %free,0
  %optional = select i1 %positive,i64 %free,i64 0
  %previous = mul i64 %mean,3
  %sum = add i64 %previous,%audio
  %round = add i64 %sum,2
  %average = lshr i64 %round,2
  %step = lshr i64 %guard,5
  %decayed = sub i64 %guard,%step
  %larger = icmp ugt i64 %audio,%decayed
  %peak = select i1 %larger,i64 %audio,i64 %decayed
  %printed = call i32 (ptr,...) @printf(ptr @output,i64 %i,i64 %allowance,i64 %total,i64 %debt,i64 %estimate,i64 %slack,i64 %reserve,i64 %optional)
  %next = add i64 %i,1
  br label %loop
end:
  %any = icmp ne i64 %i,0
  %done = and i1 %eof,%any
  %status = select i1 %done,i32 0,i32 1
  ret i32 %status
error:
  ret i32 1
}
