; Shared offline reader. One validated ten coordinate prequantization
; observation per frame, no clipping of long inputs to table capacity.
@points = internal global [4096 x <10 x float>] zeroinitializer,align 64
@stdin = external global ptr
declare i64 @fread(ptr,i64,i64,ptr)
declare i32 @feof(ptr)
declare i32 @ferror(ptr)
declare i32 @printf(ptr,...)
declare float @llvm.vector.reduce.fadd.v10f32(float,<10 x float>)
declare float @llvm.sqrt.f32(float)
declare float @llvm.maximum.f32(float,float)

define internal float @distance(i64 %a,i64 %b) {
  %p = getelementptr <10 x float>,ptr @points,i64 %a
  %q = getelementptr <10 x float>,ptr @points,i64 %b
  %x = load <10 x float>,ptr %p
  %y = load <10 x float>,ptr %q
  %d = fsub <10 x float> %x,%y
  %sq = fmul <10 x float> %d,%d
  %sum = call float @llvm.vector.reduce.fadd.v10f32(float 0.0,<10 x float> %sq)
  ret float %sum
}

define i32 @main() {
entry:
  %in = load ptr,ptr @stdin
  %tmp = alloca [1548 x i8],align 16
  %pos = getelementptr i8,ptr %tmp,i64 8
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%inc,%append]
  %n = call i64 @fread(ptr %tmp,i64 1,i64 1548,ptr %in)
  %empty = icmp eq i64 %n,0
  br i1 %empty,label %finish,label %check
check:
  %full = icmp eq i64 %n,1548
  %space = icmp ult i64 %i,4096
  %room = and i1 %full,%space
  br i1 %room,label %validate,label %bad
validate:
  %frame = load i64,ptr %tmp
  %sequence = icmp eq i64 %frame,%i
  %x = load <10 x float>,ptr %pos,align 4
  %square = fmul <10 x float> %x,%x
  %energy = call float @llvm.vector.reduce.fadd.v10f32(float 0.0,<10 x float> %square)
  %bounded = fcmp ole float %energy,10.0
  %valid = and i1 %bounded,%sequence
  br i1 %valid,label %append,label %bad
append:
  %p = getelementptr <10 x float>,ptr @points,i64 %i
  store <10 x float> %x,ptr %p
  %inc = add i64 %i,1
  br label %loop
finish:
  %end = call i32 @feof(ptr %in)
  %err = call i32 @ferror(ptr %in)
  %clean = icmp eq i32 %err,0
  %eof = icmp ne i32 %end,0
  %enough = icmp uge i64 %i,8
  %complete = and i1 %eof,%clean
  %ok = and i1 %complete,%enough
  br i1 %ok,label %process,label %bad
process:
  %result = call i32 @analyze(i64 %i)
  ret i32 %result
bad:
  ret i32 1
}
