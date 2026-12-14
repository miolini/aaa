; Link against the capture layout and exact joint loss from early_state.
; Two frozen models precede the sequence of observed joint states.
@pre = private global [4096 x float] zeroinitializer,align 16
@post = private global [4096 x float] zeroinitializer,align 16
@yieldrow = private constant [30 x i8] c"%lld %.12g %.12g %.12g %.12g\0A\00"

define private double @score(ptr %model) {
  %code = alloca [10 x i16],align 16
  %h = alloca [10 x float],align 16
  %check = alloca [10 x float],align 16
  %v = getelementptr i8,ptr @input,i64 8
  %a = getelementptr i8,ptr @input,i64 32
  call void @aaa_joint_encode(ptr %v,ptr %a,ptr %model,ptr %code,ptr %h)
  call void @aaa_joint_decode(ptr %code,ptr %model,ptr %check)
  %cmp = call i32 @memcmp(ptr %h,ptr %check,i64 40)
  %valid = icmp eq i32 %cmp,0
  %e = call float @error(ptr %v,ptr %check)
  %wide = fpext float %e to double
  %result = select i1 %valid,double %wide,double -1.0
  ret double %result
}

define i32 @main() {
entry:
  %in = load ptr,ptr @stdin
  %lengthSlot = alloca i64
  %argc = call i32 (ptr,...) @scanf(ptr @length,ptr %lengthSlot)
  %parsed = icmp eq i32 %argc,1
  %char = call i32 @fgetc(ptr %in)
  %sep = icmp eq i32 %char,58
  %one = and i1 %parsed,%sep
  br i1 %one,label %read,label %bad
read:
  %bytes = load i64,ptr %lengthSlot
  %bound = icmp ule i64 %bytes,1048576
  %positive = icmp ugt i64 %bytes,0
  %ok = and i1 %bound,%positive
  %a = call i64 @fread(ptr @pre,i64 1,i64 16384,ptr %in)
  %b = call i64 @fread(ptr @post,i64 1,i64 16384,ptr %in)
  %sum = add i64 %a,%b
  %both = icmp eq i64 %sum,32768
  %have = and i1 %ok,%both
  br i1 %have,label %loop,label %bad
loop:
  %i = phi i64 [0,%read],[%next,%advance]
  %sa = phi double [0.0,%read],[%ta,%advance]
  %sb = phi double [0.0,%read],[%tb,%advance]
  %n = call i64 @fread(ptr @input,i64 1,i64 1548,ptr %in)
  %empty = icmp eq i64 %n,0
  br i1 %empty,label %end,label %verify
verify:
  %frame = load i64,ptr @input
  %ordered = icmp eq i64 %frame,%i
  %full = icmp eq i64 %n,1548
  %record = and i1 %ordered,%full
  br i1 %record,label %measure,label %bad
measure:
  %x = call double @score(ptr @pre)
  %y = call double @score(ptr @post)
  %vx = fcmp oge double %x,0.0
  %vy = fcmp oge double %y,0.0
  %valid = and i1 %vx,%vy
  %ta = fadd double %sa,%x
  %tb = fadd double %sb,%y
  br i1 %valid,label %advance,label %bad
advance:
  %next = add i64 %i,1
  br label %loop
end:
  %err = call i32 @ferror(ptr %in)
  %clean = icmp eq i32 %err,0
  %count = icmp ugt i64 %i,0
  %total = fadd double %sa,%sb
  %finite = fcmp olt double %total,0x7FF0000000000000
  %done = and i1 %clean,%count
  %normal = and i1 %done,%finite
  br i1 %normal,label %emit,label %bad
emit:
  %saved = fsub double %sa,%sb
  %width = shl i64 %bytes,3
  %cost = uitofp i64 %width to double
  %gain = fdiv double %saved,%cost
  %dense = fdiv double %saved,131072.0
  %r = call i32 (ptr,...) @printf(ptr @yieldrow,i64 %i,double %sa,double %sb,double %dense,double %gain)
  %failed = icmp slt i32 %r,0
  %status = zext i1 %failed to i32
  ret i32 %status
bad:
  ret i32 1
}

declare i32 @fgetc(ptr)
declare i32 @scanf(ptr,...)
@length = private constant [5 x i8] c"%lld\00"
