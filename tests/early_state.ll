; Validate every captured code. Retain only the initial 32 states, then
; score them with the weights actually used on the final observation.
@early = internal global [32 x [108 x i8]] zeroinitializer, align 16
@input = internal global [1548 x i8] zeroinitializer, align 16
@weights = internal global [4096 x float] zeroinitializer, align 16
@stdin = external global ptr
@row = private constant [27 x i8] c"%lld %d %.12g %.12g %.12g\0A\00"
declare i32 @printf(ptr,...)
declare i64 @fread(ptr,i64,i64,ptr)
declare i32 @ferror(ptr)
declare i32 @feof(ptr)
declare i32 @memcmp(ptr,ptr,i64)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
declare void @aaa_joint_encode(ptr,ptr,ptr,ptr,ptr)
declare void @aaa_joint_decode(ptr,ptr,ptr)
declare float @llvm.fabs.f32(float)

define private float @error(ptr %in,ptr %out) {
entry:
  br label %loop
loop:
  %j = phi i64 [0,%entry],[%next,%loop]
  %old = phi float [0.0,%entry],[%sum,%loop]
  %a = getelementptr float,ptr %in,i64 %j
  %b = getelementptr float,ptr %out,i64 %j
  %x = load float,ptr %a
  %y = load float,ptr %b
  %abs = call float @llvm.fabs.f32(float %x)
  %d = fsub float 1.0,%abs
  %safe = fcmp oge float %d,0.125
  %den = select i1 %safe,float %d,float 0.125
  %target = fdiv float %x,%den
  %delta = fsub float %y,%target
  %sq = fmul float %delta,%delta
  %sum = fadd float %old,%sq
  %next = add i64 %j,1
  %more = icmp ult i64 %next,10
  br i1 %more,label %loop,label %done
done:
  ret float %sum
}

define i32 @main(){
entry:
  %in = load ptr,ptr @stdin
  %v = getelementptr i8,ptr @input,i64 8
  %a = getelementptr i8,ptr @input,i64 32
  %q = getelementptr i8,ptr @input,i64 48
  %h = getelementptr i8,ptr @input,i64 68
  %lin = getelementptr i8,ptr @input,i64 108
  %curves = getelementptr i8,ptr @input,i64 588
  %lp = getelementptr float,ptr @weights,i64 2496
  %cp = getelementptr float,ptr @weights,i64 3600
  %x = alloca [10 x i16], align 16
  %y = alloca [10 x float], align 16
  %z = alloca [10 x float], align 16
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%more,%advance]
  %n = call i64 @fread(ptr @input,i64 1,i64 1548,ptr %in)
  %empty = icmp eq i64 %n,0
  br i1 %empty,label %end,label %check
check:
  %index = load i64,ptr @input
  %seq = icmp eq i64 %i,%index
  %full = icmp eq i64 %n,1548
  %ok = and i1 %seq,%full
  br i1 %ok,label %run,label %bad
run:
  call void @llvm.memcpy.p0.p0.i64(ptr %lp,ptr %lin,i64 480,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %cp,ptr %curves,i64 960,i1 false)
  call void @aaa_joint_encode(ptr %v,ptr %a,ptr @weights,ptr %x,ptr %y)
  %p = call i32 @memcmp(ptr %x,ptr %q,i64 20)
  %r = call i32 @memcmp(ptr %y,ptr %h,i64 40)
  %first = or i32 %p,%r
  %verified = icmp eq i32 %first,0
  br i1 %verified,label %choose,label %bad
choose:
  %initial = icmp ult i64 %i,32
  br i1 %initial,label %keep,label %advance
keep:
  %dest = getelementptr [108 x i8],ptr @early,i64 %i
  call void @llvm.memcpy.p0.p0.i64(ptr %dest,ptr @input,i64 108,i1 false)
  br label %advance
advance:
  %more = add i64 %i,1
  br label %loop
replay:
  %f = phi i64 [0,%end],[%next,%continue]
  %state = getelementptr [108 x i8],ptr @early,i64 %f
  call void @llvm.memcpy.p0.p0.i64(ptr @input,ptr %state,i64 108,i1 false)
  call void @aaa_joint_decode(ptr %q,ptr @weights,ptr %z)
  %mismatch = call float @error(ptr %v,ptr %z)
  call void @aaa_joint_encode(ptr %v,ptr %a,ptr @weights,ptr %x,ptr %y)
  call void @aaa_joint_decode(ptr %x,ptr @weights,ptr %z)
  %verify = call i32 @memcmp(ptr %y,ptr %z,i64 40)
  %same = icmp eq i32 %verify,0
  %s = call float @error(ptr %v,ptr %h)
  %t = call float @error(ptr %v,ptr %z)
  %ss = fadd float %t,%s
  %total = fadd float %ss,%mismatch
  %stable = fcmp olt float %total,1.0e+30
  %valid = and i1 %same,%stable
  br i1 %valid,label %print,label %bad
print:
  %cmp = call i32 @memcmp(ptr %x,ptr %q,i64 20)
  %changed = icmp ne i32 %cmp,0
  %flag = zext i1 %changed to i32
  %before = fpext float %s to double
  %after = fpext float %t to double
  %frozen = fpext float %mismatch to double
  %out = call i32 (ptr,...) @printf(ptr @row,i64 %f,i32 %flag,double %before,double %after,double %frozen)
  %printed = icmp sgt i32 %out,0
  br i1 %printed,label %continue,label %bad
continue:
  %next = add i64 %f,1
  %again = icmp ult i64 %next,32
  br i1 %again,label %replay,label %done
done:
  ret i32 0
end:
  %error = call i32 @ferror(ptr %in)
  %eof = call i32 @feof(ptr %in)
  %ended = icmp ne i32 %eof,0
  %clean = icmp eq i32 %error,0
  %read = and i1 %clean,%ended
  %enough = icmp ugt i64 %i,32
  %normal = and i1 %read,%enough
  br i1 %normal,label %replay,label %bad
bad:
  ret i32 1
}
