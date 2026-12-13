; Read records from capture_joint and reconstruct the exact state needed
; by the two learned coupling layers. Recheck the transmitted code too.
@input = internal global [1548 x i8] zeroinitializer, align 16
@weights = internal global [4096 x float] zeroinitializer, align 16
@stdin = external global ptr
@fmt = private constant [55 x i8] c"%lld\09%d\09%.9g\09%.9g\09%.9g\09%.9g\09%.9g\09%.9g\09%d\09%.9g\09%d\09%.9g\0A\00"
declare i32 @printf(ptr,...)
declare i64 @fread(ptr,i64,i64,ptr)
declare i32 @ferror(ptr)
declare i32 @feof(ptr)
declare i32 @memcmp(ptr,ptr,i64)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
declare void @roundtrip(ptr,ptr,ptr,ptr)
declare void @exposure(ptr,ptr,ptr,ptr)
declare void @rounding(ptr,ptr,ptr,ptr,ptr)
declare void @aaa_joint_encode(ptr,ptr,ptr,ptr,ptr)
declare float @llvm.fabs.f32(float)

define i32 @main() {
entry:
  %in = load ptr, ptr @stdin
  %keys = call ptr @getenv(ptr @keyenv)
  %has = icmp ne ptr %keys,null
  %prediction = alloca [10 x float], align 16
  %v = getelementptr i8, ptr @input, i64 8
  %a = getelementptr i8, ptr @input, i64 32
  %q = getelementptr i8, ptr @input, i64 48
  %h = getelementptr i8, ptr @input, i64 68
  %lin = getelementptr i8, ptr @input, i64 108
  %curves = getelementptr i8, ptr @input, i64 588
  %linDst = getelementptr float, ptr @weights, i64 2496
  %curveDst = getelementptr float, ptr @weights, i64 3600
  %coded = alloca [10 x float], align 16
  %segments = alloca [10 x i32], align 16
  %basis = alloca [10 x float], align 16
  %target = alloca [10 x float], align 16
  %plain = alloca [10 x float], align 16
  %restored = alloca [10 x float], align 16
  %actual = alloca [10 x float], align 16
  %symbols = alloca [10 x i16], align 16
  br label %loop
loop:
  %frame = phi i64 [0,%entry],[%next,%step]
  %n = call i64 @fread(ptr @input,i64 1,i64 1548,ptr %in)
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %done, label %check
check:
  %f = load i64, ptr @input
  %ordered = icmp eq i64 %f, %frame
  %full = icmp eq i64 %n, 1548
  %ok = and i1 %ordered, %full
  br i1 %ok, label %model, label %bad
model:
  call void @llvm.memcpy.p0.p0.i64(ptr %linDst,ptr %lin,i64 480,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %curveDst,ptr %curves,i64 960,i1 false)
  call void @aaa_joint_encode(ptr %v,ptr %a,ptr @weights,ptr %symbols,ptr %actual)
  %d = call i32 @memcmp(ptr %symbols,ptr %q,i64 20)
  %b = call i32 @memcmp(ptr %actual,ptr %h,i64 40)
  %diff = or i32 %d, %b
  %match = icmp eq i32 %diff, 0
  br i1 %match, label %probe, label %bad
probe:
  br i1 %has, label %flags, label %skip
flags:
  %fp = getelementptr i8, ptr %keys,i64 %frame
  %byte = load i8, ptr %fp
  %flag = sub i8 %byte, 48
  %legal = icmp ult i8 %flag, 2
  %inter = icmp ne i64 %frame,0
  %reset = icmp eq i8 %flag,1
  %start = or i1 %inter,%reset
  %correct = and i1 %legal,%start
  br i1 %correct,label %predict,label %bad
predict:
  %key = zext i8 %flag to i64
  %success = call i1 @temporal(ptr %q,ptr %prediction,i64 %key)
  %wide = zext i8 %flag to i32
  br i1 %success,label %forward,label %bad
skip:
  store <10 x float> zeroinitializer, ptr %prediction,align 16
  br label %forward
forward:
  %kind = phi i32 [-1,%skip],[%wide,%predict]
  call void @roundtrip(ptr %v,ptr @weights,ptr %coded,ptr %restored)
  call void @exposure(ptr %q,ptr @weights,ptr %segments,ptr %basis)
  call void @rounding(ptr %v,ptr %coded,ptr @weights,ptr %target,ptr %plain)
  br label %lane
lane:
  %i = phi i32 [0,%forward],[%inc,%emit]
  %p_v = getelementptr float, ptr %v, i32 %i
  %x_v = load float, ptr %p_v
  %y_v = fpext float %x_v to double
  %p_coded = getelementptr float, ptr %coded, i32 %i
  %x_coded = load float, ptr %p_coded
  %y_coded = fpext float %x_coded to double
  %p_restored = getelementptr float, ptr %restored, i32 %i
  %x_restored = load float, ptr %p_restored
  %y_restored = fpext float %x_restored to double
  %p_actual = getelementptr float, ptr %actual, i32 %i
  %x_actual = load float, ptr %p_actual
  %y_actual = fpext float %x_actual to double
  %err = fsub float %x_v, %x_restored
  %abs = call float @llvm.fabs.f32(float %err)
  %small = fcmp olt float %abs, 0x3EB0000000000000
  br i1 %small, label %emit, label %bad
emit:
  %idx = getelementptr i32,ptr %segments,i32 %i
  %seg = load i32,ptr %idx
  %bf = getelementptr float,ptr %basis,i32 %i
  %coef = load float,ptr %bf
  %bd = fpext float %coef to double
  %pred = getelementptr float,ptr %prediction,i32 %i
  %value = load float,ptr %pred
  %pd = fpext float %value to double
  %tp = getelementptr float, ptr %target, i32 %i
  %rp = getelementptr float, ptr %plain, i32 %i
  %t = load float, ptr %tp
  %r = load float, ptr %rp
  %td = fpext float %t to double
  %rd = fpext float %r to double
  call i32 (ptr,...) @printf(ptr @fmt,i64 %frame,i32 %i,double %y_v,double %y_coded,double %y_restored,double %y_actual,double %td,double %rd,i32 %kind,double %pd,i32 %seg,double %bd)
  %inc = add i32 %i, 1
  %more = icmp ult i32 %inc, 10
  br i1 %more, label %lane, label %step
step:
  %next = add i64 %frame, 1
  br label %loop
done:
  br i1 %has,label %length,label %final
length:
  %len = call i64 @strlen(ptr %keys)
  %exact = icmp eq i64 %len,%frame
  br i1 %exact,label %final,label %bad
final:
  %end = call i32 @feof(ptr %in)
  %errcode = call i32 @ferror(ptr %in)
  %eof = icmp ne i32 %end, 0
  %clean = icmp eq i32 %errcode, 0
  %nonempty = icmp ne i64 %frame, 0
  %valid = and i1 %eof, %clean
  %pass = and i1 %valid, %nonempty
  %rc = select i1 %pass, i32 0, i32 1
  ret i32 %rc
bad:
  ret i32 1
}

; Replay the production temporal predictor. The entropy coder transports
; residuals exactly, so any failure of the state or symbol comparison
; invalidates the diagnostic.
@keyenv = private constant [15 x i8] c"AAA_TRACE_KEYS\00"
@prior = internal global [910 x float] zeroinitializer, align 16
@dest = internal global [910 x float] zeroinitializer, align 16
@recovered = internal global [910 x float] zeroinitializer, align 16
declare ptr @getenv(ptr)
declare i64 @strlen(ptr)
declare void @aaa_joint_kan(ptr,ptr,ptr,i64,i64)
declare void @aaa_joint_decode(ptr,ptr,ptr)

define internal i1 @temporal(ptr %q,ptr %out,i64 %key) {
entry:
  %res = alloca [10 x i16], align 16
  %guess = alloca [10 x i16], align 16
  %t = load <10 x i16>, ptr %q, align 2
  store <10 x i16> %t, ptr %res, align 16
  call void @aaa_joint_kan(ptr %res,ptr @prior,ptr @dest,i64 %key,i64 0)
  %wire = load <10 x i16>, ptr %res, align 16
  %p = sub <10 x i16> %t, %wire
  store <10 x i16> %p, ptr %guess, align 16
  call void @aaa_joint_decode(ptr %guess,ptr @weights,ptr %out)
  call void @aaa_joint_kan(ptr %res,ptr @prior,ptr @recovered,i64 %key,i64 1)
  %a = call i32 @memcmp(ptr %res,ptr %q,i64 20)
  %b = call i32 @memcmp(ptr @dest,ptr @recovered,i64 3640)
  call void @llvm.memcpy.p0.p0.i64(ptr @prior,ptr @dest,i64 3640,i1 false)
  %d = or i32 %a,%b
  %ok = icmp eq i32 %d,0
  ret i1 %ok
}
