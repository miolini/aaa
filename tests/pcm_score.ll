; Measure the complete interleaved native PCM stream. No padding or mixing.
; Arguments are reference, reconstruction, byte count, channel count.
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @fgetc(ptr)
declare i32 @ferror(ptr)
declare i32 @fclose(ptr)
declare ptr @malloc(i64)
declare void @free(ptr)
declare i64 @atoll(ptr)
declare double @llvm.log10.f64(double)
declare i32 @printf(ptr, ...)
@read = private constant [3 x i8] c"rb\00"
@format = private constant [16 x i8] c"%.6f\09%.6f\09%.6f\0A\00"
@mono = private constant [14 x i8] c"%.6f\09%.6f\09NA\0A\00"

define private i1 @load_pcm(ptr %name, ptr %dst, i64 %n) {
  %fp = call ptr @fopen(ptr %name, ptr @read)
  %ok = icmp ne ptr %fp, null
  br i1 %ok, label %load, label %bad
load:
  %got = call i64 @fread(ptr %dst, i64 1, i64 %n, ptr %fp)
  %tail = call i32 @fgetc(ptr %fp)
  %err = call i32 @ferror(ptr %fp)
  %closed = call i32 @fclose(ptr %fp)
  %exact = icmp eq i64 %got, %n
  %end = icmp slt i32 %tail, 0
  %clean = icmp eq i32 %err, 0
  %done = icmp eq i32 %closed, 0
  %a = and i1 %exact, %end
  %b = and i1 %clean, %done
  %valid = and i1 %a, %b
  ret i1 %valid
bad:
  ret i1 false
}

define private double @score(double %sse, i64 %n) {
  %nf = uitofp i64 %n to double
  %peak = fmul double %nf, 1073676289.0
  %ratio = fdiv double %peak, %sse
  %log = call double @llvm.log10.f64(double %ratio)
  %result = fmul double %log, 10.0
  ret double %result
}

define i32 @main(i32 %argc, ptr %argv) {
  %args = icmp eq i32 %argc, 5
  br i1 %args, label %parse, label %bad
parse:
  %a1 = getelementptr ptr, ptr %argv, i64 1
  %a2 = getelementptr ptr, ptr %argv, i64 2
  %a3 = getelementptr ptr, ptr %argv, i64 3
  %a4 = getelementptr ptr, ptr %argv, i64 4
  %ref = load ptr, ptr %a1
  %out = load ptr, ptr %a2
  %size = load ptr, ptr %a3
  %channels = load ptr, ptr %a4
  %n = call i64 @atoll(ptr %size)
  %ch = call i64 @atoll(ptr %channels)
  %limit = sub i64 %n, 1
  %bounded = icmp ult i64 %limit, 2147483648
  %mono = icmp eq i64 %ch, 1
  %stereo = icmp eq i64 %ch, 2
  %known = or i1 %mono, %stereo
  %mask = select i1 %mono, i64 1, i64 3
  %extra = and i64 %n, %mask
  %whole = icmp eq i64 %extra, 0
  %possible = and i1 %bounded, %known
  %valid = and i1 %possible, %whole
  br i1 %valid, label %alloc, label %bad
alloc:
  %total = mul i64 %n, 2
  %x = call ptr @malloc(i64 %total)
  %ok = icmp ne ptr %x, null
  br i1 %ok, label %read, label %bad
read:
  %y = getelementptr i8, ptr %x, i64 %n
  %rx = call i1 @load_pcm(ptr %ref, ptr %x, i64 %n)
  %ry = call i1 @load_pcm(ptr %out, ptr %y, i64 %n)
  %both = and i1 %rx, %ry
  %samples = lshr i64 %n, 1
  br i1 %both, label %loop, label %err
loop:
  %i = phi i64 [0, %read], [%next, %loop]
  %left = phi double [0.0, %read], [%ls, %loop]
  %right = phi double [0.0, %read], [%rs, %loop]
  %px = getelementptr i16, ptr %x, i64 %i
  %py = getelementptr i16, ptr %y, i64 %i
  %a = load i16, ptr %px, align 2
  %b = load i16, ptr %py, align 2
  %af = sitofp i16 %a to double
  %bf = sitofp i16 %b to double
  %d = fsub double %af, %bf
  %e = fmul double %d, %d
  %odd = trunc i64 %i to i1
  %second = and i1 %odd, %stereo
  %l = select i1 %second, double 0.0, double %e
  %r = select i1 %second, double %e, double 0.0
  %ls = fadd double %left, %l
  %rs = fadd double %right, %r
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %samples
  br i1 %done, label %print, label %loop
print:
  call void @free(ptr %x)
  %len = udiv i64 %samples, %ch
  %sum = fadd double %ls, %rs
  %all = call double @score(double %sum, i64 %samples)
  %one = call double @score(double %ls, i64 %len)
  br i1 %mono, label %single, label %pair
single:
  %m = call i32 (ptr, ...) @printf(ptr @mono, double %all, double %one)
  ret i32 0
pair:
  %two = call double @score(double %rs, i64 %len)
  %s = call i32 (ptr, ...) @printf(ptr @format, double %all, double %one, double %two)
  ret i32 0
err:
  call void @free(ptr %x)
  br label %bad
bad:
  ret i32 1
}
