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
  %brief = icmp eq i32 %argc, 5
  %details_only = icmp eq i32 %argc, 7
  %trace = icmp eq i32 %argc, 8
  %verbose = or i1 %details_only, %trace
  %normal = or i1 %brief, %verbose
  %paired = icmp eq i32 %argc, 6
  %standard = or i1 %normal, %paired
  %sides = icmp eq i32 %argc, 4
  %args = or i1 %standard, %sides
  br i1 %args, label %parse, label %bad
parse:
  %a1 = getelementptr ptr, ptr %argv, i64 1
  %a2 = getelementptr ptr, ptr %argv, i64 2
  %a3 = getelementptr ptr, ptr %argv, i64 3
  %a4 = getelementptr ptr, ptr %argv, i64 4
  %ref = load ptr, ptr %a1
  %out = load ptr, ptr %a2
  %size = load ptr, ptr %a3
  %n = call i64 @atoll(ptr %size)
  br i1 %sides, label %size_check, label %layout_arg
layout_arg:
  %channels = load ptr, ptr %a4
  %declared = call i64 @atoll(ptr %channels)
  br label %size_check
size_check:
  %ch = phi i64 [2, %parse], [%declared, %layout_arg]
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
  %buffers = select i1 %paired, i64 3, i64 2
  %total = mul i64 %n, %buffers
  %x = call ptr @malloc(i64 %total)
  %ok = icmp ne ptr %x, null
  br i1 %ok, label %read, label %bad
read:
  %y = getelementptr i8, ptr %x, i64 %n
  %rx = call i1 @load_pcm(ptr %ref, ptr %x, i64 %n)
  %ry = call i1 @load_pcm(ptr %out, ptr %y, i64 %n)
  %both = and i1 %rx, %ry
  %samples = lshr i64 %n, 1
  br i1 %both, label %select_mode, label %err
select_mode:
  br i1 %sides, label %power, label %standard_mode
power:
  %rc = call i32 @side_energy(ptr %x, ptr %y, i64 %samples)
  call void @free(ptr %x)
  ret i32 %rc
standard_mode:
  br i1 %paired, label %read_trial, label %mode
read_trial:
  %other = getelementptr ptr, ptr %argv, i64 5
  %trial = load ptr, ptr %other
  %z = getelementptr i8, ptr %y, i64 %n
  %rz = call i1 @load_pcm(ptr %trial, ptr %z, i64 %n)
  br i1 %rz, label %compare, label %err
compare:
  call void @compare_pcm(ptr %x, ptr %y, ptr %z, i64 %samples, i64 %ch)
  call void @free(ptr %x)
  ret i32 0
mode:
  br i1 %verbose, label %details, label %loop
details:
  %a5 = getelementptr ptr, ptr %argv, i64 5
  %a6 = getelementptr ptr, ptr %argv, i64 6
  %fr = load ptr, ptr %a5
  %hz = load ptr, ptr %a6
  %frames = call i64 @atoll(ptr %fr)
  %sr = call i64 @atoll(ptr %hz)
  %s1 = icmp eq i64 %sr, 44100
  %s2 = icmp eq i64 %sr, 48000
  %supported = or i1 %s1, %s2
  %bound = sub i64 %frames, 1
  %validFrames = icmp ult i64 %bound, 2147483647
  %cap = mul i64 %frames, 4096
  %length = udiv i64 %samples, %ch
  %fits = icmp ule i64 %length, %cap
  %layout = and i1 %supported, %validFrames
  %ready = and i1 %layout, %fits
  br i1 %ready, label %measure, label %err
measure:
  br i1 %trace, label %option, label %compute
option:
  %a7 = getelementptr ptr, ptr %argv, i64 7
  %name = load ptr, ptr %a7
  %cmp = call i32 @strcmp(ptr %name, ptr @trace_opt)
  %match = icmp eq i32 %cmp, 0
  br i1 %match, label %compute, label %err
compute:
  call void @detail(ptr %x, ptr %y, i64 %samples, i64 %ch, i64 %frames, i64 %sr, i1 %trace)
  call void @free(ptr %x)
  ret i32 0
loop:
  %i = phi i64 [0, %mode], [%next, %loop]
  %left = phi double [0.0, %mode], [%ls, %loop]
  %right = phi double [0.0, %mode], [%rs, %loop]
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

; Detailed waveform diagnostics. Report undefined ratios explicitly.
declare double @llvm.sqrt.f64(double)
declare double @llvm.fabs.f64(double)
declare double @llvm.maxnum.f64(double, double)
declare i64 @llvm.smax.i64(i64, i64)
@value = private constant [6 x i8] c"\09%.8g\00"
@na = private constant [4 x i8] c"\09NA\00"
@line = private constant [2 x i8] c"\0A\00"

define private void @field(double %x) {
  %valid = fcmp ord double %x, %x
  br i1 %valid, label %number, label %missing
number:
  %n = call i32 (ptr, ...) @printf(ptr @value, double %x)
  ret void
missing:
  %m = call i32 (ptr, ...) @printf(ptr @na)
  ret void
}

; Pearson correlation of two sequences with arbitrary interleaved stride.
; If residual is true, the second observation is reconstruction minus input.
define private double @correlation(ptr %x, ptr %y, i64 %n, i64 %step, i1 %residual) {
entry:
  br label %loop
loop:
  %i = phi i64 [0, %entry], [%next, %loop]
  %sx = phi double [0.0, %entry], [%tx, %loop]
  %sy = phi double [0.0, %entry], [%ty, %loop]
  %xx = phi double [0.0, %entry], [%ux, %loop]
  %yy = phi double [0.0, %entry], [%uy, %loop]
  %xy = phi double [0.0, %entry], [%u, %loop]
  %px = getelementptr i16, ptr %x, i64 %i
  %py = getelementptr i16, ptr %y, i64 %i
  %a = load i16, ptr %px, align 2
  %b = load i16, ptr %py, align 2
  %r = sitofp i16 %a to double
  %t = sitofp i16 %b to double
  %delta = fsub double %t, %r
  %s = select i1 %residual, double %delta, double %t
  %tx = fadd double %sx, %r
  %ty = fadd double %sy, %s
  %rx = fmul double %r, %r
  %ry = fmul double %s, %s
  %rs = fmul double %r, %s
  %ux = fadd double %xx, %rx
  %uy = fadd double %yy, %ry
  %u = fadd double %xy, %rs
  %next = add i64 %i, %step
  %done = icmp eq i64 %next, %n
  br i1 %done, label %end, label %loop
end:
  %count = udiv i64 %n, %step
  %nf = uitofp i64 %count to double
  %mx = fdiv double %tx, %nf
  %my = fdiv double %ty, %nf
  %cx = fmul double %mx, %tx
  %cy = fmul double %my, %ty
  %c = fmul double %mx, %ty
  %vx = fsub double %ux, %cx
  %vy = fsub double %uy, %cy
  %cov = fsub double %u, %c
  %product = fmul double %vx, %vy
  %den = call double @llvm.sqrt.f64(double %product)
  %corr = fdiv double %cov, %den
  %positive = fcmp ogt double %den, 0.0
  %result = select i1 %positive, double %corr, double 0x7FF8000000000000
  ret double %result
}

declare i32 @strcmp(ptr, ptr)
@trace_opt = private constant [6 x i8] c"peaks\00"
@peak_row = private constant [41 x i8] c"%llu\09%llu\09%llu\09%llu\09%llu\09%.0f\09%.0f\09%.0f\0A\00"
define private void @detail(ptr %x, ptr %y, i64 %n, i64 %ch, i64 %frames, i64 %sr, i1 %trace) {
entry:
  %nominal = udiv i64 %sr, 30
  %count = udiv i64 %n, %ch
  %cap = mul i64 %frames, 4096
  %slack = sub i64 %cap, %count
  br label %frame
frame:
  %j = phi i64 [0, %entry], [%jn, %advance]
  %start = phi i64 [0, %entry], [%end, %advance]
  %worst = phi double [0.0, %entry], [%max, %advance]
  %bias = phi double [0.0, %entry], [%sum, %advance]
  %ref = phi double [0.0, %entry], [%sxx, %advance]
  %out = phi double [0.0, %entry], [%syy, %advance]
  %full = phi i64 [0, %entry], [%hits, %advance]
  %silent = phi i64 [0, %entry], [%silentN, %advance]
  %floor = phi double [0.0, %entry], [%quiet, %advance]
  %jump = phi double [0.0, %entry], [%peakJump, %advance]
  %xpeak = phi double [-1.0, %entry], [%maxX, %advance]
  %ypeak = phi double [-1.0, %entry], [%maxY, %advance]
  %xt = phi i64 [0, %entry], [%tx, %advance]
  %yt = phi i64 [0, %entry], [%ty, %advance]
  ; Match the full native buffer boundary in aaa_read_audio.
  %jn = add i64 %j, 1
  %regular = mul i64 %jn, %nominal
  %limit = mul i64 %jn, 4096
  %need = sub i64 %limit, %slack
  %boundary = call i64 @llvm.smax.i64(i64 %regular, i64 %need)
  %raw = mul i64 %boundary, %ch
  %inside = icmp ult i64 %raw, %n
  %end = select i1 %inside, i64 %raw, i64 %n
  %firstEnd = add i64 %start, %ch
  %later = icmp ne i64 %start, 0
  br label %sample
sample:
  %i = phi i64 [%start, %frame], [%next, %sample]
  %err = phi double [%worst, %frame], [%max, %sample]
  %local = phi double [-1.0, %frame], [%top, %sample]
  %where = phi i64 [%start, %frame], [%pos, %sample]
  %signed = phi double [0.0, %frame], [%delta, %sample]
  %total = phi double [%bias, %frame], [%sum, %sample]
  %xx = phi double [0.0, %frame], [%ex, %sample]
  %yy = phi double [0.0, %frame], [%ey, %sample]
  %rails = phi i64 [%full, %frame], [%hits, %sample]
  %gap = phi double [%jump, %frame], [%peakJump, %sample]
  %xp = phi double [%xpeak, %frame], [%maxX, %sample]
  %yp = phi double [%ypeak, %frame], [%maxY, %sample]
  %xi = phi i64 [%xt, %frame], [%tx, %sample]
  %yi = phi i64 [%yt, %frame], [%ty, %sample]
  %px = getelementptr i16, ptr %x, i64 %i
  %py = getelementptr i16, ptr %y, i64 %i
  %a = load i16, ptr %px, align 2
  %b = load i16, ptr %py, align 2
  %r = sitofp i16 %a to double
  %s = sitofp i16 %b to double
  %d = fsub double %s, %r
  %abs = call double @llvm.fabs.f64(double %d)
  %max = call double @llvm.maxnum.f64(double %err, double %abs)
  %higher = fcmp ogt double %abs, %local
  %top = select i1 %higher, double %abs, double %local
  %pos = select i1 %higher, i64 %i, i64 %where
  %delta = select i1 %higher, double %d, double %signed
  %sum = fadd double %total, %d
  %rx = fmul double %r, %r
  %ry = fmul double %s, %s
  %ex = fadd double %xx, %rx
  %ey = fadd double %yy, %ry
  %lo = icmp eq i16 %b, -32768
  %hi = icmp eq i16 %b, 32767
  %rail = or i1 %lo, %hi
  %inc = zext i1 %rail to i64
  %hits = add i64 %rails, %inc
  %ax = call double @llvm.fabs.f64(double %r)
  %ay = call double @llvm.fabs.f64(double %s)
  %gx = fcmp ogt double %ax, %xp
  %gy = fcmp ogt double %ay, %yp
  %maxX = select i1 %gx, double %ax, double %xp
  %maxY = select i1 %gy, double %ay, double %yp
  %tx = select i1 %gx, i64 %i, i64 %xi
  %ty = select i1 %gy, i64 %i, i64 %yi
  %first = icmp ult i64 %i, %firstEnd
  %atBoundary = and i1 %first, %later
  %before = sub i64 %i, %ch
  %safe = select i1 %atBoundary, i64 %before, i64 %i
  %pp = getelementptr i16, ptr %y, i64 %safe
  %last = load i16, ptr %pp, align 2
  %lf = sitofp i16 %last to double
  %step = fsub double %s, %lf
  %ad = call double @llvm.fabs.f64(double %step)
  %peakJump = call double @llvm.maxnum.f64(double %gap, double %ad)
  %next = add i64 %i, 1
  %finish = icmp eq i64 %next, %end
  br i1 %finish, label %close, label %sample
close:
  %sxx = fadd double %ref, %ex
  %syy = fadd double %out, %ey
  %zero = fcmp oeq double %ex, 0.0
  %len = sub i64 %end, %start
  %ns = select i1 %zero, i64 %len, i64 0
  %sq = select i1 %zero, double %ey, double 0.0
  %silentN = add i64 %silent, %ns
  %quiet = fadd double %floor, %sq
  %done = icmp eq i64 %end, %n
  br i1 %trace, label %emit, label %advance
emit:
  %lo_sample = udiv i64 %start, %ch
  %span = udiv i64 %len, %ch
  %at = udiv i64 %pos, %ch
  %channel = urem i64 %pos, %ch
  call i32 (ptr, ...) @printf(ptr @peak_row, i64 %j, i64 %lo_sample, i64 %span, i64 %at, i64 %channel, double %delta, double %top, double %max)
  br label %advance
advance:
  br i1 %done, label %final, label %frame
final:
  br i1 %trace, label %traced, label %report
traced:
  ret void
report:
  %nf = uitofp i64 %n to double
  %mean = fdiv double %sum, %nf
  %ratio = fdiv double %syy, %sxx
  %log = call double @llvm.log10.f64(double %ratio)
  %db = fmul double %log, 10.0
  %sf = uitofp i64 %silentN to double
  %mse = fdiv double %quiet, %sf
  %noise = call double @llvm.sqrt.f64(double %mse)
  %clips = uitofp i64 %hits to double
  %timeX = udiv i64 %tx, %ch
  %timeY = udiv i64 %ty, %ch
  %delay = sub i64 %timeY, %timeX
  %samples = sitofp i64 %delay to double
  %corr = call double @correlation(ptr %x, ptr %y, i64 %n, i64 1, i1 true)
  call void @field(double %max)
  call void @field(double %mean)
  call void @field(double %noise)
  call void @field(double %db)
  call void @field(double %clips)
  call void @field(double %peakJump)
  call void @field(double %samples)
  call void @field(double %corr)
  %stereo = icmp eq i64 %ch, 2
  br i1 %stereo, label %pair, label %single
pair:
  %xr = getelementptr i16, ptr %x, i64 1
  %yr = getelementptr i16, ptr %y, i64 1
  %refCorr = call double @correlation(ptr %x, ptr %xr, i64 %n, i64 2, i1 false)
  %outCorr = call double @correlation(ptr %y, ptr %yr, i64 %n, i64 2, i1 false)
  call void @field(double %refCorr)
  call void @field(double %outCorr)
  br label %newline
single:
  call void @field(double 0x7FF8000000000000)
  call void @field(double 0x7FF8000000000000)
  br label %newline
newline:
  %nl = call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

; Per channel, pair absolute sample errors on the native clock. Widen
; before subtraction so opposite signed endpoints contribute 65535.
@paired_row = private constant [41 x i8] c"%lld\09%lld\09%.6f\09%.6f\09%.6f\09%lld\09%lld\09%lld\0A\00"
declare i64 @llvm.abs.i64(i64, i1 immarg)
define private void @compare_pcm(ptr %x, ptr %y, ptr %z, i64 %samples, i64 %channels) {
entry:
  %count = udiv i64 %samples, %channels
  %den = uitofp i64 %count to double
  br label %channel
channel:
  %c = phi i64 [0, %entry], [%cn, %emit]
  br label %point
point:
  %i = phi i64 [%c, %channel], [%next, %point]
  %sa = phi i64 [0, %channel], [%an, %point]
  %sb = phi i64 [0, %channel], [%bn, %point]
  %up = phi i64 [0, %channel], [%un, %point]
  %down = phi i64 [0, %channel], [%dn, %point]
  %peak = phi i64 [-65536, %channel], [%pn, %point]
  %px = getelementptr i16, ptr %x, i64 %i
  %py = getelementptr i16, ptr %y, i64 %i
  %pz = getelementptr i16, ptr %z, i64 %i
  %sx = load i16, ptr %px, align 2
  %sy = load i16, ptr %py, align 2
  %sz = load i16, ptr %pz, align 2
  %ref = sext i16 %sx to i64
  %base = sext i16 %sy to i64
  %trial = sext i16 %sz to i64
  %e1 = sub i64 %base, %ref
  %e2 = sub i64 %trial, %ref
  %a = call i64 @llvm.abs.i64(i64 %e1, i1 false)
  %b = call i64 @llvm.abs.i64(i64 %e2, i1 false)
  %an = add i64 %sa, %a
  %bn = add i64 %sb, %b
  %d = sub i64 %b, %a
  %larger = icmp sgt i64 %d, 0
  %smaller = icmp slt i64 %d, 0
  %more = zext i1 %larger to i64
  %less = zext i1 %smaller to i64
  %un = add i64 %up, %more
  %dn = add i64 %down, %less
  %high = icmp sgt i64 %d, %peak
  %pn = select i1 %high, i64 %d, i64 %peak
  %next = add i64 %i, %channels
  %again = icmp ult i64 %next, %samples
  br i1 %again, label %point, label %emit
emit:
  %af = uitofp i64 %an to double
  %bf = uitofp i64 %bn to double
  %ma = fdiv double %af, %den
  %mb = fdiv double %bf, %den
  %delta = fsub double %mb, %ma
  call i32 (ptr, ...) @printf(ptr @paired_row, i64 %c, i64 %count, double %ma, double %mb, double %delta, i64 %dn, i64 %un, i64 %pn)
  %cn = add i64 %c, 1
  %continue = icmp ult i64 %cn, %channels
  br i1 %continue, label %channel, label %exit
exit:
  ret void
}

@sides = private constant [36 x i8] c"%llu\09%llu\09%llu\09%lld\09%llu\09%llu\09%llu\0A\00"

; Exact L minus R power and cross product. At most 2^29 stereo
; pairs with magnitude at most 65535 keep each sum below 2^61.
define private i32 @side_energy(ptr %x, ptr %y, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [0, %entry], [%next, %loop]
  %xx = phi i64 [0, %entry], [%rx, %loop]
  %yy = phi i64 [0, %entry], [%ry, %loop]
  %xy = phi i64 [0, %entry], [%cross, %loop]
  %active = phi i64 [0, %entry], [%used, %loop]
  %lost = phi i64 [0, %entry], [%gone, %loop]
  %false = phi i64 [0, %entry], [%added, %loop]
  %j = add i64 %i, 1
  %a = getelementptr i16, ptr %x, i64 %i
  %b = getelementptr i16, ptr %x, i64 %j
  %c = getelementptr i16, ptr %y, i64 %i
  %d = getelementptr i16, ptr %y, i64 %j
  %l = load i16, ptr %a
  %r = load i16, ptr %b
  %u = load i16, ptr %c
  %v = load i16, ptr %d
  %lf = sext i16 %l to i64
  %rf = sext i16 %r to i64
  %uf = sext i16 %u to i64
  %vf = sext i16 %v to i64
  %s = sub i64 %lf, %rf
  %t = sub i64 %uf, %vf
  %ss = mul i64 %s, %s
  %tt = mul i64 %t, %t
  %st = mul i64 %s, %t
  %rx = add i64 %xx, %ss
  %ry = add i64 %yy, %tt
  %cross = add i64 %xy, %st
  %src = icmp ne i64 %s, 0
  %out = icmp ne i64 %t, 0
  %change = xor i1 %src, %out
  %drop = and i1 %change, %src
  %extra = and i1 %change, %out
  %inc = zext i1 %src to i64
  %dec = zext i1 %drop to i64
  %new = zext i1 %extra to i64
  %used = add i64 %active, %inc
  %gone = add i64 %lost, %dec
  %added = add i64 %false, %new
  %next = add i64 %i, 2
  %done = icmp eq i64 %next, %n
  br i1 %done, label %report, label %loop
report:
  %pairs = lshr i64 %n, 1
  %rc = call i32 (ptr, ...) @printf(ptr @sides, i64 %pairs, i64 %rx, i64 %ry, i64 %cross, i64 %used, i64 %gone, i64 %added)
  %failed = icmp slt i32 %rc, 0
  %status = zext i1 %failed to i32
  ret i32 %status
}
