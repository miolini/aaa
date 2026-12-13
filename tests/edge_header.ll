; AA12 parameter inventory. All private entropy variants retain the
; dense AA12 model. The 118 KAN edges cover 548 f32 coefficients.
@header = internal global [16416 x i8] zeroinitializer, align 16
@stdin = external global ptr
@stdout = external global ptr
declare i64 @fread(ptr,i64,i64,ptr)
declare i64 @fwrite(ptr,i64,i64,ptr)
declare i32 @fflush(ptr)
declare i32 @ferror(ptr)
declare i32 @printf(ptr,...)
declare i32 @strcmp(ptr,ptr)
@inspect = private constant [8 x i8] c"inspect\00"

define internal i1 @valid() {
  %id = load i32, ptr @header
  %magic = icmp eq i32 %id, 842088769
  %rev = load i32, ptr getelementptr(i8,ptr @header,i64 4)
  switch i32 %rev, label %bad [
    i32 12, label %start
    i32 1263538177, label %start
    i32 1263538178, label %start
    i32 1263538181, label %start
    i32 1263538182, label %start
    i32 1263538185, label %start
  ]
start:
  br label %scan
scan:
  %i = phi i64 [0,%start],[%next,%step]
  %p = getelementptr i32, ptr getelementptr(i8,ptr @header,i64 32), i64 %i
  %bits = load i32, ptr %p
  %exp = and i32 %bits, 2139095040
  %finite = icmp ne i32 %exp, 2139095040
  br i1 %finite, label %step, label %bad
step:
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, 4096
  br i1 %end, label %done, label %scan
done:
  %tag = load float, ptr getelementptr(i8,ptr @header,i64 13852)
  %kan = fcmp oeq float %tag, -1234.5
  %ok = and i1 %magic, %kan
  ret i1 %ok
bad:
  ret i1 false
}

; Analysis has six RGB and four PCM curves. RGB synthesis interleaves
; six destinations at each knot. Coupling and PCM store contiguous rows.
define internal i32 @width(i32 %e) {
  %rgb = icmp ult i32 %e, 6
  %a = icmp uge i32 %e, 10
  %b = icmp ult i32 %e, 46
  %rgbout = and i1 %a, %b
  %four = or i1 %rgb, %rgbout
  %n = select i1 %four, i32 4, i32 5
  ret i32 %n
}

define internal i32 @slot(i32 %e, i32 %k) {
  %rgb = icmp ult i32 %e, 6
  %input = icmp ult i32 %e, 10
  %synth = icmp ult i32 %e, 46
  %r = mul i32 %e, 4
  %re = add i32 %r, 3400
  %a = mul i32 %e, 5
  %ae = add i32 %a, 3394
  %an = select i1 %rgb, i32 %re, i32 %ae
  %s = sub i32 %e, 10
  %row = udiv i32 %s, 6
  %col = urem i32 %s, 6
  %base = mul i32 %row, 24
  %x = add i32 %base, 3456
  %y = add i32 %x, %col
  %skip = mul i32 %k, 5
  %interleaved = add i32 %y, %skip
  %rest = add i32 %a, 3370
  %after = select i1 %synth, i32 %interleaved, i32 %rest
  %i = select i1 %input, i32 %an, i32 %after
  %index = add i32 %i, %k
  ret i32 %index
}

define internal i1 @active(i32 %e) {
  %width = call i32 @width(i32 %e)
  br label %loop
loop:
  %k = phi i32 [0,%0],[%next,%step]
  %slot = call i32 @slot(i32 %e,i32 %k)
  %p = getelementptr i32, ptr getelementptr(i8,ptr @header,i64 32), i32 %slot
  %bits = load i32, ptr %p
  %nz = icmp ne i32 %bits, 0
  br i1 %nz, label %yes, label %step
step:
  %next = add i32 %k, 1
  %done = icmp eq i32 %next, %width
  br i1 %done, label %no, label %loop
yes:
  ret i1 true
no:
  ret i1 false
}

@regions = private constant [554 x i8] c"revision\09%d\09model_f32\094096\0Aregion\090\09160\09rgb_s0\0Aregion\09160\09352\09rgb_s1\0Aregion\09352\09704\09rgb_s2\0Aregion\09704\091216\09rgb_decoder\0Aregion\091216\091728\09recurrence\0Aregion\091728\091920\09pcm_s2\0Aregion\091920\092048\09pcm_s0\0Aregion\092048\092496\09pcm_decoder\0Aregion\092496\092688\09coupling\0Aregion\092688\093400\09other\0Aregion\093400\093424\09rgb_analysis\0Aregion\093424\093444\09pcm_analysis\0Aregion\093444\093455\09reserved\0Aregion\093455\093456\09kan_tag\0Aregion\093456\093600\09rgb_synthesis\0Aregion\093600\093720\09pcm_to_rgb\0Aregion\093720\093840\09rgb_to_pcm\0Aregion\093840\093960\09pcm_synthesis\0Aregion\093960\093968\09reserved\0Aregion\093968\094096\09entropy\0A\00"
@row = private constant [21 x i8] c"edge\09%d\09%d\09%d\09%d\09%d\0A\00"

define internal i32 @describe() {
  %v = load i32, ptr getelementptr(i8,ptr @header,i64 4)
  %r = call i32 (ptr,...) @printf(ptr @regions,i32 %v)
  br label %loop
loop:
  %e = phi i32 [0,%0],[%next,%loop]
  %first = call i32 @slot(i32 %e,i32 0)
  %second = call i32 @slot(i32 %e,i32 1)
  %stride = sub i32 %second, %first
  %n = call i32 @width(i32 %e)
  %used = call i1 @active(i32 %e)
  %flag = zext i1 %used to i32
  call i32 (ptr,...) @printf(ptr @row,i32 %e,i32 %first,i32 %n,i32 %stride,i32 %flag)
  %next = add i32 %e, 1
  %done = icmp eq i32 %next, 118
  br i1 %done, label %end, label %loop
end:
  %o = load ptr, ptr @stdout
  %fl = call i32 @fflush(ptr %o)
  %err = call i32 @ferror(ptr %o)
  %status = or i32 %fl, %err
  ret i32 %status
}

define i32 @main(i32 %argc,ptr %argv) {
  %ok = icmp eq i32 %argc, 2
  br i1 %ok, label %mode, label %fail
mode:
  %addr = getelementptr ptr, ptr %argv, i64 1
  %name = load ptr, ptr %addr
  %cmp = call i32 @strcmp(ptr %name,ptr @inspect)
  %inspect = icmp eq i32 %cmp, 0
  %in = load ptr, ptr @stdin
  br i1 %inspect, label %read, label %fail
read:
  %n = call i64 @fread(ptr @header,i64 1,i64 16416,ptr %in)
  %full = icmp eq i64 %n, 16416
  %valid = call i1 @valid()
  %ready = and i1 %full, %valid
  br i1 %ready, label %report, label %fail
report:
  %rc = call i32 @describe()
  ret i32 %rc
fail:
  ret i32 1
}
