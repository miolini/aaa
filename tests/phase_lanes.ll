; One active central knot per output. The trained order L0 L1 R0 R1
; must scatter to L0 R0 L1 R1 for every pair and omit R for mono.
@w = internal global [4096 x float] zeroinitializer
@z = internal global [16 x float] zeroinitializer
declare void @aaa10_audio_dec(ptr,ptr,ptr,ptr,i64,i64)
declare void @aaa10_fit_audio(ptr,ptr,ptr,ptr,i64,i64,i64)
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
define i32 @main() {
entry:
  %stereo = alloca [33 x i16]
  %mono = alloca [17 x i16]
  %target = alloca [32 x i16]
  store float -1234.5, ptr getelementptr (float,ptr @w,i32 3455)
  store float 1.0, ptr getelementptr (float,ptr @w,i32 3842)
  store float -1.0, ptr getelementptr (float,ptr @w,i32 3872)
  store float 3.0, ptr getelementptr (float,ptr @w,i32 3902)
  store float -3.0, ptr getelementptr (float,ptr @w,i32 3932)
  %sg = getelementptr i16,ptr %stereo,i32 32
  %mg = getelementptr i16,ptr %mono,i32 16
  store i16 1234, ptr %sg
  store i16 4321, ptr %mg
  call void @aaa10_audio_dec(ptr @z,ptr @z,ptr @w,ptr %stereo,i64 16,i64 2)
  call void @aaa10_audio_dec(ptr @z,ptr @z,ptr @w,ptr %mono,i64 16,i64 1)
  %s = load i16, ptr %sg
  %m = load i16, ptr %mg
  %a = icmp eq i16 %s, 1234
  %b = icmp eq i16 %m, 4321
  %guards = and i1 %a, %b
  br i1 %guards, label %verify, label %fail
verify:
  %i = phi i32 [0,%entry],[%next,%advance]
  %off = mul i32 %i, 2
  %p = getelementptr i16,ptr %stereo,i32 %off
  %q = getelementptr i16,ptr %p,i32 1
  %r = getelementptr i16,ptr %mono,i32 %i
  %l = load i16,ptr %p
  %right = load i16,ptr %q
  %left = load i16,ptr %r
  %odd = trunc i32 %i to i1
  %wantL = select i1 %odd, i16 -16383, i16 16383
  %wantR = select i1 %odd, i16 -24575, i16 24575
  %first = icmp eq i16 %wantL, %l
  %second = icmp eq i16 %wantR, %right
  %third = icmp eq i16 %left, %wantL
  %pair = and i1 %first, %second
  %ok = and i1 %pair, %third
  br i1 %ok, label %advance, label %fail
advance:
  %next = add i32 %i, 1
  %again = icmp ult i32 %next, 16
  br i1 %again, label %verify, label %setup
setup:
  ; A single supervised stereo sample must change exactly one bias row.
  call void @llvm.memset.p0.i64(ptr %target,i8 0,i64 64,i1 false)
  br label %train
train:
  %j = phi i32 [0,%setup],[%inc,%pass]
  call void @llvm.memset.p0.i64(ptr @w,i8 0,i64 16384,i1 false)
  store float -1234.5, ptr getelementptr (float,ptr @w,i32 3455)
  %spot = getelementptr i16,ptr %target,i32 %j
  store i16 16000, ptr %spot
  call void @aaa10_fit_audio(ptr @z,ptr @z,ptr @w,ptr %target,i64 16,i64 2,i64 16)
  store i16 0,ptr %spot
  %low = and i32 %j, 1
  %ch = shl i32 %low, 1
  %high = lshr i32 %j, 1
  %phase = and i32 %high, 1
  %lane = add i32 %ch, %phase
  br label %check
check:
  %k = phi i32 [0,%train],[%kn,%step]
  %idx = add i32 %k, 2224
  %ptr = getelementptr float,ptr @w,i32 %idx
  %grad = load float, ptr %ptr
  %active = fcmp ogt float %grad, 0.0
  %zero = fcmp oeq float %grad, 0.0
  %hit = icmp eq i32 %k, %lane
  %valid = select i1 %hit, i1 %active, i1 %zero
  br i1 %valid, label %step, label %fail
step:
  %kn = add i32 %k, 1
  %repeat = icmp ult i32 %kn, 4
  br i1 %repeat, label %check, label %pass
pass:
  %inc = add i32 %j, 1
  %more = icmp ult i32 %inc, 32
  br i1 %more, label %train, label %done
done:
  ret i32 0
fail:
  ret i32 1
}
