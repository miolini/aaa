@testx = private constant [8 x i8] c"\00\08\00\FC\00\10\00\F8"
@testy = private constant [8 x i8] c"\00\10\00\02\00\00\00\FC"
define internal i1 @check_wave_gradient(i64 %k) {
  %p = getelementptr double,ptr @theta,i64 %k
  %original = load double,ptr %p
  %a = fadd double %original,0x3EB0000000000000
  %b = fsub double %original,0x3EB0000000000000
  store double %a,ptr %p
  %high = call double @wave_frame(i64 0,i1 false)
  store double %b,ptr %p
  %low = call double @wave_frame(i64 0,i1 false)
  store double %original,ptr %p
  %diff = fsub double %high,%low
  %fd = fmul double %diff,524288.0
  %analytic = call double @value(ptr @adj,i64 %k)
  %gap = fsub double %fd,%analytic
  %error = call double @llvm.fabs.f64(double %gap)
  %close = fcmp olt double %error,1.0e-9
  %used = fcmp one double %analytic,0.0
  %ok = and i1 %close,%used
  ret i1 %ok
}

define i32 @main() {
entry:
  store i1 true,ptr @quant_live
  store i64 57,ptr @waveMode
  store i64 2,ptr @channels
  store i64 4,ptr getelementptr (i64,ptr @begins,i64 1)
  call void @llvm.memcpy.p0.p0.i64(ptr @decodedWave,ptr @testx,i64 8,i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @referenceWave,ptr @testy,i64 8,i1 false)
  call void @seed_wave(i64 57)
  call void @unpack(i8 13,ptr @latent,double 0.25)
  %ref = call double @wave_frame(i64 0,i1 false)
  call void @cache_wave(i64 0)
  br label %loop
loop:
  %k = phi i8 [0,%entry],[%next,%advance]
  call void @unpack(i8 %k,ptr @latent,double 0.25)
  %score = call double @wave_price(ptr @latent)
  %real = call double @wave_frame(i64 0,i1 false)
  %delta = fsub double %real,%ref
  %exact = fcmp oeq double %delta,%score
  br i1 %exact,label %advance,label %fail
advance:
  %next = add i8 %k,1
  %end = icmp eq i8 %next,27
  br i1 %end,label %verify,label %loop
verify:
  %loss = call double @wave_frame(i64 0,i1 true)
  %a = call i1 @check_wave_gradient(i64 301)
  %b = call i1 @check_wave_gradient(i64 310)
  %c = call i1 @check_wave_gradient(i64 356)
  %d = call i1 @check_wave_gradient(i64 365)
  %u = and i1 %a,%b
  %v = and i1 %c,%d
  %base = and i1 %u,%v
  store i64 58,ptr @waveMode
  %inter = call double @wave_frame(i64 0,i1 true)
  %xgrad = call i1 @check_wave_gradient(i64 374)
  %ygrad = call i1 @check_wave_gradient(i64 383)
  %crosscheckok = and i1 %xgrad,%ygrad
  %crosscheck = and i1 %base,%crosscheckok
  %source0 = call double @pcm_value(ptr @decodedWave,i64 0)
  %source3 = call double @pcm_value(ptr @decodedWave,i64 3)
  call void @swap_wave(ptr @decodedWave,i64 4)
  %swapped1 = call double @pcm_value(ptr @decodedWave,i64 1)
  %swapped2 = call double @pcm_value(ptr @decodedWave,i64 2)
  %swapA = fcmp oeq double %source0,%swapped1
  %swapB = fcmp oeq double %source3,%swapped2
  %swapok = and i1 %swapA,%swapB
  call void @swap_wave(ptr @decodedWave,i64 4)
  %swap = and i1 %crosscheck,%swapok
  store i64 60,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss60 = call double @wave_frame(i64 0,i1 true)
  %dx60 = call i1 @check_wave_gradient(i64 301)
  %dy60 = call i1 @check_wave_gradient(i64 365)
  %objective60ok = and i1 %dx60,%dy60
  %objective60 = and i1 %swap,%objective60ok
  store i64 61,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss61 = call double @wave_frame(i64 0,i1 true)
  %dx61 = call i1 @check_wave_gradient(i64 301)
  %dy61 = call i1 @check_wave_gradient(i64 365)
  %objective61ok = and i1 %dx61,%dy61
  %objective61 = and i1 %objective60,%objective61ok
  store i64 62,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss62 = call double @wave_frame(i64 0,i1 true)
  %dx62 = call i1 @check_wave_gradient(i64 301)
  %dy62 = call i1 @check_wave_gradient(i64 365)
  %objective62ok = and i1 %dx62,%dy62
  %objective62 = and i1 %objective61,%objective62ok
  store i64 63,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss63 = call double @wave_frame(i64 0,i1 true)
  %dx63 = call i1 @check_wave_gradient(i64 301)
  %dy63 = call i1 @check_wave_gradient(i64 365)
  %objective63ok = and i1 %dx63,%dy63
  %objective63 = and i1 %objective62,%objective63ok
  store i64 64,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss64 = call double @wave_frame(i64 0,i1 true)
  %dx64 = call i1 @check_wave_gradient(i64 301)
  %dy64 = call i1 @check_wave_gradient(i64 365)
  %objective64ok = and i1 %dx64,%dy64
  %objective64 = and i1 %objective63,%objective64ok
  store i64 65,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss65 = call double @wave_frame(i64 0,i1 true)
  %dx65 = call i1 @check_wave_gradient(i64 301)
  %dy65 = call i1 @check_wave_gradient(i64 365)
  %objective65ok = and i1 %dx65,%dy65
  %objective65 = and i1 %objective64,%objective65ok
  store i64 66,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss66 = call double @wave_frame(i64 0,i1 true)
  %dx66 = call i1 @check_wave_gradient(i64 301)
  %dy66 = call i1 @check_wave_gradient(i64 365)
  %objective66ok = and i1 %dx66,%dy66
  %objective66 = and i1 %objective65,%objective66ok
  store i64 67,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss67 = call double @wave_frame(i64 0,i1 true)
  %dx67 = call i1 @check_wave_gradient(i64 301)
  %dy67 = call i1 @check_wave_gradient(i64 365)
  %objective67ok = and i1 %dx67,%dy67
  %objective67 = and i1 %objective66,%objective67ok
  store i64 68,ptr @waveMode
  call void @llvm.memset.p0.i64(ptr @adj,i8 0,i64 4096,i1 false)
  %loss68 = call double @wave_frame(i64 0,i1 true)
  %dx68 = call i1 @check_wave_gradient(i64 301)
  %dy68 = call i1 @check_wave_gradient(i64 365)
  %objective68ok = and i1 %dx68,%dy68
  %objective68 = and i1 %objective67,%objective68ok
  %terms = alloca [15 x double]
  call void @llvm.memset.p0.i64(ptr %terms,i8 0,i64 120,i1 false)
  store double 0.5,ptr %terms
  %term2 = getelementptr double,ptr %terms,i64 2
  store double 0.25,ptr %term2
  %term4 = getelementptr double,ptr %terms,i64 4
  store double 0.375,ptr %term4
  %term7 = getelementptr double,ptr %terms,i64 7
  store double 0.125,ptr %term7
  %term11 = getelementptr double,ptr %terms,i64 11
  store double 0.1875,ptr %term11
  %term13 = getelementptr double,ptr %terms,i64 13
  store double 0.0625,ptr %term13
  %tonePartial = alloca [4 x double]
  %toneOut = alloca [4 x double]
  %dt = alloca double
  store double 0.0,ptr %dt
  call void @llvm.memset.p0.i64(ptr %tonePartial,i8 0,i64 32,i1 false)
  call void @llvm.memset.p0.i64(ptr %toneOut,i8 0,i64 32,i1 false)
  %change = call double @tone_plane(ptr %terms,ptr %toneOut,ptr %tonePartial,double 0.5,ptr %dt,double 1.0,i1 true)
  %slopeT = load double,ptr %dt
  %slopeB = load double,ptr %tonePartial
  %slopeG = call double @value(ptr %tonePartial,i64 3)
  %goodT = fcmp oeq double %slopeT,-0.03125
  %goodB = fcmp oeq double %slopeB,0.125
  %goodG = fcmp oeq double %slopeG,0.0
  %direct = fcmp oeq double %change,-0.0234375
  %correctDer = and i1 %goodT,%goodB
  %agree = and i1 %direct,%goodG
  %toneok = and i1 %agree,%correctDer
  %tone = and i1 %objective68,%toneok
  store i64 70,ptr @waveMode
  store double 1.0,ptr getelementptr (double,ptr @theta,i64 400)
  %planeRow = alloca [58 x double]
  %planeY = alloca [7 x double]
  %planeD = alloca [7 x double]
  call void @llvm.memset.p0.i64(ptr %planeRow,i8 0,i64 464,i1 false)
  call void @llvm.memset.p0.i64(ptr %planeY,i8 0,i64 56,i1 false)
  call void @llvm.memset.p0.i64(ptr %planeD,i8 0,i64 56,i1 false)
  call void @unpack(i8 13,ptr @latent,double 0.25)
  %pl0 = getelementptr double,ptr %planeRow,i64 7
  call void @llvm.memcpy.p0.p0.i64(ptr %pl0,ptr %terms,i64 120,i1 false)
  store double 1.0,ptr getelementptr (double,ptr @noise,i64 0)
  %pl1 = getelementptr double,ptr %planeRow,i64 25
  call void @llvm.memcpy.p0.p0.i64(ptr %pl1,ptr %terms,i64 120,i1 false)
  store double 1.0,ptr getelementptr (double,ptr @noise,i64 1)
  %pl2 = getelementptr double,ptr %planeRow,i64 43
  call void @llvm.memcpy.p0.p0.i64(ptr %pl2,ptr %terms,i64 120,i1 false)
  store double 1.0,ptr getelementptr (double,ptr @noise,i64 2)
  %testPlane = call double @tone_response(ptr %planeRow,ptr @latent,ptr %planeY,ptr @residual,ptr %planeD,i1 true)
  %red = call double @value(ptr %planeD,i64 2)
  %blue = call double @value(ptr %planeD,i64 1)
  %redSilent = fcmp oeq double %red,0.0
  %blueOnly = fcmp oeq double %blue,0.25
  %planesok = and i1 %redSilent,%blueOnly
  %planes = and i1 %tone,%planesok
  store i64 71,ptr @waveMode
  store double 0.0,ptr %dt
  %lightCost = call double @tone_plane(ptr %terms,ptr %toneOut,ptr %tonePartial,double 0.5,ptr %dt,double 1.0,i1 true)
  %lightGrad = load double,ptr %dt
  %lightA = fcmp oeq double %lightCost,-0.03125
  %lightB = fcmp oeq double %lightGrad,0.0
  %lightok = and i1 %lightA,%lightB
  %light = and i1 %planes,%lightok
  store i64 72,ptr @waveMode
  call void @unpack(i8 22,ptr @latent,double 1.0)
  call void @compete(i64 0,ptr @latent,ptr null,i1 false)
  %larger = load double,ptr @latent
  call void @llvm.memset.p0.i64(ptr @residual,i8 0,i64 24,i1 false)
  store double 1.0,ptr @residual
  call void @compete(i64 0,ptr @latent,ptr @residual,i1 true)
  %backComp = load double,ptr @residual
  %winner = fcmp oeq double %larger,6.0
  %correctComp = fcmp oeq double %backComp,3.0
  %compok = and i1 %winner,%correctComp
  %comp = and i1 %light,%compok
  store i64 73,ptr @waveMode
  call void @unpack(i8 26,ptr @latent,double 1.0)
  call void @compete(i64 0,ptr @latent,ptr null,i1 false)
  %tail = load double,ptr @latent
  store double 1.0,ptr @residual
  call void @compete(i64 0,ptr @latent,ptr @residual,i1 true)
  %dxNorm = load double,ptr @residual
  %dyNorm = call double @value(ptr @residual,i64 1)
  %clipped = fcmp oeq double %tail,4.5
  %diag = fcmp oeq double %dxNorm,0.375
  %otherNorm = fcmp oeq double %dyNorm,-0.125
  %sumNorm = and i1 %diag,%otherNorm
  %normok = and i1 %sumNorm,%clipped
  %norm = and i1 %comp,%normok
  call void @unpack(i8 26,ptr @latent,double 0.25)
  %ratio = call double @start_gain(i64 1)
  call void @unpack(i8 13,ptr @latent,double 0.25)
  %flat = call double @start_gain(i64 1)
  %scaledOK = fcmp oeq double %ratio,0.625
  %flatOK = fcmp oeq double %flat,1.0
  %startupok = and i1 %scaledOK,%flatOK
  %startup = and i1 %norm,%startupok
  call void @llvm.memset.p0.i64(ptr @theta,i8 0,i64 216,i1 false)
  call void @unpack(i8 21,ptr @latent,double 0.25)
  call void @neutral_origin(i64 1)
  %leftBias = call double @value(ptr @theta,i64 0)
  %rightBias = call double @value(ptr @theta,i64 26)
  %leftOK = fcmp oeq double %leftBias,-0.0625
  %rightOK = fcmp oeq double %rightBias,0.0625
  %originShiftok = and i1 %leftOK,%rightOK
  %originShift = and i1 %startup,%originShiftok
  store i64 71,ptr @waveMode
  call void @seed()
  %normalW = load double,ptr @theta
  %normalY = call double @value(ptr @theta,i64 108)
  store i64 76,ptr @waveMode
  call void @seed()
  %newW = load double,ptr @theta
  %newY = call double @value(ptr @theta,i64 108)
  %expectedW = fmul double %normalW,4.0
  %foldOK = fcmp oeq double %newW,%expectedW
  %outOK = fcmp oeq double %newY,%normalY
  %foldedok = and i1 %foldOK,%outOK
  %folded = and i1 %originShift,%foldedok
  %status = select i1 %folded,i32 0,i32 1
  ret i32 %status
fail:
  ret i32 1
}
