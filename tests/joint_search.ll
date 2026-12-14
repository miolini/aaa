; Frozen response search at the encoder. Only the selected word crosses
; the discrete bottleneck. The decoder receives no source measurements.
define internal double @word_error(i8 %word,ptr %target,i64 %n,double %step) {
entry:
  %z = alloca [3 x double]
  %y = alloca [7 x double]
  call void @llvm.memset.p0.i64(ptr %y,i8 0,i64 56,i1 false)
  call void @unpack(i8 %word,ptr %z,double %step)
  call void @lift(ptr %z,ptr null,i1 true,i1 false)
  call void @layer(i64 108,i64 7,i64 3,i64 %n,ptr %z,ptr %y,ptr null,ptr null,i1 false)
  call void @bounded_offsets(ptr %y,ptr null,i64 %n,i1 false)
  %d = alloca [7 x double]
  call void @llvm.memset.p0.i64(ptr %d,i8 0,i64 56,i1 false)
  %rgb = call double @objective(i64 12,ptr %target,ptr %y,ptr %d,i64 0,i64 0)
  %x = call double @value(ptr %target,i64 2)
  %truth = call double @value(ptr %target,i64 3)
  %offset = call double @value(ptr %y,i64 6)
  %corrected = fadd double %x,%offset
  %diff = fsub double %corrected,%truth
  %audio = call double @half_square(double %diff)
  %both = fadd double %rgb,%audio
  %correction = call double @tone_response(ptr %target,ptr %z,ptr %y,ptr null,ptr null,i1 false)
  %sum = fadd double %both,%correction
  %extra = call double @wave_price(ptr %z)
  %total = fadd double %sum,%extra
  ret double %total
}

; Holding each trit fixed in turn covers all changes of at most two.
define internal i1 @neighbor(i8 %a,i8 %b) {
  %al = urem i8 %a,3
  %bl = urem i8 %b,3
  %ap = udiv i8 %a,3
  %bp = udiv i8 %b,3
  %am = urem i8 %ap,3
  %bm = urem i8 %bp,3
  %ah = udiv i8 %ap,3
  %bh = udiv i8 %bp,3
  %u = icmp eq i8 %al,%bl
  %v = icmp eq i8 %am,%bm
  %w = icmp eq i8 %ah,%bh
  %s = or i1 %u,%v
  %ok = or i1 %w,%s
  ret i1 %ok
}

define internal i8 @refine(i8 %word,i64 %mode,i64 %i,i64 %first,ptr %z,double %step) {
entry:
  %eval = load i1,ptr @reporting
  %offset = sub i64 %mode,31
  %search = icmp ule i64 %offset,7
  %on = and i1 %eval,%search
  br i1 %on,label %init,label %skip
skip:
  ret i8 %word
init:
  call void @cache_wave(i64 %i)
  %full = icmp uge i64 %mode,34
  call void @prepare_price(i64 %i,i64 %first)
  %extent = getelementptr [58 x double],ptr @rows,i64 %i,i64 1
  %samples = load double,ptr %extent
  %audio = fcmp ogt double %samples,0.0
  %n = select i1 %audio,i64 7,i64 6
  %target = getelementptr [58 x double],ptr @rows,i64 %i
  %base = call double @priced(i8 %word,ptr %target,i64 %n,double %step,i64 %mode)
  %fixed = icmp eq i64 %mode,31
  br i1 %fixed,label %finish,label %loop
loop:
  %k = phi i8 [0,%init],[%next,%advance]
  %best = phi i8 [%word,%init],[%winner,%advance]
  %cost = phi double [%base,%init],[%low,%advance]
  %near = call i1 @neighbor(i8 %word,i8 %k)
  %allow = or i1 %near,%full
  br i1 %allow,label %try,label %advance
try:
  %trial = call double @priced(i8 %k,ptr %target,i64 %n,double %step,i64 %mode)
  %better = fcmp olt double %trial,%cost
  %chosen = select i1 %better,i8 %k,i8 %best
  %min = select i1 %better,double %trial,double %cost
  br label %advance
advance:
  %winner = phi i8 [%best,%loop],[%chosen,%try]
  %low = phi double [%cost,%loop],[%min,%try]
  %next = add i8 %k,1
  %done = icmp eq i8 %next,27
  br i1 %done,label %finish,label %loop
finish:
  %initial = phi i8 [%word,%init],[%winner,%advance]
  %reverse = icmp eq i64 %mode,33
  br i1 %reverse,label %sweep,label %verify
sweep:
  %result = call i8 @reverse_words(i8 %initial,ptr %target,i64 %n,double %step)
  br label %verify
verify:
  %output = phi i8 [%initial,%finish],[%result,%sweep]
  %final = call double @priced(i8 %output,ptr %target,i64 %n,double %step,i64 %mode)
  %saved = fsub double %base,%final
  br i1 %full,label %price,label %gain
price:
  call void @commit_price(i8 %output)
  br label %guard
gain:
  call void @accum(ptr @probe,double %saved)
  br label %guard
guard:
  %safe = fcmp ole double %final,%base
  br i1 %safe,label %end,label %fail
end:
  ret i8 %output
fail:
  call void @exit(i32 1)
  unreachable
}

; Reverse pass over the codes in the opposite order to packing.
; Update the incumbent after each coordinate to allow compound moves.
define internal i8 @reverse_words(i8 %initial,ptr %target,i64 %n,double %step) {
entry:
  %base = call double @word_error(i8 %initial,ptr %target,i64 %n,double %step)
  br label %coordinate
coordinate:
  %stride = phi i8 [1,%entry],[%triple,%advance]
  %code = phi i8 [%initial,%entry],[%winner,%advance]
  %cost = phi double [%base,%entry],[%low,%advance]
  %prefix = udiv i8 %code,%stride
  %active = urem i8 %prefix,3
  %value = mul i8 %active,%stride
  %zero = sub i8 %code,%value
  br label %digit
digit:
  %i = phi i8 [0,%coordinate],[%next,%digit]
  %old = phi i8 [%code,%coordinate],[%winner,%digit]
  %bound = phi double [%cost,%coordinate],[%low,%digit]
  %offset = mul i8 %i,%stride
  %proposal = add i8 %zero,%offset
  %loss = call double @word_error(i8 %proposal,ptr %target,i64 %n,double %step)
  %better = fcmp olt double %loss,%bound
  %winner = select i1 %better,i8 %proposal,i8 %old
  %low = select i1 %better,double %loss,double %bound
  %next = add i8 %i,1
  %last = icmp eq i8 %next,3
  br i1 %last,label %advance,label %digit
advance:
  %triple = mul i8 %stride,3
  %done = icmp eq i8 %triple,27
  br i1 %done,label %end,label %coordinate
end:
  ret i8 %winner
}
