declare void @kn_reduce(ptr,ptr,ptr,i64,i64)
declare i32 @memcmp(ptr,ptr,i64)
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1)
declare void @exit(i32) noreturn
@words = internal global [303 x i8] zeroinitializer
@dy = internal global [2727 x double] zeroinitializer
@ref = internal global [81 x double] zeroinitializer
@out = internal global [81 x double] zeroinitializer

define internal void @equal(ptr %a,ptr %b,i64 %bytes) {
  %d = call i32 @memcmp(ptr %a,ptr %b,i64 %bytes)
  %ok = icmp eq i32 %d,0
  br i1 %ok,label %done,label %fail
fail:
  call void @exit(i32 1)
  unreachable
done:
  ret void
}
define internal void @add(ptr %p,i64 %i,double %v) {
  %a = getelementptr double,ptr %p,i64 %i
  %b = load double,ptr %a
  %c = fadd double %b,%v
  store double %c,ptr %a
  ret void
}
; Scatter the gradient in observation order, consuming low trits first.
define internal void @reduce_case(i64 %frames,i64 %cols) {
entry:
  call void @llvm.memset.p0.i64(ptr @ref,i8 0,i64 648,i1 false)
  call void @llvm.memset.p0.i64(ptr @out,i8 0,i64 648,i1 false)
  %limit = mul i64 %frames,%cols
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%inc,%advance]
  %end = icmp eq i64 %i,%limit
  br i1 %end,label %check,label %sample
sample:
  %f = udiv i64 %i,%cols
  %c = urem i64 %i,%cols
  %pos = mul i64 %f,9
  %j = add i64 %pos,%c
  %w = urem i64 %f,55
  %b = trunc i64 %w to i8
  %p = getelementptr i8,ptr @words,i64 %f
  store i8 %b,ptr %p
  %v = urem i64 %i,41
  %vs = sub i64 %v,20
  %s = sitofp i64 %vs to double
  %y = fdiv double %s,7.0
  %a = getelementptr double,ptr @dy,i64 %j
  store double %y,ptr %a
  %skip = icmp eq i64 %w,54
  br i1 %skip,label %advance,label %scatter
scatter:
  %axis = phi i64 [2,%sample],[%dec,%scatter]
  %code = phi i64 [%w,%sample],[%hi,%scatter]
  %base = mul i64 %axis,%cols
  %edge = add i64 %base,%c
  %table = getelementptr [3 x double],ptr @ref,i64 %edge
  %trit = urem i64 %code,3
  %low = icmp eq i64 %trit,0
  %high = icmp eq i64 %trit,2
  %l = select i1 %low,i64 0,i64 1
  %r = add i64 %l,1
  %frac = select i1 %high,double 0.25,double 0.0
  %right = select i1 %low,double 0.75,double %frac
  %left = fsub double 1.0,%right
  %u = fmul double %y,%left
  %t = fmul double %y,%right
  call void @add(ptr %table,i64 %l,double %u)
  call void @add(ptr %table,i64 %r,double %t)
  %hi = udiv i64 %code,3
  %dec = sub i64 %axis,1
  %last = icmp eq i64 %axis,0
  br i1 %last,label %advance,label %scatter
advance:
  %inc = add i64 %i,1
  br label %loop
check:
  call void @kn_reduce(ptr @words,ptr @dy,ptr @out,i64 %frames,i64 %cols)
  call void @equal(ptr @ref,ptr @out,i64 648)
  call void @kn_reduce(ptr @words,ptr @dy,ptr @out,i64 %frames,i64 %cols)
  call void @equal(ptr @ref,ptr @out,i64 648)
  ret void
}
declare void @adam_range(ptr,ptr,ptr,ptr,float,i64,i64,i1)
declare void @kn_moments(ptr,ptr,ptr,i64,i64,i1)
declare void @kn_fused(ptr,ptr,ptr,ptr,float,i64,i64,i1)
@fm = internal global [4096 x float] zeroinitializer
@fv = internal global [4096 x float] zeroinitializer
@w = internal global [4096 x float] zeroinitializer
@g = internal global [4096 x float] zeroinitializer
@m = internal global [4096 x float] zeroinitializer
@v = internal global [4096 x float] zeroinitializer
@cw = internal global [4096 x float] zeroinitializer
@cg = internal global [4096 x float] zeroinitializer
@cm = internal global [4096 x float] zeroinitializer
@cv = internal global [4096 x float] zeroinitializer
define internal void @step(i64 %lo,i64 %hi,i1 %long,i64 %epoch) {
entry:
  br label %fill
fill:
  %i = phi i64 [0,%entry],[%next,%fill]
  %j = add i64 %i,%epoch
  %r = urem i64 %j,39
  %s = sub i64 %r,19
  %x = sitofp i64 %s to float
  %y = fdiv float %x,4.0
  %a = getelementptr float,ptr @g,i64 %i
  %b = getelementptr float,ptr @cg,i64 %i
  store float %y,ptr %a
  store float %y,ptr %b
  %next = add i64 %i,1
  %end = icmp eq i64 %next,4096
  br i1 %end,label %run,label %fill
run:
  call void @adam_range(ptr @cw,ptr @cg,ptr @cm,ptr @cv,float 0.125,i64 %lo,i64 %hi,i1 %long)
  call void @kn_moments(ptr @g,ptr @m,ptr @v,i64 %lo,i64 %hi,i1 %long)
  call void @kn_fused(ptr @w,ptr @g,ptr @fm,ptr @fv,float 0.125,i64 %lo,i64 %hi,i1 %long)
  call void @equal(ptr @w,ptr @cw,i64 16384)
  call void @equal(ptr @g,ptr @cg,i64 16384)
  call void @equal(ptr @fm,ptr @cm,i64 16384)
  call void @equal(ptr @fv,ptr @cv,i64 16384)
  call void @equal(ptr @m,ptr @cm,i64 16384)
  call void @equal(ptr @v,ptr @cv,i64 16384)
  ret void
}
define i32 @main() {
  call void @retry()
  call void @recovery()
  call void @overflow()
  call void @reduce_case(i64 0,i64 9)
  call void @reduce_case(i64 300,i64 7)
  call void @reduce_case(i64 300,i64 8)
  call void @reduce_case(i64 303,i64 9)
  call void @step(i64 0,i64 4096,i1 false,i64 0)
  call void @step(i64 9,i64 4083,i1 true,i64 5)
  call void @step(i64 77,i64 77,i1 true,i64 6)
  call void @step(i64 0,i64 4096,i1 true,i64 12)
  call void @step(i64 81,i64 82,i1 false,i64 18)
  ret i32 0
}

declare void @kn_check(ptr,float,ptr)
@flags = internal global [64 x i32] zeroinitializer
@want = internal global [64 x i32] zeroinitializer
define internal void @overflow() {
  call void @llvm.memset.p0.i64(ptr @g,i8 0,i64 16384,i1 false)
  store i32 2139095039,ptr @g
  call void @kn_check(ptr @g,float 1.0,ptr @flags)
  call void @equal(ptr @flags,ptr @want,i64 256)
  store i32 2143289344,ptr getelementptr (float,ptr @g,i64 64)
  store i32 -8388608,ptr getelementptr (float,ptr @g,i64 191)
  store i32 2139095040,ptr getelementptr (float,ptr @g,i64 4095)
  store i32 1,ptr @want
  store i32 1,ptr getelementptr (i32,ptr @want,i64 1)
  store i32 1,ptr getelementptr (i32,ptr @want,i64 2)
  store i32 1,ptr getelementptr (i32,ptr @want,i64 63)
  call void @kn_check(ptr @g,float 2.0,ptr @flags)
  call void @equal(ptr @flags,ptr @want,i64 256)
  call void @llvm.memset.p0.i64(ptr @g,i8 0,i64 16384,i1 false)
  call void @llvm.memset.p0.i64(ptr @want,i8 0,i64 256,i1 false)
  call void @kn_check(ptr @g,float 1.0,ptr @flags)
  call void @equal(ptr @flags,ptr @want,i64 256)
  ret void
}

declare void @kn_transfer(ptr,ptr,ptr,i1)
declare ptr @calloc(i64,i64)
declare void @free(ptr)
@owner = internal global ptr null
@other = internal global ptr null
@ledger = internal global [2 x i64] zeroinitializer
define internal i32 @reserve(ptr %out,i64 %n) {
  %p = call ptr @calloc(i64 1,i64 %n)
  store ptr %p,ptr %out
  %bad = icmp eq ptr %p,null
  %rc = zext i1 %bad to i32
  ret i32 %rc
}
define internal i32 @drop(ptr %p) {
  call void @free(ptr %p)
  ret i32 0
}
define internal void @account(i32 %rc,i32 %expected,i64 %live,i64 %peak) {
  %a = load i64,ptr @ledger
  %b = load i64,ptr getelementptr (i64,ptr @ledger,i64 1)
  %x = icmp eq i64 %a,%live
  %y = icmp eq i64 %b,%peak
  %z = icmp eq i32 %rc,%expected
  %xy = and i1 %x,%y
  %ok = and i1 %xy,%z
  br i1 %ok,label %done,label %fail
fail:
  call void @exit(i32 3)
  unreachable
done:
  ret void
}
@clean = internal global [4 x [4096 x float]] zeroinitializer
define internal void @transfer(i1 %commit) {
entry:
  %live = load ptr,ptr @owner
  %shadow = getelementptr %KNArena,ptr %live,i32 0,i32 1
  %status = getelementptr %KNArena,ptr %live,i32 0,i32 2
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%loop]
  %p = getelementptr [4096 x float],ptr %live,i64 %i
  %q = getelementptr [4096 x float],ptr %shadow,i64 %i
  call void @kn_transfer(ptr %p,ptr %q,ptr %status,i1 %commit)
  %next = add i64 %i,1
  %end = icmp eq i64 %next,4
  br i1 %end,label %done,label %loop
done:
  ret void
}
define internal void @attempt(float %v) {
  %live = load ptr,ptr @owner
  %shadow = getelementptr %KNArena,ptr %live,i32 0,i32 1
  %status = getelementptr %KNArena,ptr %live,i32 0,i32 2
  %sg = getelementptr [4096 x float],ptr %shadow,i64 1
  %sm = getelementptr [4096 x float],ptr %shadow,i64 2
  %sv = getelementptr [4096 x float],ptr %shadow,i64 3
  store float 1.0,ptr %sg
  %last = getelementptr float,ptr %sg,i64 4095
  store float %v,ptr %last
  call void @kn_check(ptr %sg,float 1.0,ptr %status)
  call void @kn_fused(ptr %shadow,ptr %sg,ptr %sm,ptr %sv,float 0.125,i64 0,i64 4096,i1 true)
  call void @transfer(i1 true)
  ret void
}
define internal void @retry() {
  %r = call i32 @kn_acquire(ptr @owner,ptr @ledger,ptr @reserve)
  call void @account(i32 %r,i32 0,i64 131328,i64 131328)
  %dup = call i32 @kn_acquire(ptr @owner,ptr @ledger,ptr @reserve)
  call void @account(i32 %dup,i32 -1,i64 131328,i64 131328)
  %extra = call i32 @kn_acquire(ptr @other,ptr @ledger,ptr @reserve)
  call void @account(i32 %extra,i32 0,i64 262656,i64 262656)
  %release = call i32 @kn_release(ptr @other,ptr @ledger,ptr @drop)
  call void @account(i32 %release,i32 0,i64 131328,i64 262656)
  %live = load ptr,ptr @owner
  %shadow = getelementptr %KNArena,ptr %live,i32 0,i32 1
  %status = getelementptr %KNArena,ptr %live,i32 0,i32 2
  call void @transfer(i1 false)
  call void @attempt(float 0x7FF0000000000000)
  call void @equal(ptr %live,ptr @clean,i64 65536)
  call void @transfer(i1 false)
  call void @equal(ptr %shadow,ptr @clean,i64 65536)
  call void @attempt(float -1.0)
  %gg = getelementptr [4096 x float],ptr @clean,i64 1
  %mm = getelementptr [4096 x float],ptr @clean,i64 2
  %vv = getelementptr [4096 x float],ptr @clean,i64 3
  store float 1.0,ptr %gg
  %last = getelementptr float,ptr %gg,i64 4095
  store float -1.0,ptr %last
  call void @adam_range(ptr @clean,ptr %gg,ptr %mm,ptr %vv,float 0.125,i64 0,i64 4096,i1 true)
  call void @equal(ptr %live,ptr @clean,i64 65536)
  %end = call i32 @kn_release(ptr @owner,ptr @ledger,ptr @drop)
  call void @account(i32 %end,i32 0,i64 0,i64 262656)
  ret void
}

define internal i32 @no_space(ptr %slot,i64 %n) {
  ret i32 2
}
define internal i32 @init_fault(ptr %p,i32 %byte,i64 %n) {
  store i8 7,ptr %p
  ret i32 9
}
define internal i32 @busy(ptr %p) {
  ret i32 11
}
define internal i32 @clear_arena(ptr %p,i32 %byte,i64 %n) {
  call void @llvm.memset.p0.i64(ptr %p,i8 0,i64 %n,i1 false)
  ret i32 0
}
define internal void @recovery() {
  %start = call i32 @kn_replace(ptr @owner,ptr @other,ptr @ledger,ptr @reserve,ptr @clear_arena,ptr @drop)
  call void @account(i32 %start,i32 0,i64 131328,i64 262656)
  %before = load ptr,ptr @owner
  store i32 8191,ptr %before
  %oom = call i32 @kn_replace(ptr @owner,ptr @other,ptr @ledger,ptr @no_space,ptr @clear_arena,ptr @drop)
  call void @account(i32 %oom,i32 2,i64 131328,i64 262656)
  %init = call i32 @kn_replace(ptr @owner,ptr @other,ptr @ledger,ptr @reserve,ptr @init_fault,ptr @drop)
  call void @account(i32 %init,i32 9,i64 131328,i64 262656)
  %double = call i32 @kn_replace(ptr @owner,ptr @other,ptr @ledger,ptr @reserve,ptr @clear_arena,ptr @busy)
  call void @account(i32 %double,i32 -2,i64 262656,i64 262656)
  %recover = call i32 @kn_release(ptr @other,ptr @ledger,ptr @drop)
  call void @account(i32 %recover,i32 0,i64 131328,i64 262656)
  %after = load ptr,ptr @owner
  %same = icmp eq ptr %before,%after
  %v = load i32,ptr %after
  %intact = icmp eq i32 %v,8191
  %both = and i1 %same,%intact
  br i1 %both,label %next,label %bad
next:
  %again = call i32 @kn_replace(ptr @owner,ptr @other,ptr @ledger,ptr @reserve,ptr @clear_arena,ptr @drop)
  call void @account(i32 %again,i32 0,i64 131328,i64 262656)
  %fresh = load ptr,ptr @owner
  %a = load i32,ptr %fresh
  %last = call i32 @kn_release(ptr @owner,ptr @ledger,ptr @drop)
  call void @account(i32 %last,i32 0,i64 0,i64 262656)
  %reset = icmp eq i32 %a,0
  br i1 %reset,label %done,label %bad
done:
  ret void
bad:
  call void @exit(i32 4)
  unreachable
}
