; Compare bounded decisions with a full inverse and scalar ordered sum.
declare void @aaa_joint_decode(ptr, ptr, ptr)
declare void @joint_prefix(ptr, ptr, ptr)
declare float @joint_error(ptr, ptr, ptr, ptr, float)
declare i32 @memcmp(ptr, ptr, i64)
declare i32 @printf(ptr, ...)
@stats = private constant [32 x i8] c"pruned %u of 4096, improved %u\0A\00"

@w = internal global [4096 x float] zeroinitializer
@target = internal global [10 x float] zeroinitializer
@limits = constant [8 x float] [float 0.0, float 0.015625, float 0.5, float 2.0, float 4.0, float 16.0, float 64.0, float 1024.0]

define i32 @main() {
entry:
  %q = alloca [10 x i16]
  %scratch = alloca [10 x float]
  %full = alloca [10 x float]
  %prefix = alloca [10 x float]
  br label %weights
weights:
  %k = phi i64 [ 2496, %entry ], [ %nk, %weights ]
  %rem = urem i64 %k, 17
  %center = sub i64 %rem, 8
  %f = sitofp i64 %center to float
  %v = fmul float %f, 0.015625
  %p = getelementptr float, ptr @w, i64 %k
  store float %v, ptr %p
  %nk = add i64 %k, 1
  %ready = icmp eq i64 %nk, 3840
  br i1 %ready, label %vector, label %weights
vector:
  %n = phi i32 [ 0, %weights ], [ %next, %advance ]
  %seed = phi i32 [ 711, %weights ], [ %rand, %advance ]
  %pruned = phi i32 [ 0, %weights ], [ %npruned, %advance ]
  %wins = phi i32 [ 0, %weights ], [ %nwins, %advance ]
  br label %fill
fill:
  %i = phi i64 [ 0, %vector ], [ %j, %fill ]
  %s = phi i32 [ %seed, %vector ], [ %rand, %fill ]
  %a = mul i32 %s, 1664525
  %rand = add i32 %a, 1013904223
  %b = ashr i32 %rand, 25
  %code = trunc i32 %b to i16
  %in = getelementptr i16, ptr %q, i64 %i
  store i16 %code, ptr %in
  %raw = trunc i32 %rand to i8
  %t = sitofp i8 %raw to float
  %x = fmul float %t, 0.0078125
  %out = getelementptr float, ptr @target, i64 %i
  store float %x, ptr %out
  %j = add i64 %i, 1
  %done = icmp eq i64 %j, 10
  br i1 %done, label %decode, label %fill
decode:
  call void @aaa_joint_decode(ptr %q, ptr @w, ptr %full)
  br label %error
error:
  %u = phi i64 [ 0, %decode ], [ %inc, %error ]
  %e = phi float [ 0.0, %decode ], [ %sum, %error ]
  %ip = getelementptr float, ptr %full, i64 %u
  %op = getelementptr float, ptr @target, i64 %u
  %val = load float, ptr %ip
  %goal = load float, ptr %op
  %diff = fsub float %val, %goal
  %sq = fmul float %diff, %diff
  %sum = fadd float %e, %sq
  %inc = add i64 %u, 1
  %all = icmp eq i64 %inc, 10
  br i1 %all, label %test, label %error
test:
  %slot = and i32 %n, 7
  %addr = getelementptr float, ptr @limits, i32 %slot
  %lim = load float, ptr %addr
  %mask = and i32 %n, 15
  %tie = icmp eq i32 %mask, 0
  %limit = select i1 %tie, float %sum, float %lim
  %bounded = call float @joint_error(ptr %q, ptr @w, ptr @target, ptr %scratch, float %limit)
  %win = fcmp olt float %sum, %limit
  %got = fcmp olt float %bounded, %limit
  %same = icmp eq i1 %win, %got
  %exact = fcmp oeq float %bounded, %sum
  %capped = fcmp oeq float %bounded, %limit
  %valid = or i1 %exact, %capped
  %correct = and i1 %same, %valid
  br i1 %correct, label %observe, label %fail
observe:
  call void @joint_prefix(ptr %q, ptr @w, ptr %prefix)
  %prefixdiff = call i32 @memcmp(ptr %scratch, ptr %prefix, i64 40)
  %partial = icmp eq i32 %prefixdiff, 0
  %fulldiff = call i32 @memcmp(ptr %scratch, ptr %full, i64 40)
  %complete = icmp eq i32 %fulldiff, 0
  %skipped = and i1 %partial, %capped
  %evaluated = and i1 %complete, %exact
  %validpath = or i1 %skipped, %evaluated
  br i1 %validpath, label %advance, label %fail
advance:
  %pinc = zext i1 %skipped to i32
  %npruned = add i32 %pruned, %pinc
  %winc = zext i1 %win to i32
  %nwins = add i32 %wins, %winc
  %next = add i32 %n, 1
  %end = icmp eq i32 %next, 4096
  br i1 %end, label %check, label %vector
check:
  call i32 (ptr, ...) @printf(ptr @stats, i32 %npruned, i32 %nwins)
  %some = icmp ugt i32 %npruned, 0
  %improved = icmp ugt i32 %nwins, 0
  %ok = and i1 %some, %improved
  br i1 %ok, label %pass, label %fail
pass:
  ret i32 0
fail:
  ret i32 1
}
