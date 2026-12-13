declare i1 @aaa_training_position(ptr, ptr, i64, i64, i64, i64, i64, ptr, i1)
declare ptr @fopen(ptr, ptr)
declare i32 @fclose(ptr)
declare i64 @ftell(ptr)
declare i32 @fseek(ptr, i64, i32)
@mode = private constant [3 x i8] c"rb\00"
define internal i1 @check(ptr %v, ptr %a, ptr %r, i1 %save) {
  %ok = call i1 @aaa_training_position(ptr %v, ptr %a, i64 1920, i64 1080,
    i64 44100, i64 2, i64 790562, ptr %r, i1 %save)
  ret i1 %ok
}

define i32 @main(i32 %argc, ptr %argv) {
entry:
  %vi = getelementptr ptr, ptr %argv, i64 1
  %ai = getelementptr ptr, ptr %argv, i64 2
  %vf = load ptr, ptr %vi
  %af = load ptr, ptr %ai
  %v = call ptr @fopen(ptr %vf, ptr @mode)
  %a = call ptr @fopen(ptr %af, ptr @mode)
  %vok = icmp ne ptr %v, null
  %aok = icmp ne ptr %a, null
  %ok = and i1 %vok, %aok
  br i1 %ok, label %capture, label %fail
capture:
  %r = alloca [4 x i64], align 8
  %cp = getelementptr i64, ptr %r, i64 1
  %vp = getelementptr i64, ptr %r, i64 2
  %ap = getelementptr i64, ptr %r, i64 3
  store i64 605, ptr %r
  store i64 302, ptr %cp
  %vs = call i32 @fseek(ptr %v, i64 1878681600, i32 0)
  %as = call i32 @fseek(ptr %a, i64 1785720, i32 0)
  %saved = call i1 @check(ptr %v, ptr %a, ptr %r, i1 true)
  br i1 %saved, label %verify, label %fail
verify:
  %v0 = call i32 @fseek(ptr %v, i64 0, i32 0)
  %a0 = call i32 @fseek(ptr %a, i64 0, i32 0)
  %loaded = call i1 @check(ptr %v, ptr %a, ptr %r, i1 false)
  %pv = call i64 @ftell(ptr %v)
  %pa = call i64 @ftell(ptr %a)
  %veq = icmp eq i64 %pv, 1878681600
  %aeq = icmp eq i64 %pa, 1785720
  %both = and i1 %veq, %aeq
  %restored = and i1 %both, %loaded
  store i64 1785716, ptr %ap
  %wrongA = call i1 @check(ptr %v, ptr %a, ptr %r, i1 false)
  store i64 1785720, ptr %ap
  store i64 1878681599, ptr %vp
  %wrongV = call i1 @check(ptr %v, ptr %a, ptr %r, i1 false)
  store i64 1878681600, ptr %vp
  store i64 301, ptr %cp
  %wrongC = call i1 @check(ptr %v, ptr %a, ptr %r, i1 false)
  %either = or i1 %wrongA, %wrongV
  %any = or i1 %either, %wrongC
  %vc = call i32 @fclose(ptr %v)
  %ac = call i32 @fclose(ptr %a)
  %rejected = xor i1 %any, true
  %pass = and i1 %restored, %rejected
  %rc = select i1 %pass, i32 0, i32 1
  ret i32 %rc
fail:
  ret i32 1
}
