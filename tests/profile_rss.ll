; Link in place of main for native profiling only. On supported LP64
; targets ru_maxrss follows two 16 byte timeval structures. Darwin
; reports bytes while Linux reports KiB. The link supplies the factor.
declare i32 @aaa_entry(i32, ptr)
declare i32 @getrusage(i32, ptr)
declare i32 @printf(ptr, ...)
@peak = private constant [26 x i8] c"AAA peak RSS bytes: %llu\0A\00"

define i32 @main(i32 %argc, ptr %argv) {
entry:
  %usage = alloca [512 x i8], align 16
  %result = call i32 @aaa_entry(i32 %argc, ptr %argv)
  %ok = icmp eq i32 %result, 0
  br i1 %ok, label %measure, label %done
measure:
  %rc = call i32 @getrusage(i32 0, ptr %usage)
  %read = icmp eq i32 %rc, 0
  br i1 %read, label %report, label %fail
report:
  %p = getelementptr i8, ptr %usage, i64 32
  %value = load i64, ptr %p, align 8
  %unit = load i64, ptr @rss_unit
  %limit = udiv i64 9223372036854775807, %unit
  %offset = sub i64 %value, 1
  %valid = icmp ult i64 %offset, %limit
  br i1 %valid, label %print, label %fail
print:
  %bytes = mul i64 %value, %unit
  %n = call i32 (ptr, ...) @printf(ptr @peak, i64 %bytes)
  %bad = icmp slt i32 %n, 0
  br i1 %bad, label %fail, label %done
done:
  ret i32 %result
fail:
  ret i32 1
}
