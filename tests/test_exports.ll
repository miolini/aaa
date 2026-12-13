; Exercise both isolated public roots with no CLI or other codec objects.
declare i32 @aaa_decode_file(ptr, ptr, i64, ptr, i64, i64, i64, i64)
declare i32 @aaa_train_file(ptr, i64, i64, i64, ptr, ptr, i64, i64)
define i32 @main(i32 %argc, ptr %argv) {
entry:
  %size = icmp eq i32 %argc, 7
  br i1 %size, label %run, label %fail
run:
  %ia = getelementptr ptr, ptr %argv, i64 1
  %oa = getelementptr ptr, ptr %argv, i64 2
  %pa = getelementptr ptr, ptr %argv, i64 3
  %va = getelementptr ptr, ptr %argv, i64 4
  %aa = getelementptr ptr, ptr %argv, i64 5
  %ma = getelementptr ptr, ptr %argv, i64 6
  %in = load ptr, ptr %ia
  %out = load ptr, ptr %oa
  %pcm = load ptr, ptr %pa
  %rgb = load ptr, ptr %va
  %audio = load ptr, ptr %aa
  %model = load ptr, ptr %ma
  %rc = call i32 @aaa_decode_file(ptr %in, ptr %out, i64 3, ptr %pcm, i64 0, i64 0, i64 0, i64 1)
  %decoded = icmp eq i32 %rc, 0
  br i1 %decoded, label %train, label %fail
train:
  %result = call i32 @aaa_train_file(ptr %rgb, i64 1920, i64 1080, i64 300, ptr %model, ptr %audio, i64 48000, i64 2)
  ret i32 %result
fail:
  ret i32 1
}
