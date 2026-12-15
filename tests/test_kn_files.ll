define i32 @main() {
  store i64 1,ptr @channels
  call void @export_model(i64 83,i64 1)
  ret i32 0
}
define internal i32 @mock_rename(ptr %a,ptr %b) {
  %e = call ptr @__errno_location()
  store i32 5,ptr %e
  ret i32 -1
}
define internal i32 @mock_flush(ptr %fp) {
  %e = call ptr @__errno_location()
  store i32 4,ptr %e
  ret i32 -1
}
