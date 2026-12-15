define i32 @main() {
  store i64 1,ptr @channels
  call void @export_model(i64 83,i64 1)
  ret i32 0
}
