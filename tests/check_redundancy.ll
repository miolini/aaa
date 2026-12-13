declare void @entropy_observe(i32, i32, i32, i32)
declare void @entropy_frame()
define i32 @main() {
  call void @entropy_observe(i32 2048, i32 0, i32 16777216, i32 8388608)
  call void @entropy_frame()
  call void @entropy_observe(i32 2048, i32 0, i32 16781311, i32 8388608)
  call void @entropy_observe(i32 2048, i32 1, i32 16781311, i32 8388608)
  call void @entropy_frame()
  call void @entropy_observe(i32 2048, i32 1, i32 16781311, i32 8388608)
  call void @entropy_frame()
  ret i32 0
}
