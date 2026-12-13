; Exact half spacing at 1 rounds to the even endpoint.
declare void @observe_sub(i64,float,float,float)
declare void @finish_sub(i64,i32)
define i32 @main() {
  %v = fsub float 1.0, 0x3E60000000000000
  call void @observe_sub(i64 4095,float 1.0,float 0x3E60000000000000,float %v)
  %w = fsub float 1.0, 0x3E70000000000000
  call void @observe_sub(i64 4,float 1.0,float 0x3E70000000000000,float %w)
  call void @observe_sub(i64 7,float 1.0,float -0.0,float 1.0)
  call void @finish_sub(i64 1,i32 2)
  call void @finish_sub(i64 2,i32 3)
  ret i32 0
}
