@local = private global [4096 x float] zeroinitializer
@mixed = private global [4096 x float] zeroinitializer
declare void @observe_pair(ptr,ptr,i64,i32)
define i32 @main() {
  store float 1.0, ptr @local
  call void @observe_pair(ptr @local,ptr @mixed,i64 1,i32 1)
  store float 1.0, ptr getelementptr (float,ptr @local,i64 4095)
  store float 2.0, ptr getelementptr (float,ptr @mixed,i64 4095)
  call void @observe_pair(ptr @local,ptr @mixed,i64 1,i32 2)
  call void @observe_pair(ptr @local,ptr @local,i64 2,i32 2)
  ret i32 0
}
