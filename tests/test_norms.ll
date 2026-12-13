; Verify both inclusive boundaries and their excluded neighbors.
declare void @trace_norm(ptr, i64, i32)
@w = private global [4096 x float] zeroinitializer

define i32 @main() {
  store float 100.0, ptr getelementptr (float, ptr @w, i64 703)
  store float -100.0, ptr getelementptr (float, ptr @w, i64 1208)
  store float -1234.5, ptr getelementptr (float, ptr @w, i64 3455)
  store float 100.0, ptr getelementptr (float, ptr @w, i64 3600)
  call void @trace_norm(ptr @w, i64 7, i32 0)
  store float -3.0, ptr getelementptr (float, ptr @w, i64 704)
  store float 4.0, ptr getelementptr (float, ptr @w, i64 1207)
  store float 5.0, ptr getelementptr (float, ptr @w, i64 3456)
  store float -12.0, ptr getelementptr (float, ptr @w, i64 3599)
  call void @trace_norm(ptr @w, i64 7, i32 1)
  ret i32 0
}
