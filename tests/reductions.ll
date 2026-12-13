declare i32 @check_order(ptr)
@data = private global [24 x float] zeroinitializer
define i32 @main() {
  store <4 x float> <float 16777216.0, float 1.0, float -16777216.0, float 1.0>, ptr @data, align 4
  %r = call i32 @check_order(ptr @data)
  ret i32 %r
}
