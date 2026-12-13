declare i32 @prior_spline(ptr, i32, i32, i32)
@knots = internal global [19 x float] zeroinitializer, align 16
define i32 @main() {
  ; With initial P(1)=3/16 the first edge interpolates knots 1 and 2.
  ; A zero label has gradient -3/16 with learning rate 1/8.
  %a = call i32 @prior_spline(ptr @knots, i32 3328, i32 -1, i32 0)
  %b = call i32 @prior_spline(ptr @knots, i32 3328, i32 -1, i32 0)
  %id = icmp eq i32 %a, 3328
  %repeat = icmp eq i32 %b, %a
  call i32 @prior_spline(ptr @knots, i32 3328, i32 0, i32 %a)
  %x = load float, ptr getelementptr (float, ptr @knots, i64 1)
  %y = load float, ptr getelementptr (float, ptr @knots, i64 2)
  %z = load float, ptr getelementptr (float, ptr @knots, i64 9)
  %xok = fcmp oeq float %x, -0.01171875
  %yok = fcmp oeq float %y, -0.01171875
  %zok = fcmp oeq float %z, -0.0234375
  %c = call i32 @prior_spline(ptr @knots, i32 3328, i32 -1, i32 0)
  %more = icmp sgt i32 %c, %a
  call i32 @prior_spline(ptr @knots, i32 3328, i32 1, i32 %c)
  %d = call i32 @prior_spline(ptr @knots, i32 3328, i32 -1, i32 0)
  %less = icmp slt i32 %d, %c
  %h = load float, ptr getelementptr (float, ptr @knots, i64 18)
  %hok = fcmp oeq float %h, 0.125
  %ok1 = and i1 %id, %repeat
  %ok2 = and i1 %xok, %yok
  %ok3 = and i1 %zok, %more
  %ok4 = and i1 %less, %hok
  %a1 = and i1 %ok1, %ok2
  %a2 = and i1 %ok3, %ok4
  %all = and i1 %a1, %a2
  %status = select i1 %all, i32 0, i32 1
  ret i32 %status
}
