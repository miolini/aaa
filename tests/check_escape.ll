declare double @escape_mass(i32, i32)
define i32 @main() {
  %a = call double @escape_mass(i32 2048, i32 2048)
  %b = call double @escape_mass(i32 4096, i32 0)
  %c = call double @escape_mass(i32 0, i32 4096)
  %d = call double @escape_mass(i32 3072, i32 0)
  %e = call double @escape_mass(i32 0, i32 3072)
  %one = fcmp oeq double %a, 0x3F60000000000000
  %two = fcmp oeq double %b, 0.0
  %three = fcmp oeq double %c, 0.0
  %four = fcmp oeq double %d, 2.500000e-1
  %five = fcmp oeq double %e, 0x3EF0000000000000
  %ab = and i1 %one, %two
  %cd = and i1 %three, %four
  %abcd = and i1 %ab, %cd
  %ok = and i1 %abcd, %five
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
