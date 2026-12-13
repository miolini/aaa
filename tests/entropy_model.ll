; Conditional on entering a coded token, a Laplacian escape needs
; a nonzero innovation and eight consecutive continuations.
define double @escape_mass(i32 %zero, i32 %stop) {
  %nz = sub i32 4096, %zero
  %go = sub i32 4096, %stop
  %n = uitofp i32 %nz to double
  %g = uitofp i32 %go to double
  %p = fmul double %n, 0x3F30000000000000
  %q = fmul double %g, 0x3F30000000000000
  %q2 = fmul double %q, %q
  %q4 = fmul double %q2, %q2
  %q8 = fmul double %q4, %q4
  %e = fmul double %p, %q8
  ret double %e
}
