; Pure LLVM IR driver for MLIR/LLVM toolchain smoke verification
target triple = "arm64-apple-macosx15.0.0"

declare void @aaa_smoke_vec_add(ptr, ptr, ptr, i64)
declare i32 @printf(ptr, ...)

@.fmt_ok = private unnamed_addr constant [46 x i8] c"AAA smoke test PASS: out[0]=%.1f out[7]=%.1f\0A\00"
@.fmt_fail = private unnamed_addr constant [46 x i8] c"AAA smoke test FAIL: out[0]=%.1f out[7]=%.1f\0A\00"

define i32 @main() {
entry:
  %a = alloca [8 x float], align 16
  %b = alloca [8 x float], align 16
  %out = alloca [8 x float], align 16

  br label %init_loop

init_loop:
  %i = phi i64 [ 0, %entry ], [ %i_next, %init_loop ]
  %fi = sitofp i64 %i to float
  %ai = fadd float %fi, 1.000000e+00
  %bi = fmul float %fi, 1.000000e+01
  %pa = getelementptr inbounds [8 x float], ptr %a, i64 0, i64 %i
  %pb = getelementptr inbounds [8 x float], ptr %b, i64 0, i64 %i
  store float %ai, ptr %pa, align 4
  store float %bi, ptr %pb, align 4
  %i_next = add nuw nsw i64 %i, 1
  %cond = icmp slt i64 %i_next, 8
  br i1 %cond, label %init_loop, label %run_kernel

run_kernel:
  call void @aaa_smoke_vec_add(ptr %a, ptr %b, ptr %out, i64 8)

  %p0 = getelementptr inbounds [8 x float], ptr %out, i64 0, i64 0
  %p7 = getelementptr inbounds [8 x float], ptr %out, i64 0, i64 7
  %v0 = load float, ptr %p0, align 4
  %v7 = load float, ptr %p7, align 4
  %d0 = fpext float %v0 to double
  %d7 = fpext float %v7 to double

  ; Expected: out[0] = 2*1 + 0 = 2.0, out[7] = 2*8 + 70 = 86.0
  %ok0 = fcmp oeq float %v0, 2.000000e+00
  %ok7 = fcmp oeq float %v7, 8.600000e+01
  %ok = and i1 %ok0, %ok7
  br i1 %ok, label %pass, label %fail

pass:
  call i32 (ptr, ...) @printf(ptr @.fmt_ok, double %d0, double %d7)
  ret i32 0

fail:
  call i32 (ptr, ...) @printf(ptr @.fmt_fail, double %d0, double %d7)
  ret i32 1
}
