; File close stages in the test encoder. No model copies in production.
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i32 @printf(ptr, ...)
declare ptr @fopen(ptr, ptr)
declare i64 @fwrite(ptr, i64, i64, ptr)
declare i32 @fclose(ptr)
@previous = private global [4096 x i32] zeroinitializer
@fmt = private constant [25 x i8] c"MODEL\09%u\09%llu\09%08x\09%08x\0A\00"
@path = private constant [11 x i8] c"sealed.bin\00"
@mode = private constant [3 x i8] c"wb\00"

; 0 snapshot, 1 history extrapolation, 2 synthesis calibration, 3 joint reset.
define void @trace_model(ptr %w, i32 %stage) {
entry:
  %initial = icmp eq i32 %stage, 0
  br i1 %initial, label %save, label %scan
save:
  call void @llvm.memcpy.p0.p0.i64(ptr @previous, ptr %w, i64 16384, i1 false)
  ret void
scan:
  %i = phi i64 [0, %entry], [%next, %advance]
  %a = getelementptr i32, ptr @previous, i64 %i
  %b = getelementptr i32, ptr %w, i64 %i
  %old = load i32, ptr %a
  %new = load i32, ptr %b
  %diff = icmp ne i32 %old, %new
  br i1 %diff, label %emit, label %advance
emit:
  %out = call i32 (ptr, ...) @printf(ptr @fmt, i32 %stage, i64 %i, i32 %old, i32 %new)
  store i32 %new, ptr %a
  br label %advance
advance:
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, 4096
  br i1 %end, label %check, label %scan
check:
  %last = icmp eq i32 %stage, 3
  br i1 %last, label %open, label %done
open:
  %file = call ptr @fopen(ptr @path, ptr @mode)
  %ok = icmp ne ptr %file, null
  br i1 %ok, label %write, label %done
write:
  %written = call i64 @fwrite(ptr @previous, i64 4, i64 4096, ptr %file)
  %closed = call i32 @fclose(ptr %file)
  br label %done
done:
  ret void
}

; Exclude the marker at 3455. The two vectors are exactly the fitted
; base head and the 36 four-knot RGB synthesis splines.
declare double @llvm.sqrt.f64(double)
@norm_fmt = private constant [27 x i8] c"NORMS\09%llu\09%u\09%.12g\09%.12g\0A\00"
define private double @l2(ptr %w, i64 %first, i64 %end) {
entry:
  br label %scan
scan:
  %i = phi i64 [%first, %entry], [%next, %scan]
  %sum = phi double [0.0, %entry], [%s, %scan]
  %slot = getelementptr float, ptr %w, i64 %i
  %v = load float, ptr %slot
  %x = fpext float %v to double
  %sq = fmul double %x, %x
  %s = fadd double %sum, %sq
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %end
  br i1 %done, label %finish, label %scan
finish:
  %value = call double @llvm.sqrt.f64(double %s)
  ret double %value
}

define void @trace_norm(ptr %w, i64 %frame, i32 %stage) {
  %base = call double @l2(ptr %w, i64 704, i64 1208)
  %kan = call double @l2(ptr %w, i64 3456, i64 3600)
  %out = call i32 (ptr, ...) @printf(ptr @norm_fmt, i64 %frame, i32 %stage, double %base, double %kan)
  ret void
}
