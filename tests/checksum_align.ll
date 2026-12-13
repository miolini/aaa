; Source bytes start at a naturally aligned address. Repeat the exact
; same inputs at all eight alignments and vary the tail length.
declare i32 @aaa_checksum32(ptr, i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
@input = private constant [32 x i8] c"0123456789abcdefABCDEF9876543210", align 8
define i32 @main() {
entry:
  %space = alloca [40 x i8], align 8
  br label %offset
offset:
  %i = phi i64 [ 0, %entry ], [ %j, %step ]
  %p = getelementptr i8, ptr %space, i64 %i
  call void @llvm.memcpy.p0.p0.i64(ptr %p, ptr @input, i64 32, i1 false)
  br label %length
length:
  %n = phi i64 [ 0, %offset ], [ %inc, %more ]
  %ref = call i32 @aaa_checksum32(ptr @input, i64 %n)
  %v = call i32 @aaa_checksum32(ptr %p, i64 %n)
  %same = icmp eq i32 %ref, %v
  br i1 %same, label %more, label %fail
more:
  %inc = add i64 %n, 1
  %last = icmp eq i64 %n, 32
  br i1 %last, label %step, label %length
step:
  %j = add i64 %i, 1
  %end = icmp eq i64 %j, 8
  br i1 %end, label %pass, label %offset
pass:
  ret i32 0
fail:
  ret i32 1
}
