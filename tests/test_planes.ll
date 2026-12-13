; Exercise the actual AA12 planar reader and writer independently.
; The first test image is RGB(211,27,119) at every pixel.
declare ptr @aaa_ctx_create(i64, i64, i64, i64, i64, i64, i64)
declare void @aaa_ctx_destroy(ptr)
declare i32 @aaa_ctx_read_gbr_file(ptr, ptr)
declare void @aaa_ctx_write_gbr_file(ptr, ptr)
declare ptr @fopen(ptr, ptr)
declare i32 @fclose(ptr)
declare i32 @fgetc(ptr)
declare i32 @ferror(ptr)
@rb = private constant [3 x i8] c"rb\00"
@wb = private constant [3 x i8] c"wb\00"

; Layout through the third RGB plane, matching %AaaCtx in codec.ll.
%Prefix = type { [9 x i64], ptr, [3 x ptr] }

define private i1 @expect(ptr %ctx, i64 %index, i8 %value) {
entry:
  %slot = getelementptr %Prefix, ptr %ctx, i32 0, i32 2, i64 %index
  %plane = load ptr, ptr %slot
  br label %scan
scan:
  %i = phi i64 [0, %entry], [%next, %advance]
  %p = getelementptr i8, ptr %plane, i64 %i
  %x = load i8, ptr %p
  %ok = icmp eq i8 %x, %value
  br i1 %ok, label %advance, label %fail
advance:
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, 256
  br i1 %end, label %pass, label %scan
pass:
  ret i1 true
fail:
  ret i1 false
}

define i32 @main(i32 %argc, ptr %argv) {
entry:
  %args = icmp eq i32 %argc, 3
  br i1 %args, label %open, label %fail
open:
  %p = getelementptr ptr, ptr %argv, i64 1
  %in = load ptr, ptr %p
  %fp = call ptr @fopen(ptr %in, ptr @rb)
  %ok = icmp ne ptr %fp, null
  br i1 %ok, label %read, label %fail
read:
  %ctx = call ptr @aaa_ctx_create(i64 16, i64 16, i64 30, i64 0, i64 0, i64 1, i64 0)
  %got = call i32 @aaa_ctx_read_gbr_file(ptr %ctx, ptr %fp)
  %tail = call i32 @fgetc(ptr %fp)
  %err = call i32 @ferror(ptr %fp)
  %closed = call i32 @fclose(ptr %fp)
  %io = or i32 %err, %closed
  %clean = icmp eq i32 %io, 0
  %full = icmp eq i32 %got, 1
  %eof = icmp eq i32 %tail, -1
  %size = and i1 %full, %eof
  %valid = and i1 %size, %clean
  br i1 %valid, label %planes, label %bad
planes:
  %g = call i1 @expect(ptr %ctx, i64 0, i8 27)
  %b = call i1 @expect(ptr %ctx, i64 1, i8 119)
  %r = call i1 @expect(ptr %ctx, i64 2, i8 211)
  %gb = and i1 %g, %b
  %all = and i1 %gb, %r
  br i1 %all, label %output, label %bad
output:
  %q = getelementptr ptr, ptr %argv, i64 2
  %out = load ptr, ptr %q
  %dst = call ptr @fopen(ptr %out, ptr @wb)
  %ready = icmp ne ptr %dst, null
  br i1 %ready, label %write, label %bad
write:
  call void @aaa_ctx_write_gbr_file(ptr %ctx, ptr %dst)
  %error = call i32 @ferror(ptr %dst)
  %close = call i32 @fclose(ptr %dst)
  %rc = or i32 %close, %error
  call void @aaa_ctx_destroy(ptr %ctx)
  ret i32 %rc
bad:
  call void @aaa_ctx_destroy(ptr %ctx)
  br label %fail
fail:
  ret i32 1
}
