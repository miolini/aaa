; Full and limited neutral ramps, every code value in each of three RGB planes.
declare ptr @fopen(ptr, ptr)
declare i32 @fclose(ptr)
declare i32 @ferror(ptr)
declare i32 @fgetc(ptr)
@mode = private constant [3 x i8] c"rb\00"

define private i1 @verify(ptr %path, i1 %limited) {
entry:
  %fp = call ptr @fopen(ptr %path, ptr @mode)
  %present = icmp ne ptr %fp, null
  br i1 %present, label %scan, label %fail
scan:
  %i = phi i32 [0, %entry], [%next, %advance]
  %x = and i32 %i, 255
  %sample = call i32 @fgetc(ptr %fp)
  %offset = sub i32 %x, 16
  %scaled = mul i32 %offset, 255
  %rounded = add i32 %scaled, 109
  %raw = sdiv i32 %rounded, 219
  %below = icmp slt i32 %raw, 0
  %positive = select i1 %below, i32 0, i32 %raw
  %above = icmp sgt i32 %positive, 255
  %clamped = select i1 %above, i32 255, i32 %positive
  %expected = select i1 %limited, i32 %clamped, i32 %x
  ; Allow a one code rounding difference on studio range expansion only.
  %delta = sub i32 %sample, %expected
  %biased = add i32 %delta, 1
  %near = icmp ule i32 %biased, 2
  %exact = icmp eq i32 %delta, 0
  %match = select i1 %limited, i1 %near, i1 %exact
  %has = icmp sge i32 %sample, 0
  %ok = and i1 %match, %has
  br i1 %ok, label %advance, label %close
advance:
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, 12288
  br i1 %done, label %tail, label %scan
tail:
  %end = call i32 @fgetc(ptr %fp)
  %eof = icmp eq i32 %end, -1
  br label %close
close:
  %valid = phi i1 [false, %scan], [%eof, %tail]
  %err = call i32 @ferror(ptr %fp)
  %rc = call i32 @fclose(ptr %fp)
  %io = or i32 %err, %rc
  %clean = icmp eq i32 %io, 0
  %pass = and i1 %valid, %clean
  ret i1 %pass
fail:
  ret i1 false
}

define i32 @main(i32 %argc, ptr %argv) {
  %args = icmp eq i32 %argc, 3
  br i1 %args, label %check, label %fail
check:
  %a = getelementptr ptr, ptr %argv, i64 1
  %b = getelementptr ptr, ptr %argv, i64 2
  %pc = load ptr, ptr %a
  %tv = load ptr, ptr %b
  %p = call i1 @verify(ptr %pc, i1 false)
  %t = call i1 @verify(ptr %tv, i1 true)
  %ok = and i1 %p, %t
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
fail:
  ret i32 1
}
