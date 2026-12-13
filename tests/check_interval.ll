%RangeEnc = type { ptr, i64, i64, i64, i32, i8, i64 }
%RangeDec = type { ptr, i64, i64, i32, i32 }
declare void @rc_enc_init(ptr, ptr, i64)
declare void @rc_enc_bit_neural(ptr, i32, i32)
declare i64 @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare i32 @rc_dec_bit_neural(ptr, i32)

; Verify endpoints against an unsigned 64 bit quotient. The one interval
; gets the entire division remainder. The read byte is zero on a shift.
define private i1 @inspect(i64 %width, i64 %prob, i32 %side, i1 %last) {
  %e = alloca %RangeEnc, align 8
  %d = alloca %RangeDec, align 8
  %buf = alloca [8 x i8], align 8
  store i64 0, ptr %buf
  call void @rc_enc_init(ptr %e, ptr %buf, i64 8)
  call void @rc_dec_init(ptr %d, ptr %buf, i64 8)
  %er = getelementptr %RangeEnc, ptr %e, i32 0, i32 4
  %dr = getelementptr %RangeDec, ptr %d, i32 0, i32 3
  %dc = getelementptr %RangeDec, ptr %d, i32 0, i32 4
  %w = trunc i64 %width to i32
  store i32 %w, ptr %er
  store i32 %w, ptr %dr
  %q = udiv i64 %width, 4096
  %split = mul i64 %q, %prob
  %one = icmp eq i32 %side, 1
  %lo = select i1 %one, i64 %split, i64 0
  %hi = select i1 %one, i64 %width, i64 %split
  %top = sub i64 %hi, 1
  %code = select i1 %last, i64 %top, i64 %lo
  %word = trunc i64 %code to i32
  store i32 %word, ptr %dc
  %p = trunc i64 %prob to i32
  %bit = call i32 @rc_dec_bit_neural(ptr %d, i32 %p)
  call void @rc_enc_bit_neural(ptr %e, i32 %p, i32 %side)
  %size = sub i64 %hi, %lo
  %small = icmp ult i64 %size, 16777216
  %unit = select i1 %small, i64 256, i64 1
  %ref = mul i64 %size, %unit
  %offset = sub i64 %code, %lo
  %target = mul i64 %offset, %unit
  %x = load i32, ptr %er
  %y = load i32, ptr %dr
  %z = load i32, ptr %dc
  %actual = zext i32 %x to i64
  %relative = zext i32 %z to i64
  %a = icmp eq i32 %bit, %side
  %b = icmp eq i32 %x, %y
  %c = icmp eq i64 %actual, %ref
  %f = icmp eq i64 %relative, %target
  %g = icmp ult i64 %relative, %actual
  %ab = and i1 %a, %b
  %cf = and i1 %c, %f
  %ok = and i1 %ab, %cf
  %valid = and i1 %ok, %g
  ret i1 %valid
}

@widths = private constant [7 x i64] [i64 16777216, i64 16777217, i64 16781311, i64 33554431, i64 33554432, i64 2147483648, i64 4294967295]
define i32 @main() {
entry:
  br label %width
width:
  %i = phi i64 [0, %entry], [%inc, %next]
  %ptr = getelementptr i64, ptr @widths, i64 %i
  %w = load i64, ptr %ptr
  br label %bits
bits:
  %j = phi i64 [4, %width], [%k, %pass]
  %p = lshr i64 %j, 2
  %hi = lshr i64 %j, 1
  %s = and i64 %hi, 1
  %side = trunc i64 %s to i32
  %last = trunc i64 %j to i1
  %ok = call i1 @inspect(i64 %w, i64 %p, i32 %side, i1 %last)
  br i1 %ok, label %pass, label %bad
pass:
  %k = add i64 %j, 1
  %done = icmp eq i64 %k, 16384
  br i1 %done, label %next, label %bits
next:
  %inc = add i64 %i, 1
  %all = icmp eq i64 %inc, 7
  br i1 %all, label %exit, label %width
exit:
  ret i32 0
bad:
  ret i32 1
}
