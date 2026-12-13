%RangeEnc = type { ptr, i64, i64, i64, i32, i8, i64 }
%RangeDec = type { ptr, i64, i64, i32, i32 }
declare void @rc_enc_init(ptr, ptr, i64)
declare void @rc_enc_bit_neural(ptr, i32, i32)
declare i64 @rc_enc_finish(ptr)
declare void @rc_dec_init(ptr, ptr, i64)
declare i32 @rc_dec_bit_neural(ptr, i32)

declare void @aaa10_reference(ptr, ptr, i64, i64, i32)
declare i32 @memcmp(ptr, ptr, i64)
@a = private global [384 x i16] zeroinitializer
@b = private global [384 x i16] zeroinitializer
@buf = private global [4096 x i8] zeroinitializer
define private i1 @roundtrip(i16 %last) {
  %enc = alloca %RangeEnc, align 8
  %dec = alloca %RangeDec, align 8
  store i16 %last, ptr getelementptr (i16, ptr @a, i64 383)
  call void @rc_enc_init(ptr %enc, ptr @buf, i64 4096)
  call void @aaa10_reference(ptr %enc, ptr @a, i64 64, i64 8, i32 0)
  %bytes = call i64 @rc_enc_finish(ptr %enc)
  call void @rc_dec_init(ptr %dec, ptr @buf, i64 %bytes)
  call void @aaa10_reference(ptr %dec, ptr @b, i64 64, i64 8, i32 1)
  %cmp = call i32 @memcmp(ptr @a, ptr @b, i64 768)
  %ok = icmp eq i32 %cmp, 0
  ret i1 %ok
}

define i32 @main() {
  %first = call i1 @roundtrip(i16 0)
  %second = call i1 @roundtrip(i16 -2)
  %third = call i1 @roundtrip(i16 0)
  %both = and i1 %first, %second
  %ok = and i1 %both, %third
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
