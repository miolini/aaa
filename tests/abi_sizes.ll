; The build prepends the live codec and range structure definitions.
; Force the backend to materialize allocation strides in object data.
@aaa_sizes = constant [9 x i64] [
  i64 ptrtoint (ptr getelementptr (i8, ptr null, i64 1) to i64),
  i64 ptrtoint (ptr getelementptr (i16, ptr null, i64 1) to i64),
  i64 ptrtoint (ptr getelementptr (i32, ptr null, i64 1) to i64),
  i64 ptrtoint (ptr getelementptr (i64, ptr null, i64 1) to i64),
  i64 ptrtoint (ptr getelementptr (ptr, ptr null, i64 1) to i64),
  i64 ptrtoint (ptr getelementptr (%Aaa10StreamHdr, ptr null, i64 1) to i64),
  i64 ptrtoint (ptr getelementptr (%Aaa10FrameHdr, ptr null, i64 1) to i64),
  i64 ptrtoint (ptr getelementptr (%RangeEnc, ptr null, i64 1) to i64),
  i64 ptrtoint (ptr getelementptr (%RangeDec, ptr null, i64 1) to i64)
], section ".aaa_sizes", align 8
