; Worst case zero progress. Drive the range primitives at both probability
; extremes. Deliberately avoid relying on the optimizer learning a prior.
@zero_wire = internal global [2100000 x i8] zeroinitializer,align 16
declare i32 @printf(ptr,...)
@row_zero = internal constant [31 x i8] c"p0=%u bytes=%llu max_gap=%llu\0A\00"

define internal void @stress_zero(i32 %p) {
entry:
  %enc = alloca %RangeEnc,align 16
  %dec = alloca %RangeDec,align 16
  call void @rc_enc_init(ptr %enc,ptr @zero_wire,i64 2100000)
  br label %encode
encode:
  %i = phi i64 [0,%entry],[%ni,%encode]
  call void @rc_enc_bit_neural(ptr %enc,i32 %p,i32 0)
  %ni = add i64 %i,1
  %end = icmp eq i64 %ni,2097152
  br i1 %end,label %start,label %encode
start:
  %size = call i64 @rc_enc_finish(ptr %enc)
  %fit = icmp ult i64 %size,2100000
  call void @require(i1 %fit)
  %bound = call i1 @progress_bound(i64 %size,i64 262144)
  call void @require(i1 %bound)
  call void @rc_dec_init(ptr %dec,ptr @zero_wire,i64 %size)
  %cursor = getelementptr %RangeDec,ptr %dec,i32 0,i32 1
  br label %decode
decode:
  %j = phi i64 [0,%start],[%nj,%decode]
  %prev = phi i64 [5,%start],[%pos,%decode]
  %gap = phi i64 [0,%start],[%next,%decode]
  %max = phi i64 [0,%start],[%hi,%decode]
  %v = call i32 @rc_dec_bit_neural(ptr %dec,i32 %p)
  %zero = icmp eq i32 %v,0
  call void @require(i1 %zero)
  %pos = load i64,ptr %cursor
  %same = icmp eq i64 %prev,%pos
  %inc = add i64 %gap,1
  %next = select i1 %same,i64 %inc,i64 0
  %bounded = icmp ult i64 %next,32768
  call void @require(i1 %bounded)
  %larger = icmp ugt i64 %next,%max
  %hi = select i1 %larger,i64 %next,i64 %max
  %nj = add i64 %j,1
  %done = icmp eq i64 %nj,2097152
  br i1 %done,label %finish,label %decode
finish:
  %exact = icmp eq i64 %pos,%size
  call void @require(i1 %exact)
  call i32 (ptr,...) @printf(ptr @row_zero,i32 %p,i64 %size,i64 %hi)
  ret void
}

define i32 @main(i32 %argc,ptr %args) {
  %generate = icmp eq i32 %argc,2
  br i1 %generate,label %forge,label %check
forge:
  ; Valid checksum and maximum legal expansion but no normalization bytes.
  store i32 808464709,ptr @zero_wire
  %len = getelementptr i8,ptr @zero_wire,i64 4
  store i32 16777216,ptr %len
  %hash = call i32 @aaa_checksum32(ptr @zero_wire,i64 13)
  %trailer = getelementptr i8,ptr @zero_wire,i64 13
  store i32 %hash,ptr %trailer,align 1
  %file = call ptr @open(ptr %args,i64 1,ptr @wb)
  call void @write_exact(ptr %file,ptr @zero_wire,i64 17)
  call void @finish(ptr %file,i1 false)
  ret i32 0
check:
  %tiny = call i1 @progress_bound(i64 4,i64 1)
  %impossible = call i1 @progress_bound(i64 5,i64 4096)
  %empty = call i1 @progress_bound(i64 5,i64 0)
  %huge = call i1 @progress_bound(i64 6,i64 -1)
  %a = or i1 %tiny,%impossible
  %b = or i1 %empty,%huge
  %c = or i1 %a,%b
  %ok = xor i1 %c,true
  call void @require(i1 %ok)
  %before = call i1 @progress_bound(i64 5,i64 4095)
  %after = call i1 @progress_bound(i64 6,i64 4096)
  %both = and i1 %before,%after
  call void @require(i1 %both)
  call void @stress_zero(i32 1)
  call void @stress_zero(i32 2048)
  call void @stress_zero(i32 4095)
  ret i32 0
}
