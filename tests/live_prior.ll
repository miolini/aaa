; Linked only into the private native research binary. Caller provides
; 64 bytes of range state and three contiguous 19 float KAN networks.
declare i32 @prior_spline(ptr, i32, i32, i32)
declare void @rc_enc_bit_neural(ptr, i32, i32)
declare i32 @rc_dec_bit_neural(ptr, i32)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)

define void @reset_edges(ptr %rc) {
  %p = getelementptr i8, ptr %rc, i64 64
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 228, i1 false)
  ret void
}

; -1 identifies the occupancy decision. Depth 0 and positive depths
; use independent corrections to the neural continuation logits.
define i32 @live_bit(ptr %rc, i32 %base, i32 %depth, i32 %value) {
  %token = icmp slt i32 %depth, 0
  %first = icmp eq i32 %depth, 0
  %tail = select i1 %first, i64 140, i64 216
  %offset = select i1 %token, i64 64, i64 %tail
  %s = getelementptr i8, ptr %rc, i64 %offset
  %prob = call i32 @prior_spline(ptr %s, i32 %base, i32 -1, i32 0)
  %reading = icmp slt i32 %value, 0
  br i1 %reading, label %read, label %write
read:
  %decoded = call i32 @rc_dec_bit_neural(ptr %rc, i32 %prob)
  br label %learn
write:
  call void @rc_enc_bit_neural(ptr %rc, i32 %prob, i32 %value)
  br label %learn
learn:
  %bit = phi i32 [%decoded, %read], [%value, %write]
  call i32 @prior_spline(ptr %s, i32 %base, i32 %bit, i32 %prob)
  ret i32 %bit
}
