; Host replay of the actual parallel kernels. Reuse all KN41 validation,
; complete plane means, and native file I/O from joint_render.ll.
declare void @kn_prepare(ptr,ptr,i64)
declare void @kn_decode(ptr,ptr,ptr,i64,i64)
declare void @kn_pcm(ptr,ptr,ptr,i64,i64)
declare void @kn_plane(ptr,i64,double,double)
@backendTable = internal global [81 x double] zeroinitializer
@backendRows = internal global [2727 x double] zeroinitializer

define internal void @backend_prepare(ptr %table,i64 %count) {
  %cols = udiv i64 %count,3
  call void @kn_prepare(ptr %table,ptr @backendTable,i64 %cols)
  ret void
}
define internal void @backend_pack(ptr %src,ptr %dst,i64 %channels) {
  %bytes = mul i64 %channels,72
  call void @llvm.memcpy.p0.p0.i64(ptr %dst,ptr %src,i64 %bytes,i1 false)
  ret void
}
define internal void @backend_select(i64 %frame) {
  %row = getelementptr [9 x double],ptr @backendRows,i64 %frame
  call void @llvm.memcpy.p0.p0.i64(ptr @renderHead,ptr %row,i64 72,i1 false)
  ret void
}
define internal void @backend_plane(i64 %n,double %gain,double %shift) {
  call void @kn_plane(ptr @renderPlane,i64 %n,double %gain,double %shift)
  ret void
}
define internal void @backend_wave(ptr %ampTable,i64 %n,i64 %ch) {
  call void @kn_pcm(ptr @renderPlane,ptr %ampTable,ptr @renderHead,i64 %n,i64 %ch)
  ret void
}
