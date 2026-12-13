; The build prepends the actual container types. These constants exercise
; all three serialized field widths and the checkpoint float convention.
@prefix = constant %Aaa10StreamHdr {i32 842088769, i32 12, i32 1920, i32 1080, i32 30, i32 44100, i32 2, i32 303}, section ".aaa_prefix"
@packet = constant %Aaa10FrameHdr {i8 1, i8 96, i16 4660, i16 22136, i16 0, i32 16909060, i32 84281096}, section ".aaa_packet"
@marker = constant float -1234.5, section ".aaa_marker"
