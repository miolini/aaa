; Cross-check the marker initialized by adaptation, consumed by two
; production analysis paths and serialized for the independent inspector.
declare void @aaa10_init_kan(ptr)
declare float @analysis_edge(float, ptr, i64, i1)
declare i64 @write(i32, ptr, i64)
@header = private constant [8 x i32] [i32 842088769, i32 12, i32 1920, i32 1080, i32 30, i32 44100, i32 2, i32 0]
@w = private global [4096 x float] zeroinitializer

define i32 @main(i32 %argc, ptr %argv) {
  call void @aaa10_init_kan(ptr @w)
  %tag = getelementptr float, ptr @w, i64 3455
  %raw = load i32, ptr %tag
  %value = bitcast i32 %raw to float
  %correct = fcmp oeq float %value, -1234.5
  %delta = sub i32 %argc, 2
  %bits = add i32 %raw, %delta
  store i32 %bits, ptr %tag
  store float 0.5, ptr getelementptr (float, ptr @w, i64 3402)
  store float -0.5, ptr getelementptr (float, ptr @w, i64 3427)
  %v = call float @analysis_edge(float 0.25, ptr @w, i64 0, i1 false)
  %a = call float @analysis_edge(float 0.25, ptr @w, i64 0, i1 true)
  %active = icmp eq i32 %delta, 0
  %ev = select i1 %active, float 0.75, float 0.25
  %ea = select i1 %active, float -0.25, float 0.25
  %vok = fcmp oeq float %v, %ev
  %aok = fcmp oeq float %a, %ea
  %both = and i1 %vok, %aok
  %pass = and i1 %both, %correct
  %n = call i64 @write(i32 1, ptr @header, i64 32)
  %m = call i64 @write(i32 1, ptr @w, i64 16384)
  %count = add i64 %n, %m
  %full = icmp eq i64 %count, 16416
  %ok = and i1 %pass, %full
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
