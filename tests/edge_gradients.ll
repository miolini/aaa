; Pass exactly the tagged model from an accepted stream via stdin.
@stdin = external global ptr
@model = internal global [4096 x float] zeroinitializer,align 16
@fmt = private constant [11 x i8] c"%lld\09%.9g\0A\00"
declare i64 @fread(ptr,i64,i64,ptr)
declare i32 @getchar()
declare i32 @printf(ptr,...)
declare float @check_edges(ptr,i64,i64)
declare i64 @inputs()
declare i64 @outputs()
define i32 @main() {
  %in = load ptr,ptr @stdin
  %n = call i64 @fread(ptr @model,i64 1,i64 16384,ptr %in)
  %size = icmp eq i64 %n,16384
  %c = call i32 @getchar()
  %end = icmp eq i32 %c,-1
  %tag = load float,ptr getelementptr(float,ptr @model,i64 3455)
  %active = fcmp oeq float %tag,-1234.5
  %complete = and i1 %size,%end
  %good = and i1 %complete,%active
  br i1 %good,label %check,label %bad
check:
  %a = call i64 @inputs()
  %b = call i64 @outputs()
  %m = mul i64 %a,%b
  %total = mul i64 %m,48
  %err = call float @check_edges(ptr @model,i64 %a,i64 %b)
  %d = fpext float %err to double
  call i32 (ptr,...) @printf(ptr @fmt,i64 %total,double %d)
  %pass = fcmp olt float %err,0x3F50000000000000
  %rc = select i1 %pass,i32 0,i32 1
  ret i32 %rc
bad:
  ret i32 2
}
