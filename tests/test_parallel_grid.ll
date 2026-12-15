@prevGrid = internal global [360 x float] zeroinitializer
@curGrid = internal global [360 x float] zeroinitializer
@gridNet = internal global [36 x float] zeroinitializer
@gridRef = internal global [1330 x float] zeroinitializer
@gridOut = internal global [1330 x float] zeroinitializer
declare i32 @memcmp(ptr,ptr,i64)
declare void @exit(i32) noreturn
declare void @llvm.memset.p0.i64(ptr,i8,i64,i1 immarg)
declare void @aaa_field_grid(ptr,ptr,ptr,ptr,i64,i64,i64,i64,i64,i64,float,float,float,float,float)
declare void @parallel_grid(ptr,ptr,ptr,ptr,i64,i64,i64,i64,i64,i64,float,float,float,float,float)
define internal void @grid(i64 %ch,float %t,i64 %start) {
  call void @llvm.memset.p0.i64(ptr @gridRef,i8 -1,i64 5320,i1 false)
  call void @llvm.memset.p0.i64(ptr @gridOut,i8 -1,i64 5320,i1 false)
  call void @aaa_field_grid(ptr @prevGrid,ptr @curGrid,ptr @gridRef,ptr @gridNet,i64 10,i64 6,i64 %ch,i64 17,i64 %start,i64 13,float 0.625,float 0.5,float %t,float -0.75,float 1.25)
  call void @parallel_grid(ptr @prevGrid,ptr @curGrid,ptr @gridOut,ptr @gridNet,i64 10,i64 6,i64 %ch,i64 17,i64 %start,i64 13,float 0.625,float 0.5,float %t,float -0.75,float 1.25)
  %cmp = call i32 @memcmp(ptr @gridOut,ptr @gridRef,i64 5320)
  %ok = icmp eq i32 %cmp,0
  br i1 %ok,label %pass,label %fail
fail:
  call void @exit(i32 1)
  unreachable
pass:
  ret void
}
define i32 @main() {
entry:
  br label %fill
fill:
  %i = phi i64 [0,%entry],[%next,%advance]
  %v = urem i64 %i,31
  %s = sub i64 %v,14
  %x = sitofp i64 %s to float
  %y = fmul float %x,-0.25
  %p = getelementptr float,ptr @prevGrid,i64 %i
  %q = getelementptr float,ptr @curGrid,i64 %i
  store float %x,ptr %p
  store float %y,ptr %q
  %early = icmp ult i64 %i,36
  br i1 %early,label %seed,label %advance
seed:
  %a = getelementptr float,ptr @gridNet,i64 %i
  %w = fmul float %x,0.03125
  store float %w,ptr %a
  br label %advance
advance:
  %next = add i64 %i,1
  %end = icmp eq i64 %next,360
  br i1 %end,label %check,label %fill
check:
  call void @grid(i64 6,float 0.0,i64 0)
  call void @grid(i64 6,float 0.375,i64 0)
  call void @grid(i64 6,float 1.0,i64 0)
  call void @grid(i64 3,float 0.25,i64 2)
  call void @grid(i64 2,float 0.75,i64 1)
  ret i32 0
}
