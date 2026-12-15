; Compare the independent inference head against the dense training graph.
define i32 @main() {
entry:
  store i64 468,ptr @width
  call void @seed()
  %z = alloca [3 x double]
  %ref = alloca [9 x double]
  %exp = getelementptr double,ptr %ref,i64 6
  %pcm = getelementptr double,ptr %ref,i64 7
  br label %setup
setup:
  %k = phi i64 [0,%entry],[%kn,%setup]
  %axis = udiv i64 %k,9
  %column = urem i64 %k,9
  %base = call i64 @readout_base(i64 %axis,i64 %column)
  %at = add i64 %base,3
  %src = getelementptr double,ptr @theta,i64 %at
  %dst = getelementptr [3 x double],ptr @frozenHead,i64 %k
  call void @llvm.memcpy.p0.p0.i64(ptr %dst,ptr %src,i64 24,i1 false)
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,27
  br i1 %last,label %word,label %setup
word:
  %w = phi i8 [0,%setup],[%next,%advance]
  call void @unpack(i8 %w,ptr %z,double 0.25)
  call void @llvm.memset.p0.i64(ptr %ref,i8 0,i64 72,i1 false)
  call void @layer(i64 108,i64 7,i64 3,i64 6,ptr %z,ptr %ref,ptr null,ptr null,i1 false)
  call void @layer(i64 387,i64 3,i64 3,i64 1,ptr %z,ptr %exp,ptr null,ptr null,i1 false)
  call void @layer(i64 297,i64 2,i64 3,i64 2,ptr %z,ptr %pcm,ptr null,ptr null,i1 false)
  call void @readout(ptr @frozenHead,i8 %w,i64 9)
  br label %loop
loop:
  %i = phi i64 [0,%word],[%inc,%loop]
  %a = call double @value(ptr %ref,i64 %i)
  %b = call double @value(ptr @renderHead,i64 %i)
  %ok = fcmp oeq double %a,%b
  call void @require(i1 %ok)
  %inc = add i64 %i,1
  %end = icmp eq i64 %inc,9
  br i1 %end,label %advance,label %loop
advance:
  %next = add i8 %w,1
  %done = icmp eq i8 %next,27
  br i1 %done,label %pass,label %word
pass:
  ret i32 0
}
