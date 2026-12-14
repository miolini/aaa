; Read a fixed model and complete planar RGB frames. The key covers
; every unquantized latent before the origin or recurrent state moves it.
@stdin = external global ptr
@model = internal global [4096 x float] zeroinitializer, align 16
@line = private constant [44 x i8] c"%lld\09%016llx\09%.9g\09%.9g\09%.9g\09%.9g\09%.9g\09%.9g\0A\00"
declare i64 @fread(ptr,i64,i64,ptr)
declare i32 @feof(ptr)
declare i32 @ferror(ptr)
declare i32 @printf(ptr,...)
declare i32 @atoi(ptr)
declare ptr @malloc(i64)
declare void @free(ptr)
declare void @aaa10_video_enc_strip(ptr,ptr,ptr,ptr,ptr,ptr,ptr,i64,i64,i64,i64)
declare void @aaa10_init_kan(ptr)
declare void @aaa10_pool_summary(ptr,i64,i64,ptr)

define i32 @main(i32 %argc,ptr %argv) {
  %args = icmp eq i32 %argc,3
  br i1 %args,label %parse,label %bad
parse:
  %wp = getelementptr ptr,ptr %argv,i32 1
  %hp = getelementptr ptr,ptr %argv,i32 2
  %wa = load ptr,ptr %wp
  %ha = load ptr,ptr %hp
  %wi = call i32 @atoi(ptr %wa)
  %hi = call i32 @atoi(ptr %ha)
  %wm = sub i32 %wi,1
  %hm = sub i32 %hi,1
  %wok = icmp ult i32 %wm,8192
  %hok = icmp ult i32 %hm,8192
  %dim = or i32 %wi,%hi
  %mod = and i32 %dim,7
  %grid = icmp eq i32 %mod,0
  %both = and i1 %wok,%hok
  %ok = and i1 %both,%grid
  br i1 %ok,label %setup,label %bad
setup:
  %file = load ptr,ptr @stdin
  %sz = call i64 @fread(ptr @model,i64 1,i64 16384,ptr %file)
  call void @aaa10_init_kan(ptr @model)
  %full = icmp eq i64 %sz,16384
  %w = zext i32 %wi to i64
  %h = zext i32 %hi to i64
  %pixels = mul i64 %w,%h
  %rows = lshr i64 %h,3
  %cells = lshr i64 %pixels,6
  %bytes = mul i64 %pixels,3
  %len = mul i64 %cells,200
  %total = add i64 %len,%bytes
  %rgb = call ptr @malloc(i64 %total)
  %alloc = icmp ne ptr %rgb,null
  %ready = and i1 %full,%alloc
  %b = getelementptr i8,ptr %rgb,i64 %pixels
  %r = getelementptr i8,ptr %b,i64 %pixels
  %z2 = getelementptr i8,ptr %r,i64 %pixels
  %s2 = mul i64 %cells,6
  %s1 = mul i64 %cells,12
  %z1 = getelementptr float,ptr %z2,i64 %s2
  %z0 = getelementptr float,ptr %z1,i64 %s1
  %g = alloca [8 x float],align 16
  br i1 %ready,label %read,label %fail
read:
  %frame = phi i64 [0,%setup],[%next,%emit]
  %n = call i64 @fread(ptr %rgb,i64 1,i64 %bytes,ptr %file)
  %frameok = icmp eq i64 %n,%bytes
  br i1 %frameok,label %run,label %finish
run:
  call void @aaa10_video_enc_strip(ptr %rgb,ptr %b,ptr %r,ptr @model,ptr %z2,ptr %z1,ptr %z0,i64 %w,i64 %h,i64 0,i64 %rows)
  call void @aaa10_pool_summary(ptr %z2,i64 %cells,i64 6,ptr %g)
  br label %digest
digest:
  %i = phi i64 [0,%run],[%inc,%digest]
  %key = phi i64 [14695981039346656037,%run],[%hash,%digest]
  %p = getelementptr i8,ptr %z2,i64 %i
  %v = load i64,ptr %p,align 8
  %combined = xor i64 %key,%v
  %hash = mul i64 %combined,1099511628211
  %inc = add i64 %i,8
  %all = icmp eq i64 %inc,%len
  br i1 %all,label %emit,label %digest
emit:
  %f = load <6 x float>,ptr %g,align 16
  %d = fpext <6 x float> %f to <6 x double>
  %d0 = extractelement <6 x double> %d,i32 0
  %d1 = extractelement <6 x double> %d,i32 1
  %d2 = extractelement <6 x double> %d,i32 2
  %d3 = extractelement <6 x double> %d,i32 3
  %d4 = extractelement <6 x double> %d,i32 4
  %d5 = extractelement <6 x double> %d,i32 5
  %out = call i32 (ptr,...) @printf(ptr @line,i64 %frame,i64 %hash,double %d0,double %d1,double %d2,double %d3,double %d4,double %d5)
  %written = icmp sgt i32 %out,0
  %next = add i64 %frame,1
  br i1 %written,label %read,label %fail
finish:
  %empty = icmp eq i64 %n,0
  %some = icmp ugt i64 %frame,0
  %end = call i32 @feof(ptr %file)
  %err = call i32 @ferror(ptr %file)
  %eof = icmp ne i32 %end,0
  %clean = icmp eq i32 %err,0
  %boundary = and i1 %empty,%some
  %readok = and i1 %eof,%clean
  %good = and i1 %boundary,%readok
  call void @free(ptr %rgb)
  %code = select i1 %good,i32 0,i32 1
  ret i32 %code
fail:
  call void @free(ptr %rgb)
  br label %bad
bad:
  ret i32 1
}
