; Same-process snapshot of a committed native predictor. The type comes
; directly from codec.ll. Do not retain thread handles, pointers, input,
; output, entropy scratch or speculative KAN proposals.
declare ptr @malloc(i64)
declare void @free(ptr)
declare i32 @dprintf(i32,ptr,...)
@restored = private constant [40 x i8] c"snapshot %lld %lld %lld %lld %lld %lld\0A\00"
declare double @aaa_cpu_sec()
define internal i64 @micros(double %end,double %start) {
  %dt = fsub double %end,%start
  %us = fmul double %dt,1.000000e+06
  %r = fadd double %us,5.000000e-01
  %time = fptosi double %r to i64
  ret i64 %time
}

define internal ptr @transfer(ptr %blob,ptr %field,i64 %bytes,i1 %save) {
  %dst = select i1 %save,ptr %blob,ptr %field
  %src = select i1 %save,ptr %field,ptr %blob
  call void @llvm.memcpy.p0.p0.i64(ptr %dst,ptr %src,i64 %bytes,i1 false)
  %next = getelementptr i8,ptr %blob,i64 %bytes
  ret ptr %next
}

define internal ptr @state(ptr %ctx,ptr %p0,i1 %save,i64 %n,i64 %tail) {
  %b2 = mul i64 %n,24
  %b1 = mul i64 %n,48
  %b0 = mul i64 %n,128
  %slot17 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 17
  %field17 = load ptr,ptr %slot17
  %p1 = call ptr @transfer(ptr %p0,ptr %field17,i64 %b2,i1 %save)
  %slot19 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 19
  %field19 = load ptr,ptr %slot19
  %p2 = call ptr @transfer(ptr %p1,ptr %field19,i64 %b1,i1 %save)
  %slot21 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 21
  %field21 = load ptr,ptr %slot21
  %p3 = call ptr @transfer(ptr %p2,ptr %field21,i64 %b0,i1 %save)
  %slot29 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 29
  %field29 = load ptr,ptr %slot29
  %p4 = call ptr @transfer(ptr %p3,ptr %field29,i64 8192,i1 %save)
  %slot30 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 30
  %field30 = load ptr,ptr %slot30
  %p5 = call ptr @transfer(ptr %p4,ptr %field30,i64 8192,i1 %save)
  %slot31 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 31
  %field31 = load ptr,ptr %slot31
  %p6 = call ptr @transfer(ptr %p5,ptr %field31,i64 16384,i1 %save)
  %slot32 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 32
  %field32 = load ptr,ptr %slot32
  %p7 = call ptr @transfer(ptr %p6,ptr %field32,i64 16384,i1 %save)
  %slot35 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 35
  %field35 = load ptr,ptr %slot35
  %p8 = call ptr @transfer(ptr %p7,ptr %field35,i64 16384,i1 %save)
  %slot36 = getelementptr %AaaCtx,ptr %ctx,i32 0,i32 36
  %p9 = call ptr @transfer(ptr %p8,ptr %slot36,i64 %tail,i1 %save)
  ret ptr %p9
}

define internal ptr @restore(ptr %old,i64 %ord,i64 %w,i64 %h,i64 %fps,i64 %sr,i64 %ch) {
  %pixels = mul i64 %w,%h
  %n = lshr i64 %pixels,6
  %tail = sub i64 ptrtoint (ptr getelementptr (%AaaCtx,ptr null,i32 0,i32 44) to i64),ptrtoint (ptr getelementptr (%AaaCtx,ptr null,i32 0,i32 36) to i64)
  %video = mul i64 %n,200
  %fixed = add i64 %tail,65536
  %bytes = add i64 %video,%fixed
  %pending = getelementptr %AaaCtx,ptr %old,i32 0,i32 45
  %busy = load i1,ptr %pending
  br i1 %busy,label %error,label %save
save:
  %t0 = call double @aaa_cpu_sec()
  %buf = call ptr @malloc(i64 %bytes)
  %have = icmp ne ptr %buf,null
  br i1 %have,label %capture,label %error
capture:
  %end = getelementptr i8,ptr %buf,i64 %bytes
  %out = call ptr @state(ptr %old,ptr %buf,i1 true,i64 %n,i64 %tail)
  %saved = icmp eq ptr %out,%end
  br i1 %saved,label %allocate,label %release
allocate:
  %t1 = call double @aaa_cpu_sec()
  %fresh = call ptr @aaa_ctx_create(i64 %w,i64 %h,i64 %fps,i64 %sr,i64 %ch,i64 3,i64 0)
  %made = icmp ne ptr %fresh,null
  br i1 %made,label %apply,label %release
apply:
  %t2 = call double @aaa_cpu_sec()
  %used = call ptr @state(ptr %fresh,ptr %buf,i1 false,i64 %n,i64 %tail)
  %full = icmp eq ptr %used,%end
  br i1 %full,label %success,label %reject
success:
  %t3 = call double @aaa_cpu_sec()
  call void @free(ptr %buf)
  call void @aaa_ctx_destroy(ptr %old)
  %t4 = call double @aaa_cpu_sec()
  %write = call i64 @micros(double %t1,double %t0)
  %read = call i64 @micros(double %t3,double %t2)
  %elapsed = call i64 @micros(double %t4,double %t0)
  %traffic = shl i64 %bytes,1
  %printed = call i32 (i32,ptr,...) @dprintf(i32 2,ptr @restored,i64 %ord,i64 %bytes,i64 %traffic,i64 %write,i64 %read,i64 %elapsed)
  ret ptr %fresh
reject:
  call void @aaa_ctx_destroy(ptr %fresh)
  br label %release
release:
  call void @free(ptr %buf)
  br label %error
error:
  ret ptr null
}
