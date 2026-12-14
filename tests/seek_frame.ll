; Private worker for joint-seek. Read one row of the verified snapshot index.
; The decoder owns the complete joint prediction state during replay.
@name = private constant [6 x i8] c"input\00"
@vname = private constant [10 x i8] c"frame.gbr\00"
@aname = private constant [10 x i8] c"frame.pcm\00"
@rb = private constant [3 x i8] c"rb\00"
@wb = private constant [3 x i8] c"wb\00"
@row = private constant [45 x i8] c"%lld %lld %lld %lld %lld %lld %lld %lld %lld\00"
@info = private constant [46 x i8] c"%lld %lld %lld %lld %lld %lld %lld %lld %lld\0A\00"
@packet = internal global [16777216 x i8] zeroinitializer, align 64
@header = internal global [16416 x i8] zeroinitializer, align 64
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare ptr @fopen(ptr,ptr)
declare i32 @fclose(ptr)
declare i32 @ferror(ptr)
declare i32 @fseek(ptr,i64,i32)
declare i64 @ftell(ptr)
declare i64 @fread(ptr,i64,i64,ptr)
declare i64 @fwrite(ptr,i64,i64,ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)
declare ptr @aaa_ctx_create(i64,i64,i64,i64,i64,i64,i64)
declare ptr @aaa_ctx_get_weights(ptr)
declare void @aaa_ctx_destroy(ptr)
declare void @aaa_ctx_swap_ref(ptr)
declare i32 @aaa_decode_frame(ptr,ptr,i64,float)
declare void @aaa_ctx_write_gbr_file(ptr,ptr)
declare i32 @aaa_ctx_get_last_aud_frames(ptr)
declare ptr @aaa_ctx_get_pcm(ptr)

define internal i64 @field(i64 %i) {
  %p = getelementptr i32,ptr @header,i64 %i
  %x = load i32,ptr %p
  %r = zext i32 %x to i64
  ret i64 %r
}
define internal i1 @closed(ptr %f,i64 %expected) {
  %n = call i64 @ftell(ptr %f)
  %e = call i32 @ferror(ptr %f)
  %c = call i32 @fclose(ptr %f)
  %err = or i32 %e,%c
  %ok = icmp eq i32 %err,0
  %size = icmp eq i64 %expected,%n
  %done = and i1 %ok,%size
  ret i1 %done
}

define i32 @main(i32 %argc,ptr %argv) {
entry:
  %targetp = alloca i64
  %offsetp = alloca i64
  %sizep = alloca i64
  %keyp = alloca i64
  %samplesp = alloca i64
  %startp = alloca i64
  %resetp = alloca i64
  %basep = alloca i64
  %originp = alloca i64
  %fields = call i32 (ptr,...) @scanf(ptr @row,ptr %targetp,ptr %offsetp,ptr %sizep,ptr %keyp,ptr %samplesp,ptr %startp,ptr %resetp,ptr %basep,ptr %originp)
  %valid = icmp eq i32 %fields,9
  br i1 %valid,label %open,label %error
open:
  %file = call ptr @fopen(ptr @name,ptr @rb)
  %exists = icmp ne ptr %file,null
  br i1 %exists,label %read,label %error
read:
  %got = call i64 @fread(ptr @header,i64 1,i64 16416,ptr %file)
  %complete = icmp eq i64 %got,16416
  %w = call i64 @field(i64 2)
  %h = call i64 @field(i64 3)
  %fps = call i64 @field(i64 4)
  %sr = call i64 @field(i64 5)
  %ch = call i64 @field(i64 6)
  %count = call i64 @field(i64 7)
  %wm = sub i64 %w,1
  %hm = sub i64 %h,1
  %maxdim = or i64 %wm,%hm
  %small = icmp ult i64 %maxdim,8192
  %dims = or i64 %w,%h
  %low = and i64 %dims,7
  %aligned = icmp eq i64 %low,0
  %shape = and i1 %small,%aligned
  %channels = icmp ule i64 %ch,2
  %clock = icmp eq i64 %fps,30
  %bound = icmp ule i64 %sr,122880
  %sound = and i1 %bound,%channels
  %av = and i1 %shape,%sound
  %fmt = and i1 %av,%clock
  %headerok = and i1 %complete,%fmt
  %target = load i64,ptr %targetp
  %reset = load i64,ptr %resetp
  %base = load i64,ptr %basep
  %before = icmp ule i64 %reset,%target
  %inside = icmp ult i64 %target,%count
  %range = and i1 %before,%inside
  %ready = and i1 %range,%headerok
  br i1 %ready,label %seek,label %error
seek:
  %pos = call i32 @fseek(ptr %file,i64 %base,i32 0)
  %positioned = icmp eq i32 %pos,0
  br i1 %positioned,label %create,label %error
create:
  %initial = call ptr @aaa_ctx_create(i64 %w,i64 %h,i64 %fps,i64 %sr,i64 %ch,i64 3,i64 0)
  %allocated = icmp ne ptr %initial,null
  br i1 %allocated,label %setup,label %error
setup:
  %origin = load i64,ptr %originp
  %use = icmp eq i32 %argc,2
  %sum = add i64 %target,%reset
  %mid = lshr i64 %sum,1
  %wt = call ptr @aaa_ctx_get_weights(ptr %initial)
  %model = getelementptr i8,ptr @header,i64 32
  call void @llvm.memcpy.p0.p0.i64(ptr %wt,ptr %model,i64 16384,i1 false)
  %payload = getelementptr i8,ptr @packet,i64 16
  %length = getelementptr i8,ptr @packet,i64 12
  br label %loop
loop:
  %ctx = phi ptr [%initial,%setup],[%resumed,%resume]
  %i = phi i64 [%reset,%setup],[%next,%resume]
  %cursor = phi i64 [%origin,%setup],[%after,%resume]
  %at = call i64 @ftell(ptr %file)
  %rh = call i64 @fread(ptr @packet,i64 1,i64 16,ptr %file)
  %full = icmp eq i64 %rh,16
  %type = load i8,ptr @packet
  %later = icmp ne i64 %i,%reset
  %expected = zext i1 %later to i8
  %kind = icmp eq i8 %type,%expected
  %pb = load i32,ptr %length
  %fits = icmp ule i32 %pb,16777200
  %known = and i1 %kind,%fits
  %framed = and i1 %full,%known
  br i1 %framed,label %body,label %fail
body:
  %n = zext i32 %pb to i64
  %rp = call i64 @fread(ptr %payload,i64 1,i64 %n,ptr %file)
  %all = icmp eq i64 %rp,%n
  br i1 %all,label %decode,label %fail
decode:
  %len = add i64 %n,16
  %rc = call i32 @aaa_decode_frame(ptr %ctx,ptr @packet,i64 %len,float 0.2)
  %ok = icmp eq i32 %rc,0
  br i1 %ok,label %decoded,label %fail
decoded:
  %count32 = call i32 @aaa_ctx_get_last_aud_frames(ptr %ctx)
  %validCount = zext i32 %count32 to i64
  %after = add i64 %cursor,%validCount
  %hit = icmp eq i64 %i,%target
  br i1 %hit,label %verify,label %advance
advance:
  call void @aaa_ctx_swap_ref(ptr %ctx)
  %middle = icmp eq i64 %i,%mid
  %requested = and i1 %middle,%use
  br i1 %requested,label %checkpoint,label %resume
checkpoint:
  %other = call ptr @restore(ptr %ctx,i64 %i,i64 %w,i64 %h,i64 %fps,i64 %sr,i64 %ch)
  %validctx = icmp ne ptr %other,null
  br i1 %validctx,label %resume,label %fail
resume:
  %resumed = phi ptr [%ctx,%advance],[%other,%checkpoint]
  %next = add i64 %i,1
  br label %loop
verify:
  %offset = load i64,ptr %offsetp
  %size = load i64,ptr %sizep
  %location = icmp eq i64 %offset,%at
  %bytes = icmp eq i64 %size,%len
  %match = and i1 %location,%bytes
  %start = load i64,ptr %startp
  %samples = load i64,ptr %samplesp
  %clockok = icmp eq i64 %start,%cursor
  %spanok = icmp eq i64 %samples,%validCount
  %timed = and i1 %clockok,%spanok
  %consistent = and i1 %timed,%match
  br i1 %consistent,label %output,label %fail
output:
  %vf = call ptr @fopen(ptr @vname,ptr @wb)
  %af = call ptr @fopen(ptr @aname,ptr @wb)
  %vok = icmp ne ptr %vf,null
  %aok = icmp ne ptr %af,null
  %both = and i1 %vok,%aok
  br i1 %both,label %write,label %fail
write:
  call void @aaa_ctx_write_gbr_file(ptr %ctx,ptr %vf)
  %area = mul i64 %w,%h
  %rgb = mul i64 %area,3
  %video = call i1 @closed(ptr %vf,i64 %rgb)
  %pcm = call ptr @aaa_ctx_get_pcm(ptr %ctx)
  %ns = mul i64 %validCount,%ch
  %written = call i64 @fwrite(ptr %pcm,i64 2,i64 %ns,ptr %af)
  %pcmBytes = mul i64 %ns,2
  %audio = call i1 @closed(ptr %af,i64 %pcmBytes)
  %exact = icmp eq i64 %written,%ns
  %saved = and i1 %video,%audio
  %success = and i1 %exact,%saved
  br i1 %success,label %finish,label %fail
finish:
  %report = call i32 (ptr,...) @printf(ptr @info,i64 %target,i64 %reset,i64 %base,i64 %rgb,i64 %pcmBytes,i64 %cursor,i64 %after,i64 %sr,i64 %ch)
  br label %end
fail:
  br label %end
end:
  %status = phi i32 [0,%finish],[1,%fail]
  call void @aaa_ctx_destroy(ptr %ctx)
  %close = call i32 @fclose(ptr %file)
  ret i32 %status
error:
  ret i32 1
}
