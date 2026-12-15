; Research interchange for the three trit mode 83 model, little endian.
; One record per frame. All three color planes and every PCM channel
; use the same word. No reference samples or measured means are stored.
@exportPath = private constant [11 x i8] c"JOINT_FILE\00"
@writeBin = private constant [3 x i8] c"wb\00"
@modelHeader = internal global [4 x i32] [i32 825511499,i32 0,i32 0,i32 0]
@extent16 = internal global [303 x i16] zeroinitializer
declare i64 @fwrite(ptr,i64,i64,ptr)

define internal void @put_data(ptr %file,ptr %p,i64 %n) {
  %written = call i64 @fwrite(ptr %p,i64 1,i64 %n,ptr %file)
  %ok = icmp eq i64 %written,%n
  br i1 %ok,label %pass,label %fail
pass:
  ret void
fail:
  call void @exit(i32 1)
  unreachable
}

; Decoder edge order: RGB offsets, contrast, shared exposure, waveform gains.
define internal i64 @readout_base(i64 %axis,i64 %out) {
  %d = mul i64 %axis,63
  %j = mul i64 %out,9
  %a = add i64 %d,%j
  %rgb = add i64 %a,108
  %e = mul i64 %axis,27
  %light = add i64 %e,387
  %s = mul i64 %axis,18
  %b = add i64 %s,%j
  %pcm = add i64 %b,234
  %tone = icmp eq i64 %out,6
  %extra = select i1 %tone,i64 %light,i64 %pcm
  %color = icmp ult i64 %out,6
  %base = select i1 %color,i64 %rgb,i64 %extra
  ret i64 %base
}

define internal void @export_model(i64 %mode,i64 %n) {
entry:
  %name = call ptr @getenv(ptr @exportPath)
  %set = icmp ne ptr %name,null
  br i1 %set,label %check,label %done
check:
  %supported = icmp eq i64 %mode,83
  br i1 %supported,label %open,label %fail
open:
  call void @model_distinct(ptr %name,ptr null)
  %has = load i64,ptr @channels
  %haveAudio = icmp ne i64 %has,0
  br i1 %haveAudio,label %check_audio,label %start_write
check_audio:
  %ref = call ptr @getenv(ptr @refName)
  %dec = call ptr @getenv(ptr @decName)
  call void @model_distinct(ptr %name,ptr %ref)
  call void @model_distinct(ptr %name,ptr %dec)
  br label %start_write
start_write:
  %file = call ptr @fopen(ptr %name,ptr @writeBin)
  %ok = icmp ne ptr %file,null
  br i1 %ok,label %header,label %fail
header:
  %ch = load i64,ptr @channels
  %area = call double @value(ptr @rows,i64 6)
  %pixels = fptoui double %area to i32
  %frames = trunc i64 %n to i32
  %channels = trunc i64 %ch to i32
  store i32 %pixels,ptr getelementptr (i32,ptr @modelHeader,i64 1)
  store i32 %frames,ptr getelementptr (i32,ptr @modelHeader,i64 2)
  store i32 %channels,ptr getelementptr (i32,ptr @modelHeader,i64 3)
  call void @put_data(ptr %file,ptr @modelHeader,i64 16)
  %cols = add i64 %ch,7
  %edges = mul i64 %cols,3
  br label %edge
edge:
  %k = phi i64 [0,%header],[%kn,%edge]
  %axis = udiv i64 %k,%cols
  %out = urem i64 %k,%cols
  %first = call i64 @readout_base(i64 %axis,i64 %out)
  %start = add i64 %first,3
  %p = getelementptr double,ptr @theta,i64 %start
  call void @put_data(ptr %file,ptr %p,i64 24)
  %kn = add i64 %k,1
  %last = icmp eq i64 %kn,%edges
  br i1 %last,label %audio,label %edge
audio:
  %size = mul i64 %ch,72
  call void @put_data(ptr %file,ptr getelementptr (double,ptr @theta,i64 351),i64 %size)
  br label %counts
counts:
  %i = phi i64 [0,%audio],[%next,%counts]
  %row = getelementptr [58 x double],ptr @rows,i64 %i
  %samples = call double @value(ptr %row,i64 1)
  %num = fptoui double %samples to i16
  %q = getelementptr i16,ptr @extent16,i64 %i
  store i16 %num,ptr %q
  %next = add i64 %i,1
  %end = icmp eq i64 %next,%n
  br i1 %end,label %write,label %counts
write:
  %bytes = mul i64 %n,2
  call void @put_data(ptr %file,ptr @extent16,i64 %bytes)
  call void @put_data(ptr %file,ptr @words,i64 %n)
  %status = call i32 @fclose(ptr %file)
  %closed = icmp eq i32 %status,0
  br i1 %closed,label %done,label %fail
done:
  ret void
fail:
  call void @exit(i32 1)
  unreachable
}
