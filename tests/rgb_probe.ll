; Full native GBR planes, paired with a second stream or the source itself.
; Arguments: width height frames reference [reconstruction]. No frame sampling.
; Emit frame, plane, source sum, output sum, absolute error sum, source and
; output rail counts, temporal absolute difference, spatial variation, dark
; and bright source counts. Frame zero has no temporal predecessor.
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @fgetc(ptr)
declare i32 @ferror(ptr)
declare i32 @fclose(ptr)
declare i32 @printf(ptr, ...)
declare i32 @fflush(ptr)
declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i64 @strtol(ptr, ptr, i32)
declare i32 @llvm.abs.i32(i32, i1 immarg)
@mode = private constant [3 x i8] c"rb\00"
@row = private constant [56 x i8] c"%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\09%lld\0A\00"

define private i64 @positive(ptr %argv, i64 %idx) {
  %p = getelementptr ptr, ptr %argv, i64 %idx
  %s = load ptr, ptr %p
  %stop = alloca ptr
  %v = call i64 @strtol(ptr %s, ptr %stop, i32 10)
  %end = load ptr, ptr %stop
  %tail = load i8, ptr %end
  %clean = icmp eq i8 %tail, 0
  %ok = icmp sgt i64 %v, 0
  %valid = and i1 %clean, %ok
  %result = select i1 %valid, i64 %v, i64 0
  ret i64 %result
}

define private i1 @exact_end(ptr %fp) {
  %tail = call i32 @fgetc(ptr %fp)
  %err = call i32 @ferror(ptr %fp)
  %eof = icmp slt i32 %tail, 0
  %clean = icmp eq i32 %err, 0
  %ok = and i1 %eof, %clean
  ret i1 %ok
}

; Accumulate only valid neighbors, never wrapping a scanline.
define private i64 @variation(ptr %src, i64 %w, i64 %n) {
entry:
  br label %vertical
vertical:
  %j = phi i64 [%w, %entry], [%next, %vertical]
  %sum = phi i64 [0, %entry], [%total, %vertical]
  %above = sub i64 %j, %w
  %p = getelementptr i8, ptr %src, i64 %j
  %q = getelementptr i8, ptr %src, i64 %above
  %a = load i8, ptr %p
  %b = load i8, ptr %q
  %x = zext i8 %a to i32
  %y = zext i8 %b to i32
  %d = sub i32 %x, %y
  %v = call i32 @llvm.abs.i32(i32 %d, i1 false)
  %inc = zext i32 %v to i64
  %total = add i64 %sum, %inc
  %next = add i64 %j, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %row, label %vertical
row:
  %base = phi i64 [0, %vertical], [%end, %advance]
  %start = phi i64 [%total, %vertical], [%full, %advance]
  %end = add i64 %base, %w
  br label %horizontal
horizontal:
  %k = phi i64 [%base, %row], [%right, %horizontal]
  %part = phi i64 [%start, %row], [%full, %horizontal]
  %right = add i64 %k, 1
  %l = getelementptr i8, ptr %src, i64 %k
  %r = getelementptr i8, ptr %src, i64 %right
  %u = load i8, ptr %l
  %t = load i8, ptr %r
  %a1 = zext i8 %u to i32
  %b1 = zext i8 %t to i32
  %d1 = sub i32 %a1, %b1
  %v1 = call i32 @llvm.abs.i32(i32 %d1, i1 false)
  %inc1 = zext i32 %v1 to i64
  %full = add i64 %part, %inc1
  %after = add i64 %right, 1
  %last = icmp eq i64 %after, %end
  br i1 %last, label %advance, label %horizontal
advance:
  %stop = icmp eq i64 %end, %n
  br i1 %stop, label %return, label %row
return:
  ret i64 %full
}

define private i1 @measure(ptr %ref, ptr %rec, ptr %prev, i64 %n, i64 %w, i64 %frame, i64 %channel) {
entry:
  %spatial = call i64 @variation(ptr %ref, i64 %w, i64 %n)
  br label %pixel
pixel:
  %i = phi i64 [0, %entry], [%next, %pixel]
  %s = phi i64 [0, %entry], [%sn, %pixel]
  %o = phi i64 [0, %entry], [%on, %pixel]
  %err = phi i64 [0, %entry], [%en, %pixel]
  %sat = phi i64 [0, %entry], [%an, %pixel]
  %osat = phi i64 [0, %entry], [%bn, %pixel]
  %motion = phi i64 [0, %entry], [%mn, %pixel]
  %dark = phi i64 [0, %entry], [%dn, %pixel]
  %light = phi i64 [0, %entry], [%ln, %pixel]
  %p = getelementptr i8, ptr %ref, i64 %i
  %q = getelementptr i8, ptr %rec, i64 %i
  %r = getelementptr i8, ptr %prev, i64 %i
  %a = load i8, ptr %p
  %b = load i8, ptr %q
  %c = load i8, ptr %r
  %x = zext i8 %a to i32
  %y = zext i8 %b to i32
  %z = zext i8 %c to i32
  %d = sub i32 %x, %y
  %m = sub i32 %x, %z
  %ad = call i32 @llvm.abs.i32(i32 %d, i1 false)
  %am = call i32 @llvm.abs.i32(i32 %m, i1 false)
  %s1 = zext i8 %a to i64
  %o1 = zext i8 %b to i64
  %e1 = zext i32 %ad to i64
  %m1 = zext i32 %am to i64
  %ai = add i8 %a, 1
  %bi = add i8 %b, 1
  %sa = icmp ult i8 %ai, 2
  %sb = icmp ult i8 %bi, 2
  %da = icmp ult i8 %a, 32
  %la = icmp uge i8 %a, 224
  %a1 = zext i1 %sa to i64
  %b1 = zext i1 %sb to i64
  %d1 = zext i1 %da to i64
  %l1 = zext i1 %la to i64
  %sn = add i64 %s, %s1
  %on = add i64 %o, %o1
  %en = add i64 %err, %e1
  %an = add i64 %sat, %a1
  %bn = add i64 %osat, %b1
  %mn = add i64 %motion, %m1
  %dn = add i64 %dark, %d1
  %ln = add i64 %light, %l1
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %report, label %pixel
report:
  %first = icmp eq i64 %frame, 0
  %temporal = select i1 %first, i64 0, i64 %mn
  %written = call i32 (ptr, ...) @printf(ptr @row, i64 %frame, i64 %channel, i64 %sn, i64 %on, i64 %en, i64 %an, i64 %bn, i64 %temporal, i64 %spatial, i64 %dn, i64 %ln)
  %ok = icmp sgt i32 %written, 0
  ret i1 %ok
}

define private i1 @scan(ptr %f, ptr %g, ptr %mem, i64 %w, i64 %n, i64 %frames) {
entry:
  %size = mul i64 %n, 3
  %second = getelementptr i8, ptr %mem, i64 %size
  %other = getelementptr i8, ptr %second, i64 %size
  %pair = icmp ne ptr %g, null
  br label %read
read:
  %j = phi i64 [0, %entry], [%next, %advance]
  %buf = phi ptr [%mem, %entry], [%old, %advance]
  %old = phi ptr [%second, %entry], [%buf, %advance]
  %got = call i64 @fread(ptr %buf, i64 1, i64 %size, ptr %f)
  %valid = icmp eq i64 %got, %size
  br i1 %valid, label %choose, label %fail
choose:
  br i1 %pair, label %read_pair, label %plane
read_pair:
  %got2 = call i64 @fread(ptr %other, i64 1, i64 %size, ptr %g)
  %valid2 = icmp eq i64 %got2, %size
  br i1 %valid2, label %plane, label %fail
plane:
  %c = phi i64 [0, %choose], [0, %read_pair], [%inc, %more]
  %offset = mul i64 %c, %n
  %src = getelementptr i8, ptr %buf, i64 %offset
  %prev = getelementptr i8, ptr %old, i64 %offset
  %output = getelementptr i8, ptr %other, i64 %offset
  %rec = select i1 %pair, ptr %output, ptr %src
  %ok = call i1 @measure(ptr %src, ptr %rec, ptr %prev, i64 %n, i64 %w, i64 %j, i64 %c)
  br i1 %ok, label %more, label %fail
more:
  %inc = add i64 %c, 1
  %last = icmp eq i64 %inc, 3
  br i1 %last, label %advance, label %plane
advance:
  %next = add i64 %j, 1
  %done = icmp eq i64 %next, %frames
  br i1 %done, label %end, label %read
end:
  %complete = call i1 @exact_end(ptr %f)
  br i1 %pair, label %end_pair, label %single
end_pair:
  %complete2 = call i1 @exact_end(ptr %g)
  %both = and i1 %complete, %complete2
  ret i1 %both
single:
  ret i1 %complete
fail:
  ret i1 false
}

define i32 @main(i32 %argc, ptr %argv) {
entry:
  %a = icmp eq i32 %argc, 5
  %b = icmp eq i32 %argc, 6
  %args = or i1 %a, %b
  br i1 %args, label %parse, label %bad
parse:
  %w = call i64 @positive(ptr %argv, i64 1)
  %h = call i64 @positive(ptr %argv, i64 2)
  %frames = call i64 @positive(ptr %argv, i64 3)
  %wm = sub i64 %w, 2
  %hm = sub i64 %h, 2
  %width = icmp ule i64 %wm, 16382
  %height = icmp ule i64 %hm, 16382
  %dims = and i1 %width, %height
  %count = icmp ne i64 %frames, 0
  %valid = and i1 %dims, %count
  br i1 %valid, label %source, label %bad
source:
  %ptr = getelementptr ptr, ptr %argv, i64 4
  %name = load ptr, ptr %ptr
  %f = call ptr @fopen(ptr %name, ptr @mode)
  %exists = icmp ne ptr %f, null
  br i1 %exists, label %open, label %bad
open:
  br i1 %b, label %paired, label %run
paired:
  %ptr2 = getelementptr ptr, ptr %argv, i64 5
  %name2 = load ptr, ptr %ptr2
  %g = call ptr @fopen(ptr %name2, ptr @mode)
  %found = icmp ne ptr %g, null
  br i1 %found, label %run, label %missing
run:
  %file = phi ptr [null, %open], [%g, %paired]
  %n = mul i64 %w, %h
  %mem = call ptr @calloc(i64 %n, i64 9)
  %allocated = icmp ne ptr %mem, null
  br i1 %allocated, label %measure, label %close
measure:
  %ok = call i1 @scan(ptr %f, ptr %file, ptr %mem, i64 %w, i64 %n, i64 %frames)
  call void @free(ptr %mem)
  br label %close
close:
  %success = phi i1 [false, %run], [%ok, %measure]
  br i1 %b, label %other, label %finish
other:
  %rc = call i32 @fclose(ptr %file)
  br label %finish
finish:
  %rc2 = call i32 @fclose(ptr %f)
  %flush = call i32 @fflush(ptr null)
  %clean = icmp eq i32 %flush, 0
  %passed = and i1 %success, %clean
  %status = select i1 %passed, i32 0, i32 1
  ret i32 %status
missing:
  %ignored = call i32 @fclose(ptr %f)
  br label %bad
bad:
  ret i32 1
}
