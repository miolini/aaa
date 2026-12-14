; Exact full plane sums. x is reconstructed, y is source.
; a and b are the next color plane, p and q the preceding frame.
; Even fourth powers fit in i64 for the native geometry limit.
@moments = private constant [91 x i8] c"%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\0A\00"
define private i1 @measure(ptr %src,ptr %rec,ptr %prev,ptr %past,i64 %n,i64 %frame,i64 %channel) {
entry:
  %last = icmp eq i64 %channel,2
  %twice = mul i64 %n,-2
  %shift = select i1 %last,i64 %twice,i64 %n
  %neighbor = getelementptr i8,ptr %rec,i64 %shift
  %label = getelementptr i8,ptr %src,i64 %shift
  br label %pixel
pixel:
  %i = phi i64 [0,%entry],[%next,%pixel]
  %accx = phi i64 [0,%entry],[%newx,%pixel]
  %accy = phi i64 [0,%entry],[%newy,%pixel]
  %accxx = phi i64 [0,%entry],[%newxx,%pixel]
  %accyy = phi i64 [0,%entry],[%newyy,%pixel]
  %accxy = phi i64 [0,%entry],[%newxy,%pixel]
  %accxa = phi i64 [0,%entry],[%newxa,%pixel]
  %accyb = phi i64 [0,%entry],[%newyb,%pixel]
  %accxxx = phi i64 [0,%entry],[%newxxx,%pixel]
  %accyyy = phi i64 [0,%entry],[%newyyy,%pixel]
  %accxp = phi i64 [0,%entry],[%newxp,%pixel]
  %accyq = phi i64 [0,%entry],[%newyq,%pixel]
  %accxxy = phi i64 [0,%entry],[%newxxy,%pixel]
  %accxyy = phi i64 [0,%entry],[%newxyy,%pixel]
  %accxxxx = phi i64 [0,%entry],[%newxxxx,%pixel]
  %accyyyy = phi i64 [0,%entry],[%newyyyy,%pixel]
  %ptrx = getelementptr i8,ptr %rec,i64 %i
  %bytex = load i8,ptr %ptrx
  %x = zext i8 %bytex to i64
  %ptry = getelementptr i8,ptr %src,i64 %i
  %bytey = load i8,ptr %ptry
  %y = zext i8 %bytey to i64
  %ptra = getelementptr i8,ptr %neighbor,i64 %i
  %bytea = load i8,ptr %ptra
  %a = zext i8 %bytea to i64
  %ptrb = getelementptr i8,ptr %label,i64 %i
  %byteb = load i8,ptr %ptrb
  %b = zext i8 %byteb to i64
  %ptrp = getelementptr i8,ptr %past,i64 %i
  %bytep = load i8,ptr %ptrp
  %p = zext i8 %bytep to i64
  %ptrq = getelementptr i8,ptr %prev,i64 %i
  %byteq = load i8,ptr %ptrq
  %q = zext i8 %byteq to i64
  %xx = mul i64 %x,%x
  %yy = mul i64 %y,%y
  %xy = mul i64 %x,%y
  %xa = mul i64 %x,%a
  %yb = mul i64 %y,%b
  %xxx = mul i64 %xx,%x
  %yyy = mul i64 %yy,%y
  %xp = mul i64 %x,%p
  %yq = mul i64 %y,%q
  %xxy = mul i64 %xx,%y
  %xyy = mul i64 %xy,%y
  %xxxx = mul i64 %xxx,%x
  %yyyy = mul i64 %yyy,%y
  %newx = add i64 %accx,%x
  %newy = add i64 %accy,%y
  %newxx = add i64 %accxx,%xx
  %newyy = add i64 %accyy,%yy
  %newxy = add i64 %accxy,%xy
  %newxa = add i64 %accxa,%xa
  %newyb = add i64 %accyb,%yb
  %newxxx = add i64 %accxxx,%xxx
  %newyyy = add i64 %accyyy,%yyy
  %newxp = add i64 %accxp,%xp
  %newyq = add i64 %accyq,%yq
  %newxxy = add i64 %accxxy,%xxy
  %newxyy = add i64 %accxyy,%xyy
  %newxxxx = add i64 %accxxxx,%xxxx
  %newyyyy = add i64 %accyyyy,%yyyy
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%n
  br i1 %done,label %end,label %pixel
end:
  %wrote = call i32 (ptr,...) @printf(ptr @moments,i64 %frame,i64 %channel,i64 %n,i64 %newx,i64 %newy,i64 %newxx,i64 %newyy,i64 %newxy,i64 %newxa,i64 %newyb,i64 %newxxx,i64 %newyyy,i64 %newxp,i64 %newyq,i64 %newxxy,i64 %newxyy,i64 %newxxxx,i64 %newyyyy)
  %ok = icmp sgt i32 %wrote,0
  ret i1 %ok
}
