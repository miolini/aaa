; Optional client cap on the exact extra sampling arena, including temporal
; history. Dimensions are validated before callers compute the byte count.
@query_env = private constant [16 x i8] c"AAA_QUERY_BYTES\00"
declare ptr @getenv(ptr)
define private i1 @query_budget(i64 %bytes, i1 %custom) {
entry:
  br i1 %custom, label %lookup, label %accept
lookup:
  %p = call ptr @getenv(ptr @query_env)
  %unset = icmp eq ptr %p, null
  br i1 %unset, label %accept, label %scan
scan:
  %addr = phi ptr [ %p, %lookup ], [ %next, %add ]
  %value = phi i64 [ 0, %lookup ], [ %sum, %add ]
  %ch = load i8, ptr %addr
  %end = icmp eq i8 %ch, 0
  br i1 %end, label %compare, label %digit
digit:
  %u = sub i8 %ch, 48
  %decimal = icmp ult i8 %u, 10
  %d = zext i8 %u to i64
  %room = sub i64 9223372036854775807, %d
  %threshold = udiv i64 %room, 10
  %fits = icmp ule i64 %value, %threshold
  %ok = and i1 %fits, %decimal
  br i1 %ok, label %add, label %deny
add:
  %ten = mul i64 %value, 10
  %sum = add i64 %ten, %d
  %next = getelementptr i8, ptr %addr, i64 1
  br label %scan
compare:
  %enough = icmp uge i64 %value, %bytes
  ret i1 %enough
deny:
  ret i1 false
accept:
  ret i1 true
}
