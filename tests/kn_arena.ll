; Host side accounting for the parallel optimizer. One serialized ledger
; per device holds live and peak payload bytes. Driver overhead is excluded.
; The owner is a null initialized pointer slot. Callbacks follow the
; hipMalloc / hipFree ABI. No pointer dereference on the host.
%KNArena = type { [4 x [4096 x float]], [4 x [4096 x float]], [64 x i32] }

define i64 @kn_bytes() {
  ret i64 ptrtoint (ptr getelementptr (%KNArena,ptr null,i64 1) to i64)
}
define i32 @kn_acquire(ptr %owner,ptr %ledger,ptr %alloc) {
entry:
  %candidate = alloca ptr
  store ptr null,ptr %candidate
  %old = load ptr,ptr %owner
  %empty = icmp eq ptr %old,null
  %bytes = call i64 @kn_bytes()
  %live = load i64,ptr %ledger
  %sum = add i64 %live,%bytes
  %fits = icmp uge i64 %sum,%live
  %ok = and i1 %empty,%fits
  br i1 %ok,label %request,label %invalid
request:
  %rc = call i32 %alloc(ptr %candidate,i64 %bytes)
  %good = icmp eq i32 %rc,0
  br i1 %good,label %check,label %error
check:
  %p = load ptr,ptr %candidate
  %valid = icmp ne ptr %p,null
  br i1 %valid,label %record,label %invalid
record:
  %high = getelementptr i64,ptr %ledger,i64 1
  %peak = load i64,ptr %high
  %larger = icmp ugt i64 %sum,%peak
  %new = select i1 %larger,i64 %sum,i64 %peak
  store i64 %new,ptr %high
  store i64 %sum,ptr %ledger
  store ptr %p,ptr %owner
  ret i32 0
error:
  ret i32 %rc
invalid:
  ret i32 -1
}
define i32 @kn_release(ptr %owner,ptr %ledger,ptr %dealloc) {
entry:
  %p = load ptr,ptr %owner
  %empty = icmp eq ptr %p,null
  br i1 %empty,label %done,label %check
check:
  %bytes = call i64 @kn_bytes()
  %live = load i64,ptr %ledger
  %fits = icmp uge i64 %live,%bytes
  br i1 %fits,label %free,label %invalid
free:
  %rc = call i32 %dealloc(ptr %p)
  %good = icmp eq i32 %rc,0
  br i1 %good,label %record,label %error
record:
  %left = sub i64 %live,%bytes
  store i64 %left,ptr %ledger
  store ptr null,ptr %owner
  br label %done
done:
  ret i32 0
error:
  ret i32 %rc
invalid:
  ret i32 -1
}

; Replace an idle arena only after the new allocation and initialization
; have succeeded. A failed rollback leaves a recoverable staging owner.
define i32 @kn_replace(ptr %live,ptr %staging,ptr %ledger,ptr %alloc,ptr %init,ptr %free) {
entry:
  %alias = icmp eq ptr %live,%staging
  br i1 %alias,label %bad,label %prepare
prepare:
  %rc = call i32 @kn_acquire(ptr %staging,ptr %ledger,ptr %alloc)
  %ok = icmp eq i32 %rc,0
  br i1 %ok,label %init_new,label %failed
init_new:
  %candidate = load ptr,ptr %staging
  %n = call i64 @kn_bytes()
  %status = call i32 %init(ptr %candidate,i32 0,i64 %n)
  %ready = icmp eq i32 %status,0
  br i1 %ready,label %retire,label %rollback
retire:
  %old = call i32 @kn_release(ptr %live,ptr %ledger,ptr %free)
  %released = icmp eq i32 %old,0
  br i1 %released,label %commit,label %rollback
commit:
  store ptr %candidate,ptr %live
  store ptr null,ptr %staging
  ret i32 0
rollback:
  %reason = phi i32 [%status,%init_new],[%old,%retire]
  %undo = call i32 @kn_release(ptr %staging,ptr %ledger,ptr %free)
  %removed = icmp eq i32 %undo,0
  %result = select i1 %removed,i32 %reason,i32 -2
  ret i32 %result
failed:
  ret i32 %rc
bad:
  ret i32 -1
}
