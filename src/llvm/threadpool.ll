; Adaptive Audio-visual Autoencoder (AAA) — Portable Thread Pool & CPU/Wall Telemetry (Pure LLVM IR)
;
; Architecture- and OS-agnostic POSIX pthread persistent slice pool:
;   - Supports up to 16 threads (default 3 on 12-core M2 Pro => strictly <= 30% CPU load!)
;   - Zero per-frame pthread_create overhead (uses mutex + condvar generation barrier)
;   - Portable wall-clock seconds (`gettimeofday`) & CPU seconds (`getrusage`)

declare i32 @pthread_create(ptr, ptr, ptr, ptr)
declare i32 @pthread_join(ptr, ptr)
declare i32 @pthread_mutex_init(ptr, ptr)
declare i32 @pthread_mutex_destroy(ptr)
declare i32 @pthread_mutex_lock(ptr)
declare i32 @pthread_mutex_unlock(ptr)
declare i32 @pthread_cond_init(ptr, ptr)
declare i32 @pthread_cond_destroy(ptr)
declare i32 @pthread_cond_wait(ptr, ptr)
declare i32 @pthread_cond_broadcast(ptr)
declare i32 @gettimeofday(ptr, ptr)
declare i32 @getrusage(i32, ptr)
declare i64 @sysconf(i32)
declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @aaa_plat_sc_ncpu()

; ThreadPool layout (oversized 128-byte mutex/cond slots are safe on all 64-bit POSIX OSes):
;   field 0:  [128 x i8] mutex
;   field 1:  [128 x i8] cv_start
;   field 2:  [128 x i8] cv_done
;   field 3:  i32 num_threads
;   field 4:  i32 generation
;   field 5:  i32 active_workers
;   field 6:  i32 shutdown
;   field 7:  ptr fn_ptr      ; void (i64 tid, i64 nthreads, ptr ctx)
;   field 8:  ptr ctx_ptr
;   field 9:  [16 x ptr] handles
;   field 10: [16 x %WorkerArg] wargs
%WorkerArg = type { ptr, i64 }
%ThreadPool = type {
  [128 x i8], [128 x i8], [128 x i8],
  i32, i32, i32, i32,
  ptr, ptr,
  [16 x ptr],
  [16 x %WorkerArg]
}

; Portable wall time in seconds (double)
define double @aaa_now_sec() {
entry:
  %tv = alloca [2 x i64], align 8
  call i32 @gettimeofday(ptr %tv, ptr null)
  %sec = load i64, ptr %tv, align 8
  %p_usec = getelementptr inbounds i8, ptr %tv, i64 8
  %usec32 = load i32, ptr %p_usec, align 4
  %usec64 = sext i32 %usec32 to i64
  %sf = sitofp i64 %sec to double
  %uf = sitofp i64 %usec64 to double
  %us = fmul double %uf, 1.000000e-06
  %tot = fadd double %sf, %us
  ret double %tot
}

; Portable process CPU time (user + sys) in seconds (double) via getrusage(RUSAGE_SELF=0)
define double @aaa_cpu_sec() {
entry:
  %ru = alloca [32 x i64], align 8
  call i32 @getrusage(i32 0, ptr %ru)
  %u_sec = load i64, ptr %ru, align 8
  %p_u_usec = getelementptr inbounds i8, ptr %ru, i64 8
  %u_usec32 = load i32, ptr %p_u_usec, align 4
  %p_s_sec = getelementptr inbounds i8, ptr %ru, i64 16
  %s_sec = load i64, ptr %p_s_sec, align 8
  %p_s_usec = getelementptr inbounds i8, ptr %ru, i64 24
  %s_usec32 = load i32, ptr %p_s_usec, align 4

  %tot_sec = add i64 %u_sec, %s_sec
  %u_u64 = sext i32 %u_usec32 to i64
  %s_u64 = sext i32 %s_usec32 to i64
  %tot_usec = add i64 %u_u64, %s_u64

  %sf = sitofp i64 %tot_sec to double
  %uf = sitofp i64 %tot_usec to double
  %us = fmul double %uf, 1.000000e-06
  %tot = fadd double %sf, %us
  ret double %tot
}

; Number of online hardware CPU cores
define i64 @aaa_hw_cores() {
entry:
  %sc = call i32 @aaa_plat_sc_ncpu()
  %n = call i64 @sysconf(i32 %sc)
  %ok = icmp sgt i64 %n, 0
  %res = select i1 %ok, i64 %n, i64 1
  ret i64 %res
}

; Default thread count keeping system CPU load <= 30% (floor(0.28 * cores), min 1, max 8)
define i64 @aaa_default_threads() {
entry:
  %cores = call i64 @aaa_hw_cores()
  %m = mul i64 %cores, 28
  %t0 = sdiv i64 %m, 100
  %lt1 = icmp slt i64 %t0, 1
  %t1 = select i1 %lt1, i64 1, i64 %t0
  %gt8 = icmp sgt i64 %t1, 8
  %t2 = select i1 %gt8, i64 8, i64 %t1
  ret i64 %t2
}

; Worker thread loop
define private ptr @tp_worker_entry(ptr %arg) {
entry:
  %p_tp = getelementptr inbounds %WorkerArg, ptr %arg, i32 0, i32 0
  %p_id = getelementptr inbounds %WorkerArg, ptr %arg, i32 0, i32 1
  %tp = load ptr, ptr %p_tp, align 8
  %tid = load i64, ptr %p_id, align 8

  %mtx  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 0
  %cvs  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 1
  %cvd  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 2
  %p_nt = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 3
  %p_gn = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 4
  %p_ac = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 5
  %p_sd = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 6
  %p_fn = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 7
  %p_cx = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 8

  br label %outer

outer:
  %last_gen = phi i32 [ 0, %entry ], [ %cur_gen, %after_work ]
  call i32 @pthread_mutex_lock(ptr %mtx)
  br label %wait_loop

wait_loop:
  %g = load i32, ptr %p_gn, align 4
  %sd = load i32, ptr %p_sd, align 4
  %same_gen = icmp eq i32 %g, %last_gen
  %not_sd = icmp eq i32 %sd, 0
  %must_wait = and i1 %same_gen, %not_sd
  br i1 %must_wait, label %do_wait, label %check_sd

do_wait:
  call i32 @pthread_cond_wait(ptr %cvs, ptr %mtx)
  br label %wait_loop

check_sd:
  %is_sd = icmp ne i32 %sd, 0
  br i1 %is_sd, label %exit_thread, label %run_work

exit_thread:
  call i32 @pthread_mutex_unlock(ptr %mtx)
  ret ptr null

run_work:
  %cur_gen = add i32 %g, 0
  %nt32 = load i32, ptr %p_nt, align 4
  %nt64 = sext i32 %nt32 to i64
  %fn = load ptr, ptr %p_fn, align 8
  %cx = load ptr, ptr %p_cx, align 8
  call i32 @pthread_mutex_unlock(ptr %mtx)

  ; Execute slice work outside lock
  call void %fn(i64 %tid, i64 %nt64, ptr %cx)

  ; Mark completion
  call i32 @pthread_mutex_lock(ptr %mtx)
  %ac = load i32, ptr %p_ac, align 4
  %ac_dec = sub i32 %ac, 1
  store i32 %ac_dec, ptr %p_ac, align 4
  %all_done = icmp eq i32 %ac_dec, 0
  br i1 %all_done, label %signal_done, label %after_work

signal_done:
  call i32 @pthread_cond_broadcast(ptr %cvd)
  br label %after_work

after_work:
  call i32 @pthread_mutex_unlock(ptr %mtx)
  br label %outer
}

; Create thread pool with `nthreads` (1..16); tid 0 runs on caller thread!
define ptr @aaa_tp_create(i64 %nthreads_in) {
entry:
  %lt1 = icmp slt i64 %nthreads_in, 1
  %n1 = select i1 %lt1, i64 1, i64 %nthreads_in
  %gt16 = icmp sgt i64 %n1, 16
  %nt = select i1 %gt16, i64 16, i64 %n1

  %sz_ptr = getelementptr %ThreadPool, ptr null, i32 1
  %sz = ptrtoint ptr %sz_ptr to i64
  %tp = call ptr @calloc(i64 1, i64 %sz)

  %mtx  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 0
  %cvs  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 1
  %cvd  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 2
  %p_nt = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 3

  call i32 @pthread_mutex_init(ptr %mtx, ptr null)
  call i32 @pthread_cond_init(ptr %cvs, ptr null)
  call i32 @pthread_cond_init(ptr %cvd, ptr null)
  %nt32 = trunc i64 %nt to i32
  store i32 %nt32, ptr %p_nt, align 4

  %has_workers = icmp sgt i64 %nt, 1
  br i1 %has_workers, label %spawn_loop, label %done

spawn_loop:
  %t = phi i64 [ 1, %entry ], [ %t_next, %spawn_loop ]
  %wa = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 10, i64 %t
  %wa_tp = getelementptr inbounds %WorkerArg, ptr %wa, i32 0, i32 0
  %wa_id = getelementptr inbounds %WorkerArg, ptr %wa, i32 0, i32 1
  store ptr %tp, ptr %wa_tp, align 8
  store i64 %t, ptr %wa_id, align 8
  %hptr = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 9, i64 %t
  call i32 @pthread_create(ptr %hptr, ptr null, ptr @tp_worker_entry, ptr %wa)
  %t_next = add i64 %t, 1
  %more = icmp slt i64 %t_next, %nt
  br i1 %more, label %spawn_loop, label %done

done:
  ret ptr %tp
}

; Dispatch `fn(tid, nthreads, ctx)` across all threads and wait for completion
define void @aaa_tp_run(ptr %tp, ptr %fn, ptr %ctx) {
entry:
  %p_nt = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 3
  %nt32 = load i32, ptr %p_nt, align 4
  %nt64 = sext i32 %nt32 to i64
  %single = icmp sle i32 %nt32, 1
  br i1 %single, label %run_single, label %run_parallel

run_single:
  call void %fn(i64 0, i64 1, ptr %ctx)
  ret void

run_parallel:
  %mtx  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 0
  %cvs  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 1
  %cvd  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 2
  %p_gn = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 4
  %p_ac = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 5
  %p_fn = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 7
  %p_cx = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 8

  call i32 @pthread_mutex_lock(ptr %mtx)
  store ptr %fn, ptr %p_fn, align 8
  store ptr %ctx, ptr %p_cx, align 8
  %workers = sub i32 %nt32, 1
  store i32 %workers, ptr %p_ac, align 4
  %g = load i32, ptr %p_gn, align 4
  %g1 = add i32 %g, 1
  store i32 %g1, ptr %p_gn, align 4
  call i32 @pthread_cond_broadcast(ptr %cvs)
  call i32 @pthread_mutex_unlock(ptr %mtx)

  ; Caller executes slice 0 immediately
  call void %fn(i64 0, i64 %nt64, ptr %ctx)

  ; Wait for worker threads 1..(nt-1)
  call i32 @pthread_mutex_lock(ptr %mtx)
  br label %wait_done

wait_done:
  %ac = load i32, ptr %p_ac, align 4
  %still = icmp sgt i32 %ac, 0
  br i1 %still, label %do_wait, label %finish

do_wait:
  call i32 @pthread_cond_wait(ptr %cvd, ptr %mtx)
  br label %wait_done

finish:
  call i32 @pthread_mutex_unlock(ptr %mtx)
  ret void
}

define void @aaa_tp_destroy(ptr %tp) {
entry:
  %is_null = icmp eq ptr %tp, null
  br i1 %is_null, label %ret_bb, label %do_destroy

do_destroy:
  %mtx  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 0
  %cvs  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 1
  %cvd  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 2
  %p_nt = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 3
  %p_sd = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 6

  %nt32 = load i32, ptr %p_nt, align 4
  %nt = sext i32 %nt32 to i64

  call i32 @pthread_mutex_lock(ptr %mtx)
  store i32 1, ptr %p_sd, align 4
  call i32 @pthread_cond_broadcast(ptr %cvs)
  call i32 @pthread_mutex_unlock(ptr %mtx)

  %has_w = icmp sgt i64 %nt, 1
  br i1 %has_w, label %join_loop, label %cleanup

join_loop:
  %t = phi i64 [ 1, %do_destroy ], [ %t_next, %join_loop ]
  %hptr = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 9, i64 %t
  %th = load ptr, ptr %hptr, align 8
  call i32 @pthread_join(ptr %th, ptr null)
  %t_next = add i64 %t, 1
  %more = icmp slt i64 %t_next, %nt
  br i1 %more, label %join_loop, label %cleanup

cleanup:
  call i32 @pthread_mutex_destroy(ptr %mtx)
  call i32 @pthread_cond_destroy(ptr %cvs)
  call i32 @pthread_cond_destroy(ptr %cvd)
  call void @free(ptr %tp)
  br label %ret_bb

ret_bb:
  ret void
}
