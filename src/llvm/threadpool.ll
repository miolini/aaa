; Adaptive Audio-visual Autoencoder (AAA) — Ultra-Low-Latency Thread Pool & Telemetry (Pure LLVM IR)
;
; Architecture- and OS-agnostic POSIX pthread persistent slice pool:
;   - Hybrid atomic spin-wait (short bursts for 4K 120 FPS sub-microsecond wakeup)
;     + POSIX pthread_cond_wait parking when idle (0% idle CPU)
;   - Bounded thread count defaults to floor(0.28 * hw_cores) for <= 30% system load
;   - Portable wall-clock (`gettimeofday`) & CPU load (`getrusage`)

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
declare i32 @sched_yield()
declare i32 @gettimeofday(ptr, ptr)
declare i32 @getrusage(i32, ptr)
declare i64 @sysconf(i32)
declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @aaa_plat_sc_ncpu()

%WorkerArg = type { ptr, i64 }
%ThreadPool = type {
  [128 x i8], [128 x i8], [128 x i8], ; 0,1,2: mutex, cv_start, cv_done
  i32, ; 3: num_threads
  i32, ; 4: generation (atomic)
  i32, ; 5: active_workers (atomic)
  i32, ; 6: shutdown (atomic)
  i32, ; 7: waiters_sleeping (atomic)
  ptr, ; 8: fn_ptr
  ptr, ; 9: ctx_ptr
  [16 x ptr],       ; 10: handles
  [16 x %WorkerArg] ; 11: wargs
}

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

define i64 @aaa_hw_cores() {
entry:
  %sc = call i32 @aaa_plat_sc_ncpu()
  %n = call i64 @sysconf(i32 %sc)
  %ok = icmp sgt i64 %n, 0
  %res = select i1 %ok, i64 %n, i64 1
  ret i64 %res
}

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

; Worker thread: fast atomic spin-poll for 8192 iters (~50us) before parking on condvar
define private ptr @tp_worker_entry(ptr %arg) {
entry:
  %p_tp = getelementptr inbounds %WorkerArg, ptr %arg, i32 0, i32 0
  %p_id = getelementptr inbounds %WorkerArg, ptr %arg, i32 0, i32 1
  %tp = load ptr, ptr %p_tp, align 8
  %tid = load i64, ptr %p_id, align 8

  %mtx  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 0
  %cvs  = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 1
  %p_nt = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 3
  %p_gn = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 4
  %p_ac = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 5
  %p_sd = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 6
  %p_sl = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 7
  %p_fn = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 8
  %p_cx = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 9

  br label %outer

outer:
  %last_gen = phi i32 [ 0, %entry ], [ %cur_gen, %after_work ]
  br label %spin_loop

spin_loop:
  %sp = phi i32 [ 0, %outer ], [ %sp_next, %spin_cont ]
  %g_sp = load atomic i32, ptr %p_gn acquire, align 4
  %sd_sp = load atomic i32, ptr %p_sd acquire, align 4
  %has_job = icmp ne i32 %g_sp, %last_gen
  %has_sd  = icmp ne i32 %sd_sp, 0
  %ready = or i1 %has_job, %has_sd
  br i1 %ready, label %check_sd, label %spin_cont

spin_cont:
  %sp_next = add i32 %sp, 1
  %do_park = icmp uge i32 %sp_next, 65536
  br i1 %do_park, label %park_wait, label %spin_loop

park_wait:
  call i32 @pthread_mutex_lock(ptr %mtx)
  %old_sl = atomicrmw add ptr %p_sl, i32 1 seq_cst, align 4
  br label %wait_loop

wait_loop:
  %g_w = load atomic i32, ptr %p_gn seq_cst, align 4
  %sd_w = load atomic i32, ptr %p_sd acquire, align 4
  %same_g = icmp eq i32 %g_w, %last_gen
  %not_s = icmp eq i32 %sd_w, 0
  %must_w = and i1 %same_g, %not_s
  br i1 %must_w, label %do_wait, label %unpark

do_wait:
  call i32 @pthread_cond_wait(ptr %cvs, ptr %mtx)
  br label %wait_loop

unpark:
  %old_sl2 = atomicrmw sub ptr %p_sl, i32 1 seq_cst, align 4
  call i32 @pthread_mutex_unlock(ptr %mtx)
  br label %check_sd

check_sd:
  %g_fin  = phi i32 [ %g_sp, %spin_loop ], [ %g_w, %unpark ]
  %sd_fin = phi i32 [ %sd_sp, %spin_loop ], [ %sd_w, %unpark ]
  %is_sd = icmp ne i32 %sd_fin, 0
  br i1 %is_sd, label %exit_thread, label %run_work

exit_thread:
  ret ptr null

run_work:
  %cur_gen = add i32 %g_fin, 0
  %nt32 = load i32, ptr %p_nt, align 4
  %nt64 = sext i32 %nt32 to i64
  %fn = load ptr, ptr %p_fn, align 8
  %cx = load ptr, ptr %p_cx, align 8

  call void %fn(i64 %tid, i64 %nt64, ptr %cx)

  ; Lock-free atomic decrement of active workers!
  %prev_ac = atomicrmw sub ptr %p_ac, i32 1 acq_rel, align 4
  br label %after_work

after_work:
  br label %outer
}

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
  %t = phi i64 [ 1, %entry ], [ %t_next, %created ]
  %wa = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 11, i64 %t
  %wa_tp = getelementptr inbounds %WorkerArg, ptr %wa, i32 0, i32 0
  %wa_id = getelementptr inbounds %WorkerArg, ptr %wa, i32 0, i32 1
  store ptr %tp, ptr %wa_tp, align 8
  store i64 %t, ptr %wa_id, align 8
  %hptr = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 10, i64 %t
  %status = call i32 @pthread_create(ptr %hptr, ptr null, ptr @tp_worker_entry, ptr %wa)
  %started = icmp eq i32 %status, 0
  br i1 %started, label %created, label %degraded

degraded:
  ; Workers 1 through t-1 and the caller form a complete smaller pool.
  ; No generation has been published. Dispatch and teardown both use p_nt.
  %live = trunc i64 %t to i32
  store i32 %live, ptr %p_nt, align 4
  br label %done

created:
  %t_next = add i64 %t, 1
  %more = icmp slt i64 %t_next, %nt
  br i1 %more, label %spawn_loop, label %done

done:
  ret ptr %tp
}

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
  %p_gn = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 4
  %p_ac = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 5
  %p_sl = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 7
  %p_fn = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 8
  %p_cx = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 9

  store ptr %fn, ptr %p_fn, align 8
  store ptr %ctx, ptr %p_cx, align 8
  %workers = sub i32 %nt32, 1
  store atomic i32 %workers, ptr %p_ac release, align 4

  ; Order publication before the sleeper check, paired with the worker's
  ; registration before its generation recheck. Both cannot miss each other.
  %g = load atomic i32, ptr %p_gn monotonic, align 4
  %g1 = add i32 %g, 1
  store atomic i32 %g1, ptr %p_gn seq_cst, align 4

  ; Only lock/broadcast condvar if any worker was parked asleep
  %sl_cnt = load atomic i32, ptr %p_sl seq_cst, align 4
  %any_sl = icmp sgt i32 %sl_cnt, 0
  br i1 %any_sl, label %wake_sleepers, label %run_main

wake_sleepers:
  call i32 @pthread_mutex_lock(ptr %mtx)
  call i32 @pthread_cond_broadcast(ptr %cvs)
  call i32 @pthread_mutex_unlock(ptr %mtx)
  br label %run_main

run_main:
  ; Caller executes slice 0 immediately
  call void %fn(i64 0, i64 %nt64, ptr %ctx)

  ; Wait for workers atomically (yield if waiting long)
  br label %wait_done

wait_done:
  %ws = phi i32 [ 0, %run_main ], [ %ws_next, %wait_cont ], [ %ws_next, %do_yield ]
  %ac = load atomic i32, ptr %p_ac acquire, align 4
  %still = icmp sgt i32 %ac, 0
  br i1 %still, label %wait_cont, label %finish

wait_cont:
  %ws_next = add i32 %ws, 1
  %m = and i32 %ws_next, 4095
  %do_y = icmp eq i32 %m, 0
  br i1 %do_y, label %do_yield, label %wait_done

do_yield:
  call i32 @sched_yield()
  br label %wait_done

finish:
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
  store atomic i32 1, ptr %p_sd release, align 4
  call i32 @pthread_cond_broadcast(ptr %cvs)
  call i32 @pthread_mutex_unlock(ptr %mtx)

  %has_w = icmp sgt i64 %nt, 1
  br i1 %has_w, label %join_loop, label %cleanup

join_loop:
  %t = phi i64 [ 1, %do_destroy ], [ %t_next, %join_loop ]
  %hptr = getelementptr inbounds %ThreadPool, ptr %tp, i32 0, i32 10, i64 %t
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
