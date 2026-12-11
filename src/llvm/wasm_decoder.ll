; Adaptive Audio-visual Autoencoder (AAA9) — Freestanding Pure LLVM IR WebAssembly Full-Frame Neural Decoder
;
; Zero libc, zero C/C++/Rust, zero classical wavelets, zero 3x3 CNNs, zero external WASM imports!
; Links directly with pure MLIR AAA9 neural kernels (neural_av_ae.mlir) and pure LLVM IR
; Neural-Entropy-Driven 32-bit Laplacian Range Coder (bitstream.ll) into site/aaa_decoder.wasm (wasm32 + SIMD128).
; GPU rendering (WebGPU -> WebGL2 -> WebGL) consumes decoded native-res Y/U/V planes directly from WASM memory.

declare i32 @llvm.wasm.memory.size.i32(i32)
declare i32 @llvm.wasm.memory.grow.i32(i32, i32)
declare void @llvm.memcpy.p0.p0.i32(ptr, ptr, i32, i1)
declare void @llvm.memset.p0.i32(ptr, i8, i32, i1)

; External pure MLIR AAA9 neural decoder kernels (neural_av_ae.mlir)
declare void @aaa9_joint_dec_gru_mlp(ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void @aaa9_video_dec_strip(ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa9_audio_dec(ptr, ptr, ptr, i64, i64)

; External pure LLVM IR Neural-Entropy Range Decoder (bitstream.ll)
declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa9_rc_decode_latents(ptr, ptr, ptr, i64, i64, i64)
declare i32  @aaa_checksum32(ptr, i64)

@__heap_base = external global i8
@wasm_heap_ptr = internal global i32 0

%WasmStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }
%WasmFrameHdr  = type { i8, i8, i16, i16, i16, i32, i32 }

%WasmCtx = type {
  i32, ; 0: w
  i32, ; 1: h
  i32, ; 2: pad_w (= w)
  i32, ; 3: pad_h (= h)
  i32, ; 4: uv_w (= w/2)
  i32, ; 5: uv_h (= h/2)
  i32, ; 6: fps
  i32, ; 7: sr
  i32, ; 8: ch
  ptr, ; 9: stream_buf
  i32, ; 10: stream_len
  i32, ; 11: cursor
  i32, ; 12: frame_idx
  i32, ; 13: total_frames
  i32, ; 14: lw (w/8)
  i32, ; 15: lh (h/8)
  i32, ; 16: nv (lw*lh)
  ptr, ; 17: y_out
  ptr, ; 18: u_out
  ptr, ; 19: v_out
  ptr, ; 20: fv_dec (nv*16 f32)
  ptr, ; 21: h_prev (nv*8 f32)
  ptr, ; 22: h_next (nv*8 f32)
  ptr, ; 23: q_v (nv*8 i32)
  ptr, ; 24: pcm_out (4096*2 i16)
  ptr, ; 25: fa_dec (512*16 f32)
  ptr, ; 26: ha_prev (512*8 f32)
  ptr, ; 27: ha_next (512*8 f32)
  ptr, ; 28: q_a (512*8 i32)
  ptr, ; 29: w (4096 f32)
  i32, ; 30: last_aud_frames
  i32, ; 31: last_qp
  i32, ; 32: last_frame_bytes
  i32  ; 33: last_frame_type
}

define void @aaa_wasm_reset_heap() {
entry:
  %base = ptrtoint ptr @__heap_base to i32
  %a0   = add i32 %base, 15
  %a1   = and i32 %a0, -16
  store i32 %a1, ptr @wasm_heap_ptr, align 4
  ret void
}

define ptr @aaa_wasm_alloc(i32 %size) {
entry:
  %cur0 = load i32, ptr @wasm_heap_ptr, align 4
  %is0  = icmp eq i32 %cur0, 0
  br i1 %is0, label %init_hp, label %have_hp
init_hp:
  call void @aaa_wasm_reset_heap()
  %cur1 = load i32, ptr @wasm_heap_ptr, align 4
  br label %have_hp
have_hp:
  %cur  = phi i32 [ %cur0, %entry ], [ %cur1, %init_hp ]
  %sz0  = add i32 %size, 15
  %sz   = and i32 %sz0, -16
  %end  = add i32 %cur, %sz
  %pgs  = call i32 @llvm.wasm.memory.size.i32(i32 0)
  %cap  = shl i32 %pgs, 16
  %need = icmp ugt i32 %end, %cap
  br i1 %need, label %grow, label %ok
grow:
  %diff  = sub i32 %end, %cap
  %d1    = add i32 %diff, 65535
  %addpg = lshr i32 %d1, 16
  %old   = call i32 @llvm.wasm.memory.grow.i32(i32 0, i32 %addpg)
  %fail  = icmp eq i32 %old, -1
  br i1 %fail, label %oom, label %ok
oom:
  ret ptr null
ok:
  store i32 %end, ptr @wasm_heap_ptr, align 4
  %p = inttoptr i32 %cur to ptr
  call void @llvm.memset.p0.i32(ptr %p, i8 0, i32 %sz, i1 false)
  ret ptr %p
}

define ptr @aaa_wasm_init(ptr %stream_buf, i32 %stream_len) {
entry:
  %ok_len = icmp uge i32 %stream_len, 16416
  br i1 %ok_len, label %chk_mag, label %fail
chk_mag:
  %mag = load i32, ptr %stream_buf, align 1
  %m_ok = icmp eq i32 %mag, 960577857 ; "AAA9"
  br i1 %m_ok, label %alloc_ctx, label %fail
alloc_ctx:
  %ctx = call ptr @aaa_wasm_alloc(i32 256)
  %ok_c = icmp ne ptr %ctx, null
  br i1 %ok_c, label %init_fields, label %fail
init_fields:
  %p_w   = getelementptr %WasmStreamHdr, ptr %stream_buf, i32 0, i32 2
  %p_h   = getelementptr %WasmStreamHdr, ptr %stream_buf, i32 0, i32 3
  %p_fps = getelementptr %WasmStreamHdr, ptr %stream_buf, i32 0, i32 4
  %p_sr  = getelementptr %WasmStreamHdr, ptr %stream_buf, i32 0, i32 5
  %p_ch  = getelementptr %WasmStreamHdr, ptr %stream_buf, i32 0, i32 6
  %p_nf  = getelementptr %WasmStreamHdr, ptr %stream_buf, i32 0, i32 7
  %w     = load i32, ptr %p_w, align 1
  %h     = load i32, ptr %p_h, align 1
  %fps   = load i32, ptr %p_fps, align 1
  %sr    = load i32, ptr %p_sr, align 1
  %ch    = load i32, ptr %p_ch, align 1
  %nf    = load i32, ptr %p_nf, align 1
  %uvw   = lshr i32 %w, 1
  %uvh   = lshr i32 %h, 1
  %lw    = lshr i32 %w, 3
  %lh    = lshr i32 %h, 3
  %nv    = mul i32 %lw, %lh

  store i32 %w,   ptr %ctx, align 4
  %c1  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 1
  %c2  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 2
  %c3  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 3
  %c4  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 4
  %c5  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 5
  %c6  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 6
  %c7  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 7
  %c8  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 8
  %c9  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 9
  %c10 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 10
  %c11 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 11
  %c12 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 12
  %c13 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 13
  %c14 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 14
  %c15 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 15
  %c16 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 16
  store i32 %h,          ptr %c1,  align 4
  store i32 %w,          ptr %c2,  align 4
  store i32 %h,          ptr %c3,  align 4
  store i32 %uvw,        ptr %c4,  align 4
  store i32 %uvh,        ptr %c5,  align 4
  store i32 %fps,        ptr %c6,  align 4
  store i32 %sr,         ptr %c7,  align 4
  store i32 %ch,         ptr %c8,  align 4
  store ptr %stream_buf, ptr %c9,  align 4
  store i32 %stream_len, ptr %c10, align 4
  store i32 16416,       ptr %c11, align 4
  store i32 0,           ptr %c12, align 4
  store i32 %nf,         ptr %c13, align 4
  store i32 %lw,         ptr %c14, align 4
  store i32 %lh,         ptr %c15, align 4
  store i32 %nv,         ptr %c16, align 4

  %ysz   = mul i32 %w, %h
  %usz   = lshr i32 %ysz, 2
  %nv64  = mul i32 %nv, 64 ; nv * 16 * 4
  %nv32  = mul i32 %nv, 32 ; nv * 8 * 4
  %y_out = call ptr @aaa_wasm_alloc(i32 %ysz)
  %u_out = call ptr @aaa_wasm_alloc(i32 %usz)
  %v_out = call ptr @aaa_wasm_alloc(i32 %usz)
  %fvd   = call ptr @aaa_wasm_alloc(i32 %nv64)
  %hp    = call ptr @aaa_wasm_alloc(i32 %nv32)
  %hn    = call ptr @aaa_wasm_alloc(i32 %nv32)
  %qv    = call ptr @aaa_wasm_alloc(i32 %nv32)
  %pcm   = call ptr @aaa_wasm_alloc(i32 16384)
  %fad   = call ptr @aaa_wasm_alloc(i32 32768)
  %hap   = call ptr @aaa_wasm_alloc(i32 16384)
  %han   = call ptr @aaa_wasm_alloc(i32 16384)
  %qa    = call ptr @aaa_wasm_alloc(i32 16384)
  %wt    = call ptr @aaa_wasm_alloc(i32 16384)

  ; Copy embedded 16384-byte AAA9 neural weights from stream header offset 32
  %w_src = getelementptr i8, ptr %stream_buf, i32 32
  call void @llvm.memcpy.p0.p0.i32(ptr %wt, ptr %w_src, i32 16384, i1 false)

  %c17 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 17
  %c18 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 18
  %c19 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 19
  %c20 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 20
  %c21 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 21
  %c22 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 22
  %c23 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 23
  %c24 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 24
  %c25 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 25
  %c26 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 26
  %c27 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 27
  %c28 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 28
  %c29 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 29
  store ptr %y_out, ptr %c17, align 4
  store ptr %u_out, ptr %c18, align 4
  store ptr %v_out, ptr %c19, align 4
  store ptr %fvd,   ptr %c20, align 4
  store ptr %hp,    ptr %c21, align 4
  store ptr %hn,    ptr %c22, align 4
  store ptr %qv,    ptr %c23, align 4
  store ptr %pcm,   ptr %c24, align 4
  store ptr %fad,   ptr %c25, align 4
  store ptr %hap,   ptr %c26, align 4
  store ptr %han,   ptr %c27, align 4
  store ptr %qa,    ptr %c28, align 4
  store ptr %wt,    ptr %c29, align 4
  ret ptr %ctx

fail:
  ret ptr null
}

define void @aaa_wasm_rewind(ptr %ctx) {
entry:
  %c11 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 11
  %c12 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 12
  store i32 16416, ptr %c11, align 4
  store i32 0,     ptr %c12, align 4
  ret void
}

define i32 @aaa_wasm_decode_next(ptr %ctx) {
entry:
  %c9  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 9
  %c10 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 10
  %c11 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 11
  %sb  = load ptr, ptr %c9,  align 4
  %sl  = load i32, ptr %c10, align 4
  %cur = load i32, ptr %c11, align 4
  %end_h = add i32 %cur, 16
  %has_h = icmp ule i32 %end_h, %sl
  br i1 %has_h, label %parse_h, label %eof

parse_h:
  %fh = getelementptr i8, ptr %sb, i32 %cur
  %p_q12  = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 2
  %p_aq12 = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 3
  %p_af   = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 4
  %p_ck   = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 5
  %p_pb   = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 6
  %ft_b   = load i8,  ptr %fh, align 1
  %q12    = load i16, ptr %p_q12, align 1
  %aq12   = load i16, ptr %p_aq12, align 1
  %af16   = load i16, ptr %p_af, align 1
  %ck_exp = load i32, ptr %p_ck, align 1
  %pb32   = load i32, ptr %p_pb, align 1
  %next_c = add i32 %end_h, %pb32
  %has_p  = icmp ule i32 %next_c, %sl
  br i1 %has_p, label %chk_ck, label %eof

chk_ck:
  %pay_p  = getelementptr i8, ptr %sb, i32 %end_h
  %pb64   = zext i32 %pb32 to i64
  %ck_got = call i32 @aaa_checksum32(ptr %pay_p, i64 %pb64)
  %ck_ok  = icmp eq i32 %ck_got, %ck_exp
  br i1 %ck_ok, label %do_dec, label %err

do_dec:
  store i32 %next_c, ptr %c11, align 4
  %c12 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 12
  %fi0 = load i32, ptr %c12, align 4
  %fi1 = add i32 %fi0, 1
  store i32 %fi1, ptr %c12, align 4

  %w32  = load i32, ptr %ctx, align 4
  %c1   = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 1
  %c8   = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 8
  %c14  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 14
  %c15  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 15
  %c16  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 16
  %c17  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 17
  %c18  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 18
  %c19  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 19
  %c20  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 20
  %c21  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 21
  %c22  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 22
  %c23  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 23
  %c29  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 29
  %h32  = load i32, ptr %c1,  align 4
  %ch32 = load i32, ptr %c8,  align 4
  %lw32 = load i32, ptr %c14, align 4
  %lh32 = load i32, ptr %c15, align 4
  %nv32 = load i32, ptr %c16, align 4
  %yout = load ptr, ptr %c17, align 4
  %uout = load ptr, ptr %c18, align 4
  %vout = load ptr, ptr %c19, align 4
  %fvd  = load ptr, ptr %c20, align 4
  %hp   = load ptr, ptr %c21, align 4
  %hn   = load ptr, ptr %c22, align 4
  %qv   = load ptr, ptr %c23, align 4
  %wt   = load ptr, ptr %c29, align 4

  %w64  = zext i32 %w32 to i64
  %h64  = zext i32 %h32 to i64
  %lw64 = zext i32 %lw32 to i64
  %lh64 = zext i32 %lh32 to i64
  %nv64 = zext i32 %nv32 to i64
  %ch64 = zext i32 %ch32 to i64

  %is_k   = icmp eq i8 %ft_b, 0
  %ik     = zext i1 %is_k to i64
  %is_int = xor i64 %ik, 1
  %q12_u  = zext i16 %q12 to i32
  %q12_f  = sitofp i32 %q12_u to float
  %qstep  = fmul float %q12_f, 0.000244140625
  %aq12_u = zext i16 %aq12 to i32
  %aq12_f = sitofp i32 %aq12_u to float
  %aqstep = fmul float %aq12_f, 0.000244140625
  %af32   = zext i16 %af16 to i32
  %af64   = zext i16 %af16 to i64

  ; Store telemetry
  %qp_i32 = lshr i32 %q12_u, 6
  %ft32   = zext i8 %ft_b to i32
  %fbytes = add i32 16, %pb32
  %c30 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 30
  %c31 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 31
  %c32 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 32
  %c33 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 33
  store i32 %af32,   ptr %c30, align 4
  store i32 %qp_i32, ptr %c31, align 4
  store i32 %fbytes, ptr %c32, align 4
  store i32 %ft32,   ptr %c33, align 4

  ; 1. Neural-Entropy Range Decode video latents
  %rc_st  = alloca [64 x i8], align 8
  %vb32   = load i32, ptr %pay_p, align 1
  %vb64   = zext i32 %vb32 to i64
  %v_data = getelementptr i8, ptr %pay_p, i32 4
  call void @rc_dec_init(ptr %rc_st, ptr %v_data, i64 %vb64)
  call void @aaa9_rc_decode_latents(ptr %rc_st, ptr %qv, ptr %wt, i64 %nv64, i64 %lw64, i64 %is_int)

  ; 2. Recurrent GRU + Shared Decoder MLP + Full-Frame Nonlinear Video Synthesis
  call void @aaa9_joint_dec_gru_mlp(ptr %qv, ptr %hp, ptr %hn, ptr %fvd, ptr %wt, i64 0, i64 %nv64, float %qstep, i64 %ik)
  call void @aaa9_video_dec_strip(ptr %fvd, ptr %wt, ptr %yout, ptr %uout, ptr %vout, i64 %w64, i64 %h64, i64 0, i64 %lh64)

  ; Swap recurrent video GRU state
  store ptr %hn, ptr %c21, align 4
  store ptr %hp, ptr %c22, align 4

  ; 3. Audio decode
  %has_a = icmp sgt i32 %af32, 0
  br i1 %has_a, label %dec_aud, label %ok_ret

dec_aud:
  %c24  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 24
  %c25  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 25
  %c26  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 26
  %c27  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 27
  %c28  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 28
  %pcm  = load ptr, ptr %c24, align 4
  %fad  = load ptr, ptr %c25, align 4
  %hap  = load ptr, ptr %c26, align 4
  %han  = load ptr, ptr %c27, align 4
  %qa   = load ptr, ptr %c28, align 4
  %nat  = udiv i64 %af64, 8
  %offa = add i32 4, %vb32
  %al_p = getelementptr i8, ptr %pay_p, i32 %offa
  %ab32 = load i32, ptr %al_p, align 1
  %ab64 = zext i32 %ab32 to i64
  %a_dt = getelementptr i8, ptr %al_p, i32 4
  call void @rc_dec_init(ptr %rc_st, ptr %a_dt, i64 %ab64)
  call void @aaa9_rc_decode_latents(ptr %rc_st, ptr %qa, ptr %wt, i64 %nat, i64 1, i64 %is_int)
  call void @aaa9_joint_dec_gru_mlp(ptr %qa, ptr %hap, ptr %han, ptr %fad, ptr %wt, i64 0, i64 %nat, float %aqstep, i64 %ik)
  call void @aaa9_audio_dec(ptr %fad, ptr %wt, ptr %pcm, i64 %af64, i64 %ch64)
  store ptr %han, ptr %c26, align 4
  store ptr %hap, ptr %c27, align 4
  br label %ok_ret

ok_ret:
  ret i32 1

eof:
  ret i32 0

err:
  ret i32 -1
}

define i32 @aaa_wasm_get_info(ptr %ctx, i32 %field) {
entry:
  switch i32 %field, label %ret_z [
    i32 0,  label %f0
    i32 1,  label %f1
    i32 2,  label %f2
    i32 3,  label %f3
    i32 4,  label %f4
    i32 5,  label %f5
    i32 6,  label %f6
    i32 7,  label %f7
    i32 8,  label %f8
    i32 9,  label %f9
    i32 10, label %f10
    i32 11, label %f11
    i32 12, label %f12
    i32 13, label %f13
    i32 14, label %f14
    i32 15, label %f15
    i32 16, label %f16
    i32 17, label %f17
    i32 18, label %ret_z
    i32 19, label %f19
    i32 20, label %f20
    i32 21, label %f21
    i32 22, label %f22
  ]
f0:  %v0  = load i32, ptr %ctx, align 4
     ret i32 %v0
f1:  %g1  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 1
     %v1  = load i32, ptr %g1, align 4
     ret i32 %v1
f2:  %g2  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 2
     %v2  = load i32, ptr %g2, align 4
     ret i32 %v2
f3:  %g3  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 3
     %v3  = load i32, ptr %g3, align 4
     ret i32 %v3
f4:  %g4  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 4
     %v4  = load i32, ptr %g4, align 4
     ret i32 %v4
f5:  %g5  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 5
     %v5  = load i32, ptr %g5, align 4
     ret i32 %v5
f6:  %g6  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 6
     %v6  = load i32, ptr %g6, align 4
     ret i32 %v6
f7:  %g7  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 7
     %v7  = load i32, ptr %g7, align 4
     ret i32 %v7
f8:  %g8  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 8
     %v8  = load i32, ptr %g8, align 4
     ret i32 %v8
f9:  %g9  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 17
     %p9  = load ptr, ptr %g9, align 4
     %v9  = ptrtoint ptr %p9 to i32
     ret i32 %v9
f10: %g10 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 18
     %p10 = load ptr, ptr %g10, align 4
     %v10 = ptrtoint ptr %p10 to i32
     ret i32 %v10
f11: %g11 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 19
     %p11 = load ptr, ptr %g11, align 4
     %v11 = ptrtoint ptr %p11 to i32
     ret i32 %v11
f12: %g12 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 24
     %p12 = load ptr, ptr %g12, align 4
     %v12 = ptrtoint ptr %p12 to i32
     ret i32 %v12
f13: %g13 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 30
     %v13 = load i32, ptr %g13, align 4
     ret i32 %v13
f14: %g14 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 31
     %v14 = load i32, ptr %g14, align 4
     ret i32 %v14
f15: %g15 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 29
     %w15 = load ptr, ptr %g15, align 4
     %wf0 = load float, ptr %w15, align 4
     %ws0 = fmul float %wf0, 1024.0
     %v15 = fptosi float %ws0 to i32
     ret i32 %v15
f16: %g16 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 29
     %w16 = load ptr, ptr %g16, align 4
     %p16 = getelementptr float, ptr %w16, i32 768
     %wf1 = load float, ptr %p16, align 4
     %ws1 = fmul float %wf1, 1024.0
     %v16 = fptosi float %ws1 to i32
     ret i32 %v16
f17: %g17 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 29
     %w17 = load ptr, ptr %g17, align 4
     %p17 = getelementptr float, ptr %w17, i32 3968
     %wf2 = load float, ptr %p17, align 4
     %ws2 = fmul float %wf2, 1024.0
     %v17 = fptosi float %ws2 to i32
     ret i32 %v17
f19: %g19 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 32
     %v19 = load i32, ptr %g19, align 4
     ret i32 %v19
f20: %g20 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 12
     %v20 = load i32, ptr %g20, align 4
     ret i32 %v20
f21: %g21 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 13
     %v21 = load i32, ptr %g21, align 4
     ret i32 %v21
f22: %g22 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 33
     %v22 = load i32, ptr %g22, align 4
     ret i32 %v22
ret_z:
  ret i32 0
}
