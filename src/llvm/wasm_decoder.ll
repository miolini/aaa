; Adaptive Audio-visual Autoencoder (AAA11) — Freestanding Pure LLVM IR WebAssembly Full-Frame Decoder
; Zero libc, zero C/C++/Rust, zero classical wavelets, zero 3x3 CNNs, zero external WASM imports!
; Also exports pointers to w[4096] and decoded 3-scale latents (z2, z1, z0) for live WebGPU Compute neural synthesis!

declare i32 @llvm.wasm.memory.size.i32(i32)
declare i32 @llvm.wasm.memory.grow.i32(i32, i32)
declare void @llvm.memcpy.p0.p0.i32(ptr, ptr, i32, i1)
declare void @llvm.memset.p0.i32(ptr, i8, i32, i1)

declare void @aaa_joint_decode(ptr, ptr, ptr)
declare void @aaa_joint_shift(ptr, ptr, ptr, i64, i64, i64, float)
declare void @aaa10_gru_dec_s2(ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void @aaa10_rec_quant_dec(ptr, ptr, ptr, ptr, i64, i64, i64, i64, float, i64)
declare void @aaa10_video_dec_strip(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @aaa10_audio_dec(ptr, ptr, ptr, ptr, i64, i64)
declare void @aaa10_stn_warp_scale(ptr, ptr, i64, i64, i64, float, float)

declare void @rc_dec_init(ptr, ptr, i64)
declare void @aaa10_reference(ptr, ptr, i64, i64, i32)
declare void @aaa10_rc_decode_scale(ptr, ptr, ptr, i64, i64, i64, i64)
declare i32  @aaa_checksum32(ptr, i64)

@__heap_base = external global i8
@wasm_heap_ptr = internal global i32 0

%WasmStreamHdr = type { i32, i32, i32, i32, i32, i32, i32, i32 }
%WasmFrameHdr  = type { i8, i8, i16, i16, i16, i32, i32 }

%WasmCtx = type {
  i32, ; 0: w
  i32, ; 1: h
  i32, ; 2: pad_w
  i32, ; 3: pad_h
  i32, ; 4: uv_w
  i32, ; 5: uv_h
  i32, ; 6: fps
  i32, ; 7: sr
  i32, ; 8: ch
  ptr, ; 9: stream_buf
  i32, ; 10: stream_len
  i32, ; 11: cursor
  i32, ; 12: frame_idx
  i32, ; 13: total_frames
  i32, ; 14: w2
  i32, ; 15: h2
  i32, ; 16: n2
  ptr, ; 17: y_out
  ptr, ; 18: u_out
  ptr, ; 19: v_out
  ptr, ; 20: z2_dec
  ptr, ; 21: h2_prev
  ptr, ; 22: h2_next
  ptr, ; 23: z1_prev
  ptr, ; 24: z1_next
  ptr, ; 25: z0_prev
  ptr, ; 26: z0_next
  ptr, ; 27: q2
  ptr, ; 28: q1
  ptr, ; 29: q0
  ptr, ; 30: pcm_out
  ptr, ; 31: za2_p
  ptr, ; 32: za2_n
  ptr, ; 33: za0_p
  ptr, ; 34: za0_n
  ptr, ; 35: qa2
  ptr, ; 36: qa0
  ptr, ; 37: w (4096 f32)
  i32, ; 38: last_aud_frames
  i32, ; 39: last_qp
  i32, ; 40: last_frame_bytes
  i32, ; 41: last_frame_type
  float, float ; 42,43: decoded flow in S2 units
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
  %m_ok = icmp eq i32 %mag, 825311553 ; "AA11"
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
  %uvw   = add i32 %w, 0
  %uvh   = add i32 %h, 0
  %w2    = lshr i32 %w, 3
  %h2    = lshr i32 %h, 3
  %n2    = mul i32 %w2, %h2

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
  store i32 %w2,         ptr %c14, align 4
  store i32 %h2,         ptr %c15, align 4
  store i32 %n2,         ptr %c16, align 4

  %ysz   = mul i32 %w, %h
  %usz   = add i32 %ysz, 0
  %b2f   = mul i32 %n2, 24  ; n2 * 6 * 4
  %b1f   = mul i32 %n2, 48  ; n2 * 12 * 4
  %b0f   = mul i32 %n2, 128 ; n2 * 32 * 4
  %b2q   = mul i32 %n2, 12  ; n2 * 6 * 2
  %b1q   = mul i32 %n2, 24  ; n2 * 12 * 2
  %b0q   = mul i32 %n2, 64  ; n2 * 32 * 2

  %y_out = call ptr @aaa_wasm_alloc(i32 %ysz)
  %u_out = call ptr @aaa_wasm_alloc(i32 %usz)
  %v_out = call ptr @aaa_wasm_alloc(i32 %usz)
  %z2d   = call ptr @aaa_wasm_alloc(i32 %b2f)
  %hp2   = call ptr @aaa_wasm_alloc(i32 %b2f)
  %hn2   = call ptr @aaa_wasm_alloc(i32 %b2f)
  %z1p   = call ptr @aaa_wasm_alloc(i32 %b1f)
  %z1n   = call ptr @aaa_wasm_alloc(i32 %b1f)
  %z0p   = call ptr @aaa_wasm_alloc(i32 %b0f)
  %z0n   = call ptr @aaa_wasm_alloc(i32 %b0f)
  %q2    = call ptr @aaa_wasm_alloc(i32 %b2q)
  %q1    = call ptr @aaa_wasm_alloc(i32 %b1q)
  %q0    = call ptr @aaa_wasm_alloc(i32 %b0q)
  %pcm   = call ptr @aaa_wasm_alloc(i32 16384)
  %za2p  = call ptr @aaa_wasm_alloc(i32 8192)
  %za2n  = call ptr @aaa_wasm_alloc(i32 8192)
  %za0p  = call ptr @aaa_wasm_alloc(i32 16384)
  %za0n  = call ptr @aaa_wasm_alloc(i32 16384)
  %qa2   = call ptr @aaa_wasm_alloc(i32 4096)
  %qa0   = call ptr @aaa_wasm_alloc(i32 8192)
  %wt    = call ptr @aaa_wasm_alloc(i32 16384)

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
  %c30 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 30
  %c31 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 31
  %c32 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 32
  %c33 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 33
  %c34 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 34
  %c35 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 35
  %c36 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 36
  %c37 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 37
  store ptr %y_out, ptr %c17, align 4
  store ptr %u_out, ptr %c18, align 4
  store ptr %v_out, ptr %c19, align 4
  store ptr %z2d,   ptr %c20, align 4
  store ptr %hp2,   ptr %c21, align 4
  store ptr %hn2,   ptr %c22, align 4
  store ptr %z1p,   ptr %c23, align 4
  store ptr %z1n,   ptr %c24, align 4
  store ptr %z0p,   ptr %c25, align 4
  store ptr %z0n,   ptr %c26, align 4
  store ptr %q2,    ptr %c27, align 4
  store ptr %q1,    ptr %c28, align 4
  store ptr %q0,    ptr %c29, align 4
  store ptr %pcm,   ptr %c30, align 4
  store ptr %za2p,  ptr %c31, align 4
  store ptr %za2n,  ptr %c32, align 4
  store ptr %za0p,  ptr %c33, align 4
  store ptr %za0n,  ptr %c34, align 4
  store ptr %qa2,   ptr %c35, align 4
  store ptr %qa0,   ptr %c36, align 4
  store ptr %wt,    ptr %c37, align 4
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
  %r = call i32 @wasm_packet(ptr %ctx, i1 false)
  ret i32 %r
}

define private i32 @wasm_packet(ptr %ctx, i1 %latent_only) {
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
  %p_fl   = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 1
  %p_q12  = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 2
  %p_aq12 = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 3
  %p_af   = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 4
  %p_ck   = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 5
  %p_pb   = getelementptr %WasmFrameHdr, ptr %fh, i32 0, i32 6
  %ft_b   = load i8,  ptr %fh, align 1
  %fl_b   = load i8,  ptr %p_fl, align 1
  %q12    = load i16, ptr %p_q12, align 1
  %aq12   = load i16, ptr %p_aq12, align 1
  %af16   = load i16, ptr %p_af, align 1
  %ck_exp = load i32, ptr %p_ck, align 1
  %pb32   = load i32, ptr %p_pb, align 1
  %next_c = add i32 %end_h, %pb32
  %bytes_left = sub i32 %sl, %end_h
  %has_p = icmp ule i32 %pb32, %bytes_left
  br i1 %has_p, label %chk_ck, label %eof

chk_ck:
  %pay_p  = getelementptr i8, ptr %sb, i32 %end_h
  %pb64   = zext i32 %pb32 to i64
  %ck_got = call i32 @aaa_checksum32(ptr %pay_p, i64 %pb64)
  %ck_ok  = icmp eq i32 %ck_got, %ck_exp
  %limit_ok = icmp ule i16 %af16, 4096
  %trim_bits = and i8 %fl_b, 28
  %no_trim = icmp eq i8 %trim_bits, 0
  %nonempty = icmp uge i16 %af16, 8
  %trim_ok = or i1 %no_trim, %nonempty
  %count_ok = and i1 %limit_ok, %trim_ok
  %valid_packet = and i1 %ck_ok, %count_ok
  br i1 %valid_packet, label %do_dec, label %err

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
  %c24  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 24
  %c25  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 25
  %c26  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 26
  %c27  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 27
  %c28  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 28
  %c29  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 29
  %c37  = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 37
  %h32  = load i32, ptr %c1,  align 4
  %ch32 = load i32, ptr %c8,  align 4
  %w2_32 = load i32, ptr %c14, align 4
  %h2_32 = load i32, ptr %c15, align 4
  %n2_32 = load i32, ptr %c16, align 4
  %yout = load ptr, ptr %c17, align 4
  %uout = load ptr, ptr %c18, align 4
  %vout = load ptr, ptr %c19, align 4
  %z2d  = load ptr, ptr %c20, align 4
  %hp2  = load ptr, ptr %c21, align 4
  %hn2  = load ptr, ptr %c22, align 4
  %z1p  = load ptr, ptr %c23, align 4
  %z1n  = load ptr, ptr %c24, align 4
  %z0p  = load ptr, ptr %c25, align 4
  %z0n  = load ptr, ptr %c26, align 4
  %q2   = load ptr, ptr %c27, align 4
  %q1   = load ptr, ptr %c28, align 4
  %q0   = load ptr, ptr %c29, align 4
  %wt   = load ptr, ptr %c37, align 4

  %w64  = zext i32 %w32 to i64
  %h64  = zext i32 %h32 to i64
  %w2   = zext i32 %w2_32 to i64
  %h2   = zext i32 %h2_32 to i64
  %n2   = zext i32 %n2_32 to i64
  %ch64 = zext i32 %ch32 to i64
  %w1   = shl i64 %w2, 1
  %w0   = shl i64 %w2, 2
  %n1   = shl i64 %n2, 2
  %n0   = shl i64 %n2, 4

  %is_k   = icmp eq i8 %ft_b, 0
  %ik     = zext i1 %is_k to i64
  %is_int = xor i64 %ik, 1
  %q12_u  = zext i16 %q12 to i32
  %q12_f  = sitofp i32 %q12_u to float
  %qs2    = fmul float %q12_f, 0.000244140625
  %qs1    = fmul float %qs2, 2.2
  %qs0    = fmul float %qs2, 4.5
  %aq12_u = zext i16 %aq12 to i32
  %aq12_f = sitofp i32 %aq12_u to float
  %joint_flag = and i8 %fl_b, 32
  %joint = icmp ne i8 %joint_flag, 0
  %joint_q = alloca [10 x i16], align 8
  %origin = alloca [10 x float], align 8
  %legacy_step = fmul float %aq12_f, 0.000244140625
  %shared_step = fmul float %qs2, 0.125
  %aqs2 = select i1 %joint, float %shared_step, float %legacy_step
  %aqs0   = fmul float %aqs2, 2.0
  ; AA11 flags 2..4 count replicated edge samples, excluded from output.
  %coded = zext i16 %af16 to i32
  %padbits = lshr i8 %fl_b, 2
  %pad3 = and i8 %padbits, 7
  %trim = zext i8 %pad3 to i32
  %af32 = sub i32 %coded, %trim
  %af64   = zext i16 %af16 to i64

  %qp_i32 = lshr i32 %q12_u, 6
  %ft32   = zext i8 %ft_b to i32
  %fbytes = add i32 16, %pb32
  %c38 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 38
  %c39 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 39
  %c40 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 40
  %c41 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 41
  store i32 %af32,   ptr %c38, align 4
  store i32 %qp_i32, ptr %c39, align 4
  store i32 %fbytes, ptr %c40, align 4
  store i32 %ft32,   ptr %c41, align 4

  %rc_st  = alloca [64 x i8], align 8
  %h1     = shl i64 %h2, 1
  %h0     = shl i64 %h2, 2
  %flowX = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 42
  %flowY = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 43
  store float 0.0, ptr %flowX
  store float 0.0, ptr %flowY
  %fl_s   = and i8 %fl_b, 2
  %has_st = icmp ne i8 %fl_s, 0
  br i1 %has_st, label %w_stn, label %w_vrc

w_stn:
  %fx_d16 = load i16, ptr %pay_p, align 1
  %fy_dp  = getelementptr i8, ptr %pay_p, i32 2
  %fy_d16 = load i16, ptr %fy_dp, align 1
  %fx_d32 = sext i16 %fx_d16 to i32
  %fy_d32 = sext i16 %fy_d16 to i32
  %fx_df  = sitofp i32 %fx_d32 to float
  %fy_df  = sitofp i32 %fy_d32 to float
  %fx_dq  = fmul float %fx_df, 0.015625
  %fy_dq  = fmul float %fy_df, 0.015625
  store float %fx_dq, ptr %flowX
  store float %fy_dq, ptr %flowY
  %fx1_dq = fmul float %fx_dq, 2.0
  %fy1_dq = fmul float %fy_dq, 2.0
  %fx0_dq = fmul float %fx_dq, 4.0
  %fy0_dq = fmul float %fy_dq, 4.0
  call void @aaa10_stn_warp_scale(ptr %hp2, ptr %hn2, i64 %w2, i64 %h2, i64 6, float %fx_dq, float %fy_dq)
  %b2_w32 = mul i32 %n2_32, 24
  call void @llvm.memcpy.p0.p0.i32(ptr %hp2, ptr %hn2, i32 %b2_w32, i1 false)
  call void @aaa10_stn_warp_scale(ptr %z1p, ptr %z1n, i64 %w1, i64 %h1, i64 3, float %fx1_dq, float %fy1_dq)
  %b1_w32 = mul i32 %n2_32, 48
  call void @llvm.memcpy.p0.p0.i32(ptr %z1p, ptr %z1n, i32 %b1_w32, i1 false)
  call void @aaa10_stn_warp_scale(ptr %z0p, ptr %z0n, i64 %w0, i64 %h0, i64 2, float %fx0_dq, float %fy0_dq)
  %b0_w32 = mul i32 %n2_32, 128
  call void @llvm.memcpy.p0.p0.i32(ptr %z0p, ptr %z0n, i32 %b0_w32, i1 false)
  br label %w_vrc

w_vrc:
  %w_soff = select i1 %has_st, i32 4, i32 0
  %v_base = getelementptr i8, ptr %pay_p, i32 %w_soff
  %prefix = add i32 %w_soff, 4
  %header_ok = icmp uge i32 %pb32, %prefix
  br i1 %header_ok, label %read_size, label %err
read_size:
  %vb32   = load i32, ptr %v_base, align 1
  %vb64   = zext i32 %vb32 to i64
  %v_data = getelementptr i8, ptr %v_base, i32 4
  %room = sub i32 %pb32, %prefix
  %fits = icmp ule i32 %vb32, %room
  %exact = icmp eq i32 %vb32, %room
  %present = icmp ne i64 %af64, 0
  %reserved = icmp eq i16 %aq12, 0
  %aligned_count = and i16 %af16, 7
  %aligned_frames = icmp eq i16 %aligned_count, 0
  %canonical = and i1 %reserved, %aligned_frames
  %valid_size = and i1 %exact, %present
  %combined = and i1 %valid_size, %canonical
  %ok_size = select i1 %joint, i1 %combined, i1 %fits
  br i1 %ok_size, label %open_rc, label %err
open_rc:
  call void @rc_dec_init(ptr %rc_st, ptr %v_data, i64 %vb64)
  br i1 %joint, label %read_joint, label %read_details
read_joint:
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %joint_q, ptr %wt, i64 1, i64 1, i64 10, i64 %is_int)
  call void @aaa_joint_decode(ptr %joint_q, ptr %wt, ptr %origin)
  br label %read_details
read_details:
  %ref_flag = and i8 %fl_b, 64
  %ref_mode = icmp ne i8 %ref_flag, 0
  br i1 %ref_mode, label %ref_code, label %prior_code
ref_code:
  call void @aaa10_reference(ptr %rc_st, ptr %q2, i64 %n2, i64 %w2, i32 1)
  br label %fine_code
prior_code:
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q2, ptr %wt, i64 %n2, i64 %w2, i64 6, i64 %is_int)
  br label %fine_code
fine_code:
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q1, ptr %wt, i64 %n1, i64 %w1, i64 3, i64 %is_int)
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %q0, ptr %wt, i64 %n0, i64 %w0, i64 2, i64 %is_int)

  call void @aaa10_gru_dec_s2(ptr %q2, ptr %hp2, ptr %hn2, ptr %z2d, ptr %wt, i64 0, i64 %n2, float %qs2, i64 %ik)
  call void @aaa10_rec_quant_dec(ptr %q1, ptr %z1p, ptr %z1n, ptr %wt, i64 1492, i64 3, i64 0, i64 %n1, float %qs1, i64 %ik)
  call void @aaa10_rec_quant_dec(ptr %q0, ptr %z0p, ptr %z0n, ptr %wt, i64 1495, i64 2, i64 0, i64 %n0, float %qs0, i64 %ik)
  br i1 %joint, label %restore_v, label %video_ready
restore_v:
  call void @aaa_joint_shift(ptr %z2d, ptr %z2d, ptr %origin, i64 %n2, i64 6, i64 0, float 1.0)
  br label %video_ready
video_ready:
  br i1 %latent_only, label %swap_video, label %synthesize
synthesize:
  call void @aaa10_video_dec_strip(ptr %z2d, ptr %z1n, ptr %z0n, ptr %wt, ptr %yout, ptr %uout, ptr %vout, i64 %w64, i64 %h64, i64 0, i64 %h2)

  br label %swap_video
swap_video:
  store ptr %hn2, ptr %c21, align 4
  store ptr %hp2, ptr %c22, align 4
  store ptr %z1n, ptr %c23, align 4
  store ptr %z1p, ptr %c24, align 4
  store ptr %z0n, ptr %c25, align 4
  store ptr %z0p, ptr %c26, align 4

  %has_a = icmp sgt i32 %af32, 0
  br i1 %has_a, label %dec_aud, label %ok_ret

dec_aud:
  %c30 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 30
  %c31 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 31
  %c32 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 32
  %c33 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 33
  %c34 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 34
  %c35 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 35
  %c36 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 36
  %pcm  = load ptr, ptr %c30, align 4
  %za2p = load ptr, ptr %c31, align 4
  %za2n = load ptr, ptr %c32, align 4
  %za0p = load ptr, ptr %c33, align 4
  %za0n = load ptr, ptr %c34, align 4
  %qa2  = load ptr, ptr %c35, align 4
  %qa0  = load ptr, ptr %c36, align 4
  %na2  = udiv i64 %af64, 8
  %na0  = udiv i64 %af64, 2
  br i1 %joint, label %read_tail, label %legacy_audio
legacy_audio:
  %remaining = sub i32 %room, %vb32
  %has_len = icmp uge i32 %remaining, 4
  br i1 %has_len, label %legacy_len, label %err
legacy_len:
  %offa = add i32 4, %vb32
  %al_p = getelementptr i8, ptr %v_base, i32 %offa
  %ab32 = load i32, ptr %al_p, align 1
  %ab64 = zext i32 %ab32 to i64
  %a_dt = getelementptr i8, ptr %al_p, i32 4
  %available = sub i32 %remaining, 4
  %audio_ok = icmp ule i32 %ab32, %available
  br i1 %audio_ok, label %legacy_open, label %err
legacy_open:
  call void @rc_dec_init(ptr %rc_st, ptr %a_dt, i64 %ab64)
  br label %read_tail
read_tail:
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %qa2, ptr %wt, i64 %na2, i64 1, i64 4, i64 %is_int)
  call void @aaa10_rc_decode_scale(ptr %rc_st, ptr %qa0, ptr %wt, i64 %na0, i64 1, i64 2, i64 %is_int)
  call void @aaa10_rec_quant_dec(ptr %qa2, ptr %za2p, ptr %za2n, ptr %wt, i64 1492, i64 4, i64 0, i64 %na2, float %aqs2, i64 %ik)
  call void @aaa10_rec_quant_dec(ptr %qa0, ptr %za0p, ptr %za0n, ptr %wt, i64 1495, i64 2, i64 0, i64 %na0, float %aqs0, i64 %ik)
  ; The old reference is dead until the swap. Keep the next state centered.
  br i1 %joint, label %restore_a, label %audio_ready
restore_a:
  call void @aaa_joint_shift(ptr %za2n, ptr %za2p, ptr %origin, i64 %na2, i64 4, i64 6, float 1.0)
  br label %audio_ready
audio_ready:
  %synthesis_a = select i1 %joint, ptr %za2p, ptr %za2n
  call void @aaa10_audio_dec(ptr %synthesis_a, ptr %za0n, ptr %wt, ptr %pcm, i64 %af64, i64 %ch64)
  store ptr %za2n, ptr %c31, align 4
  store ptr %za2p, ptr %c32, align 4
  store ptr %za0n, ptr %c33, align 4
  store ptr %za0p, ptr %c34, align 4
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
    i32 23, label %f23
    i32 24, label %f24
    i32 25, label %f25
    i32 26, label %f26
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
f12: %g12 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 30
     %p12 = load ptr, ptr %g12, align 4
     %v12 = ptrtoint ptr %p12 to i32
     ret i32 %v12
f13: %g13 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 38
     %v13 = load i32, ptr %g13, align 4
     ret i32 %v13
f14: %g14 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 39
     %v14 = load i32, ptr %g14, align 4
     ret i32 %v14
f15: %g15 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 37
     %w15 = load ptr, ptr %g15, align 4
     %wf0 = load float, ptr %w15, align 4
     %ws0 = fmul float %wf0, 1024.0
     %v15 = fptosi float %ws0 to i32
     ret i32 %v15
f16: %g16 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 37
     %w16 = load ptr, ptr %g16, align 4
     %p16 = getelementptr float, ptr %w16, i32 704
     %wf1 = load float, ptr %p16, align 4
     %ws1 = fmul float %wf1, 1024.0
     %v16 = fptosi float %ws1 to i32
     ret i32 %v16
f17: %g17 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 37
     %w17 = load ptr, ptr %g17, align 4
     %p17 = getelementptr float, ptr %w17, i32 3968
     %wf2 = load float, ptr %p17, align 4
     %ws2 = fmul float %wf2, 1024.0
     %v17 = fptosi float %ws2 to i32
     ret i32 %v17
f19: %g19 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 40
     %v19 = load i32, ptr %g19, align 4
     ret i32 %v19
f20: %g20 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 12
     %v20 = load i32, ptr %g20, align 4
     ret i32 %v20
f21: %g21 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 13
     %v21 = load i32, ptr %g21, align 4
     ret i32 %v21
f22: %g22 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 41
     %v22 = load i32, ptr %g22, align 4
     ret i32 %v22
f23: %g23 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 37
     %p23 = load ptr, ptr %g23, align 4
     %v23 = ptrtoint ptr %p23 to i32
     ret i32 %v23
f24: %g24 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 20
     %p24 = load ptr, ptr %g24, align 4
     %v24 = ptrtoint ptr %p24 to i32
     ret i32 %v24
f25: %g25 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 23
     %p25 = load ptr, ptr %g25, align 4
     %v25 = ptrtoint ptr %p25 to i32
     ret i32 %v25
f26: %g26 = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 25
     %p26 = load ptr, ptr %g26, align 4
     %v26 = ptrtoint ptr %p26 to i32
     ret i32 %v26
ret_z:
  ret i32 0
}

; The caller owns the field arena. Layout in bytes per S2 position:
; previous 200, older S2 24, target 200, target RGB 192, plus 36 weights.
declare void @aaa_field_fit(ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @aaa_field_grid(ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, float, float, float, float, float)

define i32 @aaa_wasm_field_next(ptr %ctx, ptr %arena) {
  %nx = call i32 @aaa_wasm_get_info(ptr %ctx, i32 0)
  %ny = call i32 @aaa_wasm_get_info(ptr %ctx, i32 1)
  %px = mul i32 %nx, %ny
  %n = lshr i32 %px, 6
  %id = call i32 @aaa_wasm_get_info(ptr %ctx, i32 20)
  %prev = getelementptr i8, ptr %arena, i32 144
  %off = mul i32 %n, 200
  %old = getelementptr i8, ptr %prev, i32 %off
  %len = mul i32 %n, 24
  call void @llvm.memcpy.p0.p0.i32(ptr %old, ptr %prev, i32 %len, i1 false)
  %addr0 = call i32 @aaa_wasm_get_info(ptr %ctx, i32 24)
  %src0 = inttoptr i32 %addr0 to ptr
  %len0 = mul i32 %n, 24
  %off0 = mul i32 %n, 0
  %dst0 = getelementptr i8, ptr %prev, i32 %off0
  call void @llvm.memcpy.p0.p0.i32(ptr %dst0, ptr %src0, i32 %len0, i1 false)
  %addr1 = call i32 @aaa_wasm_get_info(ptr %ctx, i32 25)
  %src1 = inttoptr i32 %addr1 to ptr
  %len1 = mul i32 %n, 48
  %off1 = mul i32 %n, 24
  %dst1 = getelementptr i8, ptr %prev, i32 %off1
  call void @llvm.memcpy.p0.p0.i32(ptr %dst1, ptr %src1, i32 %len1, i1 false)
  %addr2 = call i32 @aaa_wasm_get_info(ptr %ctx, i32 26)
  %src2 = inttoptr i32 %addr2 to ptr
  %len2 = mul i32 %n, 128
  %off2 = mul i32 %n, 72
  %dst2 = getelementptr i8, ptr %prev, i32 %off2
  call void @llvm.memcpy.p0.p0.i32(ptr %dst2, ptr %src2, i32 %len2, i1 false)
  %r = call i32 @wasm_packet(ptr %ctx, i1 true)
  %ok = icmp eq i32 %r, 1
  br i1 %ok, label %fit, label %done
fit:
  %sw = zext i32 %nx to i64
  %sh = zext i32 %ny to i64
  %w2 = lshr i64 %sw, 3
  %h2 = lshr i64 %sh, 3
  %frame = zext i32 %id to i64
  call void @aaa_field_fit(ptr %arena, ptr %old, ptr %prev, ptr %src0, i64 %w2, i64 %h2, i64 %frame)
  br label %done
done:
  ret i32 %r
}

; Sample without advancing the recurrent state or consuming PCM. Dimensions
; are multiples of eight in the gallery. WebGPU consumes the three fields.
define ptr @aaa_wasm_field_sample(ptr %ctx, ptr %arena, i32 %width, i32 %height, float %t, i32 %gpu) {
  %nx = call i32 @aaa_wasm_get_info(ptr %ctx, i32 0)
  %ny = call i32 @aaa_wasm_get_info(ptr %ctx, i32 1)
  %px = mul i32 %nx, %ny
  %n = lshr i32 %px, 6
  %prev = getelementptr i8, ptr %arena, i32 144
  %history = mul i32 %n, 224
  %target = getelementptr i8, ptr %prev, i32 %history
  %dpx = mul i32 %width, %height
  %dn = lshr i32 %dpx, 6
  %sw = zext i32 %nx to i64
  %sh = zext i32 %ny to i64
  %dw = zext i32 %width to i64
  %dh = zext i32 %height to i64
  %xf = uitofp i32 %nx to float
  %yf = uitofp i32 %ny to float
  %ox = uitofp i32 %width to float
  %oy = uitofp i32 %height to float
  %sx = fdiv float %xf, %ox
  %sy = fdiv float %yf, %oy
  %flowX = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 42
  %flowY = getelementptr %WasmCtx, ptr %ctx, i32 0, i32 43
  %fx = load float, ptr %flowX
  %fy = load float, ptr %flowY
  %addr0 = call i32 @aaa_wasm_get_info(ptr %ctx, i32 24)
  %cur0 = inttoptr i32 %addr0 to ptr
  %off0 = mul i32 %n, 0
  %p0 = getelementptr i8, ptr %prev, i32 %off0
  %toff0 = mul i32 %dn, 0
  %d0 = getelementptr i8, ptr %target, i32 %toff0
  %w0 = lshr i64 %sw, 3
  %h0 = lshr i64 %sh, 3
  %pitch0 = lshr i64 %dw, 3
  %rows0 = lshr i64 %dh, 3
  %dx0 = fmul float %fx, 1.0
  %dy0 = fmul float %fy, 1.0
  call void @aaa_field_grid(ptr %p0, ptr %cur0, ptr %d0, ptr %arena, i64 %w0, i64 %h0, i64 6, i64 %pitch0, i64 0, i64 %rows0, float %sx, float %sy, float %t, float %dx0, float %dy0)
  %addr1 = call i32 @aaa_wasm_get_info(ptr %ctx, i32 25)
  %cur1 = inttoptr i32 %addr1 to ptr
  %off1 = mul i32 %n, 24
  %p1 = getelementptr i8, ptr %prev, i32 %off1
  %toff1 = mul i32 %dn, 24
  %d1 = getelementptr i8, ptr %target, i32 %toff1
  %w1 = lshr i64 %sw, 2
  %h1 = lshr i64 %sh, 2
  %pitch1 = lshr i64 %dw, 2
  %rows1 = lshr i64 %dh, 2
  %dx1 = fmul float %fx, 2.0
  %dy1 = fmul float %fy, 2.0
  call void @aaa_field_grid(ptr %p1, ptr %cur1, ptr %d1, ptr %arena, i64 %w1, i64 %h1, i64 3, i64 %pitch1, i64 0, i64 %rows1, float %sx, float %sy, float %t, float %dx1, float %dy1)
  %addr2 = call i32 @aaa_wasm_get_info(ptr %ctx, i32 26)
  %cur2 = inttoptr i32 %addr2 to ptr
  %off2 = mul i32 %n, 72
  %p2 = getelementptr i8, ptr %prev, i32 %off2
  %toff2 = mul i32 %dn, 72
  %d2 = getelementptr i8, ptr %target, i32 %toff2
  %w2 = lshr i64 %sw, 1
  %h2 = lshr i64 %sh, 1
  %pitch2 = lshr i64 %dw, 1
  %rows2 = lshr i64 %dh, 1
  %dx2 = fmul float %fx, 4.0
  %dy2 = fmul float %fy, 4.0
  call void @aaa_field_grid(ptr %p2, ptr %cur2, ptr %d2, ptr %arena, i64 %w2, i64 %h2, i64 2, i64 %pitch2, i64 0, i64 %rows2, float %sx, float %sy, float %t, float %dx2, float %dy2)
  %skip = icmp ne i32 %gpu, 0
  br i1 %skip, label %done, label %pixels
pixels:
  %weights = call i32 @aaa_wasm_get_info(ptr %ctx, i32 23)
  %wt = inttoptr i32 %weights to ptr
  %pos = mul i32 %dn, 200
  %y = getelementptr i8, ptr %target, i32 %pos
  %u = getelementptr i8, ptr %y, i32 %dpx
  %uv = add i32 %dpx, 0
  %v = getelementptr i8, ptr %u, i32 %uv
  call void @aaa10_video_dec_strip(ptr %d0, ptr %d1, ptr %d2, ptr %wt, ptr %y, ptr %u, ptr %v, i64 %dw, i64 %dh, i64 0, i64 %rows0)
  br label %done
done:
  ret ptr %target
}
