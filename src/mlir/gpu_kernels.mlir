// Adaptive Audio-visual Autoencoder (AAA) — Architecture-Agnostic GPU Kernels (Pure MLIR)
//
// Uses portable `scf.parallel` loops that lower via MLIR `gpu` dialect
// (--gpu-map-parallel-loops --convert-parallel-loops-to-gpu --gpu-kernel-outlining)
// to ANY GPU backend: NVPTX (CUDA), AMDGPU (ROCm), or SPIR-V (Vulkan/OpenCL/WebGPU).

module {
  func.func @aaa_gpu_downsample_2x2(
      %src: memref<1073741824xi8>,
      %lat: memref<1073741824xi8>,
      %w: index,
      %h: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c2_i32 = arith.constant 2 : i32
    %lw = arith.divui %w, %c2 : index
    %lh = arith.divui %h, %c2 : index

    scf.parallel (%ly, %lx) = (%c0, %c0) to (%lh, %lw) step (%c1, %c1) {
      %y0 = arith.muli %ly, %c2 : index
      %y1 = arith.addi %y0, %c1 : index
      %x0 = arith.muli %lx, %c2 : index
      %x1 = arith.addi %x0, %c1 : index
      %r0 = arith.muli %y0, %w : index
      %r1 = arith.muli %y1, %w : index

      %i00 = arith.addi %r0, %x0 : index
      %i01 = arith.addi %r0, %x1 : index
      %i10 = arith.addi %r1, %x0 : index
      %i11 = arith.addi %r1, %x1 : index

      %p00 = memref.load %src[%i00] : memref<1073741824xi8>
      %p01 = memref.load %src[%i01] : memref<1073741824xi8>
      %p10 = memref.load %src[%i10] : memref<1073741824xi8>
      %p11 = memref.load %src[%i11] : memref<1073741824xi8>

      %v00 = arith.extui %p00 : i8 to i32
      %v01 = arith.extui %p01 : i8 to i32
      %v10 = arith.extui %p10 : i8 to i32
      %v11 = arith.extui %p11 : i8 to i32

      %s0 = arith.addi %v00, %v01 : i32
      %s1 = arith.addi %v10, %v11 : i32
      %sum = arith.addi %s0, %s1 : i32
      %rnd = arith.addi %sum, %c2_i32 : i32
      %avg = arith.shrui %rnd, %c2_i32 : i32
      %out = arith.trunci %avg : i32 to i8

      %lrow = arith.muli %ly, %lw : index
      %lidx = arith.addi %lrow, %lx : index
      memref.store %out, %lat[%lidx] : memref<1073741824xi8>
    }
    return
  }

  func.func @aaa_gpu_tnrn_upsample(
      %lat: memref<1073741824xi8>,
      %pred: memref<1073741824xi8>,
      %weights: memref<16xi16>,
      %w: index,
      %h: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c255_i32 = arith.constant 255 : i32

    %w0_16 = memref.load %weights[%c0] : memref<16xi16>
    %w1_16 = memref.load %weights[%c1] : memref<16xi16>
    %w2_16 = memref.load %weights[%c2] : memref<16xi16>
    %w3_16 = memref.load %weights[%c3] : memref<16xi16>
    %w0 = arith.extsi %w0_16 : i16 to i32
    %w1 = arith.extsi %w1_16 : i16 to i32
    %w2 = arith.extsi %w2_16 : i16 to i32
    %clip_p = arith.extsi %w3_16 : i16 to i32
    %clip_n = arith.subi %c0_i32, %clip_p : i32

    %lw = arith.divui %w, %c2 : index
    %lh = arith.divui %h, %c2 : index
    %lw_m1 = arith.subi %lw, %c1 : index
    %lh_m1 = arith.subi %lh, %c1 : index

    scf.parallel (%ly, %lx) = (%c0, %c0) to (%lh, %lw) step (%c1, %c1) {
      %is_y0 = arith.cmpi eq, %ly, %c0 : index
      %ly_sub = arith.subi %ly, %c1 : index
      %ly_up = arith.select %is_y0, %c0, %ly_sub : index
      %is_ylast = arith.cmpi uge, %ly, %lh_m1 : index
      %ly_add = arith.addi %ly, %c1 : index
      %ly_dn = arith.select %is_ylast, %lh_m1, %ly_add : index

      %is_x0 = arith.cmpi eq, %lx, %c0 : index
      %lx_sub = arith.subi %lx, %c1 : index
      %lx_l = arith.select %is_x0, %c0, %lx_sub : index
      %is_xlast = arith.cmpi uge, %lx, %lw_m1 : index
      %lx_add = arith.addi %lx, %c1 : index
      %lx_r = arith.select %is_xlast, %lw_m1, %lx_add : index

      %r_up = arith.muli %ly_up, %lw : index
      %r_c  = arith.muli %ly, %lw : index
      %r_dn = arith.muli %ly_dn, %lw : index

      %iul = arith.addi %r_up, %lx_l : index
      %iuc = arith.addi %r_up, %lx   : index
      %iur = arith.addi %r_up, %lx_r : index
      %icl = arith.addi %r_c,  %lx_l : index
      %icc = arith.addi %r_c,  %lx   : index
      %icr = arith.addi %r_c,  %lx_r : index
      %idl = arith.addi %r_dn, %lx_l : index
      %idc = arith.addi %r_dn, %lx   : index
      %idr = arith.addi %r_dn, %lx_r : index

      %b_ul = memref.load %lat[%iul] : memref<1073741824xi8>
      %b_uc = memref.load %lat[%iuc] : memref<1073741824xi8>
      %b_ur = memref.load %lat[%iur] : memref<1073741824xi8>
      %b_cl = memref.load %lat[%icl] : memref<1073741824xi8>
      %b_cc = memref.load %lat[%icc] : memref<1073741824xi8>
      %b_cr = memref.load %lat[%icr] : memref<1073741824xi8>
      %b_dl = memref.load %lat[%idl] : memref<1073741824xi8>
      %b_dc = memref.load %lat[%idc] : memref<1073741824xi8>
      %b_dr = memref.load %lat[%idr] : memref<1073741824xi8>

      %ul = arith.extui %b_ul : i8 to i32
      %uc = arith.extui %b_uc : i8 to i32
      %ur = arith.extui %b_ur : i8 to i32
      %cl = arith.extui %b_cl : i8 to i32
      %cc = arith.extui %b_cc : i8 to i32
      %cr = arith.extui %b_cr : i8 to i32
      %dl = arith.extui %b_dl : i8 to i32
      %dc = arith.extui %b_dc : i8 to i32
      %dr = arith.extui %b_dr : i8 to i32

      %h0r = arith.subi %cr, %cl : i32
      %h1r = arith.subi %dc, %uc : i32
      %dm = arith.addi %dr, %ul : i32
      %da = arith.addi %dl, %ur : i32
      %h2r = arith.subi %dm, %da : i32
      %cc4 = arith.muli %cc, %c4_i32 : i32
      %nb1 = arith.addi %cl, %cr : i32
      %nb2 = arith.addi %uc, %dc : i32
      %nbs = arith.addi %nb1, %nb2 : i32
      %h3r = arith.subi %cc4, %nbs : i32

      %h0a = arith.minsi %h0r, %clip_p : i32
      %h0  = arith.maxsi %h0a, %clip_n : i32
      %h1a = arith.minsi %h1r, %clip_p : i32
      %h1  = arith.maxsi %h1a, %clip_n : i32
      %h2a = arith.minsi %h2r, %clip_p : i32
      %h2  = arith.maxsi %h2a, %clip_n : i32
      %h3a = arith.minsi %h3r, %clip_p : i32
      %h3  = arith.maxsi %h3a, %clip_n : i32

      %gx = arith.muli %h0, %w0 : i32
      %gy = arith.muli %h1, %w0 : i32
      %gd = arith.muli %h2, %w1 : i32
      %gl = arith.muli %h3, %w2 : i32
      %bl = arith.addi %gl, %c128_i32 : i32

      %t00a = arith.subi %bl, %gx : i32
      %t00b = arith.subi %t00a, %gy : i32
      %t00 = arith.addi %t00b, %gd : i32
      %d00 = arith.shrsi %t00, %c8_i32 : i32
      %p00r = arith.addi %cc, %d00 : i32
      %p00c = arith.minsi %p00r, %c255_i32 : i32
      %p00v = arith.maxsi %p00c, %c0_i32 : i32
      %p00 = arith.trunci %p00v : i32 to i8

      %t01a = arith.addi %bl, %gx : i32
      %t01b = arith.subi %t01a, %gy : i32
      %t01 = arith.subi %t01b, %gd : i32
      %d01 = arith.shrsi %t01, %c8_i32 : i32
      %p01r = arith.addi %cc, %d01 : i32
      %p01c = arith.minsi %p01r, %c255_i32 : i32
      %p01v = arith.maxsi %p01c, %c0_i32 : i32
      %p01 = arith.trunci %p01v : i32 to i8

      %t10a = arith.subi %bl, %gx : i32
      %t10b = arith.addi %t10a, %gy : i32
      %t10 = arith.subi %t10b, %gd : i32
      %d10 = arith.shrsi %t10, %c8_i32 : i32
      %p10r = arith.addi %cc, %d10 : i32
      %p10c = arith.minsi %p10r, %c255_i32 : i32
      %p10v = arith.maxsi %p10c, %c0_i32 : i32
      %p10 = arith.trunci %p10v : i32 to i8

      %t11a = arith.addi %bl, %gx : i32
      %t11b = arith.addi %t11a, %gy : i32
      %t11 = arith.addi %t11b, %gd : i32
      %d11 = arith.shrsi %t11, %c8_i32 : i32
      %p11r = arith.addi %cc, %d11 : i32
      %p11c = arith.minsi %p11r, %c255_i32 : i32
      %p11v = arith.maxsi %p11c, %c0_i32 : i32
      %p11 = arith.trunci %p11v : i32 to i8

      %y0 = arith.muli %ly, %c2 : index
      %y1 = arith.addi %y0, %c1 : index
      %x0 = arith.muli %lx, %c2 : index
      %x1 = arith.addi %x0, %c1 : index
      %or0 = arith.muli %y0, %w : index
      %or1 = arith.muli %y1, %w : index
      %o00 = arith.addi %or0, %x0 : index
      %o01 = arith.addi %or0, %x1 : index
      %o10 = arith.addi %or1, %x0 : index
      %o11 = arith.addi %or1, %x1 : index

      memref.store %p00, %pred[%o00] : memref<1073741824xi8>
      memref.store %p01, %pred[%o01] : memref<1073741824xi8>
      memref.store %p10, %pred[%o10] : memref<1073741824xi8>
      memref.store %p11, %pred[%o11] : memref<1073741824xi8>
    }
    return
  }
}
