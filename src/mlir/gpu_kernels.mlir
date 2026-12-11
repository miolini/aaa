// Adaptive Audio-visual Autoencoder (AAA6) — Architecture-Agnostic GPU Full-Frame Joint A/V Neural AE (Pure MLIR)
//
// Portable `scf.parallel` kernels for the unified full-frame 4-tap cubic learned lifting neural A/V autoencoder
// (ZERO block splitting, ZERO 3x3 CNNs!) lowering via MLIR `gpu` dialect to NVVM (CUDA), ROCDL (AMDGPU), and SPIR-V.

module {
  // GPU Unified Full-Frame 4-Tap Cubic Learned Lifting Predict Pass (Video 2D + Audio 1D):
  // Operates continuously across every pixel pair (y, i) of the entire frame [0..h) x [0..w/2)
  // AND every audio sample pair [0..na/2) using the SAME shared 4-tap cubic lifting formulation.
  func.func @aaa_gpu_neural_ae_encode(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %ff_weights: memref<64xi16>,
      %lat_out: memref<1073741824xi16>,
      %w: index,
      %h: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c512 = arith.constant 512 : i32
    %c10 = arith.constant 10 : i32
    %c2_i32 = arith.constant 2 : i32

    %m = arith.divui %w, %c2 : index
    %mm1 = arith.subi %m, %c1 : index

    %p0s = memref.load %ff_weights[%c0] : memref<64xi16>
    %p1s = memref.load %ff_weights[%c1] : memref<64xi16>
    %ccs = memref.load %ff_weights[%c2] : memref<64xi16>
    %p0 = arith.extsi %p0s : i16 to i32
    %p1 = arith.extsi %p1s : i16 to i32
    %cc = arith.extsi %ccs : i16 to i32

    scf.parallel (%y, %i) = (%c0, %c0) to (%h, %m) step (%c1, %c1) {
      %row = arith.muli %y, %w : index
      %x0 = arith.muli %i, %c2 : index
      %x1 = arith.addi %x0, %c1 : index
      %has_im1 = arith.cmpi ugt, %i, %c0 : index
      %im1_r = arith.subi %i, %c1 : index
      %im1 = arith.select %has_im1, %im1_r, %c0 : index
      %ip1_r = arith.addi %i, %c1 : index
      %ip1 = arith.minui %ip1_r, %mm1 : index
      %ip2_r = arith.addi %i, %c2 : index
      %ip2 = arith.minui %ip2_r, %mm1 : index

      %xm1 = arith.muli %im1, %c2 : index
      %x2  = arith.muli %ip1, %c2 : index
      %x3  = arith.muli %ip2, %c2 : index

      %idxm1 = arith.addi %row, %xm1 : index
      %idx0  = arith.addi %row, %x0  : index
      %idx1  = arith.addi %row, %x1  : index
      %idx2  = arith.addi %row, %x2  : index
      %idx3  = arith.addi %row, %x3  : index

      %sm1 = memref.load %src[%idxm1]  : memref<1073741824xi8>
      %rm1 = memref.load %prev[%idxm1] : memref<1073741824xi8>
      %s0  = memref.load %src[%idx0]   : memref<1073741824xi8>
      %r0  = memref.load %prev[%idx0]  : memref<1073741824xi8>
      %s1  = memref.load %src[%idx1]   : memref<1073741824xi8>
      %r1  = memref.load %prev[%idx1]  : memref<1073741824xi8>
      %s2  = memref.load %src[%idx2]   : memref<1073741824xi8>
      %r2  = memref.load %prev[%idx2]  : memref<1073741824xi8>
      %s3  = memref.load %src[%idx3]   : memref<1073741824xi8>
      %r3  = memref.load %prev[%idx3]  : memref<1073741824xi8>

      %em1u = arith.extui %sm1 : i8 to i32
      %em1p = arith.extui %rm1 : i8 to i32
      %e0u  = arith.extui %s0  : i8 to i32
      %e0p  = arith.extui %r0  : i8 to i32
      %o0u  = arith.extui %s1  : i8 to i32
      %o0p  = arith.extui %r1  : i8 to i32
      %e1u  = arith.extui %s2  : i8 to i32
      %e1p  = arith.extui %r2  : i8 to i32
      %ep2u = arith.extui %s3  : i8 to i32
      %ep2p = arith.extui %r3  : i8 to i32

      %em1 = arith.shli %em1u, %c2_i32 : i32
      %em1_r = arith.shli %em1p, %c2_i32 : i32
      %em1d = arith.subi %em1, %em1_r : i32
      %e0d0 = arith.subi %e0u, %e0p : i32
      %o0d0 = arith.subi %o0u, %o0p : i32
      %e1d0 = arith.subi %e1u, %e1p : i32
      %ep2d0 = arith.subi %ep2u, %ep2p : i32

      %e0  = arith.shli %e0d0,  %c2_i32 : i32
      %o0  = arith.shli %o0d0,  %c2_i32 : i32
      %e1  = arith.shli %e1d0,  %c2_i32 : i32
      %ep2 = arith.shli %ep2d0, %c2_i32 : i32

      %m0  = arith.muli %e0, %p0 : i32
      %m1  = arith.muli %e1, %p1 : i32
      %s01 = arith.addi %m0, %m1 : i32
      %eou = arith.addi %em1d, %ep2 : i32
      %mc  = arith.muli %eou, %cc : i32
      %sm  = arith.subi %s01, %mc : i32
      %sr  = arith.addi %sm, %c512 : i32
      %pr  = arith.shrsi %sr, %c10 : i32
      %dv  = arith.subi %o0, %pr : i32

      %c16 = arith.trunci %e0 : i32 to i16
      %d16 = arith.trunci %dv : i32 to i16
      %dst_c = arith.addi %row, %i : index
      %dst_d0 = arith.addi %row, %m : index
      %dst_d = arith.addi %dst_d0, %i : index
      memref.store %c16, %lat_out[%dst_c] : memref<1073741824xi16>
      memref.store %d16, %lat_out[%dst_d] : memref<1073741824xi16>
    }
    return
  }

  // GPU Unified Full-Frame 4-Tap Cubic Learned Lifting Audio Predict Pass (1D):
  func.func @aaa_gpu_neural_av_audio_encode(
      %in_pcm: memref<1073741824xi16>,
      %aw: memref<256xi16>,
      %za_out: memref<1073741824xi32>,
      %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c512 = arith.constant 512 : i32
    %c10 = arith.constant 10 : i32

    %m = arith.divui %n, %c2 : index
    %mm1 = arith.subi %m, %c1 : index

    %p0s = memref.load %aw[%c0] : memref<256xi16>
    %p1s = memref.load %aw[%c1] : memref<256xi16>
    %ccs = memref.load %aw[%c2] : memref<256xi16>
    %p0 = arith.extsi %p0s : i16 to i32
    %p1 = arith.extsi %p1s : i16 to i32
    %cc = arith.extsi %ccs : i16 to i32

    scf.parallel (%i) = (%c0) to (%m) step (%c1) {
      %has_im1 = arith.cmpi ugt, %i, %c0 : index
      %im1_r = arith.subi %i, %c1 : index
      %im1 = arith.select %has_im1, %im1_r, %c0 : index
      %ip1_r = arith.addi %i, %c1 : index
      %ip1 = arith.minui %ip1_r, %mm1 : index
      %ip2_r = arith.addi %i, %c2 : index
      %ip2 = arith.minui %ip2_r, %mm1 : index

      %xm1 = arith.muli %im1, %c2 : index
      %x0  = arith.muli %i,   %c2 : index
      %x1  = arith.addi %x0,  %c1 : index
      %x2  = arith.muli %ip1, %c2 : index
      %x3  = arith.muli %ip2, %c2 : index

      %sm1 = memref.load %in_pcm[%xm1] : memref<1073741824xi16>
      %s0  = memref.load %in_pcm[%x0]  : memref<1073741824xi16>
      %s1  = memref.load %in_pcm[%x1]  : memref<1073741824xi16>
      %s2  = memref.load %in_pcm[%x2]  : memref<1073741824xi16>
      %s3  = memref.load %in_pcm[%x3]  : memref<1073741824xi16>

      %em1 = arith.extsi %sm1 : i16 to i32
      %e0  = arith.extsi %s0  : i16 to i32
      %o0  = arith.extsi %s1  : i16 to i32
      %e1  = arith.extsi %s2  : i16 to i32
      %ep2 = arith.extsi %s3  : i16 to i32

      %m0  = arith.muli %e0, %p0 : i32
      %m1  = arith.muli %e1, %p1 : i32
      %s01 = arith.addi %m0, %m1 : i32
      %eou = arith.addi %em1, %ep2 : i32
      %mc  = arith.muli %eou, %cc : i32
      %sm  = arith.subi %s01, %mc : i32
      %sr  = arith.addi %sm, %c512 : i32
      %pr  = arith.shrsi %sr, %c10 : i32
      %dv  = arith.subi %o0, %pr : i32

      %di = arith.addi %m, %i : index
      memref.store %e0, %za_out[%i]  : memref<1073741824xi32>
      memref.store %dv, %za_out[%di] : memref<1073741824xi32>
    }
    return
  }
}
