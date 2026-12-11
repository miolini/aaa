// Adaptive Audio-visual Autoencoder (AAA3) — Architecture-Agnostic GPU Full-Frame Neural AE (Pure MLIR)
//
// Portable `scf.parallel` kernels for the full-frame learned convolutional lifting neural autoencoder
// (ZERO block splitting!) lowering via MLIR `gpu` dialect to NVVM (CUDA), ROCDL (AMDGPU), and SPIR-V.

module {
  // GPU Full-Frame Learned Convolutional Lifting Predict Pass:
  // Operates continuously across every pixel pair (y, i) of the entire frame [0..h) x [0..w/2).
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
    %p0 = arith.extsi %p0s : i16 to i32
    %p1 = arith.extsi %p1s : i16 to i32

    scf.parallel (%y, %i) = (%c0, %c0) to (%h, %m) step (%c1, %c1) {
      %row = arith.muli %y, %w : index
      %x0 = arith.muli %i, %c2 : index
      %x1 = arith.addi %x0, %c1 : index
      %inext = arith.minui %i, %mm1 : index
      %ip1_raw = arith.addi %inext, %c1 : index
      %ip1 = arith.minui %ip1_raw, %mm1 : index
      %x2 = arith.muli %ip1, %c2 : index

      %idx0 = arith.addi %row, %x0 : index
      %idx1 = arith.addi %row, %x1 : index
      %idx2 = arith.addi %row, %x2 : index

      %s0 = memref.load %src[%idx0]  : memref<1073741824xi8>
      %r0 = memref.load %prev[%idx0] : memref<1073741824xi8>
      %s1 = memref.load %src[%idx1]  : memref<1073741824xi8>
      %r1 = memref.load %prev[%idx1] : memref<1073741824xi8>
      %s2 = memref.load %src[%idx2]  : memref<1073741824xi8>
      %r2 = memref.load %prev[%idx2] : memref<1073741824xi8>

      %e0u = arith.extui %s0 : i8 to i32
      %e0p = arith.extui %r0 : i8 to i32
      %o0u = arith.extui %s1 : i8 to i32
      %o0p = arith.extui %r1 : i8 to i32
      %e1u = arith.extui %s2 : i8 to i32
      %e1p = arith.extui %r2 : i8 to i32

      %e0d = arith.subi %e0u, %e0p : i32
      %o0d = arith.subi %o0u, %o0p : i32
      %e1d = arith.subi %e1u, %e1p : i32

      %e0 = arith.shli %e0d, %c2_i32 : i32
      %o0 = arith.shli %o0d, %c2_i32 : i32
      %e1 = arith.shli %e1d, %c2_i32 : i32

      %m0 = arith.muli %e0, %p0 : i32
      %m1 = arith.muli %e1, %p1 : i32
      %sm = arith.addi %m0, %m1 : i32
      %sr = arith.addi %sm, %c512 : i32
      %pr = arith.shrsi %sr, %c10 : i32
      %dv = arith.subi %o0, %pr : i32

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
}
