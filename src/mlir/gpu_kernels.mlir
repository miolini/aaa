// Adaptive Audio-visual Autoencoder (AAA) — Architecture-Agnostic GPU Neural Autoencoder (Pure MLIR)
//
// Portable `scf.parallel` kernels for the 8x8 learned separable neural autoencoder
// lowering via MLIR `gpu` dialect to NVVM (CUDA), ROCDL (AMDGPU), and SPIR-V.

module {
  // GPU 8x8 Neural Encoder Pass: projects each 8x8 token through learned U_enc & V_enc
  func.func @aaa_gpu_neural_ae_encode(
      %src: memref<1073741824xi8>,
      %prev: memref<1073741824xi8>,
      %ae_weights: memref<256xi16>,
      %lat_out: memref<1073741824xi16>,
      %w: index,
      %h: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c2048_i32 = arith.constant 2048 : i32
    %c8_i32 = arith.constant 8 : i32
    %c12_i32 = arith.constant 12 : i32

    %tw = arith.divui %w, %c8 : index
    %th = arith.divui %h, %c8 : index

    scf.parallel (%ty, %tx) = (%c0, %c0) to (%th, %tw) step (%c1, %c1) {
      %py0 = arith.muli %ty, %c8 : index
      %px0 = arith.muli %tx, %c8 : index
      %trow = arith.muli %ty, %tw : index
      %tidx = arith.addi %trow, %tx : index
      %lbase = arith.muli %tidx, %c64 : index

      // Compute each neural latent neuron Z[u, v] = sum_{r,c} V_enc[u,r] * U_enc[v,c] * (src - prev)
      scf.for %u = %c0 to %c8 step %c1 {
        %u8 = arith.muli %u, %c8 : index
        %vbase = arith.addi %c64, %u8 : index
        scf.for %v = %c0 to %c8 step %c1 {
          %v8 = arith.muli %v, %c8 : index
          %sum_v = scf.for %r = %c0 to %c8 step %c1 iter_args(%av = %c0_i32) -> (i32) {
            %py = arith.addi %py0, %r : index
            %prow = arith.muli %py, %w : index
            %vr_idx = arith.addi %vbase, %r : index
            %vw16 = memref.load %ae_weights[%vr_idx] : memref<256xi16>
            %vw = arith.extsi %vw16 : i16 to i32

            %sum_h = scf.for %c = %c0 to %c8 step %c1 iter_args(%ah = %c0_i32) -> (i32) {
              %px = arith.addi %px0, %c : index
              %pi = arith.addi %prow, %px : index
              %sb = memref.load %src[%pi] : memref<1073741824xi8>
              %pb = memref.load %prev[%pi] : memref<1073741824xi8>
              %sv = arith.extui %sb : i8 to i32
              %pv = arith.extui %pb : i8 to i32
              %d  = arith.subi %sv, %pv : i32

              %uc_idx = arith.addi %v8, %c : index
              %uw16 = memref.load %ae_weights[%uc_idx] : memref<256xi16>
              %uw = arith.extsi %uw16 : i16 to i32
              %prod = arith.muli %d, %uw : i32
              %nh = arith.addi %ah, %prod : i32
              scf.yield %nh : i32
            }
            %hr = arith.addi %sum_h, %c128_i32 : i32
            %hs = arith.shrsi %hr, %c8_i32 : i32
            %vp = arith.muli %hs, %vw : i32
            %nv = arith.addi %av, %vp : i32
            scf.yield %nv : i32
          }
          %zr = arith.addi %sum_v, %c2048_i32 : i32
          %zs = arith.shrsi %zr, %c12_i32 : i32
          %z16 = arith.trunci %zs : i32 to i16
          %lo = arith.addi %u8, %v : index
          %li = arith.addi %lbase, %lo : index
          memref.store %z16, %lat_out[%li] : memref<1073741824xi16>
        }
      }
    }
    return
  }
}
