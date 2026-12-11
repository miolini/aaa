// Adaptive Audio-visual Autoencoder (AAA10) — Pure MLIR GPU Kernels
// Lowers via `gpu-map-parallel-loops`, `convert-parallel-loops-to-gpu`, `gpu-kernel-outlining`
// to NVVM (NVIDIA PTX sm_80), ROCDL (AMD RDNA3 gfx1100), and SPIR-V 64.
// Executes AAA10 Multi-Scale Nonlinear Video Synthesis D^V_phi (11->24->6+skip) and Adam on GPU threads!

module {
  func.func @aaa10_gpu_video_dec_synthesis(
      %in11_all: memref<1073741824xf32>,
      %w: memref<4096xf32>,
      %out6_all: memref<1073741824xf32>,
      %n_quads: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c6 = arith.constant 6 : index
    %c11 = arith.constant 11 : index
    %c24 = arith.constant 24 : index
    %c704 = arith.constant 704 : index
    %c968 = arith.constant 968 : index
    %c992 = arith.constant 992 : index
    %c1136 = arith.constant 1136 : index
    %c1142 = arith.constant 1142 : index
    %f05 = arith.constant 0.5 : f32
    %f1  = arith.constant 1.0 : f32
    %nq  = arith.index_cast %n_quads : i64 to index

    scf.parallel (%q) = (%c0) to (%nq) step (%c1) {
      %ib = arith.muli %q, %c11 : index
      %ob = arith.muli %q, %c6 : index
      scf.for %o = %c0 to %c6 step %c1 {
        %bi = arith.addi %c1136, %o : index
        %bv = memref.load %w[%bi] : memref<4096xf32>
        %o24 = arith.muli %o, %c24 : index
        %wb2 = arith.addi %c992, %o24 : index
        %acc0 = scf.for %h = %c0 to %c24 step %c1 iter_args(%s = %bv) -> (f32) {
          %b1i = arith.addi %c968, %h : index
          %b1v = memref.load %w[%b1i] : memref<4096xf32>
          %h11 = arith.muli %h, %c11 : index
          %wb1 = arith.addi %c704, %h11 : index
          %ha = scf.for %c = %c0 to %c11 step %c1 iter_args(%hs = %b1v) -> (f32) {
            %wi = arith.addi %wb1, %c : index
            %ii = arith.addi %ib, %c : index
            %wv = memref.load %w[%wi] : memref<4096xf32>
            %iv = memref.load %in11_all[%ii] : memref<1073741824xf32>
            %pr = arith.mulf %wv, %iv : f32
            %ns = arith.addf %hs, %pr : f32
            scf.yield %ns : f32
          }
          %ax = math.absf %ha : f32
          %dn = arith.addf %f1, %ax : f32
          %th = arith.divf %ha, %dn : f32
          %s1 = arith.addf %f1, %th : f32
          %sg = arith.mulf %f05, %s1 : f32
          %ao = arith.mulf %ha, %sg : f32
          %w2i = arith.addi %wb2, %h : index
          %w2v = memref.load %w[%w2i] : memref<4096xf32>
          %pr2 = arith.mulf %w2v, %ao : f32
          %ns2 = arith.addf %s, %pr2 : f32
          scf.yield %ns2 : f32
        }
        %o11 = arith.muli %o, %c11 : index
        %wsb = arith.addi %c1142, %o11 : index
        %acc = scf.for %c = %c0 to %c11 step %c1 iter_args(%s = %acc0) -> (f32) {
          %wi = arith.addi %wsb, %c : index
          %ii = arith.addi %ib, %c : index
          %wv = memref.load %w[%wi] : memref<4096xf32>
          %iv = memref.load %in11_all[%ii] : memref<1073741824xf32>
          %pr = arith.mulf %wv, %iv : f32
          %ns = arith.addf %s, %pr : f32
          scf.yield %ns : f32
        }
        %ax = math.absf %acc : f32
        %dn = arith.addf %f1, %ax : f32
        %yv = arith.divf %acc, %dn : f32
        %oi = arith.addi %ob, %o : index
        memref.store %yv, %out6_all[%oi] : memref<1073741824xf32>
      }
      scf.reduce
    }
    return
  }

  func.func @aaa10_gpu_adam_step(
      %w: memref<4096xf32>,
      %grad: memref<4096xf32>,
      %m: memref<4096xf32>,
      %v: memref<4096xf32>,
      %lr: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4096 = arith.constant 4096 : index
    %f0 = arith.constant 0.0 : f32
    %b1 = arith.constant 0.9 : f32
    %ob1 = arith.constant 0.1 : f32
    %b2 = arith.constant 0.999 : f32
    %ob2 = arith.constant 0.001 : f32
    %eps = arith.constant 1.0e-06 : f32

    scf.parallel (%i) = (%c0) to (%c4096) step (%c1) {
      %g  = memref.load %grad[%i] : memref<4096xf32>
      %m0 = memref.load %m[%i] : memref<4096xf32>
      %v0 = memref.load %v[%i] : memref<4096xf32>
      %m1 = arith.mulf %b1, %m0 : f32
      %m2 = arith.mulf %ob1, %g : f32
      %mn = arith.addf %m1, %m2 : f32
      %g2 = arith.mulf %g, %g : f32
      %v1 = arith.mulf %b2, %v0 : f32
      %v2 = arith.mulf %ob2, %g2 : f32
      %vn = arith.addf %v1, %v2 : f32
      memref.store %mn, %m[%i] : memref<4096xf32>
      memref.store %vn, %v[%i] : memref<4096xf32>
      %sv = math.sqrt %vn : f32
      %dn = arith.addf %sv, %eps : f32
      %st = arith.divf %mn, %dn : f32
      %dl = arith.mulf %lr, %st : f32
      %w0 = memref.load %w[%i] : memref<4096xf32>
      %wn = arith.subf %w0, %dl : f32
      memref.store %wn, %w[%i] : memref<4096xf32>
      memref.store %f0, %grad[%i] : memref<4096xf32>
      scf.reduce
    }
    return
  }
}
