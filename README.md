# Adaptive Audio-visual Autoencoder (AAA)

[![Version](https://img.shields.io/badge/version-v0.2.0--AAA9-blue)](VERSION)
[![License](https://img.shields.io/badge/license-BSD--4--Clause-lightgrey)](LICENSE)
[![Languages](https://img.shields.io/badge/languages-MLIR%20%7C%20LLVM%20IR-orange)](src/)
[![WASM SIMD128](https://img.shields.io/badge/WASM%20SIMD128-15%20KB-brightgreen)](site/aaa_decoder.wasm)
[![Live Demo](https://img.shields.io/badge/live%20demo-miolini.github.io%2Faaa-teal)](https://miolini.github.io/aaa/)

AAA (v9 / `AAA9`) is a true end-to-end nonlinear joint audio-visual neural codec written exclusively in **MLIR** and **LLVM IR**. Full native-resolution video frames and full native-rate audio frames pass directly through a learned 4,096-parameter (16 KB) nonlinear neural autoencoder with SiLU/tanh/sigmoid activations, bidirectional Cross-Modal FiLM, a shared residual bottleneck MLP, a real recurrent GRU cell, and a learned neural entropy model (`P_psi`) driving a 32-bit Laplacian range coder.

There are **zero** classical lifting wavelets, **zero** DCT/IDCT transforms, **zero** 3x3 CNNs, **zero** block splitting, **zero** video resizing, **zero** audio resampling, and **zero** C/C++/Rust/Python source files under `src/` or `tests/`.

## Architecture (`AAA9`)

- **100% Pure MLIR and LLVM IR**: Every kernel, activation, backpropagation pass, Adam optimizer step, entropy model, range coder, thread pool, CLI, and WASM decoder is written strictly in `.mlir` and `.ll`.
- **Freestanding Smooth Nonlinearities**: Zero `libm` dependencies (`tanh_r`, `sigmoid_r`, `silu_r`), guaranteeing bit-exact parity across native CPU, GPU, and freestanding `wasm32 + SIMD128`.
- **Unified Joint A/V Neural Autoencoder (`src/mlir/neural_av_ae.mlir`)**:
  - Full-frame video analysis encoder `E^V_theta` (separable 1D learned projections + SiLU) and full-frame native-rate audio analysis encoder `E^A_theta` (44.1 / 48 kHz 1D learned projections + SiLU).
  - Bidirectional Cross-Modal FiLM (`Audio <-> Video` global nonlinear feature modulation).
  - Shared-weight 2-layer Residual SiLU Bottleneck MLP (`16 -> 16 -> 8`) and Decoder MLP (`8 -> 16 -> 16`).
  - Residual Gated Recurrent Unit (GRU) temporal latent memory across GOP frames.
  - Zero-phase-shift centered bilinear nonlinear video synthesis `D^V_phi` and continuous 1D nonlinear audio synthesis `D^A_phi`.
- **Learned Neural Entropy Model `P_psi` + Range Coder (`src/llvm/bitstream.ll`)**: Causal `8 -> 8 -> SiLU -> 2` MLP predicts Laplacian `(mu, sigma)` per latent element, paired with a 2nd-order Pade Laplacian probability mapping and a token-level neural occupancy gate.
- **Real Analytical Backpropagation + STE + Adam (`src/mlir/nash_adapt.mlir`)**: End-to-end gradient computation with Straight-Through Estimator quantization, Adam updates, Laplacian NLL entropy training, and multi-agent Nash equilibrium controllers. Trained 16 KB neural weights are embedded directly in each `.aaa` stream header.
- **Portable GPU and WebAssembly Compilation**: MLIR `scf.parallel` GPU kernels (`src/mlir/gpu_kernels.mlir`) lower to NVVM/PTX (`sm_80`), ROCDL/AMDGCN (`gfx1100`), and `spirv64`. The freestanding browser decoder compiles to a **15 KB** `wasm32 + SIMD128` module with **WebGPU -> WebGL2 -> WebGL** display acceleration.

## Pipeline

```text
Full Video Frame (3840x2160 / 1920x1080)  +  Full Audio Frame (44.1 / 48 kHz)
                          \                    /
         E^V_theta (1D Separable + SiLU)   E^A_theta (1D Strided + SiLU)
                           \                  /
                 Bidirectional Cross-Modal FiLM (V <-> A)
                                    |
        Shared 2-Layer Residual SiLU Bottleneck MLP + Residual GRU Cell
                                    |
         Learned Neural Entropy MLP P_psi -> 32-Bit Laplacian Range Coder
                                    |
                AAA9 Bitstream (32B Header + 16 KB Weights + Latents)
                                    |
           Shared Dec MLP + GRU + Continuous Nonlinear Synthesis D_phi
```

## Codebase Layout

- [src/mlir/neural_av_ae.mlir](src/mlir/neural_av_ae.mlir): Full-frame nonlinear video/audio encoders, bidirectional Cross-Modal FiLM, shared Residual SiLU MLPs, Residual GRU cell, learned entropy MLP `P_psi`, and continuous nonlinear decoders.
- [src/mlir/nash_adapt.mlir](src/mlir/nash_adapt.mlir): Exact analytical backpropagation + STE for video, audio, and `P_psi` entropy NLL, Adam optimizer, and multi-agent Nash equilibrium controllers.
- [src/mlir/gpu_kernels.mlir](src/mlir/gpu_kernels.mlir): Portable MLIR `scf.parallel` GPU kernels lowering to NVVM (PTX `sm_80`), ROCDL (AMDGCN `gfx1100`), and `spirv64`.
- [src/llvm/](src/llvm/): Neural-driven 32-bit Laplacian range coder with occupancy gate (`bitstream.ll`), joint A/V codec & CBR/training driver (`codec.ll`), lock-free thread pool (`threadpool.ll`), freestanding 15 KB WASM decoder (`wasm_decoder.ll`), and CLI (`main.ll`).
- [site/](site/): Static interactive gallery (`index.html`), 15 KB `aaa_decoder.wasm`, and 24 Git-LFS `.aaa` streams.

## Quick Start

Requires LLVM/MLIR 23+ (`brew install llvm`), `wasm-ld`, and `ffmpeg` (for evaluation).

```bash
# Build native binary and 15 KB WASM SIMD128 decoder
make build
make wasm

# Run unit, multi-arch CPU (x86_64/aarch64/riscv64), GPU (PTX/AMDGCN/SPIR-V), and WASM tests
make test

# Run 4K 2160p throughput and CPU load benchmark
make bench

# Train 16 KB AAA9 neural weights on a raw YUV (+ optional PCM) stream
./build/aaa train in.yuv 1920 1080 100 build/aaa9_weights.bin in.pcm 44100 2

# Launch interactive browser gallery (WebGPU -> WebGL2 -> WebGL)
python3 -m http.server 8765 --directory site
```

### CLI

```text
aaa train      <in.yuv> <w> <h> <steps> <out_w.bin> [in.pcm] [sr=0] [ch=0]
aaa encode     <in.yuv> <out.aaa> <w> <h> <fps> [qp=8] [thr=0] [in.pcm] [sr=0] [ch=0]
aaa encode-cbr <in.yuv> <out.aaa> <w> <h> <fps> <kbps> [thr=0] [in.pcm] [sr=0] [ch=0]
aaa decode     <in.aaa> <out.yuv> [thr=0] [out.pcm]
aaa bench      <in.yuv> <w> <h> <frames> [qp=32] [thr=0]
```

## Benchmarks (Honest Measured `AAA9` Baseline)

Measured on Apple M2 Pro (12 cores, 32 GB RAM) with LLVM/MLIR 23.1.4 across full-duration clips at native resolution and native audio rate.

### Throughput and CPU Load (CPU Fallback vs MLIR GPU Targets)

Because `AAA9` executes genuine multi-layer nonlinear neural inference (SiLU MLPs, Residual GRU, neural entropy MLP) on every latent token, pure CPU execution on 4 threads runs at 23 to 45 FPS on 4K (within the 30% CPU envelope) and 80 to 188 FPS on 1080p. Reaching 4K 120 FPS with full nonlinear neural layers requires executing the MLIR GPU kernels (`src/mlir/gpu_kernels.mlir`, compiled to NVPTX `sm_80`, AMDGCN `gfx1100`, and `spirv64`) on a native GPU runtime.

| Resolution / Workload | Threads | Encode FPS | Decode FPS | CPU Load |
|---|---:|---:|---:|---:|
| 4K `3840x2160` (`make bench`, `qp=96`) | 3 | 20.47 FPS | 9.79 FPS | 19.3% |
| 4K `3840x2160` (`make bench`, `qp=96`) | 4 | 23.21 FPS | 11.88 FPS | 23.1% |
| 4K `3840x2160` CBR (`100k` to `10000K`) | 4 | 36.0 to 45.1 FPS | 14.1 to 14.9 FPS | <= 25% |
| 1080p `1920x1080` CBR (`100k` to `10000K`) | 4 | 80.8 to 188.7 FPS | 43.3 to 63.9 FPS | <= 29% |

### Full-Duration Native CBR Quality (`site/streams/`)

All 24 streams preserve native resolution, native audio rate, and full duration (~10s), embed their self-adapted 16 KB neural weights, and decode bit-identically (`yDiff=0`, `pDiff=0`) in both native and freestanding 15 KB WASM SIMD128. Direct 16-bit PCM audio APSNR measured on `sample_3000K` is **35.58 dB** (`RMSE=545.2`).

| Clip | 100k CBR | 250k CBR | 500k CBR | 1000k CBR | 3000K CBR | 10000K CBR |
|---|---|---|---|---|---|---|
| `sample-10s-2160p.mp4` (4K, 44.1 kHz Mono) | 12.13 dB (414.5 kbps) | 13.21 dB (749.0 kbps) | 15.24 dB (1291.5 kbps) | 17.94 dB (2185.3 kbps) | 25.28 dB (6292.2 kbps) | 25.97 dB (12671.5 kbps) |
| `Big_Buck_Bunny` (1080p, Video Only) | 21.62 dB (148.8 kbps) | 23.67 dB (314.9 kbps) | 24.30 dB (528.0 kbps) | 24.75 dB (1034.4 kbps) | 24.93 dB (3085.9 kbps) | 24.95 dB (10207.1 kbps) |
| `video.mp4` (1080p, 48 kHz Stereo) | 12.06 dB (119.7 kbps) | 16.97 dB (309.1 kbps) | 19.81 dB (557.1 kbps) | 21.34 dB (1085.0 kbps) | 21.79 dB (3150.3 kbps) | 21.81 dB (9876.8 kbps) |
| `sample-10s.mp4` (1080p, 44.1 kHz Stereo) | 14.77 dB (261.7 kbps) | 17.82 dB (391.3 kbps) | 19.08 dB (645.1 kbps) | 19.39 dB (1135.1 kbps) | 19.52 dB (3166.2 kbps) | 19.54 dB (10828.0 kbps) |

Note on current `AAA9` quality bottleneck: because `AAA9` currently downsamples spatial luma 8x (`1` latent token per `8x8` region = `240x135` latent grid on 1080p) with only 4,096 total weights, high-frequency spatial detail saturates around `20 to 26 dB` PSNR (and low VMAF) at high bitrates. Scaling to multi-scale hierarchical neural latents (stride-2/4/8) with GPU dispatch is the clear next research step.

### Portability

- **CPU**: Cross-compiles to `x86_64`, `aarch64`, `riscv64`, and native `arm64-apple-macosx`.
- **GPU**: Lowers MLIR `scf.parallel` kernels to NVVM, ROCDL, NVIDIA PTX (`sm_80`), AMD RDNA3 (`gfx1100`), and `spirv64`.
- **Web**: Compiles to a freestanding **15 KB** `wasm32 + SIMD128` module with zero libc and zero external imports.

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.

## License

BSD 4-Clause License, Copyright (c) 2026 Artem Andreenko. See [LICENSE](LICENSE).
