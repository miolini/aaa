# Adaptive Audio-visual Autoencoder (AAA)

[![Version](https://img.shields.io/badge/version-v0.3.0--AAA10-blue)](VERSION)
[![License](https://img.shields.io/badge/license-BSD--4--Clause-lightgrey)](LICENSE)
[![Languages](https://img.shields.io/badge/languages-MLIR%20%7C%20LLVM%20IR-orange)](src/)
[![WASM SIMD128](https://img.shields.io/badge/WASM%20SIMD128-18%20KB-brightgreen)](site/aaa_decoder.wasm)
[![Live Demo](https://img.shields.io/badge/live%20demo-miolini.github.io%2Faaa-teal)](https://miolini.github.io/aaa/)

AAA (v10 / `AA10`) is a true end-to-end hierarchical nonlinear joint audio-visual neural codec written exclusively in **MLIR** and **LLVM IR**. Full native-resolution video frames and full native-rate audio frames pass directly through a learned 4,096-parameter (16 KB) multi-scale nonlinear neural autoencoder with SiLU/tanh/sigmoid activations, bidirectional Cross-Modal FiLM, a Gershgorin-stable Residual GRU, a 3-output learned neural entropy model (`P_psi`) driving a 32-bit Laplacian range coder, and live **WebGPU Compute** neural synthesis in the browser.

There are **zero** classical lifting wavelets, **zero** DCT/IDCT transforms, **zero** 3x3 CNNs, **zero** block splitting, **zero** video resizing, **zero** audio resampling, **zero** classical EWMA entropy gates, and **zero** C/C++/Rust/Python source files under `src/` or `tests/`.

## Architecture (`AAA10`)

- **100% Pure MLIR and LLVM IR**: Every kernel, activation, backpropagation pass, Adam optimizer step, entropy model, range coder, thread pool, CLI, and WASM decoder is written strictly in `.mlir` and `.ll`.
- **Freestanding Smooth Nonlinearities**: Zero `libm` dependencies (`tanh_r`, `sigmoid_r`, `silu_r`), guaranteeing bit-exact parity (`yDiff=0`, `pDiff=0`) across native CPU, GPU, and freestanding `wasm32 + SIMD128`.
- **3-Scale Hierarchical Full-Frame Video + 2-Scale Audio Neural Autoencoder (`src/mlir/neural_av_ae.mlir`)**:
  - **Video Encoder `E^V_theta`**: Full-frame hierarchical residual pyramid at `H/8 x W/8` (6 ch, `6 -> 24 -> 6` + `A->V` FiLM + Residual GRU), `H/4 x W/4` (3 ch, `6 -> 16 -> 3` on zero-mean `q1 - q2` residual), and `H/2 x W/2` (2 ch, `6 -> 16 -> 2` on zero-mean `q0 - q1` Nyquist residual).
  - **Video Decoder `D^V_phi`**: Full-Nyquist `11 -> 24 -> SiLU -> 6` + linear skip `Ws[6x11]` + `tanh_r` synthesizing every `2x2` pixel quad `[Y00, Y01, Y10, Y11, U, V]` from centered-bilinear S2+S1 and exact S0 (~68 MACs/pixel).
  - **Audio Autoencoder `E^A_theta / D^A_phi`**: Native-rate (`44.1 / 48 kHz`) 2-scale hierarchical 1D neural autoencoder (`N/8` 4 ch with `V->A` FiLM + `N/2` 2 ch -> `6 -> 16 -> 4` + skip).
- **100% End-to-End Trained Parameters (`src/mlir/nash_adapt.mlir`)**:
  - Zero frozen layers and zero train/inference mismatch: exact analytical backpropagation + STE + Adam trains all S0/S1/S2 encoders, `D^V_phi` + skip, `E^A_theta / D^A_phi`, bidirectional FiLM (`A->V` and `V->A`), consecutive-frame GRU + temporal decay BPTT (with Gershgorin contraction projection `||Wp||_inf <= 0.995`), and 3-output `P_psi` NLL+BCE.
  - Matryoshka progressive scale dropout (25% S2-only, 25% S2+S1, 50% S2+S1+S0) with spatial-area-weighted L1 sparsity (`1x : 4x : 12x`).
- **3-Output Neural Entropy Model `P_psi` + Range Coder (`src/llvm/bitstream.ll`)**:
  - Causal `8 -> 8 -> SiLU -> 3` MLP predicts `(mu, sigma, occ_prob)` conditioned on spatial neighbors, `scale_id`, neighbor activity, and frame type, replacing classical EWMA occupancy gates.
  - Paired with 1-bit scale/row activity skipping and a 32-bit carry-safe Laplacian range coder.
- **Live WebGPU Compute + Portable MLIR GPU Targets (`src/mlir/gpu_kernels.mlir`, `site/index.html`)**:
  - MLIR `scf.parallel` kernels lower to NVVM/PTX (`sm_80`), ROCDL/AMDGCN (`gfx1100`), and `spirv64`.
  - In the browser, the **18 KB** freestanding `wasm32 + SIMD128` decoder exports `w[4096]` and decoded 3-scale latents (`z2`, `z1`, `z0`) directly to a live **WGSL WebGPU Compute Shader** that executes `D^V_phi` on the GPU (`WebGPU Compute -> WebGL2 -> WebGL`).

## Pipeline

```text
Full Video Frame (3840x2160 / 1920x1080)  +  Full Audio Frame (44.1 / 48 kHz)
                          \                    /
   E^V_theta (S2 H/8 + S1 H/4 + S0 H/2)   E^A_theta (S2 N/8 + S0 N/2)
                           \                  /
                 Bidirectional Cross-Modal FiLM (V <-> A)
                                    |
     Gershgorin-Stable Residual GRU (S2) + Learned Temporal Recurrence (S1/S0)
                                    |
    3-Output Neural Entropy MLP P_psi (mu, sigma, occ) -> 32-Bit Range Coder
                                    |
                AA10 Bitstream (32B Header + 16 KB Weights + Latents)
                                    |
    D^V_phi (11->24->6+skip, CPU SIMD / WebGPU Compute) + D^A_phi (6->16->4+skip)
```

## Codebase Layout

- [src/mlir/neural_av_ae.mlir](src/mlir/neural_av_ae.mlir): 3-scale video and 2-scale audio neural autoencoders, bidirectional Cross-Modal FiLM, Residual GRU, learned temporal recurrence, and 3-output `P_psi`.
- [src/mlir/nash_adapt.mlir](src/mlir/nash_adapt.mlir): Exact end-to-end analytical backpropagation + STE + Matryoshka dropout, consecutive-frame GRU BPTT, 3-output `P_psi` NLL+BCE, Adam with Gershgorin spectral projection, and Nash equilibrium controllers.
- [src/mlir/gpu_kernels.mlir](src/mlir/gpu_kernels.mlir): Register-only MLIR `scf.parallel` GPU kernels lowering to NVVM (PTX `sm_80`), ROCDL (AMDGCN `gfx1100`), and `spirv64`.
- [src/llvm/](src/llvm/): 3-output neural-driven 32-bit Laplacian range coder (`bitstream.ll`), joint A/V codec & PI CBR/training driver (`codec.ll`), lock-free thread pool (`threadpool.ll`), freestanding 18 KB WASM decoder (`wasm_decoder.ll`), and CLI (`main.ll`).
- [site/](site/): Static interactive gallery (`index.html` with live WebGPU Compute neural synthesis), 18 KB `aaa_decoder.wasm`, and 24 Git-LFS `.aaa` streams.

## Quick Start

Requires LLVM/MLIR 23+ (`brew install llvm`), `wasm-ld`, and `ffmpeg` (for evaluation).

```bash
# Build native binary and 18 KB WASM SIMD128 decoder
make build
make wasm

# Run unit, multi-arch CPU (x86_64/aarch64/riscv64), GPU (PTX/AMDGCN/SPIR-V), and WASM tests
make test

# Run 4K 2160p throughput and CPU load benchmark
make bench

# Train 16 KB AAA10 neural weights on a raw YUV (+ optional PCM) stream
./build/aaa train in.yuv 1920 1080 320 build/aaa10_weights.bin in.pcm 44100 2

# Launch interactive browser gallery (WebGPU Compute -> WebGL2 -> WebGL)
python3 -m http.server 8765 --directory site
```

### CLI

```text
aaa train      <in.yuv> <w> <h> <steps> <out_w.bin> [in.pcm] [sr=0] [ch=0]
aaa encode     <in.yuv> <out.aaa> <w> <h> <fps> [qp=8] [thr=0] [in.pcm] [sr=0] [ch=0]
aaa encode-cbr <in.yuv> <out.aaa> <w> <h> <fps> <kbps> [thr=0] [in.pcm] [sr=0] [ch=0]
aaa decode     <in.aaa> <out.yuv> [thr=0] [out.pcm]
aaa bench      <in.yuv> <w> <h> <frames> [qp=96] [thr=0]
```

## Benchmarks (Honest Measured `AAA10` Results)

Measured on Apple M2 Pro (12 cores, 32 GB RAM) with LLVM/MLIR 23.1.4 across full-duration clips at native resolution and native audio rate.

### Throughput and CPU Load

On 4 CPU threads (within the 30% CPU load envelope), `AAA10` encodes 1080p at **35.6 to 140.4 FPS** and 4K at **14.6 to 35.6 FPS** while executing full 3-scale nonlinear neural inference and 3-output neural entropy coding. In the browser, `D^V_phi` runs live in a **WGSL WebGPU Compute Shader**; reaching 4K 120 FPS natively requires dispatching `src/mlir/gpu_kernels.mlir` on a native GPU runtime.

### Full-Duration Native CBR Quality (`site/streams/`)

All 24 streams preserve native resolution, native audio rate, and full duration (~10s), embed their self-adapted 16 KB `AAA10` neural weights, and decode bit-identically (`yDiff=0`, `pDiff=0`) in both native and freestanding 18 KB WASM SIMD128. Audio APSNR is measured directly on 16-bit PCM (`10 * log10(32767^2 / MSE)`): `sample-10s` achieves **36.71 to 43.11 dB** (44.1 kHz stereo), `video` achieves **23.52 to 29.47 dB** (48 kHz stereo), and `4k` achieves **22.08 to 32.11 dB** (44.1 kHz mono).

| Clip | 100k CBR | 250k CBR | 500k CBR | 1000k CBR | 3000K CBR | 10000K CBR |
|---|---|---|---|---|---|---|
| `video.mp4` (1080p, 48 kHz Stereo) | 11.20 dB / 0.00 VMAF (128.8k) | 12.56 dB / 0.11 VMAF (252.4k) | 14.32 dB / 0.30 VMAF (502.4k) | 17.65 dB / 0.89 VMAF (1007.0k) | **22.09 dB / 21.91 VMAF** (3012.9k) | **27.66 dB / 47.94 VMAF** (10029.3k) |
| `Big_Buck_Bunny` (1080p, Video Only) | 18.58 dB / 7.25 VMAF (115.6k) | 20.71 dB / 8.25 VMAF (269.8k) | 22.04 dB / 8.30 VMAF (517.0k) | 23.42 dB / 6.88 VMAF (1039.2k) | **25.00 dB / 9.53 VMAF** (3024.8k) | **27.92 dB / 21.69 VMAF** (10011.1k) |
| `sample-10s.mp4` (1080p, 44.1 kHz Stereo) | 14.66 dB / 1.59 VMAF (111.7k) | 16.20 dB / 0.77 VMAF (268.3k) | 17.20 dB / 0.82 VMAF (530.7k) | 18.29 dB / 1.42 VMAF (1033.5k) | 20.04 dB / 1.85 VMAF (3052.0k) | **21.74 dB / 15.18 VMAF** (10063.6k) |
| `sample-10s-2160p.mp4` (4K, 44.1 kHz Mono) | 10.79 dB / 0.00 VMAF (133.3k) | 11.50 dB / 0.00 VMAF (320.9k) | 13.21 dB / 0.19 VMAF (624.5k) | 15.11 dB / 0.02 VMAF (1167.9k) | 17.98 dB / 3.30 VMAF (3105.4k) | **22.69 dB / 20.99 VMAF** (10093.8k) |

### Portability

- **CPU**: Cross-compiles to `x86_64`, `aarch64`, `riscv64`, and native `arm64-apple-macosx`.
- **GPU**: Lowers MLIR `scf.parallel` kernels to NVVM, ROCDL, NVIDIA PTX (`sm_80`), AMD RDNA3 (`gfx1100`), and `spirv64`.
- **Web**: Compiles to a freestanding **18 KB** `wasm32 + SIMD128` module with zero libc and zero external imports, driving live **WebGPU Compute** neural synthesis (`WebGPU Compute -> WebGL2 -> WebGL`).

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.

## License

BSD 4-Clause License, Copyright (c) 2026 Artem Andreenko. See [LICENSE](LICENSE).
