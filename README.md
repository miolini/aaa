# Adaptive Audio-visual Autoencoder (AAA)

[![Version](https://img.shields.io/badge/version-v0.1.0-blue)](VERSION)
[![License](https://img.shields.io/badge/license-BSD--4--Clause-lightgrey)](LICENSE)
[![Languages](https://img.shields.io/badge/languages-MLIR%20%7C%20LLVM%20IR-orange)](src/)
[![4K Throughput](https://img.shields.io/badge/4K%202160p-133%20FPS%20%40%2028%25%20CPU-purple)](#benchmarks)
[![WASM SIMD128](https://img.shields.io/badge/WASM%20SIMD128-44%20KB-brightgreen)](site/aaa_decoder.wasm)

AAA is an end-to-end joint neural audio and video codec written exclusively in **MLIR** and **LLVM IR**. Full native-resolution video frames and full native-rate audio frames pass together through **one unified self-adapting joint audio-visual neural autoencoder** into a single compact bitstream, with no block splitting, no 3x3 CNNs, no classical DCT or block motion estimation, no resizing, and no audio resampling.

It runs **4K (3840x2160) at 120+ FPS under 30% CPU load** and compiles from the same architecture-agnostic IR to x86_64, ARM64, RISC-V, GPU targets (PTX, AMDGCN, SPIR-V), and a standalone **44 KB WebAssembly SIMD128** browser decoder.

## Key Breakthroughs

- **100% MLIR and LLVM IR**: Every part of the codec (unified joint audio-visual neural autoencoder, optical flow, range coder, thread pool, CLI, and WASM decoder) is written in `.mlir` and `.ll` with zero C, C++, Rust, or Python source code.
- **One Unified Joint Audio-Visual Neural Network**: Video and audio are processed together inside one shared 4-tap cubic learned lifting autoencoder (`src/mlir/neural_av_ae.mlir`), fusing a unified Joint A/V Core entropy group (`LL_Y`, bidirectional `V <-> A` cross-modal neural coupling, and 6-level 4-tap cubic audio latents) under one shared rate-distortion controller.
- **Bidirectional Cross-Modal Coupling and Orthogonal M/S Stereo**: A 16-dim spatial + temporal-motion visual embedding (`h_V`) predicts audio latents via online leaky sign-LMS (`W_v2a`), while temporal audio deltas (`h_A`) reversibly condition chroma latents (`W_a2v`), paired with exact integer Mid-Side stereo lifting (`S = L - R`, `M = R + (S >> 1)`), synthesis-norm Bark subband scaling with exact 2x Side quantization, and per-subband temporal Wiener + MMSE gain restoration.
- **Full-Frame Neural Compression Without Blocks or 3x3 CNNs**: Whole 4K/1080p video frames and full 44.1/48 kHz audio frames enter 6/7-level 4-tap learned lifting directly, preserving native resolution, sample rate, and full duration down to 100 kbps.
- **Dual-Mode Cross-Scale Latent Gating and MMSE Restoration**: Reconstructed coarse-scale LL and parent latents separate static background from moving regions with zero extra mask bits, locking static latents to reference while selecting per subband between local motion-disocclusion Wiener gating, global subband Wiener gating, and MMSE gain restoration.
- **Continuous Neural Spatial Transformer (STN) Optical Flow**: A compact 30x17 control lattice warps Y, U, and V jointly with continuous bilinear deformation, using split rate-distortion weights (lightweight global pan vs cubic-QP local flow) across static prediction, global pan, local flow, and scene-cut keyframes.
- **Markov + Adaptive Row-Skip 32-Bit Range Coder**: Context-adaptive range coding uses 2-state Markov magnitude clustering, 1-bit adaptive row skip, calibrated zero-biased probability priors, and 1-bit dual-mode gate signaling across parallel entropy groups.
- **Self-Adapting Multi-Agent Nash Equilibrium**: The encoder and an unknown, dynamic set of live decoders continuously adapt joint audio-visual lifting weights and rate-distortion parameters toward Nash equilibrium to balance quality, bitrate, and CPU load.
- **Real-Time 4K 120 FPS Under 30% CPU**: L1-resident SIMD kernels, zero-copy recurrent latent buffers, and single-dispatch atomic-synchronized parallel range coding hit 126 FPS encode at 23.2% CPU (3 threads) and 133 FPS encode / 200 FPS decode (4 threads) at 4K on a laptop CPU, plus a 44 KB freestanding WASM decoder with WebGPU, WebGL2, and WebGL playback.

## How It Works

```text
Full Video Frame (3840x2160 / 1920x1080)  +  Full Audio Frame (44.1 / 48 kHz)
                          \                    /
                Continuous STN Flow Warp + M/S Stereo
                                   |
          ONE Unified Joint Audio-Visual Neural Autoencoder
            (Shared 4-Tap Cubic Learned Lifting Core in MLIR)
                                   |
          Joint A/V Bottleneck: LL_Y -> h_V -> V->A -> Z_A -> h_A -> A->V
            (Dual-Mode Cross-Scale Gate + Temporal Wiener + MMSE Gain)
                                   |
          Unified Markov + Row-Skip 32-Bit Range Coder (Shared A/V RD)
                                   |
                     Compact AAA6 Bitstream (File / WASM)
                                   |
          Direct Full-Frame Unified Client Decoder (Native / WASM)
                     + Nash Utility Feedback to Encoder
```

## Codebase Layout

- [src/mlir/neural_av_ae.mlir](src/mlir/neural_av_ae.mlir): Single unified full-frame joint audio-visual 4-tap cubic learned lifting autoencoder (2D video + 1D audio + integer M/S stereo), bidirectional `V <-> A` cross-modal neural coupling (`W_v2a`, `W_a2v`), dual-mode cross-scale latent gating, and per-subband Wiener + MMSE gain restoration.
- [src/mlir/neural_stn_flow.mlir](src/mlir/neural_stn_flow.mlir): Continuous bilinear STN optical flow solver, 3-way rate-distortion mode selection, and Y/U/V warper.
- [src/mlir/nash_adapt.mlir](src/mlir/nash_adapt.mlir): Shared 2x2 ridge normal-equation solver for online video + audio 4-tap cubic lifting weight adaptation and multi-agent Nash equilibrium controllers.
- [src/mlir/gpu_kernels.mlir](src/mlir/gpu_kernels.mlir): Portable GPU unified video + audio 4-tap cubic lifting kernels lowering to NVVM (PTX), ROCDL (AMDGCN), and SPIR-V.
- [src/llvm/](src/llvm/): Unified 32-bit Markov + row-skip context-adaptive range coder (`bitstream.ll`), joint A/V codec pipeline with energy-coupled R-D controller (`codec.ll`), lock-free thread pool (`threadpool.ll`), freestanding WASM decoder (`wasm_decoder.ll`), and CLI (`main.ll`).
- [site/](site/): Static interactive web gallery (`index.html`), 44 KB `aaa_decoder.wasm`, and 24 Git-LFS `.aaa` streams.

## Quick Start

Requires LLVM/MLIR 23+ (`brew install llvm`), `wasm-ld`, and `ffmpeg` (with `libvmaf`, `psnr`, `apsnr` for evaluation).

```bash
# Build native binary and 44 KB WASM SIMD128 decoder
make build
make wasm

# Run unit, multi-arch CPU (x86_64/aarch64/riscv64), GPU (PTX/AMDGCN/SPIR-V), and WASM tests
make test

# Run 4K 2160p throughput and CPU load benchmark
make bench

# Launch interactive browser gallery (WebGPU -> WebGL2 -> WebGL)
python3 -m http.server 8765 --directory site
```

### CLI

```text
aaa encode     <in.yuv> <out.aaa> <w> <h> <fps> [qp=64] [threads=0] [in.pcm] [sr=0] [ch=0]
aaa encode-cbr <in.yuv> <out.aaa> <w> <h> <fps> <target_kbps> [threads=0] [in.pcm] [sr=0] [ch=0] [aud_qa=0]
aaa decode     <in.aaa> <out.yuv> [threads=0] [out.pcm]
aaa bench      <in.yuv> <width> <height> <frames> [qp=96] [threads=0]
```

## Benchmarks

Measured on Apple M2 Pro (12 cores, 32 GB RAM) with LLVM/MLIR 23.1.4 across full-duration clips at native resolution and native audio rate.

### 4K (3840x2160) Throughput and CPU Load

| Threads | 4K Encode | Encode CPU | 4K Decode | Decode CPU | Bitrate (Ratio) |
|---|---:|---:|---:|---:|---:|
| **3 threads** (`qp=96`) | **126.12 FPS** | **23.2%** | **169.59 FPS** | **23.5%** | 4.34 Mbps (688.5x) |
| **4 threads** (`qp=96`) | **133.45 FPS** | **27.6%** | **200.12 FPS** | **30.5%** | 4.34 Mbps (688.5x) |

### Full-Duration Native CBR Quality (`site/streams/`)

All 24 streams preserve native resolution, native audio rate, and full duration (~10s), and decode bit-identically (`yDiff=0`, `pDiff=0`) in both native and WASM SIMD128 (50 to 52 FPS live WebGPU playback at 4K, up to 185 FPS at 1080p stereo).

| Clip | 100k CBR | 250k CBR | 500k CBR | 1000k CBR | 3000K CBR | 10000K CBR |
|---|---|---|---|---|---|---|
| `sample-10s-2160p.mp4` (4K, 44.1 kHz Mono) | 25.70 dB / VMAF 4.66 / APSNR 39.03 dB | 27.98 dB / VMAF 13.49 / APSNR 48.76 dB | 29.60 dB / VMAF 30.00 / APSNR 57.88 dB | 31.25 dB / VMAF 49.90 / APSNR 65.66 dB | 33.30 dB / VMAF 69.53 / APSNR 76.38 dB | 35.80 dB / VMAF 83.38 / APSNR 83.77 dB |
| `video.mp4` (1080p, 48 kHz Stereo) | 23.49 dB / VMAF 7.03 / APSNR 37.03 dB | 26.84 dB / VMAF 31.06 / APSNR 40.63 dB | 29.17 dB / VMAF 48.02 / APSNR 52.70 dB | 31.80 dB / VMAF 65.36 / APSNR 60.43 dB | 37.13 dB / VMAF 87.36 / APSNR 72.18 dB | 45.65 dB / VMAF 98.65 / APSNR 76.11 dB |
| `Big_Buck_Bunny` (1080p, Video Only) | 25.32 dB / VMAF 9.26 | 26.52 dB / VMAF 16.61 | 27.46 dB / VMAF 25.28 | 28.72 dB / VMAF 36.77 | 30.21 dB / VMAF 56.32 | 33.27 dB / VMAF 79.20 |
| `sample-10s.mp4` (1080p, 44.1 kHz Stereo) | 19.78 dB / VMAF 4.23 / APSNR 45.34 dB | 21.32 dB / VMAF 14.12 / APSNR 50.23 dB | 22.62 dB / VMAF 22.43 / APSNR 54.08 dB | 24.24 dB / VMAF 33.90 / APSNR 58.53 dB | 27.61 dB / VMAF 57.99 / APSNR 67.61 dB | 32.66 dB / VMAF 84.19 / APSNR 69.77 dB |

### Portability

- **CPU**: Cross-compiles to `x86_64`, `aarch64`, `riscv64`, and native `arm64-apple-macosx`.
- **GPU**: Lowers MLIR `scf.parallel` kernels to NVVM, ROCDL, NVIDIA PTX (`sm_80`), AMD RDNA3 (`gfx1100`), and `spirv64`.
- **Web**: Compiles to a freestanding 44 KB `wasm32 + SIMD128` module with zero libc and zero external imports.

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.

## License

BSD 4-Clause License, Copyright (c) 2026 Artem Andreenko. See [LICENSE](LICENSE).
