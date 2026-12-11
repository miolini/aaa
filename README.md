# Adaptive Audio-visual Autoencoder (AAA)

[![Version](https://img.shields.io/badge/version-v0.1.0-blue)](VERSION)
[![License](https://img.shields.io/badge/license-BSD--4--Clause-lightgrey)](LICENSE)
[![Languages](https://img.shields.io/badge/languages-MLIR%20%7C%20LLVM%20IR-orange)](src/)
[![4K Throughput](https://img.shields.io/badge/4K%202160p-125%20FPS%20%40%2026%25%20CPU-purple)](#benchmarks)
[![WASM SIMD128](https://img.shields.io/badge/WASM%20SIMD128-35%20KB-brightgreen)](site/aaa_decoder.wasm)

AAA is an end-to-end neural audio and video codec written exclusively in **MLIR** and **LLVM IR**. Full native-resolution video frames and full native-rate audio frames pass directly through tiny self-adapting neural autoencoders into a compact bitstream, with no block splitting, no 3x3 CNNs, no classical DCT or block motion estimation, no resizing, and no audio resampling.

It runs **4K (3840x2160) at 120+ FPS under 30% CPU load** and compiles from the same architecture-agnostic IR to x86_64, ARM64, RISC-V, GPU targets (PTX, AMDGCN, SPIR-V), and a standalone **38 KB WebAssembly SIMD128** browser decoder.

## Key Breakthroughs

- **100% MLIR and LLVM IR**: Every part of the codec (neural autoencoders, optical flow, range coder, thread pool, CLI, and WASM decoder) is written in `.mlir` and `.ll` with zero C, C++, Rust, or Python source code.
- **Full-Frame Neural Compression Without Blocks or 3x3 CNNs**: Whole 4K/1080p video frames and full 44.1/48 kHz audio frames enter 6/7-level 4-tap learned lifting autoencoders directly, preserving native resolution, sample rate, and full duration down to 100 kbps.
- **Dual-Mode Cross-Scale Latent Gating and MMSE Restoration**: Reconstructed coarse-scale LL and parent latents separate static background from moving regions with zero extra mask bits, locking static latents to reference while selecting per subband between local motion-disocclusion Wiener gating, global subband Wiener gating, and MMSE gain restoration.
- **Continuous Neural Spatial Transformer (STN) Optical Flow**: A compact 30x17 control lattice warps Y, U, and V jointly with continuous bilinear deformation, using split rate-distortion weights (lightweight global pan vs cubic-QP local flow) across static prediction, global pan, local flow, and scene-cut keyframes.
- **Joint Audio-Visual Coding with Integer Mid-Side Stereo Lifting**: Exact integer-invertible Mid-Side stereo lifting (`S = L - R`, `M = R + (S >> 1)`) pairs with an online cross-modal LMS bridge from low-frequency visual features to audio subbands.
- **Markov + Adaptive Row-Skip 32-Bit Range Coder**: Context-adaptive range coding uses 2-state Markov magnitude clustering, 1-bit adaptive row skip, calibrated zero-biased probability priors, and 1-bit dual-mode gate signaling across parallel entropy groups.
- **Self-Adapting Multi-Agent Nash Equilibrium**: The encoder and an unknown, dynamic set of live decoders continuously adapt lifting weights and rate-distortion parameters toward Nash equilibrium to balance quality, bitrate, and CPU load.
- **Real-Time 4K 120 FPS Under 30% CPU**: L1-resident SIMD kernels, zero-copy recurrent latent buffers, and single-dispatch atomic-synchronized parallel range coding hit 125 FPS encode and 182 FPS decode at 4K on a laptop CPU, plus a 38 KB freestanding WASM decoder with WebGPU, WebGL2, and WebGL playback.

## How It Works

```text
Full Video Frame (3840x2160 / 1920x1080)      Full Audio Frame (44.1 / 48 kHz)
                 |                                           |
     Continuous STN Flow Warp                   Cross-Modal Video->Audio Bridge
                 |                                           |
   6/7-Level Learned Lifting AE                  6-Level 1D Learned Lifting AE
                 |                                           |
   Dual-Mode Cross-Scale Gate + MMSE                 M/S Stereo + 7-Band Quant
                 |                                           |
   Markov + Row-Skip Range Coder                     Markov 32-Bit Range Coder
                 \__________________       __________________/
                                    |     |
                         Compact AAA Bitstream
                         (File, Live Stream, or WASM)
                                    |     |
                 Direct Full-Frame Client Decoder (Native / WASM)
                 + Nash Utility Feedback to Encoder
```

## Codebase Layout

- [src/mlir/neural_video_ae.mlir](src/mlir/neural_video_ae.mlir): Full-frame 6/7-level 4-tap learned lifting video autoencoder, dual-mode cross-scale motion-disocclusion and global Wiener latent gating, and MMSE gain quantization.
- [src/mlir/neural_stn_flow.mlir](src/mlir/neural_stn_flow.mlir): Continuous bilinear STN optical flow solver, 3-way rate-distortion mode selection, and Y/U/V warper.
- [src/mlir/neural_audio_ae.mlir](src/mlir/neural_audio_ae.mlir): Full-frame 6-level 1D audio lifting autoencoder, exact integer Mid-Side stereo lifting, and cross-modal video-to-audio LMS bridge.
- [src/mlir/nash_adapt.mlir](src/mlir/nash_adapt.mlir): Online lifting weight adaptation and multi-agent Nash equilibrium controllers.
- [src/mlir/gpu_kernels.mlir](src/mlir/gpu_kernels.mlir): Portable GPU lifting kernels lowering to NVVM (PTX), ROCDL (AMDGCN), and SPIR-V.
- [src/llvm/](src/llvm/): 32-bit Markov + row-skip context-adaptive range coder (`bitstream.ll`), codec pipeline (`codec.ll`), lock-free thread pool (`threadpool.ll`), freestanding WASM decoder (`wasm_decoder.ll`), and CLI (`main.ll`).
- [site/](site/): Static interactive web gallery (`index.html`), 38 KB `aaa_decoder.wasm`, and 16 Git-LFS `.aaa` streams.

## Quick Start

Requires LLVM/MLIR 23+ (`brew install llvm`), `wasm-ld`, and `ffmpeg` (with `libvmaf`, `psnr`, `apsnr` for evaluation).

```bash
# Build native binary and 38 KB WASM SIMD128 decoder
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
| **4 threads** (`qp=96`) | **124.96 FPS** | **27.3%** | **181.71 FPS** | **30.2%** | 4.34 Mbps (688.5x) |
| **3 threads** (`qp=96`) | **118.78 FPS** | **22.9%** | **161.00 FPS** | **23.3%** | 4.34 Mbps (688.5x) |

### Full-Duration Native CBR Quality (`site/streams/`)

All 16 streams preserve native resolution, native audio rate, and full duration (~10s), and decode bit-identically (`yDiff=0`, `pDiff=0`) in both native and WASM SIMD128 (43.3 to 46.8 FPS single-threaded at 4K, 83.0 to 214.6 FPS at 1080p).

| Clip | 100k CBR | 250k CBR | 3000K CBR | 10000K CBR |
|---|---|---|---|---|
| `sample-10s-2160p.mp4` (4K, 44.1 kHz Mono) | 25.67 dB / VMAF 2.60 / APSNR 37.57 dB | 27.84 dB / VMAF 12.92 / APSNR 47.35 dB | 33.23 dB / VMAF 69.99 / APSNR 70.14 dB | 35.80 dB / VMAF 83.38 / APSNR 70.14 dB |
| `video.mp4` (1080p, 48 kHz Stereo) | 23.77 dB / VMAF 6.24 / APSNR 27.68 dB | 27.00 dB / VMAF 30.31 / APSNR 39.24 dB | 37.04 dB / VMAF 86.96 / APSNR 63.81 dB | 45.70 dB / VMAF 98.64 / APSNR 63.81 dB |
| `Big_Buck_Bunny` (1080p, Video Only) | 25.32 dB / VMAF 9.26 | 26.52 dB / VMAF 16.61 | 30.21 dB / VMAF 56.32 | 33.27 dB / VMAF 79.20 |
| `sample-10s.mp4` (1080p, 44.1 kHz Stereo) | 19.75 dB / VMAF 4.13 / APSNR 45.42 dB | 21.24 dB / VMAF 14.03 / APSNR 50.23 dB | 27.61 dB / VMAF 58.03 / APSNR 66.32 dB | 32.67 dB / VMAF 84.23 / APSNR 66.32 dB |

### Portability

- **CPU**: Cross-compiles to `x86_64`, `aarch64`, `riscv64`, and native `arm64-apple-macosx`.
- **GPU**: Lowers MLIR `scf.parallel` kernels to NVVM, ROCDL, NVIDIA PTX (`sm_80`), AMD RDNA3 (`gfx1100`), and `spirv64`.
- **Web**: Compiles to a freestanding 38 KB `wasm32 + SIMD128` module with zero libc and zero external imports.

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.

## License

BSD 4-Clause License, Copyright (c) 2026 Artem Andreenko. See [LICENSE](LICENSE).
