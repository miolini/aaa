# Adaptive Audio-visual Autoencoder (AAA)

[![Version](https://img.shields.io/badge/version-v0.1.0-blue)](VERSION)
[![License](https://img.shields.io/badge/license-BSD--4--Clause-lightgrey)](LICENSE)
[![Languages](https://img.shields.io/badge/languages-MLIR%20%7C%20LLVM%20IR-orange)](src/)
[![4K Throughput](https://img.shields.io/badge/4K%202160p-125%20FPS%20%40%2026%25%20CPU-purple)](#benchmarks)
[![WASM SIMD128](https://img.shields.io/badge/WASM%20SIMD128-35%20KB-brightgreen)](site/aaa_decoder.wasm)

AAA is an end-to-end neural audio and video codec written exclusively in **MLIR** and **LLVM IR**. Full native-resolution video frames and full native-rate audio frames pass directly through tiny self-adapting neural autoencoders into a compact bitstream, with no block splitting, no 3x3 CNNs, no classical DCT or block motion estimation, no resizing, and no audio resampling.

It runs **4K (3840x2160) at 120+ FPS under 30% CPU load** and compiles from the same architecture-agnostic IR to x86_64, ARM64, RISC-V, GPU targets (PTX, AMDGCN, SPIR-V), and a standalone **35 KB WebAssembly SIMD128** browser decoder.

## Key Breakthroughs

- **100% MLIR and LLVM IR**: Every part of the codec (neural autoencoders, optical flow, range coder, thread pool, CLI, and WASM decoder) is written in `.mlir` and `.ll` with zero C, C++, Rust, or Python source code.
- **Full-Frame Neural Compression Without Blocks or 3x3 CNNs**: Whole 4K/1080p video frames and full 44.1/48 kHz audio frames enter 6/7-level 4-tap learned lifting autoencoders directly, preserving native resolution, sample rate, and full duration down to 100 kbps.
- **Direct Latent-Space Temporal Gating and MMSE Restoration**: Temporal Wiener gating and per-subband MMSE gain restoration operate directly on neural latents, eliminating deadzone shrinkage bias and ringing without pixel-domain CNN post-filters.
- **Continuous Neural Spatial Transformer (STN) Optical Flow**: A compact 30x17 control lattice warps Y, U, and V jointly with continuous bilinear deformation, selecting per frame between static prediction, global pan, local flow, or a scene-cut keyframe.
- **Joint Audio-Visual Coding**: Shared low-frequency visual features predict audio subbands via an online LMS bridge, while audio salience informs video rate control.
- **Self-Adapting Multi-Agent Nash Equilibrium**: The encoder and an unknown, dynamic set of live decoders continuously adapt lifting weights and rate-distortion parameters toward Nash equilibrium to balance quality, bitrate, and CPU load.
- **Real-Time 4K 120 FPS Under 30% CPU**: L1-resident SIMD kernels, zero-copy recurrent latent buffers, and lock-free parallel range coding hit 125 FPS encode and 193 FPS decode at 4K on a laptop CPU, plus a 35 KB freestanding WASM decoder with WebGPU, WebGL2, and WebGL playback.

## How It Works

```text
Full Video Frame (3840x2160 / 1920x1080)      Full Audio Frame (44.1 / 48 kHz)
                 |                                           |
     Continuous STN Flow Warp                   Cross-Modal Video->Audio Bridge
                 |                                           |
   6/7-Level Learned Lifting AE                  6-Level 1D Learned Lifting AE
                 |                                           |
   Latent Wiener Gate + MMSE Gain                    7-Band Perceptual Quant
                 |                                           |
   Parallel 32-Bit Range Coder                        32-Bit Range Coder
                 \__________________       __________________/
                                    |     |
                         Compact AAA4 A/V Bitstream
                         (File, Live Stream, or WASM)
                                    |     |
                 Direct Full-Frame Client Decoder (Native / WASM)
                 + Nash Utility Feedback to Encoder
```

## Codebase Layout

- [src/mlir/neural_video_ae.mlir](src/mlir/neural_video_ae.mlir): Full-frame 6/7-level 4-tap learned lifting video autoencoder, latent Wiener gating, and MMSE gain quantization.
- [src/mlir/neural_stn_flow.mlir](src/mlir/neural_stn_flow.mlir): Continuous bilinear STN optical flow solver, 3-way rate-distortion mode selection, and Y/U/V warper.
- [src/mlir/neural_audio_ae.mlir](src/mlir/neural_audio_ae.mlir): Full-frame 6-level 1D audio lifting autoencoder and cross-modal video-to-audio LMS bridge.
- [src/mlir/nash_adapt.mlir](src/mlir/nash_adapt.mlir): Online lifting weight adaptation and multi-agent Nash equilibrium controllers.
- [src/mlir/gpu_kernels.mlir](src/mlir/gpu_kernels.mlir): Portable GPU lifting kernels lowering to NVVM (PTX), ROCDL (AMDGCN), and SPIR-V.
- [src/llvm/](src/llvm/): 32-bit context-adaptive range coder (`bitstream.ll`), codec pipeline (`codec.ll`), lock-free thread pool (`threadpool.ll`), freestanding WASM decoder (`wasm_decoder.ll`), and CLI (`main.ll`).
- [site/](site/): Static interactive web gallery (`index.html`), 35 KB `aaa_decoder.wasm`, and 16 Git-LFS `.aaa` streams.

## Quick Start

Requires LLVM/MLIR 23+ (`brew install llvm`), `wasm-ld`, and `ffmpeg` (with `libvmaf`, `psnr`, `apsnr` for evaluation).

```bash
# Build native binary and 35 KB WASM SIMD128 decoder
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
| **4 threads** (`qp=96`) | **125.16 FPS** | **26.1%** | **193.17 FPS** | **28.8%** | 4.41 Mbps (677x) |
| **3 threads** (`qp=96`) | **115.74 FPS** | **21.4%** | **168.81 FPS** | **23.7%** | 4.41 Mbps (677x) |

### Full-Duration Native CBR Quality (`site/streams/`)

All 16 streams preserve native resolution, native audio rate, and full duration (~10s), and decode bit-identically (`yDiff=0`, `pDiff=0`) in both native and WASM SIMD128 (46.8 FPS single-threaded at 4K, 85 to 195 FPS at 1080p).

| Clip | 100k CBR | 250k CBR | 3000K CBR | 10000K CBR |
|---|---|---|---|---|
| `sample-10s-2160p.mp4` (4K, 44.1 kHz Mono) | 24.78 dB / APSNR 39.87 dB | 27.04 dB / APSNR 54.24 dB | 33.12 dB / VMAF 67.00 / APSNR 69.82 dB | 35.78 dB / VMAF 81.71 / APSNR 69.82 dB |
| `video.mp4` (1080p, 48 kHz Stereo) | 22.02 dB / APSNR 27.06 dB | 25.33 dB / VMAF 10.20 / APSNR 33.36 dB | 36.11 dB / VMAF 84.68 / APSNR 59.82 dB | 45.20 dB / VMAF 98.46 / APSNR 59.82 dB |
| `Big_Buck_Bunny` (1080p, Video Only) | 25.30 dB / VMAF 7.84 | 26.34 dB / VMAF 15.89 | 30.10 dB / VMAF 54.34 | 33.24 dB / VMAF 77.50 |
| `sample-10s.mp4` (1080p, 44.1 kHz Stereo) | 19.55 dB / VMAF 3.20 / APSNR 46.26 dB | 21.13 dB / VMAF 13.66 / APSNR 51.73 dB | 27.49 dB / VMAF 57.03 / APSNR 66.77 dB | 32.63 dB / VMAF 83.46 / APSNR 66.77 dB |

### Portability

- **CPU**: Cross-compiles to `x86_64`, `aarch64`, `riscv64`, and native `arm64-apple-macosx`.
- **GPU**: Lowers MLIR `scf.parallel` kernels to NVVM, ROCDL, NVIDIA PTX (`sm_80`), AMD RDNA3 (`gfx1100`), and `spirv64`.
- **Web**: Compiles to a freestanding 35 KB `wasm32 + SIMD128` module with zero libc and zero external imports.

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.

## License

BSD 4-Clause License, Copyright (c) 2026 Artem Andreenko. See [LICENSE](LICENSE).
