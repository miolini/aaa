# Adaptive Audio-visual Autoencoder (AAA)

[![Version](https://img.shields.io/badge/version-v0.1.0-blue)](VERSION)
[![License](https://img.shields.io/badge/license-BSD--4--Clause-lightgrey)](LICENSE)
[![Languages](https://img.shields.io/badge/languages-MLIR%20%7C%20LLVM%20IR-orange)](src/)
[![4K Throughput](https://img.shields.io/badge/4K%202160p-138%20FPS%20%40%2028%25%20CPU-purple)](#benchmarks)
[![WASM SIMD128](https://img.shields.io/badge/WASM%20SIMD128-38%20KB-brightgreen)](site/aaa_decoder.wasm)

AAA is an end-to-end recurrent joint neural audio and video codec written exclusively in **MLIR** and **LLVM IR**. Full native-resolution video frames and full native-rate audio frames pass directly through **one unified self-adapting recurrent joint audio-visual neural autoencoder** into a single compact bitstream, with no block splitting, no 3x3 CNNs, no pixel warping or optical flow stage, no classical DCT or block motion estimation, no resizing, and no audio resampling.

It runs **4K (3840x2160) at 130+ FPS under 30% CPU load** and compiles from the same architecture-agnostic IR to x86_64, ARM64, RISC-V, GPU targets (PTX, AMDGCN, SPIR-V), and a standalone **38 KB WebAssembly SIMD128** browser decoder.

## Key Breakthroughs

- **100% MLIR and LLVM IR**: Every part of the codec (unified recurrent joint audio-visual neural autoencoder, range coder, thread pool, CLI, and WASM decoder) is written in `.mlir` and `.ll` with zero C, C++, Rust, or Python source code.
- **Pure Direct End-to-End Recurrent Architecture (Zero Intermediate Flow/Warping)**: Full native video frames and full native-rate audio frames enter one unified 4-tap cubic learned lifting autoencoder (`src/mlir/neural_av_ae.mlir`) directly, with all temporal compression handled in recurrent latent space (`Z_t` conditioned on `Z_{t-1}`) plus a sub-microsecond latent-space scene-cut detector.
- **Bidirectional Cross-Modal Coupling and Orthogonal M/S Stereo**: A 16-dim spatial + temporal-motion visual embedding (`h_V`) predicts audio latents via online leaky sign-LMS (`W_v2a`), while temporal audio deltas (`h_A`) reversibly condition chroma latents (`W_a2v`), paired with exact integer Mid-Side stereo lifting (`S = L - R`, `M = R + (S >> 1)`), synthesis-norm Bark subband scaling with exact 2x Side quantization, and per-subband temporal Wiener + MMSE gain restoration.
- **Full-Frame Neural Compression Without Blocks or 3x3 CNNs**: Whole 4K/1080p video frames and full 44.1/48 kHz audio frames enter 6/7-level 4-tap learned lifting directly, preserving native resolution, sample rate, and full duration down to 100 kbps.
- **Dual-Mode Cross-Scale Latent Gating and MMSE Restoration**: Reconstructed coarse-scale LL and parent latents separate static background from moving regions with zero extra mask bits, locking static latents to reference while selecting per subband between local motion-disocclusion Wiener gating, global subband Wiener gating, and MMSE gain restoration.
- **Markov + Adaptive Row-Skip 32-Bit Range Coder**: Context-adaptive range coding uses 2-state Markov magnitude clustering, 1-bit adaptive row skip, calibrated zero-biased probability priors, and 1-bit dual-mode gate signaling across parallel entropy groups.
- **Self-Adapting Multi-Agent Nash Equilibrium**: The encoder and an unknown, dynamic set of live decoders continuously adapt joint audio-visual lifting weights and rate-distortion parameters toward Nash equilibrium to balance quality, bitrate, and CPU load.
- **Real-Time 4K 130+ FPS Under 30% CPU**: L1-resident SIMD kernels, zero-copy recurrent latent buffers, and single-dispatch atomic-synchronized parallel range coding hit 132 FPS encode at 23.5% CPU (3 threads) and 138 FPS encode / 207 FPS decode (4 threads) at 4K on a laptop CPU, plus a 38 KB freestanding WASM decoder with WebGPU, WebGL2, and WebGL playback.

## How It Works

```text
Full Video Frame (3840x2160 / 1920x1080)  +  Full Audio Frame (44.1 / 48 kHz)
                          \                    /
         ONE Unified Recurrent Joint Audio-Visual Neural Autoencoder
           (Shared 4-Tap Cubic Learned Lifting + Recurrent State Z_{t-1})
                                   |
          Joint A/V Bottleneck: LL_Y -> h_V -> V->A -> Z_A -> h_A -> A->V
            (Dual-Mode Cross-Scale Gate + Temporal Wiener + MMSE Gain)
                                   |
          Unified Markov + Row-Skip 32-Bit Range Coder (Shared A/V RD)
                                   |
                     Compact AAA7 Bitstream (File / WASM)
                                   |
          Direct Full-Frame Unified Client Decoder (Native / WASM)
                     + Nash Utility Feedback to Encoder
```

## Codebase Layout

- [src/mlir/neural_av_ae.mlir](src/mlir/neural_av_ae.mlir): Single unified full-frame recurrent joint audio-visual 4-tap cubic learned lifting autoencoder (2D video + 1D audio + integer M/S stereo), bidirectional `V <-> A` cross-modal neural coupling (`W_v2a`, `W_a2v`), dual-mode cross-scale latent gating, latent scene-cut detection, and per-subband Wiener + MMSE gain restoration.
- [src/mlir/nash_adapt.mlir](src/mlir/nash_adapt.mlir): Shared 2x2 ridge normal-equation solver for online video + audio 4-tap cubic lifting weight adaptation and multi-agent Nash equilibrium controllers.
- [src/mlir/gpu_kernels.mlir](src/mlir/gpu_kernels.mlir): Portable GPU unified video + audio 4-tap cubic lifting kernels lowering to NVVM (PTX), ROCDL (AMDGCN), and SPIR-V.
- [src/llvm/](src/llvm/): Unified 32-bit Markov + row-skip context-adaptive range coder (`bitstream.ll`), joint A/V codec pipeline with energy-coupled R-D controller (`codec.ll`), lock-free thread pool (`threadpool.ll`), freestanding WASM decoder (`wasm_decoder.ll`), and CLI (`main.ll`).
- [site/](site/): Static interactive web gallery (`index.html`), 38 KB `aaa_decoder.wasm`, and 24 Git-LFS `.aaa` streams.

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
| **3 threads** (`qp=96`) | **131.98 FPS** | **23.5%** | **181.56 FPS** | **23.9%** | 4.34 Mbps (688.5x) |
| **4 threads** (`qp=96`) | **138.31 FPS** | **27.9%** | **206.84 FPS** | **30.8%** | 4.34 Mbps (688.5x) |

### Full-Duration Native CBR Quality (`site/streams/`)

All 24 streams preserve native resolution, native audio rate, and full duration (~10s), and decode bit-identically (`yDiff=0`, `pDiff=0`) in both native and WASM SIMD128 (87 to 93 FPS single-threaded at 1080p in Node.js WASM).

| Clip | 100k CBR | 250k CBR | 500k CBR | 1000k CBR | 3000K CBR | 10000K CBR |
|---|---|---|---|---|---|---|
| `sample-10s-2160p.mp4` (4K, 44.1 kHz Mono) | 27.69 dB / VMAF 10.46 / APSNR 39.07 dB | 29.67 dB / VMAF 33.53 / APSNR 49.56 dB | 31.29 dB / VMAF 42.95 / APSNR 58.84 dB | 31.98 dB / VMAF 55.46 / APSNR 66.51 dB | 33.77 dB / VMAF 70.13 / APSNR 76.69 dB | 35.90 dB / VMAF 83.94 / APSNR 83.79 dB |
| `video.mp4` (1080p, 48 kHz Stereo) | 23.49 dB / VMAF 7.03 / APSNR 37.03 dB | 26.84 dB / VMAF 31.06 / APSNR 40.63 dB | 29.17 dB / VMAF 48.02 / APSNR 52.70 dB | 31.80 dB / VMAF 65.36 / APSNR 60.43 dB | 37.13 dB / VMAF 87.36 / APSNR 72.18 dB | 45.65 dB / VMAF 98.65 / APSNR 76.11 dB |
| `Big_Buck_Bunny` (1080p, Video Only) | 25.40 dB / VMAF 9.25 | 26.30 dB / VMAF 16.02 | 26.92 dB / VMAF 22.79 | 27.89 dB / VMAF 32.07 | 29.48 dB / VMAF 51.63 | 32.40 dB / VMAF 75.98 |
| `sample-10s.mp4` (1080p, 44.1 kHz Stereo) | 18.81 dB / VMAF 1.52 / APSNR 43.79 dB | 19.97 dB / VMAF 8.22 / APSNR 48.10 dB | 21.05 dB / VMAF 15.49 / APSNR 51.80 dB | 22.33 dB / VMAF 25.32 / APSNR 55.71 dB | 24.84 dB / VMAF 45.82 / APSNR 62.74 dB | 29.63 dB / VMAF 74.66 / APSNR 69.51 dB |

### Portability

- **CPU**: Cross-compiles to `x86_64`, `aarch64`, `riscv64`, and native `arm64-apple-macosx`.
- **GPU**: Lowers MLIR `scf.parallel` kernels to NVVM, ROCDL, NVIDIA PTX (`sm_80`), AMD RDNA3 (`gfx1100`), and `spirv64`.
- **Web**: Compiles to a freestanding 38 KB `wasm32 + SIMD128` module with zero libc and zero external imports.

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.

## License

BSD 4-Clause License, Copyright (c) 2026 Artem Andreenko. See [LICENSE](LICENSE).
