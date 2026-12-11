# Adaptive Audio-visual Autoencoder (AAA)

**Adaptive Audio-visual Autoencoder (AAA)** is a self-adapting neural reconstruction audio/video codec written **exclusively in LLVM IR and MLIR**, designed to be generic across **any CPU or GPU architecture**. Audio and visual streams are predicted and encoded by tiny self-adapting neural autoencoders into a compact residual bitstream, streamed over the network to an **unknown, dynamic list of decoder instances**, and reconstructed on clients.

## Design Goals

- **Languages**: 100% **MLIR** (`.mlir`) and **LLVM IR** (`.ll`) — zero C/C++/Rust/Python source code.
- **Universal Portability**: Architecture-agnostic MLIR + LLVM IR targeting any CPU (`arm64`/`aarch64`, `x86_64`, `riscv64`) and GPU backend (`nvptx64`, `amdgcn`, `spirv`) via MLIR lowering.
- **Self-Adapting Nash Equilibrium**: Encoder and an unknown dynamic fleet of decoder instances play a continuous rate–distortion–load game, updating tiny autoencoder weights (`θ_E`, `θ_{D_i}`) and perceptual quantization (`qp`, `λ`) via online proximal best-response toward Nash equilibrium (`Δ_Nash → 0`).
- **Throughput**: **4K (3840×2160) @ 120 FPS** real-time encode & decode.
- **Efficiency**: Tiny neural autoencoders staying at **≤ 30% system CPU load** at 4K 120 FPS.
- **Quality**: Optimized for **VMAF**, **PSNR**, and **Audio PSNR (APSNR)** at minimal bitrate.
- **Multi-Client Streaming**: Framed residual bitstream over TCP sockets supporting an unknown, dynamic set of concurrent decoders (`serve` ↔ `client` with live Nash utility feedback beacons).

## Architecture Overview

```text
                       ENCODER (MLIR + LLVM IR)
  ┌─────────────────────────────────────────────────────────────────┐
  │ Video Frame (YUV420p)                                           │
  │   ├─► I-frame: 2×2 Latent Base ─► Tiny Neural Recon Net (MLIR)  │
  │   ├─► P-frame: Tiny Temporal Neural Predictor (MLIR)            │
  │   └─► Residual R = X - P_hat ─► 4×4 Transform + Perceptual QP   │
  │                                 └─► Skip-Map + Rice/RLE (LLVM)  │
  │                                                                 │
  │ Audio Frame (PCM16)                                             │
  │   └─► Tiny 1D Causal Neural Predictor (MLIR) ─► Residual Coder  │
  └──────────────────────────────┬──────────────────────────────────┘
                                 │  AAA1 Framed Residual Bitstream
                                 ▼  (File or TCP Network Stream)
                       CLIENT DECODER (MLIR + LLVM IR)
  ┌─────────────────────────────────────────────────────────────────┐
  │ Entropy Decode ─► Inverse 4×4 Transform ─► Add Neural Pred      │
  │   └─► Tiny Neural Post-Enhancement CNN (MLIR) ─► Reconstructed  │
  │                                                  YUV420p + PCM  │
  └─────────────────────────────────────────────────────────────────┘
```

### Tiny Neural Networks (Pure MLIR)

1. **Tiny Neural Spatial Reconstruction Network (TNRN)**:
   - Operates on a 2× downsampled latent base (`W/2 × H/2`) and reconstructs full resolution (`W × H`) via a compact edge-aware 3×3 feature layer + 1×1 PixelShuffle 2×2 upsampling head.
   - Fits entirely in L1 cache and vector registers (`< 15 MACs/4K pixel`), compiling directly to ARM64 NEON SIMD through MLIR lowering.
2. **Tiny Temporal Neural Predictor**:
   - Combines previous reconstructed frames with adaptive spatio-temporal residual gating so static/low-motion regions collapse to 1-bit skip blocks.
3. **Tiny Neural Post-Reconstruction Enhancer**:
   - Lightweight client-side 3×3 residual deblocking/anti-ringing CNN applied after residual reconstruction to lift both VMAF and PSNR.
4. **Tiny 1D Causal Neural Audio Predictor**:
   - Predicts PCM16 samples from causal context via an adaptive multi-tap linear + nonlinear hidden correction unit, compressing residuals with Rice/Golomb coding.

## Prerequisites

- **LLVM / MLIR 23+** (Homebrew: `brew install llvm`)
- **`ffmpeg`** with `libvmaf`, `psnr`, and `apsnr` filters (for test corpus decoding and quality metrics)
- Test clips located in `videos/`

## Quick Start

```bash
# Build the AAA codec binary from pure MLIR + LLVM IR
make build

# Run unit & smoke tests
make test

# Run full corpus encode/decode + VMAF/PSNR/APSNR + 4K 120FPS benchmarks
make bench

# Stream over loopback TCP (encoder server -> client decoder)
make test-net
```

## CLI Usage

```text
aaa encode <in.yuv> <out.aaa> <width> <height> <fps> [qp] [threads] [in.pcm] [sample_rate] [channels]
aaa decode <in.aaa> <out.yuv> [threads] [out.pcm]
aaa bench  <in.yuv> <width> <height> <frames> [qp] [threads]
aaa serve  <port> <in.yuv> <width> <height> <fps> [qp] [threads] [in.pcm] [sample_rate] [channels]
aaa client <host> <port> <out.yuv> [threads] [out.pcm]
```

## Benchmark Results

*(Updated automatically as codec milestones are implemented and verified on `videos/`.)*

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.
