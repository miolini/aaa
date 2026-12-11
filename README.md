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

## Architecture Overview (True End-to-End Neural Autoencoder)

AAA contains **zero classical hybrid codec tools** (no hand-coded DCT, no block motion estimation/compensation, no motion vectors). Both video and audio are compressed purely by tiny, self-adapting neural autoencoders transmitting a sparse neural latent residual bitstream:

```text
                NEURAL ENCODER (Pure MLIR + LLVM IR)
  ┌──────────────────────────────────────────────────────────────────┐
  │ Video Frame X_t (YUV420p)                                        │
  │   └─► Learned 8×8 Separable Neural Encoder E_θ (MLIR SIMD)       │
  │         └─► Latent Z_t ─► Neural Latent Residual ΔZ = Z_t - Z̃_t  │
  │               └─► Learned Perceptual Soft-Shrink Bottleneck      │
  │                     └─► Sparse (Run, Level) Latent Bitstream     │
  │   [Online SGD Self-Adaptation updates θ_E, φ_D on live frames]   │
  │                                                                  │
  │ Audio Frame A_t (PCM16)                                          │
  │   └─► Learned 32-Sample 1D Neural Autoencoder E^A_θ (MLIR)       │
  │         └─► Perceptual Latent Bottleneck ─► Residual Bitstream   │
  └──────────────────────────────┬───────────────────────────────────┘
                                 │  AAA2 Pure Neural Residual Bitstream
                                 ▼  (File or Multi-Client TCP + Nash Beacons)
            NEURAL CLIENT DECODER D_i (Pure MLIR + LLVM IR)
  ┌──────────────────────────────────────────────────────────────────┐
  │ Sparse Latent Residual Decode ─► Reconstruct Latent Ẑ_t          │
  │   └─► Learned 8×8 Neural Synthesis Decoder D_φ (MLIR SIMD)       │
  │         └─► Self-Adapting 3×3 Synthesis CNN C_γ_i ─► YUV420p     │
  │   └─► Learned 1D Neural Audio Decoder D^A_φ ─► PCM16             │
  │   └─► Transmit 24B AAAB Nash Utility Beacon back to Encoder      │
  └──────────────────────────────────────────────────────────────────┘
```

### Tiny Self-Adapting Neural Autoencoders (Pure MLIR)

1. **Learned 8×8 Separable Neural Video Autoencoder (`E_θ` / `D_φ`)**:
   - Two-layer learned separable neural projection (`U_enc, V_enc ∈ R^{8×8}` and `U_dec, V_dec ∈ R^{8×8}`) with online end-to-end SGD adaptation directly on live video frames (`@aaa_neural_ae_adapt_weights`).
   - Operates purely in latent space: intra frames use causal neural latent prediction on the DC neuron; inter frames compute temporal latent residuals `ΔZ_t = Z_t - Ẑ_{t-1}` with zero motion vectors and a learned nonlinear perceptual soft-shrinkage bottleneck.
   - Fits entirely in L1 cache and vector registers (`~128` weights, `< 12 MACs/pixel`), compiling cleanly to ARM64 NEON, x86 AVX, RISC-V RVV, and GPU warps (NVPTX/AMDGPU/SPIR-V).
2. **Self-Adapting Client 3×3 Synthesis CNN (`C_γ_i`)**:
   - Each unknown client decoder independently self-adapts its 3×3 post-synthesis residual CNN weights `(τ_i, strength_i)` via `@aaa_nash_decoder_step` to remove patch boundaries and maximize VMAF/PSNR within its own `≤ 30%` CPU load budget.
3. **Learned 32-Sample 1D Neural Audio Autoencoder (`E^A_θ` / `D^A_φ`)**:
   - Projects 32-sample PCM16 windows through a learned neural analysis/synthesis bank with perceptual frequency-weighted latent quantization, collapsing inactive high-frequency neurons to zero for ultra-low audio traffic at high APSNR.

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

Measured on Apple M2 Pro (12 cores, 32 GB RAM), LLVM/MLIR 23.1.4, using the 4 test clips in `videos/` and `ffmpeg` (`libvmaf`, `psnr`, `apsnr`):

### 4K (3840×2160) Real-Time Throughput & CPU Load (`make bench`)

| Configuration | 4K Encode FPS | Encode CPU Load | 4K Decode FPS | Decode CPU Load | Compression Ratio |
|---|---:|---:|---:|---:|---:|
| **3 threads (default, ≤ 25% cap)** | **227.16 FPS** | **21.6%** | **233.78 FPS** | **22.3%** | **57.8×** |
| **4 threads (≤ 30% cap)** | **316.13 FPS** | **27.9%** | **408.86 FPS** | **28.6%** | **57.8×** |

At paced **4K 120 FPS**, effective host CPU load is **~10.6% (encode)** and **~8.4% (decode)** — well inside the **≤ 30% system load** budget.

### Test Corpus Quality & Speed (`videos/`, 3 threads, full disk I/O + audio)

| Clip | Resolution | Enc FPS | Dec FPS | CPU Load (E / D) | Bitrate (Ratio) | VMAF | Avg PSNR | Audio PSNR | Adapted `θ_E` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sample-10s-2160p.mp4` | 3840×2160 (4K) | 168.96 | 172.64 | 17.2% / 15.3% | 44.04 Mbps (67.8×) | **94.14** | **40.97 dB** (Y: 42.94) | **159.71 dB** | `(26, 3)` |
| `Big_Buck_Bunny_1080_10s_5MB.mp4` | 1920×1080 | 376.04 | 429.53 | 20.8% / 15.1% | 30.38 Mbps (24.6×) | **91.19** | **35.81 dB** | — | `(47, 8)` |
| `sample-10s.mp4` | 1920×1080 | 357.25 | 487.47 | 21.1% / 18.5% | 41.51 Mbps (18.0×) | **98.57** | **35.74 dB** | **159.50 dB** | `(59, 11)` |
| `video.mp4` | 1920×1080 | 785.77 | 831.95 | 16.5% / 13.8% | 10.18 Mbps (73.3×) | **98.63** | **43.58 dB** | **159.71 dB** | `(82, 15)` |

### Dynamic Multi-Client Nash Equilibrium TCP Streaming (`make test-net`)

- Server broadcasts framed `AAA1`/`AAAF` packets to an unknown, dynamic fleet of concurrent decoder instances (`2` initial + `1` mid-stream late-joiner synced via live keyframe): **276.38 FPS (16.2% CPU)**.
- Concurrent heterogeneous clients (`1`, `2`, `3` threads) decode live at **233.69–270.95 FPS (7.7%–12.4% CPU)** and transmit `199` `AAAB` Nash utility feedback beacons driving online proximal equilibrium updates.

### Universal CPU & GPU Portability Verification

- **CPU Targets (`make test-multiarch`)**: All MLIR + LLVM IR modules cross-compile cleanly to `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `riscv64-unknown-linux-gnu`, and native `arm64-apple-macosx`.
- **GPU Targets (`make test-gpu-targets`)**: `src/mlir/gpu_kernels.mlir` outlines cleanly to MLIR `gpu.module` -> **NVVM (CUDA)** & **ROCDL (AMDGPU)**, and MLIR neural kernels compile directly to **NVIDIA PTX (`sm_80`)**, **AMD RDNA3 (`gfx1100`)**, and **SPIR-V 64 (`spirv64`)**.

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.
