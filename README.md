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

## Architecture Overview (True End-to-End Joint Audio-Visual Neural Autoencoder)

AAA contains **zero classical hybrid codec tools** (no hand-coded DCT, no block motion estimation/compensation, no motion vectors). Correlated audio and video streams are processed **together** through tiny, self-adapting neural autoencoders transmitting a sparse `AAA2` residual bitstream:

```text
           JOINT MULTIMODAL NEURAL ENCODER (Pure MLIR + LLVM IR)
  ┌──────────────────────────────────────────────────────────────────────┐
  │ Video Frame X_t (YUV420p)                                            │
  │   ├─► Online Stiefel SGD adapts 8×8 AE weights (U_enc, V_enc)        │
  │   ├─► Online Ridge LS adapts Dilated 3×3 Temporal Conv K_t (d∈{1,2,4})│
  │   ├─► Causal Spatial-Temporal 2-Mode Neural Gate (P_temp vs P_spat)  │
  │   ├─► Learned 8×8 Separable Neural Encoder E_θ (MLIR SIMD)           │
  │   ├─► Perceptual Soft-Shrink Bottleneck ─► Context-Adaptive Sparse   │
  │   │                                        (Run, Level) Bitstream    │
  │   │         ▲ Acoustic Salience Gate (ctx_a)   │ Shared Visual       │
  │   │         │                                  ▼ Context e_V         │
  │ Audio Frame A_t (PCM16) ──► Cross-Modal LMS Bridge (W_v2a)           │
  │   └─► Learned 8-Sample 1D Neural Audio AE E^A_θ ─► 32-Sample         │
  │                                                    Sub-Block Rice    │
  └───────────────────────────────┬──────────────────────────────────────┘
                                  │  AAA2 Joint A/V Neural Bitstream
                                  ▼  (File or Multi-Client TCP + Nash Beacons)
          JOINT MULTIMODAL CLIENT DECODER D_i (Pure MLIR + LLVM IR)
  ┌──────────────────────────────────────────────────────────────────────┐
  │ Context-Adaptive Sparse Latent Decode ─► Learned 8×8 Synthesis D_φ   │
  │   ├─► Bit-Exact Dilated 3×3 Temporal Conv + Causal Spatial Context   │
  │   ├─► Self-Adapting 3×3 Post-Synthesis Residual CNN C_γ_i ─► YUV420p │
  │   ├─► Shared Visual Context e_V + W_v2a ─► Neural Audio D^A_φ ─► PCM │
  │   └─► Transmit 24B AAAB Nash Utility Beacon back to Encoder          │
  └──────────────────────────────────────────────────────────────────────┘
```

### Tiny Self-Adapting Joint Neural Autoencoders (Pure MLIR)

1. **Learned 8×8 Separable Neural Video Autoencoder (`E_θ` / `D_φ`) & Stiefel SGD**:
   - Two-layer learned separable neural projection (`U_enc, V_enc ∈ R^{8×8}` and `U_dec, V_dec ∈ R^{8×8}` in Q10 SIMD `vector<8xi32>`) with zero-mean empirical AC covariance Oja-Hebbian SGD + Modified Gram-Schmidt Stiefel retraction (`@aaa_neural_ae_adapt_weights`). Adapted weights are embedded directly in keyframe headers (`256 B`).
   - Combines **Causal Spatial Neural Context Prediction** (strip-parallel bilinear border prediction, zero sideband bits), an **Online Self-Adapting Dilated 3×3 Neural Temporal Convolutional Layer** (`@aaa_neural_temp_adapt` + `@aaa_neural_temp_predict_strip`, `d ∈ {1, 2, 4}`, `20 B/frame` only when MSE drops ≥ 15%, zero MVs/ME-MC), and a **2-Mode Temporal-vs-Spatial Neural Gate**.
   - Fits in L1 cache and vector registers, lowering cleanly to ARM64 NEON, x86 AVX, RISC-V RVV, and GPU warps (NVPTX/AMDGPU/SPIR-V).
2. **Self-Adapting Client 3×3 Synthesis CNN (`C_γ_i`)**:
   - Each unknown client decoder independently self-adapts its 3×3 post-synthesis residual CNN weights `(τ_i, strength_i)` via `@aaa_nash_decoder_step` to remove patch seams and maximize VMAF/PSNR within its own `≤ 30%` CPU load budget.
3. **Joint Multimodal 1D Neural Audio Autoencoder (`E^A_θ` / `D^A_φ`) & Cross-Modal Bridge**:
   - Extracts an 8-dim shared visual latent summary `e_V` (`@aaa_av_extract_video_ctx`) from quantized video tokens to condition audio prediction through an online bit-exact LMS cross-modal matrix `W_v2a`, while acoustic transient salience `ctx_a` dynamically sharpens the visual bottleneck during audiovisual onsets.
   - Encodes sparse quantized audio latents using a 32-sample sub-block zero-skip adaptive Golomb-Rice coder (`@aaa_entropy_encode_audio`).

## Prerequisites

- **LLVM / MLIR 23+** (Homebrew: `brew install llvm`)
- **`ffmpeg`** with `libvmaf`, `psnr`, and `apsnr` filters (for test corpus decoding and quality metrics)
- Test clips located in `videos/`

## Quick Start

```bash
# Build the AAA codec binary & 32 KB standalone WASM SIMD128 decoder from pure MLIR + LLVM IR
make build
make wasm

# Run unit, multi-arch CPU, GPU & WASM tests
make test

# Serve the static interactive CBR video gallery (WebGPU -> WebGL2 -> WebGL)
python3 -m http.server 8765 --directory site

# Run full corpus encode/decode + VMAF/PSNR/APSNR + 4K 120FPS benchmarks
make bench

# Stream over loopback TCP (encoder server -> client decoder)
make test-net
```

## CLI Usage

```text
aaa encode     <in.yuv> <out.aaa> <w> <h> <fps> [qp=8] [threads=0] [in.pcm] [sr=0] [ch=0]
aaa encode-cbr <in.yuv> <out.aaa> <w> <h> <fps> <target_kbps> [threads=0] [in.pcm] [sr=0] [ch=0] [aud_qa=48]
aaa decode     <in.aaa> <out.yuv> [threads=0] [out.pcm]
aaa bench      <in.yuv> <width> <height> <frames> [qp=8] [threads=0]
aaa serve      <port> <in.yuv> <width> <height> <fps> [qp=8] [threads=0] [in.pcm] [sr=0] [ch=0] [min_cli=1]
aaa client     <host> <port> <out.yuv> [threads=0] [out.pcm]
```

## Benchmark Results (`AAA2` Pure End-to-End Joint Audio-Visual Neural Codec)

Measured on Apple M2 Pro (12 cores, 32 GB RAM), LLVM/MLIR 23.1.4, using all 4 test clips in `videos/` and `ffmpeg` (`libvmaf`, `psnr`, `apsnr`):

### 4K (3840×2160) Real-Time Throughput & CPU Load (`make bench`)

| Configuration | 4K Encode FPS | Encode CPU Load | 4K Decode FPS | Decode CPU Load | Bitrate (Ratio) |
|---|---:|---:|---:|---:|---:|
| **3 threads (default, ≤ 25% cap)** | **140.61 FPS** | **18.1%** | **336.71 FPS** | **21.6%** | **30.99 Mbps (96.3×)** |
| **4 threads (≤ 30% cap)** | **224.14 FPS** | **26.6%** | **398.93 FPS** | **28.1%** | **31.28 Mbps (95.5×)** |

At paced **4K 120 FPS**, effective host CPU load is **~14.2% (encode)** and **~8.5% (decode)** — well inside the **≤ 30% system load** envelope.

### Test Corpus Quality, Traffic & Self-Adaptation (`videos/`, 4 threads, full disk I/O + joint audio)

| Clip | Resolution | Enc FPS | Dec FPS | CPU Load (E / D) | Bitrate (Ratio) | VMAF | Avg PSNR | Audio PSNR | Adapted `w1` / `v2a` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sample-10s-2160p.mp4` | 3840×2160 (4K) | 172.37 | 249.19 | 21.1% / 16.3% | **25.39 Mbps (117.6×)** | **93.51** | **40.62 dB** (Y: 42.14) | **162.59 dB** | `(518,443)` / `-30` |
| `Big_Buck_Bunny_1080_10s_5MB.mp4` | 1920×1080 | 360.68 | 460.20 | 25.8% / 15.4% | **23.26 Mbps (32.1×)** | **89.23** | **35.44 dB** | — | `(496,429)` / `0` |
| `sample-10s.mp4` | 1920×1080 | 272.36 | 504.96 | 23.9% / 23.1% | **35.52 Mbps (21.0×)** | **97.86** | **36.35 dB** | **162.15 dB** | `(498,430)` / `-1` |
| `video.mp4` | 1920×1080 | 253.51 | 472.81 | 8.5% / 9.0% | **6.01 Mbps (124.3×)** | **97.96** | **42.92 dB** (Y: 42.07) | **162.92 dB** | `(491,423)` / `-30` |

### Dynamic Multi-Client Nash Equilibrium TCP Streaming (`make test-net`)

- Server broadcasts framed `AAA2`/`AAAF` joint A/V packets to an unknown, dynamic fleet of concurrent decoder instances (`2` initial + `1` mid-stream late-joiner synced via live keyframe with embedded adapted weights): **245.54 FPS (17.3% CPU)**, `eq_qp=31`.
- Concurrent heterogeneous clients (`1`, `2`, `3` threads) decode live at **193.80–254.37 FPS (7.8%–9.6% CPU)** and transmit `197` live `AAAB` Nash utility feedback beacons driving online proximal equilibrium updates.

### Universal CPU, GPU & WebAssembly Portability Verification

- **CPU Targets (`make test-multiarch`)**: All MLIR + LLVM IR modules cross-compile cleanly to `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `riscv64-unknown-linux-gnu`, and native `arm64-apple-macosx`.
- **GPU Targets (`make test-gpu-targets`)**: `src/mlir/gpu_kernels.mlir` outlines cleanly to MLIR `gpu.module` -> **NVVM (CUDA)** & **ROCDL (AMDGPU)**, and MLIR neural kernels compile directly to **NVIDIA PTX (`sm_80`)**, **AMD RDNA3 (`gfx1100`)**, and **SPIR-V 64 (`spirv64`)**.
- **WebAssembly SIMD128 (`make wasm`)**: Pure MLIR (`neural_video_ae.mlir`, `neural_audio_ae.mlir`) + pure LLVM IR (`bitstream.ll`, `wasm_decoder.ll`) compile directly to a freestanding **32 KB** `site/aaa_decoder.wasm` (zero libc, zero imports), decoding **native 4K 2160p @ 320.7 FPS** single-threaded in WASM SIMD128.

### Static Interactive CBR Video Gallery (`site/`)

Static gallery in [site/index.html](site/index.html) serving all 4 test videos each encoded at **`100k`**, **`250k`**, **`3000K`**, and **`10000K` CBR** (`site/streams/*.aaa`, 16 streams) decoded live in-browser via `site/aaa_decoder.wasm` with automatic GPU backend selection in strict **`WebGPU → WebGL2 → WebGL`** priority order (on-GPU BT.709 YUV420p → RGB + 3×3 edge-preserving post-synthesis CNN + Web Audio API PCM16 playback).

| Clip | `100k` CBR | `250k` CBR | `3000K` CBR | `10000K` CBR |
|---|---|---|---|---|
| `sample-10s-2160p.mp4` (4K) | `100.0 kbps` (26.49 dB) | `248.7 kbps` (27.97 dB) | `3000.5 kbps` (32.89 dB / VMAF 61.97) | `9996.6 kbps` **4K** (37.17 dB / VMAF 87.24) |
| `video.mp4` (1080p) | `100.9 kbps` (20.85 dB) | `250.4 kbps` (23.78 dB) | `3004.0 kbps` **1080p** (36.64 dB / VMAF 89.07) | `10005.6 kbps` **1080p** (46.43 dB / VMAF 99.25) |
| `Big_Buck_Bunny` (1080p) | `99.9 kbps` (25.66 dB) | `249.7 kbps` (26.86 dB) | `2999.6 kbps` (29.84 dB / VMAF 49.94) | `9993.6 kbps` **1080p** (32.11 dB / VMAF 74.29) |
| `sample-10s.mp4` (1080p) | `100.1 kbps` (18.14 dB) | `250.0 kbps` (19.89 dB) | `2992.9 kbps` (25.05 dB / VMAF 46.69) | `10001.3 kbps` **1080p** (29.13 dB / VMAF 74.64) |

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.
