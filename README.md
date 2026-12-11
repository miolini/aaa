# Adaptive Audio-visual Autoencoder (AAA)

**Adaptive Audio-visual Autoencoder (AAA)** is a true end-to-end **full-frame** self-adapting neural audio/video codec written **exclusively in LLVM IR and MLIR**, designed to be generic across **any CPU, GPU, or WebAssembly architecture**. Full native-resolution video frames and full native-rate audio frames are fed directly as-is (**zero block splitting, zero video resizing, zero audio resampling, zero classical DCT or ME/MC**) through tiny self-adapting neural autoencoders into a compact `AAA3` residual bitstream, streamed to an **unknown, dynamic list of decoder instances**, and reconstructed on clients.

## Design Goals

- **Languages**: 100% **MLIR** (`.mlir`) and **LLVM IR** (`.ll`) in `src/` and `tests/` — zero C/C++/Rust/Python source code.
- **True Full-Frame End-to-End Neural Codec (`AAA3`)**:
  - **Zero block splitting**: Full video frames (`3840×2160` / `1920×1080`) and full native audio frames (`1470` @ 44.1 kHz / `1600` @ 48 kHz) enter continuous multi-level learned convolutional lifting neural autoencoders directly — no 8×8 blocks, no 8-sample audio chunking, no spatial slices, no DCT, no ME/MC, no motion vectors.
  - **Zero resizing & zero audio resampling**: Every bitrate tier (`100k`, `250k`, `3000K`, `10000K` CBR) preserves exact native resolution and native audio sample rate/channels across the full clip duration.
- **Universal Portability**: Architecture-agnostic MLIR + LLVM IR compiling cleanly to any CPU (`arm64`/`aarch64`, `x86_64`, `riscv64`), GPU (`NVVM`, `ROCDL`, NVIDIA PTX `sm_80`, AMD RDNA3 `gfx1100`, `SPIR-V 64`), and standalone **21 KB** `wasm32 + SIMD128` (zero libc, zero imports).
- **Self-Adapting Nash Equilibrium**: Encoder and an unknown dynamic fleet of decoder instances play a continuous rate–distortion–load game, updating tiny lifting/temporal/CNN neural weights and rate-distortion parameters via online proximal best-response toward Nash equilibrium (`Δ_Nash → 0`).
- **Throughput & Efficiency**: **4K (3840×2160) ≥ 120 FPS** encode & **≥ 217 FPS** decode at **≤ 30% system CPU load**.
- **Quality**: Optimized for **VMAF**, **PSNR**, and **Audio PSNR (APSNR)** at minimal bitrate.
- **Multi-Client Streaming**: Framed `AAA3`/`AAAF` residual bitstream over TCP sockets supporting an unknown, dynamic set of concurrent decoders (`serve` ↔ `client` with live `AAAB` Nash utility feedback beacons).

## Architecture Overview (`AAA3` Full-Frame Joint Audio-Visual Neural Autoencoder)

```text
         FULL-FRAME JOINT MULTIMODAL NEURAL ENCODER (Pure MLIR + LLVM IR)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Full Native Video Frame X_t (3840×2160 or 1920×1080 YUV420p, NO blocks) │
  │   ├─► Online Multi-Scale Ridge LS adapts 5-lvl lifting weights (80 B)   │
  │   ├─► Online Ridge LS adapts Full-Frame Dilated 3×3 Temporal Conv K_t   │
  │   ├─► 5-Level Full-Frame Learned Convolutional Lifting E_θ (Y:5, UV:4)  │
  │   │   (SIMD shuffle H-lifting + zero-copy row-streaming V-lifting)      │
  │   ├─► Perceptual Soft-Shrink Subband Bottleneck ─► 6-Way Balanced       │
  │   │   Subband-Parallel Sparse (Zero-Run, Level, EOB) Adaptive Rice      │
  │   │         ▲ Acoustic Salience Gate (ctx_a)   │ Shared Visual Context  │
  │   │         │                                  ▼ e_V from Y LL5         │
  │ Full Native Audio Frame A_t (44.1/48 kHz PCM16, NO resampling)          │
  │   ├─► Cross-Modal Video LL5 -> Audio A6 Online LMS Bridge (W_v2a)       │
  │   └─► 6-Level 1D Learned Convolutional Lifting Audio AE E^A_θ (i32)     │
  │       ─► Perceptual 7-Band Quantization + 1-Bit Band-Active Rice Coder  │
  └───────────────────────────────┬─────────────────────────────────────────┘
                                  │  AAA3 Full-Frame Joint A/V Bitstream
                                  ▼  (File, Multi-Client TCP, or WASM Web)
         FULL-FRAME JOINT MULTIMODAL CLIENT DECODER D_i (Native / WASM)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 6-Group Subband Sparse Decode ─► Exact Integer-Invertible Synthesis D_φ │
  │   ├─► Bit-Exact Dilated 3×3 Temporal Conv + Full-Frame 5-Lvl Inv Lift   │
  │   ├─► Self-Adapting 3×3 Post-Synthesis Residual CNN C_γ_i (CPU or GPU)  │
  │   ├─► Shared Visual Context e_V + W_v2a ─► 6-Lvl 1D Audio Synthesis     │
  │   └─► Transmit 24B AAAB Nash Utility Beacon back to Encoder             │
  └─────────────────────────────────────────────────────────────────────────┘
```

### Key Pure-MLIR & Pure-LLVM IR Modules

- [neural_video_ae.mlir](file:///Users/mio/work/aaa/src/mlir/neural_video_ae.mlir): Full-frame 5-level learned convolutional lifting encoder/decoder (`@aaa_ff_fwd_h_strip`, `@aaa_ff_fwd_v_p1/p2`, `@aaa_ff_inv_v_p1/p2`, `@aaa_ff_inv_h_strip`, exact bit-for-bit integer invertibility), continuous subband soft-shrinkage bottleneck (`@aaa_ff_quant_subband`/`@aaa_ff_dequant_subband`), full-frame dilated 3×3 temporal conv, and client 3×3 post-synthesis CNN.
- [neural_audio_ae.mlir](file:///Users/mio/work/aaa/src/mlir/neural_audio_ae.mlir): Full-frame 6-level 1D learned convolutional lifting audio autoencoder (`i32` overflow-free exact inverse) with perceptual 7-band quantization, 1-bit whole-band active flags, and shared cross-modal Video `LL5` ↔ Audio `A6` LMS bridge (`@aaa_av_extract_video_ctx_ff`, `W_v2a`).
- [nash_adapt.mlir](file:///Users/mio/work/aaa/src/mlir/nash_adapt.mlir): Online multi-scale full-frame lifting weight self-adaptation (`@aaa_ff_adapt_weights`), full-frame temporal conv adaptation (`@aaa_neural_temp_adapt`), and multi-agent Nash equilibrium encoder/decoder controllers (`@aaa_nash_encoder_step`, `@aaa_nash_decoder_step`).
- [gpu_kernels.mlir](file:///Users/mio/work/aaa/src/mlir/gpu_kernels.mlir): Portable `scf.parallel` full-frame lifting GPU kernels lowering cleanly to NVVM/ROCDL/PTX/AMDGCN/SPIR-V.
- [bitstream.ll](file:///Users/mio/work/aaa/src/llvm/bitstream.ll): 64-bit buffered BitWriter/BitReader (`llvm.cttz.i64`), 64-bit word-accelerated sparse `(zero_run, |level|-1, sign)` + 65,000-run chunk + EOB adaptive Rice subband coder, 7-band full-frame audio coder, and 64-bit FNV-1a checksum.
- [codec.ll](file:///Users/mio/work/aaa/src/llvm/codec.ll), [threadpool.ll](file:///Users/mio/work/aaa/src/llvm/threadpool.ll), [net.ll](file:///Users/mio/work/aaa/src/llvm/net.ll), [wasm_decoder.ll](file:///Users/mio/work/aaa/src/llvm/wasm_decoder.ll), [main.ll](file:///Users/mio/work/aaa/src/llvm/main.ll): Full-frame `AAA3` codec engine, leaky-bucket joint video+audio CBR encoder (`encode-cbr`), multi-client dynamic Nash TCP streaming, and freestanding **21 KB** `wasm32 + SIMD128` decoder (`site/aaa_decoder.wasm`).

## Prerequisites

- **LLVM / MLIR 23+** (Homebrew: `brew install llvm`) and `wasm-ld` (`lld`)
- **`ffmpeg`** with `libvmaf`, `psnr`, and `apsnr` filters (for test corpus extraction and quality metrics)
- Test clips located in `videos/`

## Quick Start

```bash
# Build native AAA3 binary & 21 KB standalone WASM SIMD128 decoder from pure MLIR + LLVM IR
make build
make wasm

# Run unit, multi-arch CPU, GPU & WASM tests
make test

# Serve the static interactive CBR video gallery (WebGPU -> WebGL2 -> WebGL)
python3 -m http.server 8765 --directory site

# Run 4K 2160p real-time throughput & CPU-load benchmark
make bench

# Stream over loopback TCP (encoder server -> 3 dynamic client decoders)
make test-net
```

## CLI Usage

```text
aaa encode     <in.yuv> <out.aaa> <w> <h> <fps> [qp=64] [threads=0] [in.pcm] [sr=0] [ch=0]
aaa encode-cbr <in.yuv> <out.aaa> <w> <h> <fps> <target_kbps> [threads=0] [in.pcm] [sr=0] [ch=0] [aud_qa=0]
aaa decode     <in.aaa> <out.yuv> [threads=0] [out.pcm]
aaa bench      <in.yuv> <width> <height> <frames> [qp=96] [threads=0]
aaa serve      <port> <in.yuv> <width> <height> <fps> [qp=64] [threads=0] [in.pcm] [sr=0] [ch=0] [min_cli=1]
aaa client     <host> <port> <out.yuv> [threads=0] [out.pcm]
```

## Benchmark Results (`AAA3` Full-Frame End-to-End Neural Codec)

Measured on Apple M2 Pro (12 cores, 32 GB RAM), LLVM/MLIR 23.1.4, using all 4 test clips in `videos/` at **full duration, exact native resolution, and exact native audio sample rate**:

### 4K (3840×2160) Real-Time Throughput & CPU Load (`make bench`)

| Configuration | 4K Encode FPS | Encode CPU Load | 4K Decode FPS | Decode CPU Load | Bitrate (Ratio) |
|---|---:|---:|---:|---:|---:|
| **4 threads (`qp=96`, ≤ 30% cap)** | **120.01 FPS** | **25.8%** | **217.93 FPS** | **28.5%** | **15.91 Mbps (187.7×)** |
| **4 threads (`qp=64`, ≤ 30% cap)** | **113.71 FPS** | **25.3%** | **208.94 FPS** | **28.3%** | **25.97 Mbps (115.0×)** |

### Universal CPU, GPU & WebAssembly Portability Verification

- **CPU Targets (`make test-multiarch`)**: All MLIR + LLVM IR modules cross-compile cleanly to `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `riscv64-unknown-linux-gnu`, and native `arm64-apple-macosx`.
- **GPU Targets (`make test-gpu-targets`)**: `src/mlir/gpu_kernels.mlir` outlines cleanly to MLIR `gpu.module` → **NVVM (CUDA)** & **ROCDL (AMDGPU)** and compiles directly to **NVIDIA PTX (`sm_80`)**, **AMD RDNA3 (`gfx1100`)**, and **SPIR-V 64 (`spirv64`)**.
- **WebAssembly SIMD128 (`make wasm`)**: Pure MLIR + pure LLVM IR compile directly to a freestanding **21 KB** `site/aaa_decoder.wasm` (zero libc, zero imports), decoding **native 4K 2160p @ 64.4–76.1 FPS** and **native 1080p @ 191.6–372.5 FPS** single-threaded in WASM SIMD128.

### Static Interactive Full-Duration Native CBR Gallery (`site/`)

Static gallery in [site/index.html](file:///Users/mio/work/aaa/site/index.html) serving all 4 test videos at **full duration (~10s), exact native resolution, and exact native audio rate** across **`100k`**, **`250k`**, **`3000K`**, and **`10000K` CBR** (`site/streams/*.aaa`, 16 streams), decoded live in-browser via `site/aaa_decoder.wasm` with automatic GPU backend selection in strict **`WebGPU → WebGL2 → WebGL`** priority order and ~2 Hz throttled UI updates:

| Clip (Full Duration, Native Res & Audio) | `100k` CBR | `250k` CBR | `3000K` CBR | `10000K` CBR |
|---|---|---|---|---|
| `sample-10s-2160p.mp4` (**3840×2160**, 300f, 44.1 kHz Mono) | `155.1 kbps` (20.52 dB) | `250.0 kbps` (22.48 dB) | `2999.4 kbps` (31.33 dB / VMAF 34.5) | `9997.7 kbps` (34.37 dB / VMAF 67.4) |
| `video.mp4` (**1920×1080**, 300f, 48 kHz Stereo) | `100.5 kbps` (20.48 dB) | `250.6 kbps` (23.34 dB) | `3003.6 kbps` (32.89 dB / VMAF 72.0) | `10000.1 kbps` (40.21 dB / VMAF 94.4) |
| `Big_Buck_Bunny` (**1920×1080**, 300f, Video Only) | `100.0 kbps` (25.15 dB) | `250.2 kbps` (26.04 dB) | `3000.0 kbps` (29.37 dB / VMAF 42.4) | `9998.4 kbps` (31.94 dB / VMAF 69.1) |
| `sample-10s.mp4` (**1920×1080**, 303f, 44.1 kHz Stereo) | `100.9 kbps` (17.81 dB) | `252.2 kbps` (19.13 dB) | `3012.2 kbps` (24.80 dB / VMAF 38.7) | `10032.2 kbps` (28.97 dB / VMAF 70.1) |

## Progress Log

See [PROGRESS.md](file:///Users/mio/work/aaa/PROGRESS.md) for the per-task engineering log.
