# AGENTS.md — Adaptive Audio-visual Autoencoder (AAA)

## Mission

**Adaptive Audio-visual Autoencoder (AAA)** is a self-adapting neural reconstruction audio/video codec. Audio and visual streams are predicted and encoded by tiny self-adapting neural autoencoders into a compact residual bitstream, streamed over the network to an **unknown, dynamic list of decoder instances**, and reconstructed on clients. Encoder and decoders continuously self-adapt toward **Nash equilibrium** to deliver maximum audio/video quality (VMAF/PSNR/APSNR) at the lowest bitrate within a **4K 120 FPS @ ≤ 30% system load** envelope.

## Hard Constraints (Non-Negotiable)

1. **Allowed Implementation Languages ONLY: LLVM IR (`.ll`) and MLIR (`.mlir`)**
   - Every line of codec logic, neural network kernels, self-adaptation / Nash equilibrium controllers, transforms, entropy coding, container/bitstream I/O, threading, networking, telemetry, and CLI must be written strictly in **LLVM IR** (`src/llvm/*.ll`) and **MLIR** (`src/mlir/*.mlir`).
   - Do **NOT** add C, C++, Rust, Python, Go, JavaScript, TypeScript, Zig, or Swift source files anywhere in the repository.
   - Only `Makefile` (declarative build rules invoking `mlir-opt`, `mlir-translate`, `opt`, `llc`, `llvm-link`, linker, and `ffmpeg` for test harness media extraction/VMAF/PSNR evaluation) and Markdown documentation (`*.md`) may exist alongside `.mlir` and `.ll`.
2. **Architecture-Agnostic CPU & GPU Portability (LLVM IR / MLIR Only)**
   - **Never** hardcode a CPU architecture triple (`arm64`, `x86_64`, etc.) or vendor ISA intrinsics inside `.ll` or `.mlir` source files.
   - All compute kernels must compile cleanly across any LLVM CPU backend (`aarch64`/`arm64`, `x86_64`, `riscv64`) and lower via MLIR `gpu` / `scf.parallel` dialects to GPU targets (`nvptx64`, `amdgcn`, `spirv`).
3. **Self-Adapting Multi-Agent Nash Equilibrium**
   - The encoder must serve an **unknown, dynamic list of decoder instances** (0..N concurrent clients joining/leaving at runtime).
   - Both the encoder's tiny autoencoder weights `θ_E` (online LMS/Newton adaptation) and rate-distortion-load strategy `(qp, λ)` and each decoder's local post-reconstruction neural weights `θ_{D_i}` must self-adapt via regret-minimizing proximal best-response toward Nash equilibrium (`Δ_Nash -> 0`), balancing VMAF/PSNR quality, minimum bitrate, and `<= 30%` system load.
4. **Performance Target: 4K (3840×2160) @ 120 FPS at ≤ 30% System Load**
   - Neural networks must remain tiny (fitting inside L1/registers) and SIMD-vectorized via MLIR lowering to target vector ISA (NEON / AVX / RVV / GPU warps).
   - Parallelism must stay bounded so `cpu_time / (wall_time * hw_cores) <= 0.30` while sustaining `>= 120 FPS` on 4K YUV420p frames.
5. **Quality Optimization Target: VMAF & PSNR**
   - Optimize visual reconstruction quality for both **VMAF** (perceptual fidelity, edge sharpness, anti-ringing) and **PSNR** (pixel MSE fidelity), plus high **Audio PSNR (APSNR)** for PCM audio streams.
6. **Test Corpus**
   - All functional, quality (VMAF/PSNR/APSNR), throughput (4K 120 FPS), CPU-load, self-adaptation, and multi-client network streaming tests must exercise the clips in `videos/`:
     - `videos/sample-10s-2160p.mp4` (4K 3840×2160 YUV420p + 44.1 kHz mono AAC)
     - `videos/Big_Buck_Bunny_1080_10s_5MB.mp4` (1080p YUV420p)
     - `videos/sample-10s.mp4` (1080p YUV420p + 44.1 kHz stereo AAC)
     - `videos/video.mp4` (1080p YUVJ420p + 48 kHz stereo AAC)
7. **Mandatory Per-Task Git & Progress Discipline**
   - After **every single completed task**:
     1. Append a timestamped entry to `PROGRESS.md` summarizing what was built, verified commands, and measured metrics.
     2. Stage and commit all relevant changes with a clear commit message.
     3. Push to `origin` (`miolini/aaa`).

## Repository Layout

```text
aaa/
├── AGENTS.md              # Agent rules and engineering constraints
├── README.md              # Architecture, build, usage, and benchmark report
├── PROGRESS.md            # Append-only per-task engineering log
├── Makefile               # Declarative MLIR/LLVM build & benchmark rules
├── src/
│   ├── mlir/              # Tiny neural network, transform, and SIMD kernels (.mlir)
│   └── llvm/              # Bitstream, entropy coder, threads, sockets, CLI (.ll)
├── tests/                 # Pure LLVM IR / MLIR test drivers
├── videos/                # Local test media corpus (gitignored)
└── build/                 # Compiled artifacts & temp test streams (gitignored)
```

## Toolchain & Build Pipeline

- **LLVM / MLIR**: Homebrew LLVM (`$(brew --prefix llvm)/bin`, LLVM 23+)
  - MLIR lowering: `mlir-opt` -> `mlir-translate --mlir-to-llvmir` -> `opt -O3` -> `llc -mcpu=native -filetype=obj`
  - LLVM IR compilation: `opt -O3` -> `llc -mcpu=native -filetype=obj`
  - Linking: system linker (`clang` driver used solely to link `.o` files against OS `libSystem` / `libpthread`, never compiling C source).
- **Metrics**: `ffmpeg` with `libvmaf`, `psnr`, `ssim`, and `apsnr` filters.

## Architecture Guidelines

- **MLIR owns numeric/neural compute**:
  - `video_nn.mlir`: 2×2 latent extractor, Tiny Neural Spatial Reconstruction Network (TNRN: edge-aware 3×3 conv + PixelShuffle 2×2 upsampler), Temporal Neural Predictor (I/P-frame gating), and Tiny Neural Post-Reconstruction Deblocking/Enhancement CNN.
  - `video_transform.mlir`: 4×4 integer forward/inverse block transform and perceptual dead-zone quantization/dequantization.
  - `audio_nn.mlir`: Tiny 1D causal neural audio predictor (adaptive multi-tap linear + nonlinear residual correction) and inverse reconstruction.
- **LLVM IR owns systems/control/transport**:
  - `bitstream.ll`: `AAA1` container framing, CRC32, skip-block bitmaps, zero-RLE + Golomb-Rice / zigzag residual coding.
  - `threadpool.ll`: Bounded `pthread` slice workers for 4K 120 FPS within the 30% CPU load envelope.
  - `codec.ll`: Video + audio frame pipeline, rate/QP control, `clock_gettime` + `getrusage` telemetry.
  - `net.ll`: POSIX TCP streaming server (`serve`) and client (`client`) transporting framed residual packets.
  - `main.ll`: CLI entrypoint (`encode`, `decode`, `bench`, `serve`, `client`).

## Verification Checklist Before Marking Any Task Done

- Zero non-LLVM-IR / non-MLIR source files introduced (`find src tests -type f` only `.ll` / `.mlir`).
- `make build` succeeds cleanly with zero errors.
- Relevant unit / integration / corpus / VMAF / PSNR / FPS / CPU-load checks executed and recorded in `PROGRESS.md`.
- `PROGRESS.md` appended, committed, and pushed to `miolini/aaa`.
