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

## Architecture Guidelines (True End-to-End Neural Codec — ZERO Hybrid Classical Tools)

- **NO classical hybrid codec components**:
  - Do **NOT** use classical hand-coded DCT/IDCT transforms, classical block motion estimation/compensation (ME/MC), or pixel-domain motion vectors.
  - The entire codec must be a **true end-to-end neural autoencoder**: `input A/V stream -> neural encoder E_theta -> quantized neural latent residual bitstream -> neural decoder D_phi -> output A/V stream`.
- **MLIR owns 100% of neural autoencoder compute & online learning**:
  - `neural_video_ae.mlir`: Learned 8×8 separable neural analysis encoder (`E_theta`), nonlinear perceptual bottleneck / soft-shrinkage activation, neural spatio-temporal latent residual prediction (`ΔZ = Z_t - Z_pred`), learned 8×8 neural synthesis decoder (`D_phi`), and learned 3×3 client post-synthesis residual CNN (`C_gamma`).
  - `nash_adapt.mlir`: Online end-to-end SGD / Hebbian-Oja neural weight self-adaptation (`aaa_neural_ae_adapt_weights`), multi-agent Nash equilibrium encoder controller (`aaa_nash_encoder_step`) over an unknown dynamic list of decoder instances, and client decoder self-adaptation (`aaa_nash_decoder_step`).
  - `neural_audio_ae.mlir`: Learned 32-sample 1D neural audio autoencoder (`E^A_theta -> quantized latent residual -> D^A_phi`) with learned perceptual latent masking.
  - `gpu_kernels.mlir`: Architecture-agnostic `scf.parallel` neural autoencoder GPU kernels lowering cleanly via MLIR `gpu` dialect to NVVM/ROCDL/PTX/AMDGCN/SPIR-V.
- **LLVM IR owns residual bitstream, entropy coding, threading, and network transport**:
  - `bitstream.ll`: `AAA2` container framing, 64-bit packet checksum, neural token skip-RLE + sparse `(zero_run, nonzero_level)` Golomb-Rice latent residual coder (with `llvm.cttz.i64`), and neural audio latent residual coder.
  - `threadpool.ll`: Hybrid atomic spin-then-park `pthread` slice workers for 4K 120 FPS within the ≤ 30% CPU load envelope.
  - `codec.ll`: End-to-end neural A/V frame pipeline, embedded self-adapted neural weights in keyframe headers, `gettimeofday` + `getrusage` telemetry.
  - `net.ll`: Multi-client POSIX TCP server (`serve`) serving an unknown dynamic list of decoders with live `AAAB` Nash utility feedback beacons + self-adapting `client`.
  - `main.ll`: CLI entrypoint (`encode`, `decode`, `bench`, `serve`, `client`).

## Verification Checklist Before Marking Any Task Done

- Zero non-LLVM-IR / non-MLIR source files introduced (`find src tests -type f` only `.ll` / `.mlir`).
- `make build` succeeds cleanly with zero errors.
- Relevant unit / integration / corpus / VMAF / PSNR / FPS / CPU-load checks executed and recorded in `PROGRESS.md`.
- `PROGRESS.md` appended, committed, and pushed to `miolini/aaa`.
