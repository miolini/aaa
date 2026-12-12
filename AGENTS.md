# AGENTS.md — Adaptive Audio-visual Autoencoder (AAA)

## Mission

**Adaptive Audio-visual Autoencoder (AAA)** is a true direct end-to-end, self-adapting neural reconstruction audio/video codec. Full video frames and full audio sample buffers are jointly encoded by tiny full-frame self-adapting neural autoencoders into a compact quantized neural latent residual bitstream, streamed over the network to an **unknown, dynamic list of decoder instances**, and reconstructed directly on clients. Encoder and decoders continuously self-adapt toward **Nash equilibrium** to deliver state-of-the-art audio/video quality (VMAF/PSNR/APSNR) at the lowest bitrate within a **4K 120 FPS @ ≤ 30% system load** envelope.

## Hard Constraints (Non-Negotiable)

0. **Absolute Engineering Honesty — Always Deliver What Was Asked (No Lying, No Rebranding, No Silent Downgrades)**
   - **Never lie, mislead, or rebrand** classical/non-neural algorithms (such as linear lifting wavelets, ridge least-squares filter fits, scalar Wiener decay, or hand-coded lookup-table entropy coders) as "neural networks", "neural autoencoders", or "deep learning" just to satisfy performance or language constraints.
   - **Always build genuinely what the user asked for**, even when it is technically challenging (e.g., real nonlinear neural layers with learned weights and activations, real neural training/adaptation, and real learned entropy/latent models).
   - **Surface conflicts immediately**: If hard constraints genuinely conflict with physics, compute budgets, or available tooling, **stop and report the exact conflict honestly** with concrete trade-offs and ask the user how to proceed — never silently substitute an easier classical approximation and claim it meets the request.
1. **Allowed Implementation Languages ONLY: LLVM IR (`.ll`) and MLIR (`.mlir`)**
   - Every line of codec logic, neural network kernels, self-adaptation / Nash equilibrium controllers, entropy coding, container/bitstream I/O, threading, networking, telemetry, WASM decoder, and CLI in `src/` and `tests/` must be written strictly in **LLVM IR** (`src/llvm/*.ll`) and **MLIR** (`src/mlir/*.mlir`).
   - Do **NOT** add C, C++, Rust, Python, Go, JavaScript, TypeScript, Zig, or Swift source files anywhere under `src/` or `tests/`.
   - Alongside `.mlir` and `.ll`, only `Makefile`, `.gitattributes`, Markdown documentation (`*.md`), and the static web showcase (`site/index.html`, compiled `site/aaa_decoder.wasm`, and Git-LFS-tracked `site/streams/*.aaa`) may exist.
2. **Direct Full-Frame & Full-Sample End-to-End Neural Compression ONLY**
   - **NO 3×3 CNNs or windowed patch filters anywhere**: Do **NOT** use 3×3 spatial or temporal CNNs — no in-loop 3×3 CNN, no client post-synthesis 3×3 CNN, no dilated 3×3 temporal conv, and no 3×3 GPU post-filter shader in the web gallery.
   - **NO block splitting or small-chunk splitting**: Do **NOT** split video frames into blocks (no 8×8 / 16×16 blocks or spatial tiles) and do **NOT** split audio into small fixed blocks (no 8-sample or 32-sample chunking). Pass **full video frames** and **full audio sample tensors** directly as-is into the neural codec.
   - **NO classical hybrid codec components**: Do **NOT** use classical hand-coded DCT/IDCT transforms, classical block motion estimation/compensation (ME/MC), or block pixel-domain motion vectors.
   - **Joint Audio + Video Processing**: Process audio and video streams together so cross-modal correlations improve both compression ratio and reconstruction quality.
   - The entire codec must be a **true direct end-to-end neural autoencoder**: `full input A/V frames & samples -> direct full-frame neural encoder E_θ -> quantized neural latent residual bitstream -> direct full-frame neural decoder D_φ -> full output A/V frames & samples`.
3. **Zero Source Degradation (No Clipping, No Resizing, No Resampling)**
   - **Do NOT clip or truncate sample videos**: always encode, decode, and evaluate the **full duration** of every test video.
   - **Do NOT resize video**: always preserve native source resolution (e.g., `3840×2160`, `1920×1080`).
   - **Decoder sampling**: Preserve native output by default and for source quality measurements. On explicit client request, synthesize other resolutions and frame rates directly from learned latent fields. Never resize or blend decoded images. Keep source encoding, full duration, packet sequence and PCM unchanged. Benchmark sampled outputs separately against appropriate reference captures.
   - **Do NOT resample audio**: always preserve native source sampling rate (e.g., `44.1 kHz`, `48 kHz`) and native channel count.
4. **Architecture-Agnostic CPU, GPU & WebAssembly Portability (LLVM IR / MLIR Only)**
   - **Never** hardcode a CPU architecture triple (`arm64`, `x86_64`, etc.) or vendor ISA intrinsics inside `.ll` or `.mlir` source files.
   - All compute kernels must compile cleanly across any LLVM CPU backend (`aarch64`/`arm64`, `x86_64`, `riscv64`), lower via MLIR `gpu` / `scf.parallel` dialects to GPU targets (`nvptx64`, `amdgcn`, `spirv`), and compile freestanding (zero libc) to `wasm32 + SIMD128` (`site/aaa_decoder.wasm`).
5. **Self-Adapting Multi-Agent Nash Equilibrium**
   - The encoder must serve an **unknown, dynamic list of decoder instances** (0..N concurrent clients joining/leaving at runtime).
   - Both the encoder's full-frame autoencoder weights `θ_E` (online adaptation) and rate-distortion-load strategy `(qp, λ)` and each decoder's local full-frame neural synthesis adaptation `θ_{D_i}` must self-adapt via regret-minimizing proximal best-response toward Nash equilibrium (`Δ_Nash -> 0`), balancing VMAF/PSNR/APSNR quality, minimum bitrate, and `<= 30%` system load.
6. **Performance Target: 4K (3840×2160) @ 120 FPS at ≤ 30% System Load & Lightweight Web UI**
   - Neural networks must remain tiny (fitting inside L1/registers) and SIMD-vectorized via MLIR lowering to target vector ISA (NEON / AVX / RVV / WASM SIMD128 / GPU warps).
   - Parallelism must stay bounded so `cpu_time / (wall_time * hw_cores) <= 0.30` while sustaining `>= 120 FPS` on 4K YUV420p frames.
   - The interactive web gallery (`site/index.html`) must use the WASM decoder with GPU display acceleration in strict **`WebGPU → WebGL2 → WebGL`** priority order and throttle UI/telemetry updates so the page never tanks host performance.
7. **Quality & Compression Target: State-of-the-Art VMAF, PSNR & APSNR Across All Bitrates**
   - Optimize visual reconstruction quality for both **VMAF** (perceptual fidelity, edge sharpness, anti-ringing) and **PSNR** (pixel MSE fidelity), plus high **Audio PSNR (APSNR)** for native-rate PCM audio streams.
   - Encode and evaluate all corpus clips at **`100k`, `250k`, `3000K`, and `10000K` CBR** bitrates.
   - Improvements targeting ultra-low bitrates (`100k`, `250k`) must be **generic end-to-end neural compression improvements** that also improve higher bitrates (`3000K`, `10000K`).
8. **Test Corpus (Full Duration, Native Resolution, Native Audio Rate)**
   - All functional, quality (VMAF/PSNR/APSNR), throughput (4K 120 FPS), CPU-load, self-adaptation, and multi-client network streaming tests must exercise the clips in `videos/` at full duration and native specs:
     - `videos/sample-10s-2160p.mp4` (4K `3840×2160` YUV420p, full 300 frames / 10.0s + `44.1 kHz` mono)
     - `videos/Big_Buck_Bunny_1080_10s_5MB.mp4` (1080p `1920×1080` YUV420p, full 300 frames / 10.0s, video only)
     - `videos/sample-10s.mp4` (1080p `1920×1080` YUV420p, full 303 frames / 10.11s + `44.1 kHz` stereo)
     - `videos/video.mp4` (1080p `1920×1080` YUVJ420p, full 300 frames / 10.0s + `48 kHz` stereo)
9. **Large Files ONLY via Git LFS**
   - All large binary files (including encoded streams `*.aaa`) MUST ONLY be tracked and uploaded via **Git LFS** (`.gitattributes`). Never commit or push raw large binary blobs directly to Git object storage.
10. **Mandatory Per-Task Git & Progress Discipline**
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
├── .gitattributes         # Git LFS tracking for large files (*.aaa)
├── src/
│   ├── mlir/              # Full-frame neural A/V autoencoder, STN flow, Nash & GPU kernels (.mlir)
│   └── llvm/              # Entropy coder, bitstream, threads, sockets, WASM decoder, CLI (.ll)
├── tests/                 # Pure LLVM IR / MLIR test drivers
├── site/                  # Static interactive gallery (index.html, aaa_decoder.wasm, LFS streams/*.aaa)
├── videos/                # Local test media corpus (gitignored)
└── build/                 # Compiled artifacts & temp test streams (gitignored)
```

## Toolchain & Build Pipeline

- **LLVM / MLIR**: Homebrew LLVM (`$(brew --prefix llvm)/bin`, LLVM 23+)
  - MLIR lowering: `mlir-opt` -> `mlir-translate --mlir-to-llvmir` -> `opt -O3` -> `llc -mcpu=native -filetype=obj`
  - LLVM IR compilation: `opt -O3` -> `llc -mcpu=native -filetype=obj`
  - WASM compilation: `opt -mtriple=wasm32-unknown-unknown` -> `llc -mattr=+simd128` -> `wasm-ld --no-entry`
  - Linking: system linker (`cc` driver used solely to link `.o` files against OS `libSystem` / `libpthread`, never compiling C source).
- **Metrics**: `ffmpeg` with `libvmaf`, `psnr`, `ssim`, and `apsnr` filters.

## Architecture Guidelines (Direct Full-Frame End-to-End Neural Codec — ZERO Blocks, ZERO 3×3 CNNs, ZERO Classical Tools)

- **Strictly forbidden components**:
  - **NO** 3×3 CNNs (no in-loop 3×3 CNN, no client post-synthesis 3×3 CNN, no dilated 3×3 temporal conv, no 3×3 GPU filter shader).
  - **NO** block splitting (no 8×8 / 16×16 video blocks, no small audio chunks).
  - **NO** classical DCT/IDCT, classical block ME/MC, or block pixel-domain motion vectors.
  - **NO** video resizing, audio resampling, or clip truncation.
- **MLIR owns 100% of full-frame neural autoencoder compute & online learning**:
  - `neural_video_ae.mlir`: Deep multi-level full-frame learned convolutional lifting autoencoder (`E_θ` / `D_φ`), nonlinear perceptual soft-shrinkage bottleneck, and latent-domain per-subband MMSE restoration scaling — operating directly on full frames without blocks or 3×3 CNNs.
  - `neural_stn_flow.mlir` (when present): Continuous full-frame bilinear Spatial Transformer Network (STN) latent optical flow warping across full Y/U/V frames (zero blocks, zero 3×3 conv).
  - `nash_adapt.mlir`: Online full-frame neural lifting weight self-adaptation, multi-agent Nash equilibrium encoder controller (`aaa_nash_encoder_step`) over an unknown dynamic list of decoder instances, and client decoder full-frame self-adaptation (`aaa_nash_decoder_step`).
  - `neural_audio_ae.mlir`: Full-frame multi-level 1D joint audio neural autoencoder (`E^A_θ -> quantized latent residual -> D^A_φ`) at native sampling rate (44.1/48 kHz) with cross-modal A/V conditioning.
  - `gpu_kernels.mlir`: Architecture-agnostic `scf.parallel` full-frame neural autoencoder GPU kernels lowering cleanly via MLIR `gpu` dialect to NVVM/ROCDL/PTX/AMDGCN/SPIR-V.
- **LLVM IR owns residual bitstream, entropy coding, threading, WASM, and network transport**:
  - `bitstream.ll`: Container framing, 64-bit packet checksum, and freestanding context-adaptive entropy coding (Range Coder / sparse zero-skip) for full-frame video & audio neural latents.
  - `threadpool.ll`: Hybrid atomic spin-then-park `pthread` workers for 4K 120 FPS within the ≤ 30% CPU load envelope.
  - `codec.ll`: Joint end-to-end full-frame neural A/V pipeline, embedded self-adapted neural weights, CBR/RD control, `gettimeofday` + `getrusage` telemetry.
  - `wasm_decoder.ll`: Freestanding zero-libc WASM32 SIMD128 full-frame neural decoder exported to `site/aaa_decoder.wasm`.
  - `net.ll`: Multi-client POSIX TCP server (`serve`) serving an unknown dynamic list of decoders with live `AAAB` Nash utility feedback beacons + self-adapting `client`.
  - `main.ll`: CLI entrypoint (`encode`, `decode`, `bench`, `serve`, `client`).

## Verification Checklist Before Marking Any Task Done

- Zero non-LLVM-IR / non-MLIR source files in `src/` and `tests/` (`make check-lang`).
- Zero 3×3 CNNs, zero block splitting, zero video resizing, zero audio resampling, and zero duration clipping.
- `make build` and `make test` (including multi-arch CPU, GPU targets, and `wasm`) succeed cleanly with zero errors.
- Relevant quality (VMAF/PSNR/APSNR across `100k`/`250k`/`3000K`/`10000K`), throughput (4K ≥ 120 FPS), and CPU-load (≤ 30%) checks executed and recorded in `PROGRESS.md`.
- After every codec, model or compression quality change, run `make gallery` with the evaluated checkpoint. Reencode all 24 full native streams, refresh WASM, measured scores and cache revision, commit the site with the change, then verify GitHub Pages serves the new assets.
- Large binary files (`*.aaa`) verified tracked via Git LFS (`git lfs status`).
- `PROGRESS.md` appended, committed, and pushed to `miolini/aaa`.
