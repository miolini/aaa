# PROGRESS.md — AAA Engineering Log

## Task 1 — Bootstrap Repository, Architecture Docs, and GitHub Remote (`miolini/aaa`)
- **Date**: 2026-12-10
- **Summary**:
  - Created [AGENTS.md](AGENTS.md) establishing non-negotiable constraints (LLVM IR and MLIR only, 4K 120 FPS at <= 30% CPU load, VMAF/PSNR optimization, `videos/` test corpus, per-task `PROGRESS.md` + commit + push discipline).
  - Created [README.md](README.md) documenting the AAA neural reconstruction A/V codec architecture, tiny neural network design, residual bitstream flow, network streaming, and CLI specification.
  - Added `.gitignore` for build outputs and local `videos/` corpus.
  - Verified host toolchain: Apple M2 Pro (12 cores, 32 GB RAM), Homebrew LLVM/MLIR 23.1.4 (`mlir-opt`, `mlir-translate`, `opt`, `llc`), `ffmpeg` with `libvmaf` 3.2.1, `psnr`, `apsnr`.
  - Verified 4 test clips in `videos/`: `sample-10s-2160p.mp4` (4K 3840x2160 + audio), `Big_Buck_Bunny_1080_10s_5MB.mp4` (1080p), `sample-10s.mp4` (1080p + stereo audio), `video.mp4` (1080p + 48kHz stereo audio).
  - Initialized Git repository and created GitHub repository `miolini/aaa`.

## Task 2 — Build System and MLIR/LLVM IR Toolchain Verification
- **Date**: 2026-12-10
- **Summary**:
  - Created declarative [Makefile](Makefile) compiling pure MLIR (`src/mlir/*.mlir`) through `mlir-opt` (bare-pointer memref ABI) -> `mlir-translate` -> `opt -passes="default<O3>"` -> `llc -mcpu=apple-m2` and pure LLVM IR (`src/llvm/*.ll`), plus a `check-lang` guard that fails the build if any non-`.mlir`/`.ll` source file enters `src/` or `tests/`.
  - Added pure MLIR SIMD kernel [tests/smoke_kernel.mlir](tests/smoke_kernel.mlir) and pure LLVM IR test driver [tests/smoke_main.ll](tests/smoke_main.ll).
  - Verified `make smoke` builds cleanly with zero warnings, emits ARM64 NEON vector instructions (`ldr q0`, `fadd.4s`, `str q0`), and outputs `AAA smoke test PASS: out[0]=2.0 out[7]=86.0`.
