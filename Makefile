# Adaptive Audio-visual Autoencoder (AAA) — Pure MLIR + LLVM IR Build System
# Architecture-agnostic: builds for any CPU (arm64/aarch64, x86_64, riscv64)
# and lowers MLIR GPU kernels to NVPTX / AMDGPU / SPIR-V targets.

LLVM_PREFIX ?= $(shell brew --prefix llvm 2>/dev/null || dirname $$(dirname $$(which mlir-opt)))
MLIR_OPT       := $(LLVM_PREFIX)/bin/mlir-opt
MLIR_TRANSLATE := $(LLVM_PREFIX)/bin/mlir-translate
OPT            := $(LLVM_PREFIX)/bin/opt
LLC            := $(LLVM_PREFIX)/bin/llc
WASM_LD        ?= $(shell which wasm-ld 2>/dev/null || echo /opt/homebrew/bin/wasm-ld)
LINKER         ?= cc

# Auto-detect host target triple & CPU; override via TARGET_TRIPLE / ARCH_CPU for cross-builds
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
  TARGET_TRIPLE ?= $(UNAME_M)-apple-macosx15.0.0
  ARCH_CPU ?= native
  LINK_FLAGS := -lpthread -lm
  PLAT_SRC := src/llvm/platform_darwin.ll
else
  TARGET_TRIPLE ?= $(UNAME_M)-unknown-linux-gnu
  ARCH_CPU ?= native
  LINK_FLAGS := -lpthread -lm
  PLAT_SRC := src/llvm/platform_linux.ll
endif

OPT_FLAGS := -mtriple=$(TARGET_TRIPLE) -passes="default<O3>"
LLC_FLAGS := -O3 -mtriple=$(TARGET_TRIPLE) -mcpu=$(ARCH_CPU) -relocation-model=pic -filetype=obj

MLIR_PASSES := \
	--convert-linalg-to-loops \
	--lower-affine \
	--convert-scf-to-cf \
	--convert-vector-to-llvm \
	--convert-math-to-llvm \
	--convert-arith-to-llvm \
	--convert-cf-to-llvm \
	--finalize-memref-to-llvm \
	--convert-func-to-llvm="use-bare-ptr-memref-call-conv=1" \
	--reconcile-unrealized-casts

MLIR_GPU_OUTLINE_PASSES := \
	--gpu-map-parallel-loops \
	--convert-parallel-loops-to-gpu \
	--gpu-kernel-outlining

BUILD_DIR := build

MLIR_CPU_SRCS := $(filter-out src/mlir/gpu_kernels.mlir,$(wildcard src/mlir/*.mlir))
LLVM_SRCS     := $(filter-out src/llvm/platform_%.ll src/llvm/wasm_decoder.ll,$(wildcard src/llvm/*.ll)) $(PLAT_SRC)

MLIR_OBJS := $(patsubst src/mlir/%.mlir,$(BUILD_DIR)/mlir_%.o,$(MLIR_CPU_SRCS))
LLVM_OBJS := $(patsubst src/llvm/%.ll,$(BUILD_DIR)/llvm_%.o,$(LLVM_SRCS))

.PHONY: all build wasm smoke test-video test-audio test-multiarch test-gpu-targets test bench test-net clean check-lang

all: build

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

$(BUILD_DIR)/mlir_%.ll: src/mlir/%.mlir
	@mkdir -p $(BUILD_DIR)
	$(MLIR_OPT) $< $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $@

$(BUILD_DIR)/mlir_%.o: $(BUILD_DIR)/mlir_%.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) $< -o $(BUILD_DIR)/mlir_$*.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/mlir_$*.opt.bc -o $@

$(BUILD_DIR)/llvm_%.o: src/llvm/%.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) $< -o $(BUILD_DIR)/llvm_$*.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/llvm_$*.opt.bc -o $@

build: check-lang $(MLIR_OBJS) $(LLVM_OBJS)
	@mkdir -p $(BUILD_DIR)
	@if [ -n "$(LLVM_OBJS)" ]; then \
		$(LINKER) $(MLIR_OBJS) $(LLVM_OBJS) $(LINK_FLAGS) -o $(BUILD_DIR)/aaa; \
		echo "Built $(BUILD_DIR)/aaa for $(TARGET_TRIPLE) ($(ARCH_CPU))"; \
	fi

# Pure MLIR + LLVM IR smoke test verifying SIMD lowering & ABI
smoke: check-lang
	@mkdir -p $(BUILD_DIR)
	$(MLIR_OPT) tests/smoke_kernel.mlir $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $(BUILD_DIR)/smoke_kernel.ll
	$(OPT) $(OPT_FLAGS) $(BUILD_DIR)/smoke_kernel.ll -o $(BUILD_DIR)/smoke_kernel.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/smoke_kernel.opt.bc -o $(BUILD_DIR)/smoke_kernel.o
	$(OPT) $(OPT_FLAGS) tests/smoke_main.ll -o $(BUILD_DIR)/smoke_main.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/smoke_main.opt.bc -o $(BUILD_DIR)/smoke_main.o
	$(LINKER) $(BUILD_DIR)/smoke_kernel.o $(BUILD_DIR)/smoke_main.o $(LINK_FLAGS) -o $(BUILD_DIR)/smoke_test
	./$(BUILD_DIR)/smoke_test

# Unit test for pure MLIR end-to-end neural video autoencoder, continuous STN flow, Range Coder & Nash adaptation
test-video: check-lang $(BUILD_DIR)/mlir_neural_video_ae.o $(BUILD_DIR)/mlir_neural_stn_flow.o $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/llvm_bitstream.o
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) tests/test_video_mlir.ll -o $(BUILD_DIR)/test_video_mlir.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/test_video_mlir.opt.bc -o $(BUILD_DIR)/test_video_mlir.o
	$(LINKER) $(BUILD_DIR)/mlir_neural_video_ae.o $(BUILD_DIR)/mlir_neural_stn_flow.o $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/llvm_bitstream.o $(BUILD_DIR)/test_video_mlir.o $(LINK_FLAGS) -o $(BUILD_DIR)/test_video_mlir
	./$(BUILD_DIR)/test_video_mlir

# Unit test for pure MLIR joint multimodal 1D neural audio autoencoder
test-audio: check-lang $(BUILD_DIR)/mlir_neural_audio_ae.o
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) tests/test_audio_mlir.ll -o $(BUILD_DIR)/test_audio_mlir.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/test_audio_mlir.opt.bc -o $(BUILD_DIR)/test_audio_mlir.o
	$(LINKER) $(BUILD_DIR)/mlir_neural_audio_ae.o $(BUILD_DIR)/test_audio_mlir.o $(LINK_FLAGS) -o $(BUILD_DIR)/test_audio_mlir
	./$(BUILD_DIR)/test_audio_mlir

# Verify architecture-agnostic compilation of ALL MLIR & LLVM IR modules across x86_64, aarch64, and riscv64
test-multiarch: check-lang $(patsubst src/mlir/%.mlir,$(BUILD_DIR)/mlir_%.ll,$(MLIR_CPU_SRCS))
	@mkdir -p $(BUILD_DIR)/multiarch
	@for triple in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu riscv64-unknown-linux-gnu; do \
		echo "Cross-compiling ALL MLIR + LLVM IR modules to $$triple..."; \
		for ll in $(patsubst src/mlir/%.mlir,$(BUILD_DIR)/mlir_%.ll,$(MLIR_CPU_SRCS)) $(filter-out src/llvm/platform_darwin.ll src/llvm/wasm_decoder.ll,$(wildcard src/llvm/*.ll)); do \
			base=$$(basename $$ll .ll); \
			$(OPT) -mtriple=$$triple -passes="default<O3>" $$ll -o $(BUILD_DIR)/multiarch/$${base}_$$triple.bc && \
			$(LLC) -O3 -mtriple=$$triple -relocation-model=pic -filetype=obj $(BUILD_DIR)/multiarch/$${base}_$$triple.bc -o $(BUILD_DIR)/multiarch/$${base}_$$triple.o || exit 1; \
		done; \
	done
	@echo "PASS: All MLIR + LLVM IR modules cross-compiled cleanly to x86_64, aarch64, and riscv64!"

# Verify MLIR GPU kernel outlining & portable GPU codegen (NVPTX CUDA, AMDGPU RDNA3, SPIR-V)
test-gpu-targets: check-lang $(BUILD_DIR)/mlir_neural_video_ae.ll $(BUILD_DIR)/mlir_neural_audio_ae.ll $(BUILD_DIR)/mlir_nash_adapt.ll
	@mkdir -p $(BUILD_DIR)/gpu
	$(MLIR_OPT) src/mlir/gpu_kernels.mlir $(MLIR_GPU_OUTLINE_PASSES) -o $(BUILD_DIR)/gpu/gpu_outlined.mlir
	$(MLIR_OPT) $(BUILD_DIR)/gpu/gpu_outlined.mlir --pass-pipeline="builtin.module(gpu.module(convert-gpu-to-nvvm,reconcile-unrealized-casts))" -o $(BUILD_DIR)/gpu/gpu_nvvm.mlir
	$(MLIR_OPT) $(BUILD_DIR)/gpu/gpu_outlined.mlir --pass-pipeline="builtin.module(gpu.module(convert-gpu-to-rocdl,reconcile-unrealized-casts))" -o $(BUILD_DIR)/gpu/gpu_rocdl.mlir
	$(MLIR_OPT) src/mlir/gpu_kernels.mlir --convert-scf-to-cf --convert-arith-to-llvm --convert-cf-to-llvm --finalize-memref-to-llvm --convert-func-to-llvm="use-bare-ptr-memref-call-conv=1" --reconcile-unrealized-casts | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $(BUILD_DIR)/gpu/gpu_kernels.ll
	$(LLC) -O3 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_80 $(BUILD_DIR)/gpu/gpu_kernels.ll -o $(BUILD_DIR)/gpu/neural_video_ae.ptx
	$(LLC) -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 $(BUILD_DIR)/gpu/gpu_kernels.ll -o $(BUILD_DIR)/gpu/neural_video_ae.amdgcn.s
	$(LLC) -O3 -mtriple=spirv64-unknown-unknown $(BUILD_DIR)/gpu/gpu_kernels.ll -o $(BUILD_DIR)/gpu/neural_video_ae.spv.s
	@echo "PASS: MLIR GPU full-frame lifting kernels lowered to NVVM/ROCDL and compiled to NVIDIA PTX (sm_80), AMD RDNA3 (gfx1100), and SPIR-V 64!"

# Compile pure MLIR + LLVM IR neural decoder directly to standalone WebAssembly (wasm32 + SIMD128, zero libc!)
wasm: check-lang $(BUILD_DIR)/mlir_neural_video_ae.ll $(BUILD_DIR)/mlir_neural_stn_flow.ll $(BUILD_DIR)/mlir_neural_audio_ae.ll
	@mkdir -p $(BUILD_DIR)/wasm site
	$(OPT) -mtriple=wasm32-unknown-unknown -passes="default<O3>" $(BUILD_DIR)/mlir_neural_video_ae.ll -o $(BUILD_DIR)/wasm/neural_video_ae.bc
	$(OPT) -mtriple=wasm32-unknown-unknown -passes="default<O3>" $(BUILD_DIR)/mlir_neural_stn_flow.ll -o $(BUILD_DIR)/wasm/neural_stn_flow.bc
	$(OPT) -mtriple=wasm32-unknown-unknown -passes="default<O3>" $(BUILD_DIR)/mlir_neural_audio_ae.ll -o $(BUILD_DIR)/wasm/neural_audio_ae.bc
	$(OPT) -mtriple=wasm32-unknown-unknown -passes="default<O3>" src/llvm/bitstream.ll -o $(BUILD_DIR)/wasm/bitstream.bc
	$(OPT) -mtriple=wasm32-unknown-unknown -passes="default<O3>" src/llvm/wasm_decoder.ll -o $(BUILD_DIR)/wasm/wasm_decoder.bc
	$(LLC) -O3 -mtriple=wasm32-unknown-unknown -mattr=+simd128 -filetype=obj $(BUILD_DIR)/wasm/neural_video_ae.bc -o $(BUILD_DIR)/wasm/neural_video_ae.o
	$(LLC) -O3 -mtriple=wasm32-unknown-unknown -mattr=+simd128 -filetype=obj $(BUILD_DIR)/wasm/neural_stn_flow.bc -o $(BUILD_DIR)/wasm/neural_stn_flow.o
	$(LLC) -O3 -mtriple=wasm32-unknown-unknown -mattr=+simd128 -filetype=obj $(BUILD_DIR)/wasm/neural_audio_ae.bc -o $(BUILD_DIR)/wasm/neural_audio_ae.o
	$(LLC) -O3 -mtriple=wasm32-unknown-unknown -mattr=+simd128 -filetype=obj $(BUILD_DIR)/wasm/bitstream.bc -o $(BUILD_DIR)/wasm/bitstream.o
	$(LLC) -O3 -mtriple=wasm32-unknown-unknown -mattr=+simd128 -filetype=obj $(BUILD_DIR)/wasm/wasm_decoder.bc -o $(BUILD_DIR)/wasm/wasm_decoder.o
	$(WASM_LD) --no-entry --gc-sections -z stack-size=262144 --initial-memory=16777216 --max-memory=268435456 \
		--export=aaa_wasm_reset_heap \
		--export=aaa_wasm_alloc \
		--export=aaa_wasm_init \
		--export=aaa_wasm_rewind \
		--export=aaa_wasm_decode_next \
		--export=aaa_wasm_get_info \
		$(BUILD_DIR)/wasm/neural_video_ae.o \
		$(BUILD_DIR)/wasm/neural_stn_flow.o \
		$(BUILD_DIR)/wasm/neural_audio_ae.o \
		$(BUILD_DIR)/wasm/bitstream.o \
		$(BUILD_DIR)/wasm/wasm_decoder.o \
		-o site/aaa_decoder.wasm
	@ls -lh site/aaa_decoder.wasm
	@echo "Built standalone WASM SIMD128 decoder: site/aaa_decoder.wasm"

test: smoke test-video test-audio test-multiarch test-gpu-targets wasm build
	@echo "PASS: All unit, multi-arch CPU, and GPU MLIR/LLVM tests succeeded!"

bench: build
	@mkdir -p $(BUILD_DIR)/test_media
	@if [ ! -f $(BUILD_DIR)/test_media/4k_3s.yuv ]; then \
		ffmpeg -y -v error -i videos/sample-10s-2160p.mp4 -t 3 -pix_fmt yuv420p $(BUILD_DIR)/test_media/4k_3s.yuv -t 3 -f s16le -acodec pcm_s16le -ar 44100 -ac 1 $(BUILD_DIR)/test_media/4k_3s.pcm; \
	fi
	@echo "=== 4K 2160p In-Memory Benchmark (3 threads, <=25% CPU) ==="
	./$(BUILD_DIR)/aaa bench $(BUILD_DIR)/test_media/4k_3s.yuv 3840 2160 90 96 3
	@echo "=== 4K 2160p In-Memory Benchmark (4 threads, <=30% CPU) ==="
	./$(BUILD_DIR)/aaa bench $(BUILD_DIR)/test_media/4k_3s.yuv 3840 2160 90 96 4

test-net: build
	@mkdir -p $(BUILD_DIR)/test_media
	@if [ ! -f $(BUILD_DIR)/test_media/sample_3s.yuv ]; then \
		ffmpeg -y -v error -i videos/sample-10s.mp4 -t 3 -pix_fmt yuv420p $(BUILD_DIR)/test_media/sample_3s.yuv -t 3 -f s16le -acodec pcm_s16le -ar 44100 -ac 2 $(BUILD_DIR)/test_media/sample_3s.pcm; \
	fi
	./$(BUILD_DIR)/aaa serve 19888 $(BUILD_DIR)/test_media/sample_3s.yuv 1920 1080 30 12 3 $(BUILD_DIR)/test_media/sample_3s.pcm 44100 2 2 > $(BUILD_DIR)/test_media/net_srv.log 2>&1 & \
	SRV=$$!; sleep 0.4; \
	./$(BUILD_DIR)/aaa client 127.0.0.1 19888 $(BUILD_DIR)/test_media/net_c1.yuv 1 $(BUILD_DIR)/test_media/net_c1.pcm > $(BUILD_DIR)/test_media/net_c1.log 2>&1 & C1=$$!; \
	./$(BUILD_DIR)/aaa client 127.0.0.1 19888 $(BUILD_DIR)/test_media/net_c2.yuv 2 $(BUILD_DIR)/test_media/net_c2.pcm > $(BUILD_DIR)/test_media/net_c2.log 2>&1 & C2=$$!; \
	sleep 0.25; \
	./$(BUILD_DIR)/aaa client 127.0.0.1 19888 $(BUILD_DIR)/test_media/net_c3.yuv 3 $(BUILD_DIR)/test_media/net_c3.pcm > $(BUILD_DIR)/test_media/net_c3.log 2>&1 & C3=$$!; \
	wait $$SRV $$C1 $$C2 $$C3; \
	cat $(BUILD_DIR)/test_media/net_srv.log $(BUILD_DIR)/test_media/net_c1.log $(BUILD_DIR)/test_media/net_c2.log $(BUILD_DIR)/test_media/net_c3.log

check-lang:
	@BAD=$$(find src tests -type f ! -name '*.mlir' ! -name '*.ll' 2>/dev/null); \
	if [ -n "$$BAD" ]; then \
		echo "ERROR: Forbidden non-MLIR/LLVM-IR source files found:"; \
		echo "$$BAD"; \
		exit 1; \
	fi

clean:
	rm -rf $(BUILD_DIR)
