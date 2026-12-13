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
# Specialize shared training and inference paths before dead code elimination.
SYNTH_OPT := -passes="forceattrs,always-inline,default<O3>" -force-attribute=video_synthesis:alwaysinline -force-attribute=audio_synthesis:alwaysinline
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

.DELETE_ON_ERROR:
all: build

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

$(BUILD_DIR)/mlir_%.ll: src/mlir/%.mlir
	@mkdir -p $(BUILD_DIR)
	set -eo pipefail; $(MLIR_OPT) $< $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $@

$(BUILD_DIR)/mlir_%.o: $(BUILD_DIR)/mlir_%.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) -mtriple=$(TARGET_TRIPLE) $(SYNTH_OPT) $< -o $(BUILD_DIR)/mlir_$*.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/mlir_$*.opt.bc -o $@

$(BUILD_DIR)/llvm_%.o: src/llvm/%.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) $< -o $(BUILD_DIR)/llvm_$*.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/llvm_$*.opt.bc -o $@

build: check-lang $(BUILD_DIR)/aaa
	@echo "Built $(BUILD_DIR)/aaa for $(TARGET_TRIPLE) ($(ARCH_CPU))"

$(BUILD_DIR)/aaa: $(MLIR_OBJS) $(LLVM_OBJS) Makefile
	@mkdir -p $(BUILD_DIR)
	$(LINKER) $(MLIR_OBJS) $(LLVM_OBJS) $(LINK_FLAGS) -o $@

# Pure MLIR + LLVM IR smoke test verifying SIMD lowering & ABI
smoke: check-lang
	@mkdir -p $(BUILD_DIR)
	set -eo pipefail; $(MLIR_OPT) tests/smoke_kernel.mlir $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $(BUILD_DIR)/smoke_kernel.ll
	$(OPT) $(OPT_FLAGS) $(BUILD_DIR)/smoke_kernel.ll -o $(BUILD_DIR)/smoke_kernel.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/smoke_kernel.opt.bc -o $(BUILD_DIR)/smoke_kernel.o
	$(OPT) $(OPT_FLAGS) tests/smoke_main.ll -o $(BUILD_DIR)/smoke_main.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/smoke_main.opt.bc -o $(BUILD_DIR)/smoke_main.o
	$(LINKER) $(BUILD_DIR)/smoke_kernel.o $(BUILD_DIR)/smoke_main.o $(LINK_FLAGS) -o $(BUILD_DIR)/smoke_test
	./$(BUILD_DIR)/smoke_test

# Unit test for pure MLIR unified end-to-end joint A/V neural autoencoder (video path, latent recurrence, Range Coder & Nash)
test-video: check-lang $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/llvm_bitstream.o
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) tests/test_video_mlir.ll -o $(BUILD_DIR)/test_video_mlir.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/test_video_mlir.opt.bc -o $(BUILD_DIR)/test_video_mlir.o
	$(LINKER) $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/llvm_bitstream.o $(BUILD_DIR)/test_video_mlir.o $(LINK_FLAGS) -o $(BUILD_DIR)/test_video_mlir
	./$(BUILD_DIR)/test_video_mlir

# Unit test for pure MLIR unified end-to-end joint A/V neural autoencoder (4-tap cubic audio + V<->A coupling + lossless)
test-audio: check-lang $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) tests/test_audio_mlir.ll -o $(BUILD_DIR)/test_audio_mlir.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/test_audio_mlir.opt.bc -o $(BUILD_DIR)/test_audio_mlir.o
	$(LINKER) $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/test_audio_mlir.o $(LINK_FLAGS) -o $(BUILD_DIR)/test_audio_mlir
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
test-gpu-targets: check-lang $(BUILD_DIR)/mlir_neural_av_ae.ll $(BUILD_DIR)/mlir_nash_adapt.ll
	@mkdir -p $(BUILD_DIR)/gpu
	$(MLIR_OPT) src/mlir/gpu_kernels.mlir $(MLIR_GPU_OUTLINE_PASSES) -o $(BUILD_DIR)/gpu/gpu_outlined.mlir
	$(MLIR_OPT) $(BUILD_DIR)/gpu/gpu_outlined.mlir --pass-pipeline="builtin.module(gpu.module(convert-gpu-to-nvvm,reconcile-unrealized-casts))" -o $(BUILD_DIR)/gpu/gpu_nvvm.mlir
	$(MLIR_OPT) $(BUILD_DIR)/gpu/gpu_outlined.mlir --pass-pipeline="builtin.module(gpu.module(convert-gpu-to-rocdl,reconcile-unrealized-casts))" -o $(BUILD_DIR)/gpu/gpu_rocdl.mlir
	set -eo pipefail; $(MLIR_OPT) src/mlir/gpu_kernels.mlir --convert-scf-to-cf --convert-math-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --finalize-memref-to-llvm --convert-func-to-llvm="use-bare-ptr-memref-call-conv=1" --reconcile-unrealized-casts | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $(BUILD_DIR)/gpu/gpu_kernels.ll
	$(LLC) -O3 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_80 $(BUILD_DIR)/gpu/gpu_kernels.ll -o $(BUILD_DIR)/gpu/neural_av_ae.ptx
	$(LLC) -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 $(BUILD_DIR)/gpu/gpu_kernels.ll -o $(BUILD_DIR)/gpu/neural_av_ae.amdgcn.s
	$(LLC) -O3 -mtriple=spirv64-unknown-unknown $(BUILD_DIR)/gpu/gpu_kernels.ll -o $(BUILD_DIR)/gpu/neural_av_ae.spv.s
	@echo "PASS: MLIR GPU unified A/V lifting kernels lowered to NVVM/ROCDL and compiled to NVIDIA PTX (sm_80), AMD RDNA3 (gfx1100), and SPIR-V 64!"

# Compile pure MLIR + LLVM IR unified A/V neural decoder directly to standalone WebAssembly (wasm32 + SIMD128, zero libc!)
wasm: check-lang $(BUILD_DIR)/mlir_neural_av_ae.ll
	@mkdir -p $(BUILD_DIR)/wasm site
	$(OPT) -mtriple=wasm32-unknown-unknown $(SYNTH_OPT) $(BUILD_DIR)/mlir_neural_av_ae.ll -o $(BUILD_DIR)/wasm/neural_av_ae.bc
	$(OPT) -mtriple=wasm32-unknown-unknown -passes="default<O3>" src/llvm/bitstream.ll -o $(BUILD_DIR)/wasm/bitstream.bc
	$(OPT) -mtriple=wasm32-unknown-unknown -passes="default<O3>" src/llvm/wasm_decoder.ll -o $(BUILD_DIR)/wasm/wasm_decoder.bc
	$(LLC) -O3 -mtriple=wasm32-unknown-unknown -mattr=+simd128 -filetype=obj $(BUILD_DIR)/wasm/neural_av_ae.bc -o $(BUILD_DIR)/wasm/neural_av_ae.o
	$(LLC) -O3 -mtriple=wasm32-unknown-unknown -mattr=+simd128 -filetype=obj $(BUILD_DIR)/wasm/bitstream.bc -o $(BUILD_DIR)/wasm/bitstream.o
	$(LLC) -O3 -mtriple=wasm32-unknown-unknown -mattr=+simd128 -filetype=obj $(BUILD_DIR)/wasm/wasm_decoder.bc -o $(BUILD_DIR)/wasm/wasm_decoder.o
	$(WASM_LD) --no-entry --gc-sections -z stack-size=262144 --initial-memory=16777216 --max-memory=268435456 \
		--export=aaa_wasm_reset_heap \
		--export=aaa_wasm_alloc \
		--export=aaa_wasm_init \
		--export=aaa_wasm_rewind \
		--export=aaa_wasm_decode_next \
		--export=aaa_wasm_field_next \
		--export=aaa_wasm_field_sample \
		--export=aaa_wasm_get_info \
		$(BUILD_DIR)/wasm/neural_av_ae.o \
		$(BUILD_DIR)/wasm/bitstream.o \
		$(BUILD_DIR)/wasm/wasm_decoder.o \
		-o site/aaa_decoder.wasm
	@ls -lh site/aaa_decoder.wasm
	@echo "Built standalone WASM SIMD128 decoder: site/aaa_decoder.wasm"

test: smoke test-joint test-video test-audio test-multiarch test-gpu-targets wasm build
	@echo "PASS: All unit, multi-arch CPU, and GPU MLIR/LLVM tests succeeded!"

# Exercise complete streams, including PCM and changing temporal references.
$(BUILD_DIR)/test_media/%.gbr: videos/%.mp4
	@mkdir -p $(@D)
	ffmpeg -y -v error -i "$<" -map 0:v -fps_mode passthrough -pix_fmt gbrp -f rawvideo "$@"

$(BUILD_DIR)/test_media/%.pcm: videos/%.mp4
	@mkdir -p $(@D)
	ffmpeg -y -v error -i "$<" -map 0:a -f s16le "$@"

MEDIA := $(BUILD_DIR)/test_media
FOURK := $(MEDIA)/sample-10s-2160p
STEREO := $(MEDIA)/sample-10s

bench: build $(FOURK).gbr $(FOURK).pcm
	./$(BUILD_DIR)/aaa encode-cbr $(FOURK).gbr $(MEDIA)/bench.aaa 3840 2160 30 3000 3 $(FOURK).pcm 44100 1
	./$(BUILD_DIR)/aaa decode $(MEDIA)/bench.aaa $(MEDIA)/bench.gbr 3 $(MEDIA)/bench.pcm
	test "$$(wc -c < $(FOURK).pcm)" -eq "$$(wc -c < $(MEDIA)/bench.pcm)"
	test "$$(wc -c < $(FOURK).gbr)" -eq "$$(wc -c < $(MEDIA)/bench.gbr)"

# Retain full PCM and hash every RGB byte without storing three RGB files.
test-net: build $(STEREO).gbr $(STEREO).pcm
	@set -euo pipefail; dir=$$(mktemp -d "$(MEDIA)/net.XXXXXX"); pids=; \
	cleanup() { for pid in $$pids; do kill "$$pid" 2>/dev/null || :; wait "$$pid" 2>/dev/null || :; done; \
	  rm -f "$$dir"/*.pipe; rmdir "$$dir"; }; \
	trap cleanup EXIT; trap 'exit 1' HUP INT TERM; \
	./$(BUILD_DIR)/aaa serve 19888 $(STEREO).gbr 1920 1080 30 12 3 $(STEREO).pcm 44100 2 2 >$(MEDIA)/net_srv.log 2>&1 & \
	srv=$$!; pids=$$srv; tries=0; \
	until grep -q 'listening on port' $(MEDIA)/net_srv.log; do \
	  tries=$$((tries+1)); \
	  if ! kill -0 $$srv 2>/dev/null || test $$tries -ge 200; then cat $(MEDIA)/net_srv.log; exit 1; fi; sleep 0.05; \
	done; \
	for i in 1 2 3; do \
	  if test "$$i" = 3; then sleep 0.25; fi; \
	  base=$(MEDIA)/net_c$$i; fifo=$$dir/$$i.pipe; count=$$dir/size$$i.pipe; \
	  mkfifo "$$fifo" "$$count"; \
	  wc -c <"$$count" >"$$base.size" & pids="$$! $$pids"; \
	  (tee "$$count" <"$$fifo" | shasum -a 256 >"$$base.sha256") & pids="$$! $$pids"; \
	  ./$(BUILD_DIR)/aaa client 127.0.0.1 19888 "$$fifo" $$i "$$base.pcm" 3>"$$fifo" >"$$base.log" 2>&1 & pids="$$! $$pids"; \
	done; \
	while test -n "$$pids"; do pid=$${pids%% *}; if test "$$pids" = "$$pid"; then pids=; else pids=$${pids#* }; fi; wait "$$pid"; done; \
	cat $(MEDIA)/net_srv.log $(MEDIA)/net_c{1,2,3}.log; \
	test "$$(wc -c <$(STEREO).pcm)" -eq "$$(wc -c <$(MEDIA)/net_c1.pcm)"; \
	for i in 1 2; do test "$$(wc -c <$(STEREO).gbr)" -eq "$$(cat $(MEDIA)/net_c$$i.size)"; done; \
	cmp $(MEDIA)/net_c1.pcm $(MEDIA)/net_c2.pcm; \
	cmp $(MEDIA)/net_c1.sha256 $(MEDIA)/net_c2.sha256; \
	test "$$(cat $(MEDIA)/net_c3.size)" -gt 0; test -s $(MEDIA)/net_c3.pcm

check-lang:
	@BAD=$$(find src tests -type f ! -name '*.mlir' ! -name '*.ll' 2>/dev/null); \
	if [ -n "$$BAD" ]; then \
		echo "ERROR: Forbidden non-MLIR/LLVM-IR source files found:"; \
		echo "$$BAD"; \
		exit 1; \
	fi


.PHONY: test-sampling
test-sampling: build
	@mkdir -p $(BUILD_DIR)/sampling
	$(OPT) $(OPT_FLAGS) tests/test_sampling.ll -o $(BUILD_DIR)/sampling/check.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/sampling/check.bc -o $(BUILD_DIR)/sampling/check.o
	$(LINKER) $(BUILD_DIR)/sampling/check.o -o $(BUILD_DIR)/sampling/check
	cd $(BUILD_DIR)/sampling && \
		$(abspath $(BUILD_DIR))/aaa decode $(abspath site/streams/sample_10000K.aaa) native.gbr 3 native.pcm && \
		$(abspath $(BUILD_DIR))/aaa decode $(abspath site/streams/sample_10000K.aaa) twice.gbr 3 twice.pcm --fps 60 && \
		./check native.gbr twice.gbr && cmp native.pcm twice.pcm && \
		$(abspath $(BUILD_DIR))/aaa decode $(abspath site/streams/sample_10000K.aaa) fractional.gbr 3 fractional.pcm --height 722 --width 1282 --fps 24000/1001 && \
		test "$$(wc -c < fractional.gbr)" -eq $$((243*1282*722*3)) && cmp native.pcm fractional.pcm
	@echo "PASS: Source instants, intermediate samples, duration, fractional cadence and PCM"

# Compare complete AA11 streams against a frozen decoder.
.PHONY: test-decoder-parity
test-decoder-parity: build $(FOURK).pcm $(STEREO).pcm $(MEDIA)/video.pcm
	@test -x "$(REFERENCE_DECODER)" && test -d "$(PARITY_STREAMS)" || \
		{ echo 'Set REFERENCE_DECODER and PARITY_STREAMS'; exit 1; }
	@set -eu; dir=$$(mktemp -d "$(BUILD_DIR)/parity.XXXXXXXX"); \
	trap 'rm -rf "$$dir"' EXIT; \
	for clip in Big_Buck_Bunny_1080_10s_5MB sample-10s video sample-10s-2160p; do \
		w=1920; h=1080; frames=300; audio=0; \
		case "$$clip" in \
			sample-10s) frames=303 ;; \
			sample-10s-2160p) w=3840; h=2160 ;; \
		esac; \
		if test "$$clip" != Big_Buck_Bunny_1080_10s_5MB; then audio=$$(wc -c < "$(MEDIA)/$$clip.pcm"); fi; \
		for rate in 100 250 3000 10000; do \
			stream="$(PARITY_STREAMS)/$${clip}_$$rate.aaa"; \
			test -s "$$stream"; \
			"$(REFERENCE_DECODER)" decode "$$stream" "$$dir/ref.gbr" 3 "$$dir/ref.pcm" & pid=$$!; \
			rc=0; "$(BUILD_DIR)/aaa" decode "$$stream" "$$dir/new.gbr" 3 "$$dir/new.pcm" || rc=$$?; \
			wait $$pid; test "$$rc" -eq 0; \
			test "$$(wc -c < "$$dir/new.gbr")" -eq $$((w*h*frames*3)); \
			test "$$(wc -c < "$$dir/new.pcm")" -eq "$$audio"; \
			cmp "$$dir/ref.gbr" "$$dir/new.gbr"; cmp "$$dir/ref.pcm" "$$dir/new.pcm"; \
			echo "PASS: $$clip $$rate kbps"; \
		done; \
	done

.PHONY: test-joint
test-joint: check-lang $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/llvm_bitstream.o
	$(OPT) $(OPT_FLAGS) tests/test_joint.ll -o $(BUILD_DIR)/test_joint.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/test_joint.bc -o $(BUILD_DIR)/test_joint.o
	$(LINKER) $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/llvm_bitstream.o $(BUILD_DIR)/test_joint.o $(LINK_FLAGS) -o $(BUILD_DIR)/test_joint
	./$(BUILD_DIR)/test_joint
	@echo "PASS: Joint embedding cross influence and exact entropy round trip"

# The CLI reads the trained checkpoint relative to its working directory.
GALLERY := $(abspath $(BUILD_DIR))/gallery
GALLERY_WEIGHTS ?= $(BUILD_DIR)/aaa10_weights.bin
GALLERY_VIDEO := $(FOURK) $(MEDIA)/video $(STEREO) $(MEDIA)/Big_Buck_Bunny_1080_10s_5MB
.PHONY: gallery gallery-install experiment native-evaluate native-test
native-test: build check-roadmap test-joint test-video test-audio test-multiarch test-gpu-targets

# Native experiments never compile the browser decoder or install streams.
EXPERIMENT_CLIPS ?= video sample-10s
EXPERIMENT_RATES ?= 100 250
EXPERIMENT_DIR ?= $(abspath $(BUILD_DIR))/experiment
experiment: build $(addprefix $(MEDIA)/,$(addsuffix .gbr,$(EXPERIMENT_CLIPS))) $(addprefix $(MEDIA)/,$(addsuffix .pcm,$(filter-out Big_Buck_Bunny_1080_10s_5MB,$(EXPERIMENT_CLIPS))))
	$(MAKE) native-evaluate GALLERY="$(EXPERIMENT_DIR)" CLIPS="$(EXPERIMENT_CLIPS)" RATES="$(EXPERIMENT_RATES)"

gallery: build wasm $(addsuffix .gbr,$(GALLERY_VIDEO)) $(FOURK).pcm $(MEDIA)/video.pcm $(STEREO).pcm
	$(MAKE) native-evaluate
	$(MAKE) gallery-install

CLIPS := sample-10s-2160p video sample-10s Big_Buck_Bunny_1080_10s_5MB
RATES := 100 250 500 1000 3000 10000
$(BUILD_DIR)/pcm_score: tests/pcm_score.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) $< -o $@.bc
	$(LLC) $(LLC_FLAGS) $@.bc -o $@.o
	$(LINKER) $@.o $(LINK_FLAGS) -o $@

VMAF_MODELS := version=vmaf_v0.6.1\\:name=vmaf|version=vmaf_v0.6.1neg\\:name=neg
native-evaluate: $(BUILD_DIR)/pcm_score $(BUILD_DIR)/aaa
	@set -euo pipefail; export LC_ALL=C; \
	root="$(abspath $(GALLERY))"; codec="$(abspath $(BUILD_DIR))/aaa"; \
	metric="$(abspath $(BUILD_DIR))/pcm_score"; \
	test -x "$$codec"; test "$$(wc -c <"$(GALLERY_WEIGHTS)")" -eq 16384; \
	mkdir -p "$$root/build"; \
	mkdir "$$root/.evaluating" || { echo "Evaluation locked in $$root" >&2; exit 1; }; \
	decoder=; counter=; tmp="$$root/.evaluating"; \
	cleanup() { for pid in $$decoder $$counter; do kill "$$pid" 2>/dev/null || :; wait "$$pid" 2>/dev/null || :; done; \
	  rm -f "$$tmp/out.pipe" "$$tmp/score.pipe" "$$tmp/out.size" "$$tmp/results.tsv"; rmdir "$$tmp"; }; \
	trap cleanup EXIT; trap 'exit 1' HUP INT TERM; \
	source_spec() { \
	  ref="$(abspath $(MEDIA))/$$clip"; w=1920; h=1080; frames=300; pcm=0; \
	  case $$clip in \
	    sample-10s-2160p) w=3840; h=2160; pcm=882000; hz=44100; channels=1;; \
	    video) pcm=1920000; hz=48000; channels=2;; \
	    sample-10s) frames=303; pcm=1802104; hz=44100; channels=2;; \
	    Big_Buck_Bunny_1080_10s_5MB) :;; \
	    *) echo "Unknown corpus source $$clip" >&2; exit 1;; \
	  esac; f=$$clip"_"$$rate; \
	}; \
	seen=' '; \
	for rate in $(RATES); do \
	  case "$$rate" in ''|0*|*[!0-9]*) echo "Invalid rate $$rate" >&2; exit 1;; esac; \
	  for clip in $(CLIPS); do \
	    source_spec; case "$$seen" in *" $$f "*) echo "Duplicate row $$f" >&2; exit 1;; esac; seen="$$seen$$f "; \
	    test "$$(wc -c <"$$ref.gbr")" -eq "$$((w*h*3*frames))" || { echo "Wrong RGB length for $$clip" >&2; exit 1; }; \
	    if test $$pcm -gt 0; then test "$$(wc -c <"$$ref.pcm")" -eq "$$pcm" || { echo "Wrong PCM length for $$clip" >&2; exit 1; }; fi; \
	  done; \
	done; \
	test "$$seen" != ' '; \
	cp "$(GALLERY_WEIGHTS)" "$$root/build/aaa10_weights.bin"; cd "$$root"; \
	hash=$$(shasum -a 256 build/aaa10_weights.bin | awk '{print $$1}'); \
	printf 'clip\ttarget_kbps\tkbps\tframes\tvmaf\tneg\trgb_psnr\tr_psnr\tg_psnr\tb_psnr\tssim\tencode_fps\tencode_cpu_pct\tdecode_fps\tdecode_cpu_pct\tapsnr\tch0_psnr\tch1_psnr\tweights_sha256\n' >"$$tmp/results.tsv"; \
	for rate in $(RATES); do \
	  for clip in $(CLIPS); do \
	    source_spec; set --; if test $$pcm -gt 0; then set -- "$$ref.pcm" $$hz $$channels; fi; \
	    echo "Encoding $$f"; \
	    "$$codec" encode-cbr "$$ref.gbr" "$$f.aaa" $$w $$h 30 $$rate 3 "$$@" >"$$f.log"; \
	    mkfifo "$$tmp/out.pipe" "$$tmp/score.pipe"; \
	    (tee "$$tmp/score.pipe" <"$$tmp/out.pipe" | wc -c >"$$tmp/out.size") & counter=$$!; \
	    "$$codec" decode "$$f.aaa" "$$tmp/out.pipe" 3 "$$f.pcm" 3>"$$tmp/out.pipe" >>"$$f.log" & decoder=$$!; \
	    fmt="-f rawvideo -pix_fmt gbrp -s $$w"x"$$h -r 30"; \
	    ffmpeg -nostats $$fmt -i pipe:0 $$fmt -i "$$ref.gbr" -filter_complex \
	      '[0:v]split=3[a][b][g];[1:v]split=3[c][d][h];[a]format=yuv444p[av];[c]format=yuv444p[cv];[av][cv]libvmaf=n_threads=4:model=$(VMAF_MODELS):log_fmt=json:log_path='$$f'.json;[b][d]psnr=stats_file='$$f'.psnr;[g][h]ssim=stats_file='$$f'.ssim' \
	      -f null - <"$$tmp/score.pipe" >"$$f.metrics" 2>&1 || { tail -20 "$$f.metrics" >&2; exit 1; }; \
	    wait $$decoder; decoder=; wait $$counter; counter=; cat "$$f.metrics" >>"$$f.log"; \
	    test "$$(cat "$$tmp/out.size")" -eq "$$((w*h*3*frames))"; \
	    audio=$$(printf 'NA\tNA\tNA'); \
	    if test $$pcm -gt 0; then audio=$$("$$metric" "$$ref.pcm" "$$f.pcm" $$pcm $$channels); fi; \
	    awk -v clip="$$clip" -v rate="$$rate" -v bytes="$$(wc -c <"$$f.aaa")" -v frames="$$frames" -v audio="$$audio" -v hash="$$hash" \
	      'BEGIN {OFS="\t"} /AAA12 encode:/ {ef=$$10; ec=$$14} /AAA12 decode:/ {df=$$7; dc=$$11} \
	       /PSNR r:/ {split($$0,x,"PSNR ");split(x[2],y," ");for(i=1;i<=4;i++){split(y[i],z,":");p[i]=z[2]}} \
	       /SSIM R:/ {split($$0,x,"All:");split(x[2],y," ");ss=y[1]} \
	       /"frameNum":/ {if ($$2+0!=n++) exit 1} /"pooled_metrics":/ {pool=1} \
	       pool && /"vmaf":/ {key="vmaf"} pool && /"neg":/ {key="neg"} \
	       pool && key!="" && /"mean":/ {sub(/,$$/,"",$$2);score[key]=$$2;key=""} \
	       END {sub(/load=/,"",ec);sub(/load=/,"",dc);sub(/%/,"",ec);sub(/%/,"",dc); \
	         if(n!=frames || ef+0<=0 || df+0<=0 || ec=="" || dc=="" || ss=="" || p[4]=="" || score["vmaf"]=="" || score["neg"]=="") exit 1; \
	         print clip,rate,sprintf("%.6f",bytes*0.24/frames),frames,score["vmaf"],score["neg"],p[4],p[1],p[2],p[3],ss,ef,ec,df,dc,audio,hash}' \
	      "$$f.log" "$$f.json" >>"$$tmp/results.tsv"; \
	    tail -1 "$$tmp/results.tsv"; rm "$$tmp/out.pipe" "$$tmp/score.pipe" "$$f.metrics"; \
	  done; \
	done; \
	mv "$$tmp/results.tsv" results.tsv

# Stage the complete matrix and measured scores before replacing published streams.
gallery-install:
	@set -eu; export LC_ALL=C; dir=$(GALLERY); mkdir -p $$dir/streams; \
	: >$$dir/scores; \
	for pair in 4k:sample-10s-2160p video:video sample:sample-10s bbb:Big_Buck_Bunny_1080_10s_5MB; do \
	  for tier in 100k 250k 500k 1000k 3000K 10000K; do \
	    f=$$dir/$${pair#*:}_$${tier%?}; name=streams/$${pair%:*}_$$tier.aaa; \
	    test "$$(head -c 4 $$f.aaa)" = AA11; cp $$f.aaa $$dir/$$name; \
	    awk -v name=$$name '/encode:/ {rate=$$7} /PSNR y:/ {split($$0,a,"average:"); p=a[2]} /VMAF score:/ {v=$$NF} \
	      END {if (!(rate+0>0 && p+0>0 && v~/^[0-9.]+$$/)) exit 1; \
	      printf "%s %.2f %.2f %.2f\n",name,rate,p,v}' $$f.log >>$$dir/scores; \
	  done; \
	done; \
	rev=$$(cat site/aaa_decoder.wasm $$dir/streams/*.aaa | shasum -a 256 | cut -c1-16); \
	awk -v rev=$$rev 'NR==FNR {scores[$$1]="kbps: "$$2", psnr: "$$3", vmaf: "$$4; next} \
	  /const ASSET_REV =/ {$$0="  const ASSET_REV = \""rev"\";"; version++} \
	  /file: "streams\// {split($$0,a,"\""); key=a[4]; if (!(key in scores)) exit 1; \
	    sub(/kbps: .*vmaf: [0-9.]+/,scores[key]); delete scores[key]; count++} \
	  {print} END {if (count!=24 || version!=1) exit 1}' $$dir/scores site/index.html >$$dir/index.html; \
	cp $$dir/streams/*.aaa site/streams/; cp $$dir/index.html site/index.html

.PHONY: check-roadmap test-measurements
check-roadmap:
	@awk 'NR==FNR {if ($$1=="Verified") for(i=2;i<=NF;i++)evidence[$$i]=1;next} /^\* \[[ x]\] A/ { id=sprintf("A%04d",++n); title=tolower(substr($$0,13)); \
	  if (substr($$0,7,5)!=id || length(title)==0 || seen[title]++) {print "Invalid roadmap entry",$$0; bad=1} \
	  if ($$2=="[x]") {done++;if(!(id in evidence)){print "Missing evidence",id;bad=1}} } END {if (bad || n!=1000) exit 1; print done+0, "verified of", n}' PROGRESS.md ROADMAP.md

# Use complete corpus buffers, including the odd final stereo sample count.
test-measurements: $(BUILD_DIR)/pcm_score $(STEREO).pcm $(FOURK).pcm
	@set -euo pipefail; export LC_ALL=C; score="$(BUILD_DIR)/pcm_score"; x="$(STEREO).pcm"; y="$(FOURK).pcm"; \
	test "$$("$$score" "$$x" "$$x" 1802104 2)" = "$$(printf 'inf\tinf\tinf')"; \
	test "$$("$$score" "$$y" "$$y" 882000 1)" = "$$(printf 'inf\tinf\tNA')"; \
	"$$score" "$$x" "$$x" 1802104 2 303 44100 | awk 'NF==10 && $$1==0 && $$2==0 && $$3==0 && $$4==0 && $$5==0 && $$6==197 && $$7==0 && $$8=="NA" && $$9>0.84 && $$9<0.85 && $$9==$$10 {ok++} END{exit ok!=1}'; \
	"$$score" "$$y" "$$y" 882000 1 300 44100 | awk 'NF==10 && $$1==0 && $$2==0 && $$3=="NA" && $$4==0 && $$5==0 && $$6==260 && $$7==0 && $$8=="NA" && $$9=="NA" && $$10=="NA" {ok++} END{exit ok!=1}'; \
	if "$$score" "$$x" "$$x" 1802104 2 303 0; then exit 1; fi; \
	if "$$score" "$$x" "$$x" 1802104 2 1 44100; then exit 1; fi; \
	if "$$score" "$$x" "$$x" 1802102 2; then exit 1; fi; \
	if "$$score" "$$x" "$$y" 1802104 2; then exit 1; fi; \
	if "$$score" "$$x" "$$x" 1802100 2; then exit 1; fi; \
	if "$$score" "$$x" "$$x" 1802104 3; then exit 1; fi; \
	echo "PASS: exact PCM, mono, stereo, invalid layouts and unequal lengths"

# Validate frame order, model populations and pooled scores, then summarize tails.
.PHONY: quality-audit
quality-audit:
	@set -euo pipefail; export LC_ALL=C; cd "$(GALLERY)"; \
	test -s results.tsv; test ! -d .evaluating; \
	tmp=$$(mktemp ./audit.XXXXXX); trap 'rm -f "$$tmp"' EXIT; \
	hash=$$(shasum -a 256 build/aaa10_weights.bin | awk '{print $$1}'); \
	printf 'clip\ttarget_kbps\tworst_decile\tzero_fraction\tlongest_below_10\tvmaf_gap\tssim_sd\tmodel_pct\trate_error_bp\n' >"$$tmp"; \
	{ read -r header; count=0; while read -r clip rate kbps frames standard neg rest; do \
	  f=$$clip"_"$$rate; bytes=$$(wc -c <"$$f.aaa"); \
	  test "$$(echo "$$rest" | awk '{print $$NF}')" = "$$hash"; \
	  awk -v n="$$frames" -v std="$$standard" -v neg="$$neg" -v size="$$bytes" -v rate="$$rate" -v kbps="$$kbps" -v clip="$$clip" \
	    'function diff(x,y) {return x>y?x-y:y-x} \
	     function num(x) {return x~/^-?[0-9]+([.][0-9]+)?([Ee][+-]?[0-9]+)?$$/} \
	     function fail() {print "Invalid metric", FILENAME, FNR >"/dev/stderr"; bad=1;exit 1} \
	     /"pooled_metrics":/ {pool=1} \
	     /"frameNum":/ {if(pool || $$2+0!=frames++ || v!=frames-1 || g!=frames-1) fail()} \
	     /"(vmaf|neg)":/ {key=$$1;if(!pool) {sub(/,$$/,"",$$2); if(!num($$2)) fail(); \
	       if(key=="\"vmaf\":"){if(++v!=frames)fail();x=$$2+0;sum+=x;if(x==0)zeros++;run=x<10?run+1:0;if(run>longest)longest=run; \
	         j=v;while(j>1 && sorted[j-1]>x){sorted[j]=sorted[j-1];j--}sorted[j]=x} \
	       else {if(++g!=frames)fail();nsum+=$$2} key=""}} \
	     pool && key!="" && /"mean":/ {sub(/,$$/,"",$$2);if(!num($$2) || seen[key]++)fail();means[key]=$$2;key=""} \
	     FILENAME~/[.]ssim$$/ {sn++;if($$1!=("n:" sn))fail(); split($$5,a,":");if(a[1]!="All" || !num(a[2]))fail(); \
	       d=a[2]-mean;mean+=d/sn;m2+=d*(a[2]-mean)} \
	     FILENAME~/[.]psnr$$/ {pn++;if($$1!=("n:" pn) || !/psnr_avg:/)fail()} \
	     END {if(bad)exit 1;if(n<1 || frames!=n || sn!=n || pn!=n || v!=n || g!=n || !seen["\"vmaf\":"] || !seen["\"neg\":"] || \
	       !num(std) || !num(neg) || diff(sum/n,std)>0.000002 || diff(nsum/n,neg)>0.000002 || \
	       diff(means["\"vmaf\":"],std)>0.000001 || diff(means["\"neg\":"],neg)>0.000001 || \
	       size<16416 || diff(kbps,size*0.24/n)>0.000001)fail(); \
	       k=int((n+9)/10);for(i=1;i<=k;i++)worst+=sorted[i]; \
	       printf "%s\t%d\t%.6f\t%.6f\t%d\t%.6f\t%.6f\t%.6f\t%.3f\n",clip,rate,worst/k,zeros/n,longest,std-neg,sqrt(m2/n),1638400/size,10000*(kbps/rate-1)}' \
	    "$$f.json" "$$f.ssim" "$$f.psnr" >>"$$tmp"; count=$$((count+1)); \
	done; test $$count -gt 0; } < results.tsv; \
	mv "$$tmp" diagnostics.tsv

# An auxiliary checkout may supply this work tree's active Git metadata.
clean:
	@if test -d "$(BUILD_DIR)/resume-git"; then \
	  find "$(BUILD_DIR)" -mindepth 1 -maxdepth 1 ! -name resume-git -exec rm -rf {} +; \
	else rm -rf -- "$(BUILD_DIR)"; fi

.PHONY: test-evaluation
test-evaluation: build $(BUILD_DIR)/pcm_score $(MEDIA)/video.gbr $(MEDIA)/video.pcm
	@set -euo pipefail; root=$$PWD; dir=$$(mktemp -d "$$root/$(BUILD_DIR)/checks.XXXXXX"); \
	trap 'rm -rf "$$dir"' EXIT; cp Makefile "$$dir"; cd "$$dir"; \
	ln -s "$$root/src" src; ln -s "$$root/tests" tests; \
	mkdir -p build/resume-git build/discard media; touch build/resume-git/keep; \
	$(MAKE) clean; test ! -e build/discard; test -f build/resume-git/keep; \
	reject() { if "$$@" >reject.log 2>&1; then echo "Unexpected success: $$*" >&2; exit 1; fi; }; \
	reject $(MAKE) build/mlir_nash_adapt.ll MLIR_OPT=false MLIR_TRANSLATE=true; \
	reject $(MAKE) build LINKER=false; test ! -e build/aaa; ! grep -q 'Built build/aaa' reject.log; \
	$(MAKE) build build/pcm_score >compile.log 2>&1; \
	ln -s "$$root/$(MEDIA)/video.gbr" media/video.gbr; \
	ln -s "$$root/$(MEDIA)/video.pcm" media/video.pcm; \
	run() { $(MAKE) native-evaluate MEDIA=media CLIPS=video RATES=250 GALLERY="$$dir/out" GALLERY_WEIGHTS="$(abspath $(GALLERY_WEIGHTS))" "$$@"; }; \
	mkdir -p out/.evaluating; reject run; grep -q 'Evaluation locked' reject.log; rmdir out/.evaluating; \
	reject run GALLERY_WEIGHTS=Makefile; reject run CLIPS=unknown; grep -q 'Unknown corpus' reject.log; \
	reject run RATES=0; grep -q 'Invalid rate' reject.log; \
	reject run RATES="250 250"; grep -q 'Duplicate row' reject.log; \
	touch media/sample-10s.gbr; reject run CLIPS=sample-10s; grep -q 'Wrong RGB' reject.log; \
	mv media/video.pcm media/ok.pcm; touch media/video.pcm; reject run; grep -q 'Wrong PCM' reject.log; \
	mv media/ok.pcm media/video.pcm; test ! -e out/build/aaa10_weights.bin; \
	echo previous >out/results.tsv; reject run VMAF_MODELS=version=invalid; \
	test -s out/video_250.metrics; test ! -e out/.evaluating; grep -q previous out/results.tsv; \
	echo "PASS: build, preflight, lock, cleanup and failed publication checks"

# Compare the complete rows by key. Reject missing points, different training
# weights, changes in duration and incompatible audio presence before reporting.
BASELINE ?=
MIN_VMAF_DELTA ?=
MIN_NEG_DELTA ?=
MIN_AUDIO_DELTA ?=
.PHONY: compare-quality quality-curve
compare-quality:
	@set -euo pipefail; export LC_ALL=C; test -n "$(BASELINE)"; \
	cd "$(GALLERY)"; test ! -d .evaluating; test ! -d "$(abspath $(BASELINE))/.evaluating"; \
	tmp=$$(mktemp ./delta.XXXXXX); trap 'rm -f "$$tmp"' EXIT; \
	awk -F '\t' -v V="$(MIN_VMAF_DELTA)" -v N="$(MIN_NEG_DELTA)" -v A="$(MIN_AUDIO_DELTA)" \
	  'function fail(msg) {print msg, key >"/dev/stderr";bad=1;exit 1} \
	   BEGIN {OFS=FS;print "clip","target_kbps","delta_kbps","delta_vmaf","delta_neg","delta_rgb_psnr","delta_ssim","delta_apsnr"} \
	   FNR==1 {if(NR==1)header=$$0; if(header!=$$0 || $$1!="clip" || NF!=19) fail("Schema mismatch");next} \
	   {key=$$1 SUBSEP $$2; if(NF!=19)fail("Bad row")} \
	   NR==FNR {if(key in ref)fail("Duplicate baseline");ref[key]=$$0;next} \
	   {if(!(key in ref))fail("Unmatched candidate");split(ref[key],x,FS);delete ref[key]; \
	    if($$4!=x[4] || $$19!=x[19] || ($$16=="NA")!=(x[16]=="NA"))fail("Incompatible comparison"); \
	    v=$$5-x[5];n=$$6-x[6];a=$$16=="NA"?"NA":$$16-x[16]; \
	    if((V!="" && v<V+0) || (N!="" && n<N+0) || (A!="" && a!="NA" && a<A+0)) { \
	      print "Quality gate failed",$$1,$$2,v,n,a >"/dev/stderr";rejected=1} \
	    print $$1,$$2,$$3-x[3],v,n,$$7-x[7],$$11-x[11],a;rows++} \
	   END {if(bad)exit 1;for(key in ref)fail("Missing candidate");if(!rows || rejected) exit 1}' \
	  "$(abspath $(BASELINE))/results.tsv" results.tsv >"$$tmp"; \
	mv "$$tmp" deltas.tsv

quality-curve:
	@set -euo pipefail; export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	tmp=$$(mktemp ./curve.XXXXXX); trap 'rm -f "$$tmp"' EXIT; \
	awk -F '\t' 'BEGIN{OFS=FS; print "clip","target_kbps","kbps","vmaf","neg","rgb_psnr","apsnr","vmaf_dominated_by_kbps","neg_dominated_by_kbps"} \
	  function row(c,t,  k){k=c SUBSEP t;count[k]++;r[k]+=$$3;v[k]+=$$5;g[k]+=$$6;p[k]+=$$7;if($$16!="NA"){a[k]+=$$16;ac[k]++}} \
	  NR==1{if(NF!=19 || $$1!="clip")exit 1;next} \
	  {if(NF!=19 || seen[$$1,$$2]++)exit 1;clips[$$1]=1;rates[$$2]=1;row($$1,$$2);row("Mean",$$2)} \
	  END {if(NR<2)exit 1;for(c in clips)for(t in rates)if(!seen[c,t])exit 1; \
	    for(k in count){r[k]/=count[k];v[k]/=count[k];p[k]/=count[k];g[k]/=count[k]} \
	    clips["Mean"]=1;for(c in clips)for(t in rates){k=c SUBSEP t;best="";bestn=""; \
	      for(u in rates){j=c SUBSEP u;if(r[j]>=r[k])continue; \
	        if(v[j]>=v[k] && (best=="" || v[j]>v[c,best]))best=u; \
	        if(g[j]>=g[k] && (bestn=="" || g[j]>g[c,bestn]))bestn=u} \
	      print c,t,r[k],v[k],g[k],p[k],(ac[k]?a[k]/ac[k]:"NA"),(best==""?"NA":best),(bestn==""?"NA":bestn)}}' results.tsv >"$$tmp"; \
	{ head -1 "$$tmp"; tail -n +2 "$$tmp" | sort -k1,1 -k2,2n; } >"$$tmp.sorted"; \
	mv "$$tmp.sorted" curve.tsv

# The corpus uses 30 fps. Detail mode follows the codec's sample boundaries.
.PHONY: audio-audit
audio-audit: $(BUILD_DIR)/pcm_score
	@set -euo pipefail; export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	tmp=$$(mktemp ./audio.XXXXXX); trap 'rm -f "$$tmp"' EXIT; \
	printf 'clip\ttarget_kbps\tmax_error\tbias\tsilence_rms\tenergy_db\tfull_scale\tboundary_jump\tpeak_delay_samples\tresidual_corr\tref_lr\tout_lr\n' >"$$tmp"; \
	{ read -r header; while read -r clip rate kbps frames rest; do \
	  case $$clip in video) hz=48000; ch=2;; sample-10s) hz=44100; ch=2;; sample-10s-2160p) hz=44100; ch=1;; Big_Buck_Bunny_1080_10s_5MB) continue;; *) exit 1;; esac; \
	  ref="$(abspath $(MEDIA))/$$clip.pcm"; printf '%s\t%s' "$$clip" "$$rate" >>"$$tmp"; \
	  "$(abspath $(BUILD_DIR))/pcm_score" "$$ref" "$$clip"_"$$rate.pcm" "$$(wc -c <"$$ref")" "$$ch" "$$frames" "$$hz" >>"$$tmp"; \
	done; } <results.tsv; \
	mv "$$tmp" audio.tsv
