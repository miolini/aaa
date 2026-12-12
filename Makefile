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

all: build

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

$(BUILD_DIR)/mlir_%.ll: src/mlir/%.mlir
	@mkdir -p $(BUILD_DIR)
	$(MLIR_OPT) $< $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $@

$(BUILD_DIR)/mlir_%.o: $(BUILD_DIR)/mlir_%.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) -mtriple=$(TARGET_TRIPLE) $(SYNTH_OPT) $< -o $(BUILD_DIR)/mlir_$*.opt.bc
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
	$(MLIR_OPT) src/mlir/gpu_kernels.mlir --convert-scf-to-cf --convert-math-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --finalize-memref-to-llvm --convert-func-to-llvm="use-bare-ptr-memref-call-conv=1" --reconcile-unrealized-casts | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $(BUILD_DIR)/gpu/gpu_kernels.ll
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

test-net: build $(STEREO).gbr $(STEREO).pcm
	@: > $(MEDIA)/net_srv.log
	./$(BUILD_DIR)/aaa serve 19888 $(STEREO).gbr 1920 1080 30 12 3 $(STEREO).pcm 44100 2 2 > $(BUILD_DIR)/test_media/net_srv.log 2>&1 & \
	SRV=$$!; tries=0; \
	until grep -q 'listening on port' $(MEDIA)/net_srv.log; do \
		tries=$$((tries+1)); \
		if ! kill -0 $$SRV 2>/dev/null || test $$tries -ge 200; then \
			cat $(MEDIA)/net_srv.log; kill $$SRV 2>/dev/null || true; exit 1; \
		fi; sleep 0.05; \
	done; \
	./$(BUILD_DIR)/aaa client 127.0.0.1 19888 $(BUILD_DIR)/test_media/net_c1.gbr 1 $(BUILD_DIR)/test_media/net_c1.pcm > $(BUILD_DIR)/test_media/net_c1.log 2>&1 & C1=$$!; \
	./$(BUILD_DIR)/aaa client 127.0.0.1 19888 $(BUILD_DIR)/test_media/net_c2.gbr 2 $(BUILD_DIR)/test_media/net_c2.pcm > $(BUILD_DIR)/test_media/net_c2.log 2>&1 & C2=$$!; \
	sleep 0.25; \
	./$(BUILD_DIR)/aaa client 127.0.0.1 19888 $(BUILD_DIR)/test_media/net_c3.gbr 3 $(BUILD_DIR)/test_media/net_c3.pcm > $(BUILD_DIR)/test_media/net_c3.log 2>&1 & C3=$$!; \
	rc=0; for pid in $$SRV $$C1 $$C2 $$C3; do wait $$pid || rc=1; done; \
	cat $(MEDIA)/net_srv.log $(MEDIA)/net_c1.log $(MEDIA)/net_c2.log $(MEDIA)/net_c3.log; exit $$rc
	test "$$(wc -c < $(STEREO).pcm)" -eq "$$(wc -c < $(MEDIA)/net_c1.pcm)"
	test "$$(wc -c < $(STEREO).gbr)" -eq "$$(wc -c < $(MEDIA)/net_c1.gbr)"
	cmp $(MEDIA)/net_c1.pcm $(MEDIA)/net_c2.pcm
	cmp $(MEDIA)/net_c1.gbr $(MEDIA)/net_c2.gbr
	test -s $(MEDIA)/net_c3.pcm

check-lang:
	@BAD=$$(find src tests -type f ! -name '*.mlir' ! -name '*.ll' 2>/dev/null); \
	if [ -n "$$BAD" ]; then \
		echo "ERROR: Forbidden non-MLIR/LLVM-IR source files found:"; \
		echo "$$BAD"; \
		exit 1; \
	fi

clean:
	rm -rf $(BUILD_DIR)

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
native-test: build test-joint test-video test-audio test-multiarch test-gpu-targets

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
native-evaluate:
	@set -eu; mkdir -p $(GALLERY)/build; test -s "$(GALLERY_WEIGHTS)"; \
	cp "$(GALLERY_WEIGHTS)" $(GALLERY)/build/aaa10_weights.bin; \
	cd $(GALLERY); codec=$(abspath $(BUILD_DIR))/aaa; \
	for rate in $(RATES); do \
	  for clip in $(CLIPS); do \
	  ref=$(abspath $(MEDIA))/$$clip; w=1920; h=1080; set --; \
	  case $$clip in \
	    sample-10s-2160p) w=3840; h=2160; set -- $$ref.pcm 44100 1;; \
	    video) set -- $$ref.pcm 48000 2;; \
	    sample-10s) set -- $$ref.pcm 44100 2;; \
	  esac; \
	    f=$$clip"_"$$rate; echo "Encoding $$f"; \
	    $$codec encode-cbr $$ref.gbr $$f.aaa $$w $$h 30 $$rate 3 "$$@" >$$f.log; \
	    rm -f out.pipe score.pipe; mkfifo out.pipe score.pipe; \
	    (tee score.pipe <out.pipe | wc -c >out.size) & counter=$$!; \
	    $$codec decode $$f.aaa out.pipe 3 $$f.pcm >>$$f.log & decoder=$$!; \
	    fmt="-f rawvideo -pix_fmt gbrp -s $${w}x$$h -r 30"; \
	    ffmpeg -nostats $$fmt -i score.pipe $$fmt -i $$ref.gbr -filter_complex \
	      '[0:v]split[a][b];[1:v]split[c][d];[a]format=yuv444p[av];[c]format=yuv444p[cv];[av][cv]libvmaf=n_threads=4;[b][d]psnr' -f null - >$$f.metrics 2>&1; \
	    wait $$decoder; wait $$counter; cat $$f.metrics >>$$f.log; \
	    test "$$(cat out.size)" -eq "$$(wc -c <$$ref.gbr)"; \
	    if test "$$#" -gt 0; then test "$$(wc -c <$$f.pcm)" -eq "$$(wc -c <$$ref.pcm)"; fi; \
	    grep -E 'encode:|VMAF score:|PSNR r:' $$f.log; \
	    rm out.pipe score.pipe out.size $$f.metrics; \
	  done; \
	done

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
