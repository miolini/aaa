# Adaptive Audio-visual Autoencoder (AAA) — Pure MLIR + LLVM IR Build System
# Architecture-agnostic: builds for any CPU (arm64/aarch64, x86_64, riscv64)
# and lowers MLIR GPU kernels to NVPTX / AMDGPU / SPIR-V targets.

LLVM_PREFIX ?= $(shell brew --prefix llvm 2>/dev/null || { p=$$(command -v mlir-opt) && dirname "$$(dirname "$$p")" || echo /usr/local; })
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
	@t=$$(mktemp -d "$@.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	report() { printf 'module=%s\nstage=%s\n' "$<" "$$1" >"$$t/report"; \
	  cat "$$t/log" >>"$$t/report"; mv "$$t/report" "$@.failure"; cat "$@.failure" >&2; exit 1; }; \
	$(MLIR_OPT) "$<" $(MLIR_PASSES) -o "$$t/lowered.mlir" 2>"$$t/log" || report mlir-opt; \
	$(MLIR_TRANSLATE) --mlir-to-llvmir "$$t/lowered.mlir" -o "$$t/module.ll" 2>>"$$t/log" || report mlir-translate; \
	$(OPT) -passes=verify -disable-output "$$t/module.ll" 2>>"$$t/log" || report verify; \
	test -s "$$t/module.ll" || report empty; cat "$$t/log" >&2; \
	mv "$$t/module.ll" "$@"; rm -f "$@.failure"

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
NATIVE_RGB := -map 0:v -fps_mode passthrough -pix_fmt gbrp -f rawvideo
$(BUILD_DIR)/test_media/%.gbr: videos/%.mp4
	@mkdir -p $(@D)
	ffmpeg -y -v error -i "$<" $(NATIVE_RGB) "$@"

$(BUILD_DIR)/test_media/%.pcm: videos/%.mp4
	@mkdir -p $(@D)
	ffmpeg -y -v error -i "$<" -map 0:a -f s16le "$@"

MEDIA := $(BUILD_DIR)/test_media
FOURK := $(MEDIA)/sample-10s-2160p
STEREO := $(MEDIA)/sample-10s

bench: build $(FOURK).gbr $(FOURK).pcm
	./$(BUILD_DIR)/aaa encode-cbr $(FOURK).gbr $(MEDIA)/bench.aaa 3840 2160 30 3000 3 $(FOURK).pcm 44100 1
	@$(MAKE) --no-print-directory bench-count BENCH_CAPTURE="$(MEDIA)/bench.aaa"

# Retain full PCM and hash every RGB byte without storing three RGB files.
test-net: build $(BUILD_DIR)/test_listener $(STEREO).gbr $(STEREO).pcm
	@set -euo pipefail; dir=$$(mktemp -d "$(BUILD_DIR)/net.XXXXXX"); pids=; \
	cleanup() { for pid in $$pids; do kill "$$pid" 2>/dev/null || :; wait "$$pid" 2>/dev/null || :; done; \
	  rm -rf "$$dir"; }; \
	trap cleanup EXIT; trap 'exit 1' HUP INT TERM; \
	"$(BUILD_DIR)/test_listener" serve 0 $(STEREO).gbr 1920 1080 30 12 3 $(STEREO).pcm 44100 2 2 >$$dir/net_srv.log 2>&1 & \
	srv=$$!; pids=$$srv; tries=0; \
	until grep -q 'listening on port' $$dir/net_srv.log; do \
	  tries=$$((tries+1)); \
	  if ! kill -0 $$srv 2>/dev/null || test $$tries -ge 200; then cat $$dir/net_srv.log; exit 1; fi; sleep 0.05; \
	done; \
	port=$$(awk '/listening on port/{print $$6;exit}' "$$dir/net_srv.log"); test "$$port" -gt 0; \
	for i in 1 2 3; do \
	  if test "$$i" = 3; then sleep 0.25; fi; \
	  base=$$dir/net_c$$i; fifo=$$dir/$$i.pipe; count=$$dir/size$$i.pipe; \
	  mkfifo "$$fifo" "$$count"; \
	  wc -c <"$$count" >"$$base.size" & pids="$$! $$pids"; \
	  (tee "$$count" <"$$fifo" | shasum -a 256 >"$$base.sha256") & pids="$$! $$pids"; \
	  ./$(BUILD_DIR)/aaa client 127.0.0.1 "$$port" "$$fifo" $$i "$$base.pcm" 3>"$$fifo" >"$$base.log" 2>&1 & pids="$$! $$pids"; \
	done; \
	while test -n "$$pids"; do pid=$${pids%% *}; if test "$$pids" = "$$pid"; then pids=; else pids=$${pids#* }; fi; wait "$$pid"; done; \
	cat $$dir/net_srv.log $$dir/net_c{1,2,3}.log; \
	test "$$(wc -c <$(STEREO).pcm)" -eq "$$(wc -c <$$dir/net_c1.pcm)"; \
	for i in 1 2; do test "$$(wc -c <$(STEREO).gbr)" -eq "$$(cat $$dir/net_c$$i.size)"; done; \
	cmp $$dir/net_c1.pcm $$dir/net_c2.pcm; \
	cmp $$dir/net_c1.sha256 $$dir/net_c2.sha256; \
	test "$$(cat $$dir/net_c3.size)" -gt 0; test -s $$dir/net_c3.pcm

$(BUILD_DIR)/test_listener: src/llvm/net.ll tests/test_listener.ll $(LLVM_OBJS) $(MLIR_OBJS) Makefile
	@set -euo pipefail; \
	{ awk '/call void @aaa_plat_fill_sockaddr_in[(]ptr %sa, i32 %p32, i32 0[)]/ { \
	    print "  %loop = call i32 @inet_addr(ptr @loopback)"; sub(/i32 %p32, i32 0/,"i32 0, i32 %loop");a++} \
	    /@printf[(]ptr @.fmt_srv_start,/{print "  %chosen = call i64 @test_port(i32 %lfd)";sub(/i64 %port,/,"i64 %chosen,");b++} \
	    {print} END{if(a!=1||b!=1)exit 1}' "$<"; cat tests/test_listener.ll; } >"$@.ll"; \
	$(OPT) $(OPT_FLAGS) "$@.ll" | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(filter-out $(BUILD_DIR)/llvm_net.o,$(LLVM_OBJS)) $(MLIR_OBJS) $(LINK_FLAGS) -o "$@"

check-lang:
	@BAD=$$(find src tests -type f ! -name '*.mlir' ! -name '*.ll' 2>/dev/null); \
	if [ -n "$$BAD" ]; then \
		echo "ERROR: Forbidden non-MLIR/LLVM-IR source files found:"; \
		echo "$$BAD"; \
		exit 1; \
	fi



# Compare complete AA11 streams against a frozen decoder.
.PHONY: test-decoder-parity
test-decoder-parity: build $(FOURK).pcm $(STEREO).pcm $(MEDIA)/video.pcm
	@test -x "$(REFERENCE_DECODER)" && test -d "$(PARITY_STREAMS)" || \
		{ echo 'Set REFERENCE_DECODER and PARITY_STREAMS'; exit 1; }
	@set -eu; dir=$$(mktemp -d "$(BUILD_DIR)/parity.XXXXXXXX"); \
	ref=; new=; count=; trap 'for p in $$ref $$new $$count; do kill "$$p" 2>/dev/null || :; done; rm -rf "$$dir"' EXIT; \
	mkfifo "$$dir/ref.gbr" "$$dir/new.gbr" "$$dir/check"; \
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
			(tee "$$dir/check" <"$$dir/new.gbr" | wc -c >"$$dir/size") & count=$$!; \
			"$(REFERENCE_DECODER)" decode "$$stream" "$$dir/ref.gbr" 3 "$$dir/ref.pcm" 3>"$$dir/ref.gbr" & ref=$$!; \
			"$(BUILD_DIR)/aaa" decode "$$stream" "$$dir/new.gbr" 3 "$$dir/new.pcm" 3>"$$dir/new.gbr" & new=$$!; \
			cmp "$$dir/ref.gbr" "$$dir/check"; wait "$$ref"; ref=; wait "$$new"; new=; wait "$$count"; count=; \
			test "$$(cat "$$dir/size")" -eq $$((w*h*frames*3)); \
			test "$$(wc -c < "$$dir/new.pcm")" -eq "$$audio"; \
			cmp "$$dir/ref.pcm" "$$dir/new.pcm"; \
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

override EXPECTED_MODELS := version=vmaf_v0.6.1\\:name=vmaf|version=vmaf_v0.6.1neg\\:name=neg
VMAF_MODELS := $(EXPECTED_MODELS)
# Check both raw inputs and the actual VMAF / PSNR / SSIM output geometry.
define metric_geometry
awk -v clip="$$clip" -v frames="$$frames" 'function bad(){print "Invalid metric geometry",FILENAME,FNR >"/dev/stderr"; failed=1;exit 1} \
 BEGIN{dim=clip=="sample-10s-2160p"?"3840x2160":"1920x1080"; n=clip=="sample-10s"?303:300; \
   if(clip!~/^(sample-10s-2160p|video|sample-10s|Big_Buck_Bunny_1080_10s_5MB)$$/ || frames!=n)bad()} \
 /^AAA12 (encode|decode):/ {if(seen[$$2]++ || $$3!=n || $$5!="(" dim ")")bad()} \
 /^Input #/ {if(out || $$2!="#" input+0 ",")bad(); input++; next} \
 /^Output #/ {out++;next} \
 /^[[:space:]]*Stream #[0-9]+:[0-9]+: Video:/ { \
   if(!out){if($$2!="#" (input-1) ":0:" || !/Video: rawvideo / || !/, gbrp[(,]/)bad(); if(stream[input]++)bad();raw++} \
   else{if($$2!="#0:" outputs+0 ":" || (outputs==0 ? !/, yuv444p[(,]/ : !/, gbrp[(,]/))bad();outputs++} \
   if(!index($$0,", " dim "," ) && !index($$0,", " dim " ["))bad()} \
 END{if(failed)exit 1;if(input!=2 || raw!=2 || out!=1 || outputs!=3 || !seen["encode:"] || !seen["decode:"])bad()}' "$$f.log"
endef

# Verify the aliases against the exact model arguments, plus independent
# feature evidence of enhanced gain limiting in every scored frame.
define verify_vmaf
test "$$(grep -Fxc 'AAA metric models: $(EXPECTED_MODELS)' "$$f.log")" = 1 && test "$$(grep -c '^AAA metric models:' "$$f.log")" = 1 || { echo "Unexpected VMAF models in $$f" >&2; exit 1; }; \
awk -v n="$$frames" 'function verify(){if(i && (a!=1 || b!=1 || c!=1 || d!=1 || e!=1 || g!=1))exit 1} \
 /"pooled_metrics":/{verify();pool=1;next} pool{next} \
 /"frameNum":/{verify();i++;a=b=c=d=e=g=0} \
 /"integer_adm2":/{a++} /"integer_adm2_egl_1":/{b++} \
 /"integer_vif_scale0":/{c++} /"integer_vif_scale0_egl_1":/{d++} \
 /"vmaf":/{e++} /"neg":/{g++} END{if(!pool || i!=n)exit 1}' "$$f.json" || { echo "Invalid VMAF features in $$f" >&2; exit 1; }
endef

define executable_identity
identify() { shasum -a 256 <"$$codec" | cut -d' ' -f1; }; \
check_identity() { local current; current=$$(identify) || exit 1; \
  if test "$$current" != "$$expected_codec"; then \
    echo "Mixed codec executables at $$f: $$expected_codec $$current" | tee -a "$$f.log" >&2; exit 1; \
  fi; }
endef

define log_encode
record_encode() { printf 'AAA encode cwd: %q\nAAA encode argv:' "$$PWD"; printf ' %q' "$$@"; printf '\n'; "$$@"; }
endef

INPUT_MAKE = $(MAKE)
RESUME ?= 0
# Opt in only. A row seal is published last. Recompute a fixed list of
# file digests instead of interpreting file names from saved metadata.
define resume_rows
resume="$(RESUME)"; case "$$resume" in 0|1) :;; *) echo 'RESUME must be 0 or 1' >&2; exit 1;; esac; \
if test "$$resume" = 1; then \
  mkdir -p .rows; \
  ff=$$(command -v ffmpeg); \
  context=$$({ printf '%s\0' "$$source_id" "$$flags" "$$expected_codec" "$$root" "$(VMAF_MODELS)" "$(abspath $(MEDIA))" "$(EVALUATION_ROLE)"; \
    shasum -a 256 "$$metric" "$$ff" build/aaa10_weights.bin; \
    ffmpeg -version; cat "$$tmp/inputs.tsv"; } | shasum -a 256 | cut -d' ' -f1); \
fi; \
row_seal() { \
  printf '%s %s\n' "$$context" "$$f"; \
  shasum -a 256 ".rows/$$f.tsv" "$$f".{aaa,pcm,json,log,psnr,ssim}; \
}; \
reuse_row() { \
  test -s ".rows/$$f.seal" && test -s ".rows/$$f.tsv" && \
  row_seal 2>/dev/null | cmp -s - ".rows/$$f.seal" && \
  awk -F '\t' -v c="$$clip" -v r="$$rate" -v n="$$frames" -v h="$$hash" \
    'NF!=19 || $$1!=c || $$2!=r || $$4!=n || $$19!=h {exit 1} END{if(NR!=1)exit 1}' ".rows/$$f.tsv"; \
}
endef

PROFILE_RSS ?= 0
EVAL_PROGRAM = $(BUILD_DIR)/$(if $(filter 1,$(PROFILE_RSS)),aaa_rss,aaa)
native-evaluate: check-checkpoint $(BUILD_DIR)/pcm_score $(EVAL_PROGRAM) $(BUILD_DIR)/closed
	@set -euo pipefail; export LC_ALL=C; \
	root="$(abspath $(GALLERY))"; codec="$(abspath $(EVAL_PROGRAM))"; \
	metric="$(abspath $(BUILD_DIR))/pcm_score"; \
	flags=$$(cat "$(BUILD_DIR)/native.flags"); \
	test -x "$$codec"; test "$$(wc -c <"$(GALLERY_WEIGHTS)")" -eq 16384; \
	mkdir -p "$$root/build"; \
	test ! -e "$$root/baseline.sha256" || { echo "Refusing to overwrite pinned baseline" >&2;exit 1; }; \
	mkdir "$$root/.evaluating" || { echo "Evaluation locked in $$root" >&2; exit 1; }; \
	decoder=; counter=; tmp="$$root/.evaluating"; \
	cleanup() { for pid in $$decoder $$counter; do kill "$$pid" 2>/dev/null || :; wait "$$pid" 2>/dev/null || :; done; \
	  rm -f "$$tmp/out.pipe" "$$tmp/score.pipe" "$$tmp/out.size" "$$tmp/results.tsv" "$$tmp/inputs.tsv"; rmdir "$$tmp"; }; \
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
	cp "$(GALLERY_WEIGHTS)" "$$root/build/aaa10_weights.bin"; \
	$(INPUT_MAKE) input-revisions GALLERY="$$tmp" GALLERY_WEIGHTS="$$root/build/aaa10_weights.bin"; \
	if test -n "$(SPLIT_MANIFEST)$(EVALUATION_ROLE)"; then $(MAKE) check-split SPLIT_INPUTS="$$tmp/inputs.tsv"; fi; \
	source_id=$$($(MAKE) --no-print-directory -s native-revision); \
	cd "$$root"; \
	$(log_encode); \
	$(executable_identity); expected_codec=$$(identify); \
	hash=$$(shasum -a 256 build/aaa10_weights.bin | awk '{print $$1}'); \
	$(resume_rows); \
	printf 'clip\ttarget_kbps\tkbps\tframes\tvmaf\tneg\trgb_psnr\tr_psnr\tg_psnr\tb_psnr\tssim\tencode_fps\tencode_cpu_pct\tdecode_fps\tdecode_cpu_pct\tapsnr\tch0_psnr\tch1_psnr\tweights_sha256\n' >"$$tmp/results.tsv"; \
	for rate in $(RATES); do \
	  for clip in $(CLIPS); do \
	    source_spec; set --; if test $$pcm -gt 0; then set -- "$$ref.pcm" $$hz $$channels; fi; \
	    if test "$$resume" = 1; then \
	      check_identity; \
	      if reuse_row && "$(abspath $(BUILD_DIR))/closed" "$$f.aaa" "$$frames" >/dev/null; then cat ".rows/$$f.tsv" >>"$$tmp/results.tsv"; echo "Reused $$f"; continue; fi; \
	      rm -f ".rows/$$f.seal"; \
	    fi; \
	    echo "Encoding $$f"; \
	    check_identity; \
	    record_encode "$$codec" encode-cbr "$$ref.gbr" "$$f.aaa" $$w $$h 30 $$rate 3 "$$@" >"$$f.log"; \
	    "$(abspath $(BUILD_DIR))/closed" "$$f.aaa" "$$frames" >/dev/null; \
	    printf 'AAA codec sha256: %s\n' "$$expected_codec" >>"$$f.log"; check_identity; \
	    printf 'AAA native flags sha256: %s\n' "$$flags" >>"$$f.log"; \
	    printf '%s\n' "$$source_id" >>"$$f.log"; \
	    mkfifo "$$tmp/out.pipe" "$$tmp/score.pipe"; \
	    (tee "$$tmp/score.pipe" <"$$tmp/out.pipe" | wc -c >"$$tmp/out.size") & counter=$$!; \
	    "$$codec" decode "$$f.aaa" "$$tmp/out.pipe" 3 "$$f.pcm" 3>"$$tmp/out.pipe" >>"$$f.log" & decoder=$$!; \
	    fmt="-f rawvideo -pix_fmt gbrp -s $$w"x"$$h -r 30"; \
	    ffmpeg -nostats $$fmt -i pipe:0 $$fmt -i "$$ref.gbr" -filter_complex \
	      '[0:v]split=3[a][b][g];[1:v]split=3[c][d][h];[a]format=yuv444p[av];[c]format=yuv444p[cv];[av][cv]libvmaf=n_threads=4:model=$(VMAF_MODELS):log_fmt=json:log_path='$$f'.json;[b][d]psnr=stats_file='$$f'.psnr;[g][h]ssim=stats_file='$$f'.ssim' \
	      -f null - <"$$tmp/score.pipe" >"$$f.metrics" 2>&1 || { tail -20 "$$f.metrics" >&2; exit 1; }; \
	    wait $$decoder; decoder=; wait $$counter; counter=; cat "$$f.metrics" >>"$$f.log"; \
	    check_identity; \
	    test "$$(cat "$$tmp/out.size")" -eq "$$((w*h*3*frames))"; \
	    printf 'AAA metric models: %s\n' '$(VMAF_MODELS)' >>"$$f.log"; \
	    $(metric_geometry); \
	    $(verify_vmaf); \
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
	    if test "$$resume" = 1; then \
	      tail -1 "$$tmp/results.tsv" >".rows/$$f.tsv"; \
	      row_seal >".rows/$$f.partial"; mv ".rows/$$f.partial" ".rows/$$f.seal"; \
	    fi; \
	    tail -1 "$$tmp/results.tsv"; rm "$$tmp/out.pipe" "$$tmp/score.pipe" "$$f.metrics"; \
	  done; \
	done; \
	mv "$$tmp/inputs.tsv" inputs.tsv; mv "$$tmp/results.tsv" results.tsv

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
REQUIRE_INPUTS ?= 0
compare-quality:
	@if test -n "$(BASELINE_SHA256)" || test -e "$(BASELINE)/baseline.sha256"; then $(MAKE) verify-baseline; fi
	@if test -e "$(GALLERY)/inputs.tsv" && test -e "$(BASELINE)/inputs.tsv"; then \
	  $(MAKE) compare-inputs; \
	elif test "$(REQUIRE_INPUTS)" != 0; then echo "Missing input revisions" >&2; exit 1; \
	elif test -e "$(GALLERY)/inputs.tsv" || test -e "$(BASELINE)/inputs.tsv"; then \
	  echo "Legacy comparison: one source manifest missing, decoded input identity unverified" >&2; fi
	@set -euo pipefail; export LC_ALL=C; test -n "$(BASELINE)"; \
	cd "$(GALLERY)"; test ! -d .evaluating; test ! -d "$(abspath $(BASELINE))/.evaluating"; \
	tmp=$$(mktemp ./delta.XXXXXX); trap 'rm -f "$$tmp"' EXIT; \
	awk -F '\t' -v V="$(MIN_VMAF_DELTA)" -v N="$(MIN_NEG_DELTA)" -v A="$(MIN_AUDIO_DELTA)" \
	  'function fail(msg) {print msg, key >"/dev/stderr";bad=1;exit 1} \
	   function finite(x) {return x~/^-?[0-9]+([.][0-9]+)?([Ee][+-]?[0-9]+)?$$/ && x+0<1e100 && x+0> -1e100} \
	   BEGIN {OFS=FS;OFMT="%.12g";print "clip","target_kbps","delta_kbps","delta_vmaf","delta_neg","delta_rgb_psnr","delta_ssim","delta_apsnr"; \
	     if((V!="" && !finite(V)) || (N!="" && !finite(N)) || (A!="" && !finite(A)))fail("Invalid threshold")} \
	   FNR==1 {if(NR==1)header=$$0; if(header!=$$0 || $$1!="clip" || NF!=19) fail("Schema mismatch");next} \
	   {key=$$1 SUBSEP $$2; if(NF!=19 || $$2!~/^[1-9][0-9]*$$/ || $$4!~/^[1-9][0-9]*$$/ || !finite($$3) || $$3<=0 || \
	     !finite($$5) || !finite($$6) || !finite($$7) || !finite($$11) || ($$16!="NA" && !finite($$16)))fail("Bad row")} \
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

# Verify the original MP4 clocks independently of the current integer AA12 clock.
# Read packet timestamps in display order without decoding the RGB sources again.
SOURCE_DIR ?= videos
SOURCE_REPORT ?= $(BUILD_DIR)/source-audit
FFPROBE ?= ffprobe
.PHONY: source-audit source-rates test-sources
source-audit:
	@set -euo pipefail; export LC_ALL=C; dir="$(SOURCE_REPORT)"; mkdir -p "$$dir"; \
	t=$$(mktemp -d "$$dir/check.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\twidth\theight\tframes\tfps\tvideo_duration\thz\tchannels\tpcm_duration\tchannel_extrema\n' >"$$t/sources.tsv"; \
	printf 'clip\tframe\tpts\tduration\ttime_base\n' >"$$t/pts.tsv"; \
	for clip in $(CLIPS); do \
	  path="$(SOURCE_DIR)/$$clip.mp4"; ref="$(MEDIA)/$$clip"; \
	  w=1920; h=1080; n=300; scale=15360; step=512; fps=30/1; fmt=yuv420p; range=unknown; \
	  hz=44100; ch=2; layout=stereo; \
	  case $$clip in \
	    sample-10s-2160p) w=3840; h=2160; ch=1; layout=mono; samples=441000; peaks=-6202,5907;; \
	    video) hz=48000; samples=480000; range=pc; fmt=yuvj420p; peaks=-12027,12244,-12027,12244;; \
	    sample-10s) n=303; scale=30000; step=1001; fps=30000/1001; samples=450526; peaks=-2627,2285,-2756,2641;; \
	    Big_Buck_Bunny_1080_10s_5MB) hz=0; ch=0; samples=0; range=tv; peaks=NA;; \
	    *) echo "Unknown source $$clip" >&2; exit 1;; \
	  esac; \
	  verify_stream() { \
	    local select=$$1; shift; \
	    "$(FFPROBE)" -v error -select_streams "$$select" -show_entries stream=codec_type,width,height,pix_fmt,color_range,sample_rate,channels,channel_layout,avg_frame_rate,time_base,start_pts,duration_ts,nb_frames -of default=nw=1 "$$path" >"$$t/probe"; \
	    for field in "$$@"; do \
	      if ! grep -Fqx "$$field" "$$t/probe"; then echo "$$clip expected $$field" >&2; exit 1; fi; \
	    done; \
	  }; \
	  verify_stream v codec_type=video width=$$w height=$$h pix_fmt=$$fmt color_range=$$range avg_frame_rate=$$fps time_base=1/$$scale start_pts=0 duration_ts=$$((step*n)) nb_frames=$$n; \
	  test "$$(grep -c '^codec_type=' "$$t/probe")" -eq 1; \
	  "$(FFPROBE)" -v error -select_streams v:0 -show_packets -show_entries packet=pts,duration -of csv=p=0 "$$path" | sort -n | \
	    awk -F, -v clip="$$clip" -v scale=$$scale -v step=$$step -v n=$$n 'BEGIN{OFS="\t"} \
	      $$1!~/^[0-9]+$$/ || $$2!~/^[0-9]+$$/ || $$1!=(NR-1)*step || $$2!=step {print clip,"timestamp mismatch at frame",NR-1 >"/dev/stderr"; bad=1} \
	      {print clip,NR-1,$$1,$$2,"1/"scale} END {if(NR!=n || bad)exit 1}' >>"$$t/pts.tsv"; \
	  test "$$(wc -c <"$$ref.gbr")" -eq "$$((w*h*3*n))" || { echo "$$clip incorrect RGB length" >&2; exit 1; }; \
	  audio=NA; \
	  if test $$ch = 0; then verify_stream a; test ! -s "$$t/probe"; \
	  else \
	    verify_stream a codec_type=audio sample_rate=$$hz channels=$$ch channel_layout=$$layout time_base=1/$$hz start_pts=0 duration_ts=$$samples; \
	    test "$$(grep -c '^codec_type=' "$$t/probe")" -eq 1; \
	    bytes=$$(wc -c <"$$ref.pcm"); \
	    test $$((bytes%(2*ch))) -eq 0 || { echo "$$clip incomplete PCM sample" >&2; exit 1; }; \
	    test "$$bytes" -eq "$$((samples*ch*2))" || { echo "$$clip incorrect PCM length" >&2; exit 1; }; \
	    levels=$$(ffmpeg -hide_banner -nostats -f s16le -ar "$$hz" -ac "$$ch" -i "$$ref.pcm" -af astats=measure_perchannel=Min_level+Max_level:measure_overall=none -f null /dev/null 2>&1 | \
	      awk '/Parsed_astats_.* (Min|Max) level:/ {printf "%s%d",count++?",":"",$$NF}'); \
	    if test "$$clip" = sample-10s && test "$$levels" = '-2627,2286,-2755,2642'; then \
	      test "$$(shasum -a 256 <"$$path" | cut -d' ' -f1)" = be998e5fed5a9065bbccdb097884794ebd2492cb261ec40948e7a846af5724b8 && \
	      test "$$(shasum -a 256 <"$$ref.pcm" | cut -d' ' -f1)" = 284c45eee59d57cade98b6e36a4b16cd40e430758018e0a36b9c602434a5286f || \
	        { echo "$$clip unrecognized PCM provenance" >&2; exit 1; }; \
	      peaks=$$levels; \
	    fi; \
	    test "$$levels" = "$$peaks" || { echo "$$clip unexpected PCM extrema $$levels" >&2; exit 1; }; \
	    audio=$$samples/$$hz; \
	  fi; \
	  printf '%s\t%d\t%d\t%d\t%s\t%d/%d\t%d\t%d\t%s\t%s\n' "$$clip" $$w $$h $$n "$$fps" $$((step*n)) $$scale $$hz $$ch "$$audio" "$$peaks" >>"$$t/sources.tsv"; \
	done; \
	awk 'NR>1 && seen[$$1]++ {exit 1} END{if(NR<2)exit 1}' "$$t/sources.tsv"; \
	mv "$$t/pts.tsv" "$$dir/pts.tsv"; mv "$$t/sources.tsv" "$$dir/sources.tsv"; \
	echo "Verified source metadata, presentation times and native buffers in $$dir"

source-rates: source-audit
	@set -euo pipefail; export LC_ALL=C; dir="$(GALLERY)"; test ! -d "$$dir/.evaluating"; \
	t=$$(mktemp "$$dir/rates.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	awk 'BEGIN{OFS="\t";print "clip","target_kbps","codec_kbps","source_kbps","codec_minus_source_ms","audio_minus_video_ms"} \
	  NR==FNR {if(FNR>1){split($$6,v,"/");secs[$$1]=v[1]/v[2];frames[$$1]=$$4;gap[$$1]="NA";if($$9!="NA"){split($$9,a,"/");gap[$$1]=sprintf("%.6f",1000*(a[1]/a[2]-secs[$$1]))}}next} \
	  FNR>1 {if(!($$1 in frames) || frames[$$1]!=$$4 || seen[$$1,$$2]++ || $$3<=0)exit 1; \
	    print $$1,$$2,$$3,sprintf("%.6f",int($$3*1000*$$4/240+0.5)*0.008/secs[$$1]),sprintf("%.6f",1000*($$4/30-secs[$$1])),gap[$$1];rows++} \
	  END{if(!rows)exit 1}' "$(SOURCE_REPORT)/sources.tsv" "$$dir/results.tsv" >"$$t"; \
	mv "$$t" "$$dir/source-rates.tsv"

# Use the whole source buffers. Fault injections replace only private cache paths.
test-sources: source-audit
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/sources.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/in" "$$t/report"; \
	ln -s "$(abspath $(SOURCE_DIR))/sample-10s.mp4" "$$t/in/sample-10s.mp4"; \
	ln -s "$(abspath $(STEREO)).gbr" "$$t/in/sample-10s.gbr"; \
	ln -s "$(abspath $(STEREO)).pcm" "$$t/in/sample-10s.pcm"; \
	check() { $(MAKE) source-audit SOURCE_DIR="$$t/in" MEDIA="$$t/in" CLIPS=sample-10s SOURCE_REPORT="$$t/report" "$$@"; }; \
	reject() { local pattern=$$1; shift; if check "$$@" >"$$t/log" 2>&1; then echo "Expected failure: $$pattern"; exit 1; fi; \
	  grep -Fq "$$pattern" "$$t/log" || { cat "$$t/log"; exit 1; }; \
	  cmp "$$t/manifest" "$$t/report/sources.tsv"; cmp "$$t/pts" "$$t/report/pts.tsv"; }; \
	check; cp "$$t/report/sources.tsv" "$$t/manifest"; cp "$$t/report/pts.tsv" "$$t/pts"; \
	awk 'NR==2 && $$5=="30000/1001" && $$6=="303303/30000" && $$9=="450526/44100" {ok=1} END{exit !ok}' "$$t/manifest"; \
	awk 'NR==304 && $$2==302 && $$3==302302 && $$4==1001 && $$5=="1/30000" {ok=1} END{exit !ok || NR!=304}' "$$t/pts"; \
	ln -sf "$(abspath $(SOURCE_DIR))/sample-10s-2160p.mp4" "$$t/in/sample-10s.mp4"; reject "expected width"; \
	rm "$$t/in/sample-10s.mp4"; \
	ffmpeg -v error -i "$(SOURCE_DIR)/sample-10s.mp4" -map 0 -c copy -bsf:v 'setts=pts=PTS+eq(N\,70)' "$$t/in/sample-10s.mp4"; \
	reject "timestamp mismatch"; \
	ln -sf "$(abspath $(SOURCE_DIR))/sample-10s.mp4" "$$t/in/sample-10s.mp4"; \
	ln -sf "$(abspath $(FOURK)).gbr" "$$t/in/sample-10s.gbr"; reject "incorrect RGB length"; \
	ln -sf "$(abspath $(STEREO)).gbr" "$$t/in/sample-10s.gbr"; \
	ln -sf "$(abspath $(FOURK)).pcm" "$$t/in/sample-10s.pcm"; reject "incorrect PCM length"; \
	rm "$$t/in/sample-10s.pcm"; cp "$(STEREO).pcm" "$$t/in/sample-10s.pcm"; \
	if grep -q -- '-2627,2286,-2755,2642' "$$t/manifest"; then \
	  printf '\001\000' | dd of="$$t/in/sample-10s.pcm" conv=notrunc 2>/dev/null; reject "unrecognized PCM provenance"; \
	fi; \
	printf '\377\177' | dd of="$$t/in/sample-10s.pcm" conv=notrunc 2>/dev/null; reject "unexpected PCM extrema"; \
	printf '\000\000' >>"$$t/in/sample-10s.pcm"; reject "incomplete PCM sample"; \
	echo "PASS: source identity, rational timing, buffer faults and preservation"

$(BUILD_DIR)/packet_audit: tests/packet_audit.ll $(BUILD_DIR)/llvm_bitstream.o $(BUILD_DIR)/mlir_neural_av_ae.o
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) $< -o $@.bc
	$(LLC) $(LLC_FLAGS) $@.bc -o $@.o
	$(LINKER) $@.o $(BUILD_DIR)/llvm_bitstream.o $(BUILD_DIR)/mlir_neural_av_ae.o $(LINK_FLAGS) -o $@

# Observe the joint packet budget. Prorate the file header as the CBR loop does.
.PHONY: packet-audit test-packets
packet-audit: $(BUILD_DIR)/packet_audit
	@set -euo pipefail; export LC_ALL=C; dir="$(abspath $(GALLERY))"; test ! -d "$$dir/.evaluating"; \
	t=$$(mktemp -d "$$dir/packets.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tframe\tbytes\treset\tq12\tpcm_frames\tsilent\tdebt_bytes\n' >"$$t/trace"; \
	printf 'clip\ttarget_kbps\treset_count\treset_pct\tp50\tp95\tp99\tpeak_1s_kbps\tmax_debt_bytes\tunused_bytes\tmax_q_run\tsilent_frames\tsilent_bytes\n' >"$$t/summary"; \
	{ read -r header; while read -r clip rate kbps frames rest; do \
	  set --; case "$$clip" in video|sample-10s|sample-10s-2160p) set -- "$(MEDIA)/$$clip.pcm";; Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	  stream="$$dir/$$clip"_"$$rate.aaa"; \
	  "$(BUILD_DIR)/packet_audit" "$$stream" "$$@" >"$$t/rows" || { echo "Invalid AA12 or reference PCM for $$stream" >&2; exit 1; }; \
	  cut -f2 "$$t/rows" | sort -n >"$$t/sorted"; \
	  awk -v clip="$$clip" -v rate="$$rate" -v n="$$frames" -v actual="$$kbps" -v trace="$$t/trace" \
	    'BEGIN {OFS="\t"; budget=rate*1000/240-16416/n} \
	    NR==FNR {sizes[NR]=$$1;next} \
	    {if ($$1!=FNR-1) bad=1; sum+=$$2; debt=sum-FNR*budget; if(debt>max)max=debt; \
	      if($$3){keys++;ref+=$$2} if($$6==1){quiet++;cost+=$$2} if($$6<0)missing=1; \
	      run=($$4==65535 ? run+1 : 0); if(run>sat)sat=run; \
	      b[FNR]=$$2; window+=$$2; if(FNR>30)window-=b[FNR-30]; if(window>peak)peak=window; \
	      print clip,rate,$$1,$$2,$$3,$$4,$$5,$$6,sprintf("%.3f",debt) >> trace} \
	    END {d=(sum+16416)*0.24/n-actual; if(bad || n<30 || n!=FNR || NR!=2*n || d>0.000001 || d< -0.000001) exit 1; \
	      print clip,rate,keys,sprintf("%.4f",100*ref/sum),sizes[int((n*50+99)/100)],sizes[int((n*95+99)/100)],sizes[int((n*99+99)/100)], \
	        sprintf("%.3f",peak*0.008),sprintf("%.3f",max+0),sprintf("%.3f",debt<0?-debt:0),sat+0,(missing?"NA":quiet+0),(missing?"NA":cost+0)}' \
	    "$$t/sorted" "$$t/rows" >>"$$t/summary"; \
	done; } <"$$dir/results.tsv"; \
	test "$$(wc -l <"$$t/summary")" -gt 1; \
	mv "$$t/trace" "$$dir/packet-trace.tsv"; mv "$$t/summary" "$$dir/packets.tsv"

test-packets: reference-audit
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/packets.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	stream="$(GALLERY)/sample-10s_100.aaa"; probe="$(BUILD_DIR)/packet_audit"; pcm="$(STEREO).pcm"; \
	"$$probe" "$$stream" "$$pcm" >"$$t/trace"; \
	awk '{sum+=$$5;silent+=$$6;bytes+=$$2} END{if(NR!=303 || sum!=450526 || silent!=17 || bytes+16416!=expected)exit 1}' expected="$$(wc -c <"$$stream")" "$$t/trace"; \
	reject() { if "$$probe" "$$@" >/dev/null; then echo "Expected invalid stream: $$*" >&2; exit 1; fi; }; \
	reject "$$stream"; reject "$$stream" "$(FOURK).pcm"; reject "$(GALLERY)/Big_Buck_Bunny_1080_10s_5MB_100.aaa" "$$pcm"; \
	for at in 0 28 16418 16420 16422 16428 16434; do \
	  cp "$$stream" "$$t/fault"; printf '\377\377\377\377' | dd of="$$t/fault" bs=1 seek="$$at" conv=notrunc 2>/dev/null; \
	  reject "$$t/fault" "$$pcm"; \
	done; \
	cp "$$stream" "$$t/fault"; printf '\000' >>"$$t/fault"; reject "$$t/fault" "$$pcm"; \
	awk 'NR==FNR{if(NR>1){k=$$1 SUBSEP $$2;n[k]+=$$4;v[k]+=$$4*$$5;g[k]+=$$4*$$6}next} \
	  FNR>1{k=$$1 SUBSEP $$2;if(n[k]!=$$4)exit 1;dv=v[k]/n[k]-$$5;dg=g[k]/n[k]-$$6; \
	    if(dv*dv>4e-12 || dg*dg>4e-12)exit 1;delete n[k]}END{for(k in n)exit 1}' \
	  "$(GALLERY)/reference.tsv" "$(GALLERY)/results.tsv"; \
	echo "PASS: complete packet accounting, audio alignment, checksum and malformed stream detection"

# Align the two full resolution scores with distance from actual reset packets.
.PHONY: reference-audit
reference-audit: packet-audit quality-audit
	@set -euo pipefail; export LC_ALL=C; cd "$(GALLERY)"; \
	t=$$(mktemp ./reference.XXXXXX); trap 'rm -f "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tage_frames\tcount\tvmaf\tneg\n' >"$$t"; \
	{ read -r header; while read -r clip rate kbps n rest; do \
	  awk -v clip="$$clip" -v rate="$$rate" -v n="$$n" 'BEGIN {OFS="\t"; frame=-1} \
	    NR==FNR {if($$1==clip && $$2==rate){if($$3!=packets++ || ($$3==0 && $$5!=1))exit 1; \
	      if($$5)reset=$$3; age[$$3]=$$3-reset}next} \
	    /"pooled_metrics":/ {pool=1} \
	    !pool && /"frameNum":/ {frame++;if(frame!=$$2+0)exit 1; i=age[frame];k=(i==0?0:i<=5?1:i<=29?2:3);count[k]++} \
	    !pool && /"vmaf":/ {v[k]+=$$2+0;nv++} !pool && /"neg":/ {g[k]+=$$2+0;ng++} \
	    END {if(frame+1!=n || packets!=n || nv!=n || ng!=n)exit 1; \
	      split("0 1..5 6..29 30+",label," ");for(j=0;j<=3;j++)if(count[j]) \
	        print clip,rate,label[j+1],count[j],sprintf("%.6f",v[j]/count[j]),sprintf("%.6f",g[j]/count[j])}' \
	    packet-trace.tsv "$$clip"_"$$rate.json" >>"$$t"; \
	done; } <results.tsv; mv "$$t" reference.tsv

# Exact paired clip bootstrap for this four clip corpus. The unit is an entire
# source, so adjacent video frames never enter the resampling as independent data.
.PHONY: paired-quality
paired-quality: compare-quality
	@set -euo pipefail; export LC_ALL=C; cd "$(GALLERY)"; \
	t=$$(mktemp -d ./paired.XXXXXX); trap 'rm -rf "$$t"' EXIT; \
	awk -F '\t' 'BEGIN{OFS=FS;split("vmaf neg rgb_psnr ssim apsnr",label," ")} \
	  function interval(rate,m,   k,n,total,z,j,b,x,i,s,ix,mean) { \
	    k=rate SUBSEP m;n=count[k]; if(!n)return; if(n>4)exit 1;total=n^n; \
	    for(i=1;i<=n;i++)mean+=obs[k,i]/n; \
	    for(z=0;z<total;z++){b=z;s=0;for(j=0;j<n;j++){ix=b%n+1;b=int(b/n);s+=obs[k,ix]/n} \
	      i=z+1;while(i>1 && sorted[i-1]>s){sorted[i]=sorted[i-1];i--}sorted[i]=s} \
	    printf "%d\t%s\t%d\t%d\t%.8f\t%.8f\t%.8f\n",rate,label[m],n,total,mean,sorted[int((25*total+999)/1000)],sorted[int((975*total+999)/1000)] \
	  } \
	  NR>1 {rates[$$2]=1;for(m=1;m<=5;m++){x=$$(m+3);if(x=="NA")continue; \
	    if(x!~/^-?[0-9]+([.][0-9]+)?([Ee][+-]?[0-9]+)?$$/){bad=1;exit 1}k=$$2 SUBSEP m;obs[k,++count[k]]=x}} \
	  END{if(bad || NR<2)exit 1; for(r in rates)for(m=1;m<=5;m++)interval(r,m)}' deltas.tsv >"$$t/rows"; \
	{ printf 'target_kbps\tmetric\tclips\tresamples\tmean_delta\tp025\tp975\n'; sort -k1,1n -k2,2 "$$t/rows"; } >"$$t/intervals"; \
	awk -F '\t' 'BEGIN{OFS=FS;print "clip","target_kbps","matched_kbps","base_low","base_high","candidate_low","candidate_high","delta_vmaf","delta_neg","delta_rgb_psnr","delta_ssim","delta_apsnr"} \
	  function bracket(c,side,p,  j,k,r) {lo[side]=0;hi[side]=0;for(j=1;j<=n[c,side];j++){k=c SUBSEP side SUBSEP j;r=rate[k]; \
	    if(r<=p && r>lo[side]){lo[side]=r;l[side]=k}if(r>=p && (!hi[side] || r<hi[side])){hi[side]=r;h[side]=k}} \
	    if(!lo[side] || !hi[side])exit 1;w[side]=(lo[side]==hi[side]?0:log(p/lo[side])/log(hi[side]/lo[side]))} \
	  function score(side,m, a,b){a=y[l[side],m];b=y[h[side],m];return (a=="NA" || b=="NA")?"NA":a+(b-a)*w[side]} \
	  function delta(m, a,b){a=score(0,m);b=score(1,m);return (a=="NA" || b=="NA")?"NA":sprintf("%.8f",b-a)} \
	  FNR==1{next} \
	  {s=(NR==FNR?0:1);c=$$1;r=$$3+0;if(r<=0 || seen[c,s,sprintf("%.15g",r)]++){bad=1;exit 1}j=++n[c,s];k=c SUBSEP s SUBSEP j;rate[k]=r; \
	    y[k,1]=$$5;y[k,2]=$$6;y[k,3]=$$7;y[k,4]=$$11;y[k,5]=$$16;target[c,j]=$$2;actual[c,s,$$2]=r;clips[c]=1; \
	    if(j==1 || r<min[c,s])min[c,s]=r;if(r>max[c,s])max[c,s]=r} \
	  END{if(bad)exit 1;for(c in clips){left=(min[c,0]>min[c,1]?min[c,0]:min[c,1]);right=(max[c,0]<max[c,1]?max[c,0]:max[c,1]); \
	    for(j=1;j<=n[c,1];j++){t=target[c,j];if(left>right){print c,t,"NA","NA","NA","NA","NA","NA","NA","NA","NA","NA";continue} \
	      p=(actual[c,0,t]==actual[c,1,t]?actual[c,0,t]:sqrt(actual[c,0,t]*actual[c,1,t]));p=(p<left?left:p>right?right:p); \
	      bracket(c,0,p);bracket(c,1,p);printf "%s\t%d\t%.8f\t%.6f\t%.6f\t%.6f\t%.6f\t%s\t%s\t%s\t%s\t%s\n",c,t,p,lo[0],hi[0],lo[1],hi[1],delta(1),delta(2),delta(3),delta(4),delta(5) \
	    }}}' "$(abspath $(BASELINE))/results.tsv" results.tsv >"$$t/matched"; \
	{ head -1 "$$t/matched"; tail -n +2 "$$t/matched" | sort -k1,1 -k2,2n; } >"$$t/rates"; \
	mv "$$t/intervals" intervals.tsv; mv "$$t/rates" matched.tsv

.PHONY: test-paired
test-paired: paired-quality
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/paired.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/a" "$$t/b"; \
	pair() { $(MAKE) paired-quality GALLERY="$$t/b" BASELINE="$$t/a" MIN_VMAF_DELTA= MIN_NEG_DELTA= MIN_AUDIO_DELTA= "$$@"; }; \
	reject() { if pair "$$@" >"$$t/log" 2>&1; then echo "Expected rejection";exit 1;fi; }; \
	reverse() { awk 'NR==1{print;next}{x[NR]=$$0}END{for(i=NR;i>=2;i--)print x[i]}' "$$1"; }; \
	reverse "$(BASELINE)/results.tsv" >"$$t/a/results.tsv"; reverse "$(GALLERY)/results.tsv" >"$$t/b/results.tsv"; \
	pair; for table in intervals matched; do cmp "$$t/b/$$table.tsv" "$(GALLERY)/$$table.tsv"; done; \
	cp "$$t/a/results.tsv" "$$t/b/results.tsv"; pair; \
	awk 'NR>1 && ($$5!=0 || $$6!=0 || $$7!=0 || $$4!=$$3^$$3){exit 1}' "$$t/b/intervals.tsv"; \
	awk 'NR>1 && ($$4!=$$5 || $$6!=$$7 || $$8!=0 || $$9!=0 || $$10!=0 || $$11!=0 || ($$12!="NA" && $$12!=0)){exit 1}' "$$t/b/matched.tsv"; \
	reject MIN_NEG_DELTA=bad; \
	awk 'BEGIN{OFS="\t"} NR==2{$$5="nan"}{print}' "$$t/a/results.tsv" >"$$t/b/results.tsv"; reject; \
	awk 'BEGIN{OFS="\t"} NR>1{$$3+=1000000}{print}' "$$t/a/results.tsv" >"$$t/b/results.tsv"; pair; \
	awk 'NR>1 && ($$3!="NA" || $$8!="NA" || $$9!="NA"){exit 1}' "$$t/b/matched.tsv"; \
	echo "PASS: paired permutation, identity, invalid measurements and disjoint rates"

# Analyze planar native buffers. The second input can be a file or a FIFO.
$(BUILD_DIR)/rgb_probe: tests/rgb_probe.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) $< -o $@.bc
	$(LLC) $(LLC_FLAGS) $@.bc -o $@.o
	$(LINKER) $@.o $(LINK_FLAGS) -o $@

RGB_PAIR ?=
RGB_REPORT ?= $(BUILD_DIR)/rgb-profile
.PHONY: rgb-profile test-rgb-profile
rgb-profile: $(BUILD_DIR)/rgb_probe
	@set -euo pipefail; export LC_ALL=C; dir="$(RGB_REPORT)"; mkdir -p "$$dir"; \
	t=$$(mktemp -d "$$dir/probe.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	set -- $(CLIPS); test "$$#" -gt 0; \
	if test -n "$(RGB_PAIR)"; then test "$$#" = 1 || { echo "RGB_PAIR requires one clip" >&2; exit 1; }; set -- "$(RGB_PAIR)"; else set --; fi; \
	printf 'clip\tframe\tmotion\tmotion_band\ttexture\ttexture_band\tmean_rgb\tdark_pct\tbright_pct\tmae_r\tmae_g\tmae_b\tbias_r\tbias_g\tbias_b\tsource_rail_pct\toutput_rail_pct\trail_delta_pp\tbrightness_bias\thue_bias_30_deg\n' >"$$t/frames"; \
	printf 'clip\tframes\tmotion\ttexture\tmean_rgb\tdark_pct\tbright_pct\tmae_r\tmae_g\tmae_b\trail_delta_pp\tbrightness_bias\tbrightness_end_minus_start\thue_windows\tpeak_abs_hue_deg\n' >"$$t/summary"; \
	seen=' '; for clip in $(CLIPS); do \
	  case "$$seen" in *" $$clip "*) echo "Duplicate clip $$clip" >&2;exit 1;; esac; seen="$$seen$$clip "; \
	  w=1920; h=1080; n=300; case $$clip in \
	    sample-10s-2160p) w=3840; h=2160;; sample-10s) n=303;; video|Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	  "$(BUILD_DIR)/rgb_probe" "$$w" "$$h" "$$n" "$(MEDIA)/$$clip.gbr" "$$@" >"$$t/raw" || { echo "Expected $$n complete native GBR frames for $$clip" >&2; exit 1; }; \
	  awk -v clip="$$clip" -v n="$$n" -v w="$$w" -v h="$$h" -v out="$$t/frames" \
	    'function band(x) {return x<2?"low":x<8?"medium":"high"} \
	     function absval(x){return x<0?-x:x} \
	     BEGIN {OFS="\t"; OFMT="%.9f"; pixels=w*h;size=3*pixels;edges=3*(2*pixels-w-h);sqrt3=sqrt(3);pi=atan2(0,-1)} \
	     {f=$$1;c=$$2;if(NF!=11 || f!=int((NR-1)/3) || c!=(NR-1)%3)exit 1; \
	      if(!c){s=o=ra=rb=m=t=d=b=0} \
	      s+=$$3;o+=$$4;ra+=$$6;rb+=$$7;m+=$$8;t+=$$9;d+=$$10;b+=$$11; \
	      err[c]=$$5/pixels;bias[c]=($$4-$$3)/pixels;errors[c]+=err[c]; \
	      j=f%30;src[c]+=$$3-old[j,c];rec[c]+=$$4-newer[j,c];old[j,c]=$$3;newer[j,c]=$$4; \
	      if(c!=2)next; \
	      motion=m/size;texture=t/edges;light=s/size;shift=(o-s)/size;rail=100*(rb-ra)/size; \
	      hue="NA"; if(f>=29){x=2*src[2]-src[0]-src[1];y=sqrt3*(src[0]-src[1]); \
	        u=2*rec[2]-rec[0]-rec[1];v=sqrt3*(rec[0]-rec[1]);floor2=(60*pixels)^2; \
	        if(x*x+y*y>=floor2 && u*u+v*v>=floor2){hue=atan2(x*v-y*u,x*u+y*v)*180/pi;windows++;if(absval(hue)>peak)peak=absval(hue)}} \
	      print clip,f,(f?motion:"NA"),(f?band(motion):"NA"),texture,band(texture),light,100*d/size,100*b/size, \
	        err[2],err[0],err[1],bias[2],bias[0],bias[1],100*ra/size,100*rb/size,rail,shift,hue >> out; \
	      if(f<30)early+=shift;if(f>=n-30)late+=shift;tm+=motion;tt+=texture;tl+=light;td+=d;tb+=b;tr+=rail;ts+=shift} \
	     END{if(NR!=3*n)exit 1;print clip,n,tm/(n-1),tt/n,tl/n,100*td/(n*size),100*tb/(n*size),errors[2]/n,errors[0]/n,errors[1]/n,tr/n,ts/n,(late-early)/30,windows+0,(windows?peak+0:"NA")}' \
	    "$$t/raw" >>"$$t/summary"; \
	done; \
	awk 'BEGIN{OFS="\t";print "clip","axis","band","frames","mean_rgb","mae_r","mae_g","mae_b"} \
	  function add(a,b, k){if(b=="NA")return;k=$$1 SUBSEP a SUBSEP b;counts[k]++;l[k]+=$$7;r[k]+=$$10;g[k]+=$$11;blue[k]+=$$12} \
	  NR>1 {add("motion",$$4);add("texture",$$6)} \
	  END{for(k in counts){split(k,x,SUBSEP);n=counts[k];print x[1],x[2],x[3],n,l[k]/n,r[k]/n,g[k]/n,blue[k]/n}}' "$$t/frames" >"$$t/bands"; \
	{ head -1 "$$t/bands";tail -n +2 "$$t/bands" | sort; } >"$$t/sorted"; \
	mv "$$t/frames" "$$dir/frames.tsv"; mv "$$t/sorted" "$$dir/bands.tsv"; mv "$$t/summary" "$$dir/summary.tsv"

test-rgb-profile: $(BUILD_DIR)/rgb_probe
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/colors.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	check() { $(MAKE) rgb-profile RGB_REPORT="$$t/report" "$$@"; }; \
	check RGB_PAIR= CLIPS="video sample-10s Big_Buck_Bunny_1080_10s_5MB sample-10s-2160p"; \
	awk 'NR>1 {if($$10 || $$11 || $$12 || $$18 || $$19 || ($$20!="NA" && $$20!=0)) exit 1; \
	  if(($$2==0)!=($$3=="NA") || ($$2<29 && $$20!="NA") || $$8+$$9>100.000001)exit 1} END{if(NR!=1204)exit 1}' "$$t/report/frames.tsv"; \
	awk 'NR>1 {sum[$$2]+=$$4}END{if(sum["motion"]!=1199 || sum["texture"]!=1203)exit 1}' "$$t/report/bands.tsv"; \
	a=video; b=Big_Buck_Bunny_1080_10s_5MB; \
	check CLIPS=$$a RGB_PAIR="$(MEDIA)/$$b.gbr"; cp "$$t/report/summary.tsv" "$$t/ab"; \
	check CLIPS=$$b RGB_PAIR="$(MEDIA)/$$a.gbr"; cp "$$t/report/summary.tsv" "$$t/ba"; \
	awk 'NR==2{for(i=8;i<=15;i++)x[i]=$$i}NR==4{for(i=8;i<=15;i++)if(!x[i] || (i>=11 && i<=13?-x[i]:x[i])!=$$i)exit 1} END{if(NR!=4)exit 1}' "$$t/ab" "$$t/ba"; \
	if check CLIPS=$$a RGB_PAIR="$(STEREO).gbr" >"$$t/log" 2>&1;then exit 1;fi; grep -q "Expected 300" "$$t/log"; \
	if check CLIPS=sample-10s RGB_PAIR="$(MEDIA)/$$a.gbr" >"$$t/log" 2>&1;then exit 1;fi; grep -q "Expected 303" "$$t/log"; \
	cmp "$$t/ba" "$$t/report/summary.tsv"; echo "PASS: full RGB profiles, paired symmetry, duration errors and publication"

# Compare materialized media with the index, including staged replacements.
# Manifest publication requires every selected object to pass.
ASSET_REPORT ?= $(BUILD_DIR)/assets
.PHONY: check-corpus check-assets verify-origin
check-assets:
	@$(MAKE) check-corpus INCLUDE_STREAMS=1
check-corpus:
	@set -euo pipefail; export LC_ALL=C; dir="$(ASSET_REPORT)"; mkdir -p "$$dir"; \
	t=$$(mktemp -d "$$dir/check.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	git lfs version >/dev/null || { echo "Install Git LFS to verify native sources" >&2; exit 1; }; \
	target=corpus; if test "$(INCLUDE_STREAMS)" = 1; then target=assets; fi; \
	printf 'path\tbytes\tsha256\n' >"$$t/list"; \
	check_asset() { \
	  local path="$$1" size digest actual; \
	  git show ":$$path" >"$$t/pointer" || { echo "Missing staged asset: $$path" >&2; return 1; }; \
	  git lfs pointer --check --strict --file="$$t/pointer" || { echo "Expected canonical LFS pointer in index: $$path" >&2; return 1; }; \
	  test -f "$$path" && test ! -L "$$path" || { echo "Missing file: $$path" >&2; return 1; }; \
	  size=$$(awk '$$1=="size"{print $$2}' "$$t/pointer"); digest=$$(awk '$$1=="oid"{sub(/^sha256:/,"",$$2);print $$2}' "$$t/pointer"); \
	  if cmp -s "$$t/pointer" "$$path"; then echo "Unmaterialized $$path. Run git lfs pull" >&2; return 1; fi; \
	  test "$$(wc -c <"$$path")" -eq "$$size" || { echo "Wrong LFS byte count: $$path" >&2; return 1; }; \
	  actual=$$(shasum -a 256 <"$$path" | awk '{print $$1}'); \
	  test "$$actual" = "$$digest" || { echo "SHA256 differs from index: $$path" >&2; return 1; }; \
	  printf '%s\t%s\t%s\n' "$$path" "$$size" "$$digest" >>"$$t/list"; \
	}; \
	for clip in $(CLIPS); do case "$$clip" in video|sample-10s|sample-10s-2160p|Big_Buck_Bunny_1080_10s_5MB) check_asset "videos/$$clip.mp4";; *) exit 1;; esac; done; \
	if test "$$target" = assets; then \
	  git ls-files -z -- 'site/streams/*.aaa' >"$$t/paths"; count=0; \
	  while IFS= read -r -d '' path; do check_asset "$$path"; count=$$((count+1)); done <"$$t/paths"; \
	  test "$$count" -ge 24 || { echo "Missing gallery assets in index" >&2; exit 1; }; \
	fi; \
	awk 'NR>1 {if(NF!=3 || seen[$$1]++)exit 1;size+=$$2} END {if(NR<2)exit 1;printf "Verified %d objects, %.0f bytes\n",NR-1,size}' "$$t/list"; \
	mv "$$t/list" "$$dir/$$target.tsv"

verify-origin:
	@set -euo pipefail; ref=$$(git symbolic-ref --quiet HEAD) || { echo "Detached HEAD" >&2;exit 1; }; \
	head=$$(git rev-parse HEAD); \
	remote=$$(git ls-remote --exit-code --refs origin "$$ref" | awk -v r="$$ref" '$$2==r{print $$1}'); \
	test "$$remote" = "$$head" || { echo "origin $$ref is $$remote, local HEAD is $$head" >&2; exit 1; }; \
	echo "Verified origin $$ref at $$head"

.PHONY: test-assets
test-assets: check-corpus
	@set -euo pipefail; root=$$PWD; t=$$(mktemp -d "$$root/$(BUILD_DIR)/assets.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	path=videos/video.mp4; git show ":$$path" >"$$t/pointer"; \
	unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE; git init -q "$$t/repo"; cd "$$t/repo"; \
	blob=$$(git hash-object -w --stdin <"$$t/pointer"); git update-index --add --cacheinfo 100644,"$$blob","$$path"; \
	first=$$(git -c user.name=AAA -c user.email=tests@example.invalid commit-tree "$$(git write-tree)" -m "Asset fixture"); git update-ref HEAD "$$first"; \
	git clone -q --bare . "$$t/remote"; git remote add origin "$$t/remote"; \
	cp "$$root/Makefile" .; mkdir videos; cp "$$root/$$path" "$$path"; \
	check() { $(MAKE) check-corpus CLIPS=video ASSET_REPORT="$$t/report"; }; \
	fail() { if check >"$$t/log" 2>&1;then exit 1;fi;grep -Fq "$$1" "$$t/log" || { cat "$$t/log";exit 1; };cmp "$$t/good" "$$t/report/corpus.tsv"; }; \
	check; cp "$$t/report/corpus.tsv" "$$t/good"; \
	git show ":$$path" >"$$path";fail Unmaterialized; rm "$$path";fail "Missing file"; \
	cp "$$root/$$path" "$$path"; printf '\377' | dd of="$$path" bs=1 seek=0 conv=notrunc 2>/dev/null; fail "SHA256 differs"; \
	printf '\000' >>"$$path";fail "Wrong LFS byte count"; \
	blob=$$(git hash-object -w --stdin <Makefile);git update-index --cacheinfo 100644,"$$blob","$$path"; fail "Expected canonical"; \
	$(MAKE) verify-origin; tree=$$(git rev-parse HEAD^{tree}); \
	next=$$(git -c user.name=AAA -c user.email=tests@example.invalid commit-tree "$$tree" -p HEAD -m "Local verification fixture");git update-ref HEAD "$$next"; \
	if $(MAKE) verify-origin >"$$t/log" 2>&1;then exit 1;fi;grep -Fq "local HEAD is" "$$t/log"; \
	echo "PASS: pointers, materialization, staged digests, report preservation and branch mismatch"

# Report all source and decoder duration differences without modifying caches.
.PHONY: timing-audit native-preflight check-checkpoint test-preflight
timing-audit:
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(SOURCE_REPORT)"; \
	t=$$(mktemp -d "$(SOURCE_REPORT)/timing.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\tframes\tvideo_seconds\tclock_error_ms\taudio_end_minus_video_ms\texpected_samples\tcached_samples\tdelta_samples\tcache_error_ms\tstatus\n' >"$$t/report"; \
	for clip in $(CLIPS); do \
	  "$(FFPROBE)" -v error -show_entries stream=codec_type,width,height,time_base,duration_ts,start_pts,nb_frames,sample_rate,channels -of compact=p=0 "$(SOURCE_DIR)/$$clip.mp4" >"$$t/info"; \
	  rgb=-1;pcm=-1;ref="$(MEDIA)/$$clip"; \
	  if test -f "$$ref.gbr"; then rgb=$$(wc -c <"$$ref.gbr"); fi; \
	  if test -f "$$ref.pcm"; then pcm=$$(wc -c <"$$ref.pcm"); fi; \
	  awk -F'|' -v c="$$clip" -v rgb="$$rgb" -v pcm="$$pcm" \
	    'BEGIN{OFS="\t";OFMT="%.9f"} \
	     {for(i=1;i<=NF;i++){split($$i,item,"=");v[NR,item[1]]=item[2]} \
	      kind=v[NR,"codec_type"];if(kind!="audio" && kind!="video")next; \
	      split(v[NR,"time_base"],tb,"/");ticks=v[NR,"duration_ts"];start=v[NR,"start_pts"]; \
	      if(tb[1]<=0 || tb[2]<=0 || ticks!~/^[0-9]+$$/ || start!~/^-?[0-9]+$$/)exit 1; \
	      if(kind=="video"){video++;n=v[NR,"nb_frames"];bytes=v[NR,"width"]*v[NR,"height"]*3*n;seconds=ticks*tb[1]/tb[2];end=(start+ticks)*tb[1]/tb[2]} \
	      else{audio++;ch=v[NR,"channels"];hz=v[NR,"sample_rate"];samples=ticks*tb[1]*hz/tb[2];audioend=(start+ticks)*tb[1]/tb[2]}} \
	     END{if(video!=1 || bytes<=0 || audio>1 || (audio && (hz<=0 || ch<=0 || int(samples)!=samples)))exit 1; \
	       status=(rgb==bytes?"ok":rgb<0?"missing_rgb":"rgb_size");offset=expected=got=delta=ms="NA"; \
	       if(audio){offset=1000*(audioend-end);expected=samples; \
	         if(pcm<0)status="missing_pcm";else if(pcm%(2*ch))status="partial_pcm"; \
	         else {got=pcm/(2*ch);delta=got-samples;ms=1000*delta/hz;if(delta)status="pcm_duration"}} \
	       print c,n,seconds,1000*(n/30-seconds),offset,expected,got,delta,ms,status}' "$$t/info" >>"$$t/report"; \
	done; \
	awk 'NR>1 && seen[$$1]++ {exit 1} END{if(NR<2)exit 1}' "$$t/report"; \
	mv "$$t/report" "$(SOURCE_REPORT)/timing.tsv"; \
	awk 'NR>1 && $$10!="ok" {print $$1,$$10,"expected samples",$$6,"cached",$$7,"delta",$$8,"error ms",$$9 >"/dev/stderr";bad=1}END{exit bad}' "$(SOURCE_REPORT)/timing.tsv"

EXPECTED_WEIGHTS_SHA256 ?=
check-checkpoint:
	@set -euo pipefail; p="$(GALLERY_WEIGHTS)"; \
	test -f "$$p" && test -r "$$p" || { echo "Missing model checkpoint: $$p. Set GALLERY_WEIGHTS" >&2; exit 1; }; \
	test "$$(wc -c <"$$p")" -eq 16384 || { echo "Model checkpoint must contain 16384 bytes: $$p" >&2; exit 1; }; \
	if test -n "$(EXPECTED_WEIGHTS_SHA256)"; then \
	  hash=$$(shasum -a 256 <"$$p" | awk '{print $$1}'); \
	  test "$$hash" = "$(EXPECTED_WEIGHTS_SHA256)" || { echo "Model SHA256 mismatch: $$hash" >&2; exit 1; }; \
	fi

native-preflight:
	@set -euo pipefail; bad=0; \
	for tool in "$(MLIR_OPT)" "$(MLIR_TRANSLATE)" "$(OPT)" "$(LLC)"; do \
	  command -v "$$tool" >/dev/null || { echo "Missing $$tool. Set LLVM_PREFIX to the LLVM and MLIR installation" >&2; bad=1; }; \
	done; \
	for tool in ffmpeg "$(FFPROBE)" shasum; do command -v "$$tool" >/dev/null || { echo "Missing native measurement dependency: $$tool" >&2; bad=1; }; done; \
	if filters=$$(ffmpeg -hide_banner -filters 2>/dev/null); then \
	  for filter in libvmaf psnr ssim; do \
	    awk -v f="$$filter" '$$2==f {ok=1} END{exit !ok}' <<<"$$filters" || { echo "Install FFmpeg with $$filter for quality evaluation" >&2;bad=1; }; \
	  done; \
	else echo "FFmpeg filter list unavailable" >&2;bad=1;fi; \
	$(MAKE) check-checkpoint || bad=1; \
	$(MAKE) check-corpus || bad=1; \
	$(MAKE) timing-audit || bad=1; \
	test "$$bad" = 0

test-preflight:
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/preflight.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	reject() { local pattern=$$1; shift; if $(MAKE) "$$@" >"$$t/log" 2>&1;then exit 1;fi;grep -Fq "$$pattern" "$$t/log" || { cat "$$t/log";exit 1; }; }; \
	reject "Missing model" check-checkpoint GALLERY_WEIGHTS="$$t/absent"; \
	reject "16384 bytes" check-checkpoint GALLERY_WEIGHTS=Makefile; \
	dd if=/dev/zero of="$$t/fixture" bs=16384 count=1 2>/dev/null; \
	hash=$$(shasum -a 256 <"$$t/fixture"|awk '{print $$1}'); \
	$(MAKE) check-checkpoint GALLERY_WEIGHTS="$$t/fixture" EXPECTED_WEIGHTS_SHA256="$$hash"; \
	printf '\001' | dd of="$$t/fixture" conv=notrunc 2>/dev/null; \
	reject "Model SHA256 mismatch" check-checkpoint GALLERY_WEIGHTS="$$t/fixture" EXPECTED_WEIGHTS_SHA256="$$hash"; \
	ln -s "$(abspath $(MEDIA))/video.gbr" "$$t/video.gbr"; \
	ln -s "$(abspath $(FOURK)).pcm" "$$t/video.pcm"; \
	reject "expected samples 480000" timing-audit MEDIA="$$t" SOURCE_REPORT="$$t" CLIPS=video; \
	actual=$$(wc -c <"$(FOURK).pcm"); \
	awk -v bytes="$$actual" 'NR==2 && $$7==bytes/4 && $$8==bytes/4-480000 && $$10=="pcm_duration"{ok=1}END{exit !ok}' "$$t/timing.tsv"; \
	rm "$$t/video.pcm";reject "missing_pcm" timing-audit MEDIA="$$t" SOURCE_REPORT="$$t" CLIPS=video; \
	$(MAKE) timing-audit CLIPS=Big_Buck_Bunny_1080_10s_5MB SOURCE_REPORT="$$t"; \
	awk 'NR==2 && $$6=="NA" && $$10=="ok"{ok=1} END{exit !ok}' "$$t/timing.tsv"; \
	reject "Set LLVM_PREFIX" native-preflight LLVM_PREFIX="$$t/absent" ASSET_REPORT="$$t/objects" SOURCE_REPORT="$$t" GALLERY_WEIGHTS="$$t/missing" CLIPS=Big_Buck_Bunny_1080_10s_5MB; \
	grep -q "Missing model" "$$t/log"; echo "PASS: checkpoint validation, duration mismatch, absent audio and dependency diagnostics"

# Integrate log joint rate only where both frontiers support the quality.
$(BUILD_DIR)/bd_rate: tests/bd_rate.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) $< -o $@.bc
	$(LLC) $(LLC_FLAGS) $@.bc -o $@.o
	$(LINKER) $@.o $(LINK_FLAGS) -o $@

.PHONY: bd-rate test-bd-rate
bd-rate: compare-quality $(BUILD_DIR)/bd_rate
	@set -euo pipefail; export LC_ALL=C; cd "$(GALLERY)"; \
	t=$$(mktemp -d ./bd.XXXXXX); trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{OFS="\t"} FNR>1 {s=(FNR==NR?0:1);print $$1,"vmaf",s,$$3,$$5; print $$1,"neg",s,$$3,$$6; \
	  print $$1,"rgb_psnr",s,$$3,$$7; if($$16!="NA")print $$1,"apsnr",s,$$3,$$16}' \
	  "$(abspath $(BASELINE))/results.tsv" results.tsv | sort -k1,1 -k2,2 -k3,3n -k4,4g >"$$t/data"; \
	printf 'clip\tmetric\tbase_points\ttrial_points\tquality_min\tquality_max\tbd_rate_pct\tlinear_pct\n' >"$$t/report"; \
	cut -f1,2 "$$t/data" | uniq | while read -r clip metric; do \
	  printf '%s\t%s\t' "$$clip" "$$metric"; \
	  awk -v c="$$clip" -v m="$$metric" '$$1==c && $$2==m{print $$3,$$4,$$5}' "$$t/data" | "$(abspath $(BUILD_DIR))/bd_rate"; \
	done >>"$$t/report"; mv "$$t/report" bd-rate.tsv

test-bd-rate: bd-rate
	@set -euo pipefail; export LC_ALL=C; \
	score() { printf '%b\n' "$$1" | "$(BUILD_DIR)/bd_rate"; }; \
	expect() { local got; got=$$(score "$$1" | tr '\t' ' '); test "$$got" = "$$2" || { echo "Unexpected BD result $$got"; exit 1; }; }; \
	reject() { if score "$$1" > /dev/null; then echo "Accepted invalid curve"; exit 1; fi; }; \
	expect '0 1 0\n0 2 1\n0 8 2\n1 1 0\n1 8 2' '3 2 0 2 25.99210499 18.92071150'; \
	expect '0 1 0\n0 2 1\n0 3 0\n0 8 2\n1 1 0\n1 2 1\n1 8 2' '3 3 0 2 0.00000000 0.00000000'; \
	expect '0 1 0\n0 16 4\n1 1 1\n1 4 3' '2 2 1 3 -50.00000000 -50.00000000'; \
	expect '0 1 1\n0 4 2\n1 2 2\n1 3 3' '2 2 NA NA NA NA'; \
	expect '0 1 1\n0 4 2\n1 2 1.5\n1 3 1' '2 1 NA NA NA NA'; \
	reject '0 1 0\n0 1 1\n1 2 1'; reject '0 2 0\n0 1 1\n1 2 1'; reject '0 1 1\n1 0 1'; \
	reject '0 1 1\n1 1 NaN'; reject '0 1 1\n1 1 1\n0 2 2'; reject '0 1 1\n1 2'; \
	t=$$(mktemp -d "$(BUILD_DIR)/bd.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{OFS="\t"} NR>1{$$3=sprintf("%.12g",$$3/2)}{print}' "$(BASELINE)/results.tsv" >"$$t/results.tsv"; \
	$(MAKE) bd-rate GALLERY="$$t" MIN_VMAF_DELTA= MIN_NEG_DELTA= MIN_AUDIO_DELTA=; \
	awk 'NR>1 && $$7!="NA"{if($$7!=-50 || $$8!=-50)exit 1;n++}END{if(!n)exit 1}' "$$t/bd-rate.tsv"; \
	echo "PASS: cubic and linear integration, frontier, overlapping intervals, missing support and invalid curves"

# A zero header count is valid for a stream that cannot be patched on close.
# It still needs at least one complete joint packet before a clean EOF.
.PHONY: test-empty-stream
test-empty-stream: build
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/empty.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	unknown() { printf '\000\000\000\000' | dd of="$$1" bs=1 seek=28 conv=notrunc 2>/dev/null; }; \
	reject() { if "$(BUILD_DIR)/aaa" decode "$$t/h" "$$t/v" 1 "$$t/a" >"$$t/log"; then echo "Accepted metadata alone"; exit 1; fi; \
	  test ! -s "$$t/v"; test ! -s "$$t/a"; }; \
	{ read -r header; n=0; while read -r clip rate rest; do \
	  stream="$(GALLERY)/$$clip"_"$$rate.aaa"; head -c 16416 "$$stream" >"$$t/h"; \
	  test "$$(wc -c <"$$t/h")" -eq 16416; reject; unknown "$$t/h"; reject; n=$$((n+1)); \
	done; test "$$n" -gt 0; echo "Rejected $$n metadata fixtures with known and unknown counts"; } <"$(GALLERY)/results.tsv"; \
	cp "$(GALLERY)/sample-10s_100.aaa" "$$t/full"; unknown "$$t/full"; \
	"$(BUILD_DIR)/aaa" decode "$$t/full" /dev/null 3 "$$t/audio" >"$$t/log"; \
	grep -Fq 'AAA12 decode: 303 frames' "$$t/log"; cmp "$$t/audio" "$(GALLERY)/sample-10s_100.pcm"; \
	echo "PASS: uncounted full stream preserves the exact native PCM"

.PHONY: test-model-input
test-model-input: build check-checkpoint
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/model.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	codec="$(abspath $(BUILD_DIR))/aaa"; media="$(abspath $(MEDIA))/sample-10s"; mkdir "$$t/build"; \
	printf 'preserve' >"$$t/sentinel"; cp "$$t/sentinel" "$$t/v"; cp "$$t/sentinel" "$$t/a"; \
	reject() { if "$$codec" decode "$$t/input" "$$t/v" 1 "$$t/a" >"$$t/log"; then echo "Accepted invalid model"; exit 1; fi; \
	  cmp "$$t/sentinel" "$$t/v"; cmp "$$t/sentinel" "$$t/a"; }; \
	fault() { local index=$$1 bits=$$2; \
	  cp "$(GALLERY_WEIGHTS)" "$$t/build/aaa10_weights.bin"; \
	  printf '%b' "$$bits" | dd of="$$t/build/aaa10_weights.bin" bs=1 seek=$$((4*index)) conv=notrunc 2>/dev/null; \
	  if (cd "$$t" && "$$codec" encode-cbr "$$media.gbr" stream 1920 1080 30 100 1 "$$media.pcm" 44100 2) >"$$t/log"; then echo "Accepted invalid checkpoint"; exit 1; fi; \
	  test "$$(wc -c <"$$t/stream")" -le 32; \
	  cp "$(GALLERY)/sample-10s_100.aaa" "$$t/input"; \
	  printf '%b' "$$bits" | dd of="$$t/input" bs=1 seek=$$((32+4*index)) conv=notrunc 2>/dev/null; reject; }; \
	fault 0 '\000\000\200\177'; fault 3400 '\000\000\200\377'; \
	fault 3455 '\001\000\300\177'; fault 4095 '\001\000\200\177'; \
	head -c 16415 "$(GALLERY)/sample-10s_100.aaa" >"$$t/input"; reject; \
	echo "PASS: infinities, quiet and signaling NaN, short embedded model, outputs preserved"

# Instrument only the test objects. Calls and declarations must use the same ABI.
$(BUILD_DIR)/probe_%.o: src/llvm/%.ll
	@mkdir -p $(BUILD_DIR)
	sed -E 's/@(calloc|free|fopen|fclose|pthread_create|pthread_join)\(/@probe_\1(/g' "$<" | $(OPT) $(OPT_FLAGS) -o "$@.bc"
	$(LLC) $(LLC_FLAGS) "$@.bc" -o "$@"

$(BUILD_DIR)/test_cleanup: tests/test_cleanup.ll $(BUILD_DIR)/probe_codec.o $(BUILD_DIR)/probe_threadpool.o $(BUILD_DIR)/llvm_train_state.o $(BUILD_DIR)/llvm_bitstream.o $(MLIR_OBJS) $(patsubst src/llvm/%.ll,$(BUILD_DIR)/llvm_%.o,$(PLAT_SRC))
	$(OPT) $(OPT_FLAGS) "$<" -o "$@.bc"
	$(LLC) $(LLC_FLAGS) "$@.bc" -o "$@.o"
	$(LINKER) "$@.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: test-cleanup
test-cleanup: $(BUILD_DIR)/test_cleanup
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/cleanup.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)/sample-10s_100.aaa" "$$t/input"; \
	printf '\377\377\377\377' | dd of="$$t/input" bs=1 seek=16424 conv=notrunc 2>/dev/null; \
	"$(BUILD_DIR)/test_cleanup" "$$t/input" "$$t/out" "$$t/audio" "$$t/missing/out" >"$$t/log"; \
	test ! -s "$$t/out"; test ! -s "$$t/audio"; \
	echo "PASS: nine rejected decodes balanced files, buffers and worker threads"

# Pin the actual decoded bytes independently of the checkpoint and MP4 path.
.PHONY: input-revisions
input-revisions: check-checkpoint
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(GALLERY)"; \
	t=$$(mktemp "$(GALLERY)/inputs.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	digest() { shasum -a 256 <"$$1" | awk '{print $$1}'; }; \
	model=$$(digest "$(GALLERY_WEIGHTS)"); \
	printf 'clip\trgb_sha256\tpcm_sha256\tweights_sha256\n' >"$$t"; \
	seen=' '; for clip in $(CLIPS); do \
	  case "$$seen" in *" $$clip "*) exit 1;; esac; seen="$$seen$$clip "; \
	  case "$$clip" in \
	  Big_Buck_Bunny_1080_10s_5MB) audio=NA;; \
	  video|sample-10s|sample-10s-2160p) audio=$$(digest "$(MEDIA)/$$clip.pcm");; \
	  *) exit 1;; esac; \
	  rgb=$$(digest "$(MEDIA)/$$clip.gbr"); printf '%s\t%s\t%s\t%s\n' "$$clip" "$$rgb" "$$audio" "$$model" >>"$$t"; \
	done; test "$$seen" != ' '; mv "$$t" "$(GALLERY)/inputs.tsv"

.PHONY: compare-inputs test-inputs
compare-inputs:
	@set -euo pipefail; export LC_ALL=C; test -n "$(BASELINE)"; \
	for d in "$(BASELINE)" "$(GALLERY)"; do test ! -d "$$d/.evaluating"; test -s "$$d/inputs.tsv"; test -s "$$d/results.tsv"; done; \
	awk -F '\t' 'function bad(msg){print msg,clip >"/dev/stderr";failed=1;exit 1} \
	  function digest(s){return length(s)==64 && s~/^[0-9a-f]+$$/} \
	  FNR==1 {file++;side=(file>2);clip=""; \
	    if(file%2 && $$0!="clip\trgb_sha256\tpcm_sha256\tweights_sha256")bad("Invalid input schema"); \
	    if(!(file%2) && ($$1!="clip" || $$19!="weights_sha256"))bad("Invalid results schema");next} \
	  {clip=$$1; k=side SUBSEP clip} \
	  file%2 {if(NF!=4 || !digest($$2) || ($$3!="NA" && !digest($$3)) || !digest($$4) || k in model)bad("Invalid input row"); \
	    if(side){if(!((0 SUBSEP clip) in model))bad("Unpaired source"); \
	      if($$2!=rgb[0,clip])bad("RGB revision differs");if($$3!=pcm[0,clip])bad("PCM revision differs"); \
	      if($$4!=model[0,clip])bad("Model revision differs")} \
	    model[k]=$$4;rgb[k]=$$2;pcm[k]=$$3;if(side)paired[clip]=1;next} \
	  {if(!(k in model) || $$19!=model[k])bad("Unbound model");if(($$16=="NA")!=(pcm[k]=="NA"))bad("Unbound audio");used[k]++} \
	  END {if(failed || file!=4)exit 1; for(k in model){split(k,x,SUBSEP);clip=x[2]; \
	    if(!used[k] || !(clip in paired))bad("Unpaired input")}for(clip in paired)n++;if(!n)exit 1; \
	    print "Verified RGB, PCM and checkpoint identities for",n,"sources"}' \
	  "$(BASELINE)/inputs.tsv" "$(BASELINE)/results.tsv" "$(GALLERY)/inputs.tsv" "$(GALLERY)/results.tsv"

test-inputs:
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/revision.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/a" "$$t/b" "$$t/media"; cp "$(GALLERY_WEIGHTS)" "$$t/model"; \
	cp "$(MEDIA)/video.pcm" "$$t/media/video.pcm"; \
	ln -s "$(abspath $(MEDIA))/video.gbr" "$$t/media/video.gbr"; \
	build_rev() { $(MAKE) input-revisions CLIPS=video MEDIA="$$t/media" GALLERY="$$t/$$1" GALLERY_WEIGHTS="$$t/model" EXPECTED_WEIGHTS_SHA256=; }; \
	build_rev a; awk 'NR==1 || $$1=="video"' "$(GALLERY)/results.tsv" >"$$t/a/results.tsv"; \
	cp "$$t/a/results.tsv" "$$t/b/results.tsv"; cp "$$t/a/inputs.tsv" "$$t/b/inputs.tsv"; \
	pair() { $(MAKE) compare-inputs GALLERY="$$t/b" BASELINE="$$t/a"; }; \
	reject() { if pair >"$$t/log" 2>&1; then echo "Accepted incompatible revisions";exit 1;fi;grep -Fq "$$1" "$$t/log" || { cat "$$t/log";exit 1; }; }; \
	pair; \
	printf '\177\177\177\177' | dd of="$$t/media/video.pcm" conv=notrunc 2>/dev/null; build_rev b; reject "PCM revision differs"; \
	awk 'BEGIN{OFS="\t"}NR>1{$$2=$$3}{print}' "$$t/a/inputs.tsv" >"$$t/b/inputs.tsv"; reject "RGB revision differs"; \
	awk 'BEGIN{OFS="\t"}NR>1{$$4=$$3}{print}' "$$t/a/inputs.tsv" >"$$t/b/inputs.tsv"; reject "Model revision differs"; \
	cat "$$t/a/inputs.tsv" >"$$t/b/inputs.tsv"; tail -1 "$$t/a/inputs.tsv" >>"$$t/b/inputs.tsv"; reject "Invalid input row"; \
	cp "$$t/a/inputs.tsv" "$$t/b/inputs.tsv"; awk 'BEGIN{OFS="\t"}NR>1{$$19="wrong"}{print}' "$$t/a/results.tsv" >"$$t/b/results.tsv"; reject "Unbound model"; \
	echo "PASS: distinct source and checkpoint identities, duplicate input and results binding"

# Gate each direction and each native 4K operating point independently.
.PHONY: envelope-report check-envelope test-envelope
envelope-report:
	@set -euo pipefail; export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	t=$$(mktemp -d ./envelope.XXXXXX); trap 'rm -rf "$$t"' EXIT; \
	awk -F '\t' 'BEGIN{OFS=FS} \
	  function valid(x){return x~/^[0-9]+([.][0-9]+)?$$/ && x+0<1e100} \
	  function observe(stage,fps,cpu,   fast,light){ \
	    if(!valid(fps) || fps<=0 || !valid(cpu) || cpu>100)exit 1; \
	    fast=(fps>=120);light=(cpu<=30); \
	    print $$2,stage,fps,cpu,(fast?"pass":"fail"),(light?"pass":"fail"),(fast&&light?"pass":"fail")} \
	  NR==1{if(NF!=19 || $$1!="clip" || $$2!="target_kbps" || $$4!="frames" || \
	    $$12!="encode_fps" || $$13!="encode_cpu_pct" || $$14!="decode_fps" || $$15!="decode_cpu_pct")exit 1;next} \
	  $$1=="sample-10s-2160p"{if(NF!=19 || $$2!~/^[1-9][0-9]*$$/ || seen[$$2]++ || $$4!="300")exit 1; \
	    observe("encode",$$12,$$13);observe("decode",$$14,$$15)} \
	  END{if(!seen[100] || !seen[250] || !seen[3000] || !seen[10000])exit 1}' results.tsv >"$$t/rows"; \
	{ printf 'target_kbps\tdirection\tfps\tcpu_pct\tthroughput\tload\tjoint\n'; sort -k1,1n -k2,2 "$$t/rows"; } >"$$t/table"; \
	mv "$$t/table" envelope.tsv

check-envelope: envelope-report
	@awk 'NR>1 && $$7!="pass"{print "4K envelope failed",$$1,$$2,$$3,"fps",$$4,"% CPU";failed=1}END{exit failed}' "$(GALLERY)/envelope.tsv"

test-envelope: envelope-report
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/envelope.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{OFS="\t"} NR==1{print} $$1=="sample-10s-2160p"{$$12=120;$$13=30;$$14=120;$$15=30;print}' "$(GALLERY)/results.tsv" >"$$t/limit"; \
	check() { $(MAKE) check-envelope GALLERY="$$t"; }; \
	fail() { if check >"$$t/log" 2>&1; then echo "Accepted invalid performance data";exit 1;fi; }; \
	cp "$$t/limit" "$$t/results.tsv"; check; \
	for field in 12 13 14 15; do \
	  awk -v i="$$field" 'BEGIN{OFS="\t"} $$2==250{$$i=(i%2?30.01:119.99)}{print}' "$$t/limit" >"$$t/results.tsv"; \
	  fail; awk 'NR>1 && $$7=="fail"{if($$1!=250)exit 1;n++}END{if(n!=1)exit 1}' "$$t/envelope.tsv"; \
	done; cp "$$t/envelope.tsv" "$$t/last"; \
	for issue in missing duplicate partial invalid; do \
	  awk -v k="$$issue" 'BEGIN{OFS="\t"} $$2==100{if(k=="missing")next;if(k=="duplicate")print; \
	    if(k=="partial")$$4=299;if(k=="invalid")$$13="nan"}{print}' "$$t/limit" >"$$t/results.tsv"; \
	  fail; cmp "$$t/last" "$$t/envelope.tsv"; \
	done; echo "PASS: exact 4K limits, both directions, isolated speed and load violations, malformed or incomplete rows"

# A seal covers the fixed benchmark evidence. Derived reports may be refreshed.
BASELINE_SHA256 ?=
.PHONY: pin-baseline verify-baseline test-baseline
pin-baseline verify-baseline:
	@set -euo pipefail; export LC_ALL=C; test -n "$(BASELINE)"; cd "$(BASELINE)"; \
	test ! -d .evaluating; t=$$(mktemp -d ./pin.XXXXXX); trap 'rm -rf "$$t"' EXIT; \
	awk -F '\t' 'NR==1{if(NF!=19 || $$1!="clip" || $$19!="weights_sha256")exit 1;next} \
	  {if(NF!=19 || $$1!~/^(video|sample-10s|sample-10s-2160p|Big_Buck_Bunny_1080_10s_5MB)$$/ || \
	     $$2!~/^[1-9][0-9]*$$/ || seen[$$1,$$2]++)exit 1; name=$$1"_"$$2; \
	    print name".aaa";print name".json";print name".psnr";print name".ssim";print name".log"; \
	    if($$16!="NA")print name".pcm"} END{if(NR<2)exit 1}' results.tsv >"$$t/files"; \
	printf '%s\n' results.tsv build/aaa10_weights.bin >>"$$t/files"; \
	if test -e inputs.tsv; then echo inputs.tsv >>"$$t/files"; fi; \
	sort "$$t/files" | while read -r file; do test -s "$$file"; shasum -a 256 "$$file"; done >"$$t/digest"; \
	test ! -d .evaluating; hash=$$(shasum -a 256 <"$$t/digest" | awk '{print $$1}'); \
	if test -n "$(BASELINE_SHA256)" && test "$$hash" != "$(BASELINE_SHA256)"; then echo "Baseline fingerprint mismatch" >&2;exit 1;fi; \
	if test "$@" = pin-baseline; then ln "$$t/digest" baseline.sha256; \
	else cmp "$$t/digest" baseline.sha256 || { echo "Baseline evidence changed" >&2;exit 1; }; fi; \
	echo "Baseline SHA256 $$hash"

test-baseline: verify-baseline
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/seal.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/build"; cp "$(BASELINE)/build/aaa10_weights.bin" "$$t/build/"; \
	awk 'NR==1 || ($$1=="video" && $$2==100)' "$(BASELINE)/results.tsv" >"$$t/results.tsv"; \
	for suffix in aaa json psnr ssim pcm log; do cp "$(BASELINE)/video_100.$$suffix" "$$t/";done; \
	run() { $(MAKE) "$$1" BASELINE="$$t" BASELINE_SHA256="$$2"; }; \
	reject() { if run "$$@" >"$$t/check" 2>&1; then echo "Accepted modified baseline"; exit 1;fi; }; \
	run pin-baseline ""; run verify-baseline ""; reject pin-baseline ""; reject verify-baseline bad; \
	for file in results.tsv video_100.aaa video_100.json video_100.pcm build/aaa10_weights.bin; do \
	  cp "$$t/$$file" "$$t/kept"; printf '\377' >>"$$t/$$file"; reject verify-baseline ""; mv "$$t/kept" "$$t/$$file"; \
	done; touch "$$t/inputs.tsv"; reject verify-baseline ""; rm "$$t/inputs.tsv"; \
	mkdir "$$t/.evaluating"; reject verify-baseline ""; rmdir "$$t/.evaluating"; run verify-baseline ""; \
	echo "PASS: sealed benchmark, modified evidence, active runs, duplicate pin and external fingerprint"

$(BUILD_DIR)/test_rewrite: tests/test_rewrite.ll src/llvm/codec.ll $(BUILD_DIR)/llvm_threadpool.o $(BUILD_DIR)/llvm_train_state.o $(BUILD_DIR)/llvm_bitstream.o $(MLIR_OBJS) $(patsubst src/llvm/%.ll,$(BUILD_DIR)/llvm_%.o,$(PLAT_SRC))
	@mkdir -p $(BUILD_DIR)
	sed -e 's/@fwrite(/@observe_write(/g' -e 's/@aaa10_fit_plane(/@observe_plane(/g' \
	    -e 's/@aaa10_video_gradient(/@observe_gradient(/g' -e 's/@aaa10_fit_audio(/@observe_audio(/g' src/llvm/codec.ll | $(OPT) $(OPT_FLAGS) -o "$@.codec.bc"
	$(LLC) $(LLC_FLAGS) "$@.codec.bc" -o "$@.codec.o"
	$(OPT) $(OPT_FLAGS) "$<" -o "$@.bc"
	$(LLC) $(LLC_FLAGS) "$@.bc" -o "$@.o"
	$(LINKER) "$@.o" "$@.codec.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: test-rewrite
test-rewrite: $(BUILD_DIR)/test_rewrite check-checkpoint
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/rewrite.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/build"; cp "$(GALLERY_WEIGHTS)" "$$t/build/aaa10_weights.bin"; \
	(cd "$$t" && "$(abspath $(BUILD_DIR))/test_rewrite" "$(abspath $(STEREO)).gbr" "$(abspath $(STEREO)).pcm" result.aaa); \
	cmp "$$t/result.aaa" "$(GALLERY)/sample-10s_100.aaa"; \
	echo "PASS: 307 observed writes, exact model boundaries, immutable RGB and PCM training inputs, complete byte identity"

$(BUILD_DIR)/test_planes: tests/test_planes.ll $(filter-out $(BUILD_DIR)/llvm_main.o $(BUILD_DIR)/llvm_net.o,$(LLVM_OBJS)) $(MLIR_OBJS)
	$(OPT) $(OPT_FLAGS) "$<" -o "$@.bc"
	$(LLC) $(LLC_FLAGS) "$@.bc" -o "$@.o"
	$(LINKER) "$@.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: test-planes
test-planes: $(BUILD_DIR)/test_planes
	@t=$$(mktemp -d "$(BUILD_DIR)/planes.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for ((i=0;i<256;i++)); do printf '\323\033\167'; done | \
	  ffmpeg -v error -f rawvideo -pixel_format rgb24 -video_size 16x16 -i - $(NATIVE_RGB) "$$t/known"; \
	"$<" "$$t/known" "$$t/out"; cmp "$$t/known" "$$t/out"; \
	for pair in '1 0 2' '2 1 0' '0 2 1' '1 2 0' '2 0 1'; do \
	  for i in $$pair; do dd if="$$t/known" bs=256 skip=$$i count=1 2>/dev/null; done >"$$t/swap"; \
	  if "$<" "$$t/swap" "$$t/out"; then echo "Accepted plane permutation $$pair"; exit 1; fi; \
	done; echo "PASS: RGB24 to GBR, native plane slots, file order and five permutations"

$(BUILD_DIR)/test_range: tests/test_range.ll
	@mkdir -p $(BUILD_DIR)
	$(OPT) $(OPT_FLAGS) "$<" -o "$@.bc"
	$(LLC) $(LLC_FLAGS) "$@.bc" -o "$@.o"
	$(LINKER) "$@.o" -o "$@"

.PHONY: test-range
test-range: $(BUILD_DIR)/test_range
	@t=$$(mktemp -d "$(BUILD_DIR)/range.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for range in pc tv; do \
	  ffmpeg -v error -f lavfi -i "nullsrc=size=256x16:rate=1:duration=1,format=yuv420p,geq=lum=X:cb=128:cr=128,setparams=range=$$range" $(NATIVE_RGB) "$$t/$$range"; \
	done; \
	"$<" "$$t/pc" "$$t/tv"; \
	reject() { if "$<" "$$@"; then echo "Accepted damaged range witness"; exit 1; fi; }; \
	reject "$$t/tv" "$$t/tv"; reject "$$t/pc" "$$t/pc"; \
	printf '\000' | dd of="$$t/pc" bs=1 seek=12287 conv=notrunc 2>/dev/null; \
	reject "$$t/pc" "$$t/tv"; \
	echo "PASS: full and limited input ranges, both wrong mappings and last red sample"

.PHONY: metric-geometry test-geometry
metric-geometry:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	{ read -r header; n=0; while read -r clip rate kbps frames rest; do \
	  f=$$clip"_"$$rate; $(metric_geometry); n=$$((n+1)); \
	done; test $$n -gt 0; echo "Verified $$n native metric geometries"; } <results.tsv

test-geometry: metric-geometry
	@t=$$(mktemp -d "$(BUILD_DIR)/geometry.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==1 || ($$1=="video" && $$2==100)' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	log="$(GALLERY)/video_100.log"; \
	for pattern in '/Stream #0:0: Video: rawvideo/s/1920x1080/960x540/' '/Stream #1:0: Video:/s/gbrp/yuv420p/' \
	  '/Stream #0:0: Video: wrapped/s/1920x1080/1280x720/' '/Stream #0:2: Video:/d' '/^AAA12 decode:/s/300 frames/299 frames/'; do \
	  sed "$$pattern" "$$log" >"$$t/video_100.log"; \
	  if $(MAKE) metric-geometry GALLERY="$$t" >"$$t/result" 2>&1; then echo "Accepted $$pattern"; exit 1; fi; \
	  grep -q 'Invalid metric geometry' "$$t/result"; \
	done; echo "PASS: altered decoded and reference inputs, VMAF size, missing output and decoder duration"

# The JSON version describes libvmaf, not either requested scoring model.
.PHONY: metric-versions test-versions
metric-versions:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	t=$$(mktemp ./versions.XXXXXX); trap 'rm -f "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tffmpeg\tlibvmaf\tmodel_options\n' >"$$t"; \
	{ read -r header; while read -r clip rate rest; do \
	  f=$$clip"_"$$rate; \
	  awk -v c="$$clip" -v r="$$rate" 'FILENAME~/[.]log$$/ { \
	     if(/^ffmpeg version /){ff=$$3;nf++} \
	     if(/^AAA metric models: /){sub(/^AAA metric models: /,"");models=$$0;nm++}next} \
	    /^  "version": "/ {split($$0,a,"\"");lib=a[4];nl++} \
	    END{if(nf!=1 || nl!=1 || nm!=1 || ff=="" || lib=="" || models=="" || models~/[[:space:]]/)exit 1; \
	      print c "\t" r "\t" ff "\t" lib "\t" models}' "$$f.log" "$$f.json" >>"$$t"; \
	done; } <results.tsv; \
	awk -F '\t' 'NR>1 && (NF!=5 || seen[$$1,$$2]++){exit 1} END{if(NR<2)exit 1}' "$$t"; \
	test ! -d .evaluating; mv "$$t" versions.tsv

test-versions: metric-versions
	@t=$$(mktemp -d "$(BUILD_DIR)/versions.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	f=video_100; awk 'NR==1 || ($$1=="video" && $$2==100)' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	cp "$(GALLERY)/$$f.json" "$(GALLERY)/$$f.log" "$$t/"; \
	run() { $(MAKE) metric-versions GALLERY="$$t"; }; \
	run; cp "$$t/versions.tsv" "$$t/good"; \
	reject() { if run >"$$t/check" 2>&1;then exit 1;fi; cmp "$$t/good" "$$t/versions.tsv"; }; \
	grep -v '^AAA metric models:' "$(GALLERY)/$$f.log" >"$$t/$$f.log"; reject; \
	cat "$(GALLERY)/$$f.log" "$(GALLERY)/$$f.log" >"$$t/$$f.log"; reject; \
	cp "$(GALLERY)/$$f.log" "$$t/"; grep -v '"version":' "$(GALLERY)/$$f.json" >"$$t/$$f.json"; reject; \
	echo "PASS: missing model, duplicate log, missing library version and intact earlier report"

.PHONY: verify-models test-models
verify-models:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	{ read -r header; n=0; while read -r clip rate kbps frames rest; do \
	  f=$$clip"_"$$rate; $(verify_vmaf); n=$$((n+1)); \
	done; test $$n -gt 0; echo "Verified both model identities for $$n rows"; } <results.tsv

test-models: verify-models
	@t=$$(mktemp -d "$(BUILD_DIR)/models.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	f=video_100; awk 'NR==1 || ($$1=="video" && $$2==100)' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	cp "$(GALLERY)/$$f.json" "$(GALLERY)/$$f.log" "$$t/"; \
	check() { $(MAKE) verify-models GALLERY="$$t"; }; \
	reject() { if check >"$$t/check" 2>&1; then exit 1; fi; grep -q "$$1" "$$t/check"; }; \
	check; for expr in 's/0.6.1neg/0.6.1/' 's/name=vmaf/name=neg/' 's/0.6.1/0.6.2/g'; do \
	  sed "$$expr" "$(GALLERY)/$$f.log" >"$$t/$$f.log"; reject 'Unexpected VMAF models'; \
	done; cp "$(GALLERY)/$$f.log" "$$t/"; \
	for key in integer_adm2 integer_vif_scale0_egl_1 neg; do \
	  awk -v k="\"$$key\":" '$$1==k && !removed++ {next} {print}' "$(GALLERY)/$$f.json" >"$$t/$$f.json"; \
	  reject 'Invalid VMAF features'; \
	done; echo "PASS: model versions, alias changes and incomplete standard or NEG features"



# Inject observations into a test link. Production encode and decode are unchanged.
$(BUILD_DIR)/trace_groups: tests/group_trace.ll tests/model_trace.ll Makefile src/llvm/codec.ll $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS)
	@mkdir -p $(BUILD_DIR)
	{ echo 'declare void @trace_plan(i64, i64, double, double)'; \
	  echo 'declare void @trace_commit(i64, i64, i64)'; \
	  echo 'declare void @trace_retry()'; echo 'declare void @trace_frame(i64, i64, i64, i64, ptr)'; \
	  echo 'declare void @trace_model(ptr, i32)'; \
	  echo 'declare void @trace_norm(ptr, i64, i32)'; \
	  sed -e '/^  call void @aaa10_video_step/i\
  call void @trace_norm(ptr %wt, i64 %fidx, i32 0)' \
	    -e '/^  call void @aaa10_video_step/a\
  call void @trace_norm(ptr %wt, i64 %fidx, i32 1)' \
	    -e '/^rewrite_model:$$/a\
  call void @trace_model(ptr %wt, i32 0)' \
	    -e '/^calibrate:$$/a\
  call void @trace_model(ptr %wt, i32 1)' \
	    -e '/^  call void @aaa10_finish_synthesis/a\
  call void @trace_model(ptr %wt, i32 2)' \
	    -e '/^  call void @cross_prepare(ptr %ctx, ptr %wt, i1 true, i1 false)/a\
  call void @trace_model(ptr %wt, i32 3)' \
	    -e '/^  %retry_bytes = call i64 @aaa_encode_frame/a\
  call void @trace_retry()' \
	    -e '/^  %stored = icmp eq i64 %wf, %fbytes/i\
  call void @trace_frame(i64 %fidx, i64 %ik64, i64 %initial_bytes, i64 %fbytes, ptr %out_buf)' \
	    -e '/^  %allowance = fmul double %group_bytes, %fraction/a\
  call void @trace_plan(i64 %fidx, i64 %span, double %group_bytes, double %allowance)' \
	    -e '/^commit_frame:$$/a\
  call void @trace_commit(i64 %fidx, i64 %frame_count, i64 %fbytes)' src/llvm/codec.ll; \
	} | $(OPT) $(OPT_FLAGS) -o "$@.codec.bc"
	$(LLC) $(LLC_FLAGS) "$@.codec.bc" -o "$@.codec.o"
	$(OPT) $(OPT_FLAGS) "$<" -o "$@.bc"
	$(LLC) $(LLC_FLAGS) "$@.bc" -o "$@.o"
	$(OPT) $(OPT_FLAGS) tests/model_trace.ll -o "$@.model.bc"
	$(LLC) $(LLC_FLAGS) "$@.model.bc" -o "$@.model.o"
	$(LINKER) "$@.o" "$@.model.o" "$@.codec.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

TRACE_DIR ?= $(BUILD_DIR)/trace
.PHONY: trace-groups
trace-groups: $(BUILD_DIR)/trace_groups check-checkpoint
	@export LC_ALL=C; mkdir -p "$(TRACE_DIR)"; t=$$(mktemp -d "$(TRACE_DIR)/run.XXXXXX"); \
	trap 'rm -rf "$$t"' EXIT; mkdir "$$t/build"; cp "$(GALLERY_WEIGHTS)" "$$t/build/aaa10_weights.bin"; \
	printf 'clip\trate\tstart\tplanned_frames\tactual_frames\tplanned_bytes\tkey_limit\tkey_bytes\tjoint_bytes\toverspend\n' >"$$t/groups"; \
	printf 'clip\trate\tframe\tphase\tbase_l2\tkan_l2\n' >"$$t/norms"; \
	printf 'clip\trate\tstage\tslot\tbefore_f32_bits\tafter_f32_bits\n' >"$$t/model"; \
	printf 'clip\trate\tframe\tkey\tretries\tinitial_bytes\taccepted_bytes\tq12\n' >"$$t/retries"; \
	for rate in $(RATES); do for c in $(CLIPS); do \
	  w=1920; h=1080; n=300; src="$(abspath $(MEDIA))/$$c"; \
	  case $$c in video) set -- "$$src.pcm" 48000 2;; sample-10s) n=303; set -- "$$src.pcm" 44100 2;; \
	    sample-10s-2160p) w=3840; h=2160; set -- "$$src.pcm" 44100 1;; Big_Buck_Bunny_1080_10s_5MB) set --;; *) exit 1;; esac; \
	  (cd "$$t" && "$(abspath $<)" encode-cbr "$$src.gbr" run.aaa $$w $$h 30 $$rate 3 "$$@" >log); \
	  cmp "$$t/run.aaa" "$(GALLERY)/$$c"_"$$rate.aaa"; \
	  awk -v c="$$c" -v r="$$rate" -v n="$$n" 'BEGIN{OFS="\t"} \
	     function valid(x){return x~/^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$$/ && x+0<1e100} \
	     $$1=="NORMS"{if(NF!=5 || $$2!=7+15*int(i/2) || $$3!=i%2 || !valid($$4) || !valid($$5))exit 1; \
	       print c,r,$$2,($$3?"after":"before"),$$4,$$5;i++} \
	     END{if(i!=2*int((n+7)/15))exit 1}' "$$t/log" >>"$$t/norms"; \
	  dd if="$$t/run.aaa" bs=32 skip=1 count=512 2>/dev/null | cmp - "$$t/sealed.bin"; rm "$$t/sealed.bin"; \
	  awk 'BEGIN{OFS="\t"} $$1=="MODEL"{if(NF!=5 || $$2<1 || $$2>3 || $$2<last || $$3>=4096 || \
	      seen[$$2,$$3]++ || length($$4)!=8 || length($$5)!=8 || ("x" $$4)==("x" $$5) || \
	      ($$3 in prev && ("x" prev[$$3])!=("x" $$4)))exit 1;last=$$2;prev[$$3]=$$5; \
	      print c,r,$$2,$$3,$$4,$$5}' c="$$c" r="$$rate" "$$t/log" >>"$$t/model"; \
	  awk -v c="$$c" -v r="$$rate" -v n="$$n" -v bytes="$$(wc -c <"$$t/run.aaa")" \
	    'BEGIN{OFS="\t"} $$1=="RETRY"{if(NF!=7 || $$2!=i++ || $$3!~/^[01]$$/ || $$4!~/^[0-9]+$$/ || \
	       ($$3 && $$4) || (!$$4 && $$5!=$$6) || $$5<=0 || $$6<=0 || $$7<1 || $$7>65535)exit 1; \
	       total+=$$6;print c,r,$$2,$$3,$$4,$$5,$$6,$$7} \
	     END{if(i!=n || total+16416!=bytes)exit 1}' "$$t/log" >>"$$t/retries"; \
	  awk -v c="$$c" -v r="$$rate" -v n="$$n" -v bytes="$$(wc -c <"$$t/run.aaa")" \
	    'BEGIN{OFS="\t";net=r*125/30-16416/n;if(net<40)net=40} \
	     $$1=="GROUP" {if(NF!=9 || $$2!=start || $$3<=0 || $$4<$$3 || $$6<=0 || $$6>$$5 || $$7<=0 || $$7>$$8 || \
	       ($$5-net*$$3)^2>1e-10 || ($$9+$$5-$$8)^2>1e-10)exit 1; \
	       start+=$$4;total+=$$8;print c,r,$$2,$$3,$$4,$$5,$$6,$$7,$$8,$$9} \
	     END{if(start!=n || total+16416!=bytes)exit 1}' "$$t/log" >>"$$t/groups"; \
	done; done; test "$$(wc -l <"$$t/groups")" -gt 1; mv "$$t/norms" "$(TRACE_DIR)/norms.tsv"; mv "$$t/model" "$(TRACE_DIR)/model.tsv"; mv "$$t/retries" "$(TRACE_DIR)/retries.tsv"; mv "$$t/groups" "$(TRACE_DIR)/groups.tsv"

# Independently parse the serialized frame lengths and accepted quantizers.
.PHONY: verify-retries
verify-retries: packet-audit
	@awk -F '\t' 'FNR==1{next} {k=$$1 SUBSEP $$2; i=k SUBSEP $$3} \
	   NR==FNR{key[i]=$$5;bytes[i]=$$4;q[i]=$$6;frames[k]++;next} \
	   {if(NF!=8 || $$3!=n[k]++ || !(i in bytes) || $$4!=key[i] || $$7!=bytes[i] || $$8!=q[i] || \
	      $$5!~/^[0-9]+$$/ || ($$4 && $$5) || (!$$5 && $$6!=$$7))exit 1; \
	      count++; retried+=($$5>0); extra+=$$5} \
	   END{if(!count)exit 1;for(k in n)if(frames[k]!=n[k])exit 1; \
	     print count,"packets,",retried+0,"retried,",extra+0,"extra attempts"}' \
	   "$(GALLERY)/packet-trace.tsv" "$(TRACE_DIR)/retries.tsv"

# Reconcile the original plan with serialized packet boundaries, including
# the outstanding debt before a short tail was absorbed into the last group.
.PHONY: tail-debt test-tail-debt
tail-debt:
	@export LC_ALL=C; test ! -d "$(GALLERY)/.evaluating"; \
	t=$$(mktemp "$(TRACE_DIR)/tails.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	awk -F '\t' 'function fail(){print "Inconsistent group evidence",FILENAME,FNR >"/dev/stderr";bad=1;exit 1} \
	 function emit(k,  extra,change,end){ \
	   if(stop[k]!=n[k] || !n[k])fail(); extra=actual[k]-planned[k]; \
	   change=cost[k]-limit[k]-extra*unit[k];end=carry[k]+change; \
	   if((end-debt[k,n[k]-1])^2>0.000002)fail(); \
	   printf "%s\t%s\t%d\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\n",clip[k],rate[k],first[k],planned[k],actual[k],carry[k],extra*unit[k],change,end} \
	 BEGIN{print "clip\ttarget_kbps\tlast_reset\tplanned_frames\tactual_frames\tentry_debt\tadditional_budget\tgroup_change\tend_debt"} \
	 FNR==1{if(NF!=(NR==1?9:10) || $$1!="clip")fail();next} \
	 {k=$$1 SUBSEP $$2} \
	 NR==FNR{if(NF!=9 || $$3!=n[k]++ || $$4!~/^[1-9][0-9]*$$/ || $$9!~/^-?[0-9]+[.][0-9]+$$/)fail(); \
	   debt[k,$$3]=$$9;size[k,$$3]=$$4;reset[k,$$3]=$$5;next} \
	 {if(NF!=10 || $$3!~/^[0-9]+$$/ || $$4!~/^[1-9][0-9]*$$/ || $$5!~/^[1-9][0-9]*$$/ || $$3!=stop[k]+0 || $$4<1 || $$5<$$4 || $$3+$$5>n[k] || $$8!=size[k,$$3] || !reset[k,$$3])fail(); \
	  if(!(k in clip)){order[++m]=k;clip[k]=$$1;rate[k]=$$2;unit[k]=$$2*125/30-16416/n[k]} \
	  if(($$6-unit[k]*$$4)^2>1e-10 || ($$9-$$6-$$10)^2>1e-10)fail(); \
	  sum=0;for(i=$$3;i<$$3+$$5;i++){if(i>$$3 && reset[k,i])fail();sum+=size[k,i]} \
	  if(sum!=$$9)fail();stop[k]=i;first[k]=$$3;planned[k]=$$4;actual[k]=$$5; \
	  carry[k]=spent[k]-$$3*unit[k];spent[k]+=sum;cost[k]=sum;limit[k]=$$6; \
	  if($$3 && (carry[k]-debt[k,$$3-1])^2>0.000001)fail()} \
	 END{if(bad || !m)exit 1;for(j=1;j<=m;j++)emit(order[j])}' \
	  "$(GALLERY)/packet-trace.tsv" "$(TRACE_DIR)/groups.tsv" >"$$t"; \
	mv "$$t" "$(TRACE_DIR)/tail-debt.tsv"

test-tail-debt: tail-debt
	@t=$$(mktemp -d "$(BUILD_DIR)/tail.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(TRACE_DIR)/groups.tsv" "$$t/clean"; \
	run() { $(MAKE) tail-debt TRACE_DIR="$$t"; }; \
	cp "$$t/clean" "$$t/groups.tsv"; run; cp "$$t/tail-debt.tsv" "$$t/good"; \
	for field in 3 4 5 6 8 9 10; do \
	  awk -v j="$$field" 'BEGIN{OFS="\t"} NR==2{$$j++} {print}' "$$t/clean" >"$$t/groups.tsv"; \
	  if run >"$$t/log" 2>&1;then exit 1;fi; grep -q 'Inconsistent' "$$t/log"; cmp "$$t/good" "$$t/tail-debt.tsv"; \
	done; echo "PASS: group offsets, spans, budget, packet sizes, debt and report preservation"

# Both sides must pay for one complete AA12 model over the same duration.
# Derive the nonpacket bytes from actual files rather than subtracting an
# assumed constant from the rounded rates in results.tsv.
.PHONY: equal-model test-equal-model
equal-model: compare-quality compare-inputs $(BUILD_DIR)/packet_audit
	@export LC_ALL=C; t=$$(mktemp -d "$(GALLERY)/cost.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for side in "$(BASELINE)" "$(GALLERY)"; do \
	  model="$$side/build/aaa10_weights.bin"; test "$$(wc -c <"$$model")" -eq 16384; \
	  hash=$$(shasum -a 256 <"$$model"|awk '{print $$1}'); \
	  awk -F '\t' -v h="$$hash" 'NR>1 && $$4!=h{exit 1}' "$$side/inputs.tsv"; \
	  { read -r header; while read -r clip rate kbps frames rest; do \
	    set --; case "$$clip" in video|sample-10s|sample-10s-2160p) set -- "$(MEDIA)/$$clip.pcm";; \
	      Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	    file="$$side/$$clip"_"$$rate.aaa"; "$(BUILD_DIR)/packet_audit" "$$file" "$$@" >"$$t/trace"; \
	    awk -v c="$$clip" -v r="$$rate" -v n="$$frames" -v bytes="$$(wc -c <"$$file")" -v rate="$$kbps" \
	      '{sum+=$$2}END{model=bytes-sum-32;if(n!=NR || model!=16384 || (bytes*0.24/n-rate)^2>1e-12)exit 1; \
	        print c,r,n,model,sum}' "$$t/trace" >>"$$t/costs"; \
	  done; } <"$$side/results.tsv"; \
	done; \
	awk 'BEGIN{OFS="\t";print "clip","target_kbps","model_bytes","model_kbps","base_packet_kbps","candidate_packet_kbps","delta_vmaf","delta_neg","delta_rgb_psnr","delta_apsnr"} \
	  {k=$$1 SUBSEP $$2} NR==FNR{if(++seen[k]==1){n[k]=$$3;m[k]=$$4;b[k]=$$5} \
	    else if(seen[k]==2 && $$3==n[k] && $$4==m[k])c[k]=$$5;else exit 1;next} \
	  FNR==1{next} {if(seen[k]!=2)exit 1;s=0.24/n[k]; \
	    print $$1,$$2,m[k],sprintf("%.6f",m[k]*s),sprintf("%.6f",b[k]*s),sprintf("%.6f",c[k]*s),$$4,$$5,$$6,$$8;delete seen[k]} \
	  END{for(k in seen)exit 1}' "$$t/costs" "$(GALLERY)/deltas.tsv" >"$$t/summary"; \
	mv "$$t/summary" "$(GALLERY)/equal-model.tsv"

test-equal-model: equal-model
	@t=$$(mktemp -d "$(BUILD_DIR)/modelcost.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==1 || ($$1=="video" && $$2==100)' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	awk 'NR==1 || $$1=="video"' "$(GALLERY)/inputs.tsv" >"$$t/inputs.tsv"; \
	mkdir "$$t/build"; cp "$(GALLERY)/build/aaa10_weights.bin" "$$t/build/"; \
	cp "$(GALLERY)/video_100.aaa" "$$t/video_100.aaa"; \
	run() { $(MAKE) equal-model BASELINE="$$t" GALLERY="$$t" BASELINE_SHA256=; }; \
	run; awk 'NR==2{if($$3!=16384 || $$4!=13.1072 || $$5!=$$6 || $$7!=0 || $$8!=0)exit 1}END{if(NR!=2)exit 1}' "$$t/equal-model.tsv"; \
	cp "$$t/equal-model.tsv" "$$t/good"; \
	reject() { if run >"$$t/check" 2>&1;then exit 1;fi; cmp "$$t/good" "$$t/equal-model.tsv"; }; \
	printf '\000' >>"$$t/build/aaa10_weights.bin"; reject; cp "$(GALLERY)/build/aaa10_weights.bin" "$$t/build/"; \
	{ head -c16416 "$(GALLERY)/video_100.aaa"; printf '\000'; tail -c+16417 "$(GALLERY)/video_100.aaa"; } >"$$t/video_100.aaa"; reject; \
	cp "$(GALLERY)/video_100.aaa" "$$t/video_100.aaa"; \
	awk 'BEGIN{OFS="\t"}NR==2{$$3=1}{print}' "$$t/results.tsv" >"$$t/changed"; mv "$$t/changed" "$$t/results.tsv"; reject; \
	echo "PASS: verified AA12 overhead, identity, inserted byte and forged rate"

.PHONY: test-norms
test-norms: tests/test_norms.ll tests/model_trace.ll
	@mkdir -p $(BUILD_DIR)
	@t=$$(mktemp -d "$(BUILD_DIR)/norms.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for src in test_norms model_trace; do \
	  $(OPT) $(OPT_FLAGS) "tests/$$src.ll" -o "$$t/$$src.bc"; \
	  $(LLC) $(LLC_FLAGS) "$$t/$$src.bc" -o "$$t/$$src.o"; \
	done; \
	$(LINKER) "$$t"/*.o $(LINK_FLAGS) -o "$$t/test"; \
	printf 'NORMS\t7\t0\t0\t0\nNORMS\t7\t1\t5\t13\n' >"$$t/expected"; \
	"$$t/test" | cmp - "$$t/expected"; echo "PASS: base and KAN boundaries, signed norms, marker exclusion"

# Self contained table for offline comparison. No local paths or tool
# installation are needed to read the results or identify the measured bytes.
.PHONY: portable-comparison test-portable
portable-comparison: equal-model
	@export LC_ALL=C; t=$$(mktemp -d "$(GALLERY)/portable.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for side in "$(BASELINE)" "$(GALLERY)"; do \
	  { read -r header; while read -r clip rate rest; do \
	    file="$$side/$$clip"_"$$rate"; stream=$$(shasum -a 256 <"$$file.aaa" | cut -d' ' -f1); \
	    scores=$$(shasum -a 256 <"$$file.json" | cut -d' ' -f1); \
	    printf '%s\t%s\t%s\t%s\n' "$$clip" "$$rate" "$$stream" "$$scores"; \
	  done; } <"$$side/results.tsv" >>"$$t/ids"; \
	done; \
	awk -F '\t' 'BEGIN{OFS=FS} FNR==1{file++} \
	  file==1{if(FNR>1)src[$$1]=$$2 FS $$3 FS $$4;next} \
	  {k=$$1 SUBSEP $$2} \
	  file==2{if(NF!=4 || length($$3)!=64 || length($$4)!=64)exit 1;ids[k,++copies[k]]=$$3 FS $$4;next} \
	  file==3 && FNR==1{h="clip\ttarget_kbps\tframes\trgb_sha256\tpcm_sha256\tweights_sha256"; \
	    for(i=1;i<=2;i++){p=i==1?"base_":"candidate_"; h=h FS p "stream_sha256" FS p "metrics_sha256"; \
	      for(j=3;j<=18;j++)if(j!=4)h=h FS p $$j} \
	    print h FS "delta_kbps\tdelta_vmaf\tdelta_neg\tdelta_rgb_psnr\tdelta_ssim\tdelta_apsnr"; next} \
	  FNR==1{next} file==3 || file==4{if(NF!=19 || copies[k]!=2 || !($$1 in src))exit 1; \
	    row=ids[k,file-2];for(j=3;j<=18;j++)if(j!=4){if($$j!="NA" && $$j!~/^-?[0-9]+([.][0-9]+)?([Ee][+-]?[0-9]+)?$$/)exit 1;row=row FS $$j} \
	    if(file==3)pair[k]=$$1 FS $$2 FS $$4 FS src[$$1] FS row;else pair[k]=pair[k] FS row;next} \
	  file==5{if(!(k in pair) || NF!=8)exit 1;line=pair[k];for(i=3;i<=8;i++)line=line FS $$i; \
	    print line;delete pair[k];n++} END{if(!n || file!=5)exit 1;for(k in pair)exit 1}' \
	  "$(GALLERY)/inputs.tsv" "$$t/ids" "$(BASELINE)/results.tsv" "$(GALLERY)/results.tsv" "$(GALLERY)/deltas.tsv" >"$$t/rows"; \
	{ head -1 "$$t/rows"; tail -n+2 "$$t/rows" | sort -k2,2n -k1,1; } >"$$t/report"; \
	mv "$$t/report" "$(GALLERY)/comparison.tsv"

test-portable: portable-comparison
	@awk -F '\t' 'FNR==1{f++;if(f==2){if(NF!=46)exit 1;for(j=1;j<=NF;j++){if($$j in col)exit 1;col[$$j]=j}}next} \
	  f==1{base[$$1,$$2]=$$5;next} \
	  {if(NF!=46 || $$0~/\// || $$2<last || $$9!=($$9+0) || $$10!=base[$$1,$$2])exit 1;last=$$2; \
	   for(j=1;j<=4;j++){m=j==1?"vmaf":j==2?"neg":j==3?"rgb_psnr":"apsnr"; \
	     a=$$col["base_" m];b=$$col["candidate_" m];d=$$col["delta_" m]; \
	     if(a=="NA" ? (b!="NA" || d!="NA") : ((b-a-d)^2>1e-12))exit 1} \
	   delete base[$$1,$$2];n++}END{for(k in base)exit 1;if(!n)exit 1}' \
	  "$(BASELINE)/results.tsv" "$(GALLERY)/comparison.tsv"; \
	echo "PASS: unique columns, source pairing, bitrate order, quality deltas and missing PCM"

# Record a research decision separately from roadmap verification.
export EXPERIMENT_ID SELECTION SELECTION_REASON
.PHONY: record-selection verify-selection test-selection
record-selection verify-selection: portable-comparison
	@if test "$@" = record-selection && test "$$SELECTION" = accept; then \
	  $(MAKE) release-coverage && $(MAKE) release-coverage GALLERY="$(BASELINE)"; fi
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	[[ "$$EXPERIMENT_ID" =~ ^A(0[0-9]{3}|1000)$$ && "$$EXPERIMENT_ID" != A0000 ]] || exit 1; \
	case "$$SELECTION" in accept|reject|defer) :;; *) exit 1;; esac; \
	[[ "$$SELECTION_REASON" =~ ^[[:print:]]*[^[:space:][:cntrl:]][[:print:]]*$$ ]] || exit 1; \
	t=$$(mktemp ./decision.XXXXXX); trap 'rm -f "$$t"' EXIT; \
	hash=$$(shasum -a 256 <comparison.tsv | cut -d' ' -f1); \
	{ printf 'experiment\tdecision\tcomparison_sha256\treason\n%s\t%s\t%s\t%s\n' "$$EXPERIMENT_ID" "$$SELECTION" "$$hash" "$$SELECTION_REASON"; \
	  awk -F '\t' 'BEGIN{OFS=FS;print "kbps","clips","mean_delta_vmaf","mean_delta_neg","min_delta_apsnr","worst_rate_error_pct"} \
	    NR>1{r=$$2;if(NF!=46 || r!~/^(100|250|3000|10000)$$/ || seen[r,$$1]++)exit 1; \
	      v[r]+=$$42;g[r]+=$$43;n[r]++;if($$46!="NA"){if(!a[r] || $$46<low[r])low[r]=$$46;a[r]++} \
	      for(i=9;i<=26;i+=17){e=100*($$i/r-1);if(e<0)e=-e;if(e>worst[r])worst[r]=e}} \
	    END{split("100 250 3000 10000",rates," ");for(j=1;j<=4;j++){r=rates[j];if(n[r]!=4 || a[r]!=3)exit 1; \
	      printf "%d\t%d\t%.8f\t%.8f\t%.8f\t%.6f\n",r,n[r],v[r]/4,g[r]/4,low[r],worst[r]+0}}' comparison.tsv; \
	} >"$$t"; \
	if test "$@" = record-selection; then test ! -e selection.tsv; ln "$$t" selection.tsv; else cmp "$$t" selection.tsv; fi

test-selection:
	@t=$$(mktemp -d "$(BUILD_DIR)/decision.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	ln -s "$(abspath $(GALLERY))/build" "$$t/build"; \
	for file in "$(abspath $(GALLERY))"/*.aaa "$(abspath $(GALLERY))"/*.json "$(abspath $(GALLERY))/inputs.tsv"; do ln -s "$$file" "$$t/"; done; \
	cp "$(GALLERY)/results.tsv" "$$t/"; \
	run() { local goal=$$1; shift; $(MAKE) "$$goal" GALLERY="$$t" EXPERIMENT_ID=A0034 SELECTION=defer SELECTION_REASON="Test only" "$$@" >"$$t/log" 2>&1; }; \
	reject() { if run "$$@"; then exit 1; fi; }; \
	reject record-selection EXPERIMENT_ID=A1001; reject record-selection SELECTION=bad; reject record-selection SELECTION_REASON=; \
	run record-selection; run verify-selection; cp "$$t/selection.tsv" "$$t/saved"; \
	reject record-selection; reject verify-selection SELECTION=accept; reject verify-selection SELECTION_REASON=changed; \
	awk 'BEGIN{OFS="\t"} NR==2{$$5+=1}{print}' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	reject verify-selection; cmp "$$t/selection.tsv" "$$t/saved"; echo "PASS: validated selection, overwrite protection, changed choice, reason and evidence"

# Explicit corpus roles. Absence from training never implies a holdout.
TRAIN_CLIPS ?=
VALIDATION_CLIPS ?=
HELDOUT_CLIPS ?=
SPLIT_REPORT ?= $(GALLERY)/splits.tsv
export TRAIN_CLIPS VALIDATION_CLIPS HELDOUT_CLIPS
.PHONY: source-splits test-splits
source-splits:
	@export LC_ALL=C; test ! -d "$(GALLERY)/.evaluating"; \
	t=$$(mktemp "$(SPLIT_REPORT).XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	awk -F '\t' 'function bad(){print "Invalid source partition",FNR >"/dev/stderr";exit 1} \
	  function assign(list,kind,  n,i,a){n=split(list,a," ");for(i=1;i<=n;i++){if(a[i] in role)bad();role[a[i]]=kind}} \
	  function hash(s){return length(s)==64 && s~/^[0-9a-f]+$$/} \
	  BEGIN{OFS=FS;assign(ENVIRON["TRAIN_CLIPS"],"train");assign(ENVIRON["VALIDATION_CLIPS"],"validation");assign(ENVIRON["HELDOUT_CLIPS"],"heldout")} \
	  NR==1{if($$0!="clip\trgb_sha256\tpcm_sha256\tweights_sha256")bad();next} \
	  {if(NF!=4 || !($$1 in role) || seen[$$1]++ || !hash($$2) || !hash($$4) || \
	      $$1!~/^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$$/ || ($$3!="NA" && !hash($$3)) || (n && w!=$$4))bad(); \
	    w=$$4;print role[$$1],$$0;n++} END{if(!n)bad();for(c in role)if(!(c in seen))bad()}' "$(GALLERY)/inputs.tsv" >"$$t"; \
	{ printf 'role\tclip\trgb_sha256\tpcm_sha256\tweights_sha256\n'; sort -k2,2 "$$t"; } >"$$t.sorted"; \
	rm -f "$$t"; mv "$$t.sorted" "$(SPLIT_REPORT)"

test-splits:
	@t=$$(mktemp -d "$(BUILD_DIR)/splits.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) source-splits SPLIT_REPORT="$$t/result" TRAIN_CLIPS=video VALIDATION_CLIPS=sample-10s \
	  HELDOUT_CLIPS="Big_Buck_Bunny_1080_10s_5MB sample-10s-2160p" "$$@"; }; \
	run; awk '$$1=="heldout"{h++}$$1=="train"{t++}$$1=="validation"{v++}END{if(h!=2 || t!=1 || v!=1)exit 1}' "$$t/result"; \
	cp "$$t/result" "$$t/save"; \
	for wrong in "sample-10s-2160p" "video sample-10s-2160p" "Big_Buck_Bunny_1080_10s_5MB sample-10s-2160p missing";do \
	  if run HELDOUT_CLIPS="$$wrong" >"$$t/log" 2>&1; then exit 1;fi; cmp "$$t/result" "$$t/save"; \
	done; echo "PASS: three roles, absent, overlapping and unrecognized source assignments"

SPLIT_INPUTS ?= $(GALLERY)/inputs.tsv
SPLIT_MANIFEST ?=
EVALUATION_ROLE ?=
.PHONY: check-split test-split-isolation
check-split:
	@test -s "$(SPLIT_MANIFEST)" && test -s "$(SPLIT_INPUTS)" || { echo "Missing split inputs" >&2; exit 1; }; \
	awk -F '\t' -v requested="$(EVALUATION_ROLE)" 'function fail(){print "Invalid split or leaked input",FILENAME,FNR >"/dev/stderr";bad=1;exit 1} \
	  function hash(s){return length(s)==64 && s~/^[a-f0-9]+$$/} \
	  function bind(d,role){if(d=="NA")return;if(!hash(d) || ((d in roles) && roles[d]!=role))fail();roles[d]=role} \
	  BEGIN{if(requested!~/^(train|validation|heldout)$$/)fail()} \
	  FNR==1{prefix=(NR==1?"role\t":"");if($$0!=prefix "clip\trgb_sha256\tpcm_sha256\tweights_sha256")fail();next} \
	  NR==FNR{if(NF!=5 || $$1!~/^(train|validation|heldout)$$/ || $$2 in membership || !hash($$5) || \
	      (model!="" && model!=$$5) || $$3=="NA")fail(); \
	    bind($$3,$$1);bind($$4,$$1);model=$$5;membership[$$2]=$$0;next} \
	  {if(NF!=4 || selected[$$1]++ || membership[$$1]!=(requested FS $$0))fail();n++} \
	  END{if(bad || !n)exit 1; print "Verified",n,requested,"sources"}' "$(SPLIT_MANIFEST)" "$(SPLIT_INPUTS)"

test-split-isolation:
	@t=$$(mktemp -d "$(BUILD_DIR)/isolation.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) source-splits SPLIT_REPORT="$$t/clean" TRAIN_CLIPS=video VALIDATION_CLIPS=sample-10s \
	  HELDOUT_CLIPS="Big_Buck_Bunny_1080_10s_5MB sample-10s-2160p"; \
	awk 'NR==1 || $$1=="sample-10s-2160p"' "$(GALLERY)/inputs.tsv" >"$$t/selected"; \
	run() { $(MAKE) check-split SPLIT_MANIFEST="$$t/manifest" SPLIT_INPUTS="$$t/selected" EVALUATION_ROLE=heldout "$$@"; }; \
	reject() { if run "$$@" >"$$t/log" 2>&1;then exit 1;fi;grep -q 'Invalid split' "$$t/log"; }; \
	cp "$$t/clean" "$$t/manifest"; run; reject EVALUATION_ROLE=train; reject EVALUATION_ROLE=unknown; \
	reject SPLIT_INPUTS="$(GALLERY)/inputs.tsv"; \
	for field in 3 4 5;do \
	  awk -v f="$$field" 'BEGIN{OFS="\t"} $$1=="heldout" && $$4!="NA"{value=$$f} $$1=="train"{$$f=f==5?$$3:value} {print}' "$$t/clean" >"$$t/manifest"; \
	  reject; \
	done; cp "$$t/clean" "$$t/manifest"; sed '2s/[a-f0-9]\{64\}/corrupt/' "$$t/selected" >"$$t/stale"; \
	reject SPLIT_INPUTS="$$t/stale"; echo "PASS: roles, training leakage, renamed RGB or PCM, model substitution and stale inputs"

.PHONY: test-wakeup
test-wakeup: $(BUILD_DIR)/llvm_threadpool.o $(patsubst src/llvm/%.ll,$(BUILD_DIR)/llvm_%.o,$(PLAT_SRC))
	@t=$$(mktemp -d "$(BUILD_DIR)/wakeup.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/test_pool.ll -o "$$t/test.bc"; \
	$(LLC) $(LLC_FLAGS) "$$t/test.bc" -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" $^ $(LINK_FLAGS) -o "$$t/normal"; "$$t/normal"; \
	sed -E 's/(%do_park = icmp uge i32 %sp_next, )[0-9]+/\11/' src/llvm/threadpool.ll >"$$t/park.ll"; \
	grep -q '%do_park = icmp uge i32 %sp_next, 1$$' "$$t/park.ll"; \
	$(OPT) $(OPT_FLAGS) "$$t/park.ll" -o "$$t/park.bc"; \
	$(LLC) $(LLC_FLAGS) "$$t/park.bc" -o "$$t/park.o"; \
	$(LINKER) "$$t/test.o" "$$t/park.o" $(lastword $^) $(LINK_FLAGS) -o "$$t/forced"; "$$t/forced"; \
	echo "PASS: 140000 normal and forced parking dispatches"

.PHONY: test-pool-startup
test-pool-startup: $(patsubst src/llvm/%.ll,$(BUILD_DIR)/llvm_%.o,$(PLAT_SRC))
	@t=$$(mktemp -d "$(BUILD_DIR)/startup.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed -e 's/@pthread_create(/@start(/g' -e 's/@pthread_join(/@join(/g' src/llvm/threadpool.ll >"$$t/pool.ll"; \
	sed 's/@main(/@regular_main(/' tests/test_pool.ll >"$$t/jobs.ll"; \
	for src in "$$t/pool.ll" "$$t/jobs.ll" tests/test_startup.ll; do \
	  $(OPT) $(OPT_FLAGS) "$$src" -o "$$t/tmp.bc"; \
	  $(LLC) $(LLC_FLAGS) "$$t/tmp.bc" -o "$$t/$$(basename "$$src").o"; \
	done; $(LINKER) "$$t"/*.o $^ $(LINK_FLAGS) -o "$$t/test"; "$$t/test"; \
	echo "PASS: all four startup failure positions and complete startup"

# Rebuild the committed native tree, without reusing objects or touching
# the active checkout, its index, the site or a second clone's metadata.
.PHONY: test-clean-native
test-clean-native: check-checkpoint
	@mkdir -p "$(BUILD_DIR)"
	@set -euo pipefail; revision=$$(git rev-parse --verify HEAD); \
	t=$$(mktemp -d "$(abspath $(BUILD_DIR))/fresh.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	git archive "$$revision" Makefile src tests ROADMAP.md PROGRESS.md | tar -xf - -C "$$t"; \
	media="$(abspath $(MEDIA))/sample-10s"; weights="$(abspath $(GALLERY_WEIGHTS))"; \
	control="$(abspath $(GALLERY))/sample-10s_100"; \
	cmp "$$weights" "$(abspath $(GALLERY))/build/aaa10_weights.bin"; \
	(cd "$$t"; unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE; \
	  $(MAKE) native-test BUILD_DIR=build >compile.log 2>&1 || { tail -30 compile.log; exit 1; }; \
	  cp "$$weights" build/aaa10_weights.bin; \
	  build/aaa encode-cbr "$$media.gbr" test.aaa 1920 1080 30 100 3 "$$media.pcm" 44100 2; \
	  cmp test.aaa "$$control.aaa"; \
	  build/aaa decode test.aaa /dev/null 3 test.pcm >decoded; \
	  grep -Fq 'AAA12 decode: 303 frames (1920x1080)' decoded; \
	  test "$$(wc -c <test.pcm)" -eq 1802104; cmp test.pcm "$$control.pcm"); \
	echo "PASS: clean native checkout $$revision, full joint stream and exact PCM"

.PHONY: test-shutdown
test-shutdown: $(MLIR_OBJS) $(filter-out $(BUILD_DIR)/llvm_main.o,$(LLVM_OBJS))
	@t=$$(mktemp -d "$(BUILD_DIR)/shutdown.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/test_shutdown.ll -o "$$t/test.bc"; \
	$(LLC) $(LLC_FLAGS) "$$t/test.bc" -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" $^ $(LINK_FLAGS) -o "$$t/test"; "$$t/test"; \
	echo "PASS: 32 shutdown peers, shared deadline, queued feedback, EOF and repeated cleanup"

.PHONY: test-bitrate
test-bitrate: build
	@t=$$(mktemp -d "$(BUILD_DIR)/rate-args.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf preserve >"$$t/out"; \
	run() { rc=0; "$(BUILD_DIR)/aaa" encode-cbr "$(STEREO).gbr" "$$t/out" 1920 1080 30 "$$@" >"$$t/log" || rc=$$?; \
	  test $$rc = 2; grep -q 'Invalid bitrate' "$$t/log"; test "$$(cat "$$t/out")" = preserve; }; \
	run; for arg in '' 0 000 -1 +250 ' 100' '100 ' 100k 1e2 2.5 9223372036854775808 18446744073709551617; do run "$$arg"; done; \
	for rate in 00100 250 3000 10000 9223372036854775807; do \
	  rc=0; "$(BUILD_DIR)/aaa" encode-cbr "$$t/absent" "$$t/out" 1920 1080 30 "$$rate" >"$$t/log" || rc=$$?; \
	  test $$rc = 1; ! grep -q 'Invalid bitrate' "$$t/log"; done; \
	echo "PASS: missing, malformed, zero and overflowing rates, decimal boundaries and output preservation"

.PHONY: test-thread-args
test-thread-args: build
	@t=$$(mktemp -d "$(BUILD_DIR)/thread-args.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	reject() { rc=0; "$(BUILD_DIR)/aaa" "$$@" >"$$t/log" || rc=$$?; test $$rc = 2; grep -q 'Invalid thread count' "$$t/log"; }; \
	for n in '' -1 17 128 4x ' 1' 18446744073709551616; do \
	  for c in encode encode-cbr; do reject "$$c" absent "$$t/out" 1920 1080 30 8 "$$n"; done; \
	  reject decode absent "$$t/out" "$$n"; reject bench absent 1920 1080 300 8 "$$n"; \
	  reject serve 19888 absent 1920 1080 30 12 "$$n"; reject client 127.0.0.1 19888 "$$t/out" "$$n"; \
	done; test ! -e "$$t/out"; \
	for n in 0 1 16; do rc=0; "$(BUILD_DIR)/aaa" decode "$$t/absent" "$$t/out" "$$n" >"$$t/log" || rc=$$?; test $$rc = 1; done; \
	echo "PASS: 42 invalid thread options and 3 accepted boundaries"

.PHONY: test-pcm-args
test-pcm-args: build
	@t=$$(mktemp -d "$(BUILD_DIR)/pcm-args.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf preserve >"$$t/out"; \
	reject() { rc=0; "$(BUILD_DIR)/aaa" "$$@" >"$$t/log" || rc=$$?; test $$rc = 2; grep -q 'Invalid PCM layout' "$$t/log"; }; \
	all_modes() { for c in encode encode-cbr; do reject "$$c" "$(STEREO).gbr" "$$t/out" 1920 1080 30 8 1 "$$@"; done; \
	  reject serve 19888 absent 1920 1080 30 8 1 "$$@"; reject train absent 1920 1080 300 "$$t/out" "$$@"; }; \
	all_modes - 48000 2; all_modes in.pcm; all_modes in.pcm 44100; all_modes in.pcm 44100 3; \
	all_modes in.pcm 0 2; all_modes in.pcm 122881 1; all_modes in.pcm 44100hz 1; all_modes in.pcm 44100 2x; \
	reject encode-cbr absent "$$t/out" 1920 1080 0 100 1 in.pcm 44100 1; \
	for pair in '44100 1' '44100 2' '48000 2' '122880 1'; do rc=0; \
	  "$(BUILD_DIR)/aaa" encode-cbr "$$t/absent" "$$t/out" 1920 1080 30 100 1 in.pcm $$pair >"$$t/log" || rc=$$?; test $$rc = 1; done; \
	test "$$(cat "$$t/out")" = preserve; echo "PASS: native PCM layout, paired metadata, channel and sample capacity validation"

.PHONY: test-input-dimensions
test-input-dimensions: build
	@t=$$(mktemp -d "$(BUILD_DIR)/dimensions.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf preserve >"$$t/out"; \
	reject() { rc=0; "$(BUILD_DIR)/aaa" "$$@" >"$$t/log" || rc=$$?; test $$rc = 2; grep -q 'Invalid native dimensions' "$$t/log"; }; \
	for bad in 0 -8 1 1081 8200 8192px 4294967304 9223372036854775808; do \
	  reject encode absent "$$t/out" "$$bad" 1080 30; reject encode-cbr absent "$$t/out" 1920 "$$bad" 30 100; \
	  reject train absent "$$bad" 1080 300 "$$t/out"; reject bench absent 1920 "$$bad" 300; reject serve 19888 absent "$$bad" 1080 30; \
	done; for size in '8 8' '1920 1080' '3840 2160' '8192 8192'; do \
	  rc=0; "$(BUILD_DIR)/aaa" encode-cbr "$$t/absent" "$$t/out" $$size 30 100 >"$$t/log" || rc=$$?; test $$rc = 1; done; \
	test "$$(cat "$$t/out")" = preserve; echo "PASS: five native commands, grid alignment, malformed and overflowing axes"

.PHONY: test-layout
test-layout: build
	@run() { "$(BUILD_DIR)/aaa" layout "$$@"; }; \
	test "$$(run 1920 1080)" = "Native RGB gbrp, unsigned 8 bit, no padding. Green offset 0, blue offset 2073600, red offset 4147200, frame bytes 6220800."; \
	run 3840 2160 | grep -Fq 'blue offset 8294400, red offset 16588800, frame bytes 24883200.'; \
	test "$$(wc -c <$(FOURK).gbr)" -eq $$((24883200 * 300)); test "$$(wc -c <$(STEREO).gbr)" -eq $$((6220800 * 303)); \
	for args in '1920' '0 1080' '1920 1080 1'; do if run $$args >/dev/null; then exit 1; fi; done; \
	echo "PASS: native plane offsets and full 1080p and 2160p cache sizes"

# Lower bound using only unavoidable AA12 framing. A prefix may disprove
# feasibility. A prefix that fits cannot prove the remaining symbols will.
.PHONY: feasibility test-feasibility
feasibility:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	t=$$(mktemp ./feasible.XXXXXX); trap 'rm -f "$$t"' EXIT; \
	awk -F '\t' 'BEGIN{OFS=FS;print "clip","target_kbps","budget_bytes","minimum_bytes","first_impossible_after_packets","over_budget_bytes","status"} \
	  function uint(x){return x~/^[0-9]+$$/} \
	  function fail(){bad=1;exit 1} \
	  FNR==1{if($$1!="clip" || $$2!="target_kbps" || (NR==1?$$4!="frames":$$4!="bytes"))fail();next} \
	  {k=$$1 SUBSEP $$2} \
	  NR==FNR{if(NF!=19 || !uint($$2) || !uint($$4) || !$$4 || !$$2 || $$3!~/^[0-9]+[.][0-9]+$$/ || k in frames)fail(); \
	    order[++rows]=k;clip[k]=$$1;rate[k]=$$2;frames[k]=$$4;actual[k]=$$3; \
	    cap[k]=int($$2*1000*$$4/240);floor[k]=16416+20*$$4;cost[k]=16416; \
	    if(floor[k]>cap[k])first[k]=0;next} \
	  {if(NF!=9 || !(k in frames) || !uint($$3) || $$3!=seen[k]+0 || !uint($$4) || $$4<20 || ++seen[k]>frames[k])fail(); \
	    cost[k]+=$$4; if(!(k in first) && cost[k]+20*(frames[k]-seen[k])>cap[k])first[k]=seen[k]} \
	  END{if(bad || !rows)exit 1; for(i=1;i<=rows;i++){k=order[i]; \
	    if(seen[k]!=frames[k] || sprintf("%.6f",cost[k]*0.24/frames[k])!=sprintf("%.6f",actual[k]))exit 1; \
	    over=cost[k]-cap[k];state=over<=0?"fits":first[k]==0?"structural":first[k]<frames[k]?"prefix":"final"; \
	    print clip[k],rate[k],cap[k],floor[k],(over>0?first[k]:"NA"),(over>0?over:0),state}}' \
	  results.tsv packet-trace.tsv >"$$t"; mv "$$t" feasibility.tsv

test-feasibility: feasibility
	@t=$$(mktemp -d "$(BUILD_DIR)/feasibility.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) feasibility GALLERY="$$t"; }; \
	awk 'BEGIN{FS=OFS="\t"} NR==1{print;next} NR==2{for(i=1;i<=4;i++){$$1="case"i;$$2=i==1?1:2000;$$4=2; \
	  $$3=sprintf("%.6f",0.12*(i<=2?16666:16667));print}exit}' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	awk 'BEGIN{FS=OFS="\t"} NR==1{print;next} NR==2{for(i=1;i<=4;i++){$$1="case"i;$$2=i==1?1:2000; \
	  $$3=0;$$4=i==3?231:230;print;$$3=1;$$4=i==4?21:20;print}exit}' "$(GALLERY)/packet-trace.tsv" >"$$t/packet-trace.tsv"; \
	run; test "$$(tail -n +2 "$$t/feasibility.tsv" | cut -f5,6,7 | tr '\t\n' ' ')" = '0 16658 structural NA 0 fits 1 1 prefix 2 1 final '; \
	cp "$$t/feasibility.tsv" "$$t/saved"; cp "$$t/packet-trace.tsv" "$$t/base"; \
	for change in '2d' '2p' '2s/230/231/' '2s/230/19/'; do sed "$$change" "$$t/base" >"$$t/packet-trace.tsv"; \
	  if run >"$$t/log" 2>&1; then exit 1; fi; cmp "$$t/saved" "$$t/feasibility.tsv"; done; \
	echo "PASS: structural floor, exact fit, irreversible prefix, final byte, malformed and stale packet traces"

.PHONY: test-encode-command
test-encode-command: build check-checkpoint
	@export LC_ALL=C; t=$$(mktemp -d "$(abspath $(BUILD_DIR))/args.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	codec="$(abspath $(BUILD_DIR))/aaa"; mkdir -p "$$t/work space/build"; cp "$(GALLERY_WEIGHTS)" "$$t/work space/build/aaa10_weights.bin"; \
	ln -s "$(abspath $(STEREO)).gbr" "$$t/work space/a b.gbr"; ln -s "$(abspath $(STEREO)).pcm" "$$t/work space/a b.pcm"; \
	$(log_encode); expected="$(abspath $(GALLERY))/sample-10s_100.aaa"; cd "$$t/work space"; \
	record_encode "$$codec" encode-cbr "a b.gbr" test.aaa 1920 1080 30 100 3 "a b.pcm" 44100 2 >log; \
	grep -Fq 'work\ space' log; grep -Fq ' encode-cbr a\ b.gbr test.aaa 1920 1080 30 100 3 a\ b.pcm 44100 2' log; \
	cmp test.aaa "$$expected"; echo "PASS: exact encoder invocation with quoted paths, native stereo and identical stream"

# Native flags are real build inputs. Keep a stable timestamp on a no-op.
.PHONY: force-native-flags test-native-flags
force-native-flags:
$(BUILD_DIR)/native.flags: private export CFG_LOWER := $(MLIR_PASSES)
$(BUILD_DIR)/native.flags: private export CFG_OPT := $(OPT_FLAGS)
$(BUILD_DIR)/native.flags: private export CFG_SYNTH := $(SYNTH_OPT)
$(BUILD_DIR)/native.flags: private export CFG_LLC := $(LLC_FLAGS)
$(BUILD_DIR)/native.flags: private export CFG_LINK := $(LINKER) $(LINK_FLAGS)
$(BUILD_DIR)/native.flags: force-native-flags
	@mkdir -p "$(@D)"; t=$$(mktemp "$@.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	printf '%s\0' "$$CFG_LOWER" "$$CFG_OPT" "$$CFG_SYNTH" "$$CFG_LLC" "$$CFG_LINK" | shasum -a 256 | cut -d' ' -f1 >"$$t"; \
	if ! cmp -s "$$t" "$@"; then mv "$$t" "$@"; fi
$(MLIR_OBJS:.o=.ll) $(MLIR_OBJS) $(LLVM_OBJS) $(BUILD_DIR)/pcm_score: $(BUILD_DIR)/native.flags

test-native-flags:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/flagtest.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) BUILD_DIR="$$t" "$$t/native.flags" "$$@" >"$$t/log"; }; \
	run; grep -Eq '^[a-f0-9]{64}$$' "$$t/native.flags"; ln "$$t/native.flags" "$$t/ref"; \
	run; test "$$t/native.flags" -ef "$$t/ref"; \
	for k in MLIR_PASSES OPT_FLAGS SYNTH_OPT LLC_FLAGS LINK_FLAGS ARCH_CPU TARGET_TRIPLE; do \
	  run "$$k=changed"; if cmp -s "$$t/ref" "$$t/native.flags"; then exit 1; fi; done; \
	run; cmp "$$t/ref" "$$t/native.flags"; echo "PASS: seven flag changes, stable no-op and exact restoration"

# Scope the revision to native inputs so generated measurements do not
# invalidate themselves. Exported trees have a digest but no local revision.
.PHONY: native-revision test-native-revision
native-revision:
	@export LC_ALL=C; rev=unknown; state=export; \
	if top=$$(git rev-parse --show-toplevel 2>/dev/null) && test "$$top" -ef .; then \
	  rev=$$(git rev-parse --verify HEAD); \
	  changes=$$(git status --porcelain=v1 --untracked-files=all -- Makefile src tests); \
	  if test -n "$$changes"; then state=dirty; else state=clean; fi; \
	fi; \
	digest=$$({ printf 'Makefile\0'; find src tests -type f -print0; } | \
	  while IFS= read -r -d '' path; do h=$$(shasum -a 256 <"$$path" | cut -d' ' -f1); printf '%s  %q\n' "$$h" "$$path"; done | \
	  sort | shasum -a 256 | cut -d' ' -f1); \
	printf 'AAA native source: %s %s %s\n' "$$rev" "$$state" "$$digest"

test-native-revision:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(abspath $(BUILD_DIR))/revision.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	unset GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE; cp Makefile "$$t"; cd "$$t"; mkdir src tests; \
	probe() { $(MAKE) --no-print-directory -s native-revision; }; \
	probe | grep -q 'unknown export'; git init -q; echo '; source' >src/x.ll; git add Makefile src; \
	git -c user.name=Fixture -c user.email=test@example.invalid commit -qm base; \
	probe >clean; grep -q ' clean ' clean; echo unrelated >note; probe | cmp - clean; \
	echo '; changed' >>src/x.ll; probe >edit; grep -q ' dirty ' edit; git add src; probe | cmp - edit; \
	git reset -q HEAD src; git checkout -q -- src; echo '; new' >tests/new.ll; probe >new; grep -q ' dirty ' new; \
	test "$$(awk '{print $$NF}' clean edit new | sort -u | wc -l)" = 3; \
	echo "PASS: exported, clean, unrelated, tracked, staged and untracked source changes"

.PHONY: audit-executables test-executables
audit-executables:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	t=$$(mktemp ./executables.XXXXXX); trap 'rm -f "$$t"' EXIT; \
	awk -F '\t' 'BEGIN{OFS=FS; print "clip","target_kbps","codec_sha256","status"} \
	  NR==1{if($$1!="clip" || $$2!="target_kbps")exit 1; next} \
	  {if($$1!~/^[a-zA-Z0-9_-]+$$/ || $$2!~/^[1-9][0-9]*$$/ || seen[$$1,$$2]++)exit 1; \
	   file=$$1"_"$$2".log"; n=0; while((rc=getline line <file)>0){ \
	     if(line~/^Mixed codec executables/)exit 1; \
	     if(line~/^AAA codec sha256: /){sub(/^AAA codec sha256: /,"",line); h=line;n++}}close(file); \
	   if(rc<0 || n!=1 || length(h)!=64 || h!~/^[0-9a-f]+$$/)exit 1; \
	   if(NR==2)ref=h;print $$1,$$2,h,(h==ref?"same":"mixed")}' results.tsv >"$$t"; \
	test "$$(wc -l <"$$t")" -gt 1; mv "$$t" executables.tsv; \
	if grep -q 'mixed$$' executables.tsv; then echo "Mixed codec executables" >&2; exit 1; fi

test-executables: build
	@t=$$(mktemp -d "$(abspath $(BUILD_DIR))/binaries.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(executable_identity); codec="$$t/codec"; cp "$(BUILD_DIR)/aaa" "$$codec"; expected_codec=$$(identify); f="$$t/check"; check_identity; \
	printf x >>"$$codec"; if (check_identity) 2>"$$t/log"; then exit 1; fi; grep -q 'Mixed codec' "$$f.log"; \
	printf 'clip\ttarget_kbps\nvideo\t100\nvideo\t250\n' >"$$t/results.tsv"; \
	printf 'AAA codec sha256: %s\n' "$$expected_codec" >"$$t/video_100.log"; cp "$$t/video_100.log" "$$t/video_250.log"; \
	run() { $(MAKE) audit-executables GALLERY="$$t" >"$$t/log" 2>&1; }; run; \
	printf 'AAA codec sha256: %s\n' "$$(identify)" >"$$t/video_250.log"; \
	if run; then exit 1; fi; grep -q 'mixed$$' "$$t/executables.tsv"; \
	cat "$$t/video_100.log" >>"$$t/video_250.log"; if run; then exit 1; fi; \
	rm "$$t/video_250.log"; if run; then exit 1; fi; echo "PASS: changed executable and mixed, duplicate or missing row identities"

# Choose events using reference motion alone, independent of decoded scores.
.PHONY: scene-loss test-scene-loss
scene-loss:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	t=$$(mktemp -d ./scene.XXXXXX); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tframe\tkind\tmotion\tpre_vmaf\tpre_neg\tonset_vmaf_change\tonset_neg_change\tpost5_vmaf_change\tpost5_neg_change\n' >"$$t/table"; \
	awk -F '\t' 'NR==1{next} {if(NF!=19 || $$1!~/^[a-zA-Z0-9_-]+$$/ || $$2!~/^[1-9][0-9]*$$/ || \
	   $$4!~/^[1-9][0-9]*$$/ || $$4<10 || seen[$$1,$$2]++)exit 1;print $$1,$$2,$$4}END{if(NR<2)exit 1}' results.tsv >"$$t/keys"; \
	while read -r c r n; do \
	  awk -v c="$$c" -v r="$$r" -v n="$$n" -v motion="$$t/current" \
	    'function fail(){bad=1;exit 1} function number(v){sub(/,$$/,"",v);if(v!~/^[0-9]+([.][0-9]+)?$$/ || v+0>255)fail();return v+0} \
	     function show(i,kind, j,a,b,x,y){for(j=0;j<5;j++){a+=v[i-1-j];b+=g[i-1-j];x+=v[i+j];y+=g[i+j]} \
	       printf "%s\t%s\t%d\t%s\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n",c,r,i,kind,m[i],a/5,b/5,v[i]-a/5,g[i]-b/5,(x-a)/5,(y-b)/5} \
	     /"pooled_metrics":/{pool=1;exit} \
	     /"frameNum":/{i=$$2;sub(/,$$/,"",i);if(i!~/^[0-9]+$$/ || i!=rows++)fail();next} \
	     /"VMAF_integer_feature_motion_sad_score":/{if(!rows || sm[i]++)fail();m[i]=number($$2);printf "%.6f\n",m[i] >motion} \
	     /"vmaf":/{if(!rows || sv[i]++)fail();v[i]=number($$2)} \
	     /"neg":/{if(!rows || sg[i]++)fail();g[i]=number($$2)} \
	     END{if(bad || !pool || rows!=n)exit 1;for(i=0;i<n;i++)if(!sm[i] || !sv[i] || !sg[i])exit 1; \
	       for(i=5;i<=n-5;i++){if(!best || m[i]>m[best])best=i; \
	         if(m[i]>=12 && m[i]>3*m[i-1] && m[i]>3*m[i+1]){show(i,"candidate");hits++}} \
	       if(!hits)show(best,"peak")}' "$$c"_"$$r.json" >>"$$t/table"; \
	  if test -f "$$t/$$c.motion"; then cmp "$$t/current" "$$t/$$c.motion"; else mv "$$t/current" "$$t/$$c.motion"; fi; \
	done <"$$t/keys"; mv "$$t/table" scene-loss.tsv

test-scene-loss: scene-loss
	@t=$$(mktemp -d "$(BUILD_DIR)/scene.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==1 || ($$1=="video" && ($$2==100 || $$2==250))' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	run() { $(MAKE) scene-loss GALLERY="$$t" >"$$t/log" 2>&1; }; \
	for r in 100 250; do awk '/"frameNum":/{f=$$2+0} /"pooled_metrics":/{stop=1} \
	  !stop && /"VMAF_integer_feature_motion_sad_score":/{$$2=(f==100?40:1)","} \
	  !stop && /"vmaf":/{$$2=(f==100?10:60)","} !stop && /"neg":/{$$2=(f==100?5:45)","}{print}' \
	  "$(GALLERY)/video_$$r.json" >"$$t/video_$$r.json"; done; run; \
	awk 'NR>1 && ($$3!=100 || $$4!="candidate" || $$8!=-50 || $$9!=-40 || $$10!=-10 || $$11!=-8){exit 1}END{if(NR!=3)exit 1}' "$$t/scene-loss.tsv"; \
	cp "$$t/scene-loss.tsv" "$$t/good"; cp "$$t/video_250.json" "$$t/ref"; \
	for change in '/motion_sad_score/d' '/motion_sad_score/s/40,/41,/' '/"neg":/p' '/"vmaf":/d'; do \
	  sed "$$change" "$$t/ref" >"$$t/video_250.json"; if run; then exit 1; fi; cmp "$$t/good" "$$t/scene-loss.tsv"; done; \
	echo "PASS: planted cut, onset, five frame recovery, mismatched references and invalid scores"

# Physical rates including all stream overhead. Adapters for other codecs
# supply the same five fields, using one whole file per source and target.
RATE_LIMIT_BP ?= 100
RATE_REFERENCE ?= $(BASELINE)/wire.tsv
RATE_TRIAL ?= $(GALLERY)/wire.tsv
.PHONY: wire-rates rate-tolerance require-rate-match test-rate-tolerance
wire-rates:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	t=$$(mktemp ./wire.XXXXXX); trap 'rm -f "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tbytes\tduration_num\tduration_den\n' >"$$t"; \
	{ read -r header; while read -r clip rate actual frames rest; do \
	  [[ "$$clip" =~ ^[a-zA-Z0-9_-]+$$ && "$$rate" =~ ^[1-9][0-9]*$$ && "$$frames" =~ ^[1-9][0-9]*$$ ]]; \
	  bytes=$$(wc -c <"$$clip"_"$$rate.aaa" | tr -d ' '); \
	  awk -v n="$$frames" -v b="$$bytes" -v a="$$actual" 'BEGIN{if(!b || sprintf("%.6f",b*0.24/n)!=a)exit 1}'; \
	  printf '%s\t%s\t%s\t%s\t30\n' "$$clip" "$$rate" "$$bytes" "$$frames" >>"$$t"; \
	done; } <results.tsv; test "$$(wc -l <"$$t")" -gt 1; mv "$$t" wire.tsv

rate-tolerance:
	@export LC_ALL=C; test ! -d "$(GALLERY)/.evaluating"; test ! -d "$(BASELINE)/.evaluating"; \
	t=$$(mktemp "$(GALLERY)/match.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	awk -F '\t' -v bp="$(RATE_LIMIT_BP)" \
	  'function fail(){bad=1;exit 1}function abs(x){return x<0?-x:x} \
	   BEGIN{OFS=FS;if(bp!~/^[0-9]+$$/ || bp>10000)fail();print "clip","target_kbps","control_kbps","trial_kbps","pair_gap_bp","limit_bp","status"} \
	   FNR==1{if($$0!="clip\ttarget_kbps\tbytes\tduration_num\tduration_den")fail();side++;next} \
	   {if(NF!=5 || $$1!~/^[a-zA-Z0-9_-]+$$/)fail();for(i=2;i<=5;i++)if($$i!~/^[1-9][0-9]*$$/ || length($$i)>12)fail(); \
	    k=$$1 SUBSEP $$2; r=$$3*8*$$5/(1000*$$4); \
	    if(side==1){if(k in a)fail();a[k]=r;n[k]=$$4;d[k]=$$5;next} \
	    if(!(k in a) || n[k]*$$5!=d[k]*$$4)fail();b=a[k];delete a[k]; \
	    gap=abs(b-r)*10000/$$2;l=abs(b-$$2)*10000/$$2;h=abs(r-$$2)*10000/$$2; \
	    status=(l>bp+1e-8 || h>bp+1e-8?"off_target":gap>bp+1e-8?"apart":"match"); \
	    printf "%s\t%d\t%.6f\t%.6f\t%.6f\t%d\t%s\n",$$1,$$2,b,r,gap,bp,status;rows++} \
	   END{if(bad || side!=2 || !rows)exit 1;for(k in a)exit 1}' "$(RATE_REFERENCE)" "$(RATE_TRIAL)" >"$$t"; \
	mv "$$t" "$(GALLERY)/rate-tolerance.tsv"

require-rate-match: rate-tolerance
	@awk 'NR>1 && $$7!="match"{print "Rate mismatch",$$0;bad=1}END{exit bad}' "$(GALLERY)/rate-tolerance.tsv"

test-rate-tolerance:
	@t=$$(mktemp -d "$(BUILD_DIR)/rates.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tbytes\tduration_num\tduration_den\nvideo\t100\t125000\t10\t1\n' >"$$t/a"; \
	run() { $(MAKE) require-rate-match RATE_LIMIT_BP=100 GALLERY="$$t" RATE_REFERENCE="$$t/a" RATE_TRIAL="$$t/b" "$$@" >"$$t/log" 2>&1; }; \
	sed 's/125000/126250/' "$$t/a" >"$$t/b"; run; \
	sed -i.bak 's/125000/123750/' "$$t/a"; if run;then exit 1;fi; grep -q 'apart$$' "$$t/rate-tolerance.tsv"; \
	sed 's/126250/126251/' "$$t/b" >"$$t/c"; if run RATE_TRIAL="$$t/c";then exit 1;fi; grep -q 'off_target$$' "$$t/rate-tolerance.tsv"; \
	cp "$$t/rate-tolerance.tsv" "$$t/saved"; \
	for change in '2d' '2p' 's/video/absent/' 's/10	1$$/11	1/' 's/126250/0/'; do \
	  sed "$$change" "$$t/b" >"$$t/c"; if run RATE_TRIAL="$$t/c"; then exit 1; fi; cmp "$$t/saved" "$$t/rate-tolerance.tsv"; done; \
	echo "PASS: exact tolerance, opposite extremes, one extra byte, unmatched durations and invalid manifests"

# Use actual observed pairs only. No interpolation or averaging over
# unavailable matches. Accept different encoder identities on common media.
.PHONY: measured-neg test-measured-neg
measured-neg: rate-tolerance
	@export LC_ALL=C; t=$$(mktemp -d "$(abspath $(BUILD_DIR))/observed.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for side in base trial; do \
	  dir="$(abspath $(BASELINE))"; if test "$$side" = trial;then dir="$(abspath $(GALLERY))";fi; \
	  (cd "$$dir"; test ! -d .evaluating; \
	    awk -F '\t' 'function hash(x){return length(x)==64 && x~/^[a-f0-9]+$$/} \
	      NR>1{if(NF!=4 || !hash($$2) || ($$3!="NA" && !hash($$3)) || seen[$$1]++)exit 1;print $$1,$$2,$$3}' inputs.tsv | sort >"$$t/$$side.ids"; \
	    awk 'NR==FNR{src[$$1]=1;next} FNR>1{if(!($$1 in src) || $$1!~/^[a-zA-Z0-9_-]+$$/ || $$2!~/^[1-9][0-9]*$$/ || \
	      $$3!~/^[0-9]+([.][0-9]+)?$$/ || $$4!~/^[1-9][0-9]*$$/ || $$6!~/^[0-9]+([.][0-9]+)?$$/ || seen[$$1,$$2]++)exit 1; \
	      print $$1,$$2,$$3,$$4,$$6;rows++}END{if(!rows)exit 1}' "$$t/$$side.ids" results.tsv >"$$t/$$side.keys"; \
	    while read -r c r kb frames mean;do f=$$c"_"$$r; $(verify_vmaf); \
	      awk -v n="$$frames" -v a="$$mean" 'function fail(){bad=1;exit 1} \
	        /"pooled_metrics":/{exit} /"frameNum":/{sub(/,$$/,"",$$2);if($$2!~/^[0-9]+$$/ || $$2!=i++)fail()} \
	        /"neg":/{sub(/,$$/,"",$$2);if(++j!=i || $$2!~/^[0-9]+([.][0-9]+)?$$/ || $$2>100)fail();print $$2;s+=$$2} \
	        END{if(bad || j!=n || s/n-a>0.0000011 || a-s/n>0.0000011)exit 1}' "$$f.json" >"$$t/$$side.$$f"; \
	    done <"$$t/$$side.keys"); \
	done; cmp "$$t/base.ids" "$$t/trial.ids"; \
	awk 'FNR==1{side++} side<3{k=$$1 SUBSEP $$2;kb[side,k]=$$3;n[side,k]=$$4;next} \
	  FNR>1{k=$$1 SUBSEP $$2;if(!( (1 SUBSEP k) in kb) || !((2 SUBSEP k) in kb) || n[1,k]!=n[2,k] || \
	    sprintf("%.6f",kb[1,k])!=$$3 || sprintf("%.6f",kb[2,k])!=$$4)exit 1; \
	    delete kb[1,k];delete kb[2,k]} END{for(k in kb)exit 1}' "$$t/base.keys" "$$t/trial.keys" "$(GALLERY)/rate-tolerance.tsv"; \
	printf 'clip\ttarget_kbps\tstatus\tframes\tmean_neg_delta\tworst_delta\tworst_frame\tframes_worse\n' >"$$t/report"; \
	{ read -r header; while read -r clip rate a b gap limit status; do \
	  printf '%s\t%s\t%s\t' "$$clip" "$$rate" "$$status" >>"$$t/report"; \
	  if test "$$status" != match; then printf 'NA\tNA\tNA\tNA\tNA\n' >>"$$t/report";continue;fi; \
	  f=$$clip"_"$$rate; paste "$$t/base.$$f" "$$t/trial.$$f" | \
	    awk '{d=$$2-$$1;if(NR==1 || d<w){w=d;i=NR-1}if(d<0)bad++;s+=d} \
	      END{printf "%d\t%.8f\t%.6f\t%d\t%d\n",NR,s/NR,w,i,bad}' >>"$$t/report"; \
	done; } <"$(GALLERY)/rate-tolerance.tsv"; mv "$$t/report" "$(GALLERY)/measured-neg.tsv"

test-measured-neg: measured-neg
	@t=$$(mktemp -d "$(BUILD_DIR)/neg-pairs.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)"/*.json "$(GALLERY)"/*.log "$(GALLERY)"/{wire,inputs,results}.tsv "$$t/"; \
	run() { $(MAKE) measured-neg GALLERY="$$t" BASELINE="$(GALLERY)" >"$$t/log" 2>&1; }; \
	reject() { if run; then exit 1; fi; cmp "$$t/good" "$$t/measured-neg.tsv"; }; \
	run; cp "$$t/measured-neg.tsv" "$$t/good"; \
	awk 'NR>1{if($$3=="match"){n++;if($$5!=0 || $$6!=0 || $$8!=0)exit 1}else if($$5!="NA")exit 1}END{if(!n)exit 1}' "$$t/good"; \
	awk 'BEGIN{FS=OFS="\t"} NR==2{$$6+=1}{print}' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; reject; \
	cp "$(GALLERY)/results.tsv" "$$t/"; sed '2s/[a-f0-9]\{64\}/invalid/' "$(GALLERY)/inputs.tsv" >"$$t/inputs.tsv"; reject; \
	cp "$(GALLERY)/inputs.tsv" "$$t/"; awk 'BEGIN{FS=OFS="\t"} NR==2{$$3+=1}{print}' "$(GALLERY)/wire.tsv" >"$$t/wire.tsv"; reject; \
	cp "$(GALLERY)/wire.tsv" "$$t/"; f=$$(awk 'NR==2{print $$1"_"$$2}' "$$t/results.tsv"); \
	sed '/"frameNum": 1,/s/1,/0,/' "$(GALLERY)/$$f.json" >"$$t/$$f.json"; reject; \
	echo "PASS: matched NEG, excluded rates, mean and byte substitution, altered source and frame sequence"

.PHONY: paired-pcm test-paired-pcm
paired-pcm: measured-neg $(BUILD_DIR)/pcm_score
	@export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/pcm-pair.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\trate_status\tchannel\tsamples\tbase_mae\ttrial_mae\tdelta_mae\timproved\tworse\tworst_delta\n' >"$$t/report"; \
	{ read -r header; while read -r c r status rest; do \
	  case "$$c" in video) bytes=1920000; channels=2;; sample-10s) bytes=1802104; channels=2;; \
	    sample-10s-2160p) bytes=882000; channels=1;; Big_Buck_Bunny_1080_10s_5MB) continue;; *) exit 1;; esac; \
	  ref="$(MEDIA)/$$c.pcm"; hash=$$(shasum -a 256 <"$$ref"|cut -d' ' -f1); \
	  awk -v c="$$c" -v hash="$$hash" '$$1==c && $$3==hash{ok=1}END{exit !ok}' "$(GALLERY)/inputs.tsv"; \
	  f=$$c"_"$$r.pcm; "$(BUILD_DIR)/pcm_score" "$$ref" "$(BASELINE)/$$f" "$$bytes" "$$channels" "$(GALLERY)/$$f" | \
	    awk -v c="$$c" -v r="$$r" -v s="$$status" 'BEGIN{OFS="\t"}{print c,r,s,$$0}' >>"$$t/report"; \
	done; } <"$(GALLERY)/measured-neg.tsv"; mv "$$t/report" "$(GALLERY)/paired-pcm.tsv"

test-paired-pcm: paired-pcm
	@t=$$(mktemp -d "$(BUILD_DIR)/pcm-example.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '\000\200\377\177\000\000\000\000' >"$$t/x"; \
	printf '\377\177\377\177\000\000\000\000' >"$$t/y"; \
	printf '\000\200\000\200\000\000\000\000' >"$$t/z"; \
	run() { "$(BUILD_DIR)/pcm_score" "$$t/x" "$$t/y" 8 "$$1" "$$t/z"; }; \
	run 2 | awk 'NR==1 && ($$5!=-32767.5 || $$6!=1 || $$7!=0 || $$8!=0){exit 1} \
	  NR==2 && ($$5!=32767.5 || $$6!=0 || $$7!=1 || $$8!=65535){exit 1}END{if(NR!=2)exit 1}'; \
	run 1 | awk '$$2!=4 || $$5!=0 || $$6!=1 || $$7!=1{exit 1}'; \
	echo x >>"$$t/z"; if run 2;then exit 1;fi; head -c 7 "$$t/x" >"$$t/z"; if run 2;then exit 1;fi; \
	echo "PASS: paired signed extrema, left and right separation, ties, short and long native PCM"

.PHONY: test-inspect-model
test-inspect-model: build
	@t=$$(mktemp -d "$(BUILD_DIR)/inspect.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	input="$(GALLERY)/sample-10s_100.aaa"; run() { "$(BUILD_DIR)/aaa" inspect "$$t/stream"; }; \
	cp "$$input" "$$t/stream"; run >"$$t/original"; grep -q 'revision 12.*RGB spline marker enabled' "$$t/original"; \
	printf '\000\000\000\000' | dd of="$$t/stream" bs=1 seek=13852 conv=notrunc 2>/dev/null; \
	run >"$$t/changed"; grep -q 'marker disabled' "$$t/changed"; \
	test "$$(awk '{print $$NF}' "$$t/changed")" != "$$(awk '{print $$NF}' "$$t/original")"; \
	for offset in 0 4;do cp "$$input" "$$t/stream"; printf '\013' | dd of="$$t/stream" bs=1 seek=$$offset conv=notrunc 2>/dev/null; \
	  if run; then exit 1; fi; done; head -c 16415 "$$input" >"$$t/stream"; if run; then exit 1; fi; \
	echo "PASS: model identity, changed marker and checksum, invalid magic, revision and truncation"

.PHONY: test-packet-summary
test-packet-summary: build packet-audit
	@t=$$(mktemp -d "$(BUILD_DIR)/summary.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'NR>1{k=$$1"_"$$2;n[k]++;b[k]+=$$4;r[k]+=$$5;q[k]+=($$6==65535);s[k]+=$$7;if($$4>p[k])p[k]=$$4} \
	  END{for(k in n)printf "%s AA12 packets %d, references %d, total bytes %d, peak packet bytes %d, PCM frames %d, saturated Q12 %d\n",k,n[k],r[k],16416+b[k],p[k],s[k],q[k]}' \
	  "$(GALLERY)/packet-trace.tsv" >"$$t/expected"; test -s "$$t/expected"; \
	while read -r file text; do actual=$$("$(BUILD_DIR)/aaa" packets "$(GALLERY)/$$file.aaa"); test "$$actual" = "$$text"; done <"$$t/expected"; \
	input="$(GALLERY)/sample-10s_100.aaa"; cp "$$input" "$$t/in"; \
	run() { "$(BUILD_DIR)/aaa" packets "$$t/in"; }; reject() { if run >"$$t/log";then exit 1;fi;test ! -s "$$t/log"; }; \
	run >"$$t/full"; printf '\0\0\0\0' | dd of="$$t/in" bs=1 seek=28 conv=notrunc 2>/dev/null; run | cmp - "$$t/full"; \
	printf x >>"$$t/in"; reject; head -c 16416 "$$input" >"$$t/in"; reject; \
	for pos in 28 16416 16428; do cp "$$input" "$$t/in"; printf '\377\377\377\377' | dd of="$$t/in" bs=1 seek=$$pos conv=notrunc 2>/dev/null; reject; done; \
	cp "$$input" "$$t/in"; printf '\000\000\000\000' | dd of="$$t/in" bs=1 seek=16424 conv=notrunc 2>/dev/null; reject; \
	echo "PASS: packet summary matches independent PCM audit, unknown counts, trailing bytes, header corruption and checksum failures"

.PHONY: test-active-coefficients
test-active-coefficients: build
	@t=$$(mktemp -d "$(BUILD_DIR)/support.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	h="$(GALLERY)/sample-10s_100.aaa"; head -c 16416 "$$h" >"$$t/m"; \
	dd if=/dev/zero of="$$t/m" bs=4 seek=3408 count=560 conv=notrunc 2>/dev/null; \
	dd if="$$h" of="$$t/m" bs=4 skip=3463 seek=3463 count=1 conv=notrunc 2>/dev/null; \
	put() { printf '%b' "$$2" | dd of="$$t/m" bs=4 seek=$$((8+$$1)) conv=notrunc 2>/dev/null; }; \
	for i in 3400 3423 3424 3443 3444 3456 3599 3600 3839 3840 3959;do put $$i '\001\000\000\000';done; \
	put 3410 '\000\000\000\200'; put 3457 '\000\000\200\177'; put 3850 '\000\000\300\177'; \
	check() { "$(BUILD_DIR)/aaa" inspect "$$t/m" | grep -Fq "RGB analysis $$1/24, PCM analysis $$2/20, RGB synthesis $$1/144, PCM synthesis $$2/120"; }; \
	check 2 2; put 3455 '\000\000\000\000'; check 0 0; \
	dd if="$$h" of="$$t/m" bs=4 skip=3463 seek=3463 count=1 conv=notrunc 2>/dev/null; \
	printf '\000\000\000\000' | dd of="$$t/m" bs=1 seek=24 conv=notrunc 2>/dev/null; check 2 0; \
	echo "PASS: active support, slot bounds, nonfinite exclusions, signed zero, marker and absent PCM"

# A native acceptance decision cannot omit difficult source and rate pairs.
.PHONY: check-matrix release-coverage test-matrix
check-matrix:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; \
	awk -F '\t' 'function fail(){bad=1;exit 1} function number(x){return x~/^-?[0-9]+([.][0-9]+)?([Ee][+-]?[0-9]+)?$$/ && x+0<1e100 && x+0> -1e100} \
	  BEGIN{split("video sample-10s Big_Buck_Bunny_1080_10s_5MB sample-10s-2160p",clips," ");split("100 250 3000 10000",rates," "); \
	    for(i=1;i<=4;i++){c=clips[i];frames[c]=i==2?303:300;channels[c]=(i==3?0:i==4?1:2);for(j=1;j<=4;j++)required[c,rates[j]]=1}} \
	  NR==1{if(NF!=19 || $$1!="clip" || $$2!="target_kbps" || $$19!="weights_sha256")fail();next} \
	  {if(NF!=19 || !($$1 in frames) || $$2!~/^[1-9][0-9]*$$/ || seen[$$1,$$2]++ || $$4!=frames[$$1])fail(); \
	   if(length($$19)!=64 || $$19!~/^[0-9a-f]+$$/ || (NR>2 && $$19!=model))fail();model=$$19; \
	   for(i=3;i<=15;i++)if(!number($$i))fail();if($$3<=0 || $$12<=0 || $$14<=0)fail(); \
	   for(i=16;i<=18;i++){expected=(channels[$$1]>0 && i<=16+channels[$$1]);if(expected?!number($$i):$$i!="NA")fail()} \
	   delete required[$$1,$$2]} \
	  END{if(bad)exit 1;for(k in required){split(k,key,SUBSEP);print "Missing mandatory row",key[1],key[2] >"/dev/stderr";missing++}if(missing)exit 1}' results.tsv

release-coverage: check-matrix
	@$(MAKE) compare-inputs BASELINE="$(GALLERY)"
	@$(MAKE) quality-audit verify-models metric-geometry packet-audit audio-audit
	@echo "PASS: full native coverage at all four required joint rates"

test-matrix: check-matrix
	@t=$$(mktemp -d "$(BUILD_DIR)/matrix.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) check-matrix GALLERY="$$t" >"$$t/log" 2>&1; }; \
	awk 'NR==1 || $$2==100 || $$2==250 || $$2==3000 || $$2==10000' "$(GALLERY)/results.tsv" >"$$t/full"; \
	cp "$$t/full" "$$t/results.tsv"; run; \
	for i in {2..17}; do sed "$$i"d "$$t/full" >"$$t/results.tsv"; if run;then exit 1;fi;done; \
	for key in 1 2 4 5 6 11 12 14 16 17 18 19; do \
	  awk -v i="$$key" 'BEGIN{FS=OFS="\t"} NR==2{$$i="invalid"}{print}' "$$t/full" >"$$t/results.tsv"; if run;then exit 1;fi; \
	done; sed '2p' "$$t/full" >"$$t/results.tsv"; if run;then exit 1;fi; \
	echo "PASS: all 16 required omissions, duplicate and 12 invalid fields"

# External, versioned metadata. Never change the 16 KiB model on disk.
MODEL_META ?= $(GALLERY_WEIGHTS).meta.tsv
.PHONY: describe-model verify-metadata test-metadata
define checkpoint_header
export LC_ALL=C; \
h=$$(shasum -a 256 <"$(GALLERY_WEIGHTS)" | cut -d' ' -f1); \
header() { printf 'format\tAAA.checkpoint\t1\nweights\t%s\t4096\tf32\t16384\n' "$$h"; }
endef

describe-model: check-checkpoint
	@$(checkpoint_header); \
	dst="$(MODEL_META)"; test ! -d "$$dst"; test ! "$(GALLERY_WEIGHTS)" -ef "$$dst"; \
	t=$$(mktemp "$$dst.XXXXXX"); trap 'rm -f "$$t"' EXIT; header >"$$t"; mv "$$t" "$$dst"

verify-metadata: check-checkpoint
	@$(checkpoint_header); header | cmp - "$(MODEL_META)"

test-metadata: check-checkpoint
	@t=$$(mktemp -d "$(BUILD_DIR)/meta.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY_WEIGHTS)" "$$t/w"; \
	run() { $(MAKE) -s GALLERY_WEIGHTS="$$t/w" MODEL_META="$$t/m" EXPECTED_WEIGHTS_SHA256= "$$@" >"$$t/log" 2>&1; }; \
	run describe-model verify-metadata; cp "$$t/m" "$$t/orig"; \
	for edit in '1s/1/2/' '2d' '2p' '2s/f32/f64/'; do sed "$$edit" "$$t/orig" >"$$t/m"; if run verify-metadata; then exit 1; fi; done; \
	cp "$$t/orig" "$$t/m"; printf 'AAAA' | dd of="$$t/w" bs=1 conv=notrunc 2>/dev/null; \
	if run verify-metadata; then exit 1; fi; \
	if run describe-model MODEL_META="$$t/w"; then exit 1; fi; \
	echo "PASS: version, missing and extra records, type, model drift and alias"

TRAINING_INPUTS ?= $(GALLERY)/inputs.tsv
CORPUS_META ?= $(GALLERY_WEIGHTS).corpus.tsv
.PHONY: describe-training verify-training test-training-digest
describe-training verify-training: verify-metadata
	@$(checkpoint_header); dst="$(CORPUS_META)"; test ! -d "$$dst"; \
	for f in "$(GALLERY_WEIGHTS)" "$(MODEL_META)" "$(TRAINING_INPUTS)"; do test ! "$$f" -ef "$$dst"; done; \
	t=$$(mktemp "$$dst.XXXXXX"); trap 'rm -f "$$t" "$$t.rows"' EXIT; \
	awk -F '\t' -v train="$(strip $(TRAIN_CLIPS))" -v h="$$h" \
	  'function hash(x){return length(x)==64 && x~/^[0-9a-f]+$$/} \
	   BEGIN{OFS=FS;n=split(train,a," ");if(!n)exit 1;for(i=1;i<=n;i++)if(want[a[i]]++)exit 1} \
	   NR==1{if($$0!="clip\trgb_sha256\tpcm_sha256\tweights_sha256")exit 1;next} \
	   $$1 in want {if(NF!=4 || used[$$1]++ || $$4!=h || !hash($$2))exit 1; \
	     if($$1=="Big_Buck_Bunny_1080_10s_5MB"){if($$3!="NA")exit 1} \
	     else if($$1!~/^(video|sample-10s|sample-10s-2160p)$$/ || !hash($$3))exit 1;print $$1,$$2,$$3} \
	   END{for(c in want)if(!used[c])exit 1}' "$(TRAINING_INPUTS)" | sort >"$$t.rows"; \
	test -s "$$t.rows"; printf 'AAA.training.v1\t%s\t%s\n' "$$h" "$$(shasum -a 256 <"$$t.rows" | cut -d' ' -f1)" >"$$t"; \
	cat "$$t.rows" >>"$$t"; if test "$@" = describe-training; then mv "$$t" "$$dst"; else cmp "$$t" "$$dst"; fi

test-training-digest: verify-metadata
	@t=$$(mktemp -d "$(BUILD_DIR)/trainmeta.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s TRAIN_CLIPS="video sample-10s" TRAINING_INPUTS="$$t/i" CORPUS_META="$$t/m" "$$@" >"$$t/log" 2>&1; }; \
	cp "$(TRAINING_INPUTS)" "$$t/i"; run describe-training; cp "$$t/m" "$$t/orig"; \
	{ head -1 "$(TRAINING_INPUTS)"; tail -n +2 "$(TRAINING_INPUTS)" | sort -r; } >"$$t/i"; run verify-training TRAIN_CLIPS="sample-10s video"; \
	for n in 2 3 4; do awk -v n="$$n" 'BEGIN{FS=OFS="\t"} $$1=="video"{$$n=sprintf("%064d",1)}1' "$(TRAINING_INPUTS)" >"$$t/i"; if run verify-training; then exit 1; fi; done; \
	cp "$(TRAINING_INPUTS)" "$$t/i"; for bad in "video video" "" "absent"; do if run describe-training TRAIN_CLIPS="$$bad"; then exit 1;fi;done; \
	cmp "$$t/orig" "$$t/m"; echo "PASS: training membership, stable ordering, RGB, PCM and checkpoint drift"

# AA12 allocation boundaries, inclusive first slot and exclusive limit.
AA12_REGIONS := rgb_fine:0:160 rgb_middle:160:352 rgb_coarse:352:704 rgb_head:704:1216 \
	recurrent:1216:1728 pcm_coarse:1728:1920 pcm_fine:1920:2048 pcm_head:2048:2496 \
	coupling:2496:2688 spare0:2688:3400 rgb_analysis:3400:3424 pcm_analysis:3424:3444 \
	spare1:3444:3455 marker:3455:3456 rgb_synthesis:3456:3600 pcm_to_rgb:3600:3720 \
	rgb_to_pcm:3720:3840 pcm_synthesis:3840:3960 spare2:3960:3968 entropy:3968:4096
.PHONY: model-regions test-regions
model-regions: check-checkpoint
	@export LC_ALL=C; t=$$(mktemp "$(BUILD_DIR)/regions.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	printf '%s\n' $(AA12_REGIONS) | awk -F: 'BEGIN{OFS="\t"} \
	  NF!=3 || seen[$$1]++ || $$2!~/^[0-9]+$$/ || $$3!~/^[0-9]+$$/ || $$2!=limit || $$3<=$$2 {exit 1} \
	  {limit=$$3; print $$1,$$2,$$3-$$2}END{if(limit!=4096)exit 1}' >"$$t"; \
	printf 'region\tfirst\tcount\tsha256\n'; while read -r name pos size; do \
	  h=$$(dd if="$(GALLERY_WEIGHTS)" bs=4 skip="$$pos" count="$$size" 2>/dev/null | shasum -a 256 | cut -d' ' -f1); \
	  printf '%s\t%s\t%s\t%s\n' "$$name" "$$pos" "$$size" "$$h"; done <"$$t"

test-regions: check-checkpoint
	@t=$$(mktemp -d "$(BUILD_DIR)/regions.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) --no-print-directory -s model-regions GALLERY_WEIGHTS="$$t/w" EXPECTED_WEIGHTS_SHA256= "$$@"; }; \
	dd if=/dev/zero of="$$t/w" bs=16384 count=1 2>/dev/null; run >"$$t/zero"; \
	for n in 3455 3456 3599 3600 3719 3720 3839 3840 4095; do printf X | dd of="$$t/w" bs=4 seek="$$n" conv=notrunc 2>/dev/null; done; \
	run >"$$t/changed"; paste "$$t/zero" "$$t/changed" | awk 'NR>1{diff=$$4!=$$8; \
	  if(diff!=($$1~/^(marker|rgb_synthesis|pcm_to_rgb|rgb_to_pcm|pcm_synthesis|entropy)$$/))exit 1;n+=diff}END{if(n!=6 || NR!=21)exit 1}'; \
	for bad in "a:0:4095" "a:0:8 b:7:4096" "a:0:8 b:9:4096" "a:0:1 a:1:4096";do if run AA12_REGIONS="$$bad" >"$$t/log" 2>&1;then exit 1;fi;done; \
	echo "PASS: 4096 slots, six changed owners, gap, overlap, duplicate and short map"

# Each group lists contiguous f32 tensors in storage order, with explicit
# starts at every discontinuity. No reshaping based on byte count.
SHAPE_META ?= $(GALLERY_WEIGHTS).shapes.tsv
AA12_SHAPES := fine:0:16x6,16,2x16,2 middle:160:16x6,16,3x16,3 coarse:352:24x6,24,6x24,6 \
	rgb:704:24x11,24,6x24,6,6x11 gru:1216:6x6,6x6,6,6x6,6x6,6,6x6,6x6,6,6x6,6,3,2 \
	pcm8:1728:16x4,16,4x16,4 pcm2:1920:12x4,12,2x12,2 pcm:2048:16x6,16,4x16,4,4x6 \
	av:2496:6x4,6,6x4,6 va:2560:4x6,4,4x6,4 \
	rgb_input:3400:6x4 pcm_input:3424:4x5 tag:3455:1 rgb_output:3456:6x4x6 \
	av_edges:3600:6x4x5 va_edges:3720:4x6x5 pcm_output:3840:4x6x5 entropy:3968:8x8,8,3x8,3

.PHONY: describe-shapes verify-shapes test-shapes
describe-shapes verify-shapes: verify-metadata
	@$(checkpoint_header); dst="$(SHAPE_META)"; test ! -d "$$dst"; \
	for f in "$(GALLERY_WEIGHTS)" "$(MODEL_META)" "$(CORPUS_META)"; do test ! "$$f" -ef "$$dst"; done; \
	t=$$(mktemp "$$dst.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	printf 'AAA.shapes.v1\t%s\n' "$$h" >"$$t"; \
	printf '%s\n' $(AA12_SHAPES) | awk -F: 'BEGIN{OFS="\t"} {p=$$2;n=split($$3,s,",");if(p<end)exit 1; \
	  for(i=1;i<=n;i++){r=split(s[i],d,"x");sz=1;for(j=1;j<=r;j++){if(d[j]!~/^[1-9][0-9]*$$/)exit 1;sz*=d[j]} \
	  end=p+sz;if(end>4096)exit 1;print $$1"."i,p,s[i],sz;p=end}}' >>"$$t"; \
	if test "$@" = describe-shapes; then mv "$$t" "$$dst"; else cmp "$$t" "$$dst"; fi

test-shapes: verify-metadata
	@t=$$(mktemp -d "$(BUILD_DIR)/shapes.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s SHAPE_META="$$t/m" "$$@" >"$$t/log" 2>&1; }; \
	run describe-shapes verify-shapes; cp "$$t/m" "$$t/ref"; \
	for edit in 's/6x4x6/4x6x6/' 's/4x6x5/24x5/' 's/24x11/24x10/' 's/3456/3455/' '/^tag/d' '/^entropy/p'; do \
	  sed "$$edit" "$$t/ref" >"$$t/m"; if run verify-shapes; then exit 1;fi;done; \
	for bad in "a:0:0" "a:4090:2x4" "a:0:4 b:3:8"; do if run describe-shapes AA12_SHAPES="$$bad"; then exit 1;fi;done; \
	echo "PASS: transposition, rank, width, address, missing and duplicate tensors, zero, overflow and overlap"

.PHONY: test-optimizer-state
test-optimizer-state: $(BUILD_DIR)/llvm_train_state.o
	@$(OPT) $(OPT_FLAGS) tests/test_optimizer_state.ll -o $(BUILD_DIR)/test_optimizer_state.bc
	@$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/test_optimizer_state.bc -o $(BUILD_DIR)/test_optimizer_state.o
	@$(LINKER) $(BUILD_DIR)/test_optimizer_state.o $< $(LINK_FLAGS) -o $(BUILD_DIR)/test_optimizer_state
	@$(BUILD_DIR)/test_optimizer_state
	@echo "PASS: independent 49152 byte optimizer layout, exact reload, checksum and one byte truncation"

.PHONY: test-training-position
test-training-position: $(BUILD_DIR)/llvm_train_state.o $(STEREO).gbr $(STEREO).pcm
	@$(OPT) $(OPT_FLAGS) tests/test_training_position.ll -o $(BUILD_DIR)/test_training_position.bc
	@$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/test_training_position.bc -o $(BUILD_DIR)/test_training_position.o
	@$(LINKER) $(BUILD_DIR)/test_training_position.o $< $(LINK_FLAGS) -o $(BUILD_DIR)/test_training_position
	@$(BUILD_DIR)/test_training_position "$(STEREO).gbr" "$(STEREO).pcm"
	@echo "PASS: second pass cursor, distributed stereo tail, stale RGB, PCM and frame offsets"

# The fixture is a recovery point from the 303 step stereo training run.
TRAIN_STATE ?= $(BUILD_DIR)/training/live/step149
.PHONY: test-resume-corruption
test-resume-corruption: build $(STEREO).gbr $(STEREO).pcm
	@t=$$(mktemp -d "$(abspath $(BUILD_DIR))/state.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	state="$(abspath $(TRAIN_STATE))"; input="$(abspath $(STEREO))"; \
	test "$$(wc -c <"$$state")" -eq 6529256; cd "$$t"; \
	unset AAA_TRAIN_EXPORT AAA_TRAIN_AT; export AAA_TRAIN_IMPORT="$$t/state"; \
	reject() { if "$(abspath $(BUILD_DIR))/aaa" train "$$input.gbr" 1920 1080 303 model "$$input.pcm" 44100 2 >log; then exit 1; else test $$? -eq 1; fi; \
	  test ! -e model; }; \
	reject; head -c 6529255 "$$state" >state; reject; cat "$$state" >state; echo X >>state; reject; \
	for n in 0 64 96 16480 32864 49248 826848 2382048 6529248; do \
	  cp "$$state" state; b=$$(od -An -tu1 -j "$$n" -N1 state); \
	  printf "\\$$(printf '%03o' $$((b^1)))" | dd of=state bs=1 seek="$$n" conv=notrunc 2>/dev/null; reject; \
	done; echo "PASS: missing, short, appended and nine corrupted state regions"

# Pin the exact executable, snapshot and complete source bytes for a restart.
RECOVERY_CLIP ?= sample-10s
RECOVERY_STEPS ?= 303
RECOVERY_META ?= $(TRAIN_STATE).config.tsv
RECOVERY_OUT ?= $(BUILD_DIR)/recovered
define recovery_args
export LC_ALL=C; \
ref="$(abspath $(MEDIA))/$(RECOVERY_CLIP)"; w=1920; h=1080; sr=0; ch=0; frames=300; bytes=0; \
case "$(RECOVERY_CLIP)" in \
  video) sr=48000; ch=2; bytes=1920000;; \
  sample-10s) sr=44100; ch=2; frames=303; bytes=1802104;; \
  sample-10s-2160p) w=3840; h=2160; sr=44100; ch=1; bytes=882000;; \
  Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; \
esac; state="$(abspath $(TRAIN_STATE))"; codec="$(abspath $(BUILD_DIR))/aaa"; \
steps="$(RECOVERY_STEPS)"; [[ "$$steps" =~ ^[1-9][0-9]{0,8}$$ ]]; test "$$steps" -ge "$$frames"
endef
.PHONY: describe-recovery verify-recovery resume-training test-recovery
describe-recovery verify-recovery: $(BUILD_DIR)/aaa
	@$(recovery_args); dst="$(RECOVERY_META)"; test ! -d "$$dst"; \
	for p in "$$state" "$$codec" "$$ref.gbr" "$$ref.pcm"; do test ! "$$dst" -ef "$$p"; done; \
	test "$$(wc -c <"$$state")" -eq $$((49256+w*h/64*200)); \
	test "$$(wc -c <"$$ref.gbr")" -eq $$((3*w*h*frames)); \
	set -- $$(od -An -tu8 -N64 "$$state"); test "$$#" -eq 8; \
	test "$$1 $$2 $$3 $$4 $$5 $$6 $$7" = "4702111275124785153 $$w $$h $$sr $$ch $$steps $$((w*h/64))"; \
	hash() { shasum -a 256 <"$$1" | cut -d' ' -f1; }; pcm=NA; \
	if test "$$ch" -gt 0; then test "$$(wc -c <"$$ref.pcm")" -eq "$$bytes"; pcm=$$(hash "$$ref.pcm"); fi; \
	t=$$(mktemp "$$dst.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	printf 'AAA.recovery.v1\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
	  "$(RECOVERY_CLIP)" "$$w" "$$h" "$$sr" "$$ch" "$$steps" "$$(hash "$$codec")" "$$(hash "$$state")" "$$(hash "$$ref.gbr")" "$$pcm" >"$$t"; \
	if test "$@" = describe-recovery; then ln "$$t" "$$dst"; else cmp "$$t" "$$dst"; fi

resume-training: verify-recovery
	@$(recovery_args); set --; if test "$$ch" -gt 0; then set -- "$$ref.pcm" "$$sr" "$$ch"; fi; \
	mkdir "$(RECOVERY_OUT)"; cd "$(RECOVERY_OUT)"; unset AAA_TRAIN_AT AAA_TRAIN_EXPORT; \
	AAA_TRAIN_IMPORT="$$state" "$$codec" train "$$ref.gbr" "$$w" "$$h" "$$steps" model.bin "$$@" >training.log; \
	test "$$(wc -c <model.bin)" -eq 16384; shasum -a 256 model.bin

test-recovery: verify-recovery
	@t=$$(mktemp -d "$(BUILD_DIR)/recover.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	reject() { if $(MAKE) -s resume-training RECOVERY_OUT="$$t/run" "$$@" >"$$t/log" 2>&1; then exit 1; fi; test ! -e "$$t/run"; }; \
	reject RECOVERY_STEPS=304; reject RECOVERY_CLIP=video; \
	for n in 8 9 10 11; do awk -v n="$$n" 'BEGIN{FS=OFS="\t"}{$$n=sprintf("%064d",1);print}' "$(RECOVERY_META)" >"$$t/m"; reject RECOVERY_META="$$t/m"; done; \
	echo "PASS: schedule, native layout, binary, snapshot, RGB and PCM mismatches before output creation"

# Root to leaf lineage. Require an explicit cold root, never infer it.
PARENT_MODEL ?=
PARENT_LINEAGE ?= $(PARENT_MODEL).lineage.tsv
MODEL_LINEAGE ?= $(GALLERY_WEIGHTS).lineage.tsv
.PHONY: record-lineage verify-lineage test-lineage
record-lineage verify-lineage: verify-metadata
	@$(checkpoint_header); dst="$(MODEL_LINEAGE)"; test ! -d "$$dst"; \
	test -n "$(PARENT_MODEL)"; t=$$(mktemp "$$dst.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	if test "$(PARENT_MODEL)" = cold; then printf 'AAA.lineage.v1\n' >"$$t"; parent=cold; \
	else \
	  test "$$(wc -c <"$(PARENT_MODEL)")" -eq 16384; \
	  parent=$$(shasum -a 256 <"$(PARENT_MODEL)" | cut -d' ' -f1); \
	  awk -F '\t' -v p="$$parent" -v child="$$h" 'BEGIN{last="cold"} \
	    NR==1{if($$0!="AAA.lineage.v1")exit 1;print;next} \
	    {if(NF!=2 || $$1!=last || length($$2)!=64 || $$2!~/^[0-9a-f]+$$/ || used[$$2]++ || $$2==child)exit 1;last=$$2;print} \
	    END{if(NR<2 || last!=p)exit 1}' "$(PARENT_LINEAGE)" >"$$t"; \
	fi; printf '%s\t%s\n' "$$parent" "$$h" >>"$$t"; \
	if test "$@" = record-lineage; then ln "$$t" "$$dst"; else cmp "$$t" "$$dst"; fi

test-lineage: verify-metadata
	@t=$$(mktemp -d "$(BUILD_DIR)/ancestry.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s GALLERY_WEIGHTS="$$t/$$1" PARENT_MODEL="$$2" MODEL_META="$$t/$$1.meta" \
	  MODEL_LINEAGE="$$t/$$1.chain" PARENT_LINEAGE="$$2.chain" EXPECTED_WEIGHTS_SHA256= "$$3" >"$$t/log" 2>&1; }; \
	for n in 1 2 3; do cp "$(GALLERY_WEIGHTS)" "$$t/$$n"; printf '%s' "$$n" | dd of="$$t/$$n" bs=1 conv=notrunc 2>/dev/null; run "$$n" cold describe-model; done; \
	run 1 cold record-lineage; run 2 "$$t/1" record-lineage; run 3 "$$t/2" record-lineage; run 3 "$$t/2" verify-lineage; \
	mv "$$t/1.chain" "$$t/root"; if run 1 "$$t/3" record-lineage; then exit 1;fi; \
	if run 3 "$$t/2" record-lineage; then exit 1;fi; \
	printf Z | dd of="$$t/2" bs=1 conv=notrunc 2>/dev/null; if run 3 "$$t/2" verify-lineage; then exit 1;fi; \
	if run 3 "" verify-lineage; then exit 1;fi; \
	echo "PASS: three generations, cycle, overwrite, changed parent, absent origin"

# Associate an exported or checked out native benchmark with a reproducible
# Git revision. Reconstruct the measured tree without running its Makefile.
BENCHMARK_COMMIT ?= HEAD
BENCHMARK_PATCH ?=
.PHONY: bind-benchmark verify-benchmark test-benchmark-revision
bind-benchmark verify-benchmark: audit-executables
	@export LC_ALL=C; g="$(abspath $(GALLERY))"; \
	rev=$$(git rev-parse --verify --end-of-options "$(BENCHMARK_COMMIT)^{commit}"); \
	t=$$(mktemp -d "$$g/revision.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/tree"; git archive "$$rev" Makefile src tests | tar -xf - -C "$$t/tree"; \
	unset GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE; patch=none; \
	if test -n "$(BENCHMARK_PATCH)"; then \
	  cp "$(BENCHMARK_PATCH)" "$$t/change"; patch=$$(shasum -a 256 <"$$t/change" | cut -d' ' -f1); \
	  (cd "$$t/tree"; git init -q; git apply --whitespace=error "$$t/change"; mv .git ../metadata); fi; \
	digest=$$($(MAKE) --no-print-directory -s -C "$$t/tree" -f "$(abspath Makefile)" native-revision | awk '/^AAA native source: /{print $$NF}'); \
	cd "$$g"; \
	awk -v rev="$$rev" -v patch="$$patch" -v d="$$digest" 'NR==1{next} \
	  {file=$$1"_"$$2".log"; n=0; while((rc=getline line <file)>0){if(line~/^AAA native source: /){ \
	    n++; if(split(line,a," ")!=6 || a[6]!=d || length(d)!=64)exit 1; \
	    if(a[4]=="unknown"?a[5]!="export":(a[4]!=rev || a[5]!=(patch=="none"?"clean":"dirty")))exit 1; \
	    if(NR==2)first=line; if(first!=line)exit 1}} close(file);if(rc<0 || n!=1)exit 1}' executables.tsv; \
	hash() { shasum -a 256 <"$$1" | cut -d' ' -f1; }; \
	printf 'commit\tpatch_sha256\tsource_sha256\tcodec_sha256\tresults_sha256\tinputs_sha256\n%s\t%s\t%s\t%s\t%s\t%s\n' \
	  "$$rev" "$$patch" "$$digest" "$$(awk 'NR==2{print $$3}' executables.tsv)" "$$(hash results.tsv)" "$$(hash inputs.tsv)" >"$$t/record"; \
	test ! -d .evaluating; if test "$@" = bind-benchmark; then test ! -e benchmark.tsv; ln "$$t/record" benchmark.tsv; else cmp "$$t/record" benchmark.tsv; fi

test-benchmark-revision:
	@t=$$(mktemp -d "$(abspath $(BUILD_DIR))/bench.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)/inputs.tsv" "$$t"; \
	awk 'NR==1 || ($$1=="video" && ($$2==100 || $$2==250))' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	for r in 100 250; do cp "$(GALLERY)/video_$$r.log" "$$t"; done; \
	run() { $(MAKE) -s GALLERY="$$t" "$$@" >"$$t/log" 2>&1; }; \
	run bind-benchmark verify-benchmark; if run bind-benchmark; then exit 1;fi; \
	cp "$$t/results.tsv" "$$t/r"; awk 'BEGIN{FS=OFS="\t"} NR==2{$$5+=1}1' "$$t/r" >"$$t/results.tsv"; if run verify-benchmark; then exit 1;fi; mv "$$t/r" "$$t/results.tsv"; \
	cp "$$t/video_250.log" "$$t/l"; for s in '/^AAA native source:/d' '/^AAA native source:/p' '/^AAA native source:/s/.$$/Z/'; do \
	  sed "$$s" "$$t/l" >"$$t/video_250.log"; if run verify-benchmark; then exit 1; fi; done; \
	echo "PASS: reconstructed benchmark identity, duplicate binding, modified results, missing, repeated and changed revisions"

# Resume immediately before two predictor steps. Compare every logged loss,
# not just the final state. Preserve the complete original schedule.
.PHONY: test-warm-training
test-warm-training: build check-checkpoint $(STEREO).gbr $(STEREO).pcm
	@t=$$(mktemp -d "$(abspath $(BUILD_DIR))/warm.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/build"; cp "$(GALLERY_WEIGHTS)" "$$t/build/aaa10_weights.bin"; \
	src="$(abspath $(STEREO))"; codec="$(abspath $(BUILD_DIR))/aaa"; cd "$$t"; \
	unset AAA_TRAIN_IMPORT AAA_TRAIN_EXPORT AAA_TRAIN_AT; \
	train() { "$$codec" train "$$src.gbr" 1920 1080 303 "$$1.bin" "$$src.pcm" 44100 2 >"$$1.log"; \
	  sed -n '/^AAA12 train [0-9]/s/ (.*//p' "$$1.log" >"$$1.loss"; }; \
	train continuous; AAA_TRAIN_AT=149 AAA_TRAIN_EXPORT=first train live; \
	cmp continuous.bin live.bin; cmp continuous.loss live.loss; \
	rm build/aaa10_weights.bin; \
	AAA_TRAIN_IMPORT=first AAA_TRAIN_AT=299 AAA_TRAIN_EXPORT=second train resumed; \
	AAA_TRAIN_IMPORT=second train final; \
	cmp continuous.bin resumed.bin; cmp continuous.bin final.bin; \
	test "$$(wc -c <continuous.bin)" -eq 16384; test "$$(wc -l <continuous.loss)" -eq 60; \
	tail -n31 continuous.loss | cmp - resumed.loss; tail -n1 continuous.loss | cmp - final.loss; \
	shasum -a 256 *.bin; echo "PASS: full stereo, 60 uninterrupted loss rows and exact restarts after 149 and 299"

.PHONY: compare-compute test-compute
compare-compute: compare-inputs
	@export LC_ALL=C; t=$$(mktemp "$(GALLERY)/compute.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	awk -F '\t' 'function fail(){bad=1;exit 1} \
	  BEGIN{OFS=FS;OFMT="%.10g"; print "clip","target_kbps","phase","frames","base_s","trial_s","speedup","base_load_pct","trial_load_pct","base_machine_s","trial_machine_s"} \
	  FNR==1{if($$12!="encode_fps" || $$13!="encode_cpu_pct" || $$14!="decode_fps" || $$15!="decode_cpu_pct")fail();next} \
	  {k=$$1 SUBSEP $$2;if($$4!~/^[1-9][0-9]*$$/ || $$2!~/^[1-9][0-9]*$$/)fail(); \
	   for(i=12;i<=15;i++)if($$i!~/^[0-9]+([.][0-9]+)?$$/ || $$i>1e10 || (i%2?$$i>100:$$i<=0))fail()} \
	  FNR==NR{if(k in ref)fail();ref[k]=$$0;next} \
	  {if(!(k in ref))fail();split(ref[k],r,FS);delete ref[k];if(r[4]!=$$4)fail(); \
	   for(i=12;i<=14;i+=2){a=$$4/r[i];b=$$4/$$i;u=r[i+1];v=$$(i+1); \
	     print $$1,$$2,(i==12?"encode":"decode"),$$4,a,b,a/b,u,v,a*u/100,b*v/100;n++}} \
	  END{if(bad || !n)exit 1;for(k in ref)exit 1}' "$(BASELINE)/results.tsv" "$(GALLERY)/results.tsv" >"$$t"; \
	mv "$$t" "$(GALLERY)/compute.tsv"

test-compute: compare-compute
	@t=$$(mktemp -d "$(BUILD_DIR)/cost.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/b" "$$t/g"; for dir in b g; do \
	  awk 'NR==1 || $$1=="video"' "$(GALLERY)/inputs.tsv" >"$$t/$$dir/inputs.tsv"; \
	  awk -v dir="$$dir" 'BEGIN{FS=OFS="\t"}NR==1{print} $$1=="video" && $$2==100{ \
	    $$12=dir=="b"?10:20;$$13=20;$$14=dir=="b"?50:25;$$15=10;print}' "$(GALLERY)/results.tsv" >"$$t/$$dir/results.tsv";done; \
	run() { $(MAKE) -s compare-compute BASELINE="$$t/b" GALLERY="$$t/g" >"$$t/log" 2>&1; }; run; \
	awk 'NR==2 && ($$3!="encode" || $$7!=2 || $$10!=6 || $$11!=3){exit 1} \
	  NR==3 && ($$3!="decode" || $$7!=0.5 || $$10!=0.6 || $$11!=1.2){exit 1}END{if(NR!=3)exit 1}' "$$t/g/compute.tsv"; \
	cp "$$t/g/results.tsv" "$$t/orig"; for i in 12 13 14 15; do \
	  awk -v i="$$i" 'BEGIN{FS=OFS="\t"}NR==2{$$i=i%2?101:0}1' "$$t/orig" >"$$t/g/results.tsv"; if run; then exit 1;fi;done; \
	echo "PASS: independent phase speedups, integrated CPU and invalid telemetry"

# Raw frames in the native scoring graph have deterministic PTS = index / 30.
.PHONY: compare-clocks test-clocks
compare-clocks: compare-inputs
	@export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/clocks.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for side in base trial; do dir="$(BASELINE)"; if test "$$side" = trial; then dir="$(GALLERY)"; fi; \
	  (cd "$$dir"; read -r header; while read -r c r kb n rest; do \
	    [[ "$$c" =~ ^[a-zA-Z0-9_-]+$$ && "$$r" =~ ^[1-9][0-9]*$$ && "$$n" =~ ^[1-9][0-9]*$$ ]]; f=$$c"_"$$r; \
	    awk -v n="$$n" 'FILENAME==ARGV[1]{ \
	      if(/^Input #/)src++;if(/Duration:/){if(src<1 || src>2 || dur[src]++ || !/start: 0[.]000000,/)exit 1; \
	        if(src==2 && $$2!=sprintf("00:00:%05.2f,",n/30))exit 1} \
	      if(/: Video: rawvideo/){if(raw[src]++ || !/, 30 tbr, 30 tbn$$/)exit 1} \
	      if(/: Video: wrapped_avframe/){if(!/, 30 fps, 30 tbn( |$$)/)exit 1;out++}next} \
	      FILENAME==ARGV[2]{if(/"frameNum":/ && $$2!=j++ ",")exit 1;next} \
	      {if($$1!="n:" ++seq[FILENAME])exit 1} \
	      END{if(src!=2 || !dur[1] || !dur[2] || !raw[1] || !raw[2] || out!=3 || j!=n || seq[ARGV[3]]!=n || seq[ARGV[4]]!=n)exit 1}' \
	      "$$f.log" "$$f.json" "$$f.psnr" "$$f.ssim"; \
	    printf '%s\t%s\t%s\t0\t%s\t30\n' "$$c" "$$r" "$$n" "$$((n-1))"; \
	  done <&0) <"$$dir/results.tsv" | sort >"$$t/$$side"; \
	done; cmp "$$t/base" "$$t/trial"; \
	{ printf 'clip\ttarget_kbps\tframes\tfirst_pts\tlast_pts\ttimescale\n'; cat "$$t/base"; } >"$$t/report"; mv "$$t/report" "$(GALLERY)/clocks.tsv"

test-clocks: compare-clocks
	@t=$$(mktemp -d "$(BUILD_DIR)/clocktest.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==1 || $$1=="video"' "$(GALLERY)/inputs.tsv" >"$$t/inputs.tsv"; \
	awk 'NR==1 || ($$1=="video" && $$2==100)' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	cp "$(GALLERY)"/video_100.{json,psnr,ssim,log} "$$t"; \
	run() { $(MAKE) -s compare-clocks BASELINE="$$t" GALLERY="$$t" >"$$t/log" 2>&1; }; run; \
	bad() { sed "$$2" "$(GALLERY)/video_100.$$1" >"$$t/video_100.$$1"; if run;then exit 1;fi;cp "$(GALLERY)/video_100.$$1" "$$t"; }; \
	bad log 's/start: 0/start: 1/'; bad log 's/30 tbr/29.97 tbr/'; bad log 's/30 fps/25 fps/'; \
	bad log 's/10.00,/10.01,/'; bad json 's/"frameNum": 91,/"frameNum": 90,/'; bad psnr '30d'; bad ssim '31p'; \
	echo "PASS: time origin, input and output cadence, duration, repeated VMAF frame, missing PSNR and duplicate SSIM"

# Compare the actual pixel formats and explicit range/color tags of both
# raw inputs and of every scoring branch, including untagged declarations.
.PHONY: compare-colors test-colors
compare-colors: compare-inputs
	@export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/color.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for side in base trial; do dir="$(BASELINE)"; if test "$$side" = trial; then dir="$(GALLERY)"; fi; \
	  (cd "$$dir"; read -r header; while read -r c r rest; do \
	    [[ "$$c" =~ ^[a-zA-Z0-9_-]+$$ && "$$r" =~ ^[1-9][0-9]*$$ ]]; \
	    awk -v c="$$c" -v r="$$r" 'BEGIN{OFS="\t"} /^Output #/{out++} \
	      /: Video: (wrapped_avframe|rawvideo)/{ \
	        tag=$$0;sub(/^.*: Video: (wrapped_avframe|rawvideo [^,]*), /,"",tag);sub(/, [0-9]+x[0-9]+.*$$/,"",tag); \
	        if(!out){if($$2!="#" raw+0 ":0:" || tag!~/^gbrp([(].*[)])?$$/)exit 1;inTag[++raw]=tag} \
	        else {if($$2!="#0:" score+0 ":" || (score==0 ? tag!~/^yuv444p([(].*[)])?$$/ : tag!~/^gbrp([(].*[)])?$$/))exit 1;scoreTag[++score]=tag}} \
	      END{if(out!=1 || raw!=2 || score!=3 || inTag[1]!=inTag[2] || scoreTag[2]!=scoreTag[3])exit 1; \
	        print c,r,inTag[1],scoreTag[1],scoreTag[2]}' "$$c"_"$$r.log"; \
	  done) <"$$dir/results.tsv" | sort >"$$t/$$side"; \
	done; cmp "$$t/base" "$$t/trial"; \
	{ printf 'clip\ttarget_kbps\traw_rgb\tvmaf\tpsnr_ssim\n'; cat "$$t/base"; } >"$$t/report"; mv "$$t/report" "$(GALLERY)/colors.tsv"

test-colors: compare-colors
	@t=$$(mktemp -d "$(BUILD_DIR)/colortest.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/b" "$$t/g"; awk 'NR==1 || $$1=="video"' "$(GALLERY)/inputs.tsv" >"$$t/b/inputs.tsv"; \
	awk 'NR==1 || ($$1=="video" && $$2==100)' "$(GALLERY)/results.tsv" >"$$t/b/results.tsv"; \
	cp "$(GALLERY)/video_100.log" "$$t/b"; cp "$$t/b/"* "$$t/g"; \
	run() { $(MAKE) -s compare-colors BASELINE="$$t/b" GALLERY="$$t/g" >"$$t/log" 2>&1; }; run; \
	for edit in '/#1:0: Video:/s/gbrp/gbrp(tv)/' 's/gbrp,/gbrp(pc),/' 's/yuv444p/yuv444p10le/' 's/yuv444p(progressive)/yuv444p(bt709)/' '/#0:2: Video:/s/gbrp/gbrp(tv)/'; do \
	  sed "$$edit" "$$t/b/video_100.log" >"$$t/g/video_100.log"; if run; then exit 1;fi;done; \
	echo "PASS: paired raw tags, cross run range, VMAF depth and matrix, SSIM tags"

# Pair every PCM boundary, including clips with a nonnominal audio tail.
.PHONY: compare-audio-time test-audio-time
compare-audio-time: compare-inputs $(BUILD_DIR)/packet_audit
	@export LC_ALL=C; t=$$(mktemp -d "$(abspath $(BUILD_DIR))/sampleclock.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for side in base trial; do dir="$(BASELINE)"; if test "$$side" = trial; then dir="$(GALLERY)"; fi; \
	  (cd "$$dir"; read -r hdr; while read -r c r kb frames rest; do \
	    [[ "$$r" =~ ^[1-9][0-9]*$$ && "$$frames" =~ ^[1-9][0-9]*$$ ]]; f=$$c"_"$$r; \
	    case "$$c" in video) sr=48000; ch=2; n=480000;; sample-10s) sr=44100; ch=2; n=450526;; \
	      sample-10s-2160p) sr=44100; ch=1; n=441000;; Big_Buck_Bunny_1080_10s_5MB) sr=0; ch=0; n=0;; *) exit 1;; esac; \
	    set -- $$(od -An -tu4 -j16 -N16 "$$f.aaa"); test "$$*" = "30 $$sr $$ch $$frames"; \
	    test "$$(wc -c <"$$f.pcm")" -eq $$((2*n*ch)); \
	    set --; if test "$$ch" -gt 0; then set -- "$(abspath $(MEDIA))/$$c.pcm"; fi; \
	    "$(abspath $(BUILD_DIR))/packet_audit" "$$f.aaa" "$$@" | \
	      awk -v c="$$c" -v r="$$r" -v n="$$n" -v sr="$$sr" -v frames="$$frames" \
	        'BEGIN{OFS="\t"} {if($$1!=NR-1)exit 1;sum+=$$5;print c,r,$$1,sum,sr}END{if(sum!=n || NR!=frames)exit 1}'; \
	  done) <"$$dir/results.tsv" | sort -k1,1 -k2,2n -k3,3n >"$$t/$$side"; \
	done; cmp "$$t/base" "$$t/trial"; \
	{ printf 'clip\ttarget_kbps\tframe\tpcm_end\tsample_rate\n';cat "$$t/base"; } >"$$t/r"; mv "$$t/r" "$(GALLERY)/audio-time.tsv"

test-audio-time: compare-audio-time
	@t=$$(mktemp -d "$(BUILD_DIR)/sampletime.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==1 || $$1=="video"' "$(GALLERY)/inputs.tsv" >"$$t/inputs.tsv"; \
	awk 'NR==1 || ($$1=="video" && $$2==100)' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	cp "$(GALLERY)"/video_100.{aaa,pcm} "$$t"; \
	run() { $(MAKE) -s compare-audio-time GALLERY="$$t" BASELINE="$$t" >"$$t/log" 2>&1; }; run; \
	printf '\104\254\000\000' | dd of="$$t/video_100.aaa" bs=1 seek=20 conv=notrunc 2>/dev/null; if run;then exit 1;fi; \
	cp "$(GALLERY)/video_100.aaa" "$$t"; head -c 1919996 "$(GALLERY)/video_100.pcm" >"$$t/video_100.pcm"; if run;then exit 1;fi; \
	printf '12345678' >>"$$t/video_100.pcm"; if run; then exit 1; fi; \
	echo "PASS: matching sample clocks, changed sample rate and one stereo frame short or long"

# Bill the entire reference container and AA12 file on the same native
# frame clock. Demux totals are diagnostics, never billed as total bytes.
REFERENCE_DIR ?= videos
.PHONY: container-cost test-container-cost
container-cost: wire-rates packet-audit
	@export LC_ALL=C; t=$$(mktemp -d "$(abspath $(BUILD_DIR))/costs.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk -F '\t' 'NR>1{if($$1!~/^[a-zA-Z0-9_-]+$$/ || $$5!=30)exit 1; print $$1,$$4}' "$(GALLERY)/wire.tsv" | sort -u >"$$t/list"; \
	while read -r c n; do p="$(REFERENCE_DIR)/$$c.mp4"; bytes=$$(wc -c <"$$p"); \
	  test "$$(ffprobe -v error -select_streams v:0 -show_entries stream=index -of csv=p=0 "$$p")" = 0; \
	  ffprobe -v error -show_entries packet=stream_index,size -of compact=p=0:nk=0 "$$p" | \
	    awk -F '[=|]' -v c="$$c" -v n="$$n" -v b="$$bytes" 'BEGIN{OFS="\t"} NF{if($$1!="stream_index" || $$3!="size" || $$4!~/^[0-9]+$$/)exit 1; \
	      if($$2==0)video++;sum+=$$4} END{if(video!=n || sum>b || !sum)exit 1; print c,b+0,sum,b-sum}'; \
	done <"$$t/list" >"$$t/mp4"; \
	awk -F '\t' 'BEGIN{OFS=FS;OFMT="%.10g";print "clip","target_kbps","mp4_packet_bytes","mp4_extra_bytes","mp4_total_bytes","mp4_kbps", \
	  "aaa_packet_bytes","aaa_prefix_bytes","aaa_total_bytes","aaa_kbps","total_ratio"} \
	  FNR==1{f++}f==1{if($$1 in total)exit 1;total[$$1]=$$2;payload[$$1]=$$3;over[$$1]=$$4;next}FNR==1{next} \
	  f==2{size[$$1,$$2]+=$$4;next} \
	  {a=size[$$1,$$2];b=total[$$1];if(!a || !b || a+16416!=$$3)exit 1; \
	    print $$1,$$2,payload[$$1],over[$$1],b,b*0.24/$$4,a,16416,$$3,$$3*0.24/$$4,$$3/b;count++} \
	  END{if(f!=3 || !count)exit 1}' "$$t/mp4" "$(GALLERY)/packet-trace.tsv" "$(GALLERY)/wire.tsv" >"$$t/report"; \
	mv "$$t/report" "$(GALLERY)/containers.tsv"

test-container-cost: container-cost
	@t=$$(mktemp -d "$(BUILD_DIR)/container.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==1 || ($$1=="video" && $$2==100)' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	cp "$(GALLERY)/video_100.aaa" "$(REFERENCE_DIR)/video.mp4" "$$t"; \
	run() { $(MAKE) -s container-cost GALLERY="$$t" REFERENCE_DIR="$$t" >"$$t/log" 2>&1; }; \
	run; cp "$$t/containers.tsv" "$$t/before"; \
	printf '\000\000\000\020free12345678' >>"$$t/video.mp4"; run; \
	paste "$$t/before" "$$t/containers.tsv" | awk 'NR==2{if($$3!=$$14 || $$15-$$4!=16 || $$16-$$5!=16 || $$17<=$$6 || $$10!=$$21 || $$22>=$$11)exit 1}END{if(NR!=2)exit 1}'; \
	printf X >>"$$t/video_100.aaa"; if run;then exit 1;fi; echo "PASS: MP4 free box billed, packet bytes stable, appended AA12 byte rejected"

# Stream encoder metadata is separate from the MP4 muxer and the local
# metric toolchain. No fallback from a missing codec tag to a muxer tag.
.PHONY: reference-versions test-reference-versions
reference-versions:
	@export LC_ALL=C; dir="$(GALLERY)"; test ! -d "$$dir/.evaluating"; \
	t=$$(mktemp -d "$$dir/versions.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\tsha256\tstream\tmedia\tcodec\tencoder_tag\tmuxer_tag\n' >"$$t/versions"; \
	for clip in $(CLIPS); do \
	  case "$$clip" in video|sample-10s|sample-10s-2160p) audio=1;; Big_Buck_Bunny_1080_10s_5MB) audio=0;; *) exit 1;; esac; \
	  p="$(REFERENCE_DIR)/$$clip.mp4"; h=$$(shasum -a 256 <"$$p"|cut -d' ' -f1); \
	  ffprobe -v error -of compact=p=0:nk=0 -show_entries stream=index,codec_name,codec_type:stream_tags=encoder:format_tags=encoder "$$p" | \
	    awk -F '[|]' -v c="$$clip" -v h="$$h" -v sound="$$audio" 'BEGIN{OFS="\t";k=0;mux="unknown"} \
	    /^index=/{if($$1!="index=" k+0 || $$2!~/^codec_name=[a-zA-Z0-9_]+$$/ || $$3!="codec_type=" (k?"audio":"video") || NF>4)exit 1; \
	      if(NF==4 && $$4!~/^tag:encoder=.+/)exit 1; row[k]=c OFS h OFS k OFS substr($$3,12) OFS substr($$2,12) OFS (NF==4?substr($$4,13):"unknown");k++;next} \
	    /^tag:encoder=.+/{if(seen++ || NF!=1)exit 1;mux=substr($$1,13);next} NF{exit 1} \
	    END{if(k!=1+sound)exit 1;for(i=0;i<k;i++)print row[i],mux}' >>"$$t/versions"; \
	done; awk -F '\t' 'NR>1 && seen[$$1,$$3]++{exit 1} END{if(NR<2)exit 1}' "$$t/versions"; \
	mv "$$t/versions" "$$dir/reference-versions.tsv"

test-reference-versions: reference-versions
	@t=$$(mktemp -d "$(BUILD_DIR)/encoders.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(REFERENCE_DIR)/video.mp4" "$$t"; \
	run() { $(MAKE) -s reference-versions REFERENCE_DIR="$$t" GALLERY="$$t" CLIPS=video; }; run; \
	awk -F '\t' 'NR==2{if($$4!="video" || $$5!="h264" || $$6!~/libx264/ || $$7!~/^Lavf/)exit 1} \
	  NR==3{if($$4!="audio" || $$6!="unknown")exit 1}END{if(NR!=3)exit 1}' "$$t/reference-versions.tsv"; \
	cp "$$t/reference-versions.tsv" "$$t/ref"; printf invalid >"$$t/video.mp4"; if run >"$$t/log" 2>&1;then exit 1;fi; \
	cmp "$$t/ref" "$$t/reference-versions.tsv"; echo "PASS: encoder, absent tag, muxer separation and failed probe preservation"

# Logical file bytes by class and filesystem allocation for the whole run.
# This command never deletes files or writes inside the measurement tree.
.PHONY: trial-space test-trial-space
trial-space:
	@export LC_ALL=C; cd "$(GALLERY)"; test ! -d .evaluating; test -s results.tsv; \
	blocks=$$(du -sk . | awk '{print $$1}'); \
	find . -type f -print0 | while IFS= read -r -d '' path; do \
	  case "$$path" in *.aaa) group=stream;; *.pcm) group=pcm;; *.gbr) group=rgb;; \
	    *.log|*.metrics) group=log;; *.json|*.psnr|*.ssim) group=frame_metrics;; \
	    *.tsv|*.sha256) group=report;; *.bin) group=model;; *) group=other;; esac; \
	  printf '%s\t%s\n' "$$group" "$$(wc -c <"$$path")"; \
	done | awk -v blocks="$$blocks" 'BEGIN{OFS="\t";n=split("stream pcm rgb model frame_metrics log report other",a," ")} \
	  {files[$$1]++;bytes[$$1]+=$$2;total+=$$2}END{if(!NR || blocks!~/^[0-9]+$$/)exit 1;print "group","files","logical_bytes","allocated_kib"; \
	   for(i=1;i<=n;i++)printf "%s\t%d\t%.0f\tNA\n",a[i],files[a[i]],bytes[a[i]];printf "total\t%d\t%.0f\t%s\n",NR,total,blocks}'; \
	test ! -d .evaluating

test-trial-space:
	@t=$$(mktemp -d "$(BUILD_DIR)/disk.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir -p "$$t/g/with space"; printf 'aaa' >"$$t/g/results.tsv"; printf abcde >"$$t/g/with space/x.aaa"; \
	dd if=/dev/zero of="$$t/g/unused.gbr" bs=1 count=1 seek=4294967296 2>/dev/null; \
	ln -s unused.gbr "$$t/g/extra.gbr"; printf '1234' >"$$t/g/.hidden"; \
	run() { $(MAKE) --no-print-directory -s trial-space GALLERY="$$t/g" >"$$t/out" 2>&1; }; run; \
	awk '$$1=="stream"{if($$3!=5)exit 1} $$1=="total"{if($$2!=4 || $$3!=4294967309 || $$4<1)exit 1;seen=1} END{if(!seen)exit 1}' "$$t/out"; \
	mkdir "$$t/g/.evaluating"; if run;then exit 1;fi; \
	echo "PASS: sparse length above 4 GiB, hidden and nested files, symlink exclusion and active run"

# Serialize a complete campaign across output directories and Git worktrees.
# Independent exported checkouts should specify the same BATCH_ROOT.
BATCH_ROOT ?= $(shell git rev-parse --git-common-dir 2>/dev/null || printf .)
define batch_lock
lock="$(1)/aaa-native-batch.lock"; token="$$(uname -n) $$$$"; \
if ! mkdir "$$lock" 2>/dev/null; then \
  echo "Native batch lock unavailable: $$lock" >&2; if test -f "$$lock/owner"; then cat "$$lock/owner" >&2; fi; exit 1; \
fi; \
release_batch() { if test "$$(cat "$$lock/owner" 2>/dev/null)" = "$$token"; then rm -f "$$lock/owner"; rmdir "$$lock"; fi; }; \
trap release_batch EXIT; trap 'exit 1' HUP INT TERM; \
printf '%s\n' "$$token" >"$$lock/owner"
endef
.PHONY: optimization-batch test-batch-lock
optimization-batch:
	@$(call batch_lock,$(abspath $(BATCH_ROOT))); \
	$(MAKE) native-evaluate && $(MAKE) release-coverage

test-batch-lock:
	@t=$$(mktemp -d "$(abspath $(BUILD_DIR))/batch.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	lock="$$t/aaa-native-batch.lock"; \
	run() { $(MAKE) -s optimization-batch BATCH_ROOT="$$t" GALLERY="$$t/other" GALLERY_WEIGHTS="$$t/missing" >"$$t/log" 2>&1; }; \
	( $(call batch_lock,$$t); \
	  if run;then exit 1;fi;grep -q 'Native batch lock unavailable' "$$t/log"; \
	  test "$$(cat "$$lock/owner")" = "$$token"; test ! -e "$$t/other" ); \
	test ! -d "$$lock"; if run;then exit 1;fi; grep -q 'Missing model checkpoint' "$$t/log"; test ! -e "$$lock"; \
	( $(call batch_lock,$$t); printf 'new owner\n' >"$$lock/owner" ); \
	test "$$(cat "$$lock/owner")" = 'new owner'; \
	echo "PASS: cross destination exclusion, normal and failed release, replacement owner retained"

# Rebuild the chronological series from bound records. The caller orders
# commits and experiments explicitly, never by mutable file timestamps.
TREND_RUNS ?= $(BASELINE) $(GALLERY)
TREND_TABLE ?= $(BUILD_DIR)/trends.tsv
.PHONY: quality-history test-history
quality-history:
	@export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/history.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'order\tcommit\tpatch_sha256\tsource_sha256\tclip\ttarget_kbps\tkbps\tvmaf\tneg\trgb_psnr\tapsnr\n' >"$$t/out"; \
	i=0; set -f; for d in $(TREND_RUNS); do \
	  test -s "$$d/benchmark.tsv"; test ! -d "$$d/.evaluating"; i=$$((i+1)); if test $$i = 1;then first=$$d;fi; \
	  $(MAKE) -s check-matrix compare-inputs GALLERY="$$d" BASELINE="$$first" >/dev/null; \
	  hash() { shasum -a 256 <"$$1" | cut -d' ' -f1; }; \
	  id=$$(awk -F '\t' -v table="$$(hash "$$d/results.tsv")" -v inputs="$$(hash "$$d/inputs.tsv")" \
	    'function hex(s,n){return length(s)==n && s~/^[a-f0-9]+$$/} \
	      NR==1{if($$0!="commit\tpatch_sha256\tsource_sha256\tcodec_sha256\tresults_sha256\tinputs_sha256")exit 1;next} \
	      NR==2{if(NF!=6 || !hex($$1,40) || ($$2!="none" && !hex($$2,64)) || !hex($$3,64) || !hex($$4,64) || $$5!=table || $$6!=inputs)exit 1; \
	        print $$1 FS $$2 FS $$3} END{if(NR!=2)exit 1}' "$$d/benchmark.tsv"); \
	  printf '%s\n' "$$id" >>"$$t/ids"; \
	  awk -F '\t' -v i="$$i" -v id="$$id" 'BEGIN{OFS=FS} NR>1 && $$2~/^(100|250|3000|10000)$$/{ \
	    print i,id,$$1,$$2,$$3,$$5,$$6,$$7,$$16;r=$$2;n[r]++;k[r]+=$$3;v[r]+=$$5;g[r]+=$$6;p[r]+=$$7; \
	    if($$16!="NA"){s[r]+=$$16;a[r]++}} END{for(r in n){if(n[r]!=4 || a[r]!=3)exit 1; \
	      printf "%d\t%s\tmean\t%d\t%.8f\t%.8f\t%.8f\t%.8f\t%.8f\n",i,id,r,k[r]/4,v[r]/4,g[r]/4,p[r]/4,s[r]/3}}' \
	    "$$d/results.tsv" | sort -k6,6n -k5,5 >>"$$t/out"; \
	done; test "$$i" -ge 2; test "$$(cut -f1,2 "$$t/ids" | sort -u | wc -l)" -eq "$$i"; \
	test ! -d "$(TREND_TABLE)"; mv "$$t/out" "$(TREND_TABLE)"

test-history:
	@t=$$(mktemp -d "$(BUILD_DIR)/trendtest.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for n in 1 2 3; do d="$$t/$$n"; mkdir "$$d"; cp "$(GALLERY)"/{inputs,results}.tsv "$$d"; \
	  h=$$(shasum -a 256 <"$$d/results.tsv"|cut -d' ' -f1); j=$$(shasum -a 256 <"$$d/inputs.tsv"|cut -d' ' -f1); \
	  printf 'commit\tpatch_sha256\tsource_sha256\tcodec_sha256\tresults_sha256\tinputs_sha256\n%040d\tnone\t%064d\t%064d\t%s\t%s\n' "$$n" "$$n" "$$n" "$$h" "$$j" >"$$d/benchmark.tsv"; done; \
	run() { $(MAKE) -s quality-history TREND_RUNS="$$t/1 $$t/2 $$t/$$1" TREND_TABLE="$$t/history" >"$$t/log" 2>&1; }; \
	run 3; awk -F '\t' 'NR>1 && $$5=="mean"{s[$$1,$$6]=$$8;means++} END{if(NR!=61 || means!=12 || s[1,100]!=s[3,100])exit 1}' "$$t/history"; \
	cp "$$t/history" "$$t/good"; if run 2; then exit 1;fi; \
	awk 'BEGIN{FS=OFS="\t"} NR==2{$$6+=1}1' "$$t/2/results.tsv" >"$$t/3/results.tsv"; if run 3;then exit 1;fi; \
	cmp "$$t/history" "$$t/good"; echo "PASS: three commits, four rates, identical means, duplicate and changed evidence"

# Compare each source with its first observation instead of rounding or
# discarding small intermediate losses. A rate mismatch is inconclusive.
DRIFT_LIMIT ?= 0.25
DRIFT_REPORT ?= $(BUILD_DIR)/drift.tsv
.PHONY: check-drift test-drift
check-drift:
	@export LC_ALL=C; t=$$(mktemp "$(BUILD_DIR)/drift.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	awk -F '\t' -v limit="$(DRIFT_LIMIT)" -v bp="$(RATE_LIMIT_BP)" \
	  'function fail(){bad=1;exit 1}function numeric(x){return x~/^-?[0-9]+([.][0-9]+)?([Ee][+-]?[0-9]+)?$$/ && x+0<1e50 && x+0> -1e50} \
	   BEGIN{OFS=FS;if(!numeric(limit) || limit<=0 || bp!~/^[0-9]+$$/ || bp>10000)fail(); \
	     print "order","clip","target_kbps","metric","step_delta","cumulative_delta","status"} \
	   NR==1{if(NF!=11 || $$1!="order" || $$7!="kbps" || $$8!="vmaf" || $$9!="neg")fail(); next} \
	   {if(NF!=11 || $$1!~/^[1-9][0-9]*$$/ || $$1<last || $$1>last+1 || !numeric($$7) || $$7<=0 || !numeric($$8) || !numeric($$9))fail(); \
	    last=$$1;if($$5=="mean")next;k=$$5 SUBSEP $$6;if(++seen[k]!=$$1)fail(); \
	    if($$1==1)rate[k]=$$7;diff=$$7-rate[k];if(diff<0)diff=-diff; \
	    if(diff*10000>bp*rate[k])unmatched[k]=1; \
	    for(i=8;i<=9;i++){if($$1==1)base[k,i]=$$i;else{delta=$$i-base[k,i];step=$$i-prev[k,i]; \
	      status=unmatched[k]?"rate_mismatch":(delta<=-limit+1e-10?"loss":"ok"); \
	      printf "%d\t%s\t%d\t%s\t%.8f\t%.8f\t%s\n",$$1,$$5,$$6,(i==8?"vmaf":"neg"),step,delta,status}prev[k,i]=$$i}} \
	   END{if(bad || last<2)exit 1;for(k in seen){if(seen[k]!=last)exit 1;n++}if(!n)exit 1}' "$(TREND_TABLE)" >"$$t"; \
	test ! "$(DRIFT_REPORT)" -ef "$(TREND_TABLE)"; test ! -d "$(DRIFT_REPORT)"; mv "$$t" "$(DRIFT_REPORT)"; \
	awk -F '\t' 'NR>1 && $$7!="ok"{print >"/dev/stderr";bad=1}END{exit bad}' "$(DRIFT_REPORT)"

test-drift:
	@t=$$(mktemp -d "$(BUILD_DIR)/drifts.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s check-drift TREND_TABLE="$$t/table" DRIFT_REPORT="$$t/out" RATE_LIMIT_BP=100 DRIFT_LIMIT=0.25 >"$$t/log" 2>&1; }; \
	printf 'order\tcommit\tpatch_sha256\tsource_sha256\tclip\ttarget_kbps\tkbps\tvmaf\tneg\trgb_psnr\tapsnr\n' >"$$t/table"; \
	row() { printf '%s\tc%s\tnone\ts\tvideo\t100\t%s\t%s\t%s\t20\t30\n' "$$1" "$$1" "$$2" "$$3" "$$4" >>"$$t/table"; }; \
	row 1 100 20 15; row 2 101 19.875 15.01; run; row 3 100 19.75 15; if run;then exit 1;fi; \
	grep -q 'vmaf.*-0.12500000.*-0.25000000.*loss' "$$t/out"; grep -q 'neg.*ok' "$$t/out"; \
	sed '$$d' "$$t/table" >"$$t/prev"; mv "$$t/prev" "$$t/table"; row 3 102 20 15; if run;then exit 1;fi; \
	grep -q rate_mismatch "$$t/out"; row 4 100 20 nan; if run;then exit 1;fi; \
	echo "PASS: two subthreshold losses, exact boundary, independent NEG, rate mismatch and invalid score"

# Portable replay evidence. Keep the start model, every metric and enough
# information to reproduce the tested revision. Hash large outputs in place.
RUN_ARCHIVE ?= $(GALLERY).evidence
ARCHIVE_SHA256 ?=
.PHONY: archive-run verify-run-archive test-run-archive
archive-run: verify-benchmark
	@$(MAKE) -s release-coverage metric-versions
	@export LC_ALL=C; dst="$(abspath $(RUN_ARCHIVE))"; test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/run" "$$t/run/build"; a="$$t/run"; \
	if test -n "$(BENCHMARK_PATCH)"; then cp "$(BENCHMARK_PATCH)" "$$a/experiment.patch"; fi; \
	(cd "$(GALLERY)"; test ! -d .evaluating; cp build/aaa10_weights.bin "$$a/build/"; \
	  cp inputs.tsv results.tsv benchmark.tsv versions.tsv executables.tsv "$$a"; \
	  { read -r header; while read -r c r rest; do \
	    [[ "$$c" =~ ^[a-zA-Z0-9_-]+$$ && "$$r" =~ ^[1-9][0-9]*$$ ]]; f=$$c"_"$$r; \
	    cp "$$f".{json,psnr,ssim,log} "$$a"; shasum -a 256 "$$f.aaa" "$$f.pcm"; \
	  done; } <results.tsv >"$$a/outputs.sha256"; test ! -d .evaluating); \
	(cd "$$a"; find . -type f | sort | while read -r f; do shasum -a 256 "$$f"; done >"$$t/index"; mv "$$t/index" archive.sha256); \
	$(MAKE) -s verify-run-archive RUN_ARCHIVE="$$a" ARCHIVE_SHA256=; test ! -e "$$dst"; mv "$$a" "$$dst"

verify-run-archive:
	@export LC_ALL=C; t=$$(mktemp -d "$(abspath $(BUILD_DIR))/inventory.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cd "$(RUN_ARCHIVE)"; test -s archive.sha256; test -z "$$(find . -type l -print)"; \
	find . -type f ! -path ./archive.sha256 | sort | while IFS= read -r f;do shasum -a 256 "$$f";done >"$$t/index"; \
	cmp archive.sha256 "$$t/index"; sha=$$(shasum -a 256 <archive.sha256|cut -d' ' -f1); \
	test -z "$(ARCHIVE_SHA256)" || test "$$sha" = "$(ARCHIVE_SHA256)"; \
	patch=none; if test -f experiment.patch; then patch=$$(shasum -a 256 <experiment.patch | cut -d' ' -f1); fi; \
	test "$$patch" = "$$(awk 'NR==2{print $$2}' benchmark.tsv)"; \
	model=$$(shasum -a 256 <build/aaa10_weights.bin | cut -d' ' -f1); \
	awk -v h="$$model" 'NR>1{if($$19!=h)exit 1;n++}END{if(n<16)exit 1}' results.tsv; \
	echo "Archive SHA256 $$sha"

test-run-archive: verify-run-archive
	@t=$$(mktemp -d "$(BUILD_DIR)/bundle.XXXXXX"); trap 'rm -rf "$$t"' EXIT; cp -R "$(RUN_ARCHIVE)" "$$t/copy"; \
	run() { $(MAKE) -s verify-run-archive RUN_ARCHIVE="$$t/copy" "$$@" >"$$t/log" 2>&1; }; run; \
	if run ARCHIVE_SHA256=wrong; then exit 1;fi; \
	for f in benchmark.tsv build/aaa10_weights.bin video_100.log outputs.sha256;do \
	  cp "$$t/copy/$$f" "$$t/ref"; printf X >>"$$t/copy/$$f"; if run;then exit 1;fi; mv "$$t/ref" "$$t/copy/$$f";done; \
	rm "$$t/copy/video_250.json"; if run;then exit 1;fi; echo "PASS: external pin and five evidence mutations"

# Internalize all symbols except one root before removing dead definitions.
# This retains indirect worker callbacks and globals reached via pointers.
EXPORT_OBJECTS := $(MLIR_OBJS) $(filter-out $(BUILD_DIR)/llvm_main.o $(BUILD_DIR)/llvm_inspect.o $(BUILD_DIR)/llvm_net.o,$(LLVM_OBJS))
.PHONY: native-exports test-exports
native-exports: $(EXPORT_OBJECTS)
	@t=$$(mktemp -d "$(BUILD_DIR)/exports.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(LLVM_PREFIX)/bin/llvm-link $(EXPORT_OBJECTS:.o=.opt.bc) -o "$$t/joint.bc"; \
	for mode in decode train; do \
	  name=aaa_$$mode"_file"; \
	  $(OPT) -passes=internalize,globaldce,verify -internalize-public-api-list="$$name" <"$$t/joint.bc" -o "$$t/$$mode.bc"; \
	  $(OPT) -S <"$$t/$$mode.bc" >"$$t/$$mode.ll"; \
	  $(LLC) $(LLC_FLAGS) "$$t/$$mode.bc" -o "$$t/$$mode.o"; \
	  test "$$($(LLVM_PREFIX)/bin/llvm-nm --defined-only --extern-only -j "$$t/$$mode.o" | sed 's/^_//')" = "$$name"; \
	  if grep -Eq '^declare .*@aaa' "$$t/$$mode.ll"; then exit 1;fi; \
	done; mv "$$t"/{decode,train}.{ll,o} "$(BUILD_DIR)"

test-exports: native-exports check-checkpoint
	@t=$$(mktemp -d "$(abspath $(BUILD_DIR))/isolate.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/test_exports.ll -o "$$t/main.bc"; $(LLC) $(LLC_FLAGS) "$$t/main.bc" -o "$$t/main.o"; \
	$(LINKER) "$$t/main.o" "$(BUILD_DIR)/train.o" "$(BUILD_DIR)/decode.o" $(LINK_FLAGS) -o "$$t/check"; \
	unset AAA_TRAIN_IMPORT AAA_TRAIN_AT AAA_TRAIN_EXPORT; cd "$$t"; \
	./check "$(abspath $(GALLERY))/video_100.aaa" /dev/null pcm "$(abspath $(MEDIA))/video.gbr" "$(abspath $(MEDIA))/video.pcm" weights; \
	cmp pcm "$(abspath $(GALLERY))/video_100.pcm"; cmp weights "$(abspath $(GALLERY_WEIGHTS))"; \
	echo "PASS: isolated decoder PCM and cold 300 step training weight identity"

.PHONY: test-neutral
native-test: test-neutral
test-neutral: $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@$(OPT) $(OPT_FLAGS) tests/test_neutral.ll -o $(BUILD_DIR)/test_neutral.bc
	@$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/test_neutral.bc -o $(BUILD_DIR)/test_neutral.o
	@$(LINKER) $(BUILD_DIR)/test_neutral.o $^ $(LINK_FLAGS) -o $(BUILD_DIR)/test_neutral
	@$(BUILD_DIR)/test_neutral
	@echo "PASS: exact neutral, tapered, saturated zero error RGB gradients and both band boundaries"

# Numeric contracts link the same optimized objects used by the native CLI.
$(BUILD_DIR)/check_%: tests/check_%.ll $(MLIR_OBJS) Makefile
	$(OPT) $(OPT_FLAGS) $< -o $@.bc
	$(LLC) $(LLC_FLAGS) $@.bc -o $@.o
	$(LINKER) $@.o $(MLIR_OBJS) $(LINK_FLAGS) -o $@

.PHONY: test-softsign
test-softsign: $(BUILD_DIR)/check_softsign
	@$<
	@echo PASS: softsign

.PHONY: test-silu
test-silu: $(BUILD_DIR)/check_silu
	@$<
	@echo PASS: silu

.PHONY: test-monotonic
test-monotonic: $(BUILD_DIR)/check_monotonic
	@$<
	@echo PASS: monotonic

.PHONY: test-ties
test-ties: $(BUILD_DIR)/check_ties
	@$<
	@echo PASS: ties

.PHONY: test-clipping
test-clipping: $(BUILD_DIR)/check_clipping
	@$<
	@echo PASS: clipping

.PHONY: test-nearest
test-nearest: $(BUILD_DIR)/check_nearest
	@$<
	@echo PASS: nearest

.PHONY: test-coupling
test-coupling: $(BUILD_DIR)/check_coupling
	@$<
	@echo PASS: coupling

# Audit effective optimized IR as well as backend options.
NATIVE_BC = $(MLIR_OBJS:.o=.opt.bc) $(LLVM_OBJS:.o=.opt.bc)
.PHONY: audit-contraction test-contraction
audit-contraction: $(MLIR_OBJS) $(LLVM_OBJS)
	@t=$$(mktemp "$(BUILD_DIR)/float.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	for bc in $(NATIVE_BC); do $(OPT) -S -passes=verify "$$bc" -o -; done >"$$t"; \
	printf '%s\n' '$(LLC_FLAGS)' >>"$$t"; \
	if grep -En '(^|[[:space:]])(fast|contract)([[:space:]]|$$)|@llvm\.(fma|fmuladd)\.|-fp-contract=(fast|on)|-enable-unsafe-fp-math|"unsafe-fp-math"="true"' "$$t"; then \
	  echo "Contraction in native build" >&2; exit 1; fi; \
	echo "PASS: $(words $(NATIVE_BC)) native modules without implicit or explicit contraction"
test-contraction: audit-contraction
	@t=$$(mktemp "$(BUILD_DIR)/contract.XXXXXX"); trap 'rm -f "$$t" "$$t.out"' EXIT; \
	for flag in fast contract; do \
	  printf 'define float @probe(float %%x) { %%y = fmul %s float %%x, %%x\n ret float %%y }\n' "$$flag" >"$$t"; \
	  if $(MAKE) -s audit-contraction NATIVE_BC="$$t" >"$$t.out" 2>&1; then exit 1; fi; \
	  grep -q 'Contraction in native build' "$$t.out"; rm -f "$$t.out"; \
	done; echo 'PASS: both disallowed floating flags rejected'

# llvm-link accepts some signature changes through opaque pointers.
ABI_KERNELS = $(MLIR_OBJS:.o=.ll)
ABI_CALLERS = $(LLVM_SRCS)
.PHONY: audit-bare-abi test-bare-abi
audit-bare-abi: $(MLIR_OBJS:.o=.ll)
	@t=$$(mktemp -d "$(BUILD_DIR)/abi.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for f in $(ABI_KERNELS); do $(OPT) -S -passes=verify "$$f" -o -; done >"$$t/k"; \
	for f in $(ABI_CALLERS); do $(OPT) -S -passes=verify "$$f" -o -; done >"$$t/c"; \
	awk '/^(declare|define) .*@aaa/ { \
	  sig=$$0; sub(/^[^ ]+ /,"",sig); sub(/\).*/,")",sig); gsub(/ %[-A-Za-z0-9_.]+/,"",sig); \
	  name=sig; sub(/^.*@/,"",name); sub(/\(.*/,"",name); \
	  if ($$1=="define") { if (NR==FNR) { kernel[name]=1; if (sig ~ /[{}]/) bad=1 } else localdef[name]=1; \
	    if (name in def) bad=1; def[name]=sig; } \
	  else { if ((name in decl) && decl[name]!=sig) bad=1; decl[name]=sig } \
	} END { for (n in decl) { if (n in localdef) continue; \
	  if (!(n in kernel) || decl[n]!=def[n]) {print "ABI mismatch",decl[n],def[n]; bad=1} else checked++ } \
	  if (bad || !checked) exit 1; print "PASS:",checked,"matching MLIR imports" }' "$$t/k" "$$t/c"
test-bare-abi: audit-bare-abi
	@t=$$(mktemp -d "$(BUILD_DIR)/badabi.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for arg in i32 ptr; do \
	  printf 'declare void @aaa_joint_kan(ptr, ptr, ptr, i64, %s)\n' "$$arg" >"$$t/bad.ll"; \
	  if $(MAKE) -s audit-bare-abi ABI_CALLERS="$$t/bad.ll" >"$$t/log" 2>&1; then exit 1; fi; \
	  grep -q 'ABI mismatch.*aaa_joint_kan' "$$t/log"; \
	done; echo 'PASS: rejected wrong scalar width and pointer substitution'

TRACE_CLIP ?= video
TRACE_RATE ?= 100
TRACE_STEM = $(TRACE_CLIP)_$(TRACE_RATE)
JOINT_OBJS = $(filter-out $(BUILD_DIR)/llvm_codec.o $(BUILD_DIR)/llvm_bitstream.o,$(LLVM_OBJS)) $(MLIR_OBJS)
$(BUILD_DIR)/trace_joint: tests/joint_trace.ll src/llvm/codec.ll src/llvm/bitstream.ll Makefile $(JOINT_OBJS)
	@{ echo 'declare void @entropy_observe(i32, i32, i32, i32)'; echo 'declare void @context_observe(i32, i64, i64, i32, i32)'; \
	  sed -e '/^define void @aaa10_reference(/,/^}/ {' -e '/call void @llvm.memset.*ptr %state, i8 0, i64 512/a\
  %initial_hash = call i32 @aaa_checksum32(ptr %state, i64 512)' -e '/^  ret void/i\
  %final_hash = call i32 @aaa_checksum32(ptr %state, i64 512)\
  call void @context_observe(i32 %mode, i64 %count, i64 %width, i32 %initial_hash, i32 %final_hash)' -e '}' \
	    -e '/^define i32 @rc_dec_bit_neural(/,/^}/ {' -e '/^  ret i32 %res/i\
  call void @entropy_observe(i32 %p0, i32 %res, i32 %rng, i32 %bound)' -e '}' src/llvm/bitstream.ll; \
	} | $(OPT) $(OPT_FLAGS) -o "$@.bits.bc"
	@$(LLC) $(LLC_FLAGS) "$@.bits.bc" -o "$@.bits.o"
	@{ echo 'declare void @joint_hits(ptr, i64)'; echo 'declare void @entropy_frame()'; \
	  echo 'declare void @influence(ptr, ptr)'; \
	  sed -e '/^origin_decode:$$/a\
  call void @influence(ptr %joint_q, ptr %w)' -e '/^  %rc *= call i32 @decode_packet/a\
  call void @entropy_frame()' -e '/^restore_kan:$$/a\
  call void @joint_hits(ptr %joint_q, i64 %ik64)' src/llvm/codec.ll; \
	} | $(OPT) $(OPT_FLAGS) -o "$@.codec.bc"
	@$(LLC) $(LLC_FLAGS) "$@.codec.bc" -o "$@.codec.o"
	@$(OPT) $(OPT_FLAGS) "$<" -o "$@.bc"
	@$(LLC) $(LLC_FLAGS) "$@.bc" -o "$@.o"
	@$(LINKER) "$@.o" "$@.codec.o" "$@.bits.o" $(JOINT_OBJS) $(LINK_FLAGS) -o "$@"

# Compare complete native reconstructions without storing two RGB copies.
.PHONY: trace-joint test-hits
trace-joint: $(BUILD_DIR)/trace_joint $(BUILD_DIR)/aaa
	@mkdir -p "$(TRACE_DIR)"; t=$$(mktemp -d "$(TRACE_DIR)/joint.XXXXXX"); \
	ref=; obs=; cmp_pid=; trap 'for p in $$ref $$obs $$cmp_pid; do kill "$$p" 2>/dev/null || :; done; rm -rf "$$t"' EXIT; \
	src="$(GALLERY)/$(TRACE_STEM).aaa"; test -s "$$src"; mkfifo "$$t/a" "$$t/b"; \
	$(BUILD_DIR)/aaa decode "$$src" "$$t/a" 3 "$$t/a.pcm" >"$$t/base" & ref=$$!; \
	$(BUILD_DIR)/trace_joint decode "$$src" "$$t/b" 3 "$$t/b.pcm" >"$$t/raw" & obs=$$!; \
	cmp "$$t/a" "$$t/b" & cmp_pid=$$!; wait "$$ref"; ref=; wait "$$obs"; obs=; wait "$$cmp_pid"; cmp_pid=; cmp "$$t/a.pcm" "$$t/b.pcm"; \
	mv "$$t/raw" "$(TRACE_DIR)/$(TRACE_STEM).raw"
test-hits: trace-joint
	@export LC_ALL=C; f="$(TRACE_DIR)/$(TRACE_STEM)"; frames=300; if test "$(TRACE_CLIP)" = sample-10s; then frames=303; fi; \
	awk -v n="$$frames" 'BEGIN {OFS="\t"; print "frame","key","zero_mask","zero_count","inter_hits","inter_symbols","hit_ratio"} \
	  $$1=="HIT" { if (NF!=4 || $$2!~/^[01]$$/ || $$3!~/^[0-9]+$$/ || $$3>1023 || $$4!~/^[0-9]+$$/ || (!i && !$$2)) exit 1; \
	    m=$$3; c=0; while(m){c+=m%2; m=int(m/2)} if(c!=$$4)exit 1; \
	    if(!$$2){hits+=c; total+=10} print i++, $$2,$$3,c,hits+0,total+0,(total?sprintf("%.9f",hits/total):"NA") } \
	  END {if(i!=n || !total) exit 1}' "$$f.raw" >"$$f.hits.tmp"; \
	mv "$$f.hits.tmp" "$$f.hits.tsv"; tail -1 "$$f.hits.tsv"; echo "PASS: joint residual masks and exact RGB and PCM"

.PHONY: test-confidence
test-confidence: trace-joint
	@export LC_ALL=C; f="$(TRACE_DIR)/$(TRACE_STEM)"; frames=300; if test "$(TRACE_CLIP)" = sample-10s; then frames=303; fi; \
	awk -v n="$$frames" 'BEGIN {OFS="\t"; OFMT="%.12g"; print "frame","bits","max_q12_sum","observed_q12_sum","mean_confidence","mean_assigned"} \
	  $$1=="PROB" { if (NF!=4 || $$2!~/^[0-9]+$$/ || !$$2 || $$3!~/^[0-9]+$$/ || $$4!~/^[0-9]+$$/ || $$3<2048*$$2 || $$3>4096*$$2 || $$4>$$3) exit 1; \
	    b+=$$2; c+=$$3; v+=$$4; print i++,$$2,$$3,$$4,$$3/(4096*$$2),$$4/(4096*$$2) } \
	  END {if(i!=n || !b) exit 1; print "all",b,c,v,c/(4096*b),v/(4096*b)}' "$$f.raw" >"$$f.prob.tmp"; \
	mv "$$f.prob.tmp" "$$f.prob.tsv"; tail -1 "$$f.prob.tsv"; echo "PASS: entropy confidence and exact RGB and PCM"

.PHONY: test-influence
test-influence: trace-joint
	@export LC_ALL=C; f="$(TRACE_DIR)/$(TRACE_STEM)"; frames=300; if test "$(TRACE_CLIP)" = sample-10s; then frames=303; fi; \
	awk -v n="$$frames" 'BEGIN {OFS="\t"; OFMT="%.12g"; print "frame","first_six_to_last_four","last_four_to_first_six"} \
	  function valid(x){return x~/^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$$/ && x<1e30} \
	  $$1=="INFL" {if (NF!=3 || !valid($$2) || !valid($$3)) exit 1; a+=$$2; b+=$$3; print i++,$$2,$$3} \
	  END {if(i!=n || !a || !b) exit 1; print "mean",a/n,b/n}' "$$f.raw" >"$$f.infl.tmp"; \
	mv "$$f.infl.tmp" "$$f.infl.tsv"; tail -1 "$$f.infl.tsv"; echo "PASS: bidirectional sensitivity and exact RGB and PCM"

.PHONY: test-dimensions
test-dimensions: $(BUILD_DIR)/mlir_neural_av_ae.ll tests/width.mlir
	@t=$$(mktemp -d "$(BUILD_DIR)/width.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed -n '/^define void @aaa_joint_shift(/,/^}/p' "$<" >"$$t/shift"; \
	grep -q 'mul i64 ' "$$t/shift"; grep -q 'add i64 ' "$$t/shift"; \
	test "$$(grep -c 'getelementptr .*i64 %' "$$t/shift")" -ge 3; \
	if grep -q 'trunc i64 .* to i32' "$$t/shift"; then exit 1; fi; \
	for bits in 64 32; do \
	  $(MLIR_OPT) tests/width.mlir --convert-arith-to-llvm="index-bitwidth=$$bits" $(MLIR_PASSES) | \
	    $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) -o "$$t/index.bc"; \
	  $(LLC) $(LLC_FLAGS) "$$t/index.bc" -o "$$t/index.o"; $(LINKER) "$$t/index.o" $(LINK_FLAGS) -o "$$t/check"; \
	  rc=0; "$$t/check" || rc=$$?; \
	  if test $$bits = 64; then test $$rc = 0; else test $$rc = 1; fi; \
	done; echo "PASS: native joint addressing and deliberate 32 bit index overflow"

LOWERING_INPUTS = $(MLIR_CPU_SRCS)
.PHONY: audit-dialects test-dialects
audit-dialects:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/dialect.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for f in $(LOWERING_INPUTS); do \
	  $(MLIR_OPT) "$$f" $(MLIR_PASSES) --mlir-print-op-generic >"$$t/ir"; \
	  sed -nE 's/^[[:space:]]*(%[^ ]+ = )?"([^"]+)"\(.*/\2/p' "$$t/ir" >"$$t/ops"; \
	  if grep -Ev '^(builtin\.module|llvm\..+)$$' "$$t/ops" >"$$t/left"; then \
	    echo "Residual operations in $$f" >&2; sort -u "$$t/left" >&2; exit 1; fi; \
	  grep -q '^llvm\.func$$' "$$t/ops"; \
	  $(MLIR_TRANSLATE) --mlir-to-llvmir "$$t/ir" | $(OPT) -passes=verify -disable-output; \
	  echo "PASS: $$f ($$(wc -l <"$$t/ops") operations)"; \
	done
test-dialects: audit-dialects
	@t=$$(mktemp -d "$(BUILD_DIR)/unlowered.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	if $(MAKE) -s audit-dialects MLIR_PASSES= LOWERING_INPUTS=tests/width.mlir >"$$t/log" 2>&1; then exit 1; fi; \
	grep -q '^arith.muli$$' "$$t/log"; grep -q '^func.func$$' "$$t/log"; echo "PASS: identified unlowered operations"

.PHONY: test-lowering-reports
test-lowering-reports:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/report.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	out="$$t/mlir_nash_adapt.ll"; \
	run() { $(MAKE) -s BUILD_DIR="$$t" "$$out" "$$@" >"$$t/log" 2>&1; }; \
	for stage in mlir-opt mlir-translate verify; do \
	  case $$stage in mlir-opt) arg=MLIR_PASSES=--no-such-aaa-pass;; mlir-translate) arg=MLIR_TRANSLATE=false;; verify) arg=OPT=false;; esac; \
	  if run "$$arg"; then exit 1; fi; test ! -e "$$out"; \
	  grep -Fxq 'module=src/mlir/nash_adapt.mlir' "$$out.failure"; grep -Fxq "stage=$$stage" "$$out.failure"; \
	  if test "$$stage" = mlir-opt; then grep -q 'no-such-aaa-pass' "$$out.failure"; fi; \
	done; run; test -s "$$out"; test ! -e "$$out.failure"; echo 'PASS: three failure stages, clean successful retry'

.PHONY: test-canonicalization
test-canonicalization: $(MLIR_OBJS) tests/pipeline.ll
	@t=$$(mktemp -d "$(BUILD_DIR)/canon.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/pipeline.ll -o "$$t/main.bc"; $(LLC) $(LLC_FLAGS) "$$t/main.bc" -o "$$t/main.o"; \
	$(LINKER) "$$t/main.o" $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/base"; "$$t/base" >"$$t/ref"; \
	test "$$(wc -c <"$$t/ref")" -eq 1896448; \
	for f in $(MLIR_CPU_SRCS); do \
	  obj="$$t/$$(basename "$$f").o"; \
	  $(MLIR_OPT) "$$f" --canonicalize --cse $(MLIR_PASSES) --convert-ub-to-llvm --reconcile-unrealized-casts | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	    $(OPT) -mtriple=$(TARGET_TRIPLE) $(SYNTH_OPT) | $(LLC) $(LLC_FLAGS) -o "$$obj"; \
	done; $(LINKER) "$$t/main.o" "$$t"/*.mlir.o $(LINK_FLAGS) -o "$$t/alt"; \
	"$$t/alt" >"$$t/new"; cmp "$$t/ref" "$$t/new"; shasum -a 256 <"$$t/ref"; \
	echo 'PASS: 512 shared vectors, inverse summaries, gradients and full temporal state'

.PHONY: test-reduction-order
test-reduction-order: $(MLIR_OBJS:.o=.ll) tests/reductions.mlir tests/reductions.ll
	@t=$$(mktemp -d "$(BUILD_DIR)/reduce.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	grep -h 'call .*@llvm.vector.reduce.fadd' $(MLIR_OBJS:.o=.ll) >"$$t/calls"; \
	if grep -Ev 'call float @llvm.vector.reduce.fadd.v(4|6|10|24)f32\(' "$$t/calls"; then exit 1; fi; \
	for n in 4 6 10 24; do grep -q "reduce.fadd.v$$n"f32 "$$t/calls"; done; \
	$(MLIR_OPT) tests/reductions.mlir $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/sum.ll"; \
	for m in "$$t/sum" tests/reductions; do \
	  $(OPT) $(OPT_FLAGS) "$$m.ll" | $(LLC) $(LLC_FLAGS) -o "$$t/$$(basename "$$m").o"; \
	done; $(LINKER) "$$t"/*.o $(LINK_FLAGS) -o "$$t/check"; "$$t/check"; \
	echo "PASS: $$(wc -l <"$$t/calls") ordered calls and four cancellation probes"

SHUFFLE_FILES = $(MLIR_OBJS:.o=.ll)
.PHONY: audit-shuffles test-shuffles
audit-shuffles: $(MLIR_OBJS:.o=.ll)
	@for f in $(SHUFFLE_FILES); do $(OPT) -passes=verify -disable-output "$$f"; done; \
	awk '/ = shufflevector / { \
	  sub(/^.*shufflevector </,""); width=$$1+0; empty=($$0~/[>] poison,/); \
	  if (!width || $$0~/[>] undef,/ || $$0~/^[^,]+> poison,/) bad=1; \
	  sub(/^[^,]+, [^,]+, </,""); n=$$1+0; sub(/^[^>]+> /,""); \
	  if (!n) bad=1; if ($$0!="zeroinitializer") { \
	    gsub(/[<>]/,""); k=split($$0,a,", "); if (k!=n) bad=1; \
	    for (i=1;i<=k;i++) { if (a[i]!~/^i32 [0-9]+$$/) bad=1; sub(/^i32 /,"",a[i]); \
	      if (a[i]+0>=(empty?width:2*width)) bad=1 } } \
	  if (bad) {print "Unsafe shuffle",FILENAME,FNR; exit 1} lanes+=n; calls++ \
	} END {if (bad || !calls) exit 1; print "PASS:",calls,"shuffles,",lanes,"defined mask lanes"}' $(SHUFFLE_FILES)
test-shuffles: audit-shuffles
	@t=$$(mktemp -d "$(BUILD_DIR)/mask.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for choice in 2 poison; do \
	  printf 'define <1 x float> @probe(<2 x float> %%a) {\n %%b = shufflevector <2 x float> %%a, <2 x float> poison, <1 x i32> <i32 %s>\n ret <1 x float> %%b\n}\n' "$$choice" >"$$t/mask.ll"; \
	  if $(MAKE) -s audit-shuffles SHUFFLE_FILES="$$t/mask.ll" >"$$t/log" 2>&1; then exit 1; fi; \
	  grep -q 'Unsafe shuffle' "$$t/log"; \
	done; echo 'PASS: rejected poison input selection and poison mask'

# Outlined memrefs currently cross the kernel boundary as generic pointers.
# A future explicit memory space must change both the host and device ABI.
.PHONY: test-address-spaces
test-address-spaces:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/spaces.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(MLIR_OPT) src/mlir/gpu_kernels.mlir $(MLIR_GPU_OUTLINE_PASSES) -o "$$t/outline"; \
	awk '/gpu.func @aaa/ { name=$$2; sub(/\(.*/,"",name); print name,2*gsub(/memref</,"") }' "$$t/outline" | sort >"$$t/host"; \
	test "$$(wc -l <"$$t/host")" -eq 2; \
	audit() { awk '/!llvm\.ptr<|llvm\.addrspacecast|llvm\.(ptrtoint|inttoptr)/ { bad=1 } \
	  /llvm.func @aaa/ {name=$$2; sub(/\(.*/,"",name); n=gsub(/!llvm.ptr/,""); if (!n) bad=1; print name,n } \
	  END {if(bad)exit 1}' "$$1" | sort >"$$t/device" && cmp "$$t/host" "$$t/device"; }; \
	for target in nvvm rocdl; do \
	  $(MLIR_OPT) "$$t/outline" --pass-pipeline="builtin.module(gpu.module(convert-gpu-to-$$target,reconcile-unrealized-casts))" -o "$$t/out"; \
	  audit "$$t/out"; sed 's/!llvm.ptr/!llvm.ptr<3>/g' "$$t/out" >"$$t/bad"; \
	  if audit "$$t/bad"; then exit 1; fi; echo "PASS: $$target generic descriptors, rejected workgroup substitution"; \
	done

.PHONY: test-decode-modes
test-decode-modes: $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/modes.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	a="$(abspath $(BUILD_DIR))/aaa"; cd "$$t"; "$$a" decode-modes >report; \
	grep -q '^native.*G B R' report; grep -q '^display.*--width W --height H.*8192' report; \
	grep -q '^cadence.*--fps N or N/D.*1000000' report; grep -q '^pcm.*native samples' report; \
	if "$$a" decode-modes extra >usage; then exit 1; fi; \
	grep -q 'aaa decode-modes' usage; test ! -e extra; echo 'PASS: four mode descriptions without media, rejected extra path'

.PHONY: test-exit-codes
test-exit-codes: $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/exit.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	a="$(abspath $(BUILD_DIR))/aaa"; cd "$$t"; \
	status() { expected=$$1; shift; rc=0; "$$a" "$$@" >log 2>&1 || rc=$$?; \
	  if test "$$rc" != "$$expected"; then echo "Unexpected status $$rc for $$*"; exit 1; fi; }; \
	status 0 layout 1920 1080; status 0 decode-modes; status 1; \
	grep -q '^0 .*Completed' log; grep -q '^1 .*Usage' log; grep -q '^2 .*Invalid' log; \
	status 1 inspect missing; status 1 decode missing out; status 1 decode missing out --fps 1/0; \
	status 2 layout 1 1; status 2 decode missing out 17; \
	status 2 encode-cbr missing out 1920 1080 30 0; \
	status 2 encode-cbr missing out 1920 1080 30 100 3 pcm 44100 3; \
	test ! -e out; echo "PASS: ten CLI statuses, no unintended output"

.PHONY: test-resume
test-resume: $(BUILD_DIR)/aaa $(BUILD_DIR)/pcm_score check-checkpoint
	@t=$$(mktemp -d "$(abspath $(BUILD_DIR))/restart.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	g="$$t/out"; run() { $(MAKE) -s native-evaluate RESUME=1 CLIPS=video RATES=100 GALLERY="$$g" >"$$t/log"; }; \
	run; grep -qx 'Encoding video_100' "$$t/log"; cp "$$g/results.tsv" "$$t/saved"; \
	cp "$$g/video_100.aaa" "$$t/stream"; rm "$$g/results.tsv" "$$g/inputs.tsv"; \
	run; grep -qx 'Reused video_100' "$$t/log"; cmp "$$g/results.tsv" "$$t/saved"; \
	printf 'corrupt\n' >>"$$g/video_100.ssim"; run; grep -qx 'Encoding video_100' "$$t/log"; \
	cmp "$$g/video_100.aaa" "$$t/stream"; \
	if grep -q corrupt "$$g/video_100.ssim"; then exit 1; fi; \
	echo 'PASS: unassembled row recovered exactly, changed score file forced complete native reevaluation'

.PHONY: test-marker-abi
test-marker-abi: $(BUILD_DIR)/check_marker $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/marker.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for expected in disabled enabled disabled; do \
	  if test "$$expected" = enabled; then set -- exact; elif test -f "$$t/data"; then set -- one above; else set --; fi; \
	  "$<" "$$@" >"$$t/data"; "$(BUILD_DIR)/aaa" inspect "$$t/data" >"$$t/log"; \
	  grep -q "marker $$expected," "$$t/log"; \
	  if test "$$expected" = enabled; then n=1; else n=0; fi; \
	  grep -q "RGB analysis $$n/24, PCM analysis $$n/20" "$$t/log"; \
	done; echo 'PASS: trainer, both analysis kernels and inspector at exact marker and adjacent floats'

# Insert observers on actual nonzero basis evaluations in a test link.
KNOT_OBJS = $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(BUILD_DIR)/mlir_nash_adapt.o
$(BUILD_DIR)/trace_knots: tests/knot_trace.ll src/mlir/neural_av_ae.mlir src/llvm/codec.ll Makefile $(KNOT_OBJS)
	@sed -e '/^module {/a\
  func.func private @rgb_basis(index, f32, f32, f32, f32)\
  func.func private @knot_pair(index, f32, f32)\
  func.func private @history_pair(index, f32, f32)' \
	  -e '/%g = arith.subf %unit, %f : f32/a\
        func.call @history_pair(%a,%g,%f) : (index,f32,f32) -> ()' \
	  -e '/%l, %u, %fl, %fu = func.call @cross_basis(%x, %start, %edge)/a\
        scf.if %learn { } else { func.call @knot_pair(%l,%fl,%fu) : (index,f32,f32) -> () }' \
	  -e '/%l, %u, %fl, %fu = func.call @cross_basis(%x, %audioBase, %edge)/a\
              func.call @knot_pair(%l,%fl,%fu) : (index,f32,f32) -> ()' \
	  -e '/memref.store %e, %basis\[%b3\]/a\
                func.call @rgb_basis(%idx,%a,%b,%c,%e) : (index,f32,f32,f32,f32) -> ()' \
	  src/mlir/neural_av_ae.mlir | $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	  $(OPT) -mtriple=$(TARGET_TRIPLE) $(SYNTH_OPT) -o "$@.neural.bc"
	@{ echo 'declare void @emit_knots()'; sed '/^  %pcm_status = phi i32/a\
  call void @emit_knots()' src/llvm/codec.ll; } | $(OPT) $(OPT_FLAGS) -o "$@.codec.bc"
	@$(OPT) $(OPT_FLAGS) "$<" -o "$@.trace.bc"
	@for name in neural codec trace; do $(LLC) $(LLC_FLAGS) "$@.$$name.bc" -o "$@.$$name.o"; done
	@$(LINKER) "$@".{neural,codec,trace}.o $(KNOT_OBJS) $(LINK_FLAGS) -o "$@"

.PHONY: test-knots
test-knots: $(BUILD_DIR)/trace_knots $(BUILD_DIR)/aaa
	@export LC_ALL=C; mkdir -p "$(TRACE_DIR)"; t=$$(mktemp -d "$(TRACE_DIR)/knots.XXXXXX"); \
	pid=; trap 'if test -n "$$pid"; then kill "$$pid" 2>/dev/null || :; fi; rm -rf "$$t"' EXIT; \
	stream="$(GALLERY)/$(TRACE_STEM).aaa"; test -s "$$stream"; \
	for mode in aaa trace_knots; do \
	  mkfifo "$$t/$$mode"; openssl dgst -sha256 <"$$t/$$mode" >"$$t/$$mode.sha" & pid=$$!; \
	  "$(BUILD_DIR)/$$mode" decode "$$stream" "$$t/$$mode" 1 "$$t/$$mode.pcm" >"$$t/log"; wait "$$pid"; pid=; \
	done; cmp "$$t/aaa.sha" "$$t/trace_knots.sha"; cmp "$$t/aaa.pcm" "$$t/trace_knots.pcm"; \
	awk -v clip="$(TRACE_CLIP)" 'BEGIN{OFS="\t";print "scale","edge_or_feature","knot","visits"; \
	  frames=clip=="sample-10s"?303:300; audio=clip!="Big_Buck_Bunny_1080_10s_5MB"} \
	  $$1=="KNOT"{i=$$2; if(NF!=3 || $$3!~/^[0-9]+$$/ || seen[i]++)exit 1; \
	    if(i<90){s="temporal";base=0;w=9} else if(i>=3456&&i<3480){s="rgb_coarse";base=3456;w=4} \
	    else if(i>=3600 && i<3840){s=i<3720?"last_to_first":"first_to_last";base=i<3720?3600:3720;w=5} \
	    else if(i>=3840&&i<3960){s="pcm";base=3840;w=5} else exit 1; \
	    print s,int((i-base)/w),(i-base)%w,$$3; hits[s]+=$$3; n++} \
	  END{if(n!=474 || !hits["temporal"] || !hits["rgb_coarse"] || (audio&&!hits["pcm"]))exit 1; \
	    for(s in hits)if(s~/to_/ && (hits[s]<24*frames || hits[s]>48*frames))exit 1}' "$$t/log" >"$$t/report"; \
	mv "$$t/report" "$(TRACE_DIR)/$(TRACE_STEM).knots.tsv"; \
	echo 'PASS: 474 basis counters, matching RGB digests and PCM bytes'

# Frozen native decoder fixture. Do not silently replace the reference
# stream when evaluating another encoder revision.
X86_STREAM ?= $(GALLERY)/sample-10s_100.aaa
.PHONY: test-x86-fixture
test-x86-fixture: $(BUILD_DIR)/aaa
	@test "$(UNAME_M)" = x86_64; \
	t=$$(mktemp -d "$(BUILD_DIR)/x86.XXXXXX"); pid=; \
	trap 'if test -n "$$pid"; then kill "$$pid" 2>/dev/null || :; fi; rm -rf "$$t"' EXIT; \
	hash() { openssl dgst -sha256 | awk '{print $$NF}'; }; \
	test "$$(hash <"$(X86_STREAM)")" = 42eb795672550343fff9b962632ed373f2827873554b70ccd18cbde90f667ab4 || \
	  { echo "Expected the pinned sample-10s 100 kbps AA12 fixture" >&2; exit 1; }; \
	mkfifo "$$t/gbr"; hash <"$$t/gbr" >"$$t/sum" & pid=$$!; \
	"$<" decode "$(X86_STREAM)" "$$t/gbr" 3 "$$t/pcm" >"$$t/log"; wait "$$pid"; pid=; \
	grep -q 'AAA12 decode: 303 frames (1920x1080)' "$$t/log"; \
	test "$$(cat "$$t/sum")" = 16b1d9490b3ea86bff81a8c72c6551477851bb1bec4ee9d65c4a22af319daf38; \
	test "$$(wc -c <"$$t/pcm")" -eq 1802104; \
	test "$$(hash <"$$t/pcm")" = 72c18169231ffbc86830a19fdb218c3356f39c7a322694e55b5a3dd3167b0377; \
	echo "PASS: native x86_64, 303 full RGB frames and 450526 stereo PCM pairs"

.PHONY: test-release-models
test-release-models: $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/compat.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	a="$<"; sample="$(GALLERY)/sample-10s_100.aaa"; test "$$(cat VERSION)" = 0.5.0-AAA12; \
	"$$a" inspect "$$sample" >"$$t/model"; grep -q 'revision 12, embedded model 4096 f32, RGB spline marker enabled' "$$t/model"; \
	"$$a" packets "$$sample" >"$$t/packets"; grep -q 'AA12 packets 303,' "$$t/packets"; \
	reject() { rc=0; "$$a" "$$@" >"$$t/log" 2>&1 || rc=$$?; test "$$rc" = 1; }; \
	cp "$$sample" "$$t/in"; for header in 'AA10\012' 'AA11\013' 'AA13\015'; do \
	  printf '%b' "$$header" | dd of="$$t/in" bs=1 conv=notrunc 2>/dev/null; \
	  reject inspect "$$t/in"; reject packets "$$t/in"; reject decode "$$t/in" "$$t/out"; test ! -e "$$t/out"; \
	done; \
	printf 'AA12\013' | dd of="$$t/in" bs=1 conv=notrunc 2>/dev/null; reject inspect "$$t/in"; reject packets "$$t/in"; \
	dd if="$$sample" of="$$t/raw" bs=1 skip=32 count=16384 2>/dev/null; \
	reject inspect "$$t/raw"; reject decode "$$t/raw" "$$t/out"; test ! -e "$$t/out"; \
	echo 'PASS: AA12 model and packet inspection, three other magic values, mixed revision and raw weights'

.PHONY: verify-numeric-parity test-numeric-parity
verify-numeric-parity: compare-inputs check-matrix
	@$(MAKE) -s check-matrix GALLERY="$(BASELINE)"
	@export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/parity.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	b="$(BASELINE)"; g="$(GALLERY)"; \
	normalize() { cut -f1-11,16-19 "$$1/results.tsv" | sort; }; \
	normalize "$$b" >"$$t/base"; normalize "$$g" >"$$t/new"; cmp "$$t/base" "$$t/new"; \
	tail -n +2 "$$b/results.tsv" | while read -r clip rate rest; do \
	  f="$$clip"_"$$rate"; for ext in aaa pcm psnr ssim; do cmp "$$b/$$f.$$ext" "$$g/$$f.$$ext"; done; \
	  for side in base new; do if test "$$side" = base; then d="$$b"; else d="$$g"; fi; \
	    sed '/^  "fps": /d' "$$d/$$f.json" >"$$t/$$side.json"; test -s "$$t/$$side.json"; \
	  done; cmp "$$t/base.json" "$$t/new.json"; \
	done; echo 'PASS: exact rate, packet, PCM and frame metric parity excluding runtime'
test-numeric-parity: verify-numeric-parity
	@t=$$(mktemp -d "$(abspath $(BUILD_DIR))/paritybad.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	g="$(abspath $(GALLERY))"; cp "$$g/inputs.tsv" "$$t"; \
	for f in "$$g"/*.{aaa,pcm,json,ssim,psnr}; do ln -s "$$f" "$$t/"; done; \
	run() { $(MAKE) -s verify-numeric-parity GALLERY="$$t" BASELINE="$$g" >"$$t/log" 2>&1; }; \
	awk 'BEGIN{FS=OFS="\t"} NR==2{$$12+=1}1' "$$g/results.tsv" >"$$t/results.tsv"; run; \
	awk 'BEGIN{FS=OFS="\t"} NR==2{$$6=sprintf("%.6f",$$6+0.000001)}1' "$$g/results.tsv" >"$$t/results.tsv"; \
	if run; then exit 1; fi; cp "$$g/results.tsv" "$$t"; \
	for ext in json aaa pcm; do f="video_100.$$ext"; rm "$$t/$$f"; cp "$$g/$$f" "$$t/"; printf x >>"$$t/$$f"; \
	  if run; then exit 1; fi; rm "$$t/$$f"; ln -s "$$g/$$f" "$$t/"; done; \
	echo 'PASS: runtime difference allowed, NEG rounding unit and three artifact changes rejected'

.PHONY: test-abi-sizes
test-abi-sizes:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/abi-size.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	{ grep '^%Aaa10.*Hdr ' src/llvm/codec.ll; grep '^%Range.* = type' src/llvm/bitstream.ll; cat tests/abi_sizes.ll; } >"$$t/sizes.ll"; \
	for arch in x86_64 aarch64 riscv64 arm; do \
	  $(LLC) -filetype=obj -mtriple=$$arch-unknown-linux-gnu "$$t/sizes.ll" -o "$$t/$$arch.o"; \
	  $(LLVM_PREFIX)/bin/llvm-objcopy --dump-section .aaa_sizes="$$t/$$arch.bin" "$$t/$$arch.o"; \
	  sizes=$$(od -An -v -tu8 "$$t/$$arch.bin" | xargs); \
	  if test "$$arch" = arm; then test "$$sizes" != '1 2 4 8 8 32 16 48 32'; \
	  else test "$$sizes" = '1 2 4 8 8 32 16 48 32'; fi; echo "PASS: $$arch $$sizes"; \
	done

.PHONY: test-byte-order
test-byte-order:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/endian.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	{ grep '^%Aaa10.*Hdr ' src/llvm/codec.ll; cat tests/byte_order.ll; } >"$$t/order.ll"; \
	for arch in x86_64 aarch64 riscv64 aarch64_be; do \
	  $(LLC) -filetype=obj -mtriple=$$arch-unknown-linux-gnu "$$t/order.ll" -o "$$t/$$arch.o"; \
	  for part in prefix packet marker; do \
	    $(LLVM_PREFIX)/bin/llvm-objcopy --dump-section .aaa_$$part="$$t/$$part" "$$t/$$arch.o"; \
	  done; \
	  hex=$$(cat "$$t/prefix" "$$t/packet" "$$t/marker" | od -An -v -tx1 | tr -d '[:space:]'); \
	  case $$arch in \
	    aarch64_be) test "$$hex" = 323141410000000c00000780000004380000001e0000ac44000000020000012f01601234567800000102030405060708c49a5000;; \
	    *) test "$$hex" = 414131320c00000080070000380400001e00000044ac0000020000002f0100000160341278560000040302010807060500509ac4;; \
	  esac; echo "PASS: $$arch $$hex"; \
	done

.PHONY: test-platform-shims
test-platform-shims:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/shims.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/platform.ll | $(LLC) $(LLC_FLAGS) -o "$$t/main.o"; \
	for system in linux darwin; do \
	  $(OPT) $(OPT_FLAGS) "src/llvm/platform_$$system.ll" | $(LLC) $(LLC_FLAGS) -o "$$t/shim.o"; \
	  $(LINKER) "$$t/main.o" "$$t/shim.o" $(LINK_FLAGS) -o "$$t/test"; \
	  if test "$$system" = darwin; then "$$t/test" darwin; if "$$t/test"; then exit 1; fi; \
	  else "$$t/test"; if "$$t/test" darwin; then exit 1; fi; fi; \
	done; echo 'PASS: two socket layouts, ten constants and opposite ABI rejection'

.PHONY: test-model-prefix
test-model-prefix: $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/prefix.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	src="$(GALLERY)/sample-10s_100.aaa"; \
	for cmd in inspect packets; do \
	  "$<" "$$cmd" "$$src" >"$$t/good"; grep -q '^AA12' "$$t/good"; \
	  for n in 0 31 32 33 8192 16412 16413 16414 16415; do \
	    head -c "$$n" "$$src" >"$$t/in"; rc=0; "$<" "$$cmd" "$$t/in" >"$$t/log" || rc=$$?; test $$rc = 1; \
	    if test "$$n" -lt 32; then grep -Fxq "Incomplete stream header ($$n of 32 bytes)" "$$t/log"; \
	    else grep -Fxq "Incomplete AA12 model ($$((n-32)) of 16384 bytes)" "$$t/log"; fi; \
	  done; printf 'AA11' | dd of="$$t/in" conv=notrunc 2>/dev/null; \
	  if "$<" "$$cmd" "$$t/in" >"$$t/log" || grep -q 'Incomplete AA12' "$$t/log"; then exit 1; fi; \
	done; head -c 16416 "$$src" >"$$t/in"; "$<" inspect "$$t/in" >"$$t/report"; \
	grep -q 'revision 12' "$$t/report"; echo 'PASS: 18 short reads, complete prefix and foreign magic controls'

EXAMPLE_DOC ?= README.md
.PHONY: audit-examples test-examples
audit-examples:
	@export LC_ALL=C; \
	awk 'FILENAME=="Makefile" {if ($$0~/^[a-zA-Z0-9_-]+( [a-zA-Z0-9_-]+)*:([[:space:]]|$$)/) { \
	  split($$0,p,":"); n=split(p[1],a," "); for(i=1;i<=n;i++)target[a[i]]=1 } next} \
	  FILENAME=="src/llvm/main.ll" {if($$1~/^@([.]cmd_|modes_cmd)/ && / c"/){split($$0,q,"\""); sub(/\\00$$/,"",q[2]); cli[q[2]]=1} next} \
	  function check(line,  n,part,i,tool,arg) { \
	    sub(/^[[:space:]]+/,"",line); n=split(line,part,/[[:space:]]+/); tool=part[1]; \
	    if (tool=="make") {for(i=2;i<=n;i++){arg=part[i]; if(arg!~/^[a-zA-Z0-9_][a-zA-Z0-9_-]*$$/)break; \
	      if(!(arg in target)){print "Unknown Make target",arg,"at",FNR; bad=1} goals++}} \
	    if((tool=="aaa" || tool=="./build/aaa" || tool=="build/aaa") && n>=2){arg=part[2]; \
	      if(!(arg in cli)){print "Unknown native command",arg,"at",FNR; bad=1} commands++} } \
	  /^```/ {fenced=!fenced; next} fenced {check($$0);next} \
	  {parts=split($$0,inline,"`");for(j=2;j<parts;j+=2)check(inline[j])} \
	  END{if(bad || !commands || !goals)exit 1;print "PASS:",goals,"Make goals and",commands,"CLI examples"}' \
	  Makefile src/llvm/main.ll "$(EXAMPLE_DOC)"
test-examples: audit-examples
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/docs.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp README.md "$$t/test.md"; \
	printf '\n`make native-test retired-goal`\n```sh\n./build/aaa retired-command\n```\n' >>"$$t/test.md"; \
	if $(MAKE) -s audit-examples EXAMPLE_DOC="$$t/test.md" >"$$t/log" 2>&1; then exit 1; fi; \
	grep -q 'Unknown Make target retired-goal' "$$t/log"; grep -q 'Unknown native command retired-command' "$$t/log"; \
	echo 'PASS: stale secondary goal and retired subcommand detected'

PCM_EDGE_OBJS = $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS)
$(BUILD_DIR)/pcm_edges: tests/pcm_edges.ll src/llvm/codec.ll Makefile $(PCM_EDGE_OBJS)
	@{ echo 'declare void @mute_pcm(ptr, ptr, ptr, i64, i64)'; echo 'declare void @emit_pcm(i64)'; \
	  sed -e '/^  call void @aaa10_audio_dec(ptr %synthesis_a/a\
  call void @mute_pcm(ptr %synthesis_a, ptr %za0n, ptr %w, i64 %af64, i64 %ch)' \
	    -e '/^  %wp *= call i64 @fwrite(ptr %pcm_b, i64 2, i64 %ns, ptr %pcm_fp)/a\
  call void @emit_pcm(i64 %ns)' src/llvm/codec.ll; \
	} | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.codec.o"
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" "$@.codec.o" $(PCM_EDGE_OBJS) $(LINK_FLAGS) -o "$@"

PCM_EDGE_DIR ?= $(BUILD_DIR)/pcm-replay
.PHONY: replay-pcm-edges
replay-pcm-edges: $(BUILD_DIR)/pcm_edges $(BUILD_DIR)/pcm_score
	@export LC_ALL=C; d="$(PCM_EDGE_DIR)"; mkdir -p "$$d"; g="$(abspath $(GALLERY))"; \
	t=$$(mktemp -d "$$d/pcm.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tfull_apsnr\tmuted_apsnr\tgain_db\tstream_sha256\tpcm_sha256\n' >"$$t/report"; \
	for rate in 100 250 3000 10000; do for clip in $(CLIPS); do \
	  f="$$clip"_"$$rate"; bytes=0; channels=2; \
	  case "$$clip" in sample-10s) bytes=1802104;; video) bytes=1920000;; sample-10s-2160p) bytes=882000; channels=1;; Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	  stream="$$g/$$f.aaa"; test -s "$$g/$$f.json"; echo "PCM synthesis replay $$f"; \
	  "$<" decode "$$stream" /dev/null 3 "$$t/full" 3>"$$t/muted" >"$$t/log"; \
	  cmp "$$g/$$f.pcm" "$$t/full"; test "$$(wc -c <"$$t/muted")" -eq "$$bytes"; \
	  hash=$$(shasum -a 256 <"$$stream" | cut -d' ' -f1); \
	  if test $$bytes = 0; then \
	    printf '%s\t%s\tNA\tNA\tNA\t%s\tNA\n' "$$clip" "$$rate" "$$hash" >>"$$t/report"; \
	  else \
	    ref="$(MEDIA)/$$clip.pcm"; source=$$(shasum -a 256 <"$$ref" | cut -d' ' -f1); \
	    score() { $(BUILD_DIR)/pcm_score "$$ref" "$$1" "$$bytes" "$$channels" | cut -f1; }; \
	    a=$$(score "$$t/full"); b=$$(score "$$t/muted"); \
	    awk -v c="$$clip" -v r="$$rate" -v a="$$a" -v b="$$b" -v h="$$hash" -v src="$$source" \
	      'BEGIN{OFS="\t"; if(a!~/^[0-9]+[.][0-9]+$$/ || b!~/^[0-9]+[.][0-9]+$$/)exit 1; print c,r,a,b,sprintf("%.6f",a-b),h,src}' >>"$$t/report"; \
	  fi; mv "$$t/muted" "$$d/$$f.muted.pcm"; mv "$$t/log" "$$d/$$f.log"; \
	done; done; test "$$(wc -l <"$$t/report")" -eq 17; mv "$$t/report" "$$d/pcm.tsv"

.PHONY: verify-pcm-edges
verify-pcm-edges: release-coverage $(BUILD_DIR)/pcm_score
	@export LC_ALL=C; d="$(PCM_EDGE_DIR)"; g="$(GALLERY)"; \
	awk 'BEGIN{FS="\t"} NR==FNR{if(FNR>1)ref[$$1,$$2]=$$16;next} \
	  FNR==1{if($$7!="pcm_sha256")exit 1;next} \
	  {if(NF!=7 || seen[$$1,$$2]++ || !(($$1 SUBSEP $$2) in ref) || $$3!=ref[$$1,$$2])exit 1; \
	   if($$3=="NA"){if($$4!="NA" || $$5!="NA" || $$7!="NA")exit 1} \
	   else if(sprintf("%.6f",$$3-$$4)!=$$5 || $$4!~/^[0-9]+[.][0-9]+$$/)exit 1} \
	  END{if(FNR!=17)exit 1}' "$$g/results.tsv" "$$d/pcm.tsv"; \
	tail -n +2 "$$d/pcm.tsv" | while read -r c r a b delta hash src; do \
	  f="$$c"_"$$r"; test "$$(shasum -a 256 <"$$g/$$f.aaa" | cut -d' ' -f1)" = "$$hash"; \
	  awk -v c="$$c" -v src="$$src" '$$1==c && $$3==src{ok=1}END{exit !ok}' "$$g/inputs.tsv"; \
	  if test "$$a" = NA; then test -f "$$d/$$f.muted.pcm" && test ! -s "$$d/$$f.muted.pcm"; continue; fi; \
	  ref="$(MEDIA)/$$c.pcm"; test "$$(shasum -a 256 <"$$ref" | cut -d' ' -f1)" = "$$src"; \
	  channels=2; if test "$$c" = sample-10s-2160p; then channels=1; fi; \
	  x=$$($(BUILD_DIR)/pcm_score "$$ref" "$$d/$$f.muted.pcm" "$$(wc -c <"$$ref")" "$$channels" | cut -f1); test "$$x" = "$$b"; \
	done; echo 'PASS: same packet and PCM digests, exact control scores and verified shadow APSNR'

.PHONY: test-pruning
test-pruning: $(BUILD_DIR)/check_pruning
	@$<
	@echo 'PASS: bounded scores agree with scalar joint inverse decisions'

.PHONY: test-wire-rounding
test-wire-rounding: test-ties
	@t=$$(mktemp -d "$(BUILD_DIR)/q12.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	{ echo 'define i16 @wire_step(float %requested_q) {'; \
	  sed -n '/^  %q12f *= fmul float %requested_q,/,/^  %q12_16 *= trunc i32/p' src/llvm/codec.ll; \
	  echo '  ret i16 %q12_16'; echo '}'; } >"$$t/q.ll"; \
	for src in "$$t/q.ll" tests/wire_round.ll; do \
	  $(OPT) $(OPT_FLAGS) "$$src" | $(LLC) $(LLC_FLAGS) -o "$$t/$$(basename "$$src").o"; \
	done; $(LINKER) "$$t"/*.o $(LINK_FLAGS) -o "$$t/check"; "$$t/check"; \

	echo 'PASS: 65537 fractional Q12 steps and both saturation limits'

.PHONY: test-strict-alignment
test-strict-alignment: $(BUILD_DIR)/llvm_bitstream.o $(MLIR_OBJS)
	@t=$$(mktemp -d "$(BUILD_DIR)/unaligned.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/checksum_align.ll | $(LLC) $(LLC_FLAGS) -o "$$t/main.o"; \
	$(LINKER) "$$t/main.o" $^ $(LINK_FLAGS) -o "$$t/check"; "$$t/check"; \
	sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll >"$$t/src.ll"; \
	sed 's/load i64, ptr %wp, align 1/load i64, ptr %wp, align 8/' "$$t/src.ll" >"$$t/bad.ll"; \
	for name in src bad; do \
	  $(LLC) -mtriple=aarch64-unknown-linux-gnu -mattr=+strict-align -O3 "$$t/$$name.ll" -o "$$t/$$name.s"; \
	done; grep -Eq '^[[:space:]]+ld(r|ur)b[[:space:]]' "$$t/src.s"; \
	wide='^[[:space:]]+ld(r|ur|p)[[:space:]]+[xwqd][0-9]'; \
	if grep -Eq "$$wide" "$$t/src.s"; then exit 1; fi; grep -Eq "$$wide" "$$t/bad.s"; \
	echo 'PASS: 264 native offset and length pairs and strict AArch64 load selection'

# Decoder ablation link. The wire model, predictor and joint decisions
# stay immutable. Only the in memory RGB spline head is muted.
EDGE_OBJS = $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS)
$(BUILD_DIR)/without_rgb: src/llvm/codec.ll Makefile $(EDGE_OBJS)
	@sed '/call void @llvm.memcpy.p0.p0.i64(ptr %wt, ptr %model, i64 16384/a\
  %rgb_slots = getelementptr float, ptr %wt, i64 3456\
  call void @llvm.memset.p0.i64(ptr %rgb_slots, i8 0, i64 576, i1 false)' "$<" >"$@.ll"
	@test "$$(grep -c 'ptr %rgb_slots, i8 0' "$@.ll")" -eq 1
	@$(OPT) $(OPT_FLAGS) "$@.ll" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(EDGE_OBJS) $(LINK_FLAGS) -o "$@"

EDGE_RATES ?= 100 250 3000 10000
EDGE_DIR ?= $(BUILD_DIR)/edge-replay
.PHONY: replay-rgb-edges
RGB_DECODER ?= $(BUILD_DIR)/without_rgb
replay-rgb-edges: $(RGB_DECODER)
	@export LC_ALL=C; mkdir -p "$(EDGE_DIR)"; g="$(abspath $(GALLERY))"; \
	media="$(abspath $(MEDIA))"; decoder="$(abspath $<)"; cd "$(EDGE_DIR)"; \
	t=$$(mktemp -d ./rgb.XXXXXX); pid=; counter=; \
	cleanup_replay() { for p in $$pid $$counter; do kill "$$p" 2>/dev/null || :; wait "$$p" 2>/dev/null || :; done; \
	  if test -f "$$t/metrics"; then mv -f "$$t/metrics" "$$f.metrics" || return 1; fi; rm -rf "$$t"; }; \
	trap cleanup_replay EXIT; trap 'exit 1' HUP INT TERM; \
	for rate in $(EDGE_RATES); do for clip in $(CLIPS); do \
	  case "$$rate" in ""|0*|*[!0-9]*) exit 1;; esac; \
	  f="$$clip"_"$$rate"; frames=300; w=1920; h=1080; \
	  case "$$clip" in sample-10s) frames=303;; sample-10s-2160p) w=3840; h=2160;; video|Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	  test -s "$$g/$$f.aaa"; test -s "$$g/$$f.json"; echo "RGB synthesis replay $$f"; \
	  grep '^AAA12 encode:' "$$g/$$f.log" >"$$t/$$f.log"; \
	  (cd "$$g"; shasum -a 256 "$$f.aaa") >"$$t/$$f.sha256"; \
	  mkfifo "$$t/out" "$$t/in"; \
	  (tee "$$t/in" <"$$t/out" | wc -c >"$$t/size") & counter=$$!; \
	  "$$decoder" decode "$$g/$$f.aaa" "$$t/out" 3 "$$t/audio" 3>"$$t/out" >>"$$t/$$f.log" & pid=$$!; \
	  fmt="-f rawvideo -pix_fmt gbrp -s $$w"x"$$h -r 30"; \
	  (cd "$$t"; ffmpeg -nostats $$fmt -i pipe:0 $$fmt -i "$$media/$$clip.gbr" -filter_complex \
	    '[0:v]split=3[a][b][g];[1:v]split=3[c][d][h];[a]format=yuv444p[av];[c]format=yuv444p[cv];[av][cv]libvmaf=n_threads=4:model=$(VMAF_MODELS):log_fmt=json:log_path='$$f'.json;[b][d]psnr=stats_file='$$f'.psnr;[g][h]ssim=stats_file='$$f'.ssim' \
	    -f null - <in >metrics 2>&1 || { tail -12 metrics >&2; exit 1; }); \
	  wait "$$pid"; pid=; wait "$$counter"; counter=; rm "$$t/out" "$$t/in"; \
	  test "$$(cat "$$t/size")" -eq "$$((w*h*3*frames))"; cmp "$$g/$$f.pcm" "$$t/audio"; \
	  cat "$$t/metrics" >>"$$t/$$f.log"; printf 'AAA metric models: %s\n' '$(VMAF_MODELS)' >>"$$t/$$f.log"; \
	  (cd "$$t"; $(metric_geometry); $(verify_vmaf)); \
	  mv "$$t/$$f".{json,ssim,psnr,log,sha256} .; \
	  rm -f "$$t/metrics" "$$f.metrics"; \
	done; done

.PHONY: rgb-edge-report
rgb-edge-report: release-coverage
	@export LC_ALL=C; d="$(abspath $(EDGE_DIR))"; g="$(abspath $(GALLERY))"; \
	t=$$(mktemp -d "$$d/report.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s input-revisions GALLERY="$$t"; sort "$$t/inputs.tsv" >"$$t/current"; sort "$$g/inputs.tsv" | cmp - "$$t/current"; \
	printf 'clip\ttarget_kbps\tactual_kbps\tmuted_vmaf\tmuted_neg\tmuted_psnr\tgain_vmaf\tgain_neg\tgain_psnr\n' >"$$t/report"; \
	cd "$$d"; tail -n +2 "$$g/results.tsv" | while read -r clip rate kbps frames vmaf neg psnr rest; do \
	  case $$rate in 100|250|3000|10000) :;; *) continue;; esac; \
	  f="$$clip"_"$$rate"; (cd "$$g"; shasum -a 256 "$$f.aaa") | cmp - "$$f.sha256"; \
	  $(metric_geometry); $(verify_vmaf); \
	  awk -v c="$$clip" -v r="$$rate" -v k="$$kbps" -v v="$$vmaf" -v n="$$neg" -v p="$$psnr" \
	    'BEGIN{OFS="\t";OFMT="%.9f"} /PSNR r:/{split($$0,x,"average:");split(x[2],y," ");z=y[1]} \
	    /"pooled_metrics":/{pool=1} pool&&/"vmaf":/{key="v"} pool&&/"neg":/{key="n"} \
	    pool&&key!=""&&/"mean":/{sub(/,$$/,"",$$2);score[key]=$$2;key=""} \
	    END{a=score["v"];b=score["n"];if(a!~/^[0-9.]+$$/||b!~/^[0-9.]+$$/||z!~/^[0-9.]+$$/)exit 1;print c,r,k,a,b,z,v-a,n-b,p-z}' "$$f.log" "$$f.json" >>"$$t/report"; \
	done; test "$$(wc -l <"$$t/report")" -eq 17; mv "$$t/report" rgb.tsv

# Retain the source packet ordinal as well as the exact native display clock.
.PHONY: source-presentation test-presentation
source-presentation:
	@export LC_ALL=C; d="$(SOURCE_REPORT)"; mkdir -p "$$d"; \
	t=$$(mktemp -d "$$d/clock.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttrack\tpacket\tpts\tduration\ttime_base\tstart\tspan\tpackets\n' >"$$t/out"; \
	for clip in $(CLIPS); do \
	  f="$(SOURCE_DIR)/$$clip.mp4"; \
	  "$(FFPROBE)" -v error -show_entries stream=index,codec_type,time_base,start_pts,duration_ts,nb_frames -of csv=p=0 "$$f" >"$$t/tracks"; \
	  "$(FFPROBE)" -v error -show_entries packet=stream_index,pts,duration -of csv=p=0 "$$f" >"$$t/ticks"; \
	  awk -F, -v clip="$$clip" 'BEGIN{OFS="\t"} \
	    FILENAME==ARGV[1] {if((NF!=6 && !(NF==7 && $$7=="")) || $$1!~/^[0-9]+$$/ || $$2!~/^(audio|video)$$/ || tracks[$$2]++ || ($$1 in kind) || \
	      $$3!~/^1\/[1-9][0-9]*$$/ || $$4!~/^-?[0-9]+$$/ || $$5!~/^[1-9][0-9]*$$/ || $$6!~/^[1-9][0-9]*$$/)exit 1; \
	      kind[$$1]=$$2;clock[$$1]=$$3;start[$$1]=$$4;span[$$1]=$$5;count[$$1]=$$6;next} \
	    NF==0 {next} (NF!=3 && !(NF==4 && $$4=="")) || !($$1 in kind) || $$2!~/^-?[0-9]+$$/ || $$3!~/^[1-9][0-9]*$$/ {exit 1} \
	    {i=$$1;print clip,kind[i],num[i]++,$$2,$$3,clock[i],start[i],span[i],count[i]} \
	    END{if(!tracks["video"])exit 1;for(i in kind)if(num[i]!=count[i])exit 1}' "$$t/tracks" "$$t/ticks" | \
	      sort -k2,2 -k4,4n -k3,3n >>"$$t/out"; \
	done; test "$$(wc -l <"$$t/out")" -gt 1; mv "$$t/out" "$$d/presentation.tsv"

test-presentation:
	@d=$$(mktemp -d "$(BUILD_DIR)/pts.XXXXXX"); trap 'rm -rf "$$d"' EXIT; \
	$(MAKE) -s source-presentation SOURCE_REPORT="$$d"; \
	awk 'NR==1{next} {k=$$1 SUBSEP $$2; if(seen[k,$$3]++ || (n[k] && last[k]>$$4))exit 1; \
	    if($$2=="audio"){a++;if(!n[k] && $$4==-1024 && $$5==1024)skip++;if($$1=="Big_Buck_Bunny_1080_10s_5MB")exit 1} \
	    else {v++;if($$3!=n[k])reorder++} last[k]=$$4;n[k]++; \
	    if($$1=="sample-10s" && $$2=="video" && $$4==302302 && $$5==1001 && $$6=="1/30000")slow++; \
	    if($$1=="sample-10s" && $$2=="audio" && $$4==449536 && $$5==990 && $$6=="1/44100")tail++} \
	  END{if(a!=1343 || v!=1203 || skip!=3 || !reorder || slow!=1 || tail!=1)exit 1}' "$$d/presentation.tsv"; \
	cp "$$d/presentation.tsv" "$$d/ref"; \
	if $(MAKE) -s source-presentation SOURCE_REPORT="$$d" FFPROBE=true >"$$d/log" 2>&1; then exit 1; fi; \
	cmp "$$d/ref" "$$d/presentation.tsv"; echo 'PASS: 1203 video and 1343 audio packet times, signed preroll and partial tail'

PRESENTATION ?= $(SOURCE_REPORT)/presentation.tsv
.PHONY: audit-continuity test-continuity
audit-continuity:
	@awk -v clips="$(CLIPS)" 'function fail(s){print s,clip,track,"packet",$$3,"line",NR >"/dev/stderr";bad=1;exit 1} \
	  BEGIN{split(clips,names);for(j in names){c=names[j];required[c,"video"]=1;if(c!="Big_Buck_Bunny_1080_10s_5MB")required[c,"audio"]=1}} \
	  NR==1{if($$4!="pts" || $$6!="time_base" || $$9!="packets")fail("header");next} \
	  {clip=$$1;track=$$2;k=clip SUBSEP track;if(NF!=9 || !(k in required) || $$3!~/^[0-9]+$$/ || $$4!~/^-?[0-9]+$$/ || \
	     $$5!~/^[1-9][0-9]*$$/ || $$6!~/^1\/[1-9][0-9]*$$/ || $$7!~/^-?[0-9]+$$/ || $$8!~/^[1-9][0-9]*$$/ || $$9!~/^[1-9][0-9]*$$/)fail("invalid clock"); \
	   if(!n[k]){base[k]=$$6;start[k]=$$7;end[k]=$$7+$$8;count[k]=$$9; \
	     if($$4!=$$7 && !(track=="audio" && $$4<$$7 && $$4+$$5==$$7))fail("bad start")} \
	   else if($$6!=base[k] || $$7!=start[k] || $$7+$$8!=end[k] || $$9!=count[k])fail("clock changed"); \
	   else if($$4!=nextpts[k])fail($$4>nextpts[k]?"gap":"overlap"); \
	   if($$3>=count[k] || seen[k,$$3]++ || (track=="audio" && $$3!=n[k]))fail("packet order"); \
	   nextpts[k]=$$4+$$5;n[k]++} \
	  END{if(bad)exit 1;for(k in required)if(n[k]!=count[k] || !n[k] || nextpts[k]!=end[k]){split(k,t,SUBSEP);print "incomplete",t[1],t[2] >"/dev/stderr";exit 1}}' "$(PRESENTATION)"

test-continuity: source-presentation
	@d=$$(mktemp -d "$(BUILD_DIR)/continuity.XXXXXX"); trap 'rm -rf "$$d"' EXIT; \
	$(MAKE) -s audit-continuity; \
	reject() { awk -v op="$$1" 'BEGIN{OFS="\t"} $$1=="sample-10s" && $$2=="audio" { \
	      if(op=="start" && $$3==0)$$4++;if(op=="gap" && $$3==201)$$4++;if(op=="overlap" && $$3==201)$$4--; \
	      if(op=="clock" && $$3==201)$$6="1/48000";if(op=="order" && $$3==201)$$3=200; \
	      if(op=="tail" && $$3==440)$$5--;if(op=="absent")next} \
	    $$1=="video" && $$2=="video" && $$4==512 && op=="video" {$$5--} {print}' "$(PRESENTATION)" >"$$d/bad"; \
	  if $(MAKE) -s audit-continuity PRESENTATION="$$d/bad" >"$$d/log" 2>&1; then exit 1; fi; grep -Fq "$$2" "$$d/log"; }; \
	reject start 'bad start'; reject gap 'gap'; reject overlap 'overlap'; reject clock 'clock changed'; reject order 'packet order'; \
	reject tail 'incomplete'; reject absent 'incomplete'; reject video 'gap'; \
	echo 'PASS: verified native continuity and rejected eight packet clock faults'


.PHONY: test-decoder-version
test-decoder-version: $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/version.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)/sample-10s_100.aaa" "$$t/model"; printf 'keep' >"$$t/ref"; \
	for revision in '\000\000\000\000' '\013\000\000\000' '\015\000\000\000' '\014\000\001\000'; do \
	  printf '%b' "$$revision" | dd of="$$t/model" bs=1 seek=4 conv=notrunc 2>/dev/null; \
	  cp "$$t/ref" "$$t/video"; cp "$$t/ref" "$$t/audio"; rc=0; \
	  "$<" decode "$$t/model" "$$t/video" 3 "$$t/audio" >"$$t/log" || rc=$$?; test "$$rc" = 1; \
	  cmp "$$t/ref" "$$t/video"; cmp "$$t/ref" "$$t/audio"; \
	done; echo 'PASS: rejected four mismatched revision words before opening either destination'

.PHONY: test-pcm-presence
test-pcm-presence: $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/pcm-gate.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	check() { "$<" packets "$$t/copy" >"$$t/log"; }; \
	reject() { cp "$(GALLERY)/$$1"_100.aaa "$$t/copy"; \
	  printf '%b' "$$3" | dd of="$$t/copy" bs=1 seek="$$2" conv=notrunc 2>/dev/null; \
	  rc=0; check || rc=$$?; test "$$rc" = 1; test ! -s "$$t/log"; }; \
	for clip in $(CLIPS); do for rate in 100 250 3000 10000; do \
	  "$<" packets "$(GALLERY)/$$clip"_"$$rate.aaa" >"$$t/log"; grep -q '^AA12 packets ' "$$t/log"; \
	done; done; \
	reject video 20 '\000\000\000\000'; reject video 20 '\035\000\000\000'; reject video 20 '\001\340\001\000'; \
	reject video 16 '\000\000\000\000'; reject video 24 '\000\000\000\000'; \
	reject sample-10s-2160p 20 '\377\377\377\377'; reject sample-10s 16417 '\000'; \
	reject Big_Buck_Bunny_1080_10s_5MB 20 '\104\254\000\000'; reject Big_Buck_Bunny_1080_10s_5MB 16417 '\241'; \
	echo 'PASS: 16 AA12 streams and nine audio presence or clock mismatches'

.PHONY: test-packet-counts
test-packet-counts: $(BUILD_DIR)/packet_audit
	@t=$$(mktemp -d "$(BUILD_DIR)/counts.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)/sample-10s_100.aaa" "$$t/in"; \
	run() { "$<" "$$t/in" "$(STEREO).pcm"; }; run >"$$t/valid"; \
	awk 'NR<=301 && $$5!=1470{exit 1} NR==302 && $$5!=3960{exit 1} NR==303 && $$5!=4096{exit 1} END{if(NR!=303)exit 1}' "$$t/valid"; \
	shift_trim() { pos=$$1; bits=$$(od -An -tu1 -j "$$pos" -N1 "$$t/in"); test $$((bits&28)) = 8; \
	  printf '%b' "\\$$(printf '%03o' $$((bits+$$2)))" | dd of="$$t/in" bs=1 seek="$$pos" conv=notrunc 2>/dev/null; }; \
	shift_trim 16417 4; shift_trim $$((16417+$$(awk 'NR==1{print $$2}' "$$t/valid"))) -4; \
	if run >"$$t/bad"; then echo 'Accepted a displaced stereo pair at constant total length' >&2; exit 1; fi; \
	test ! -s "$$t/bad"; echo 'PASS: detected a one pair shift at constant length and verified the native tail'

.PHONY: stereo-audit test-stereo
stereo-audit: $(BUILD_DIR)/pcm_score
	@export LC_ALL=C; d="$(GALLERY)"; test ! -d "$$d/.evaluating"; \
	t=$$(mktemp -d "$$d/sides.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tpairs\tsource_lr_power\tdecoded_lr_power\tcross\tunequal_source\tlost\tintroduced\tstatus\tprojection\n' >"$$t/out"; \
	for c in video sample-10s; do n=1920000; if test "$$c" = sample-10s; then n=1802104; fi; \
	  ref="$(MEDIA)/$$c.pcm"; digest=$$(shasum -a 256 <"$$ref" | cut -d' ' -f1); \
	  awk -v c="$$c" -v h="$$digest" '$$1==c && $$3==h{n++} END{exit n!=1}' "$$d/inputs.tsv"; \
	  for r in 100 250 3000 10000; do \
	    "$<" "$$ref" "$$d/$$c"_"$$r.pcm" "$$n" | awk -v c="$$c" -v r="$$r" \
	      'BEGIN{OFS="\t"} {status=($$2==0 ? ($$3==0?"dual_mono":"introduced") : ($$3==0?"collapsed":($$3*100<=$$2?"attenuated":"distinct"))); \
	        print c,r,$$0,status,($$2?sprintf("%.9f",$$4/$$2):"NA")} END{if(NR!=1)exit 1}' >>"$$t/out"; \
	  done; \
	done; mv "$$t/out" "$$d/stereo.tsv"

test-stereo: stereo-audit
	@t=$$(mktemp -d "$(BUILD_DIR)/stereo.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '\000\200\377\177\000\000\000\000' >"$$t/x"; \
	printf '\377\177\000\200\000\000\000\000' >"$$t/y"; \
	printf '\001\000\001\000\000\000\000\000' >"$$t/z"; \
	check() { actual=$$("$(BUILD_DIR)/pcm_score" "$$t/$$1" "$$t/$$2" 8 | tr '\t' ' '); test "$$actual" = "$$3"; }; \
	check x x '2 4294836225 4294836225 4294836225 1 0 0'; check x y '2 4294836225 4294836225 -4294836225 1 0 0'; \
	check x z '2 4294836225 0 0 1 1 0'; check z x '2 0 4294836225 0 0 0 1'; check z z '2 0 0 0 0 0 0'; \
	if "$(BUILD_DIR)/pcm_score" "$$t/x" "$$t/y" 6; then exit 1; fi; \
	cp "$(GALLERY)/inputs.tsv" "$$t/"; \
	for c in video sample-10s; do n=1920000; if test "$$c" = sample-10s; then n=1802104; fi; \
	  for r in 100 250 3000 10000; do f="$$t/$$c"_"$$r.pcm"; \
	    if test $$r = 100; then dd if=/dev/zero of="$$f" bs=$$n count=1 2>/dev/null; else ln -s "$(abspath $(MEDIA))/$$c.pcm" "$$f"; fi; \
	  done; \
	done; $(MAKE) -s stereo-audit GALLERY="$$t"; \
	awk 'NR>1{if($$2==100 ? ($$10!="collapsed" || $$8!=$$7 || $$11!=0) : ($$10!="distinct" || $$8 || $$9 || $$11!=1))exit 1} END{if(NR!=9)exit 1}' "$$t/stereo.tsv"; \
	echo 'PASS: stereo identity, swap, collapse, invented differences, dual mono and incomplete pair'

.PHONY: pcm-peaks test-pcm-peaks
pcm-peaks: packet-audit $(BUILD_DIR)/pcm_score
	@export LC_ALL=C; d="$(GALLERY)"; t=$$(mktemp -d "$$d/peaks.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tframe\tfirst_sample\tcount\tmax_at\tchannel\tsigned_error\tpeak\trunning_peak\n' >"$$t/peaks"; \
	tail -n +2 "$$d/results.tsv" | while read -r c r kbps frames rest; do \
	  case $$c in video) hz=48000; ch=2;; sample-10s) hz=44100; ch=2;; sample-10s-2160p) hz=44100; ch=1;; \
	    Big_Buck_Bunny_1080_10s_5MB) continue;; *) exit 1;; esac; \
	  x="$(MEDIA)/$$c.pcm"; y="$$d/$$c"_"$$r.pcm"; \
	  "$(BUILD_DIR)/pcm_score" "$$x" "$$y" "$$(wc -c <"$$x")" "$$ch" "$$frames" "$$hz" peaks >"$$t/rows"; \
	  awk -v c="$$c" -v r="$$r" -v ch="$$ch" -v n="$$frames" 'BEGIN{OFS="\t"} \
	    NR==FNR{if($$1==c && $$2==r)len[$$3]=$$7;next} \
	    {if($$1!=FNR-1 || $$2!=s || $$3!=len[$$1] || $$4<s || $$4>=s+$$3 || $$5<0 || $$5>=ch || \
	      $$6*$$6!=$$7*$$7 || $$7<0 || $$7>65535 || $$8!=($$7>peak?$$7:peak))exit 1;s+=$$3;peak=$$8;print c,r,$$0} \
	    END{if(FNR!=n)exit 1}' "$$d/packet-trace.tsv" "$$t/rows" >>"$$t/peaks"; \
	done; mv "$$t/peaks" "$$d/pcm-peaks.tsv"

test-pcm-peaks: pcm-peaks
	@t=$$(mktemp -d "$(BUILD_DIR)/peaks.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	dd if=/dev/zero of="$$t/ref" bs=4 count=3201 2>/dev/null; cp "$$t/ref" "$$t/out"; \
	printf '\000\200' | dd of="$$t/ref" bs=1 seek=2 conv=notrunc 2>/dev/null; \
	printf '\377\177' | dd of="$$t/out" bs=1 seek=2 conv=notrunc 2>/dev/null; \
	printf '\374\377\004\000' | dd of="$$t/out" bs=1 seek=6400 conv=notrunc 2>/dev/null; \
	"$(BUILD_DIR)/pcm_score" "$$t/ref" "$$t/out" 12804 2 3 48000 peaks >"$$t/got"; \
	printf '0\t0\t1600\t0\t1\t65535\t65535\t65535\n1\t1600\t1600\t1600\t0\t-4\t4\t65535\n2\t3200\t1\t3200\t0\t0\t0\t65535\n' | cmp - "$$t/got"; \
	echo 'PASS: peak position, channel, sign, first equal maximum and one sample tail'

$(BUILD_DIR)/check_interval $(BUILD_DIR)/check_flush: $(BUILD_DIR)/check_%: tests/check_%.ll $(BUILD_DIR)/llvm_bitstream.o $(MLIR_OBJS)
	@$(OPT) $(OPT_FLAGS) $< | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: test-interval
test-interval: $(BUILD_DIR)/check_interval
	@$<
	@t=$$(mktemp -d "$(BUILD_DIR)/split.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed 's/%is_z = icmp ult i32 %code, %bound/%is_z = icmp ule i32 %code, %bound/' src/llvm/bitstream.ll | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/bad.o"; \
	$(LINKER) "$<.o" "$$t/bad.o" $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/wrong"; \
	rc=0; "$$t/wrong" || rc=$$?; test "$$rc" = 1
	@echo 'PASS: 114660 endpoints across all Q12 probabilities and seven interval widths'

.PHONY: test-flush-size
test-flush-size: $(BUILD_DIR)/check_flush
	@$<
	@t=$$(mktemp -d "$(BUILD_DIR)/flush.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk '/^define i64 @rc_enc_finish/{inside=1} inside && /call void @rc_enc_shift_low/ && !removed++{next} {print}' src/llvm/bitstream.ll | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/bad.o"; \
	$(LINKER) "$<.o" "$$t/bad.o" $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/short"; \
	rc=0; "$$t/short" || rc=$$?; test "$$rc" = 1; echo 'PASS: 1025 flush lengths and exact terminal consumption'

.PHONY: test-carry
test-carry: tests/check_carry.ll $(MLIR_OBJS)
	@t=$$(mktemp -d "$(BUILD_DIR)/carry.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	sed 's/^define internal void @rc_enc_shift_low/define void @rc_enc_shift_low/' src/llvm/bitstream.ll >"$$t/good.ll"; \
	sed 's/%out_b = add i8 %cac0, %low_hi/%out_b = add i8 %cac0, 0/' "$$t/good.ll" >"$$t/bad.ll"; \
	for kind in good bad; do \
	  $(OPT) $(OPT_FLAGS) "$$t/$$kind.ll" | $(LLC) $(LLC_FLAGS) -o "$$t/shift.o"; \
	  $(LINKER) "$$t/test.o" "$$t/shift.o" $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/run"; \
	  rc=0; "$$t/run" || rc=$$?; if test "$$kind" = good; then test "$$rc" = 0; else test "$$rc" = 1; fi; \
	done; echo 'PASS: 68 deferred digit cases and two bounded drains with 2^60 pending bytes'

.PHONY: test-redundancy
test-redundancy: trace-joint
	@export LC_ALL=C; f="$(TRACE_DIR)/$(TRACE_STEM)"; frames=300; if test "$(TRACE_CLIP)" = sample-10s; then frames=303; fi; \
	t=$$(mktemp -d "$(BUILD_DIR)/round.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/check_redundancy.ll | $(LLC) $(LLC_FLAGS) -o "$$t/check.o"; \
	$(LINKER) "$$t/check.o" "$(BUILD_DIR)/trace_joint.o" $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/check"; \
	"$$t/check" | awk 'BEGIN{r=4095/16781311; kl=-log(1-r*r)/log(2)} \
	  $$1=="ROUND"{i++; if(i==1 && ($$3 || $$4))exit 1; if(i==2 && (($$3-kl)^2>1e-26 || ($$4-kl)^2>1e-26))exit 1; \
	  if(i==3 && (($$3-kl/2)^2>1e-26 || ($$4+log(1+r)/log(2))^2>1e-26))exit 1} END{if(i!=3)exit 1}'; \
	awk -v frames="$$frames" 'BEGIN{OFS="\t";OFMT="%.15g";print "frame","decisions","expected_bits","observed_bits"} \
	  function number(v){return v~/^[-+]?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$$/ && v*v<1e40} \
	  $$1=="PROB"{if(n)exit 1;n=$$2} $$1=="ROUND"{if(NF!=4 || !n || $$2!=n || !number($$3) || !number($$4) || $$3< -1e-12*n)exit 1; \
	    print i++,n,$$3,$$4;count+=n;k+=$$3;b+=$$4;n=0} END{if(n || i!=frames)exit 1;print "all",count,k,b}' "$$f.raw" >"$$t/out"; \
	mv "$$t/out" "$$f.round.tsv"; tail -1 "$$f.round.tsv"; echo 'PASS: exact half and split remainder, native byte parity'

.PHONY: test-context
test-context: trace-joint
	@t=$$(mktemp -d "$(BUILD_DIR)/ctx.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	f="$(TRACE_DIR)/$(TRACE_STEM)"; obj="$(BUILD_DIR)/trace_joint"; \
	$(OPT) $(OPT_FLAGS) tests/check_context.ll | $(LLC) $(LLC_FLAGS) -o "$$t/check.o"; \
	$(LINKER) "$$t/check.o" "$$obj.o" "$$obj.bits.o" $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/check"; \
	"$$t/check" >"$$t/fixture"; \
	awk '$$1=="CTX" {i++;if($$2!=(i-1)%2 || $$3!=64 || $$4!=8)exit 1; if(i==1)base=$$5; \
	    if($$5!=base || $$5==$$6)exit 1; h[i]=$$6} \
	  END{if(i!=6 || h[1]!=h[2] || h[3]!=h[4] || h[1]==h[3] || h[5]!=h[1] || h[6]!=h[1])exit 1}' "$$t/fixture"; \
	h=$$(awk 'NR==1{print $$5}' "$$t/fixture"); \
	awk -v h="$$h" 'BEGIN{OFS="\t";print "frame","positions","width","initial","final"} \
	  $$1=="CTX"{if($$2!=1 || $$3<1 || $$4<1 || $$5!=h || $$5==$$6 || length($$6)!=8 || $$6~/[^0-9a-f]/ || seen[n+0]++)exit 1; \
	    print n+0,$$3,$$4,$$5,$$6;k++} $$1=="PROB"{n++} END{if(!k || !n)exit 1}' "$$f.raw" >"$$t/out"; \
	mv "$$t/out" "$$f.context.tsv"; echo 'PASS: reference context reset, sensitivity, repeatability, matching encoder and decoder state'

# Only the profiling executable links this wrapper. Codec objects are shared.
$(BUILD_DIR)/aaa_rss: tests/profile_rss.ll src/llvm/main.ll Makefile $(filter-out $(BUILD_DIR)/llvm_main.o,$(LLVM_OBJS)) $(MLIR_OBJS)
	@test "$$(getconf LONG_BIT)" = 64; \
	case "$(UNAME_S)" in Darwin) unit=1;; Linux) unit=1024;; *) exit 1;; esac; \
	{ echo "@rss_unit = private constant i64 $$unit"; cat "$<"; } | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	sed 's/^define i32 @main(/define i32 @aaa_entry(/' src/llvm/main.ll | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.entry.o"; \
	$(LINKER) "$@.o" "$@.entry.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: resource-peaks
resource-peaks:
	@export LC_ALL=C; d="$(GALLERY)"; test ! -d "$$d/.evaluating"; \
	t=$$(mktemp -d "$$d/rss.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget_kbps\tencoder_peak_bytes\tdecoder_peak_bytes\n' >"$$t/out"; \
	tail -n +2 "$$d/results.tsv" | while read -r c r rest; do \
	  awk -v c="$$c" -v r="$$r" 'BEGIN{OFS="\t"} \
	    /^AAA12 encode:/{if(stage!=0)exit 1;stage=1} /^AAA12 decode:/{if(stage!=2)exit 1;stage=3} \
	    /^AAA peak RSS bytes:/{if(NF!=5 || $$5!~/^[1-9][0-9]*$$/ || (stage!=1 && stage!=3))exit 1;val[stage++]=$$5} \
	    END{if(stage!=4)exit 1;print c,r,val[1],val[3]}' "$$d/$$c"_"$$r.log" >>"$$t/out"; \
	done; awk 'NR>1 && seen[$$1,$$2]++{exit 1} END{if(NR<2)exit 1}' "$$t/out"; mv "$$t/out" "$$d/resources.tsv"

.PHONY: test-resource-peaks
test-resource-peaks: resource-peaks $(BUILD_DIR)/aaa_rss
	@t=$$(mktemp -d "$(BUILD_DIR)/rss.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	f=sample-10s_100; for suffix in aaa pcm psnr ssim; do cmp "$(GALLERY)/$$f.$$suffix" "$(BASELINE)/$$f.$$suffix"; done; \
	sed '/^  "fps": /d' "$(BASELINE)/$$f.json" >"$$t/base.json"; test -s "$$t/base.json"; \
	sed '/^  "fps": /d' "$(GALLERY)/$$f.json" | cmp - "$$t/base.json"; \
	awk '$$1=="sample-10s" && $$2==100 && $$3>=1920*1080*3 && $$4>=1920*1080*3 {ok++}END{exit ok!=1}' "$(GALLERY)/resources.tsv"; \
	head -1 "$(GALLERY)/results.tsv" >"$$t/results.tsv"; awk '$$1=="sample-10s" && $$2==100' "$(GALLERY)/results.tsv" >>"$$t/results.tsv"; \
	if $(MAKE) -s resource-peaks GALLERY="$t" >"$t/error" 2>&1; then exit 1; fi; \
	cp "$(GALLERY)/resources.tsv" "$$t/resources.tsv"; \
	reject() { if $(MAKE) -s resource-peaks GALLERY="$$t" >"$$t/error" 2>&1; then exit 1; fi; cmp "$(GALLERY)/resources.tsv" "$$t/resources.tsv"; }; \
	sed '/^AAA peak RSS bytes:/d' "$(GALLERY)/$$f.log" >"$$t/$$f.log"; reject; \
	sed 's/^AAA peak RSS bytes: .*/AAA peak RSS bytes: 0/' "$(GALLERY)/$$f.log" >"$$t/$$f.log"; reject; \
	cat "$(GALLERY)/$$f.log" "$(GALLERY)/$$f.log" >"$$t/$$f.log"; reject; \
	rc=0; "$(BUILD_DIR)/aaa_rss" packets "$$t/missing" >"$$t/bad" || rc=$$?; test "$$rc" = 1; test ! -s "$$t/bad"; \
	echo 'PASS: native RSS profile parity, missing, duplicate, zero and failed process checks'

.PHONY: test-excess
test-excess: $(BUILD_DIR)/check_excess
	@$<
	@echo 'PASS: all 144 RGB coefficients, balanced and interior dominated shapes, zero bank and inactive marker'

# Keep the fit and its diagnostic comparison independent of the inputs.
# The AA12 RGB head starts at 32 + 3456 * 4 and spans 144 floats.
.PHONY: test-excess-files
test-excess-files:
	@export LC_ALL=C; b="$(BASELINE)"; g="$(GALLERY)"; \
	test -n "$$b" && test -n "$$g" && test ! -d "$$g/.evaluating" && test ! -d "$$b/.evaluating"; \
	t=$$(mktemp -d "$(BUILD_DIR)/head.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sort "$$b/inputs.tsv" >"$$t/ref"; sort "$$g/inputs.tsv" | cmp - "$$t/ref"; \
	for rate in 100 250 3000 10000; do for clip in video sample-10s Big_Buck_Bunny_1080_10s_5MB sample-10s-2160p; do \
	  f="$$clip"_"$$rate"; cmp "$$b/$$f.pcm" "$$g/$$f.pcm"; \
	  for d in "$$b" "$$g"; do \
	    x="$$d/$$f.aaa"; test "$$(wc -c <"$$x")" -gt 16416; \
	    { head -c 13856 "$$x"; tail -c +14433 "$$x"; } | shasum -a 256 | cut -d' ' -f1; \
	  done >"$$t/rest"; test "$$(sort -u "$$t/rest" | wc -l)" -eq 1; \
	  for d in "$$b" "$$g"; do od -An -v -tf4 -j13852 -N580 "$$d/$$f.aaa" | awk '{for(i=1;i<=NF;i++)print $$i}'; done | \
	    awk -v f="$$f" 'NF!=1 || $$1!~/^[-+]?[0-9]+([.][0-9]*)?([eE][-+]?[0-9]+)?$$/{exit 1} \
	      NR==1 || NR==146{if($$1!=-1234.5)exit 1;next} \
	      NR<146{k=(NR-2)%24; x[NR]=$$1; e+=(k<6 || k>=18?1:-1)*$$1*$$1;next} \
	      {gain=1/sqrt(1+(e>0?e*e/(1.125*1.125):0));v=x[NR-145]*gain;d=$$1-v; \
	        if(d*d>1e-10*v*v+1e-24){print "bad gain",f,NR-147 >"/dev/stderr";exit 1}} \
	      END{if(NR!=290)exit 1;print f,gain}'; \
	done; done; echo 'PASS: 2304 coefficients, all other bytes and native PCM'

# Use complete file copies for header fault injection. Entropy payloads
# and checksums stay intact, so rejection must come from header policy.
define packet_mutations
t=$$(mktemp -d "$(BUILD_DIR)/header.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
input="$(GALLERY)/sample-10s_100.aaa"; \
probe() { "$<" packets "$$t/in" >"$$t/log"; }; \
restore() { cp "$$input" "$$t/in"; }; \
set_byte() { printf '%b' "\\$$(printf '%03o' "$$2")" | dd of="$$t/in" bs=1 seek="$$1" conv=notrunc 2>/dev/null; }; \
byte_at() { od -An -tu1 -j "$$1" -N1 "$$input"; }; \
reject() { rc=0; probe || rc=$$?; test "$$rc" = 1; test ! -s "$$t/log"; }; \
restore; probe; grep -q '^AA12 packets 303,' "$$t/log"; \
second=$$((16432+$$(od -An -tu4 -j16428 -N4 "$$input")))
endef

.PHONY: test-reference-flags
test-reference-flags: $(BUILD_DIR)/aaa $(BUILD_DIR)/packet_audit
	@$(packet_mutations); \
	audit() { "$(BUILD_DIR)/packet_audit" "$$t/in" "$(STEREO).pcm" >"$$t/trace"; }; audit; \
	set_byte 16417 $$(($$(byte_at 16417)^64)); reject; if audit; then exit 1; fi; restore; \
	set_byte $$((second+1)) $$(($$(byte_at $$((second+1)))^64)); reject; if audit; then exit 1; fi; \
	echo 'PASS: missing reference entropy flag and spurious reference flag'

$(BUILD_DIR)/seal_payload: tests/seal_payload.ll $(BUILD_DIR)/llvm_bitstream.o $(MLIR_OBJS)
	@$(OPT) $(OPT_FLAGS) $< | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

define first_payload
$(packet_mutations); \
word() { local n=$$1; for shift in 0 8 16 24; do printf '%b' "\\$$(printf '%03o' $$(((n>>shift)&255)))"; done; }; \
seal() { { head -c 16424 "$$input"; "$(BUILD_DIR)/seal_payload" "$$t/pay"; word "$$(wc -c <"$$t/pay")"; cat "$$t/pay"; tail -c +$$((second+1)) "$$input"; } >"$$t/in"; }; \
dd if="$$input" bs=1 skip=16432 count=$$((second-16432)) of="$$t/original" 2>/dev/null; \
cp "$$t/original" "$$t/pay"; seal; cmp "$$input" "$$t/in"
endef

.PHONY: test-temporal-prerequisites
test-temporal-prerequisites: $(BUILD_DIR)/aaa $(BUILD_DIR)/seal_payload $(BUILD_DIR)/packet_audit
	@$(first_payload); \
	{ word 0; cat "$$t/original"; } >"$$t/pay"; seal; set_byte 16417 $$(($$(byte_at 16417)|2)); reject; \
	if "$(BUILD_DIR)/packet_audit" "$$t/in" "$(STEREO).pcm" >"$$t/trace"; then exit 1; fi; test ! -s "$$t/trace"; \
	restore; set_byte 16416 1; set_byte 16417 $$(($$(byte_at 16417)^64)); reject; \
	echo 'PASS: checksummed warp on a reset and leading predictive packet rejected'

.PHONY: test-range-prefix
test-range-prefix: $(BUILD_DIR)/aaa $(BUILD_DIR)/seal_payload $(BUILD_DIR)/packet_audit
	@$(first_payload); \
	check_bad() { seal; reject; if "$(BUILD_DIR)/packet_audit" "$$t/in" "$(STEREO).pcm" >"$$t/trace"; then exit 1; fi; test ! -s "$$t/trace"; }; \
	{ word 4; head -c 4 /dev/zero; } >"$$t/pay"; check_bad; \
	cp "$$t/original" "$$t/pay"; printf '\001' | dd of="$$t/pay" bs=1 seek=4 conv=notrunc 2>/dev/null; check_bad; \
	echo 'PASS: checksummed four byte seed and noncanonical range leader rejected'

.PHONY: test-packet-ordinal
test-packet-ordinal: $(BUILD_DIR)/aaa
	@$(packet_mutations); \
	where() { reject 2>"$$t/err"; grep -qx "AA12 invalid packet $$1" "$$t/err"; }; \
	set_byte 16416 2; where 1; restore; set_byte $$((second+8)) $$(($$(byte_at $$((second+8)))^1)); where 2; \
	head -c -1 "$$input" >"$$t/in"; where 303; \
	head -c 16415 "$$input" >"$$t/in"; if probe 2>"$$t/err"; then exit 1; fi; grep -q "^Incomplete AA12 model" "$$t/log"; test ! -s "$$t/err"; \
	echo 'PASS: first type, second checksum and final short payload localized without mislabeling header failures'

# Instrument only the verifier copy. Keep the normal decoder ABI intact.
$(BUILD_DIR)/audit_range.o: src/llvm/bitstream.ll Makefile tests/coordinate.ll
	@mkdir -p $(BUILD_DIR)
	@sed -e '/^eof:$$/a\  store i1 true, ptr @exhausted' \
	  -e '/^  %out = trunc i32 %value to i16/i\
  %allowed = call i1 @absolute_ok(i32 %value)\
  br i1 %allowed, label %safe_write, label %done\
safe_write:' \
	  -e '/^define void @aaa10_rc_decode_scale(/,/^}/ {' -e '/^  %mu_i = call/i\
  %mean_valid = call i1 @mean_ok(float %mu)\
  br i1 %mean_valid, label %convert, label %done\
convert:' -e '/^  %val32 = add/i\
  %delta_valid = call i1 @delta_ok(i32 %mu_i, i32 %d_fin)\
  br i1 %delta_valid, label %sum, label %done\
sum:' -e '}' \
	  -e '/^  %nz_b = call i32 @rc_dec_bit_neural/i\
  call void @forecast_escape(i32 %p0, i32 %pst)' -e '/^dg_esc:$$/a\
  call void @observed_escape()' \
	  -e '/^define i32 @rc_dec_bit_neural(/,/^}/ { ' -e '/^  %need =/i\
  %p1 = sub i32 4096, %p0\
  %mass = select i1 %is_z, i32 %p0, i32 %p1\
  call void @price(i32 %mass, i32 %rng, i32 %rng_c)' -e '}' \
	  -e '/^define i32 @rc_dec_bypass(/,/^}/ { ' -e '/^  %need =/i\
  call void @price(i32 2048, i32 %rng, i32 %half)' -e '}' "$<" >"$@.ll"
	@echo 'declare void @price(i32, i32, i32)' >>"$@.ll"
	@echo 'declare void @forecast_escape(i32, i32)' >>"$@.ll"
	@echo 'declare void @observed_escape()' >>"$@.ll"
	@test "$$(grep -c 'call void @forecast_escape' "$@.ll")" = 1
	@test "$$(grep -c 'call void @observed_escape' "$@.ll")" = 1
	@test "$$(grep -c 'call void @price' "$@.ll")" = 2
	@echo '@exhausted = external global i1' >>"$@.ll"
	@cat tests/coordinate.ll >>"$@.ll"
	@test "$$(grep -c 'call i1 @absolute_ok' "$@.ll")" = 1
	@test "$$(grep -c 'call i1 @delta_ok' "$@.ll")" = 1; test "$$(grep -c 'call i1 @mean_ok' "$@.ll")" = 1
	@test "$$(grep -c 'store i1 true, ptr @exhausted' "$@.ll")" = 1
	@$(OPT) $(OPT_FLAGS) "$@.ll" | $(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/entropy_model.o: tests/entropy_model.ll
	@mkdir -p $(BUILD_DIR)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/entropy_audit: tests/entropy_audit.ll $(BUILD_DIR)/llvm_inspect.o $(BUILD_DIR)/audit_range.o $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/entropy_model.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: test-scale-extents
test-scale-extents: $(BUILD_DIR)/aaa $(BUILD_DIR)/entropy_audit
	@$(packet_mutations); \
	for f in $(CLIPS); do file="$(GALLERY)/$$f"_100.aaa; "$<" packets "$$file" >"$$t/stats"; \
	  "$(BUILD_DIR)/entropy_audit" "$$file" >"$$t/deep"; cmp "$$t/stats" "$$t/deep"; done; \
	for x in 8 12 11 15; do restore; set_byte "$$x" 1; if "$(BUILD_DIR)/entropy_audit" "$$t/in"; then exit 1; fi; done; \
	echo 'PASS: guarded scale replay and misaligned or oversized axes'

define range_mutations
$(first_payload); \
len=$$(($$(wc -c <"$$t/original")-4)); \
replay() { "$(BUILD_DIR)/entropy_audit" "$$t/in" >"$$t/out" 2>"$$t/err"; }; \
bad_range() { seal; probe; rc=0; replay || rc=$$?; test "$$rc" = 1; test ! -s "$$t/out"; grep -qx "$$1" "$$t/err"; grep -qx 'AA12 invalid packet 1' "$$t/err"; }; \
replay; cmp "$$t/log" "$$t/out"
endef

.PHONY: test-range-exhaustion
test-range-exhaustion: $(BUILD_DIR)/aaa $(BUILD_DIR)/seal_payload $(BUILD_DIR)/entropy_audit
	@$(range_mutations); \
	for n in $$((len-1)) 5; do \
	  { word "$$n"; dd if="$$t/original" bs=1 skip=4 count="$$n" 2>/dev/null; } >"$$t/pay"; \
	  bad_range 'AA12 exhausted joint range input'; done; \
	echo 'PASS: one byte short and seed only entropy input rejected after resealing'

.PHONY: test-range-surplus
test-range-surplus: $(BUILD_DIR)/aaa $(BUILD_DIR)/seal_payload $(BUILD_DIR)/entropy_audit
	@$(range_mutations); \
	for n in 1 32; do \
	  { word $$((len+n)); tail -c +5 "$$t/original"; head -c "$$n" /dev/zero; } >"$$t/pay"; \
	  bad_range 'AA12 surplus joint range bytes'; done; \
	echo 'PASS: one extra byte and a 32 byte zero tail detected inside resealed range payloads'

.PHONY: test-range-terminal
test-range-terminal: $(BUILD_DIR)/aaa $(BUILD_DIR)/seal_payload $(BUILD_DIR)/entropy_audit
	@$(range_mutations); \
	last=$$(byte_at $$((second-1))); test "$$last" -lt 255; \
	printf '%b' "\\$$(printf '%03o' $$((last+1)))" | dd of="$$t/pay" bs=1 seek=$$((len+3)) conv=notrunc 2>/dev/null; \
	bad_range 'AA12 noncanonical range termination'; \
	echo 'PASS: neighboring code point inside the final interval rejected'

COST_RATES ?= 100 250 3000 10000
COST_DIR ?= $(BUILD_DIR)/entropy
.PHONY: test-residual-cost
test-residual-cost: $(BUILD_DIR)/entropy_audit
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(COST_DIR)"; \
	t=$$(mktemp -d "$(COST_DIR)/replay.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\trate\tframe\treset\tpredicted_bits\tinterval_bits\temitted_bits\teligible\texpected_escapes\tobserved_escapes\n' >"$$t/out"; \
	for r in $(COST_RATES); do for c in $(CLIPS); do \
	  n=300; if test "$$c" = sample-10s; then n=303; fi; \
	  f="$(GALLERY)/$$c"_$$r.aaa; "$<" "$$f" --cost >"$$t/rows"; \
	  awk -v n="$$n" -v c="$$c" -v r="$$r" -v length_bytes="$$(wc -c <"$$f")" 'BEGIN{OFS="\t"} \
	    $$1=="COST"{if(NF!=9||$$2!=i++||$$3!~/^[01]$$/||$$4!~/^[0-9]+[.][0-9]+$$/||$$5!~/^[0-9]+[.][0-9]+$$/||$$6!~/^[0-9]+$$/||$$6%8||$$6-$$5<31.99999||$$6-$$5>40.00001)exit 1; \
	      bytes+=$$6/8;keys+=$$3;print c,r,$$2,$$3,$$4,$$5,$$6,$$7,$$8,$$9;next} \
	    $$1=="AA12"{if($$3+0!=n||$$5+0!=keys||$$8+0!=length_bytes)exit 1;end++ ;next} {exit 1} \
	    END{motion=length_bytes-16416-20*n-bytes;if(i!=n||end!=1||motion%4||motion<0||motion>4*(n-keys))exit 1}' "$$t/rows" >>"$$t/out"; \
	done; done; test "$$(wc -l <"$$t/out")" -gt 1; \
	mv "$$t/out" "$(COST_DIR)/residual.tsv"; echo 'PASS: interval shrinkage, flush bounds and wire lengths across complete joint streams'

.PHONY: test-escape
test-escape: test-residual-cost
	@t=$$(mktemp -d "$(BUILD_DIR)/escape.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/check_escape.ll | $(LLC) $(LLC_FLAGS) -o "$$t/check.o"; \
	$(LINKER) "$$t/check.o" $(BUILD_DIR)/entropy_model.o $(LINK_FLAGS) -o "$$t/check"; "$$t/check"; \
	awk 'NR>1{if(NF!=10||$$8!~/^[0-9]+$$/||$$9!~/^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$$/||$$10!~/^[0-9]+$$/||$$9>$$8||$$10>$$8||(!$$8&&$$9)||($$8&&!$$9))exit 1; \
	  n+=$$8;e+=$$9;k+=$$10}END{if(!n)exit 1;printf "PASS: %d eligible, %.6f expected, %d observed escapes\n",n,e,k}' "$(COST_DIR)/residual.tsv"

$(BUILD_DIR)/prior_spline.o: tests/prior.mlir
	@mkdir -p $(BUILD_DIR)
	@$(MLIR_OPT) "$<" $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/prior_replay: tests/prior_replay.ll tests/entropy_audit.ll $(BUILD_DIR)/audit_range.o $(BUILD_DIR)/prior_spline.o $(BUILD_DIR)/llvm_inspect.o $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/entropy_model.o
	@{ echo 'declare i32 @bridge_bypass(ptr)'; echo 'declare i32 @bridge_escape(ptr, i32)'; echo 'declare i32 @bridge_sign(ptr, float, float)'; echo 'declare i32 @bridge(ptr, i32, i32)'; \
	  sed -e '/define i32 @rc_dec_eg1(/,/^}/s/%b = call i32 @rc_dec_bypass(ptr %rc)/%b = call i32 @bridge_escape(ptr %rc, i32 %nb)/' -e 's/%sbit = call i32 @rc_dec_bypass(ptr %rc)/%sbit = call i32 @bridge_sign(ptr %rc, float %ql, float %qt)/' -e 's/call i32 @rc_dec_bypass(/call i32 @bridge_bypass(/' \
	    -e '/%tok_b = call i32 @rc_dec_bit_neural/s/)$$/, i32 1)/' \
	    -e '/%nz_b = call i32 @rc_dec_bit_neural/s/)$$/, i32 2)/' \
	    -e '/%gb = call i32 @rc_dec_bit_neural/i\
  %depth = add i32 %gi, 3' -e '/%gb = call i32 @rc_dec_bit_neural/s/)$$/, i32 %depth)/' \
	    -e '/%r = call i32 @rc_dec_bit_neural/s/)$$/, i32 0)/' \
	    -e 's/call i32 @rc_dec_bit_neural(/call i32 @bridge(/' "$(BUILD_DIR)/audit_range.o.ll"; \
	} | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.bits.o"
	@{ sed -e '/^define i32 @main(/,/^}/d' -e 's/define internal i1 @audit(/define i1 @replay_tensor(/' -e 's/define internal i1 @setup/define i1 @setup/' -e 's/@storage = internal/@storage =/' tests/entropy_audit.ll; } | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.tensor.o"
	@{ echo '@header = external global i128'; echo 'declare i1 @check_version(i32)'; \
	  sed -e '/^  %current = icmp eq i32 %ver, 12/c\
  %current = call i1 @check_version(i32 %ver)' -e '/^  %valid = and i1 %fields, %within/a\
  %saved = load i128, ptr %buf, align 1\
  store i128 %saved, ptr @header, align 16' src/llvm/inspect.ll; \
	} | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.reader.o"
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" "$@.tensor.o" "$@.bits.o" "$@.reader.o" $(filter-out $(BUILD_DIR)/audit_range.o $(BUILD_DIR)/llvm_inspect.o,$(filter %.o,$^)) $(LINK_FLAGS) -o "$@"

PRIOR_MODE ?= pack
.PHONY: test-prior
PRIOR_REPLAY ?= $(BUILD_DIR)/prior_replay
test-prior: $(PRIOR_REPLAY)
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(COST_DIR)"; \
	t=$$(mktemp -d "$(COST_DIR)/prior.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\trate\tframes\twire_bytes\told_range\tnew_range\tpacked_bytes\n' >"$$t/out"; \
	for r in $(COST_RATES); do for c in $(CLIPS); do \
	  n=300; if test "$$c" = sample-10s; then n=303; fi; \
	  file="$(GALLERY)/$$c"_$$r.aaa; "$<" "$(PRIOR_MODE)" "$$file" "$$t/candidate" >"$$t/rows"; \
	  "$<" unpack "$$t/candidate" "$$t/decoded" >"$$t/reverse"; cmp "$$file" "$$t/decoded"; \
	  actual=$$(wc -c <"$$t/candidate"); rm -f "$$t/candidate" "$$t/decoded"; \
	  awk -v n="$$n" -v c="$$c" -v r="$$r" -v bytes="$$(wc -c <"$$file")" 'BEGIN{OFS="\t"} \
	    $$1=="SPLINE"{if($$2<5||$$3<5)exit 1; old+=$$2;new+=$$3;i++;next} \
	    $$1=="AA12"{if($$3+0!=n||$$8+0!=bytes)exit 1;end++;next} {exit 1} \
	    END{if(i!=n||end!=1||old+16416+20*n>bytes)exit 1;print c,r,n,bytes,old,new,bytes-old+new}' "$$t/rows" >>"$$t/out"; \
	  test "$$(tail -1 "$$t/out" | cut -f7)" -eq "$$actual"; \
	done; done; test "$$(wc -l <"$$t/out")" -gt 1; \
	mv "$$t/out" "$(COST_DIR)/prior.tsv"; cat "$(COST_DIR)/prior.tsv"; echo 'PASS: exact original joint range bytes recovered for every packet'

.PHONY: test-prior-learning
test-prior-learning: $(BUILD_DIR)/prior_spline.o tests/check_prior.ll
	@t=$$(mktemp -d "$(BUILD_DIR)/learn.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/check_prior.ll | $(LLC) $(LLC_FLAGS) -o "$$t/verify.o"; \
	$(LINKER) "$$t/verify.o" "$<" $(LINK_FLAGS) -o "$$t/verify"; "$$t/verify"; \
	echo 'PASS: identity, exact two edge gradients, causal history and both directions of probability adaptation'

# Measure the warmup cost separately so a steady rate surrogate does not
# spread startup or reset overhead uniformly over all following packets.
RESIDUAL_TRACE ?= $(COST_DIR)/residual.tsv
.PHONY: entropy-phases test-entropy-phases
entropy-phases:
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(COST_DIR)"; \
	tmp=$$(mktemp "$(COST_DIR)/phases.XXXXXX"); trap 'rm -f "$$tmp"' EXIT; \
	awk 'BEGIN{OFS="\t";name[1]="startup";name[2]="reset";name[3]="first_predictive";name[4]="steady"; \
	  print "clip","rate","phase","frames","predicted_bits","emitted_bits","mean_bits","mean_gap_bits"} \
	  function flush( j){if(!clip)return; for(j=1;j<=4;j++){if(count[j])printf "%s\t%d\t%s\t%d\t%.8f\t%.0f\t%.8f\t%.8f\n",clip,rate,name[j],count[j],cost[j],wire[j],wire[j]/count[j],(wire[j]-cost[j])/count[j]; \
	    count[j]=cost[j]=wire[j]=0}} \
	  NR==1{if($$1!="clip"||$$5!="predicted_bits"||$$7!="emitted_bits")exit 1;next} \
	  {if(NF!=10||$$2!~/^[1-9][0-9]*$$/||$$3!~/^[0-9]+$$/||$$4!~/^[01]$$/||$$5!~/^[0-9]+[.][0-9]+$$/||$$7!~/^[0-9]+$$/||$$7%8||$$7<40)exit 1; \
	   if(clip!=$$1||rate!=$$2){flush();clip=$$1;rate=$$2;frame=0;if(seen[clip,rate]++||!$$4)exit 1} \
	   if($$3!=frame++)exit 1; j=!$$3?1:($$4?2:(prev?3:4));prev=$$4;count[j]++;cost[j]+=$$5;wire[j]+=$$7} \
	  END{if(NR<2)exit 1;flush()}' "$(RESIDUAL_TRACE)" >"$$tmp"; mv "$$tmp" "$(COST_DIR)/phases.tsv"

test-entropy-phases: entropy-phases
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/phase.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==1{print;next} NR==2{for(i=0;i<7;i++){print "probe",100,i,(i==0||i==3||i==4)+0,"4.0",0,40+8*i,0,0,0}exit}' "$(RESIDUAL_TRACE)" >"$$t/probe"; \
	check() { $(MAKE) -s entropy-phases COST_DIR="$$t" RESIDUAL_TRACE="$$t/probe"; }; check; \
	awk 'NR==2&&$$3=="startup"&&$$6==40{n++}NR==3&&$$3=="reset"&&$$6==136{n++}NR==4&&$$3=="first_predictive"&&$$6==128{n++}NR==5&&$$3=="steady"&&$$6==144&&$$8==68{n++}END{if(n!=4)exit 1}' "$$t/phases.tsv"; \
	cp "$$t/phases.tsv" "$$t/keep"; tail -1 "$$t/probe" >"$$t/repeat"; cat "$$t/repeat" >>"$$t/probe"; \
	if check >"$$t/log" 2>&1; then exit 1; fi; cmp "$$t/phases.tsv" "$$t/keep"; \
	awk 'NR==FNR{if(FNR>1){i++;b+=$$7;p+=$$5}next}FNR>1{j+=$$4;w+=$$6;q+=$$5}END{if(i!=j||w!=b||(p-q)^2>0.000001)exit 1}' "$(RESIDUAL_TRACE)" "$(COST_DIR)/phases.tsv"; \
	echo 'PASS: adjacent resets, post reset recovery, repeated frame and conserved bit totals'

.PHONY: prior-quality
prior-quality: test-prior
	@$(MAKE) -s report-prior-quality
.PHONY: report-prior-quality
report-prior-quality:
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp "$(COST_DIR)/quality.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	awk 'BEGIN{OFS="\t";print "clip","target_kbps","frames","source_kbps","packed_kbps","saved_pct","source_vmaf","source_neg","source_rgb_psnr","source_apsnr","weights_sha256"} \
	  FNR==1{if($$1!="clip")exit 1;next} \
	  NR==FNR{k=$$1 SUBSEP $$2;if(k in rate||NF!=19||$$3<=0||$$4<=0||length($$19)!=64)exit 1; \
	    if(model&&model!=$$19)exit 1;model=$$19;rate[k]=$$3;frames[k]=$$4;v[k]=$$5;neg[k]=$$6;rgb[k]=$$7;audio[k]=$$16;next} \
	  {k=$$1 SUBSEP $$2;if(seen[k]++||!(k in rate)||frames[k]!=$$3||$$4<=0||$$7<=0||($$4*0.24/$$3-rate[k])^2>1e-10)exit 1; \
	   print $$1,$$2,$$3,rate[k],sprintf("%.6f",$$7*0.24/$$3),sprintf("%.6f",100*(1-$$7/$$4)),v[k],neg[k],rgb[k],audio[k],model;rows++} \
	  END{if(!rows)exit 1}' "$(GALLERY)/results.tsv" "$(COST_DIR)/prior.tsv" >"$$t"; \
	mv "$$t" "$(COST_DIR)/prior-quality.tsv"

.PHONY: test-prior-format
test-prior-format: $(BUILD_DIR)/prior_replay $(BUILD_DIR)/aaa
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/versions.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	src="$(GALLERY)/sample-10s_100.aaa"; \
	version() { test "$$(od -An -tu4 -j4 -N4 "$$1")" -eq "$$2"; }; \
	fails() { rc=0; "$<" "$$1" "$$2" "$$t/out" >"$$t/log" 2>&1 || rc=$$?; test "$$rc" = 1; test ! -e "$$t/out"; }; \
	version "$$src" 12; \
	for mode in pack pack-tail pack-sign pack-role pack-escape; do \
	  p="$$t/$$mode"; "$<" "$$mode" "$$src" "$$p" >"$$t/log"; \
	  if test "$$mode" = pack; then version "$$p" 1263538177; elif test "$$mode" = pack-tail; then version "$$p" 1263538178; elif test "$$mode" = pack-sign; then version "$$p" 1263538181; elif test "$$mode" = pack-role; then version "$$p" 1263538182; else version "$$p" 1263538185; fi; \
	  if "$(BUILD_DIR)/aaa" packets "$$p" >"$$t/log" 2>&1; then exit 1; fi; \
	  fails pack "$$p"; fails pack-tail "$$p"; fails pack-sign "$$p"; fails pack-role "$$p"; fails pack-escape "$$p"; \
	  "$<" unpack "$$p" "$$t/restore" >"$$t/log"; cmp "$$src" "$$t/restore"; rm "$$t/restore"; \
	  "$<" "$$mode" "$$src" "$$t/twin" >"$$t/log"; cmp "$$p" "$$t/twin"; rm "$$t/twin"; \
	  head -c -1 "$$p" >"$$t/short"; fails unpack "$$t/short"; \
	  cp "$$p" "$$t/invalid"; printf '\377' | dd of="$$t/invalid" bs=1 seek=4 conv=notrunc 2>/dev/null; fails unpack "$$t/invalid"; \
	  if "$<" "$$mode" "$$src" "$$p" >"$$t/log" 2>&1; then exit 1; fi; \
	done; fails unpack "$$src"; \
	cp "$$t/pack-tail" "$$t/wrong"; dd if="$$t/pack" of="$$t/wrong" bs=1 count=8 conv=notrunc 2>/dev/null; fails unpack "$$t/wrong"; \
	echo 'PASS: AA12 and five private priors, repeated packing, truncation, wrong revision, exclusive writes and exact recovery'

# Measurement only. Drop learned edges at scale boundaries without touching
# the single range coder, quantization, order, or any payload symbols.
$(BUILD_DIR)/prior_isolated: $(BUILD_DIR)/prior_replay
	@sed -e 's/1263538178/1263538179/g;s/1263538177/1263538180/g;s/1263538181/1263538183/g;s/1263538182/1263538184/g;s/1263538185/1263538186/g' tests/prior_replay.ll | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@{ echo 'declare void @reset_prior()'; \
	  sed -e '/^define i32 @main(/,/^}/d' -e 's/define internal i1 @audit(/define i1 @replay_tensor(/' -e 's/define internal i1 @setup/define i1 @setup/' \
	    -e 's/@storage = internal/@storage =/' -e '/^define internal i1 @scale(/a\
  call void @reset_prior()' tests/entropy_audit.ll; \
	} | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.tensor.o"
	@$(LINKER) "$@.o" "$@.tensor.o" "$<.bits.o" "$<.reader.o" $(BUILD_DIR)/prior_spline.o $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/entropy_model.o $(LINK_FLAGS) -o "$@"

.PHONY: test-context-transfer
test-context-transfer: $(BUILD_DIR)/prior_isolated
	@set -euo pipefail; mkdir -p "$(COST_DIR)"; \
	$(MAKE) -s test-prior PRIOR_MODE=pack-tail COST_DIR="$(COST_DIR)/shared"; \
	$(MAKE) -s test-prior PRIOR_MODE=pack-tail PRIOR_REPLAY="$<" COST_DIR="$(COST_DIR)/isolated"; \
	t=$$(mktemp "$(COST_DIR)/transfer.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	paste "$(COST_DIR)/shared/prior.tsv" "$(COST_DIR)/isolated/prior.tsv" | \
	  awk 'BEGIN{OFS="\t";print "clip","rate","frames","shared_bytes","isolated_bytes","saved_bytes"} \
	    NR>1{if(NF!=14||$$1!=$$8||$$2!=$$9||$$3!=$$10||$$4!=$$11||$$5!=$$12||$$7-$$14!=$$6-$$13)exit 1; \
	      if($$7!=$$14)changed++;print $$1,$$2,$$3,$$7,$$14,$$14-$$7} END{if(!changed)exit 1}' >"$$t"; \
	mv "$$t" "$(COST_DIR)/transfer.tsv"; echo 'PASS: shared and isolated scale state compared with byte exact inverses'

$(BUILD_DIR)/portfolio_cache: tests/portfolio.ll
	@mkdir -p $(BUILD_DIR)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-portfolio-cache
test-portfolio-cache: $(BUILD_DIR)/portfolio_cache
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/cache.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '%s\n' '63 100 2 3 5' '1 120 2 3 4' '2 110 3 3 6' '5 110 3 3 6' '0 90 2 2 4' '3 110 2 4 6' '4 110 2 3 7' >"$$t/in"; \
	printf 'KEEP %s\n' 0 2 3 4 63 >"$$t/want"; \
	"$<" <"$$t/in" | cmp - "$$t/want"; sort -rn "$$t/in" | "$<" | cmp - "$$t/want"; \
	for row in '64 10 1 1 1' '6 1 1 nan 3' '63 1 1 1 1' '6 -1 1 1 1' '6 1 2 3'; do \
	  if { cat "$$t/in"; echo "$$row"; } | "$<" >"$$t/got"; then exit 1; fi; test ! -s "$$t/got"; done; \
	echo 'PASS: incremental eviction, competing VMAF, NEG and waveform objectives, deterministic ties and invalid records'

.PHONY: test-joint-cap
test-joint-cap: $(BUILD_DIR)/portfolio_cache
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/cap.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '%s\n' '0 100 19 2 25' '1 101 11 11 26' '2 90 8 7 20' '3 98 9 7 22' '4 9007199254740993 50 50 30' >"$$t/rows"; \
	pick() { "$<" "$$1" <"$$t/rows" | tail -1 | grep -qx "$$2"; }; \
	pick 89 INFEASIBLE; pick 90 'SELECT 2 90'; pick 100 'SELECT 2 90'; pick 101 'SELECT 1 101'; \
	pick 9007199254740992 'SELECT 1 101'; pick 9007199254740993 'SELECT 4 9007199254740993'; \
	for x in -1 0 1.5 9223372036854775808 '';do if "$<" "$$x" <"$$t/rows" >"$$t/bad"; then exit 1; fi; done; \
	echo 'PASS: exact byte caps, infeasibility, cheaper ties, conservative dual score and integer boundaries'

# Each record contains ID, bytes, VMAF, NEG and native mix/L/R PSNR.
# Compare against a designated anchor even when that anchor exceeds budget.
define pcm_margin
awk -v anchor="$$anchor" 'function number(x){return x~/^[-+]?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$$/&&x*x<1e12} \
  {if(NF!=7||seen[$$1]++||$$1!~/^[0-9]+$$/||$$1>=64)exit 1; if($$1==anchor)base=NR; \
   if(($$5=="NA")!=($$6=="NA")||($$7!="NA"&&$$6=="NA"))exit 1; \
   for(k=1;k<=7;k++){if(k>=5&&$$k!="NA"&&!number($$k))exit 1;a[NR,k]=$$k}} \
  END{if(!base)exit 1;for(i=1;i<=NR;i++){margin=0;for(k=5;k<=7;k++){ \
    if((a[base,k]=="NA")!=(a[i,k]=="NA"))exit 1;if(a[i,k]=="NA")continue; \
    delta=a[i,k]-a[base,k];if(k==5||delta<margin)margin=delta} \
    printf "%s %s %s %s %.15g\n",a[i,1],a[i,2],a[i,3],a[i,4],margin}}'
endef

.PHONY: test-wave-selection
test-wave-selection: $(BUILD_DIR)/portfolio_cache
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/wav.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	anchor=0; printf '%s\n' '0 200 9 8 21 20 22' '1 100 15 15 22 23 21.999999' '2 110 11 11 21.5 20 23' >"$$t/in"; \
	$(pcm_margin) <"$$t/in" >"$$t/cost"; \
	"$<" 150 <"$$t/cost" | tail -1 | grep -qx 'SELECT 1 100'; \
	"$<" 150 protect <"$$t/cost" | tail -1 | grep -qx 'SELECT 2 110'; \
	"$<" 109 protect <"$$t/cost" | tail -1 | grep -qx INFEASIBLE; \
	for a in '21 20 NA' 'NA NA NA'; do echo "0 99 11 11 $$a" | $(pcm_margin) | "$<" 99 protect | tail -1 | grep -qx 'SELECT 0 99'; done; \
	for a in 'NA NA NA' '22 21 NA' '22 21 nan'; do if { cat "$$t/in"; echo "3 100 20 20 $$a"; } | $(pcm_margin) >"$$t/bad"; then exit 1; fi; done; \
	echo 'PASS: mix improvement with channel regression, exact floor, infeasible, missing and mono tracks'

$(BUILD_DIR)/perceptual_cost: tests/perceptual_cost.ll
	@mkdir -p $(BUILD_DIR)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

define metric_frames
awk '/"pooled_metrics":/{if(active)exit 1;stop=1;exit} \
  /"frameNum":/{if(active||$$2!~/^[0-9]+,$$/)exit 1;active=1;id=$$2+0;next} \
  /"vmaf":/{if(active!=1||$$2!~/^[0-9]+([.][0-9]+)?,$$/)exit 1;v=$$2;sub(/,$$/,"",v);active=2;next} \
  /"neg":/{if(active!=2||$$2!~/^[0-9]+([.][0-9]+)?$$/)exit 1;print id,v,$$2;active=0} \
  END{if(!stop)exit 1}' "$$file"
endef

define packet_loss
$(metric_frames) | "$(BUILD_DIR)/perceptual_cost" $(if $(filter 1,$(SUSTAINED)),--sustained)
endef

.PHONY: test-packet-loss
test-packet-loss: $(BUILD_DIR)/perceptual_cost
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/loss.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '0 50 100\n1 50 0\n' | "$<" | grep -Fxq '2 50.000000000 50.000000000 50.000000000 70.710678119'; \
	for row in '0 100 20' '2 70 80' '1 5 nan' '1 4' '1 101 1'; do \
	  if printf '0 15 10\n%s\n' "$$row" | "$<" >"$$t/bad"; then exit 1; fi; test ! -s "$$t/bad"; done; \
	for c in $(CLIPS); do file="$(GALLERY)/$$c"_100.json; n=300; if test "$$c" = sample-10s; then n=303; fi; \
	  $(packet_loss) | awk -v n="$$n" -v c="$$c" '$$1!=n||NF!=5||$$4+$$2<99.999999||$$5+$$3<99.999999{exit 1}{print c,$$0}'; done; \
	echo 'PASS: packet order, invalid metrics, distinct costs for equal means and complete dual perceptual scores'

# One row per complete encode. Keyed by immutable candidate ID, with
# measured sizes in bytes. Never assume monotonicity in requested kbps.
OFFER_FILE ?= $(BUILD_DIR)/offers.tsv
ANCHOR_ID ?= 0
WIRE_LIMIT ?= 125000
.PHONY: select-offer test-inversions
select-offer: $(BUILD_DIR)/portfolio_cache
	@set -euo pipefail; export LC_ALL=C; anchor="$(ANCHOR_ID)"; \
	t=$$(mktemp -d "$(BUILD_DIR)/offers.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk -v base="$$anchor" 'function num(x){return x~/^[0-9]+([.][0-9]+)?$$/&&x<=100} \
	  {if(NF!=9||!num($$3)||!num($$4)||!num($$8)||!num($$9)||$$2!~/^[1-9][0-9]*$$/||length($$2)>15||$$1!~/^(0|[1-9][0-9]?)$$/||$$1>63||seen[$$1]++)exit 1; \
	    if($$1==base)ref=NR;for(j=1;j<=9;j++)row[NR,j]=$$j} \
	  END{if(!ref)exit 1;for(i=1;i<=NR;i++){ \
	    if(row[i,3]<row[ref,3]||row[i,4]<row[ref,4])continue; \
	    printf "%s %s %.9f %.9f %s %s %s\n",row[i,1],row[i,2],100-row[i,8],100-row[i,9],row[i,5],row[i,6],row[i,7]}}' "$(OFFER_FILE)" >"$$t/eligible"; \
	$(pcm_margin) <"$$t/eligible" >"$$t/candidates"; \
	"$<" "$(WIRE_LIMIT)" protect <"$$t/candidates" >"$$t/report"; tail -1 "$$t/report"

test-inversions: $(BUILD_DIR)/portfolio_cache
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/invert.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '%s\n' '0 110 7 7 20 20 NA 93 93' '1 165 9 9 21 21 NA 91 91' \
	  '2 95 12 11 20 20 NA 88 89' '3 90 20 6 22 22 NA 81 94' \
	  '4 80 20 18 19 19 NA 81 82' '5 100 13 12 21 21 NA 92 92' >"$$t/data"; \
	select_one() { $(MAKE) --no-print-directory -s select-offer ANCHOR_ID=0 WIRE_LIMIT="$$1" OFFER_FILE="$$t/data"; }; \
	select_one 100 | grep -Fxq 'SELECT 2 95'; select_one 94 | grep -Fxq INFEASIBLE; \
	sort -rn "$$t/data" -o "$$t/data"; select_one 100 | grep -Fxq 'SELECT 2 95'; \
	echo '2 96 10 10 20 20 NA 90 90' >>"$$t/data"; if select_one 100 >"$$t/log" 2>&1; then exit 1; fi; \
	echo 'PASS: feasible island between oversized encodes, order invariance, perceptual and PCM floors, duplicate refusal'

# Build an offline rate ladder over scored captures. ID pairs follow
# COST_RATES order, first the baseline and then the feedback trial.
.PHONY: joint-offers
joint-offers: search-budget compare-inputs $(BUILD_DIR)/perceptual_cost $(BUILD_DIR)/portfolio_cache
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(COST_DIR)"; \
	t=$$(mktemp -d "$(COST_DIR)/search.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\tbudget_kbps\tmax_bytes\tstatus\tid\tsource_rate\tbytes\tvmaf\tneg\tapsnr\tleft\tright\n' >"$$t/choices"; \
	for clip in $(CLIPS); do \
	  frames=300; if test "$$clip" = sample-10s; then frames=303; fi; id=0; \
	  for r in $(COST_RATES); do \
	    case "$$r" in ''|0*|*[!0-9]*) exit 1;; esac; test "$$r" -le 1000000; \
	    for side in "$(BASELINE)" "$(GALLERY)"; do \
	      f="$$side/$$clip"_$$r; bytes=$$(wc -c <"$$f.aaa"); file="$$f.json"; \
	      $(packet_loss) >"$$t/loss"; \
	      awk -v id="$$id" -v n="$$frames" -v c="$$clip" -v r="$$r" -v b="$$bytes" 'NR==FNR{if(NF!=5||$$1!=n)exit 1;v=$$2;g=$$3;p=$$4;q=$$5;next} \
	        $$1==c&&$$2==r{if(++found!=1||$$4!=n||($$5-v)^2>1e-10||($$6-g)^2>1e-10||($$3-0.24*b/n)^2>1e-10)exit 1; \
	          print id,b,$$5,$$6,$$16,$$17,$$18,p,q}END{if(found!=1)exit 1}' "$$t/loss" "$$side/results.tsv" >>"$$t/$$clip.offers"; \
	      echo "$$id $$r" >>"$$t/$$clip.keys";id=$$((id+1)); \
	    done; \
	  done; \
	  anchor=0;for r in $(COST_RATES);do \
	    cap=$$((r*1000*frames/240)); \
	    result=$$($(MAKE) --no-print-directory -s select-offer ANCHOR_ID="$$anchor" WIRE_LIMIT="$$cap" OFFER_FILE="$$t/$$clip.offers"); \
	    set -- $$result; printf '%s\t%s\t%s\t%s' "$$clip" "$$r" "$$cap" "$$1" >>"$$t/choices"; \
	    if test "$$1" = INFEASIBLE; then printf '\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\n' >>"$$t/choices"; \
	    else test "$$1" = SELECT; awk -v i="$$2" 'NR==FNR{if($$1==i)r=$$2;next} $$1==i{printf "\t%d\t%d\t%d\t%s\t%s\t%s\t%s\t%s\n",i,r,$$2,$$3,$$4,$$5,$$6,$$7}' "$$t/$$clip.keys" "$$t/$$clip.offers" >>"$$t/choices"; fi; \
	    anchor=$$((anchor+2)); \
	  done; \
	done; mv "$$t/choices" "$(COST_DIR)/choices.tsv"
# Private file codec for end to end entropy feedback experiments.
$(BUILD_DIR)/aaa_live: tests/live_prior.ll $(BUILD_DIR)/prior_spline.o $(MLIR_OBJS) $(LLVM_OBJS) Makefile
	@{ echo 'declare i32 @live_bit(ptr,i32,i32,i32)'; \
	  sed -e 's/void @rc_enc_bit_neural(ptr %rc, i32 %pt0, i32 %tok_b)/i32 @live_bit(ptr %rc, i32 %pt0, i32 -1, i32 %tok_b)/' \
	    -e 's/void @rc_enc_bit_neural(ptr %rc, i32 %pst, i32 %gb)/i32 @live_bit(ptr %rc, i32 %pst, i32 %gi, i32 %gb)/' \
	    -e 's/@rc_dec_bit_neural(ptr %rc, i32 %pt0)/@live_bit(ptr %rc, i32 %pt0, i32 -1, i32 -1)/' \
	    -e 's/@rc_dec_bit_neural(ptr %rc, i32 %pst)/@live_bit(ptr %rc, i32 %pst, i32 %gi, i32 -1)/' src/llvm/bitstream.ll; \
	} >"$@.bits.ll"
	@test "$$(grep -c 'call i32 @live_bit' "$@.bits.ll")" = 4
	@{ echo 'declare void @reset_edges(ptr)'; \
	  sed -e '/%rc_st *= alloca/s/64 x i8/292 x i8/' -e '/call void @rc_..._init(ptr %rc_st/a\
  call void @reset_edges(ptr %rc_st)' \
	    -e 's/store i32 12,    ptr %h1/store i32 1263538178, ptr %h1/' \
	    -e 's/icmp eq i32 %revision, 12$$/icmp eq i32 %revision, 1263538178/' src/llvm/codec.ll; \
	} >"$@.codec.ll"
	@test "$$(grep -c 'alloca \[292 x i8\]' "$@.codec.ll")" = 2; test "$$(grep -c 'call void @reset_edges' "$@.codec.ll")" = 3
	@test "$$(grep -c '1263538178' "$@.codec.ll")" = 2
	@for f in "$@.bits.ll" "$@.codec.ll" "$<"; do \
	  $(OPT) $(OPT_FLAGS) "$$f" | $(LLC) $(LLC_FLAGS) -o "$@.$$(basename "$$f").o"; done
	@$(LINKER) "$@.aaa_live.bits.ll.o" "$@.aaa_live.codec.ll.o" "$@.live_prior.ll.o" $(filter-out $(BUILD_DIR)/llvm_codec.o $(BUILD_DIR)/llvm_bitstream.o,$(filter %.o,$^)) $(LINK_FLAGS) -o "$@"

.PHONY: test-live-retry
test-live-retry: $(BUILD_DIR)/aaa_live tests/check_live_retry.ll
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/retry.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/check_live_retry.ll | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	link() { $(LINKER) "$$t/test.o" "$<.aaa_live.bits.ll.o" "$$1" $(BUILD_DIR)/prior_spline.o $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/check"; }; \
	link "$<.live_prior.ll.o"; "$$t/check"; \
	sed 's/i64 228,/i64 0,/' tests/live_prior.ll | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/stale.o"; \
	link "$$t/stale.o"; rc=0; "$$t/check" || rc=$$?; test "$$rc" = 1; \
	sed 's/ptr %state, ptr %snapshot, i64 292/ptr %state, ptr %snapshot, i64 64/' tests/check_live_retry.ll | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	link "$<.live_prior.ll.o"; rc=0; "$$t/check" || rc=$$?; test "$$rc" = 1; \
	echo 'PASS: discarded probe, fresh range and learned edges, 4095 prefix rollbacks, byte parity, decode, stale state detection'

.PHONY: test-reference-bounds
test-reference-bounds: tests/check_coordinate.ll $(BUILD_DIR)/audit_range.o $(BUILD_DIR)/mlir_neural_av_ae.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/coord.o"
	@$(LINKER) $(BUILD_DIR)/coord.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/coord"
	@$(BUILD_DIR)/coord
	@echo 'PASS: reference magnitude endpoints, invalid escapes and untouched destinations'

.PHONY: test-delta-bounds
test-delta-bounds: tests/check_delta.ll $(BUILD_DIR)/audit_range.o $(BUILD_DIR)/mlir_neural_av_ae.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/delta.o"
	@$(LINKER) $(BUILD_DIR)/delta.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/delta"
	@$(BUILD_DIR)/delta
	@echo 'PASS: neural innovation bounds before addition, signed extremes and invalid means'
.PHONY: test-range-chain
test-range-chain: tests/check_chain.ll $(BUILD_DIR)/llvm_bitstream.o $(MLIR_OBJS)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/chain.o"
	@$(LINKER) $(BUILD_DIR)/chain.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/chain"
	@$(BUILD_DIR)/chain
	@echo 'PASS: 8388608 chained decisions, every Q12 split, synchronized widths and terminal lengths'

$(BUILD_DIR)/forecast: tests/forecast.ll
	@mkdir -p $(BUILD_DIR)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: forecast-cost test-forecast
forecast-cost: $(BUILD_DIR)/forecast
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(COST_DIR)"; \
	t=$$(mktemp -d "$(COST_DIR)/forecast.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\trate\tframe\tspent_bytes\tremaining_bytes\ttotal_bytes\tflat_bytes\tactual_bytes\n' >"$$t/report"; \
	{ read -r header; while read -r clip rate bytes frames fps; do \
	  test "$$fps" = 30; test "$$bytes" -gt 16416; \
	  { echo "$$frames $$rate 16416"; awk -v c="$$clip" -v r="$$rate" '$$1==c&&$$2==r{print $$3,$$4,$$6}' "$(GALLERY)/packet-trace.tsv"; } | "$<" >"$$t/one"; \
	  awk -v c="$$clip" -v r="$$rate" -v n="$$frames" -v b="$$bytes" 'BEGIN{OFS="\t"} NF!=5||$$1!=NR-1||$$3<0||($$2+$$3-$$4)^2>1e-8{exit 1} \
	    {print c,r,$$0,b} END{if(NR!=n||$$2!=b||$$3!=0||$$4!=b)exit 1}' "$$t/one" | tr ' ' '\t' >>"$$t/report"; \
	done; } <"$(GALLERY)/wire.tsv"; test "$$(wc -l <"$$t/report")" -gt 1; \
	mv "$$t/report" "$(COST_DIR)/forecast.tsv"

test-forecast: $(BUILD_DIR)/forecast
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/projection.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '%s\n' '6 100 0' '0 1000 65535' '1 2000 65535' '2 2000 65535' '3 2500 65535' '4 30 500' '5 25 1' >"$$t/in"; \
	"$<" <"$$t/in" >"$$t/out"; awk 'NR==3{if($$4<=$$5)exit 1}NR==5{if($$3!=25)exit 1} END{if(NR!=6||$$4!=7555||$$3!=0)exit 1}' "$$t/out"; \
	sed 's/3 2500/3 30/' "$$t/in" | "$<" >"$$t/new"; head -3 "$$t/out" >"$$t/prefix"; head -3 "$$t/new" | cmp "$$t/prefix" -; \
	printf '%s\n' '1 250 16416' '0 25 65535' | "$<" | awk 'END{if(NR!=1||$$3!=0||$$4!=16441||$$5!=16441)exit 1}'; \
	for mutation in '3d' '4p' '3s/65535/65536/' '2s/1000/24/' '5s/^3/2/'; do if sed "$$mutation" "$$t/in" | "$<" >/dev/null; then exit 1; fi; done; \
	echo 'PASS: causal byte prediction, saturation, floor, exact final cost and malformed traces'

# Native file encoder fault injection. Replace only the result being
# tested. Each executable uses the production kernels and CLI.
define file_fault
set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/file.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
dd if=/dev/zero of="$$t/input" bs=12288 count=3 2>/dev/null; \
fault() { sed "$$1" src/llvm/codec.ll >"$$t/io.ll"; ! cmp -s src/llvm/codec.ll "$$t/io.ll" || exit 1; \
  $(OPT) $(OPT_FLAGS) "$$t/io.ll" | $(LLC) $(LLC_FLAGS) -o "$$t/io.o"; \
  $(LINKER) "$$t/io.o" $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/inject"; \
  for cmd in encode encode-cbr; do \
    rc=0; "$$t/inject" "$$cmd" "$$t/input" "$$t/out" 64 64 30 8 1 >"$$t/log" || rc=$$?; \
    test "$$rc" = 1; if grep -q 'AAA12 encode:' "$$t/log"; then exit 1; fi; \
  done; }
endef

.PHONY: test-count-seek
test-count-seek: $(BUILD_DIR)/aaa
	@$(file_fault); \
	fault 's/%sk = call i32 @fseek(ptr %fout, i64 28, i32 0)/%sk = add i32 0, -1/'; \
	fault 's/%wn = call i64 @fwrite(ptr %nf_ptr, i64 4, i64 1, ptr %fout)/%wn = add i64 0, 0/'; \
	"$<" encode "$$t/input" "$$t/file" 64 64 30 8 1 >"$$t/log"; \
	test "$$(od -An -tu4 -j28 -N4 "$$t/file")" -eq 3; \
	mkfifo "$$t/pipe"; cat "$$t/pipe" >"$$t/data" & pid=$$!; \
	"$<" encode "$$t/input" "$$t/pipe" 64 64 30 8 1 >"$$t/log"; wait "$$pid"; \
	printf '\000\000\000\000' | dd of="$$t/file" bs=1 seek=28 conv=notrunc 2>/dev/null; \
	cmp "$$t/file" "$$t/data"; echo 'PASS: failed seek and count patch, unknown count FIFO has no trailing count'

.PHONY: test-output-drain
test-output-drain: $(BUILD_DIR)/aaa
	@$(file_fault); \
	fault 's/%wh = call i64 @fwrite(ptr %hdr, i64 1, i64 32, ptr %fout)/%wh = add i64 0, 31/'; \
	fault 's/%flush_rc = call i32 @fflush(ptr %fout)/%flush_rc = add i32 0, -1/'; \
	fault 's/%write_error = call i32 @ferror(ptr %fout)/%write_error = add i32 0, 1/'; \
	fault 's/%finish_rc = or i32 %drained, %c_ou/%finish_rc = or i32 %drained, -1/'; \
	if test -c /dev/full; then \
	  rc=0; "$<" encode-cbr "$$t/input" /dev/full 64 64 30 8 1 >"$$t/log" || rc=$$?; test "$$rc" = 1; \
	fi; echo 'PASS: header, flush, sticky error and close failures do not announce success'

.PHONY: test-rgb-eof
test-rgb-eof: $(BUILD_DIR)/aaa
	@$(file_fault); \
	fault 's/%frame_count = udiv i64 %source_size, %frame_bytes/%frame_count = add i64 0, 4/'; \
	for extra in 1 4096 8191 8192 12287; do \
	  head -c "$$((12288+extra))" "$$t/input" >"$$t/short"; \
	  for cmd in encode encode-cbr; do \
	    rc=0; "$<" "$$cmd" "$$t/short" "$$t/bad" 64 64 30 8 1 >"$$t/log" || rc=$$?; test "$$rc" = 1; \
	  done; \
	done; \
	mkfifo "$$t/pipe"; cat "$$t/short" >"$$t/pipe" & pid=$$!; \
	rc=0; "$<" encode-cbr "$$t/pipe" "$$t/bad" 64 64 30 8 1 >"$$t/log" || rc=$$?; wait "$$pid"; test "$$rc" = 1; \
	cat "$$t/input" >"$$t/pipe" & pid=$$!; "$<" encode-cbr "$$t/pipe" "$$t/out" 64 64 30 8 1 >"$$t/log"; wait "$$pid"; \
	test "$$(od -An -tu4 -j28 -N4 "$$t/out")" -eq 3; echo 'PASS: complete FIFO, short planes, partial FIFO and early frame boundary'

.PHONY: test-packet-allocation
test-packet-allocation: $(BUILD_DIR)/aaa
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/packetmem.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed 's/%grown = call ptr @realloc(ptr %old, i64 %size)/%grown = inttoptr i64 0 to ptr/' src/llvm/inspect.ll | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/small.o"; \
	$(LINKER) "$$t/small.o" $(filter-out $(BUILD_DIR)/llvm_inspect.o,$(LLVM_OBJS)) $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/limited"; \
	for clip in $(CLIPS); do \
	  for r in $(COST_RATES); do file="$(GALLERY)/$$clip"_$$r.aaa; "$<" packets "$$file" >"$$t/good"; \
	    peak=$$(awk '{print $$12+0}' "$$t/good"); test "$$peak" -gt 0; \
	    rc=0; "$$t/limited" packets "$$file" >"$$t/test" 2>"$$t/log" || rc=$$?; \
	    if test "$$peak" -le 16432; then test "$$rc" = 0; cmp "$$t/good" "$$t/test"; echo local; \
	    else test "$$rc" = 1; grep -q 'invalid packet' "$$t/log"; echo overflow; fi; \
	  done; \
	done >"$$t/types"; grep -q local "$$t/types"; grep -q overflow "$$t/types"; \
	echo "PASS: $$(grep -c local "$$t/types") inline, $$(grep -c overflow "$$t/types") checked allocation failures"

.PHONY: test-packet-weights
test-packet-weights: $(BUILD_DIR)/aaa $(BUILD_DIR)/entropy_audit $(BUILD_DIR)/prior_replay
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/weights.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)/sample-10s_100.aaa" "$$t/in"; \
	reject() { rc=0; "$$@" >"$$t/stdout" 2>"$$t/log" || rc=$$?; test "$$rc" = 1; grep -Fxq "AA12 nonfinite coefficient $$i" "$$t/log"; test ! -e "$$t/out"; }; \
	for i in 0 3455 4064 4095; do \
	  for bits in '\000\000\200\177' '\000\000\200\377' '\001\000\200\177' '\000\000\300\177'; do \
	    printf '%b' "$$bits" | dd of="$$t/in" bs=1 seek=$$((32+4*i)) conv=notrunc 2>/dev/null; \
	    reject "$<" packets "$$t/in"; reject "$(BUILD_DIR)/entropy_audit" "$$t/in"; reject "$(BUILD_DIR)/prior_replay" pack "$$t/in" "$$t/out"; \
	  done; \
	  printf '\377\377\177\177' | dd of="$$t/in" bs=1 seek=$$((32+4*i)) conv=notrunc 2>/dev/null; "$<" packets "$$t/in" >/dev/null; \
	done; echo 'PASS: 48 nonfinite refusals before setup and finite exponent boundary accepted'

# Offline selection across native quantizer trials after reversible coding.
# A live packet is eligible only after its original private bytes and the
# corresponding AA12 representation have both been reproduced exactly.
PACKED_DIR ?= $(COST_DIR)/packed
.PHONY: packed-offers live-evaluate
LIVE_GALLERY ?= $(abspath $(BUILD_DIR))/feedback
live-evaluate: search-budget
	@test "$(abspath $(LIVE_GALLERY))" != "$(abspath $(GALLERY))"
	@$(MAKE) --no-print-directory native-evaluate RATES="$(COST_RATES)" EVAL_PROGRAM="$(BUILD_DIR)/aaa_live" GALLERY="$(LIVE_GALLERY)"

packed-offers: search-budget compare-inputs $(BUILD_DIR)/prior_replay $(if $(filter 1,$(SYNTHESIS)),$(BUILD_DIR)/aaa $(BUILD_DIR)/aaa_live)
	@set -euo pipefail; export LC_ALL=C; \
	out="$(abspath $(PACKED_DIR))"; test ! -e "$$out"; mkdir -p "$$(dirname "$$out")"; \
	t=$$(mktemp -d "$$out.tmp.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	replay="$(abspath $(BUILD_DIR))/prior_replay"; mkdir "$$t/selected"; \
	printf 'side\tclip\ttarget_kbps\tsource_bytes\tpacked_bytes\tsource_sha256\tpacked_sha256\taa12_sha256\n' >"$$t/receipts.tsv"; \
	hash() { shasum -a 256 <"$$1" | cut -d' ' -f1; }; \
	for side in control feedback; do \
	  src="$(abspath $(BASELINE))"; if test "$$side" = feedback; then src="$(abspath $(GALLERY))"; fi; \
	  d="$$t/$$side"; mkdir "$$d"; head -1 "$$src/results.tsv" >"$$d/results.tsv"; head -1 "$$src/inputs.tsv" >"$$d/inputs.tsv"; \
	  for c in $(CLIPS); do \
	    case "$$c" in video|sample-10s|sample-10s-2160p|Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	    awk -v c="$$c" '$$1==c{print;n++}END{if(n!=1)exit 1}' "$$src/inputs.tsv" >>"$$d/inputs.tsv"; \
	    for r in $(COST_RATES); do \
	      case "$$r" in ''|0*|*[!0-9]*) exit 1;; esac; \
	      f=$$c"_"$$r; orig="$$src/$$f.aaa"; aa="$$orig"; packed="$$d/$$f.aaa"; \
	      if test "$$side" = feedback; then \
	        aa="$$t/base"; "$$replay" unpack "$$orig" "$$aa" >/dev/null; \
	        "$$replay" pack-tail "$$aa" "$$t/check" >/dev/null; cmp "$$orig" "$$t/check"; rm "$$t/check"; \
	      fi; \
	      "$$replay" pack-role "$$aa" "$$packed" >/dev/null; "$$replay" unpack "$$packed" "$$t/check" >/dev/null; cmp "$$aa" "$$t/check"; \
	      if test "$(SYNTHESIS)" = 1; then $(MAKE) --no-print-directory -s synthesize-offer SOURCE_KIND="$$side" SOURCE_CLIP="$$c" SOURCE_CAPTURE="$$src/$$f" RESTORED_CAPTURE="$$t/check" >>"$$t/synthesis.tsv"; fi; rm "$$t/check"; \
	      b=$$(wc -c <"$$packed"); old=$$(wc -c <"$$orig"); \
	      awk -v c="$$c" -v r="$$r" -v b="$$b" -v old="$$old" 'BEGIN{FS=OFS="\t"} $$1==c&&$$2==r{if(NF!=19||$$4<=0||sprintf("%.6f",old*0.24/$$4)!=$$3)exit 1; \
	        $$3=sprintf("%.6f",b*0.24/$$4);for(k=12;k<=15;k++)$$k="NA";print;found++} END{if(found!=1)exit 1}' "$$src/results.tsv" >>"$$d/results.tsv"; \
	      ln -s "$$src/$$f.json" "$$d/$$f.json"; \
	      printf '%s\t%s\t%d\t%d\t%d\t%s\t%s\t%s\n' "$$side" "$$c" "$$r" "$$old" "$$b" "$$(hash "$$orig")" "$$(hash "$$packed")" "$$(hash "$$aa")" >>"$$t/receipts.tsv"; \
	      if test "$$side" = feedback; then rm "$$aa"; fi; \
	    done; \
	  done; \
	done; \
	$(MAKE) --no-print-directory -s joint-offers BASELINE="$$t/control" GALLERY="$$t/feedback" COST_DIR="$$t"; \
	{ read -r header; while read -r c budget cap status id r bytes rest; do \
	  if test "$$status" = INFEASIBLE; then continue; fi; test "$$status" = SELECT; test "$$bytes" -le "$$cap"; \
	  side=control; if test "$$((id%2))" = 1; then side=feedback; fi; \
	  file="$$t/$$side/$$c"_$$r.aaa; test "$$(wc -c <"$$file")" = "$$bytes"; \
	  ln "$$file" "$$t/selected/$$c"_$$budget.kan; \
	done; } <"$$t/choices.tsv"; \
	mkdir "$$out"; mv "$$t"/* "$$out/"; cat "$$out/choices.tsv"

.PHONY: test-packed-offers
test-packed-offers: $(BUILD_DIR)/prior_replay
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/packed.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	try() { $(MAKE) -s --no-print-directory packed-offers PACKED_DIR="$$t/results" CLIPS=sample-10s COST_RATES=100 "$$@"; }; \
	try >"$$t/log"; test "$$(wc -l <"$$t/results/receipts.tsv")" = 3; \
	awk 'NR==2{if($$4!="SELECT"||$$7>$$3)exit 1} END{if(NR!=2)exit 1}' "$$t/results/choices.tsv"; \
	f="$$t/results/selected/sample-10s_100.kan"; test -s "$$f"; \
	src=control; if test "$$(tail -1 "$$t/results/choices.tsv" | cut -f5)" = 1; then src=feedback; fi; \
	cmp "$$f" "$$t/results/$$src/sample-10s_100.aaa"; cp "$$f" "$$t/pin"; \
	if try >"$$t/log" 2>&1; then exit 1; fi; cmp "$$f" "$$t/pin"; mv "$$t/results" "$$t/ok"; \
	mkdir "$$t/altered"; cp "$(BASELINE)"/{results.tsv,inputs.tsv,sample-10s_100.json} "$$t/altered"; \
	head -c -1 "$(BASELINE)/sample-10s_100.aaa" >"$$t/altered/sample-10s_100.aaa"; \
	if try BASELINE="$$t/altered" >"$$t/log" 2>&1; then exit 1; fi; test ! -e "$$t/results"; \
	echo 'PASS: delivered bytes, cap, existing output preserved and incomplete capture refused'

.PHONY: test-sustained
test-sustained: $(BUILD_DIR)/perceptual_cost
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/runs.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for pattern in 0 1; do \
	  awk -v p=$$pattern 'BEGIN{for(i=0;i<60;i++){a=i<30?100:0;b=i%2?100:0;print i,p?a:b,p?b:a}}' >"$$t/in"; \
	  "$<" <"$$t/in" >"$$t/base$$pattern"; "$<" --sustained <"$$t/in" >"$$t/out$$pattern"; \
	done; cmp "$$t/base0" "$$t/base1"; \
	grep -Fxq '60 50.000000000 50.000000000 78.033008589 70.710678119' "$$t/out1"; \
	grep -Fxq '60 50.000000000 50.000000000 70.710678119 78.033008589' "$$t/out0"; \
	echo '0 40 75' | "$<" --sustained | grep -Fxq '1 40.000000000 75.000000000 60.000000000 25.000000000'; \
	if echo '0 0 0' | "$<" --bad; then exit 1; fi; \
	for c in $(CLIPS); do for r in $(COST_RATES); do file="$(GALLERY)/$$c"_$$r.json; \
	  $(packet_loss) --sustained | awk -v f="$$c/$$r" '{print f,$$0}'; done; done; \
	echo 'PASS: terminal sustained losses independently affect VMAF and NEG'

# Each source and target pair generates two candidates. Limit both the
# per source ID space and the total number of full clip candidates.
SEARCH_LIMIT ?= 32
.PHONY: search-budget test-search-budget
search-budget:
	@set -eu; limit="$(SEARCH_LIMIT)"; \
	case "$$limit" in ''|0*|*[!0-9]*) exit 1;; esac; test "$$limit" -le 256; \
	seen=' '; clips=0; rates=0; \
	for c in $(CLIPS); do \
	  case "$$c" in video|sample-10s|sample-10s-2160p|Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	  case "$$seen" in *" $$c "*) exit 1;; esac; seen="$$seen$$c "; clips=$$((clips+1)); \
	done; seen=' '; \
	for r in $(COST_RATES); do \
	  case "$$r" in ''|0*|*[!0-9]*) exit 1;; esac; test "$$r" -le 1000000; \
	  case "$$seen" in *" $$r "*) exit 1;; esac; seen="$$seen$$r "; rates=$$((rates+1)); \
	done; \
	total=$$((2*clips*rates)); test "$$total" -gt 0; test "$$rates" -le 32; \
	if test "$$total" -gt "$$limit"; then echo "Search needs $$total candidates, limit $$limit" >&2; exit 1; fi

test-search-budget:
	@set -eu; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/limit.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s --no-print-directory search-budget "$$@"; }; \
	run SEARCH_LIMIT=32; run CLIPS=video COST_RATES="$$(seq 1 32 | paste -sd ' ' -)" SEARCH_LIMIT=64; \
	for arg in 'SEARCH_LIMIT=31' 'SEARCH_LIMIT=-1' 'COST_RATES=100 100' 'COST_RATES=001' 'COST_RATES=' 'CLIPS=video video' 'CLIPS=unknown' 'COST_RATES=1000001'; do \
	  if run "$$arg" >"$$t/log" 2>&1; then exit 1; fi; done; \
	if run CLIPS=video COST_RATES="$$(seq 1 33 | paste -sd ' ' -)" SEARCH_LIMIT=256 >"$$t/log" 2>&1; then exit 1; fi; \
	for mode in joint-offers packed-offers live-evaluate; do \
	  if $(MAKE) -s --no-print-directory -j1 "$$mode" SEARCH_LIMIT=1 CLIPS=video COST_RATES=100 COST_DIR="$$t/cost" LIVE_GALLERY="$$t/live" >"$$t/log" 2>&1; then exit 1; fi; \
	  grep -q 'Search needs 2 candidates' "$$t/log"; test ! -e "$$t/live"; test ! -e "$$t/cost"; done; \
	echo 'PASS: per source and aggregate offer limits enforced before native work'

# Compare decoded data before an offer can affect the frontier. The
# extra descriptors hold the FIFO open until even a failing decoder exits.
.PHONY: synthesize-offer
synthesize-offer: $(BUILD_DIR)/aaa $(BUILD_DIR)/aaa_live
	@set -euo pipefail; export LC_ALL=C; \
	t=$$(mktemp -d "$(abspath $(BUILD_DIR))/synthesis.XXXXXX"); a=; b=; k=; \
	trap 'for p in $$a $$b $$k; do kill "$$p" 2>/dev/null || :; wait "$$p" 2>/dev/null || :; done; rm -rf "$$t"' EXIT; \
	frames=300; area=$$((1920*1080)); \
	case "$(SOURCE_CLIP)" in \
	  sample-10s-2160p) area=$$((3840*2160)); audio=882000;; \
	  sample-10s) frames=303; audio=1802104;; video) audio=1920000;; \
	  Big_Buck_Bunny_1080_10s_5MB) audio=0;; *) exit 1;; esac; \
	case "$(SOURCE_KIND)" in control) codec=aaa;; feedback) codec=aaa_live;; *) exit 1;; esac; \
	ref="$(abspath $(SOURCE_CAPTURE))"; check="$(abspath $(RESTORED_CAPTURE))"; \
	cd "$$(dirname "$$ref")"; test -s "$$ref.aaa"; test -s "$$check"; \
	test "$$(wc -c <"$$ref.pcm")" -eq "$$audio"; \
	hash=$$(shasum -a 256 build/aaa10_weights.bin | cut -d' ' -f1); \
	awk -v c="$(SOURCE_CLIP)" -v h="$$hash" '$$1==c{n++;if($$4!=h)exit 1}END{if(n!=1)exit 1}' inputs.tsv; \
	mkfifo "$$t/ref" "$$t/out" "$$t/full"; \
	(tee "$$t/full" <"$$t/out" | wc -c >"$$t/n") & k=$$!; \
	"$(abspath $(BUILD_DIR))/$$codec" decode "$$ref.aaa" "$$t/ref" 3 "$$t/ref.pcm" 3>"$$t/ref" >"$$t/ref.log" & a=$$!; \
	"$(abspath $(BUILD_DIR))/aaa" decode "$$check" "$$t/out" 3 "$$t/out.pcm" 3>"$$t/out" >"$$t/out.log" & b=$$!; \
	cmp "$$t/ref" "$$t/full"; wait "$$a"; a=; wait "$$b"; b=; wait "$$k"; k=; \
	test "$$(cat "$$t/n")" -eq "$$((frames*area*3))"; \
	cmp "$$t/ref.pcm" "$$t/out.pcm"; cmp "$$ref.pcm" "$$t/out.pcm"; \
	printf '%s\t%s\t%d\t%d\t%d\t%s\n' "$(SOURCE_KIND)" "$$(basename "$$ref")" "$$frames" "$$((frames*area*3))" "$$audio" "$$hash"

.PHONY: test-synthesis
test-synthesis: $(BUILD_DIR)/aaa $(BUILD_DIR)/aaa_live $(BUILD_DIR)/prior_replay
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/gate.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/build"; cp "$(GALLERY)"/{inputs.tsv,build/aaa10_weights.bin,sample-10s_100.aaa,sample-10s_100.pcm} "$$t"; \
	mv "$$t/aaa10_weights.bin" "$$t/build/"; \
	"$(BUILD_DIR)/prior_replay" unpack "$$t/sample-10s_100.aaa" "$$t/original" >/dev/null; \
	verify() { $(MAKE) -s --no-print-directory synthesize-offer SOURCE_KIND=feedback SOURCE_CLIP=sample-10s SOURCE_CAPTURE="$$t/sample-10s_100" RESTORED_CAPTURE="$$1"; }; \
	verify "$$t/original"; \
	head -c 100 "$$t/original" >"$$t/bad"; if verify "$$t/bad" >"$$t/log" 2>&1; then exit 1; fi; \
	printf 'X' >>"$$t/sample-10s_100.pcm"; if verify "$$t/original" >"$$t/log" 2>&1; then exit 1; fi; \
	echo 'PASS: full private synthesis, malformed restore and extra PCM byte'

$(BUILD_DIR)/bracket: tests/bracket.ll
	@mkdir -p $(BUILD_DIR)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

SEARCH_CLIP ?= video
SEARCH_TARGET ?= 100
.PHONY: bracket-rates bracket-evaluate test-brackets
bracket-rates: $(BUILD_DIR)/bracket
	@set -euo pipefail; export LC_ALL=C; \
	choice=$$(awk -v c="$(SEARCH_CLIP)" -v t="$(SEARCH_TARGET)" \
	  '$$1==c&&$$2==t{if(++n>1||$$4!="SELECT"||$$5!~/^[0-9]+$$/||$$5>63||$$7>$$3)exit 1; s=$$5%2?"feedback":"control";r=$$6;b=$$7}END{if(n!=1)exit 1; print s,r,b}' "$(PACKED_DIR)/choices.tsv"); read -r side r bytes <<<"$$choice"; \
	awk -v c="$(SEARCH_CLIP)" -v s="$$side" -v r="$$r" -v b="$$bytes" \
	  '$$1==s&&$$2==c{if(NF!=8||$$3!~/^[1-9][0-9]*$$/||$$5!~/^[1-9][0-9]*$$/||($$3==r&&$$5!=b))exit 1;print $$3,$$5,($$3==r)}' "$(PACKED_DIR)/receipts.tsv" | \
	sort -nk1 | "$<" | awk '{if($$1)print $$1;if($$2)print $$2}'

BRACKET_DIR ?= $(abspath $(BUILD_DIR))/bracket-capture
bracket-evaluate: $(BUILD_DIR)/aaa $(BUILD_DIR)/aaa_live
	@set -euo pipefail; rates=$$($(MAKE) --no-print-directory -s bracket-rates); \
	test -n "$$rates" || { echo 'No unsampled integer inside bracket' >&2; exit 1; }; \
	rates=$$(echo $$rates); $(MAKE) --no-print-directory search-budget CLIPS="$(SEARCH_CLIP)" COST_RATES="$$rates"; \
	program=$$(awk -v c="$(SEARCH_CLIP)" -v t="$(SEARCH_TARGET)" '$$1==c&&$$2==t{print $$5%2?"aaa_live":"aaa"}' "$(PACKED_DIR)/choices.tsv"); \
	test ! -e "$(BRACKET_DIR)"; mkdir -p "$$(dirname "$(BRACKET_DIR)")"; mkdir "$(BRACKET_DIR)"; \
	$(MAKE) --no-print-directory native-evaluate CLIPS="$(SEARCH_CLIP)" RATES="$$rates" EVAL_PROGRAM="$(BUILD_DIR)/$$program" GALLERY="$(BRACKET_DIR)"
test-brackets: $(BUILD_DIR)/bracket
	@set -euo pipefail; \
	printf '100 1 0\n250 9 1\n3000 4 0\n' | "$<" | grep -Fxq '175 1625'; \
	printf '100 1 1\n101 2 0\n' | "$<" | grep -Fxq '0 0'; \
	printf '100 1 0\n250 2 1\n' | "$<" | grep -Fxq '175 0'; \
	for row in '101 2 1' '100 1 0' '99 1 0' '250 -1 0' '250 1 2' '250 2' 'bad'; do \
	  if printf '100 1 1\n%s\n' "$$row" | "$<"; then exit 1; fi; done; \
	if echo '100 1 0' | "$<"; then exit 1; fi; \
	echo 'PASS: both neighbors, inverted sizes, edge winner, closed gaps and stale input rejection'

# Eligibility for interval refinement is derived from measured wire bytes.
JUMP_SIDE ?= feedback
JUMP_DIR ?= $(abspath $(BUILD_DIR))/jump-capture
.PHONY: jump-rate jump-evaluate test-jumps
jump-rate: $(BUILD_DIR)/bracket
	@set -euo pipefail; export LC_ALL=C; \
	case "$(JUMP_SIDE)" in control|feedback) :;; *) exit 1;; esac; \
	$(MAKE) -s --no-print-directory search-budget CLIPS="$(SEARCH_CLIP)" COST_RATES="$(SEARCH_TARGET)"; \
	n=300; if test "$(SEARCH_CLIP)" = sample-10s; then n=303; fi; \
	awk -v c="$(SEARCH_CLIP)" -v s="$(JUMP_SIDE)" -v cap="$$((n*$(SEARCH_TARGET)*1000/240))" \
	  '$$1==s&&$$2==c{if(NF!=8||$$3!~/^[1-9][0-9]*$$/||$$5!~/^[1-9][0-9]*$$/)exit 1;print $$3,$$5,($$5<=cap)}' "$(PACKED_DIR)/receipts.tsv" | \
	sort -nk1 | "$<" --jump | awk '$$1{print $$1}'

jump-evaluate: $(BUILD_DIR)/aaa $(BUILD_DIR)/aaa_live
	@set -euo pipefail; rate=$$($(MAKE) --no-print-directory -s jump-rate); \
	test -n "$$rate" || { echo 'No rate jump needs refinement' >&2; exit 1; }; \
	program=aaa; if test "$(JUMP_SIDE)" = feedback; then program=aaa_live; fi; \
	test ! -e "$(JUMP_DIR)"; mkdir -p "$$(dirname "$(JUMP_DIR)")"; mkdir "$(JUMP_DIR)"; \
	$(MAKE) --no-print-directory native-evaluate CLIPS="$(SEARCH_CLIP)" RATES="$$rate" EVAL_PROGRAM="$(BUILD_DIR)/$$program" GALLERY="$(JUMP_DIR)"

test-jumps: $(BUILD_DIR)/bracket
	@set -euo pipefail; \
	printf '100 10 1\n200 20 1\n500 50 1\n' | "$<" --jump | grep -Fxq '0 0'; \
	printf '100 10 1\n200 20 1\n500 120 1\n' | "$<" --jump | grep -Fxq '350 0'; \
	printf '100 100 1\n200 90 1\n500 200 1\n' | "$<" --jump | grep -Fxq '150 0'; \
	printf '100 100 1\n200 90 1\n500 200 0\n' | "$<" --jump | grep -Fxq '350 0'; \
	printf '100 100 1\n101 900 0\n102 100 1\n' | "$<" --jump | grep -Fxq '0 0'; \
	if echo '1 1 1' | "$<" --jump; then exit 1; fi; \
	echo 'PASS: flat efficiency, nonlinear jump, inversion, cap crossing and exhausted intervals'

$(BUILD_DIR)/reset_cost: tests/reset_cost.ll
	@mkdir -p $(BUILD_DIR)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: reset-prices test-reset-prices
reset-prices: $(BUILD_DIR)/reset_cost
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(COST_DIR)"; \
	t=$$(mktemp -d "$(COST_DIR)/reset.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\trate\tframe\treference_bytes\tcontinuation_bytes\tpremium_bytes\tprior_payload_bytes\n' >"$$t/report"; \
	{ read -r header; while read -r c r bytes n hz; do \
	  test "$$hz" = 30; \
	  awk -v c="$$c" -v r="$$r" -v n="$$n" -v b="$$bytes" '$$1==c&&$$2==r{count++;sum+=$$4;print $$3,$$4,$$5} END{if(count!=n||sum+16416!=b)exit 1}' "$(GALLERY)/packet-trace.tsv" | \
	  "$<" | awk -v c="$$c" -v r="$$r" 'BEGIN{OFS="\t"}{print c,r,$$1,$$2,$$3,$$4,$$5}' >>"$$t/report"; \
	done; } <"$(GALLERY)/wire.tsv"; test "$$(wc -l <"$$t/report")" -gt 1; mv "$$t/report" "$(COST_DIR)/resets.tsv"

test-reset-prices: $(BUILD_DIR)/reset_cost
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/price.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{for(i=0;i<21;i++) print i,i%10?100+i:(i==10?250:25),i%10?0:1}' >"$$t/in"; \
	"$<" <"$$t/in" >"$$t/report"; \
	printf '10 250 105.500 144.500 970\n20 25 115.500 -90.500 2255\n' | cmp - "$$t/report"; \
	for m in '1s/1$$/0/' '3d' '4s/0$$/1/' '7s/0$$/2/' '11s/250/24/'; do \
	  if sed "$$m" "$$t/in" | "$<" >/dev/null; then exit 1; fi; done; \
	echo 'PASS: opening reference excluded, trailing window, signed price, insufficient history and malformed input'

$(BUILD_DIR)/reference_share: tests/reference_share.ll tests/forecast.ll
	@mkdir -p $(BUILD_DIR)
	@{ cat "$<"; sed -n '/^define internal double @edge(/,/^}/p' tests/forecast.ll; } | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: reference-shares test-reference-shares
reference-shares: $(BUILD_DIR)/reference_share
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(COST_DIR)"; \
	t=$$(mktemp -d "$(COST_DIR)/share.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\trate\tstart\tframes\tkey_bytes\tgroup_bytes\tflat\tprediction\tactual\tnext_offset\n' >"$$t/report"; \
	{ read -r header; while read -r c r bytes n hz; do \
	  test "$$hz" = 30; \
	  awk -v c="$$c" -v r="$$r" -v n="$$n" -v b="$$bytes" 'function flush(){if(len)print start,len,key,cost,q} \
	    $$1==c&&$$2==r{if($$3!=count++||$$4<25||$$5!~/^[01]$$/||(!$$3&&!$$5))exit 1; \
	    if($$5){flush();key=$$4;q=$$6;start=$$3;len=cost=0}len++;cost+=$$4;sum+=$$4} \
	    END{if(count!=n||sum+16416!=b)exit 1;flush()}' "$(GALLERY)/packet-trace.tsv" | \
	  "$<" | awk -v c="$$c" -v r="$$r" '{print c,r,$$0}' | tr ' ' '\t' >>"$$t/report"; \
	done; } <"$(GALLERY)/wire.tsv"; test "$$(wc -l <"$$t/report")" -gt 1; mv "$$t/report" "$(COST_DIR)/shares.tsv"

test-reference-shares: $(BUILD_DIR)/reference_share
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/shares.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '%s\n' '0 50 200 2000 1' '50 50 220 2000 1' '100 50 200 2000 1' >"$$t/in"; \
	"$<" <"$$t/in" >"$$t/base"; sed '3s/200 /500 /' "$$t/in" | "$<" >"$$t/change"; \
	cut -d' ' -f6 "$$t/base" >"$$t/pred"; cut -d' ' -f6 "$$t/change" | cmp - "$$t/pred"; \
	awk 'NR==1&&$$6!=0.02{exit 1}NR==2&&($$6!=0.1||$$8>=0||$$8<=-0.0025){exit 1}NR==3&&($$6<=0.1||$$6>=0.11){exit 1}{last=$$6}END{if(NR!=3)exit 1}' "$$t/base"; \
	for m in '2d' '1s/200 /1 /' '1s/2000/201/' '2s/1$$/65536/' '1s/50 /0 /'; do \
	  if sed "$$m" "$$t/in" | "$<" >/dev/null; then exit 1; fi; done; \
	echo 'PASS: causal prediction, online edge updates, malformed groups and impossible sizes'

$(BUILD_DIR)/reserve: tests/reserve.ll
	@mkdir -p $(BUILD_DIR)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: reset-reserve test-reserve
reset-reserve: $(BUILD_DIR)/reserve reference-shares
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(COST_DIR)/reserve.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\trate\tend\tfuture\treset_bytes\tinter_floor\tavailable\tshortfall\n' >"$$t/report"; \
	{ read -r header; while read -r c r bytes n hz; do \
	  awk -v c="$$c" -v r="$$r" -v n="$$n" '$$1==c&&$$2==r{if(!seen++)print n,$$4,int(n*r*1000/240); \
	    p=$$9+$$10;printf "%d %d %.0f %.9f\n",$$3,$$4,$$6,p<0?0:(p>1?1:p)}' "$(COST_DIR)/shares.tsv" | \
	  "$<" | awk -v c="$$c" -v r="$$r" -v n="$$n" -v b="$$bytes" '{print c,r,$$0} \
	    END{if($$1!=n||$$2||$$3||$$4||$$5-$$6!=int(n*r*1000/240)-b)exit 1}' | tr ' ' '\t' >>"$$t/report"; \
	done; } <"$(GALLERY)/wire.tsv"; mv "$$t/report" "$(COST_DIR)/reserve.tsv"

test-reserve: $(BUILD_DIR)/reserve
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/reserve.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '%s\n' '75 30 20000' '0 30 1000 0.1251' '30 30 2000 0' '60 15 1000 1' >"$$t/in"; \
	"$<" <"$$t/in" >"$$t/out"; \
	printf '30 2 252 1075 1257 0\n60 1 25 350 209 0\n75 0 0 0 0 416\n' | cmp - "$$t/out"; \
	printf '%s\n' '74 30 20000' '0 30 1000 0.25' '30 44 2000 0' | "$<" | grep -Fxq '30 1 250 1075 1259 0'; \
	for m in '2d' '4d' '1s/30/45/' '3s/2000/500/' '2s/0.1251/nan/' '2s/0.1251/1.2/'; do \
	  if sed "$$m" "$$t/in" | "$<" >/dev/null; then exit 1; fi; done; \
	echo 'PASS: future references, rounded bytes, half interval, suppressed tail, overshoot and malformed schedules'

# Access to future signal is independent of encode speed. Declare the
# actual evaluation protocol, never infer causality from the program name.
MODE_DIR ?= $(BUILD_DIR)/mode
.PHONY: capture-mode compare-mode test-mode
capture-mode:
	@set -euo pipefail; export LC_ALL=C; d="$(GALLERY)"; test ! -e "$$d/.evaluating"; \
	t=$$(mktemp "$$d/.mode.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	h=$$(shasum -a 256 <"$$d/results.tsv" | cut -d' ' -f1); \
	awk -v h="$$h" -v a="$(FUTURE_FRAMES)" -v b="$(PREPASSES)" -v c="$(FINAL_MODEL)" 'BEGIN{OFS="\t"; \
	  if(a!~/^(0|[1-9][0-9]*)$$/||b!~/^(0|[1-9][0-9]*)$$/||c!~/^[01]$$/)exit 1; \
	  print "results_sha256","future_frames","prepasses","final_model","access"; \
	  print h,a,b,c,(a||b||c)?"offline":"causal"}' >"$$t"; ln "$$t" "$$d/access.tsv"

compare-mode:
	@if test -n "$(BASELINE_SHA256)" || test -e "$(BASELINE)/baseline.sha256"; then $(MAKE) verify-baseline; fi
	@set -euo pipefail; export LC_ALL=C; mkdir -p "$(MODE_DIR)"; \
	t=$$(mktemp -d "$(MODE_DIR)/access.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for side in base candidate; do \
	  src="$(BASELINE)"; if test "$$side" = candidate; then src="$(GALLERY)"; fi; \
	  test -n "$$src"; test ! -e "$$src/.evaluating"; mkdir "$$t/$$side"; \
	  cp "$$src"/{inputs.tsv,results.tsv,access.tsv} "$$t/$$side/"; \
	  hash=$$(shasum -a 256 <"$$t/$$side/results.tsv" | cut -d' ' -f1); \
	  awk -F '\t' -v h="$$hash" 'NR==1{if($$0!="results_sha256\tfuture_frames\tprepasses\tfinal_model\taccess")exit 1;next} \
	    {if(NF!=5||$$1!=h||$$2!~/^(0|[1-9][0-9]*)$$/||$$3!~/^(0|[1-9][0-9]*)$$/||$$4!~/^[01]$$/||$$5!=(($$2||$$3||$$4)?"offline":"causal"))exit 1;print $$5} \
	    END{if(NR!=2)exit 1}' "$$t/$$side/access.tsv" >"$$t/$$side/mode"; \
	done; \
	cmp -s "$$t/base/mode" "$$t/candidate/mode" || { echo 'Different signal access protocols' >&2; exit 1; }; \
	m=$$(cat "$$t/base/mode"); \
	$(MAKE) -s --no-print-directory compare-quality REQUIRE_INPUTS=1 BASELINE="$$t/base" GALLERY="$$t/candidate" BASELINE_SHA256=; \
	awk -v m="$$m" 'BEGIN{OFS="\t"}{print (NR==1?"access":m),$$0}' "$$t/candidate/deltas.tsv" >"$$t/report"; \
	mv "$$t/report" "$(MODE_DIR)/$$m.tsv"

test-mode:
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/access.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t"/{a,b}; for d in a b; do cp "$(GALLERY)"/{results.tsv,inputs.tsv} "$$t/$$d"; done; \
	mark() { $(MAKE) -s --no-print-directory capture-mode GALLERY="$$t/$$1" FUTURE_FRAMES="$$2" PREPASSES="$$3" FINAL_MODEL="$$4"; }; \
	pair() { $(MAKE) -s --no-print-directory compare-mode BASELINE="$$t/a" GALLERY="$$t/b" MODE_DIR="$$t/out"; }; \
	reject() { if pair >"$$t/log" 2>&1; then exit 1; fi; }; \
	mark a 0 0 0; reject; mark b 0 0 0; pair; test -s "$$t/out/causal.tsv"; \
	for spec in '1 0 0' '0 1 0' '0 0 1'; do rm "$$t/b/access.tsv"; mark b $$spec; reject; done; \
	rm "$$t/a/access.tsv"; mark a 1 1 0; pair; test -s "$$t/out/offline.tsv"; \
	sed -i.bak 's/offline/causal/' "$$t/a/access.tsv"; reject; mv "$$t/a/access.tsv.bak" "$$t/a/access.tsv"; \
	echo >>"$$t/a/results.tsv"; reject; \
	echo 'PASS: access classes, mixed pairs, missing declarations, contradictory labels and stale results'

$(BUILD_DIR)/rate_update: tests/rate_update.ll
	@mkdir -p $(BUILD_DIR)
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-rate-update tune-offers
test-rate-update: $(BUILD_DIR)/rate_update
	@set -euo pipefail; \
	echo '100 126250 113401' | "$<" | grep -Fxq 109; \
	echo '100 125000 500000' | "$<" | grep -Fxq 88; \
	echo '100 125000 25000' | "$<" | grep -Fxq 112; \
	echo '100 125000 122500' | "$<" | grep -Fxq 100; \
	echo '1000000 1262500000 1' | "$<" | grep -Fxq 1000000; \
	echo '1 1 1000000' | "$<" | grep -Fxq 1; \
	for line in '0 1 1' '100 0 1' '100 1 0' '1 1 1 1' '1 1' '1000001 100 100' '1 1 -1'; do \
	  if echo "$$line" | "$<"; then exit 1; fi; done; \
	echo 'PASS: underfill, overshoot, fixed point, both step limits, range and malformed feedback'

TUNE_STEPS ?= 2
TUNE_DIR ?= $(abspath $(BUILD_DIR))/tuning
tune-offers: $(BUILD_DIR)/rate_update $(BUILD_DIR)/prior_replay $(BUILD_DIR)/perceptual_cost $(BUILD_DIR)/portfolio_cache $(BUILD_DIR)/aaa_live
	@set -euo pipefail; export LC_ALL=C; c="$(SEARCH_CLIP)"; r="$(SEARCH_TARGET)"; \
	$(MAKE) -s --no-print-directory search-budget CLIPS="$$c" COST_RATES="$$r"; \
	set -- $$c; test "$$#" = 1; set -- $$r; test "$$#" = 1; \
	case "$(TUNE_STEPS)" in 1|2|3|4) :;; *) exit 1;; esac; test "$$((1+$(TUNE_STEPS)))" -le "$(SEARCH_LIMIT)"; \
	n=300; if test "$$c" = sample-10s; then n=303; fi; cap=$$((r*1000*n/240)); \
	base="$(abspath $(GALLERY))"; out="$(abspath $(TUNE_DIR))"; test ! -e "$$base/.evaluating"; \
	test ! -e "$$out"; mkdir -p "$$(dirname "$$out")"; mkdir "$$out"; \
	src="$$base"; seen=' '; replay="$(BUILD_DIR)/prior_replay"; \
	for ((id=0;id<=$(TUNE_STEPS);id++)); do \
	  case "$$seen" in *" $$r "*) break;; esac; seen="$$seen$$r "; \
	  if test "$$id" -gt 0; then \
	    src="$$out/round$$id"; $(MAKE) -s --no-print-directory live-evaluate LIVE_GALLERY="$$src" CLIPS="$$c" COST_RATES="$$r"; \
	    awk -v c="$$c" '$$1==c{print;n++}END{if(n!=1)exit 1}' "$$base/inputs.tsv" >"$$out/ref"; \
	    tail -n+2 "$$src/inputs.tsv" | cmp - "$$out/ref"; \
	  fi; \
	  f="$$src/$$c"_$$r; stream="$$out/$$id.kan"; \
	  "$$replay" unpack "$$f.aaa" "$$out/raw" >/dev/null; \
	  "$$replay" pack-tail "$$out/raw" "$$out/twin" >/dev/null; cmp "$$f.aaa" "$$out/twin"; \
	  "$$replay" pack-role "$$out/raw" "$$stream" >/dev/null; \
	  "$$replay" unpack "$$stream" "$$out/check" >/dev/null; cmp "$$out/raw" "$$out/check"; \
	  if test "$(SYNTHESIS)" = 1; then $(MAKE) -s --no-print-directory synthesize-offer SOURCE_CLIP="$$c" SOURCE_KIND=feedback SOURCE_CAPTURE="$$f" RESTORED_CAPTURE="$$out/check" >>"$$out/synthesis.tsv"; fi; \
	  rm "$$out/raw" "$$out/twin" "$$out/check"; \
	  b=$$(wc -c <"$$stream"); file="$$f.json"; $(packet_loss) >"$$out/loss"; \
	  awk -v id="$$id" -v c="$$c" -v r="$$r" -v b="$$b" -v n="$$n" -v old="$$(wc -c <"$$f.aaa")" \
	    'NR==FNR{if(NF!=5||$$1!=n)exit 1;v=$$2;g=$$3;p=$$4;q=$$5;next} \
	    $$1==c&&$$2==r{if(++found!=1||$$4!=n||($$5-v)^2>1e-10||($$6-g)^2>1e-10||($$3-0.24*old/n)^2>1e-10)exit 1; \
	      print id,b,$$5,$$6,$$16,$$17,$$18,p,q}END{if(found!=1)exit 1}' "$$out/loss" "$$src/results.tsv" >>"$$out/offers"; \
	  next=$$(echo "$$r $$cap $$b" | "$<"); echo "$$id $$r $$b $$cap $$next" >>"$$out/path"; r=$$next; \
	done; \
	$(MAKE) -s --no-print-directory select-offer ANCHOR_ID=0 WIRE_LIMIT="$$cap" OFFER_FILE="$$out/offers" >"$$out/decision"; \
	read -r action id size <"$$out/decision"; if test "$$action" = SELECT; then ln "$$out/$$id.kan" "$$out/selected.kan"; fi; cat "$$out/decision"

.PHONY: test-pcm-tails
test-pcm-tails: tests/pcm_tail.ll $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/pcm_tail.o"
	@$(LINKER) $(BUILD_DIR)/pcm_tail.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/pcm_tail"
	@$(BUILD_DIR)/pcm_tail
	@echo 'PASS: 64 mono and stereo tails, both scales, last sample repetition, guards and fitting invariance'

.PHONY: test-basis-sums
test-basis-sums: tests/basis_sum.ll $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/basis_sum.o"
	@$(LINKER) $(BUILD_DIR)/basis_sum.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/basis_sum"
	@$(BUILD_DIR)/basis_sum
	@echo 'PASS: 16385 scalar and vector spline sums, partition of unity and edge indexing'

.PHONY: test-zero-sign
test-zero-sign: tests/zero_sign.ll $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/zero_sign.o"
	@$(LINKER) $(BUILD_DIR)/zero_sign.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/zero_sign"
	@$(BUILD_DIR)/zero_sign
	@echo 'PASS: 2048 signed zero patterns, identical joint coordinates, inverse and sender states'

.PHONY: test-joint-reduction
test-joint-reduction: tests/joint_reduce.ll $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/joint_reduce.o"
	@$(LINKER) $(BUILD_DIR)/joint_reduce.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/joint_reduce"
	@$(BUILD_DIR)/joint_reduce
	@echo 'PASS: all 1024 coordinate masks in the actual horizontal joint distortion'

.PHONY: test-unaligned-prefix
test-unaligned-prefix: tests/unaligned.ll src/llvm/inspect.ll
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/align.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed -n '/^declare /p;/^@rb =/p;/^@short_/p;/^define private i1 @read_model_prefix(/,/^}/p' src/llvm/inspect.ll >"$$t/read.ll"; \
	test "$$(grep -c 'load i32, .*align 1$$' "$$t/read.ll")" = 2; \
	cat "$$t/read.ll" "$<" | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/check.o"; \
	$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check"; \
	for n in 31 32 33 16415 16416; do \
	  head -c "$$n" "$(GALLERY)/sample-10s_100.aaa" >"$$t/prefix"; "$$t/check" "$$t/prefix" "$$n" >"$$t/log"; \
	  if test $$n = 16416; then test ! -s "$$t/log"; \
	  elif test $$n = 31; then test "$$(grep -Fxc 'Incomplete stream header (31 of 32 bytes)' "$$t/log")" = 64; \
	  else test "$$(grep -Fxc "Incomplete AA12 model ($$((n-32)) of 16384 bytes)" "$$t/log")" = 64; fi; \
	done; echo 'PASS: 320 AA12 prefix offsets, guards, complete and short read classification'

.PHONY: test-phase-lanes
test-phase-lanes: tests/phase_lanes.ll $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/phase_lanes.o"
	@$(LINKER) $(BUILD_DIR)/phase_lanes.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/phase_lanes"
	@$(BUILD_DIR)/phase_lanes
	@echo 'PASS: four independent KAN phases, mono and stereo scatter, 32 reverse training impulses'

.PHONY: test-skip-gradient
test-skip-gradient: tests/skip_derivative.ll src/mlir/neural_av_ae.mlir $(BUILD_DIR)/mlir_nash_adapt.o
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/derivative.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed -e '/^module {/a\  func.func private @observe_pcm(f32, f32)' \
	    -e '/%err = arith.subf %target, %pred : f32/i\              func.call @observe_pcm(%pred, %target) : (f32, f32) -> ()' src/mlir/neural_av_ae.mlir >"$$t/fit.mlir"; \
	test "$$(grep -c 'func.call @observe_pcm' "$$t/fit.mlir")" = 1; \
	$(MLIR_OPT) "$$t/fit.mlir" $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/fit.o"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" "$$t/fit.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$$t/test"; "$$t/test"; \
	echo 'PASS: 1440 central differences across all 120 PCM synthesis skip knots'

.PHONY: test-masked-planes
test-masked-planes: tests/masked_planes.ll $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/masked_planes.o"
	@$(LINKER) $(BUILD_DIR)/masked_planes.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/masked_planes"
	@$(BUILD_DIR)/masked_planes
	@echo 'PASS: 96 plane lengths against an unreadable page and independent byte sums'

$(BUILD_DIR)/mean_widths.o: src/mlir/neural_av_ae.mlir
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	{ echo 'module {'; for k in 8 16 32 64; do \
	  sed -n '/^  func.func private @rgb_mean(/,/^  }/p' "$<" | \
	    sed "s/private @rgb_mean/@mean$$k/;s/constant 32 : index/constant $$k : index/;s/vector<32x/vector<$${k}x/g"; \
	done; echo '}'; } | $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@"

.PHONY: test-mean-widths
test-mean-widths: tests/rgb_widths.ll $(BUILD_DIR)/mean_widths.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/rgb_widths.o"
	@$(LINKER) $(BUILD_DIR)/rgb_widths.o $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/rgb_widths"
	@set -eu; for clip in $(CLIPS); do \
	  n=2073600; p=900; case $$clip in sample-10s-2160p) n=8294400;; sample-10s) p=909;; esac; \
	  echo "$$clip"; "$(BUILD_DIR)/rgb_widths" "$(MEDIA)/$$clip.gbr" $$n $$p; \
	done; echo 'PASS: scalar and four vector widths agree bitwise on every native plane'

.PHONY: test-scalable-mean
test-scalable-mean: src/mlir/neural_av_ae.mlir
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/vscale.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	{ echo 'module {'; sed -n '/^  func.func private @rgb_mean(/,/^  }/p' "$<" | \
	  sed -e 's/private @rgb_mean/@scalable_mean/' -e 's/vector<32x/vector<[8]x/g' \
	    -e '/%block = arith.constant 32 : index/c\    %width = arith.constant 8 : index\n    %scale_v = vector.vscale\n    %block = arith.muli %width, %scale_v : index' ; echo '}'; } >"$$t/mean.mlir"; \
	$(MLIR_OPT) "$$t/mean.mlir" $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir >"$$t/mean.ll"; \
	grep -q 'llvm.vscale' "$$t/mean.ll"; grep -q 'llvm.masked.load.nxv8i8' "$$t/mean.ll"; \
	grep -q 'llvm.vector.reduce.add.nxv8i64' "$$t/mean.ll"; \
	for spec in aarch64:+sve riscv64:+v; do \
	  triple="$${spec%:*}-unknown-linux-gnu"; ext=$${spec#*:}; \
	  $(OPT) -mtriple="$$triple" -mattr="$$ext" -passes='default<O3>' "$$t/mean.ll" | \
	    $(LLC) -mtriple="$$triple" -mattr="$$ext" -O3 -filetype=asm -o "$$t/$$ext.s"; \
	  if grep -Eq '(^|[[:space:]])(call|bl)[[:space:]]' "$$t/$$ext.s"; then exit 1; fi; \
	done; \
	grep -q 'ld1b' "$$t/+sve.s"; grep -Eq 'while(lo|lt)|cmpgt[[:space:]]+p' "$$t/+sve.s"; grep -q 'uaddv' "$$t/+sve.s"; \
	grep -q 'vset' "$$t/+v.s"; grep -Eq 'vle8.*v0.t' "$$t/+v.s"; grep -q 'vredsum' "$$t/+v.s"; \
	echo 'PASS: scalable RGB mean with predicated loads and integer reductions on SVE and RVV'

.PHONY: test-spline-jacobian
test-spline-jacobian: tests/spline_jacobian.ll src/mlir/neural_av_ae.mlir
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/jac.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	{ echo 'module { func.func @projection(%w: memref<4096xf32>, %in11: memref<11xf32>, %dir: memref<6xf32>, %coord: index, %out: memref<2xf32>) {'; \
	  for i in 0 1 2 3 4 6 24; do echo "%c$$i = arith.constant $$i : index"; done; \
	  echo '%f0 = arith.constant 0.0 : f32'; echo '%f1 = arith.constant 1.0 : f32'; \
	  echo '%sum6 = arith.constant dense<0.0> : vector<6xf32>'; echo '%basis = memref.alloca() : memref<24xf32>'; \
	  echo '%delta = vector.load %dir[%c0] : memref<6xf32>, vector<6xf32>'; \
	  sed -n '/%kanBase =/p; /%fourK =/,/^              }$$/p; /%sumK =/,/^              }$$/p; /%thirds = arith.constant 0.75/,/%zero6 =/p; /%x = memref.load %in11\[%c\]/,/%splineGrad =/p' "$(word 2,$^)" | sed '/%x = memref.load %in11/,$${s/%c]/%coord]/g;s/%c, /%coord, /g;}'; \
	  echo '%prod = arith.mulf %sumK, %delta : vector<6xf32>'; \
	  echo '%value = vector.reduction <add>, %prod : vector<6xf32> into f32'; \
	  echo 'memref.store %value, %out[%c0] : memref<2xf32>'; echo 'memref.store %splineGrad, %out[%c1] : memref<2xf32>'; echo 'return } }'; \
	} >"$$t/test.mlir"; \
	$(MLIR_OPT) "$$t/test.mlir" $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/edge.o"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" "$$t/edge.o" $(LINK_FLAGS) -o "$$t/check"; "$$t/check"; \
	echo 'PASS: 36 RGB spline edges, six open intervals and five one sided knot derivatives each'

$(BUILD_DIR)/edge_header: tests/edge_header.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-parameter-map
test-parameter-map: $(BUILD_DIR)/edge_header
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/layout.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	head -c 16416 "$(GALLERY)/sample-10s_100.aaa" >"$$t/header"; \
	"$<" inspect <"$$t/header" >"$$t/map"; \
	awk 'NR==1{if($$2!=12||$$4!=4096)exit 1} $$1=="region"{if($$2!=end||$$3<=$$2)exit 1;end=$$3} \
	  $$1=="edge"{if($$2!=edges++)exit 1; for(k=0;k<$$4;k++){i=$$3+k*$$5;if(i<3400||i>=3960||(i>=3444&&i<3456)||seen[i]++)exit 1;n++}} \
	  END{if(end!=4096||edges!=118||n!=548)exit 1}' "$$t/map"; \
	for at in 0 4 13852; do cp "$$t/header" "$$t/test"; dd if=/dev/zero of="$$t/test" bs=1 seek=$$at count=4 conv=notrunc 2>/dev/null; \
	  if "$<" inspect <"$$t/test"; then exit 1; fi; done; \
	if head -c 16415 "$$t/header" | "$<" inspect; then exit 1; fi; \
	echo 'PASS: AA12 inventory, contiguous model, 548 disjoint coefficients, wrong magic, version, marker and truncation'

.PHONY: test-active-edges
test-active-edges: $(BUILD_DIR)/edge_header
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/active.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	check() { "$<" pack <"$$t/source" >"$$t/sparse"; "$<" unpack <"$$t/sparse" | cmp - "$$t/source"; \
	  count=$$("$<" inspect <"$$t/source" | awk '$$1=="edge"&&!$$6{s+=4*$$4}END{print s+0}'); \
	  test "$$(wc -c <"$$t/sparse")" -eq "$$(($$(wc -c <"$$t/source")+19-count))"; }; \
	cp "$(GALLERY)/sample-10s_100.aaa" "$$t/source"; check; \
	for at in 0 18; do cp "$$t/sparse" "$$t/bad"; printf '\377' | dd of="$$t/bad" bs=1 seek=$$at conv=notrunc 2>/dev/null; \
	  if "$<" unpack <"$$t/bad" >/dev/null; then exit 1; fi; done; \
	for n in 18 14242 14244; do if head -c $$n "$$t/sparse" | "$<" unpack >/dev/null; then exit 1; fi; done; \
	for region in 13632:176 13856:2016; do dd if=/dev/zero of="$$t/source" bs=1 seek=$${region%:*} count=$${region#*:} conv=notrunc 2>/dev/null; done; check; \
	printf '\0\0\0\200' | dd of="$$t/source" bs=1 seek=15868 conv=notrunc 2>/dev/null; check; \
	dd if=/dev/zero of="$$t/sparse" bs=1 seek=14243 count=20 conv=notrunc 2>/dev/null; \
	if "$<" unpack <"$$t/sparse" >/dev/null; then exit 1; fi; \
	echo 'PASS: exact active edge sizes, full stream parity, empty bank, signed zero, truncated and noncanonical maps'

.PHONY: test-short-modalities
test-short-modalities: $(BUILD_DIR)/aaa test-rgb-eof
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/short.XXXXXX"); pid=; \
	trap 'if test -n "$$pid"; then kill "$$pid" 2>/dev/null || :; fi; rm -rf "$$t"' EXIT; \
	dd if=/dev/zero of="$$t/input" bs=12288 count=3 2>/dev/null; mkfifo "$$t/audio"; \
	for cmd in encode encode-cbr; do for ch in 1 2; do \
	  for ((tail=0;tail<2*ch;tail++)); do \
	    head -c "$$((5898*ch+tail))" "$$t/input" >"$$t/samples"; cat "$$t/samples" >"$$t/audio" & pid=$$!; \
	    rc=0; "$<" "$$cmd" "$$t/input" "$$t/test.aaa" 64 64 30 8 1 "$$t/audio" 44100 "$$ch" >"$$t/out" 2>&1 || rc=$$?; \
	    wait "$$pid"; pid=; \
	    if test "$$tail" = 0; then test "$$rc" = 0; \
	      "$<" packets "$$t/test.aaa" | grep -q 'PCM frames 2949,'; \
	      "$<" decode "$$t/test.aaa" "$$t/rgb" 1 "$$t/result" >"$$t/log"; test "$$(wc -c <"$$t/result")" -eq "$$((5898*ch))"; \
	    else test "$$rc" = 1; if grep -q 'AAA12 encode:' "$$t/out"; then exit 1; fi; fi; \
	  done; \
	done; done; echo 'PASS: short RGB, all mono and stereo PCM byte residues, both file modes and nine valid final samples'

.PHONY: test-track-duration
test-track-duration: $(BUILD_DIR)/aaa
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/duration.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	dd if=/dev/zero of="$$t/input" bs=12288 count=3 2>/dev/null; \
	for cmd in encode encode-cbr; do for ch in 1 2; do \
	  for frames in 0 9 2940 2941 4409 4410 4411 12288 12289; do \
	    head -c "$$((frames*2*ch))" /dev/zero >"$$t/in.pcm"; \
	    rc=0; "$<" "$$cmd" "$$t/input" "$$t/test.aaa" 64 64 30 8 1 "$$t/in.pcm" 44100 "$$ch" >"$$t/out" 2>&1 || rc=$$?; \
	    if test "$$frames" -le 2940 || test "$$frames" -gt 12288; then test "$$rc" = 1; \
	      if grep -q 'AAA12 encode:' "$$t/out"; then exit 1; fi; \
	    else test "$$rc" = 0; "$<" packets "$$t/test.aaa" | grep -q "PCM frames $$frames,"; \
	      "$<" decode "$$t/test.aaa" "$$t/rgb" 1 "$$t/result" >"$$t/log"; \
	      test "$$(wc -c <"$$t/result")" -eq "$$((frames*2*ch))"; fi; \
	  done; \
	done; done; echo 'PASS: 36 aligned track boundaries, exact partial final PCM and packet capacity'

.PHONY: test-model-writes
test-model-writes: $(BUILD_DIR)/aaa
	@$(file_fault); \
	short='s/%written = call i64 @fwrite(ptr %model, i64 4, i64 4096, ptr %fp)/%written = call i64 @fwrite(ptr %model, i64 4, i64 4095, ptr %fp)/'; \
	fault "$$short"; test "$$(wc -c <"$$t/out")" -eq 16412; \
	rc=0; "$$t/inject" train "$$t/input" 64 64 1 "$$t/weights" >"$$t/train" || rc=$$?; \
	test "$$rc" = 1; test "$$(wc -c <"$$t/weights")" -eq 16380; \
	fault '/^define private i1 @write_complete_model(/,/^}/s/%err = call i32 @ferror(ptr %fp)/%err = add i32 0, 1/'; \
	test "$$(wc -c <"$$t/out")" -eq 16416; \
	sed -e 's/%complete = call i1 @write_complete_model/%complete = call i1 @short_rewrite/' src/llvm/codec.ll >"$$t/io.ll"; \
	sed -n '/^define private i1 @write_complete_model(/,/^}/p' src/llvm/codec.ll | sed -e 's/@write_complete_model/@short_rewrite/' -e "$$short" >>"$$t/io.ll"; \
	$(OPT) $(OPT_FLAGS) "$$t/io.ll" | $(LLC) $(LLC_FLAGS) -o "$$t/io.o"; \
	$(LINKER) "$$t/io.o" $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS) $(LINK_FLAGS) -o "$$t/inject"; \
	rc=0; "$$t/inject" encode-cbr "$$t/input" "$$t/out" 64 64 30 8 1 >"$$t/log" || rc=$$?; \
	test "$$rc" = 1; test "$$(wc -c <"$$t/out")" -gt 16416; if grep -q 'AAA12 encode:' "$$t/log"; then exit 1; fi; \
	"$<" train "$$t/input" 64 64 1 "$$t/weights" >"$$t/train"; test "$$(wc -c <"$$t/weights")" -eq 16384; \
	echo 'PASS: short initial model, short rewrite, sticky write failure, short and complete training checkpoints'

.PHONY: pack-smallest
pack-smallest: $(BUILD_DIR)/prior_replay
	@set -euo pipefail; src="$(AA12_INPUT)"; dst="$(PACK_OUTPUT)"; \
	test -s "$$src"; test -n "$$dst"; test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for mode in role escape; do \
	  "$<" pack-$$mode "$$src" "$$t/$$mode" >/dev/null; \
	  "$<" unpack "$$t/$$mode" "$$t/check" >/dev/null; cmp "$$src" "$$t/check"; rm "$$t/check"; \
	done; \
	a=$$(wc -c <"$$t/role"); b=$$(wc -c <"$$t/escape"); mode=role; \
	if test "$$b" -lt "$$a"; then mode=escape; fi; \
	ln "$$t/$$mode" "$$dst"; printf '%s\t%d\t%d\n' "$$mode" "$$a" "$$b"

# Reserve the measured model cost once for the whole joint stream.
.PHONY: budget-edges
budget-edges: $(BUILD_DIR)/edge_header
	@set -euo pipefail; src="$(EDGE_INPUT)"; dst="$(EDGE_OUTPUT)"; cap="$(CAP_BYTES)"; \
	test -f "$$src"; test -n "$$dst"; test ! -e "$$dst"; [[ "$$cap" =~ ^[1-9][0-9]{0,14}$$ ]]; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$$src" "$$t/dense"; "$<" pack <"$$t/dense" >"$$t/sparse"; \
	"$<" unpack <"$$t/sparse" | cmp - "$$t/dense"; \
	omit=$$("$<" inspect <"$$t/dense" | awk '$$1=="edge"&&!$$6{n+=4*$$4}END{print n+0}'); \
	bytes=$$(wc -c <"$$t/dense"); payload=$$((bytes-16416)); model=$$((16384+19-omit)); \
	test "$$(wc -c <"$$t/sparse")" -eq "$$((32+model+payload))"; \
	mode=sparse; if test "$$model" -ge 16384; then mode=dense; model=16384; fi; \
	room=$$((cap-32-model)); slack=$$((room-payload)); \
	printf '%s\t%d\t%d\t%d\t%d\t%d\n' "$$mode" "$$cap" "$$model" "$$room" "$$payload" "$$slack"; \
	test "$$slack" -ge 0; ln "$$t/$$mode" "$$dst"

.PHONY: test-edge-budget
test-edge-budget: $(BUILD_DIR)/edge_header
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/reserve.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)/sample-10s_100.aaa" "$$t/src"; \
	run() { $(MAKE) --no-print-directory -s budget-edges EDGE_INPUT="$$t/src" EDGE_OUTPUT="$$t/out" CAP_BYTES="$$1"; }; \
	n=$$("$<" pack <"$$t/src" | wc -c | tr -d ' '); \
	if run "$$((n-1))" >"$$t/log" 2>&1; then exit 1; fi; test ! -e "$$t/out"; \
	run "$$n" | awk '$$1=="sparse"&&$$2==32+$$3+$$4&&$$4==$$5&&$$6==0{ok=1}END{exit !ok}'; \
	if run "$$n" >/dev/null 2>&1; then exit 1; fi; "$<" unpack <"$$t/out" | cmp - "$$t/src"; rm "$$t/out"; \
	for region in 13632:176 13856:2016; do head -c "$${region#*:}" /dev/zero | tr '\000' '\001' | dd of="$$t/src" bs=1 seek=$${region%:*} conv=notrunc 2>/dev/null; done; \
	run "$$(($$(wc -c <"$$t/src")+5))" | awk '$$1=="dense"&&$$3==16384&&$$6==5{ok=1}END{exit !ok}'; \
	cmp "$$t/src" "$$t/out"; echo 'PASS: variable model reservation, exact cap, one byte short, exclusive output and dense fallback'

# Observe the real optimizer calls without changing the production executable.
$(BUILD_DIR)/trace_codec.o: src/llvm/codec.ll $(BUILD_DIR)/native.flags Makefile
	@set -euo pipefail; \
	awk 'BEGIN{print "source_filename = \"trace_adam.codec.ll\"";print "declare void @trace_step(ptr,ptr,ptr,ptr,float,i64,i32)"} \
	  /call void @aaa10_adam_step\(/{sub(/@aaa10_adam_step/,"@trace_step"); sub(/\)$$/,", i32 " ++i ")")} \
	  {print}END{if(i!=9)exit 1}' "$<" | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/trace_adam: tests/trace_adam.ll $(BUILD_DIR)/trace_codec.o $(LLVM_OBJS) $(MLIR_OBJS) Makefile
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$(BUILD_DIR)/trace_codec.o" "$@.o" $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS) $(LINK_FLAGS) -o "$@"

TRACE_DIR ?= $(BUILD_DIR)/adam-observed
TRACE_PROGRAM ?= $(BUILD_DIR)/trace_adam
TRACE_EXTRA ?=
.PHONY: observe-training verify-training-rates
observe-training: $(TRACE_PROGRAM)
	@set -euo pipefail; unset AAA_TRAIN_AT AAA_TRAIN_IMPORT AAA_TRAIN_EXPORT; \
	d="$(TRACE_DIR)"; mkdir "$$d"; for c in $(CLIPS); do \
	  n=300; w=1920; h=1080; p="$(MEDIA)/$$c"; case "$$c" in \
	    video) set -- "$$p.pcm" 48000 2;; sample-10s) n=303; set -- "$$p.pcm" 44100 2;; \
	    sample-10s-2160p) w=3840; h=2160; set -- "$$p.pcm" 44100 1;; \
	    Big_Buck_Bunny_1080_10s_5MB) set --;; *) exit 1;; esac; \
	  report=/dev/null; if test -n "$(TRACE_EXTRA)"; then report="$$d/$$c.$(TRACE_EXTRA)"; fi; \
	  "$<" train "$$p.gbr" $$w $$h $$n "$$d/$$c.bin" "$$@" >"$$d/$$c.log" 2>"$$d/$$c.tsv" 3>"$$report"; \
	  test "$$(wc -c <"$$d/$$c.bin")" = 16384; done
	@$(MAKE) --no-print-directory verify-training-rates

verify-training-rates:
	@set -eu; for c in $(CLIPS); do \
	  awk -v c="$$c" 'BEGIN{n=c=="sample-10s"?303:300;audio=c!="Big_Buck_Bunny_1080_10s_5MB"; \
	    for(s=1;s<=n;s++){if(audio)add(1,6);add(2,s<=int(n/2)?7:s<=int(4*n/5)?3:1); \
	      if(s%5==0){add(3,5);for(i=4;i<=6;i++)add(i,4)}if(s%5==0)for(i=7;i<=9;i++)add(i,4)}} \
	    function add(site,r){step[++j]=s;id[j]=site;lr[j]=r/1000} \
	    NF!=6||$$1!=step[NR]||$$2!=id[NR]||$$3!=sprintf("%.9f",lr[NR]){print "unexpected update",NR,$$0;bad=1;exit 1} \
	    END{if(bad||NR!=j)exit 1;print c,NR,"updates verified"}' "$(TRACE_DIR)/$$c.tsv"; done

.PHONY: test-training-rates
test-training-rates:
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/rates.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	src="$(TRACE_DIR)/sample-10s.tsv"; \
	run() { $(MAKE) -s --no-print-directory verify-training-rates TRACE_DIR="$$t" CLIPS=sample-10s; }; \
	cp "$$src" "$$t/sample-10s.tsv"; run; \
	for fault in '1d' '2s/0.007/0.003/' '12s/0.004/0.005/' '$$d'; do \
	  sed "$$fault" "$$src" >"$$t/sample-10s.tsv"; if run >"$$t/log" 2>&1; then exit 1; fi; done; \
	echo 'PASS: dropped PCM, wrong visual and entropy rates and missing terminal update rejected'

LLVM_REPORT ?= $(BUILD_DIR)/llvm.tsv
.PHONY: llvm-versions test-llvm-versions
llvm-versions:
	@set -euo pipefail; mkdir -p "$(dir $(LLVM_REPORT))"; \
	t=$$(mktemp "$(LLVM_REPORT).XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	printf 'role\texecutable\tversion\tsha256\n' >"$$t"; \
	for entry in "mlir-opt=$(MLIR_OPT)" "mlir-translate=$(MLIR_TRANSLATE)" "opt=$(OPT)" "llc=$(LLC)"; do \
	  role=$${entry%%=*}; exe=$$(command -v "$${entry#*=}"); \
	  info=$$("$$exe" --version); v=$$(awk '/LLVM version /{for(i=1;i<=NF;i++)if($$i=="version"){print $$(i+1);exit}}' <<<"$$info"); \
	  test -n "$$v" || { echo "No LLVM version from $$exe" >&2; exit 1; }; \
	  printf '%s\t%s\t%s\t%s\n' "$$role" "$$exe" "$$v" "$$(shasum -a 256 <"$$exe" | cut -d' ' -f1)" >>"$$t"; \
	done; mv "$$t" "$(LLVM_REPORT)"

test-llvm-versions:
	@set -eu; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/versions.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s --no-print-directory llvm-versions LLVM_REPORT="$$t/record" "$$@"; }; \
	run; cp "$$t/record" "$$t/copy"; run; cmp "$$t/record" "$$t/copy"; \
	if run LLC=false >/dev/null 2>&1; then exit 1; fi; cmp "$$t/record" "$$t/copy"; \
	awk 'NR>1 && length($$NF)!=64{exit 1}END{if(NR!=5)exit 1}' "$$t/record"; \
	echo 'PASS: four tools, stable version and hash records, no partial publication'

.PHONY: check-llvm check-llvm-record test-consistent-llvm
check-llvm: llvm-versions
	@$(MAKE) -s --no-print-directory check-llvm-record

check-llvm-record:
	@set -euo pipefail; \
	awk -F '\t' 'BEGIN{split("mlir-opt mlir-translate opt llc",role," ")} \
	  NR==1{if($$0!="role\texecutable\tversion\tsha256")exit 1;next} \
	  NF!=4 || $$1!=role[NR-1] || $$3 !~ /^[0-9]+[.][0-9]+/ || length($$4)!=64{exit 1} \
	  NR==2{ver=$$3}$$3!=ver{print "Mixed LLVM versions",ver,$$3 >"/dev/stderr";exit 1} \
	  END{if(NR!=5)exit 1}' "$(LLVM_REPORT)"; \
	dir=; while IFS=$$'\t' read -r role path ver digest; do \
	  if test "$$role" = role; then continue; fi; \
	  resolved=$$(realpath "$$path"); test -x "$$resolved"; current=$$(dirname "$$resolved"); \
	  if test -n "$$dir" && test "$$current" != "$$dir"; then echo "Mixed LLVM paths $$dir $$current" >&2; exit 1; fi; \
	  dir=$$current; test "$$(shasum -a 256 <"$$resolved" | cut -d' ' -f1)" = "$$digest"; \
	done <"$(LLVM_REPORT)"

test-consistent-llvm: check-llvm
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/consistency.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(LLC)" "$$t/llc"; for kind in path release digest missing; do \
	  awk -v k="$$kind" -v p="$$t/llc" 'BEGIN{FS=OFS="\t"} NR==5{if(k=="missing")next;if(k=="path")$$2=p;if(k=="release")$$3="0.0";if(k=="digest")$$4=sprintf("%064d",0)}{print}' "$(LLVM_REPORT)" >"$$t/bad"; \
	  if $(MAKE) -s check-llvm-record LLVM_REPORT="$$t/bad" >"$$t/log" 2>&1; then exit 1; fi; done; \
	echo 'PASS: mixed path, release, replaced binary digest and incomplete inventory rejected'

.PHONY: probe-mlir-passes test-mlir-passes
probe-mlir-passes:
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/passes.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	"$(MLIR_OPT)" src/mlir/neural_av_ae.mlir $(MLIR_PASSES) >"$$t/lowered"; \
	"$(MLIR_TRANSLATE)" --mlir-to-llvmir "$$t/lowered" >"$$t/kernel.ll"; \
	grep -E '^define .*@aaa_joint_kan[(]' "$$t/kernel.ll" >/dev/null; \
	"$(OPT)" -passes=verify -disable-output "$$t/kernel.ll"; echo 'Verified native MLIR passes and joint KAN translation'

test-mlir-passes: probe-mlir-passes
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/badpass.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for bad in "--aaa-absent-pass" "--convert-scf-to-cf"; do \
	  if $(MAKE) -s probe-mlir-passes MLIR_PASSES="$$bad" >"$$t/log" 2>&1; then exit 1; fi; \
	  grep -Eiq 'unknown|unregistered|translation|error' "$$t/log"; done; \
	echo 'PASS: unknown pass and incomplete conversion both rejected'

# Exercise real lowering, optimization, host link and learned probability
# updates in a clean directory, without depending on previously built objects.
.PHONY: native-doctor test-native-doctor
native-doctor:
	@set -eu; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/doctor.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	stage() { local label="$$1"; shift; echo "Checking $$label"; \
	  if ! $(MAKE) -s --no-print-directory BUILD_DIR="$$t" LLVM_REPORT="$$t/tools" "$$@"; then \
	    echo "Failed at $$label for $(TARGET_TRIPLE) with CPU $(ARCH_CPU)" >&2; exit 1; fi; }; \
	stage installation check-llvm; cat "$$t/tools"; stage lowering probe-mlir-passes; \
	stage execution test-prior-learning; echo "Native KAN probe passed for $(TARGET_TRIPLE) with CPU $(ARCH_CPU)"

test-native-doctor: native-doctor
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/diagnose.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for pair in installation:LLC=false lowering:MLIR_PASSES=--missing-pass execution:LINKER=false; do \
	  if $(MAKE) -s native-doctor "$${pair#*:}" >"$$t/log" 2>&1; then exit 1; fi; \
	  grep -F "Failed at $${pair%:*} for" "$$t/log"; done; \
	echo 'PASS: isolated installation, lowering and host execution diagnostics'

# Separate cross target objects without requiring a cross linker.
VARIANT_ROOT ?= $(BUILD_DIR)/targets
.PHONY: variant-objects variant-build test-variant-objects
variant-objects variant-build:
	@set -eu; triple="$(TARGET_TRIPLE)"; cpu="$(ARCH_CPU)"; \
	for key in "$$triple" "$$cpu"; do case "$$key" in ''|.*|*[!A-Za-z0-9._+-]*) echo 'Invalid target path' >&2; exit 1;; esac; done; \
	d="$(VARIANT_ROOT)/$$triple/$$cpu"; \
	if test "$@" = variant-build; then $(MAKE) --no-print-directory BUILD_DIR="$$d" build; \
	else $(MAKE) --no-print-directory BUILD_DIR="$$d" variant-cpu-only; fi

.PHONY: variant-cpu-only
variant-cpu-only: $(MLIR_OBJS) $(LLVM_OBJS)

test-variant-objects:
	@set -eu; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/variants.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s --no-print-directory VARIANT_ROOT="$$t" "$$@"; }; \
	run variant-build; host="$$t/$(TARGET_TRIPLE)/$(ARCH_CPU)"; ln "$$host/aaa" "$$t/expected"; \
	run variant-objects TARGET_TRIPLE=aarch64-unknown-linux-gnu ARCH_CPU=generic; \
	run variant-objects TARGET_TRIPLE=riscv64-unknown-linux-gnu ARCH_CPU=generic-rv64; \
	for d in "$$t/aarch64-unknown-linux-gnu/generic" "$$t/riscv64-unknown-linux-gnu/generic-rv64"; do \
	  for file in "$$host"/*.o; do test -s "$$d/$$(basename "$$file")"; done; done; \
	run variant-build; test "$$host/aaa" -ef "$$t/expected"; \
	if run variant-build ARCH_CPU=../bad >"$$t/log" 2>&1; then exit 1; fi; \
	echo 'PASS: independent host, AArch64 and RISC V objects, stable host binary and safe paths'

$(BUILD_DIR)/capture_joint: tests/capture_joint.ll src/llvm/codec.ll $(LLVM_OBJS) $(MLIR_OBJS) Makefile
	@set -euo pipefail; \
	sed -e '1i\declare void @snapshot_joint(ptr,ptr,ptr,ptr,ptr)\ndeclare void @emit_joint(i64,i64)' \
	  -e '/call void @aaa_joint_encode(ptr %gv,/a\  call void @snapshot_joint(ptr %gv,ptr %ga,ptr %w,ptr %joint_q,ptr %origin)' \
	  -e '/^  %has_samples = icmp ugt i64 %af_cur, 0/a\  call void @emit_joint(i64 %fidx,i64 %af_cur)' src/llvm/codec.ll >"$@.ll"; \
	$(OPT) $(OPT_FLAGS) "$@.ll" | $(LLC) $(LLC_FLAGS) -o "$@.codec.o"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.codec.o" "$@.o" $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS) $(LINK_FLAGS) -o "$@"

JOINT_RECORDS ?= $(BUILD_DIR)/joint-records
.PHONY: capture-joint
capture-joint: $(BUILD_DIR)/capture_joint check-checkpoint
	@set -eu; d="$(JOINT_RECORDS)"; mkdir "$$d"; \
	for r in $(COST_RATES); do for c in $(CLIPS); do \
	  f=$${c}_$$r; n=300; w=1920; h=1080; p="$(MEDIA)/$$c"; case "$$c" in \
	    video) set -- "$$p.pcm" 48000 2;; sample-10s) n=303; set -- "$$p.pcm" 44100 2;; \
	    sample-10s-2160p) w=3840; h=2160; set -- "$$p.pcm" 44100 1;; \
	    Big_Buck_Bunny_1080_10s_5MB) set --; n=0;; *) exit 1;; esac; \
	  "$<" encode-cbr "$$p.gbr" "$$d/$$f.aaa" $$w $$h 30 $$r 3 "$$@" >"$$d/$$f.log" 2>"$$d/$$f.bin"; \
	  test "$$(wc -c <"$$d/$$f.bin")" = "$$((1548*n))"; \
	  expected=$$(awk -v f="$$f.aaa" '$$2==f{print $$1}' "$(GALLERY)/outputs.sha256"); \
	  test "$$(shasum -a 256 <"$$d/$$f.aaa" | cut -d' ' -f1)" = "$$expected"; echo "$$f $$n $$expected"; \
	done; done

$(BUILD_DIR)/joint_replay: tests/joint_replay.ll tests/continuous.mlir src/mlir/neural_av_ae.mlir $(BUILD_DIR)/mlir_nash_adapt.o
	@set -euo pipefail; \
	{ sed '$$d' src/mlir/neural_av_ae.mlir; cat tests/continuous.mlir; echo '}'; } | \
	  $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	  $(OPT) -mtriple=$(TARGET_TRIPLE) $(SYNTH_OPT) | $(LLC) $(LLC_FLAGS) -o "$@.kernel.o"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" "$@.kernel.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: inverse-audit test-inverse-audit
inverse-audit: $(BUILD_DIR)/joint_replay
	@set -euo pipefail; d="$(JOINT_RECORDS)"; \
	for r in $(COST_RATES); do for c in $(CLIPS); do \
	  f="$$d/$${c}_$$r"; n=300; case "$$c" in sample-10s) n=303;; Big_Buck_Bunny_1080_10s_5MB) test ! -s "$$f.bin"; continue;; esac; \
	  test "$$(wc -c <"$$f.bin")" -eq "$$((n*1548))"; \
	  "$<" <"$$f.bin" >"$$f.tmp"; \
	  awk -v n=$$n -v c=$$c -v r=$$r 'NF!=12{exit 1}{e=$$3-$$5;if(e<0)e=-e;if(e>max)max=e;s+=e*e} \
	    END{if(NR!=10*n)exit 1;printf "%s\t%d\t%d\t%.10g\t%.10g\n",c,r,NR,max,sqrt(s/NR)}' "$$f.tmp"; \
	  mv "$$f.tmp" "$$f.tsv"; done; done

test-inverse-audit: $(BUILD_DIR)/joint_replay
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/inv.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	src="$(JOINT_RECORDS)/video_100.bin"; "$<" <"$$src" >/dev/null; \
	for n in 0 1547 1549; do head -c $$n "$$src" >"$$t/probe"; if "$<" <"$$t/probe" >/dev/null; then exit 1; fi; done; \
	for n in 0 48 68; do cp "$$src" "$$t/probe"; printf '\377\177' | dd of="$$t/probe" bs=1 seek=$$n conv=notrunc 2>/dev/null; \
	  if "$<" <"$$t/probe" >/dev/null; then exit 1; fi; done; echo 'PASS: partial record, index, mixed vector and inverse mismatch guards'

.PHONY: rounding-audit
rounding-audit: inverse-audit
	@set -eu; for r in $(COST_RATES); do for c in $(CLIPS); do \
	  if test "$$c" = Big_Buck_Bunny_1080_10s_5MB; then continue; fi; \
	  awk -v c="$$c" -v r=$$r ' \
	    {if($$1!=int((NR-1)/10)||$$2!=(NR-1)%10)exit 1; x=$$8-$$7;y=$$6-$$7; \
	     a+=x*x;b+=y*y;raw+=x*x;final+=y*y} \
	    $$2==9{if(b>a+1e-8*(1+a))exit 1; if(b+1e-12<a)better++;a=b=0} \
	    END{if(!NR||NR%10)exit 1;printf "rounding\t%s\t%d\t%d\t%.10g\t%.10g\t%d\n",c,r,NR,sqrt(raw/NR),sqrt(final/NR),better}' "$(JOINT_RECORDS)/$${c}_$$r.tsv"; \
	done; done

.PHONY: prediction-audit test-prediction-audit
prediction-audit: $(BUILD_DIR)/joint_replay
	@set -euo pipefail; for r in $(COST_RATES); do for c in $(CLIPS); do \
	  case "$$c" in Big_Buck_Bunny_1080_10s_5MB) continue;; sample-10s) n=303;; *) n=300;; esac; \
	  f=$${c}_$$r; p="$(JOINT_RECORDS)/$$f"; \
	  expected=$$(awk -v f="$$f.aaa" '$$2==f{print $$1}' "$(GALLERY)/outputs.sha256"); \
	  test "$$(shasum -a 256 <"$$p.aaa" | cut -d' ' -f1)" = "$$expected"; \
	  keys=$$(awk -v c=$$c -v r=$$r -v n=$$n '$$1==c&&$$2==r{if($$3!=i++||$$5!~/^[01]$$/)exit 1;printf "%s",$$5}END{if(i!=n)exit 1}' "$(GALLERY)/packet-trace.tsv"); \
	  AAA_TRACE_KEYS="$$keys" "$<" <"$$p.bin" >"$$p.temporal"; \
	  awk -v c=$$c -v r=$$r -v n=$$n '$$9==0{e=$$10-$$7;t=$$6-$$7;a+=e*e;b+=t*t;i++} \
	    END{if(!i||NR!=10*n)exit 1;printf "%s\t%d\t%d\t%.10g\t%.10g\n",c,r,i,sqrt(a/i),sqrt(b/i)}' "$$p.temporal"; \
	done; done

test-prediction-audit: $(BUILD_DIR)/joint_replay
	@set -eu; for flags in 0 1 1x "$$(printf '%0301d' 0 | sed 's/^0/1/')"; do \
	  if AAA_TRACE_KEYS="$$flags" "$<" <"$(JOINT_RECORDS)/video_100.bin" >/dev/null; then exit 1; fi; done; \
	echo 'PASS: missing initial reset, short, malformed and trailing key flags rejected'

.PHONY: latent-coverage test-latent-coverage
latent-coverage: prediction-audit
	@set -eu; for r in $(COST_RATES); do for c in $(CLIPS); do \
	  if test "$$c" = Big_Buck_Bunny_1080_10s_5MB; then continue; fi; \
	  p="$(JOINT_RECORDS)/$${c}_$$r"; \
	  awk 'BEGIN{OFS="\t";print "start","lane","segment","hits","mass_left","mass_right","normalized_det","status"} \
	    function report(   j,k,h,det,state){for(j=0;j<40;j++){h=n[j]+0; \
	      det=h?(a[j]*b[j]-z[j]*z[j])/(h*h):0;if(det<0)det=0; \
	      state=h==0?"unseen":(h<4?"sparse":(det<0.0001?"degenerate":"spread")); \
	      print start,int(j/4),j%4,h,h-m[j],m[j]+0,det,state;n[j]=m[j]=a[j]=b[j]=z[j]=0}} \
	    NF!=12||$$12<0||$$12>1||$$11<0||$$11>3{exit 1} \
	    $$2==0&&$$9==1{if(NR>1)report();start=$$1} \
	    {k=4*$$2+$$11;x=$$12;y=1-x;n[k]++;m[k]+=x;a[k]+=y*y;b[k]+=x*x;z[k]+=x*y} \
	    END{report()}' "$$p.temporal" >"$$p.coverage"; \
	  awk -v f="$$c" -v r=$$r 'NR>1{count[$$8]++;s+=$$4}END{print f,r,s,count["unseen"]+0,count["sparse"]+0,count["degenerate"]+0,count["spread"]+0}' "$$p.coverage"; \
	done; done

test-latent-coverage:
	@set -eu; t="$(JOINT_RECORDS)/video_100.coverage"; \
	awk 'NR>1{if($$2<0||$$2>=10||$$3<0||$$3>=4||seen[$$1,$$2,$$3]++)exit 1; \
	  if(($$5+$$6-$$4)^2>0.000001||$$7>0.250001)exit 1; n[$$1,$$2]+=$$4;s[$$8]++} \
	  END{if(NR!=241||!s["unseen"]||!s["spread"])exit 1;for(k in n)if(n[k]!=50)exit 1}' "$$t"; \
	echo 'PASS: six groups, ten lanes, four intervals, mass conservation and contrasting coverage'

TRAIN_RUN_A ?= $(BUILD_DIR)/first
TRAIN_RUN_B ?= $(BUILD_DIR)/second
TRAIN_PLAIN ?= $(BUILD_DIR)/plain
.PHONY: compare-training-replay test-training-replay repeat-training
repeat-training:
	@$(MAKE) --no-print-directory observe-training TRACE_DIR="$(TRAIN_RUN_A)"
	@$(MAKE) --no-print-directory observe-training TRACE_DIR="$(TRAIN_RUN_B)"
	@$(MAKE) --no-print-directory compare-training-replay

compare-training-replay:
	@set -eu; a="$(TRAIN_RUN_A)"; b="$(TRAIN_RUN_B)"; \
	for dir in "$$a" "$$b"; do $(MAKE) -s --no-print-directory verify-training-rates TRACE_DIR="$$dir"; done; \
	for c in $(CLIPS); do \
	  for suffix in tsv bin; do \
	    if test "$$a/$$c.$$suffix" -ef "$$b/$$c.$$suffix"; then echo 'Aliased replay' >&2; exit 1; fi; \
	    cmp "$$a/$$c.$$suffix" "$$b/$$c.$$suffix"; done; \
	  test "$$(wc -c <"$$a/$$c.bin")" -eq 16384; \
	  awk '{for(i=4;i<=6;i++)if(length($$i)!=16||$$i~/[^a-f0-9]/)exit 1}' "$$a/$$c.tsv"; \
	  shasum -a 256 "$$a/$$c.bin"; done

test-training-replay: compare-training-replay
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/repeat.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for c in $(CLIPS); do cmp "$(TRAIN_RUN_A)/$$c.bin" "$(TRAIN_PLAIN)/$$c.bin"; done; \
	run() { $(MAKE) -s --no-print-directory compare-training-replay CLIPS=video TRAIN_RUN_B="$$1"; }; \
	if run "$(TRAIN_RUN_A)" >"$$t/log" 2>&1; then exit 1; fi; \
	cp "$(TRAIN_RUN_B)/video.bin" "$$t/"; \
	for col in 4 5 6; do \
	  awk -v i=$$col 'BEGIN{FS=OFS="\t"}NR==500{$$i=($$i=="0000000000000000"?"1111111111111111":"0000000000000000")}{print}' "$(TRAIN_RUN_B)/video.tsv" >"$$t/video.tsv"; \
	  if run "$$t" >"$$t/log" 2>&1; then exit 1; fi; done; \
	cp "$(TRAIN_RUN_B)/video.tsv" "$$t/"; run "$$t" >/dev/null; echo x >>"$$t/video.bin"; \
	if run "$$t" >"$$t/log" 2>&1; then exit 1; fi; \
	echo 'PASS: separate traces, all three state banks, exact plain training and terminal weights'

# Estimate disk commitments for one piped native matrix. Raw references
# are accounted once per distinct input, with missing data charged anew.
SPACE_RESERVE ?= 67108864
SPACE_DIR ?= $(BUILD_DIR)
.PHONY: estimate-space test-estimate-space
estimate-space:
	@set -euo pipefail; mkdir -p "$(SPACE_DIR)"; \
	available=$$(df -Pk "$(SPACE_DIR)" | awk 'NR==2{print $$4}'); \
	if test -n "$(SPACE_LIMIT)"; then available="$(SPACE_LIMIT)"; else available=$$((available*1024)); fi; \
	case "$$available" in ''|*[!0-9]*) exit 1;; esac; \
	{ for c in $(CLIPS); do \
	  n=300; pixels=2073600; case $$c in video) pcm=1920000;; sample-10s) n=303;pcm=1802104;; \
	    Big_Buck_Bunny_1080_10s_5MB) pcm=0;; sample-10s-2160p) pixels=8294400;pcm=882000;; *) exit 1;; esac; \
	  raw=$$((pixels*n*3)); missing=0; \
	  for ext in gbr pcm; do b=$$raw; if test "$$ext" = pcm; then b=$$pcm; fi; \
	    p="$(MEDIA)/$$c.$$ext"; if test ! -f "$$p" || test "$$(wc -c <"$$p")" -ne "$$b"; then missing=$$((missing+b)); fi; done; \
	  printf '%s %s %s %s %s\n' "$$c" "$$n" "$$raw" "$$pcm" "$$missing"; done; } | \
	awk -v avail="$$available" -v reserve="$(SPACE_RESERVE)" -v rates="$(COST_RATES)" ' \
	  BEGIN{m=split(rates,rate," ");if(!m||reserve!~/^[0-9]+$$/)exit 1;for(j=1;j<=m;j++)if(rate[j]!~/^[1-9][0-9]*$$/||rate[j]>1000000||seen[rate[j]]++)exit 1} \
	  visited[$$1]++{bad=1;exit 1} {raw+=$$3+$$4;missing+=$$5;for(j=1;j<=m;j++){ \
	    requested+=int((rate[j]*1000*$$2+239)/240);pcm+=$$4;metrics+=4096*$$2+65536}} \
	  END{if(!NR||bad)exit 1;need=missing+requested+pcm+metrics+reserve+16384; \
	    printf "references\t%.0f\nmissing\t%.0f\nstreams\t%.0f\npcm\t%.0f\nmetrics\t%.0f\nreserve\t%.0f\nrequired\t%.0f\navailable\t%.0f\n",raw,missing,requested,pcm,metrics,reserve,need,avail; \
	    if(need>avail)exit 1}'

test-estimate-space:
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/space.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s --no-print-directory estimate-space MEDIA="$$t" CLIPS=sample-10s COST_RATES="100 250" SPACE_LIMIT="$$1" "$$2"; }; \
	run 9999999999 SPACE_RESERVE=0 >"$$t/estimate"; \
	awk '$$1=="missing"&&$$2==1886704504{a=1}$$1=="streams"&&$$2==441875{b=1}END{exit !(a&&b)}' "$$t/estimate"; \
	n=$$(awk '$$1=="required"{print $$2}' "$$t/estimate"); run "$$n" SPACE_RESERVE=0 >/dev/null; \
	for x in SPACE_RESERVE=1 COST_RATES=0 "COST_RATES=100 100" "CLIPS=sample-10s sample-10s"; do \
	  if run "$$n" "$$x" >/dev/null 2>&1; then exit 1; fi; done; echo 'PASS: 303 frames, exact cap, one byte deficit, duplicate sources and invalid rates'

BENCH_CAPTURE ?= $(MEDIA)/bench.aaa
BENCH_STATUS ?=
BENCH_DECODER ?= $(BUILD_DIR)/aaa
BENCH_RGB_COUNTER ?= wc
BENCH_PCM_COUNTER ?= wc
.PHONY: bench-count test-bench-count
bench-count: $(BUILD_DIR)/aaa $(FOURK).gbr $(FOURK).pcm
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/count.XXXXXX"); v=; a=; \
	cleanup() { for p in $$v $$a; do kill "$$p" 2>/dev/null || :; wait "$$p" 2>/dev/null || :; done; rm -rf "$$t"; }; trap cleanup EXIT; \
	mkfifo "$$t/rgb" "$$t/pcm"; \
	"$(BENCH_RGB_COUNTER)" -c <"$$t/rgb" >"$$t/visual" & v=$$!; \
	"$(BENCH_PCM_COUNTER)" -c <"$$t/pcm" >"$$t/audio" & a=$$!; \
	ds=0; vs=0; as=0; \
	"$(BENCH_DECODER)" decode "$(BENCH_CAPTURE)" "$$t/rgb" 3 "$$t/pcm" 3>"$$t/rgb" 4>"$$t/pcm" || ds=$$?; \
	wait "$$v" || vs=$$?; v=; wait "$$a" || as=$$?; a=; \
	printf 'decoder\trgb_counter\tpcm_counter\n%d\t%d\t%d\n' "$$ds" "$$vs" "$$as" >"$$t/status"; \
	cat "$$t/status"; if test -n "$(BENCH_STATUS)"; then (set -C; cat "$$t/status" >"$(BENCH_STATUS)"); fi; \
	test "$$ds" = 0 && test "$$vs" = 0 && test "$$as" = 0 || exit 1; \
	test "$$(cat "$$t/visual")" -eq 7464960000; test "$$(cat "$$t/audio")" -eq 882000; \
	test "$$(cat "$$t/visual")" -eq "$$(wc -c <"$(FOURK).gbr")"; \
	test "$$(cat "$$t/audio")" -eq "$$(wc -c <"$(FOURK).pcm")"; \
	echo "PASS: $$(cat "$$t/visual") RGB bytes, $$(cat "$$t/audio") PCM bytes"

test-bench-count: bench-count
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/countbad.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	head -c 16415 "$(BENCH_CAPTURE)" >"$$t/short"; \
	if $(MAKE) -s bench-count BENCH_CAPTURE="$$t/short" >"$$t/log" 2>&1; then exit 1; fi; \
	echo 'PASS: premature decoder exit releases both readers'

.PHONY: test-bench-status
test-bench-status:
	@t=$$(mktemp -d "$(BUILD_DIR)/status.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	failure() { local expected="$$1"; shift; \
	  if $(MAKE) -s bench-count BENCH_STATUS="$$t/result" "$$@" >"$$t/log" 2>&1; then exit 1; fi; \
	  test "$$(awk 'NR==2{print $$1,$$2,$$3}' "$$t/result")" = "$$expected"; rm "$$t/result"; }; \
	failure '1 0 0' BENCH_DECODER=false; \
	failure '0 1 0' BENCH_DECODER=true BENCH_RGB_COUNTER=false; \
	failure '0 0 1' BENCH_DECODER=true BENCH_PCM_COUNTER=false; \
	failure '1 1 1' BENCH_DECODER=false BENCH_RGB_COUNTER=false BENCH_PCM_COUNTER=false; \
	failure '0 0 0' BENCH_DECODER=true; \
	echo 'PASS: single and simultaneous failures, clean exits with short data'

# Trial inventory for portable comparisons, including the executable
# and experiment inputs which are outside a fixed baseline seal.
TRIAL_PROGRAM ?= $(EVAL_PROGRAM)
TRIAL_FLAGS ?= $(BUILD_DIR)/native.flags
TRIAL_INDEX ?= $(GALLERY)/trial.tsv
.PHONY: inventory-trial verify-trial test-trial-inventory
inventory-trial verify-trial:
	@set -euo pipefail; export LC_ALL=C; g="$(GALLERY)"; dest="$(TRIAL_INDEX)"; \
	test ! -e "$$g/.evaluating"; t=$$(mktemp -d "$$g/manifest.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	record() { local role="$$1" name="$$2" path="$$3" n; \
	  test -f "$$path" && test ! -L "$$path" || { echo "Missing or indirect $$name" >&2; exit 1; }; \
	  n=$$(wc -c <"$$path"); if test "$$role" != empty; then test "$$n" -gt 0; else test "$$n" -eq 0; fi; \
	  printf '%s\t%s\t%d\t%s\n' "$$role" "$$name" "$$n" "$$(shasum -a 256 <"$$path" | cut -d' ' -f1)" >>"$$t/index"; }; \
	printf 'role\tfile\tbytes\tsha256\n' >"$$t/index"; \
	record program executable "$(TRIAL_PROGRAM)"; record flags native.flags "$(TRIAL_FLAGS)"; \
	if test -n "$(BENCHMARK_PATCH)"; then record source change.patch "$(BENCHMARK_PATCH)"; fi; \
	for f in inputs.tsv results.tsv build/aaa10_weights.bin; do record inputs "$$f" "$$g/$$f"; done; \
	awk -F '\t' 'NR==1{if(NF!=19||$$1!="clip")exit 1;next} \
	  NF!=19||$$1!~/^(video|sample-10s|sample-10s-2160p|Big_Buck_Bunny_1080_10s_5MB)$$/||$$2!~/^[1-9][0-9]*$$/||seen[$$1,$$2]++{exit 1} \
	  {print $$1"_"$$2,($$1=="Big_Buck_Bunny_1080_10s_5MB"?"empty":"audio")}END{if(NR<2)exit 1}' "$$g/results.tsv" | sort >"$$t/rows"; \
	codec=$$(awk '$$1=="program"{print $$4}' "$$t/index"); flags=$$(cat "$(TRIAL_FLAGS)"); \
	while read -r base audio; do \
	  for ext in aaa json psnr ssim log; do record "$$ext" "$$base.$$ext" "$$g/$$base.$$ext"; done; \
	  record "$$audio" "$$base.pcm" "$$g/$$base.pcm"; \
	  test "$$(grep -Fxc "AAA codec sha256: $$codec" "$$g/$$base.log")" = 1; \
	  test "$$(grep -Fxc "AAA native flags sha256: $$flags" "$$g/$$base.log")" = 1; \
	done <"$$t/rows"; test ! -e "$$g/.evaluating"; \
	if test "$@" = inventory-trial; then test ! -e "$$dest"; ln "$$t/index" "$$dest"; else cmp "$$t/index" "$$dest"; fi

test-trial-inventory:
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/trial.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/build"; cp "$(GALLERY)/build/aaa10_weights.bin" "$$t/build/"; cp "$(GALLERY)/inputs.tsv" "$$t/"; \
	awk 'NR==1||($$1=="sample-10s"&&$$2==100)' "$(GALLERY)/results.tsv" >"$$t/results.tsv"; \
	cp "$(GALLERY)"/sample-10s_100.{log,aaa,json,ssim,psnr,pcm} "$$t/"; \
	run() { $(MAKE) -s --no-print-directory GALLERY="$$t" TRIAL_INDEX="$$t/trial.tsv" "$$@"; }; \
	run inventory-trial verify-trial; \
	reject() { if run "$$@" >"$$t/failure" 2>&1; then exit 1; fi; }; \
	reject inventory-trial; reject verify-trial TRIAL_PROGRAM="$(TRIAL_FLAGS)"; \
	mkdir "$$t/.evaluating"; reject verify-trial; rmdir "$$t/.evaluating"; \
	mv "$$t/sample-10s_100.json" "$$t/original"; reject verify-trial; \
	ln -s original "$$t/sample-10s_100.json"; reject verify-trial; rm "$$t/sample-10s_100.json"; \
	mv "$$t/original" "$$t/sample-10s_100.json"; echo x >>"$$t/sample-10s_100.pcm"; reject verify-trial; \
	echo 'PASS: overwrite, program, busy trial, absent file, symlink and altered PCM rejected'

.PHONY: check-orphans test-orphans
check-orphans:
	@set -euo pipefail; export LC_ALL=C; cd "$(GALLERY)"; \
	if test -e .evaluating; then echo 'Trial still active' >&2; exit 1; fi; \
	t=$$(mktemp -d ./orphan.XXXXXX); trap 'rm -rf "$$t"' EXIT; \
	awk -F '\t' 'NR==1{if($$1!="clip"||$$2!="target_kbps")exit 1;next} \
	  {if(NF!=19||seen[$$1,$$2]++)exit 1;f=$$1"_"$$2;split("aaa pcm log json psnr ssim",ext," "); \
	    for(j=1;j<=6;j++)print f"."ext[j];print ".rows/"f".tsv";print ".rows/"f".seal"}END{if(NR<2)exit 1}' results.tsv | sort >"$$t/allowed"; \
	shopt -s nullglob dotglob; \
	for f in *.aaa *.pcm *.gbr *.log *.json *.psnr *.ssim *.metrics .rows/*.tsv .rows/*.seal; do \
	  case "$$f" in eval.log|high.log|hd.log) continue;; esac; printf '%s\n' "$$f"; done | sort >"$$t/found"; \
	comm -23 "$$t/found" "$$t/allowed" >"$$t/extra"; \
	if test -s "$$t/extra"; then cat "$$t/extra" >&2; exit 1; fi; test ! -e .evaluating

test-orphans:
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/orphan.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)/results.tsv" "$$t/"; mkdir "$$t/.rows"; \
	run() { $(MAKE) -s --no-print-directory check-orphans GALLERY="$$t"; }; \
	touch "$$t/video_100.json" "$$t/.rows/video_100.tsv" "$$t/notes.md"; run; \
	for f in video_101.aaa stale.pcm .old.gbr video_100.metrics .rows/old.seal .rows/old.tsv; do \
	  touch "$$t/$$f"; if run >"$$t/log" 2>&1; then exit 1; fi; \
	  grep -Fxq "$$f" "$$t/log"; test -f "$$t/$$f"; rm "$$t/$$f"; done; \
	test -e "$$t/notes.md"; echo 'PASS: six stale artifacts identified without deleting trial data'

# Share only authenticated, read-only decoded files on the same filesystem.
REFERENCE_VIEW ?= $(BUILD_DIR)/shared-media
REFERENCE_MANIFEST ?= $(BASELINE)/inputs.tsv
.PHONY: share-references test-share-references
share-references: check-checkpoint
	@set -eu; export LC_ALL=C; view="$(REFERENCE_VIEW)"; src="$(MEDIA)"; \
	test -s "$(REFERENCE_MANIFEST)"; mkdir "$$view"; \
	trap 'rm -f "$$view"/*.gbr "$$view"/*.pcm "$$view"/inputs.tsv "$$view"/sorted; rmdir "$$view"' EXIT; \
	for name in sample-10s-2160p.gbr video.gbr sample-10s.gbr Big_Buck_Bunny_1080_10s_5MB.gbr sample-10s-2160p.pcm video.pcm sample-10s.pcm; do \
	  f="$$src/$$name"; test -f "$$f"; test ! -L "$$f"; \
	  mode=$$(find "$$f" \( -perm -200 -o -perm -020 -o -perm -002 \) -print); test -z "$$mode"; \
	  ln "$$f" "$$view/$$name"; test "$$f" -ef "$$view/$$name"; \
	done; \
	$(MAKE) -s --no-print-directory input-revisions MEDIA="$$view" GALLERY="$$view" CLIPS='sample-10s-2160p video sample-10s Big_Buck_Bunny_1080_10s_5MB'; \
	sort "$(REFERENCE_MANIFEST)" >"$$view/sorted"; sort "$$view/inputs.tsv" | cmp - "$$view/sorted"; \
	rm "$$view/sorted"; trap - EXIT; echo "Shared seven verified references in $$view"

test-share-references:
	@t=$$(mktemp -d "$(BUILD_DIR)/shares.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s --no-print-directory share-references REFERENCE_VIEW="$$t/view" "$$@"; }; \
	reject() { if run "$$@" >"$$t/log" 2>&1; then exit 1; fi; }; \
	mkdir "$$t/bad"; echo x >"$$t/bad/sample-10s-2160p.gbr"; chmod 644 "$$t/bad/sample-10s-2160p.gbr"; \
	reject MEDIA="$$t/bad"; test ! -e "$$t/view"; \
	run; reject; for f in "$$t/view"/*.gbr "$$t/view"/*.pcm; do test "$$f" -ef "$(MEDIA)/$${f##*/}"; done; \
	echo 'PASS: seven shared inodes, writable source and existing view rejected'

# A driver may stay at the same path when it or the system linker changes.
$(BUILD_DIR)/link.identity: force-native-flags
	@mkdir -p "$(@D)"; t=$$(mktemp "$@.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	driver=$$(command -v "$(firstword $(LINKER))"); test -x "$$driver"; \
	ld=$$($(LINKER) -print-prog-name=ld 2>/dev/null || echo ld); ld=$$(command -v "$$ld"); test -x "$$ld"; \
	{ printf '%s\0' "$$driver" "$$ld" "$${LIBRARY_PATH-}" "$${COMPILER_PATH-}" "$${GCC_EXEC_PREFIX-}" \
	    "$${LD_RUN_PATH-}" "$${SDKROOT-}" "$${MACOSX_DEPLOYMENT_TARGET-}"; \
	  shasum -a 256 "$$driver" "$$ld"; } | shasum -a 256 | cut -d' ' -f1 >"$$t"; \
	if ! cmp -s "$@" "$$t"; then mv "$$t" "$@"; fi

$(BUILD_DIR)/aaa $(BUILD_DIR)/aaa_live $(BUILD_DIR)/prior_replay $(BUILD_DIR)/pcm_score: $(BUILD_DIR)/link.identity

.PHONY: test-link-identity
test-link-identity:
	@t=$$(mktemp -d "$(BUILD_DIR)/relink.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s --no-print-directory BUILD_DIR="$$t" "$$t/pcm_score" "$$@"; }; \
	run; ln "$$t/link.identity" "$$t/original"; ln "$$t/pcm_score" "$$t/program"; \
	run; test "$$t/link.identity" -ef "$$t/original"; test "$$t/pcm_score" -ef "$$t/program"; \
	mkdir "$$t/lib"; LIBRARY_PATH="$$(cd "$$t/lib" && pwd)" run; \
	if cmp -s "$$t/original" "$$t/link.identity" || test "$$t/pcm_score" -ef "$$t/program"; then exit 1; fi; \
	run; cmp "$$t/original" "$$t/link.identity"; \
	echo 'PASS: search path change relinked scorer, stable repeat and restored identity'

# These independent objects do not inherit dependencies of the codec.
NATIVE_AUX := audit_range entropy_model prior_spline mean_widths probe_codec probe_threadpool
$(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(NATIVE_AUX))): $(BUILD_DIR)/native.flags

.PHONY: test-aux-flags
test-aux-flags:
	@t=$$(mktemp -d "$(BUILD_DIR)/aux.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { local objs=(); for i in $(NATIVE_AUX); do objs+=("$$t/$$i.o"); done; \
	  $(MAKE) -s --no-print-directory BUILD_DIR="$$t" "$$@" "$${objs[@]}"; }; \
	run; (cd "$$t"; shasum -a 256 *.o >original); \
	run 'OPT_FLAGS=-mtriple=$(TARGET_TRIPLE) -passes="default<O0>"'; \
	(cd "$$t"; shasum -a 256 *.o >changed; test -z "$$(grep -Fxf original changed || :)"); \
	run; (cd "$$t"; shasum -a 256 -c original); \
	echo 'PASS: six independent objects changed with optimization and restored exactly'

.PHONY: test-space-paths
test-space-paths: check-checkpoint
	@t=$$(mktemp -d "$(BUILD_DIR)/native checkout.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	test -s "$(GALLERY)/outputs.sha256"; cp -R Makefile src tests "$$t/"; \
	$(MAKE) --no-print-directory -s -C "$$t" build; \
	cp "$(GALLERY_WEIGHTS)" "$$t/build/aaa10_weights.bin"; mkdir "$$t/native inputs" "$$t/test outputs"; \
	for ext in gbr pcm; do ln -s "$$(cd "$(MEDIA)" && pwd)/video.$$ext" "$$t/native inputs/full clip.$$ext"; done; \
	(cd "$$t"; cp build/aaa "build/native codec"; \
	  "build/native codec" encode-cbr "native inputs/full clip.gbr" "test outputs/joint stream.aaa" 1920 1080 30 100 3 "native inputs/full clip.pcm" 48000 2; \
	  "build/native codec" decode "test outputs/joint stream.aaa" /dev/null 3 "test outputs/decoded audio.pcm"); \
	verify() { local digest; digest=$$(shasum -a 256 <"$$t/test outputs/$$2" | cut -d' ' -f1); \
	  awk -v file="video_100.$$1" -v hash="$$digest" '$$2==file{n++;if($$1!=hash)exit 1}END{if(n!=1)exit 1}' "$(GALLERY)/outputs.sha256"; }; \
	verify aaa 'joint stream.aaa'; verify pcm 'decoded audio.pcm'; \
	echo "PASS: native checkout, binary, inputs and outputs with spaces match stream and PCM controls"

.PHONY: test-gradient-guard
test-gradient-guard:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/finite.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for f in trace_adam test_gradient_guard; do \
	  $(OPT) $(OPT_FLAGS) tests/$$f.ll | $(LLC) $(LLC_FLAGS) -o "$$t/$$f.o"; done; \
	$(LINKER) "$$t"/*.o $(LINK_FLAGS) -o "$$t/test"; \
	for word in 7f800000 ff800000 7fc00123 ff800001; do for i in 0 2048 4095; do \
	  status=0; "$$t/test" "$$i" "$$word" 2>"$$t/log" || status=$$?; test "$$status" = 65; \
	  grep -Fxq "bad gradient step=73 site=9 index=$$i bits=$$word" "$$t/log"; done; done; \
	for word in 00000000 80000000 00000001 7f7fffff ff7fffff; do "$$t/test" 4095 "$$word" 2>"$$t/log"; done; \
	echo 'PASS: twelve invalid inputs stopped before mutation and five finite controls accepted'

# Probe the actual subtraction in adam_range before projection.
$(BUILD_DIR)/stall_adam: tests/observe_stall.ll tests/trace_adam.ll $(BUILD_DIR)/trace_codec.o $(LLVM_OBJS) $(MLIR_OBJS) src/mlir/nash_adapt.mlir Makefile
	@awk '/^module [{]/{print;print "  func.func private @observe_sub(index, f32, f32, f32)";next} \
	  {print} /%wn = arith.subf %w0, %dl : f32/{n++;print "        func.call @observe_sub(%i, %w0, %dl, %wn) : (index, f32, f32, f32) -> ()"} \
	  END{if(n!=1)exit 1}' src/mlir/nash_adapt.mlir | $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	  $(OPT) -mtriple=$(TARGET_TRIPLE) $(SYNTH_OPT) | $(LLC) $(LLC_FLAGS) -o "$@.nash.o"
	@awk 'BEGIN{print "declare void @finish_sub(i64,i32)"}{print}/^  call void @aaa10_adam_step/{n++;print "  call void @finish_sub(i64 %step,i32 %site)"} \
	  END{if(n!=1)exit 1}' tests/trace_adam.ll | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.trace.o"
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.probe.o"
	@$(LINKER) "$@.nash.o" "$@.probe.o" "$@.trace.o" "$(BUILD_DIR)/trace_codec.o" \
	  $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(filter-out $(BUILD_DIR)/mlir_nash_adapt.o,$(MLIR_OBJS)) $(LINK_FLAGS) -o "$@"

.PHONY: observe-stalls verify-stalls test-stalls
STALL_DIR ?= $(BUILD_DIR)/stall-run
observe-stalls:
	@$(MAKE) -s --no-print-directory observe-training TRACE_PROGRAM=$(BUILD_DIR)/stall_adam TRACE_EXTRA=stalls TRACE_DIR="$(STALL_DIR)"
	@$(MAKE) -s --no-print-directory verify-stalls

verify-stalls:
	@set -eu; d="$(STALL_DIR)"; for c in $(CLIPS); do \
	  cmp "$$d/$$c.bin" "$(TRAIN_RUN_A)/$$c.bin"; cmp "$$d/$$c.tsv" "$(TRAIN_RUN_A)/$$c.tsv"; \
	  awk -v c="$$c" 'NR==FNR{step[NR]=$$1;site[NR]=$$2;n++;next} \
	    $$1=="lost"{if(NF!=4||$$2<0||$$2>4095||length($$3)!=8||length($$4)!=8)exit 1;lost++;next} \
	    {if($$1!="step"||NF!=6||$$2!=step[++j]||$$3!=site[j]||$$4<0||$$4>4096||$$5<0||$$6!=lost||$$5+lost>$$4)exit 1; \
	      a+=$$4;z+=$$5;s+=lost;lost=0}END{if(j!=n||lost||!a)exit 1;print c,j,a,z,s}' "$$d/$$c.tsv" "$$d/$$c.stalls"; \
	done

test-stalls:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/sub.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for f in observe_stall test_stall; do $(OPT) $(OPT_FLAGS) tests/$$f.ll | $(LLC) $(LLC_FLAGS) -o "$$t/$$f.o"; done; \
	$(LINKER) "$$t"/*.o $(LINK_FLAGS) -o "$$t/test"; "$$t/test" 3>"$$t/log"; \
	printf 'lost\t4095\t3f800000\t33000000\nstep\t1\t2\t3\t1\t1\nstep\t2\t3\t0\t0\t0\n' | cmp - "$$t/log"; \
	echo 'PASS: tie to even, representable movement, signed zero and reset'

.PHONY: test-stall-log
test-stall-log:
	@t=$$(mktemp -d "$(BUILD_DIR)/stallcheck.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(STALL_DIR)"/video.{bin,tsv,stalls} "$$t/"; \
	run() { $(MAKE) -s --no-print-directory verify-stalls STALL_DIR="$$t" CLIPS=video; }; run; \
	for field in 2 3 4 6; do \
	  awk -v f=$$field 'NR==1{$$f=5000}{print}' "$(STALL_DIR)/video.stalls" >"$$t/video.stalls"; \
	  if run >"$$t/log" 2>&1; then exit 1; fi; done; \
	sed '$$d' "$(STALL_DIR)/video.stalls" >"$$t/video.stalls"; \
	if run >"$$t/log" 2>&1; then exit 1; fi; \
	echo 'PASS: altered step, site, active count, lost count and truncated tail rejected'

# Same-state counterfactual, separate scratch gradient, original Adam path.
$(BUILD_DIR)/conflict_adam: tests/observe_pair.ll tests/trace_adam.ll src/llvm/codec.ll $(LLVM_OBJS) $(MLIR_OBJS) Makefile
	@awk 'BEGIN{ print "declare void @trace_step(ptr,ptr,ptr,ptr,float,i64,i32)"; \
	    print "@local_grad = private global [4096 x float] zeroinitializer";print "declare void @observe_pair(ptr,ptr,i64,i32)" } \
	  /call void @aaa10_adam_step[(]/{sub(/@aaa10_adam_step/,"@trace_step");sub(/[)]$$/,", i32 " ++i ")")} \
	  /%al_v = call float @aaa10_train_step_audio[(]|%vl = call float @aaa10_train_step_video[(]/ { \
	    original=$$0;site=++p;sub(/%al_v =|%vl =/,"%local"site" =");sub(/ptr %grad,/,"ptr @local_grad,"); \
	    sub(/ptr %d[av][)]$$/,"ptr @zero_cross)");print;print original; \
	    print "  call void @observe_pair(ptr @local_grad, ptr %grad, i64 %st, i32 "site")";next} \
	  {print}END{if(i!=9||p!=2)exit 1}' src/llvm/codec.ll | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.codec.o"
	@for f in observe_pair trace_adam; do $(OPT) $(OPT_FLAGS) tests/$$f.ll | $(LLC) $(LLC_FLAGS) -o "$@.$$f.o"; done
	@$(LINKER) "$@.codec.o" "$@.observe_pair.o" "$@.trace_adam.o" \
	  $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS) $(LINK_FLAGS) -o "$@"

PAIR_DIR ?= $(BUILD_DIR)/pair-run
.PHONY: test-conflict observe-conflict verify-conflict
test-conflict:
	@mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/conflict.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for f in observe_pair test_pair; do $(OPT) $(OPT_FLAGS) tests/$$f.ll | $(LLC) $(LLC_FLAGS) -o "$$t/$$f.o"; done; \
	$(LINKER) "$$t"/*.o $(LINK_FLAGS) -o "$$t/test"; "$$t/test" 3>"$$t/log"; \
	printf '1\t1\t1\t1\t1\t1\t1\t-1\n1\t2\t0\t2\t1\t2\t2\t0\n2\t2\t0\t0\t0\t2\t0\t0\n' | cmp - "$$t/log"; \
	echo 'PASS: opposing, orthogonal and absent gradients with last coordinate included'

observe-conflict:
	@$(MAKE) -s --no-print-directory observe-training TRACE_PROGRAM=$(BUILD_DIR)/conflict_adam TRACE_EXTRA=pairs TRACE_DIR="$(PAIR_DIR)"
	@$(MAKE) -s --no-print-directory verify-conflict

verify-conflict:
	@set -eu; d="$(PAIR_DIR)"; for c in $(CLIPS); do \
	  cmp "$$d/$$c.bin" "$(TRAIN_RUN_A)/$$c.bin"; cmp "$$d/$$c.tsv" "$(TRAIN_RUN_A)/$$c.tsv"; \
	  awk -v c="$$c" 'NR==FNR{if($$2<=2){step[++n]=$$1;site[n]=$$2}next} \
	    {for(i=1;i<=5;i++)if($$i!~/^[0-9]+$$/)exit 1; \
	     for(i=6;i<=8;i++)if($$i!~/^-?[0-9]+([.][0-9]+)?([Ee][+-]?[0-9]+)?$$/||$$i+0>=1e100||$$i+0<= -1e100)exit 1; \
	     k=$$2;if(NF!=8||$$1!=step[++j]||k!=site[j]||$$3!=($$8<0)||$$5<0||$$4<$$5||$$4>4096||$$6<0||$$7<0||$$8^2>$$6*$$7*1.000001)exit 1; \
	     if(c=="Big_Buck_Bunny_1080_10s_5MB"&&($$4||$$7))exit 1; \
	     count[k]++;cross[k]+=($$7>0);conflicts[k]+=$$3;both[k]+=$$4;opp[k]+=$$5} \
	    END{if(n!=j||!n)exit 1;for(k=1;k<=2;k++)if(count[k])print c,k,count[k],cross[k],conflicts[k],both[k],opp[k]}' "$$d/$$c.tsv" "$$d/$$c.pairs"; \
	done

.PHONY: test-conflict-log
test-conflict-log:
	@t=$$(mktemp -d "$(BUILD_DIR)/paircheck.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(PAIR_DIR)"/sample-10s.{tsv,bin,pairs} "$$t/"; \
	run() { $(MAKE) -s --no-print-directory verify-conflict PAIR_DIR="$$t" CLIPS=sample-10s; }; run; \
	for field in 2 3 5 6 7 8; do \
	  awk -v f=$$field 'NR==1{$$f=(f==6?"NaN":f==7?"-1":f==8?"1e90":"5000")}{print}' "$(PAIR_DIR)/sample-10s.pairs" >"$$t/sample-10s.pairs"; \
	  if run >"$$t/log" 2>&1; then exit 1; fi; done; \
	echo 'PASS: invalid branch, sign, overlap, nonfinite, negative norm and impossible dot product rejected'

SAMPLING_ROOT ?= $(BUILD_DIR)
SAMPLING_CAPTURE ?= site/streams/sample_10000K.aaa
.PHONY: test-sampling test-sampling-storage
test-sampling: build
	@set -eu; t=$$(mktemp -d "$(SAMPLING_ROOT)/sampling.XXXXXX"); t=$$(cd "$$t" && pwd); a=; b=; \
	trap 'for p in $$a $$b; do kill "$$p" 2>/dev/null || :; wait "$$p" 2>/dev/null || :; done; rm -rf "$$t"' EXIT; \
	bin="$(abspath $(BUILD_DIR))/aaa"; stream="$(SAMPLING_CAPTURE)"; \
	if [[ "$$stream" != /* ]]; then stream="$$PWD/$$stream"; fi; test -s "$$stream"; \
	$(OPT) $(OPT_FLAGS) tests/test_sampling.ll | $(LLC) $(LLC_FLAGS) -o "$$t/check.o"; \
	$(LINKER) "$$t/check.o" -o "$$t/check"; cd "$$t"; \
	mkfifo native.gbr twice.gbr fractional.gbr; \
	"$$bin" decode "$$stream" native.gbr 3 native.pcm 3>native.gbr & a=$$!; \
	"$$bin" decode "$$stream" twice.gbr 3 twice.pcm --fps 60 3>twice.gbr & b=$$!; \
	./check native.gbr twice.gbr; wait "$$a"; a=; wait "$$b"; b=; \
	test "$$(wc -c <native.pcm)" -eq 1802104; cmp native.pcm twice.pcm; rm twice.pcm; \
	"$$bin" decode "$$stream" fractional.gbr 3 fractional.pcm --height 722 --width 1282 --fps 24000/1001 3>fractional.gbr & a=$$!; \
	bytes=$$(wc -c <fractional.gbr); wait "$$a"; a=; \
	test "$$bytes" -eq $$((243*1282*722*3)); cmp native.pcm fractional.pcm; \
	echo "PASS: 303 anchors, 606 samples, 243 fractional frames and unchanged PCM using pipes"

test-sampling-storage:
	@set -eu; t=$$(mktemp -d "$(BUILD_DIR)/truncated.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/pipes"; head -c 16415 "$(SAMPLING_CAPTURE)" >"$$t/bad.aaa"; \
	if $(MAKE) -s --no-print-directory test-sampling SAMPLING_ROOT="$$t/pipes" SAMPLING_CAPTURE="$$t/bad.aaa" >"$$t/log" 2>&1; then exit 1; fi; \
	rmdir "$$t/pipes"; mkdir "$$t/pipes"; ulimit -f 4096; \
	$(MAKE) -s --no-print-directory test-sampling SAMPLING_ROOT="$$t/pipes"; rmdir "$$t/pipes"

$(BUILD_DIR)/test_sparse: tests/test_sparse.ll $(BUILD_DIR)/native.flags
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-sparse-reader check-sparse-display
test-sparse-reader: $(BUILD_DIR)/test_sparse
	@t=$$(mktemp -d "$(BUILD_DIR)/skip.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { "$<" "$$t/a" "$$t/b" 5 2 3; }; printf 'aabbccddee' >"$$t/a"; printf 'aadd' >"$$t/b"; run; \
	for v in aacc aad aaddx aadddd; do printf '%s' "$$v" >"$$t/b"; if run; then exit 1; fi; done; \
	printf 'aadd' >"$$t/b"; for v in aabbccdde aabbccddeex; do printf '%s' "$$v" >"$$t/a"; if run; then exit 1; fi; done; \
	echo 'PASS: skipped instant, missing bytes, excess samples and native length errors rejected'

DISPLAY_RATE ?= 100
DISPLAY_STREAMS ?= $(JOINT_RECORDS)
check-sparse-display: $(BUILD_DIR)/test_sparse $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/display.XXXXXX"); a=; b=; \
	trap 'for p in $$a $$b; do kill "$$p" 2>/dev/null || :; wait "$$p" 2>/dev/null || :; done; rm -rf "$$t"' EXIT; \
	mkfifo "$$t/full" "$$t/sparse"; for c in $(CLIPS); do \
	  n=300; bytes=6220800; case "$$c" in sample-10s) n=303;; sample-10s-2160p) bytes=24883200;; video|Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	  f="$(DISPLAY_STREAMS)/$${c}_$(DISPLAY_RATE).aaa"; test -s "$$f"; \
	  "$(BUILD_DIR)/aaa" decode "$$f" "$$t/full" 3 "$$t/native.pcm" 3>"$$t/full" & a=$$!; \
	  "$(BUILD_DIR)/aaa" decode "$$f" "$$t/sparse" 3 "$$t/sparse.pcm" --fps 2/3 3>"$$t/sparse" & b=$$!; \
	  "$<" "$$t/full" "$$t/sparse" "$$n" "$$bytes" 45; wait $$a; a=; wait $$b; b=; \
	  cmp "$$t/native.pcm" "$$t/sparse.pcm"; echo "PASS $$c $$n frames, every 45th instant and unchanged PCM"; \
	done

# Compare against an independent native decode ledger, even if the final
# display request happens before the end of the first packet group.
.PHONY: verify-display-audio test-display-audio
verify-display-audio: $(BUILD_DIR)/aaa
	@t=$$(mktemp -d "$(BUILD_DIR)/clocks.XXXXXX"); pid=; \
	trap 'if test -n "$$pid"; then kill "$$pid" 2>/dev/null || :; wait "$$pid" 2>/dev/null || :; fi; rm -rf "$$t"' EXIT; \
	mkfifo "$$t/view"; for c in $(CLIPS); do \
	  n=300; size=6220800; case "$$c" in \
	    video) pcm=1920000;; sample-10s) pcm=1802104; n=303;; sample-10s-2160p) pcm=882000; size=24883200;; \
	    Big_Buck_Bunny_1080_10s_5MB) pcm=0;; *) exit 1;; esac; \
	  f="$${c}_$(DISPLAY_RATE)"; src="$(DISPLAY_STREAMS)/$$f.aaa"; \
	  verify() { local digest; digest=$$(shasum -a 256 <"$$2" | cut -d' ' -f1); \
	    awk -v key="$$f.$$1" -v hash="$$digest" '$$2==key{if($$1!=hash)exit 1;m++}END{if(m!=1)exit 1}' "$(GALLERY)/outputs.sha256"; }; \
	  verify aaa "$$src"; for fps in 1/60 17/5; do \
	    "$(BUILD_DIR)/aaa" decode "$$src" "$$t/view" 3 "$$t/audio" --fps "$$fps" 3>"$$t/view" & pid=$$!; \
	    visual=$$(wc -c <"$$t/view"); wait "$$pid"; pid=; \
	    num=$${fps%/*}; den=$$((30*$${fps#*/})); count=$$(((n*num+den-1)/den)); \
	    test "$$visual" -eq "$$((size*count))"; test "$$(wc -c <"$$t/audio")" -eq "$$pcm"; verify pcm "$$t/audio"; rm "$$t/audio"; \
	    printf 'PASS\t%s\t%s\t%d\t%d\n' "$$f" "$$fps" "$$count" "$$pcm"; \
	  done; \
	done

test-display-audio: verify-display-audio
	@t=$$(mktemp -d "$(BUILD_DIR)/badclock.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk -v target="video_$(DISPLAY_RATE).pcm" '$$2==target{$$1="invalid"}{print}' "$(GALLERY)/outputs.sha256" >"$$t/outputs.sha256"; \
	if $(MAKE) -s --no-print-directory verify-display-audio GALLERY="$$t" CLIPS=video >"$$t/log" 2>&1; then exit 1; fi; \
	grep -q 'AAA12 decode: 1 frames' "$$t/log"; echo 'PASS: rejected incorrect independent sample hash'

# Build experiments outside the production graph. Keep joint coupling,
# synthesis, checkpoint loading and the complete rate loop in every run.
ABLATION_DIR ?= $(BUILD_DIR)/$@
.PHONY: isolate-centering
isolate-centering: CONTROL_MODULE := src/mlir/neural_av_ae.mlir
isolate-centering: CONTROL_SELECT :=
.PHONY: isolate-rgb
isolate-rgb: CONTROL_MODULE := src/mlir/neural_av_ae.mlir
isolate-rgb: CONTROL_SELECT := %out, %x
.PHONY: isolate-pcm
isolate-pcm: CONTROL_MODULE := src/mlir/neural_av_ae.mlir
isolate-pcm: CONTROL_SELECT := %x, %out
.PHONY: isolate-placement
isolate-placement: CONTROL_MODULE := src/llvm/codec.ll
isolate-placement: CONTROL_SELECT := shift

isolate-centering isolate-rgb isolate-pcm isolate-placement: check-checkpoint
	@set -eu; dir="$(ABLATION_DIR)"; module="$(CONTROL_MODULE)"; test -n "$$module"; \
	mkdir -p "$(BUILD_DIR)"; mkdir "$$dir"; cp -R src tests Makefile "$$dir/"; \
	mkdir "$$dir/build"; cp "$(GALLERY_WEIGHTS)" "$$dir/build/aaa10_weights.bin"; \
	ln -s "$$(cd "$(MEDIA)" && pwd)" "$$dir/build/test_media"; \
	awk -v select="$(CONTROL_SELECT)" ' \
	  select=="" && $$0=="    %measure = arith.andi %fit, %boost : i1" {print "    %measure = arith.constant false"; edits++; next} \
	  /^  func.func private @analysis_edge[(]/{inside=1} /^  }/{inside=0} \
	  inside && $$0=="      scf.yield %out : f32" && select!="" { \
	    print "      %chosen = arith.select %audio, "select" : f32"; \
	    print "      scf.yield %chosen : f32"; edits++;next} \
	  select=="shift" && $$0=="  %position = urem i64 %fidx, %interval" { \
	    print "  %moved = add i64 %interval, 5"; print "  %twice = mul i64 %interval, 2"; \
	    print "  %before = icmp ult i64 %fidx, %moved"; print "  %early = icmp ult i64 %fidx, %twice"; \
	    print "  %after_shift = sub i64 %fidx, %moved"; print "  %regular = urem i64 %fidx, %interval"; \
	    print "  %between = select i1 %early, i64 %after_shift, i64 %regular"; \
	    print "  %position = select i1 %before, i64 %fidx, i64 %between"; moved++; next} \
	  select=="shift" && $$0=="  %boundary_n = add i64 %base_frame, %interval" && moved==1 { \
	    print "  %ordinary_end = add i64 %base_frame, %interval"; \
	    print "  %second_end = select i1 %early, i64 %twice, i64 %ordinary_end"; \
	    print "  %boundary_n = select i1 %before, i64 %moved, i64 %second_end"; edits++; next} \
	  {print} END{if(edits!=1)exit 1}' "$$module" >"$$dir/$$module"; \
	diff -u -L "a/$$module" -L "b/$$module" "$$module" "$$dir/$$module" >"$$dir/change.patch" || test $$? = 1; \
	test -s "$$dir/change.patch"; \
	$(MAKE) -s --no-print-directory -C "$$dir" BUILD_DIR=build build; \
	echo "Diagnostic build in $$dir"

.PHONY: isolation-report
isolation-report: check-matrix compare-inputs
	@$(MAKE) -s --no-print-directory compare-quality REQUIRE_INPUTS=1
	@cd "$(GALLERY)"; awk -F '\t' 'BEGIN{OFS=FS;print "target","kbps","VMAF","NEG","RGB","SSIM","APSNR","dual_wins","dual_losses"} \
	  NR>1{r=$$2;n[r]++;for(i=3;i<=7;i++)s[r,i]+=$$i; \
	    if($$8!="NA"){s[r,8]+=$$8;a[r]++} w[r]+=($$4>0&&$$5>0);l[r]+=($$4<0&&$$5<0)} \
	  END{split("100 250 3000 10000",rates," ");for(j=1;j<=4;j++){r=rates[j];if(n[r]!=4||a[r]!=3)exit 1; \
	    print r,s[r,3]/4,s[r,4]/4,s[r,5]/4,s[r,6]/4,s[r,7]/4,s[r,8]/3,w[r],l[r]}}' deltas.tsv

.PHONY: placement-report test-placement
placement-report: compare-inputs
	@set -eu; a="$(BASELINE)"; b="$(GALLERY)"; t=$$(mktemp -d "$$b/move.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\ttarget\treset\tphase\tframes\tdelta_bytes\tdelta_vmaf\tdelta_neg\n' >"$$t/report"; \
	{ read -r header; while read -r c r k n rest; do \
	  for side in a b; do d="$${!side}"; \
	    awk -v c="$$c" -v r="$$r" -v n="$$n" '$$1==c&&$$2==r{if($$3!=i++||($$5!=0&&$$5!=1)||$$4<=0)exit 1;print $$3,$$4,$$5} \
	      END{if(i!=n)exit 1}' "$$d/packet-trace.tsv" >"$$t/trace"; \
	    awk -v n="$$n" 'function score(s){sub(/,$$/,"",s);if(s!~/^[0-9]+([.][0-9]+)?$$/||s+0>100)exit 1;return s+0} \
	      $$1=="\"frameNum\":"{if(active||$$2!~/^[0-9]+,$$/||$$2+0!=i)exit 1;active=1} \
	      $$1=="\"vmaf\":"&&active{if(active!=1)exit 1;v=score($$2);active=2} \
	      $$1=="\"neg\":"&&active{if(active!=2)exit 1;printf "%d %.9f %.9f\n",i++,v,score($$2);active=0} \
	      END{if(i!=n||active)exit 1}' "$$d/$${c}_$$r.json" >"$$t/quality"; \
	    paste "$$t/trace" "$$t/quality" >"$$t/$$side"; \
	  done; \
	  paste "$$t/a" "$$t/b" | awk -v c="$$c" -v r="$$r" -v n="$$n" 'BEGIN{OFS="\t";split("before delayed after",phase," ")} \
	    {i=NR-1;if(NF!=12||$$1!=i||$$4!=i||$$7!=i||$$10!=i||(!i&&!$$3))exit 1; \
	     if(i&&$$3&&!first)first=i; expected=$$3;if(first&&i==first)expected=0;if(first&&i==first+5)expected=1; \
	     if($$9!=expected)exit 1;j=!first?1:(i<first+5?2:3);count[j]++;bytes[j]+=$$8-$$2;v[j]+=$$11-$$5;neg[j]+=$$12-$$6} \
	    END{if(!first||NR!=n||count[2]!=5||!count[3])exit 1;for(j=1;j<=3;j++)print c,r,first,phase[j],count[j],bytes[j],v[j]/count[j],neg[j]/count[j]}' >>"$$t/report"; \
	done; } <"$$b/results.tsv"; mv "$$t/report" "$$b/placement.tsv"

test-placement: placement-report
	@t=$$(mktemp -d "$(BUILD_DIR)/refshift.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	cp "$(GALLERY)"/{results.tsv,inputs.tsv} "$$t/"; \
	for file in "$(abspath $(GALLERY))"/*.json; do ln -s "$$file" "$$t/"; done; \
	cp "$(GALLERY)/packet-trace.tsv" "$$t/"; $(MAKE) -s placement-report GALLERY="$$t"; \
	cmp "$$t/placement.tsv" "$(GALLERY)/placement.tsv"; \
	for line in 2 7; do \
	  awk -v i=$$line 'NR==i{$$5=1-$$5}{print}' "$(GALLERY)/packet-trace.tsv" >"$$t/packet-trace.tsv"; \
	  if $(MAKE) -s placement-report GALLERY="$$t" >"$$t/log" 2>&1; then exit 1; fi; \
	  cmp "$$t/placement.tsv" "$(GALLERY)/placement.tsv"; done; \
	cp "$(GALLERY)/packet-trace.tsv" "$$t/"; f=$$(awk 'NR==2{print $$1"_"$$2".json"}' "$$t/results.tsv"); \
	rm "$$t/$$f"; awk '/"neg":/&&!bad{bad=1;$$2="NaN"}{print}' "$(GALLERY)/$$f" >"$$t/$$f"; \
	if $(MAKE) -s placement-report GALLERY="$$t" >"$$t/log" 2>&1; then exit 1; fi; \
	cmp "$$t/placement.tsv" "$(GALLERY)/placement.tsv"; \
	echo 'PASS: first reference, extra reset and invalid NEG rejected without replacing report'

$(BUILD_DIR)/coupling_vjp: tests/check_vjp.ll tests/coupling_vjp.mlir tests/joint_replay.ll tests/continuous.mlir src/mlir/neural_av_ae.mlir $(BUILD_DIR)/mlir_nash_adapt.o
	@set -euo pipefail; \
	{ sed '$$d' src/mlir/neural_av_ae.mlir; cat tests/continuous.mlir tests/coupling_vjp.mlir; echo '}'; } | \
	  $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	  $(OPT) -mtriple=$(TARGET_TRIPLE) $(SYNTH_OPT) | $(LLC) $(LLC_FLAGS) -o "$@.kernel.o"; \
	{ awk '/^  call void @exposure/{skip=1;print "  %verified = call i1 @verify_coupling(ptr %v,ptr @weights,ptr %coded)"; \
	    print "  br i1 %verified,label %step,label %bad";count++} /^step:/{skip=0} !skip{print} END{if(count!=1)exit 1}' tests/joint_replay.ll; cat "$<"; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" "$@.kernel.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: test-coupling-vjp
test-coupling-vjp: $(BUILD_DIR)/coupling_vjp
	@set -euo pipefail; d="$(JOINT_RECORDS)"; \
	for r in $(COST_RATES); do for c in $(CLIPS); do \
	  f="$$d/$${c}_$$r.bin"; n=300; case "$$c" in sample-10s) n=303;; Big_Buck_Bunny_1080_10s_5MB) test ! -s "$$f"; continue;; esac; \
	  "$<" <"$$f" | awk -v n=$$n -v c=$$c -v r=$$r 'NF!=4 || $$4!=1{bad++} {m+=$$1;if($$2>a)a=$$2;if($$3>b)b=$$3} \
	    END{printf "%s\t%d\t%d\t%d\t%.9g\t%.9g\n",c,r,NR*100,m,a,b;if(bad||NR!=n||m<90*n)exit 1}'; \
	done; done

# Compile continuous forward slices directly from the current source.
# Instrumentation and reverse routines stay outside the deployed decoder.
EDGE_MODEL = src/mlir/neural_av_ae.mlir
$(BUILD_DIR)/pcm_vjp: EDGE_INPUTS := 6
$(BUILD_DIR)/pcm_vjp: EDGE_OUTPUTS := 4
$(BUILD_DIR)/pcm_vjp: tests/pcm_vjp.mlir

$(BUILD_DIR)/modulation_vjp: EDGE_INPUTS := 10
$(BUILD_DIR)/modulation_vjp: EDGE_OUTPUTS := 4
$(BUILD_DIR)/modulation_vjp: tests/modulation_vjp.mlir

$(BUILD_DIR)/rgb_vjp: EDGE_INPUTS := 6
$(BUILD_DIR)/rgb_vjp: EDGE_OUTPUTS := 12
$(BUILD_DIR)/rgb_vjp: tests/rgb_vjp.mlir

$(BUILD_DIR)/%_vjp: tests/%_vjp.mlir tests/edge_gradients.mlir tests/edge_gradients.ll $(EDGE_MODEL) $(BUILD_DIR)/mlir_nash_adapt.o Makefile
	@set -euo pipefail; s="$(EDGE_MODEL)"; \
	t=$$(mktemp -d "$(BUILD_DIR)/backward.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed -n '/func.func private @audio_synthesis(/,/^  }/p' "$$s" >"$$t/audio"; \
	sed -n '/^    %c0 = arith.constant 0 : index/,/^    %c2228 = arith.constant 2228 : index/p' "$$t/audio" >"$$t/constants"; \
	sed -n '/Audio Dec MLP/,/^        %l0 = memref.load %out4/{ /%l0 = memref.load %out4/!p; }' "$$t/audio" >"$$t/pcm"; \
	sed -n '/V->A Cross-Modal FiLM (6 -> 4)/,/^    }/p' "$$s" >"$$t/film"; \
	sed -n '/%abs6 = math.absf %logits/,/%result = arith.divf %logits/p; /%green = vector.shuffle %logits/,/%vpred = arith.divf %vlogit/p' "$$s" >"$$t/rgb"; \
	sed -n '/%abs = math.absf %result : vector<6xf32>/,/%der = arith.mulf %d, %d : vector<6xf32>/p; /%[uv]den2 = arith.mulf/p; /%greenDelta = arith.mulf/,/%delta = vector.insert %vmeanGrad/p' "$$s" >"$$t/back"; \
	{ sed '$$d' "$$s"; sed -e "/INSERT PCM CONSTANTS/r $$t/constants" -e "/INSERT PCM FORWARD/r $$t/pcm" -e "/INSERT MODULATION/r $$t/film" -e "/INSERT RGB MAP/r $$t/rgb" -e "/INSERT RGB BACKWARD/r $$t/back" "$<"; cat tests/edge_gradients.mlir; echo '}'; } | \
	  $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/kernel.o"; \
	sed -e 's/declare i64 @inputs()/define i64 @inputs() { ret i64 $(EDGE_INPUTS) }/' \
	  -e 's/declare i64 @outputs()/define i64 @outputs() { ret i64 $(EDGE_OUTPUTS) }/' tests/edge_gradients.ll | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" "$$t/kernel.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: test-pcm-vjp test-modulation-vjp test-rgb-bias
test-rgb-bias: $(BUILD_DIR)/rgb_vjp
test-rgb-bias: VJP_CLIPS := $(CLIPS)
VJP_CLIPS ?= video sample-10s sample-10s-2160p
test-modulation-vjp: $(BUILD_DIR)/modulation_vjp
test-pcm-vjp: $(BUILD_DIR)/pcm_vjp
test-pcm-vjp test-modulation-vjp test-rgb-bias:
	@set -euo pipefail; for r in $(COST_RATES); do for c in $(VJP_CLIPS); do \
	  f="$(JOINT_RECORDS)/$${c}_$$r.aaa"; printf '%s\t%s\t' "$$c" "$$r"; \
	  dd if="$$f" bs=32 skip=1 count=512 2>/dev/null | "$<"; \
	done; done; if "$<" </dev/null; then exit 1; fi

# Exercise identity through the scheduler even though the normal CLI
# dispatches identical requests straight to the native decoder.
$(BUILD_DIR)/scheduled: src/llvm/codec.ll $(LLVM_OBJS) $(MLIR_OBJS) Makefile
	@set -euo pipefail; \
	awk '$$0=="  %custom = xor i1 %same, true"{print "  %custom = or i1 %same, true";n++;next}{print}END{if(n!=1)exit 1}' "$<" | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(filter-out $(BUILD_DIR)/llvm_codec.o,$(LLVM_OBJS)) $(MLIR_OBJS) $(LINK_FLAGS) -o "$@"

IDENTITY_RATES ?= 100
.PHONY: test-identity-schedule
test-identity-schedule: $(BUILD_DIR)/scheduled $(BUILD_DIR)/aaa
	@set -euo pipefail; t=$$(mktemp -d "$(SAMPLING_ROOT)/identity.XXXXXX"); a=; b=; p=; \
	trap 'for pid in $$a $$b $$p; do kill "$$pid" 2>/dev/null || :; wait "$$pid" 2>/dev/null || :; done; rm -rf "$$t"' EXIT; \
	mkfifo "$$t/native" "$$t/query" "$$t/check"; \
	for r in $(IDENTITY_RATES); do for c in $(CLIPS); do \
	  w=1920; h=1080; n=300; case "$$c" in sample-10s-2160p) w=3840;h=2160;pcm=882000;; \
	    sample-10s) n=303;pcm=1802104;; video) pcm=1920000;; Big_Buck_Bunny_1080_10s_5MB) pcm=0;; *) exit 1;; esac; \
	  f="$(JOINT_RECORDS)/$${c}_$$r.aaa"; test -s "$$f"; \
	  (tee "$$t/check" <"$$t/native" | wc -c >"$$t/bytes") & p=$$!; \
	  "$(BUILD_DIR)/aaa" decode "$$f" "$$t/native" 3 "$$t/a.pcm" 3>"$$t/native" & a=$$!; \
	  "$<" decode "$$f" "$$t/query" 3 "$$t/b.pcm" --width $$w --height $$h --fps 30000/1000 3>"$$t/query" & b=$$!; \
	  cmp "$$t/check" "$$t/query"; wait "$$a"; a=; wait "$$b"; b=; wait "$$p"; p=; \
	  test "$$(cat "$$t/bytes")" -eq $$((n*w*h*3)); cmp "$$t/a.pcm" "$$t/b.pcm"; \
	  test "$$(wc -c <"$$t/a.pcm")" -eq "$$pcm"; \
	  echo "PASS $$c $$r $$n frames $$((n*w*h*3)) RGB bytes $$pcm PCM bytes"; \
	done; done

.PHONY: test-center-backward
test-center-backward: tests/check_center.ll tests/center_vjp.mlir $(EDGE_MODEL) $(BUILD_DIR)/mlir_nash_adapt.o
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/center.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	{ sed '$$d' $(EDGE_MODEL); cat tests/center_vjp.mlir; echo '}'; } | \
	  $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/kernel.o"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$$t/main.o"; \
	$(LINKER) "$$t/main.o" "$$t/kernel.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$$t/check"; "$$t/check"

$(BUILD_DIR)/frame_latents: tests/frame_latents.ll $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/mlir_nash_adapt.o
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

FRAME_INDEX ?= $(BUILD_DIR)/frame-index
.PHONY: index-latents test-latent-index
index-latents: $(BUILD_DIR)/frame_latents check-checkpoint
	@set -euo pipefail; d="$(FRAME_INDEX)"; mkdir "$$d"; \
	for c in $(CLIPS); do \
	  w=1920; h=1080; n=300; case "$$c" in sample-10s-2160p) w=3840;h=2160;; \
	    sample-10s) n=303;; video|Big_Buck_Bunny_1080_10s_5MB) :;; *) exit 1;; esac; \
	  cat "$(GALLERY_WEIGHTS)" "$(MEDIA)/$$c.gbr" | "$<" $$w $$h >"$$d/$$c.tsv"; \
	  awk -v n=$$n 'NF!=8 || $$1!=NR-1 || length($$2)!=16 || /nan|inf/{bad++}END{if(bad||NR!=n)exit 1}' "$$d/$$c.tsv"; \
	  awk '{key="k"$$2;if(key in seen)print seen[key],$$1;else seen[key]=$$1}' "$$d/$$c.tsv" >"$$d/$$c.pairs"; \
	  bytes=$$((w*h*3)); : >"$$d/$$c.matches"; while read -r a b; do \
	    for i in $a $b; do dd if="$(MEDIA)/$c.gbr" bs=$bytes skip=$i count=1 of="$d/$i.rgb" 2>/dev/null; test "$(wc -c <"$d/$i.rgb")" -eq "$bytes"; done; \
	    cmp "$d/$a.rgb" "$d/$b.rgb" || { echo "Alias $$c $$a $$b" >&2; exit 1; }; \
	    rm "$d/$a.rgb" "$d/$b.rgb"; echo "$a $b" >>"$$d/$$c.matches"; \
	  done <"$$d/$$c.pairs"; echo "$$c $$n $$(wc -l <"$$d/$$c.matches")"; \
	done; \
	$(INPUT_MAKE) input-revisions GALLERY="$$d" GALLERY_WEIGHTS="$(abspath $(GALLERY_WEIGHTS))"

test-latent-index: $(BUILD_DIR)/frame_latents check-checkpoint
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/latent.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	dd if=/dev/zero bs=768 count=3 of="$$t/test" 2>/dev/null; printf '\377' | dd of="$$t/test" bs=1 seek=900 conv=notrunc 2>/dev/null; \
	cat "$(GALLERY_WEIGHTS)" "$$t/test" | "$<" 16 16 | awk 'NR==1{a=$$2}NR==2{b=$$2}END{if(NR!=3||a==b||a!=$$2)exit 1}'; \
	if { cat "$(GALLERY_WEIGHTS)" "$$t/test";printf x; } | "$<" 16 16 >/dev/null; then exit 1; fi; \
	echo 'PASS: nonadjacent repeat, changed content, rejected partial frame'

$(BUILD_DIR)/near_runs: tests/near_runs.ll
	@mkdir -p "$(BUILD_DIR)"
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: split-neighbors test-neighbors
split-neighbors: $(BUILD_DIR)/near_runs
	@set -euo pipefail; export LC_ALL=C; d="$(FRAME_INDEX)"; \
	t=$$(mktemp -d "$(BUILD_DIR)/neighbors.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) --no-print-directory -s source-splits GALLERY="$$d" SPLIT_REPORT="$$t/roles"; \
	tail -n +2 "$$t/roles" >"$$t/list"; \
	while read -r role clip rest; do \
	  n=300; if test "$$clip" = sample-10s; then n=303; fi; \
	  awk -F '\t' -v n=$$n 'NF!=8 || $$1!=NR-1{bad++} END{if(bad||NR!=n)exit 1}' "$$d/$$clip.tsv"; \
	  cut -f3-8 "$$d/$$clip.tsv" >"$$t/$$clip.data"; \
	done <"$$t/list"; \
	printf 'source_a\tsource_b\tstart_a\tstart_b\tframes\tmax_rms\n'; pairs=0; \
	while read -r a x rest; do while read -r b y rest; do \
	  if [[ "$$a" = "$$b" || "$$x" > "$$y" ]]; then continue; fi; \
	  f="$$t/$$x.data"; g="$$t/$$y.data"; \
	  cat "$$f" "$$g" | "$<" "$$(wc -l <"$$f")" "$$(wc -l <"$$g")" | awk -v a="$$x" -v b="$$y" '{print a"\t"b"\t"$$0}'; \
	  pairs=$$((pairs+1)); \
	done <"$$t/list"; done <"$$t/list"; test "$$pairs" -gt 0; echo "Checked $$pairs cross split pairs" >&2

test-neighbors: $(BUILD_DIR)/near_runs
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/runs.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{for(i=0;i<20;i++)print i/32,0,0,0,0,0; for(i=3;i<20;i++)print i/32,0,0.001,0,0,i==11?0.2:0}' >"$$t/data"; \
	"$<" 20 17 <"$$t/data" | awk 'NR==1&&$$1==3&&$$2==0&&$$3==8&&$$4>0{a++}NR==2&&$$1==12&&$$2==9&&$$3==8{b++}END{if(NR!=2||!a||!b)exit 1}'; \
	if "$<" 20 16 <"$$t/data" || "$<" 20 18 <"$$t/data"; then exit 1; fi; \
	echo 'PASS: shifted copies, one discontinuity, terminal flush and row counts'

$(BUILD_DIR)/relax.o: tests/relax.mlir
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	{ echo 'module {'; cat "$<"; echo '}'; } | $(MLIR_OPT) $(MLIR_PASSES) | \
	  $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@"

.PHONY: test-zone-slopes
test-zone-slopes: tests/check_relax.ll $(BUILD_DIR)/relax.o
	@set -euo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$(BUILD_DIR)/check_relax.o"; \
	$(LINKER) "$(BUILD_DIR)/check_relax.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$(BUILD_DIR)/check_relax"; \
	$(BUILD_DIR)/check_relax; echo 'PASS: both derivatives at ten S2 residual and step pairs'

.PHONY: test-quant-convergence
test-quant-convergence: tests/check_convergence.ll $(BUILD_DIR)/relax.o $(EDGE_MODEL)
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/convergence.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed -n '/func.func @aaa10_gru_enc_s2(/,/^  }/p' $(EDGE_MODEL) >"$$t/layer"; \
	{ echo 'module { func.func @hard(%sc: f32) -> f32 {'; \
	  grep -E '^    %(f0 |f05 |fn05 |fminq |fmaxq )' "$$t/layer"; \
	  sed -n '/%c1f = arith.maximumf %sc, %fminq/,/%qi32 = arith.fptosi %rn/p' "$$t/layer"; \
	  echo '%qf = arith.sitofp %qi32 : i32 to f32'; echo 'return %qf : f32';echo '} }'; } | \
	  $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/hard.o"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" "$$t/hard.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$$t/test"; "$$t/test"

.PHONY: test-channel-gradients
test-channel-gradients: tests/check_channels.ll $(EDGE_MODEL) $(BUILD_DIR)/mlir_nash_adapt.o
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/channels.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed -e '/^module {/a\  func.func private @record_channels(index,f32,f32,f32,f32)' \
	  -e '/%f0_i = arith.addi %t8, %k2 : index/a\        func.call @record_channels(%f0_i,%l0,%l1,%r0,%r1) : (index,f32,f32,f32,f32) -> ()' \
	  $(EDGE_MODEL) >"$$t/model.mlir"; test "$$(grep -c 'func.call @record_channels' "$$t/model.mlir")" = 1; \
	$(MLIR_OPT) "$$t/model.mlir" $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/kernel.o"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" "$$t/kernel.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$$t/test"; \
	for r in $(COST_RATES); do for c in video sample-10s sample-10s-2160p; do \
	  printf '%s\t%s\t' "$$c" "$$r"; dd if="$(JOINT_RECORDS)/$${c}_$$r.aaa" bs=32 skip=1 count=512 2>/dev/null | "$$t/test"; \
	done; done

$(BUILD_DIR)/joint_precision: tests/joint_precision.ll tests/joint_replay.ll $(BUILD_DIR)/joint_replay Makefile
	@set -euo pipefail; \
	{ awk '/^  br label %lane$$/ && !found{found=1;skip=1; \
	    print "  %halfok = call i1 @joint_precision(ptr %v,ptr %a,ptr @weights,ptr %q,ptr %h,ptr %target,i1 false)"; \
	    print "  %bfok = call i1 @joint_precision(ptr %v,ptr %a,ptr @weights,ptr %q,ptr %h,ptr %target,i1 true)"; \
	    print "  %valid_precision = and i1 %halfok,%bfok";print "  br i1 %valid_precision,label %step,label %bad"} \
	    /^step:/{skip=0} !skip{print}END{if(!found)exit 1}' tests/joint_replay.ll; cat "$<"; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/joint_replay.kernel.o $(BUILD_DIR)/mlir_nash_adapt.o $(LINK_FLAGS) -o "$@"

.PHONY: joint-precision
joint-precision: $(BUILD_DIR)/joint_precision
	@set -euo pipefail; export LC_ALL=C; \
	printf 'clip\ttarget\tstorage\tcoordinates\tchanges\tbase_rms\trecoded_rms\tpeak_fixed\n'; \
	for r in $(COST_RATES); do for c in $(VJP_CLIPS); do \
	  n=300; if test "$$c" = sample-10s; then n=303; fi; \
	  "$<" <"$(JOINT_RECORDS)/$${c}_$$r.bin" | awk -v c="$$c" -v r=$$r -v n=$$n ' \
	    NF!=5 || $$1!=(NR-1)%2 || $$2>10 || $$2<0{bad++} {i=$$1; k[i]+=$$2; a[i]+=$$3; b[i]+=$$4;if($$5>p[i])p[i]=$$5} \
	    END{if(bad||NR!=2*n||a[0]!=a[1])exit 1;for(i=0;i<2;i++)printf "%s\t%d\t%s\t%d\t%d\t%.10g\t%.10g\t%.10g\n",c,r,i?"bf16":"fp16",10*n,k[i],sqrt(a[i]/(10*n)),sqrt(b[i]/(10*n)),p[i]}'; \
	done; done

$(BUILD_DIR)/cuts: tests/cuts.ll tests/trajectory.ll
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; cat tests/trajectory.ll "$<" | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: joint-cuts test-joint-cuts
joint-cuts: $(BUILD_DIR)/cuts $(BUILD_DIR)/joint_replay
	@set -euo pipefail; for r in $(COST_RATES); do for c in $(VJP_CLIPS); do \
	  f="$(JOINT_RECORDS)/$${c}_$$r.bin"; n=300; if test "$$c" = sample-10s; then n=303; fi; \
	  test "$$(wc -c <"$$f")" -eq $$((n*1548)); $(BUILD_DIR)/joint_replay <"$$f" >/dev/null; \
	  "$<" <"$$f" | awk -v c="$$c" -v r=$$r '{print c"\t"r"\t"$$0}END{if(!NR)print c"\t"r"\tNA"}'; \
	done; done

test-joint-cuts: $(BUILD_DIR)/cuts tests/cut_fixture.ll
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/cuts.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	$(OPT) $(OPT_FLAGS) tests/cut_fixture.ll | $(LLC) $(LLC_FLAGS) -o "$$t/probe.o"; \
	$(LINKER) "$$t/probe.o" $(LINK_FLAGS) -o "$$t/probe"; "$$t/probe" >"$$t/data"; \
	"$<" <"$$t/data" | awk 'NR!=1||$$1!=16||$$2<=0.015625||$$3!=0{bad++}END{if(bad||NR!=1)exit 1}'; \
	if head -c 15000 "$$t/data" | "$<"; then exit 1; fi; \
	echo 'PASS: synchronized change, isolated transient, gradual motion and incomplete record'

# Each constituent is independently validated. Rebase the restarted frame
# counter only in this joined test so the detector cannot see the boundary.
.PHONY: test-cut-joins
test-cut-joins: VJP_CLIPS := video sample-10s sample-10s-2160p
test-cut-joins: joint-cuts
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/joined.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	{ sed 's/%sequence = icmp eq i64 %frame,%i/%j1 = icmp uge i64 %i,300\n  %j2 = icmp uge i64 %i,603\n  %j3 = icmp uge i64 %i,903\n  %b1 = select i1 %j1,i64 300,i64 0\n  %b2 = select i1 %j2,i64 603,i64 %b1\n  %base = select i1 %j3,i64 903,i64 %b2\n  %relative = sub i64 %i,%base\n  %sequence = icmp eq i64 %frame,%relative/' tests/trajectory.ll; cat tests/cuts.ll; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/join.o"; \
	$(LINKER) "$$t/join.o" $(LINK_FLAGS) -o "$$t/join"; \
	for r in $(COST_RATES); do \
	  cat "$(JOINT_RECORDS)/"{video,sample-10s,sample-10s-2160p,video}_$$r.bin | "$$t/join" | \
	    awk -v r=$$r '{print "join",r,$$0;if($$1==300||$$1==603||$$1==903)hits++}END{if(hits<2)exit 1}'; \
	done

$(BUILD_DIR)/diverse: tests/diverse.ll tests/trajectory.ll
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; cat tests/trajectory.ll "$<" | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

SUPERVISION_DIR ?= $(BUILD_DIR)/supervision
.PHONY: select-supervision
select-supervision: $(BUILD_DIR)/diverse $(BUILD_DIR)/joint_replay
	@set -euo pipefail; export LC_ALL=C; test -n "$(strip $(TRAIN_CLIPS))"; d="$(SUPERVISION_DIR)"; mkdir "$$d"; \
	for r in $(COST_RATES); do for c in $(TRAIN_CLIPS); do \
	  case "$$c" in sample-10s) n=303;; video|sample-10s-2160p) n=300;; *) exit 1;; esac; \
	  stem=$${c}_$$r; f="$(JOINT_RECORDS)/$$stem.bin"; test "$$(wc -c <"$$f")" -eq $$((n*1548)); \
	  $(BUILD_DIR)/joint_replay <"$$f" >"$$d/data"; "$<" <"$$f" >"$$d/$$stem.tsv"; \
	  awk -v n=$$n -v tag="$$stem" 'NR==FNR{v[$$1,$$2]=$$3;next} \
	    {if($$1!=FNR||$$2!=expected||used[$$2]++||$$2>=n||$$2<0)exit 1; \
	     peak=0;for(i=0;i<n;i++){d=0;for(j=0;j<10;j++){x=v[i,j]-v[$$2,j];d+=x*x} \
	       if(FNR==1||d<m[i])m[i]=d; if(m[i]>peak){peak=m[i];expected=i}} \
	     e=$$3-sqrt(peak);if(e>1e-5||e< -1e-5)exit 1;if(FNR==1)initial=$$3} \
	    END{if(FNR>16||FNR<1||(FNR<16&&peak>0))exit 1; print tag,FNR,initial,sqrt(peak)}' "$$d/data" "$$d/$$stem.tsv"; \
	done; done; rm "$$d/data"

.PHONY: test-replay-retention
test-replay-retention: $(BUILD_DIR)/without_rgb
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/retention.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	run() { $(MAKE) -s --no-print-directory replay-rgb-edges EDGE_DIR="$$t" EDGE_RATES=100 CLIPS=video "$$@"; }; \
	if run VMAF_MODELS=version=invalid >"$$t/failure" 2>&1; then exit 1; fi; \
	test -s "$$t/video_100.metrics"; grep -qi 'invalid' "$$t/video_100.metrics"; \
	test ! -e "$$t/video_100.json"; test -z "$$(find "$$t" -type p -print)"; \
	run; test ! -e "$$t/video_100.metrics"; test -s "$$t/video_100.json"; \
	test "$$(wc -l <"$$t/video_100.psnr")" -eq 300; test "$$(wc -l <"$$t/video_100.ssim")" -eq 300; \
	test -z "$$(find "$$t" -mindepth 1 -type d -print)"; echo 'PASS: retained failure, verified complete replay, cleared stale metrics'

$(BUILD_DIR)/risk.o: tests/risk.mlir
	@mkdir -p "$(BUILD_DIR)"
	@$(MLIR_OPT) "$<" $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/forecast_error: tests/forecast_error.ll
$(BUILD_DIR)/forecast_error: RISK_CALL := @forecast_error(i64 %frame,i32 %i,i32 %kind,float %value,float %x_actual)
$(BUILD_DIR)/bin_risk: tests/bin_risk.ll
$(BUILD_DIR)/bin_risk: RISK_CALL := @bin_risk(i64 %frame,i32 %i,float %x_coded,float %t,float %r,float %x_actual)
$(BUILD_DIR)/forecast_error $(BUILD_DIR)/bin_risk: tests/joint_replay.ll $(BUILD_DIR)/joint_replay $(BUILD_DIR)/risk.o Makefile
	@set -euo pipefail; \
	{ awk '/^  call i32 .*@printf[(]ptr @fmt,/{ \
	    print "  %valid_risk = call i1 $(RISK_CALL)"; \
	    print "  br i1 %valid_risk,label %again,label %bad";print "again:";n++;next} \
	    {sub(/%inc,%emit/,"%inc,%again");print}END{if(n!=1)exit 1}' tests/joint_replay.ll; cat tests/$(@F).ll; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/joint_replay.kernel.o $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/risk.o $(LINK_FLAGS) -o "$@"

RISK_DIR ?= $(BUILD_DIR)/forecast-risk
.PHONY: forecast-risk
forecast-risk: $(BUILD_DIR)/forecast_error
	@set -euo pipefail; export LC_ALL=C; d="$(RISK_DIR)"; mkdir "$$d"; \
	printf 'clip\ttarget\tlane\tcount\tforecast\tobserved\trmse\tfixed_rmse\tdelayed_rmse\n'; \
	for r in $(COST_RATES); do for c in $(VJP_CLIPS); do \
	  n=300; if test "$$c" = sample-10s; then n=303; fi; f=$${c}_$$r; p="$(JOINT_RECORDS)/$$f"; \
	  expected=$$(awk -v f="$$f.aaa" '$$2==f{print $$1}' "$(GALLERY)/outputs.sha256"); \
	  test "$$(shasum -a 256 <"$$p.aaa" | cut -d' ' -f1)" = "$$expected"; \
	  keys=$$(awk -v c=$$c -v r=$$r -v n=$$n '$$1==c&&$$2==r{if($$3!=i++||$$5!~/^[01]$$/)exit 1;printf "%s",$$5}END{if(i!=n)exit 1}' "$(GALLERY)/packet-trace.tsv"); \
	  AAA_TRACE_KEYS="$$keys" "$<" <"$$p.bin" >"$$d/$$f.tsv"; \
	  awk -v c=$$c -v r=$$r -v keys="$$keys" 'BEGIN{OFS="\t";m=gsub(/0/,"0",keys)} \
	    NF!=5 || $$2!=(NR-1)%10 || substr(keys,$$1+1,1)!="0"{bad++} \
	    {i=$$2;if(substr(keys,$$1,1)=="1"&&($$3!=0.015625||$$5!=0))bad++; \
	     p[i]+=$$3;v[i]+=$$4;a[i]+=($$3-$$4)^2;b[i]+=(0.015625-$$4)^2;h[i]+=($$5-$$4)^2} \
	    END{if(!m||bad||NR!=10*m)exit 1;for(i=0;i<10;i++)print c,r,i,m,p[i]/m,v[i]/m,sqrt(a[i]/m),sqrt(b[i]/m),sqrt(h[i]/m)}' "$$d/$$f.tsv"; \
	done; done

BIN_RISK_DIR ?= $(BUILD_DIR)/bin-risk
.PHONY: bin-risk
bin-risk: $(BUILD_DIR)/bin_risk
	@set -euo pipefail; export LC_ALL=C; d="$(BIN_RISK_DIR)"; mkdir "$$d"; \
	printf 'clip\ttarget\tquarter\tcount\tplain_rmse\tplain_blind\trefined_rmse\trefined_blind\n'; \
	for r in $(COST_RATES); do for c in $(VJP_CLIPS); do \
	  n=300; if test "$$c" = sample-10s; then n=303; fi; f=$${c}_$$r; \
	  "$<" <"$(JOINT_RECORDS)/$$f.bin" >"$$d/$$f.tsv"; \
	  awk -v c=$$c -v r=$$r -v n=$$n 'BEGIN{OFS="\t"} \
	    NF!=9||$$1!=int((NR-1)/10)||$$2!=(NR-1)%10||$$3< -0.5||$$3>0.5{bad++} \
	    $$1==0&&($$5!=1/256||$$6!=1/256||$$8!=1/256||$$9!=1/256){bad++} \
	    {i=int(($$3+0.5)*4);if(i==4)i=3;k[i]++;a[i]+=($$4-$$5)^2;b[i]+=($$4-$$6)^2; \
	     p[i]+=($$7-$$8)^2;q[i]+=($$7-$$9)^2} \
	    END{if(bad||NR!=10*n)exit 1;for(i=0;i<4;i++){if(!k[i])exit 1; \
	      print c,r,i,k[i],sqrt(a[i]/k[i]),sqrt(b[i]/k[i]),sqrt(p[i]/k[i]),sqrt(q[i]/k[i])}}' "$$d/$$f.tsv"; \
	done; done

# Only perturb the knot update, leaving the history time constant fixed.
# Candidate range streams are private to each replay executable.
SENSITIVITY_REPORT ?= $(BUILD_DIR)/sensitivity.tsv
.PHONY: entropy-sensitivity
entropy-sensitivity: $(BUILD_DIR)/prior_replay tests/prior.mlir
	@set -euo pipefail; export LC_ALL=C; \
	t=$$(mktemp -d "$(BUILD_DIR)/sensitivity.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for kind in nominal slow fast; do \
	  exe="$<"; if test "$$kind" != nominal; then \
	    rate=0.109375; if test "$$kind" = fast; then rate=0.140625; fi; \
	    awk -v v="$$rate" '/%d = arith.mulf %rate, %diff : f32/{print "      %eta = arith.constant "v" : f32";sub(/%rate,/,"%eta,");n++}{print}END{if(n!=1)exit 1}' tests/prior.mlir | \
	      $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/prior.o"; \
	    exe="$$t/$$kind.bin"; $(LINKER) "$<.o" "$<.tensor.o" "$<.bits.o" "$<.reader.o" "$$t/prior.o" \
	      $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/entropy_model.o $(LINK_FLAGS) -o "$$exe"; \
	  fi; \
	  $(MAKE) --no-print-directory -s test-prior PRIOR_REPLAY="$$exe" PRIOR_MODE=pack GALLERY="$(JOINT_RECORDS)" COST_DIR="$$t/$$kind" >"$$t/$$kind.log"; \
	done; \
	paste "$$t/nominal/prior.tsv" "$$t/slow/prior.tsv" "$$t/fast/prior.tsv" | \
	  awk 'BEGIN{OFS="\t"; print "clip","target","frames","original","nominal","slow","fast","span_bytes","curvature_bytes"} \
	    NR>1{if(NF!=21)exit 1;for(i=1;i<=5;i++)if($$i!=$$(i+7)||$$i!=$$(i+14))exit 1; \
	      print $$1,$$2,$$3,$$4,$$7,$$14,$$21,$$21-$$14,$$21+$$14-2*$$7}END{if(NR<2)exit 1}' >"$$t/out"; \
	mv "$$t/out" "$(SENSITIVITY_REPORT)"; cat "$(SENSITIVITY_REPORT)"

# Diagnostic native decoder with separate machine readable stderr.
$(BUILD_DIR)/aaa_query: src/llvm/codec.ll tests/query_request.ll tests/query_clock.ll tests/query_limit.ll $(EDGE_OBJS) Makefile
	@set -euo pipefail; \
	sed -n '/^  %wplus = add i64 %dw, 7$$/,/^  %alloc = select i1 %custom, i64 %sumsize, i64 1$$/p' "$<" >"$@.sizes"; \
	{ awk -v sizes="$@.sizes" '/^  %wplus = add i64 %dw, 7$$/,/^  %alloc = select i1 %custom, i64 %sumsize, i64 1$$/{next} \
	    /^create_out:$$/{print;while((getline l <sizes)>0)print l; \
	      print "  %affordable = call i1 @query_budget(i64 %alloc,i1 %custom)\n  br i1 %affordable, label %accepted, label %fail_in\naccepted:"; \
	      print "  call void @request_info(i64 %w64,i64 %h64,i64 %f64,i64 %width,i64 %height,i64 %fps,i64 %fps_den,i64 %dw,i64 %dh,i64 %rate,i64 %alloc,i1 %custom)";n++;next} \
	    /call void @aaa_tp_run.*@field_grid, ptr %job/{print "  %tq0 = call double @aaa_now_sec()";print;print "  %tq1 = call double @aaa_now_sec()";g++;next} \
	    /call void @aaa_tp_run.*@field_synth, ptr %job/{print;print "  %tq2 = call double @aaa_now_sec()"; \
	      print "  call void @query_times_emit(i64 %fidx,i64 %k,i64 %fraction,i64 %rate,double %tq0,double %tq1,double %tq2)";s++;next} \
	    {print}END{if(n!=1||g!=1||s!=1)exit 1}' "$<"; cat tests/query_request.ll tests/query_clock.ll tests/query_limit.ll; } >"$@.ll"; \
	$(OPT) $(OPT_FLAGS) "$@.ll" | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(EDGE_OBJS) $(LINK_FLAGS) -o "$@"

.PHONY: test-query-request
test-query-request: $(BUILD_DIR)/aaa_query
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/request.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	"$<" decode "$(JOINT_RECORDS)/video_100.aaa" /dev/null 3 "$$t/video_100.pcm" --width 1282 --fps 17/5 2>"$$t/request"; \
	grep "^AAA_REQUEST" "$$t/request"; awk -F '\t' '$$1=="AAA_REQUEST"{n++;if(NF!=13||$$2!=1920||$$3!=1080||$$4!=30||$$5!=1282||$$6!=0||$$7!=17||$$8!=5||$$9!=1282||$$10!=1080||$$11!=17||$$12!=161*135*392+240*135*24||$$13!=1)exit 1}END{if(n!=1)exit 1}' "$$t/request"; \
	grep 'video_100.pcm$$' "$(GALLERY)/outputs.sha256" >"$$t/hash"; (cd "$$t"; shasum -a 256 -c hash)


.PHONY: query-cost
query-cost: $(BUILD_DIR)/aaa_query
	@set -euo pipefail; export LC_ALL=C; \
	d="$(BUILD_DIR)/query-cost"; mkdir -p "$$d"; \
	for c in sample-10s-2160p video sample-10s Big_Buck_Bunny_1080_10s_5MB; do \
	  f=$$c"_100"; n=300; if test "$$c" = sample-10s; then n=303; fi; \
	  "$<" decode "$(JOINT_RECORDS)/$$f.aaa" /dev/null 3 "$$d/$$f.pcm" --width 1282 --height 722 --fps 17/5 2>"$$d/$$f.tsv"; \
	  grep " $$f.pcm$$" "$(GALLERY)/outputs.sha256" >"$$d/$$f.hash"; (cd "$$d"; shasum -a 256 -c "$$f.hash"); \
	  awk -v c="$$c" -v n="$$n" '$$1=="AAA_QUERY"{ \
	    anchor=int((i*150+16)/17); if(anchor>=n)anchor=n-1; left=anchor*17-i*150; if(left<0)left=0; \
	    if(NF!=7||$$2!=anchor||$$3!=i||$$4!=17-left||$$5!=17||$$6!~/^[0-9]+[.][0-9]+$$/||$$7!~/^[0-9]+[.][0-9]+$$/)exit 1; \
	    g+=$$6;s+=$$7;t=$$6+$$7;if(t>m)m=t;i++} \
	    END{if(i!=int((n*17+149)/150)||g<=0||s<=0)exit 1;print c,i,g/i,s/i,m}' "$$d/$$f.tsv"; \
	done

.PHONY: test-query-limit
test-query-limit: $(BUILD_DIR)/aaa_query $(BUILD_DIR)/aaa
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/cap.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	input="$(JOINT_RECORDS)/video_100.aaa"; opts=(--width 1282 --height 722 --fps 17/5); \
	for limit in 6520791 0 9223372036854775808 +99999999 9000000x "" -1; do \
	  echo original >"$$t/color"; echo audio >"$$t/audio"; \
	  if AAA_QUERY_BYTES="$$limit" "$<" decode "$$input" "$$t/color" 3 "$$t/audio" "$${opts[@]}" 2>"$$t/log"; then exit 1; fi; \
	  test ! -s "$$t/log"; test "$$(cat "$$t/color")" = original; test "$$(cat "$$t/audio")" = audio; \
	done; \
	AAA_QUERY_BYTES=6520792 "$<" decode "$$input" "$$t/display" 3 "$$t/sound" "$${opts[@]}" 2>"$$t/info"; \
	$(BUILD_DIR)/aaa decode "$$input" "$$t/standard" 3 "$$t/base" "$${opts[@]}"; \
	cmp "$$t/standard" "$$t/display"; cmp "$$t/base" "$$t/sound"; \
	grep ^AAA_REQUEST "$$t/info"; echo "PASS: exact fit and seven rejected limits"

# Use the same guarded replay and collect model moments before reading bits.
$(BUILD_DIR)/expect_range: tests/expected_range.ll tests/entropy_audit.ll $(BUILD_DIR)/audit_range.o $(BUILD_DIR)/llvm_inspect.o $(BUILD_DIR)/mlir_neural_av_ae.o $(BUILD_DIR)/entropy_model.o Makefile
	@set -euo pipefail; \
	{ echo 'declare void @anticipate(i32)'; \
	  sed -e '/^define i32 @rc_dec_bit_neural(/,/^}/ { ' -e '/^entry:$$/a\  call void @anticipate(i32 %p0)' -e '}' \
	      -e '/^define i32 @rc_dec_bypass(/,/^}/ { ' -e '/^entry:$$/a\  call void @anticipate(i32 2048)' -e '}' "$(BUILD_DIR)/audit_range.o.ll"; \
	} >"$@.ll"; test "$$(grep -c 'call void @anticipate' "$@.ll")" = 2; \
	$(OPT) $(OPT_FLAGS) "$@.ll" | $(LLC) $(LLC_FLAGS) -o "$@.bits.o"; \
	{ sed '/^  %wire = shl i64 %bytes, 3/a\  call void @prediction(i64 %i)' tests/entropy_audit.ll; cat "$<"; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" "$@.bits.o" $(filter-out %/audit_range.o,$(filter %.o,$^)) $(LINK_FLAGS) -o "$@"

.PHONY: expected-range
expected-range: $(BUILD_DIR)/expect_range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/expect.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\trate\tframe\treset\tdecisions\texpected_bits\tvariance\tsurprisal_bits\twire_bits\n' >"$$t/out"; \
	for r in $(COST_RATES); do for c in $(CLIPS); do \
	  f="$(JOINT_RECORDS)/$$c"_$$r.aaa; n=300; if test "$$c" = sample-10s; then n=303; fi; \
	  "$<" "$$f" --cost >"$$t/rows"; \
	  awk -v n="$$n" -v c="$$c" -v r="$$r" -v len="$$(wc -c <"$$f")" 'BEGIN{OFS="\t"} \
	    $$1=="EXPECT"{if(seen||NF!=5||$$2!=i||$$3!~/^[1-9][0-9]*$$/||$$4!~/^[0-9]+[.][0-9]+$$/||$$5!~/^[0-9]+[.][0-9]+$$/||$$4<=36||$$4>$$3+36)exit 1; \
	      d=$$3;h=$$4;v=$$5;seen=1;next} \
	    $$1=="COST"{if(!seen||NF!=9||$$2!=i++||$$6-$$5<31.99999||$$6-$$5>40.00001)exit 1; \
	      print c,r,$$2,$$3,d,h,v,$$4,$$6;seen=0;next} \
	    $$1=="AA12"{if($$3+0!=n||$$8+0!=len)exit 1;end++;next}{exit 1}END{if(seen||i!=n||end!=1)exit 1}' "$$t/rows" >>"$$t/out"; \
	done; done; test "$$(wc -l <"$$t/out")" -gt 1; mv "$$t/out" "$(BUILD_DIR)/expected.tsv"; \
	awk 'NR>1{n[$$2]++;d=$$6-$$9;bias[$$2]+=d;ae[$$2]+=d<0?-d:d}END{for(r in n)print r,n[r],bias[r]/n[r],ae[r]/n[r]}' "$(BUILD_DIR)/expected.tsv"

.PHONY: test-expectation
test-expectation: tests/expected_range.ll
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; t=$$(mktemp -d "$(BUILD_DIR)/moments.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	{ echo 'declare double @llvm.log2.f64(double)'; echo 'declare i32 @dprintf(i32,ptr,...)'; cat "$<"; \
	  echo 'define i32 @main() { call void @anticipate(i32 2048) call void @anticipate(i32 1024) call void @prediction(i64 0)'; \
	  echo 'call void @anticipate(i32 3072) call void @prediction(i64 1) ret i32 0 }'; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" $(LINK_FLAGS) -o "$$t/test"; "$$t/test" | \
	  awk 'function abs(x){return x<0?-x:x}BEGIN{l=log(3)/log(2);h=2-0.75*l;v=0.1875*l*l} \
	    {print;if($$1!="EXPECT"||$$2!=NR-1||$$3!=3-NR||abs($$4-(38-NR+h))>1e-8||abs($$5-v)>1e-8)exit 1}END{if(NR!=2)exit 1}'

$(BUILD_DIR)/calibrate_range: tests/calibrate_range.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

EXPECTED_LOG ?= $(BUILD_DIR)/expected.tsv
.PHONY: calibrate-range
calibrate-range: $(BUILD_DIR)/calibrate_range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/calib.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf '0 0 1024 548 320\n1 0 1024 548 288\n0 0 1024 548 640\n' | "$<" >"$$t/control"; \
	awk 'NR==1&&$$3!=68.5{exit 1} NR==2&&$$3!=61.375{exit 1} NR==3&&$$3!=68.5{exit 1} END{if(NR!=3)exit 1}' "$$t/control"; \
	for bad in '1 0 8 41 80' '0 0 8 nan 80' '0 2 8 41 80' '0 1 8 45 80' '0 0 8 41 79'; do \
	  if echo "$$bad" | "$<" > /dev/null; then exit 1; fi; \
	done; \
	awk 'NR>1{if(NF!=9||$$3!=n[$$1,$$2]++||(($$1!=c||$$2!=r)&&$$3!=0))exit 1; c=$$1;r=$$2;print $$3,$$4,$$5,$$6,$$9}' "$(EXPECTED_LOG)" | "$<" >"$$t/pred"; \
	tail -n +2 "$(EXPECTED_LOG)" >"$$t/base"; \
	paste "$$t/base" "$$t/pred" | awk 'BEGIN{OFS="\t";print "clip","rate","frame","reset","raw_bytes","fit_bytes","range_bytes"} \
	  NF!=13||$$3!=$$10||$$9!=$$13*8||$$12<5{exit 1}{print $$1,$$2,$$3,$$4,$$11,$$12,$$13}' >"$$t/out"; \
	mv "$$t/out" "$(BUILD_DIR)/calibrated.tsv"; \
	awk 'NR>1{n[$$2]++;a=$$5-$$7;b=$$6-$$7;u[$$2]+=(a<0?-a:a);v[$$2]+=(b<0?-b:b)}END{for(r in n)print r,n[r],u[r]/n[r],v[r]/n[r]}' "$(BUILD_DIR)/calibrated.tsv"

# Keep each altered decoder together with its own encoder and weights.
.PHONY: isolate-coupling isolate-predictor isolate-conditioning
isolate-coupling: FREEZE_MODULE := src/mlir/neural_av_ae.mlir
isolate-coupling: FREEZE_FUNC := aaa_cross_commit
isolate-coupling: FREEZE_POINT := %train = arith.constant true
isolate-coupling: FREEZE_CODE := tests/freeze_coupling.mlir
isolate-predictor: FREEZE_MODULE := src/mlir/neural_av_ae.mlir
isolate-predictor: FREEZE_FUNC := aaa_joint_kan
isolate-predictor: FREEZE_POINT := %rate = arith.constant 0.03125 : f32
isolate-predictor: FREEZE_CODE := tests/freeze_predictor.mlir
isolate-conditioning: FREEZE_MODULE := src/llvm/codec.ll

isolate-coupling isolate-predictor isolate-conditioning: check-checkpoint
	@set -euo pipefail; d="$(ABLATION_DIR)"; src="$(FREEZE_MODULE)"; \
	mkdir -p "$(BUILD_DIR)"; mkdir "$$d"; mkdir "$$d/build"; cp -R Makefile src tests "$$d"; \
	cp "$(GALLERY_WEIGHTS)" "$$d/build/aaa10_weights.bin"; ln -s "$(abspath $(MEDIA))" "$$d/build/test_media"; \
	awk -v point="    $(FREEZE_POINT)" -v code="$(FREEZE_CODE)" -v target="$(FREEZE_FUNC)" ' \
	  code=="" && /call void @aaa10_audio_enc[(]ptr %pcm, ptr %gv, ptr %w,/ {sub(/ptr %gv,/,"ptr @zero_cross,");hits++} \
	  index($$0,"func.func @" target "("){inside=1} /^  }/{inside=0} \
	  inside && $$0==point{while((getline l <code)>0){print l;lines++}hits++;next} \
	  {print} END{if(code==""?hits!=2:hits!=1||!lines)exit 1}' "$$src" >"$$d/$$src"; \
	diff -u -L "a/$$src" -L "b/$$src" "$$src" "$$d/$$src" >"$$d/change.patch" || test $$? = 1; \
	test -s "$$d/change.patch"; \
	$(MAKE) --no-print-directory -s -C "$$d" BUILD_DIR=build build

$(BUILD_DIR)/packet_sse: tests/packet_sse.ll tests/pcm_score.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	{ sed '/ptr @peak_row,/c\  call void @packet_sse(ptr %x,ptr %y,i64 %j,i64 %start,i64 %end)' tests/pcm_score.ll; cat "$<"; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

$(BUILD_DIR)/distortion: tests/distortion.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: train-distortion
train-distortion: $(BUILD_DIR)/distortion $(BUILD_DIR)/packet_sse $(BUILD_DIR)/joint_replay
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; mkdir -p "$$d"; \
	t=$$(mktemp -d "$$d/fit.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  : >"$$t/set"; \
	  for c in sample-10s-2160p video sample-10s; do \
	    f=$$c"_$$r"; n=300; hz=44100; ch=2; \
	    case "$$c" in video) hz=48000;; sample-10s-2160p) ch=1;; sample-10s) n=303;; esac; \
	    pcm="$(MEDIA)/$$c.pcm"; bytes=$$(wc -c <"$$pcm"); \
	    (cd "$(JOINT_RECORDS)"; shasum -a 256 "$$f.aaa") | cmp - <(grep " $$f.aaa$$" "$(GALLERY)/outputs.sha256"); \
	    test "$$(shasum -a 256 "$$pcm" | cut -d' ' -f1)" = "$$(awk -v c="$$c" '$$1==c{print $$3}' "$(GALLERY)/inputs.tsv")"; \
	    (cd "$(GALLERY)"; grep " $$f.pcm$$" outputs.sha256 | shasum -a 256 -c -) >/dev/null; \
	    "$(BUILD_DIR)/packet_sse" "$$pcm" "$(GALLERY)/$$f.pcm" "$$bytes" "$$ch" "$$n" "$$hz" peaks >"$$t/audio"; \
	    "$(BUILD_DIR)/joint_replay" <"$(JOINT_RECORDS)/$$f.bin" | \
	      awk -v n=$$n 'BEGIN{OFMT="%.12g"}{if(NF!=12||$$1!=int((NR-1)/10)||$$2!=(NR-1)%10)exit 1;printf "%.12g %.12g%s",$$3-$$6,0.125*$$3,NR%10?" ":"\n"}END{if(NR!=10*n)exit 1}' >"$$t/features"; \
	    paste "$$t/audio" "$(GALLERY)/$$f.psnr" "$$t/features" | \
	      awk -v n=$$n -v c="$$c" -v ch=$$ch -v bytes=$$bytes ' \
	        NF!=32||$$1!=NR-1||$$2<=0||$$4!="n:"NR||$$5!~/^mse_avg:[0-9.]+$$/{exit 1} \
	        {s+=$$2;sub(/^mse_avg:/,"",$$5);printf "%s %d %d %.12g",c,$$1,ch,10*log(2/($$5/65025+$$3/$$2/1073676289+1e-12))/log(10); \
	         for(i=13;i<=32;i++)printf " %s",$$i;print ""}END{if(NR!=n||2*s!=bytes)exit 1}' >>"$$t/set"; \
	  done; \
	  for hold in future sample-10s-2160p video sample-10s; do \
	    awk -v h="$$hold" '{$$3=(h=="future"?$$2<200:$$1!=h);sub(/^[^ ]+ [^ ]+ /,"");print}' "$$t/set" >"$$t/input"; \
	    "$<" <"$$t/input" >"$$t/pred"; \
	    awk '!$$1{$$2=100} {print}' "$$t/input" | "$<" | cut -d' ' -f1-3 | cmp - <(cut -d' ' -f1-3 "$$t/pred"); \
	    paste "$$t/set" "$$t/pred" | awk -v h="$$hold" -v r=$$r 'NF!=28||$$25!=NR-1{exit 1} \
	      (h=="future"?$$2>=200:$$1==h){a+=($$26-$$28)^2;b+=($$27-$$28)^2;n++}END{if(NR!=903||n<300)exit 1;print r,h,n,sqrt(a/n),sqrt(b/n)}'; \
	    mv "$$t/pred" "$$d/$$hold"_$$r.tsv; \
	  done; mv "$$t/set" "$$d/observations_$$r.tsv"; \
	done

.PHONY: test-distortion
test-distortion: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/probe.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{for(i=0;i<4;i++){printf "%d %d",i<2,10+10*(i%2);for(j=0;j<20;j++)printf " %d",i%2;print ""}}' >"$$t/set"; \
	"$<" <"$$t/set" | awk '{if($$2!=15||($$3-$$4)^2>1e-6)exit 1} END{if(NR!=4)exit 1}'; \
	for bad in 's/^1 /0 /' 's/^1 /-1 /' 's/ 10 / nan /' 's/ 0$$//'; do \
	  if sed "$$bad" "$$t/set" | "$<" >/dev/null;then exit 1;fi; \
	done; echo 'PASS: nonlinear fit, empty training set, negative weight, nonfinite target and truncated features'

$(BUILD_DIR)/balance: tests/balance.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: train-motion train-channels
train-channels: BALANCE_KIND := channels
train-motion: BALANCE_KIND := motion
train-motion train-channels: $(BUILD_DIR)/balance $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; kind=$(BALANCE_KIND); \
	t=$$(mktemp -d "$$d/weighted.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for invalid in '1 1 0' '1 2 7' '2 3 x'; do if echo "$$invalid" | "$<" >/dev/null; then exit 1; fi; done; \
	for r in $(COST_RATES); do \
	  f="$$d/observations_$$r.tsv"; \
	  if test "$$kind" = channels; then \
	    awk '{ch=$$1=="sample-10s-2160p"?1:$$1=="sample-10s"||$$1=="video"?2:0; \
	      if(NF!=24||ch==0||$$3!=ch||$$2!=n[$$1]++)exit 1;print ($$2<200?ch:0)}' "$$f" >"$$t/classes"; \
	  else \
	  awk 'NR==FNR{if(FNR>1){if(($$1,$$2) in band)exit 1;band[$$1,$$2]=$$4}next} \
	    {if(NF!=24||!(($$1,$$2) in band))exit 1;b=band[$$1,$$2];v=b=="low"?1:b=="medium"?2:b=="high"?3:b=="NA"?4:-1; \
	     if(v<0||(v==4)!=($$2==0))exit 1;print ($$2<200?v:0)}' "$(RGB_REPORT)/frames.tsv" "$$f" >"$$t/classes"; fi; \
	  "$<" <"$$t/classes" >"$$t/weights"; \
	  paste "$$t/classes" "$$t/weights" "$$f" | awk 'NF!=26||($$1==0)!=($$2==0)||($$1==4&&$$2!=1)||($$4<200)!=($$2>0){exit 1} \
	    {mass[$$1]+=$$2;total+=$$2;printf "%s",$$2;for(i=6;i<=26;i++)printf " %s",$$i;print ""} \
	    END{if(NR!=903||total<599.99999||total>600.00001)exit 1;for(i in mass)if(i>0&&i<4&&(mass[i]-mass[1])^2>1e-8)exit 1}' >"$$t/input"; \
	  $(BUILD_DIR)/distortion <"$$t/input" >"$$t/pred"; \
	  paste "$$t/classes" "$$t/weights" "$$t/pred" "$$d/future_$$r.tsv" | \
	    awk -v r="$$r" 'NF!=10||$$3!=NR-1||$$3!=$$7||$$6!=$$10{exit 1} \
	      !$$1{a+=($$9-$$6)^2;b+=($$5-$$6)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  paste "$$t/classes" "$$t/weights" "$$t/pred" >"$$d/$$kind"_$$r.tsv; \
	done

.PHONY: validate-distortion
validate-distortion: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/early.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<150?1:$$2<200?-1:0);sub(/^[^ ]+ [^ ]+ /,"");print}' "$$d/observations_$$r.tsv" >"$$t/fold"; \
	  sed 's/^-1 /0 /' "$$t/fold" >"$$t/base"; \
	  if "$<" --validate <"$$t/base" > /dev/null;then exit 1;fi; \
	  "$<" <"$$t/base" >"$$t/fixed"; "$<" --validate <"$$t/fold" >"$$t/early" 2>"$$t/curve"; \
	  awk '!$$1{$$2=80}{print}' "$$t/fold" | "$<" --validate 2>"$$t/check" | cut -d' ' -f1-3 | cmp - <(cut -d' ' -f1-3 "$$t/early"); cmp "$$t/check" "$$t/curve"; \
	  paste "$$t/fold" "$$t/fixed" "$$t/early" >"$$t/table"; \
	  awk -v r="$$r" 'NR==FNR{if($$1!=NR-1||NF!=3)exit 1;if(NR==1||$$2<best){best=$$2;pick=$$1}if($$3!=pick)exit 1;last=$$1;next} \
	    NF!=30||$$23!=FNR-1||$$27!=FNR-1||$$24!=$$28||$$26!=$$30{exit 1} \
	    $$1==-1{sum+=($$29-$$30)^2;v++} $$1==0{a+=($$25-$$26)^2;b+=($$29-$$30)^2;k++} \
	    END{if(v!=150||k!=303||FNR!=903||(best-sum)^2>1e-6||(last!=64&&last-pick!=5))exit 1;print r,pick,last,sqrt(best/v),sqrt(a/k),sqrt(b/k)}' "$$t/curve" "$$t/table"; \
	  mv "$$t/curve" "$$d/curve_$$r.tsv"; mv "$$t/early" "$$d/early_$$r.tsv";mv "$$t/fixed" "$$d/fixed_$$r.tsv"; \
	done

# Inspect only the private native feedback stream revision.
$(BUILD_DIR)/feedback_audit: tests/packet_audit.ll $(BUILD_DIR)/llvm_bitstream.o $(BUILD_DIR)/mlir_neural_av_ae.o Makefile
	@set -euo pipefail; sed 's/%v = icmp eq i32 %ver, 12$$/%v = icmp eq i32 %ver, 1263538178/' "$<" >"$@.ll"; \
	test "$$(grep -c '1263538178' "$@.ll")" = 1; \
	$(OPT) $(OPT_FLAGS) "$@.ll" | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: feedback-start
feedback-start: $(BUILD_DIR)/feedback_audit $(BUILD_DIR)/packet_sse check-matrix
	@set -euo pipefail; export LC_ALL=C; g="$(GALLERY)"; t=$$(mktemp -d "$(BUILD_DIR)/cold.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	printf 'clip\trate\tphase\tframes\tbytes\tkbps\tvmaf\tneg\trgb_psnr\tapsnr\n' >"$$t/out"; \
	tail -n +2 "$$g/results.tsv" | while read -r c r actual n rest; do \
	  f=$$c"_$$r"; hz=44100; ch=2; set -- "$(MEDIA)/$$c.pcm"; \
	  case "$$c" in video) hz=48000;; sample-10s-2160p) ch=1;; Big_Buck_Bunny_1080_10s_5MB) ch=0; set --;; esac; \
	  "$<" "$$g/$$f.aaa" "$$@" >"$$t/packets"; \
	  if test "$$ch" = 0;then test ! -s "$$g/$$f.pcm";awk '{print NR-1,0,0}' "$$t/packets" >"$$t/sse";else \
	    $(BUILD_DIR)/packet_sse "$$1" "$$g/$$f.pcm" "$$(wc -c <"$$1")" "$$ch" "$$n" "$$hz" peaks >"$$t/sse";fi; \
	  awk -v n="$$n" 'function score(s){sub(/,$$/,"",s);if(s!~/^[0-9]+([.][0-9]+)?$$/||s+0>100)exit 1;return s+0} \
	    $$1=="\"frameNum\":"{if(active||$$2!~/^[0-9]+,$$/||$$2+0!=i)exit 1;active=1} \
	    $$1=="\"vmaf\":"&&active{if(active!=1)exit 1;v=score($$2);active=2} \
	    $$1=="\"neg\":"&&active{if(active!=2)exit 1;printf "%d %.9f %.9f\n",i++,v,score($$2);active=0} \
	    END{if(i!=n||active)exit 1}' "$$g/$$f.json" >"$$t/quality"; \
	  paste "$$t/packets" "$$t/quality" "$$t/sse" "$$g/$$f.psnr" | \
	    awk -v c="$$c" -v r="$$r" -v ch="$$ch" -v n="$$n" -v actual="$$actual" 'BEGIN{OFS="\t";OFMT="%.9f";split("first startup rest",ph," ")} \
	      NF!=21||$$1!=NR-1||$$7!=$$1||$$10!=$$1||$$11!=$$5*ch||$$13!="n:"NR||$$14!~/^mse_avg:[0-9.]+$$/||(!$$1&&!$$3){exit 1} \
	      {j=NR==1?1:NR<=30?2:3;sub(/^mse_avg:/,"",$$14);m[j]++;b[j]+=$$2;sum+=$$2;v[j]+=$$8;g[j]+=$$9;s[j]+=$$11;a[j]+=$$12;e[j]+=$$14} \
	      END{if(NR!=n||((sum+16416)*0.24/n-actual)^2>1e-10)exit 1;b[1]+=16416; \
	      for(j=1;j<=3;j++) print c,r,ph[j],m[j],b[j],0.24*b[j]/m[j],v[j]/m[j],g[j]/m[j],10*log(65025*m[j]/e[j])/log(10),!s[j]?"NA":a[j]==0?"inf":10*log(1073676289*s[j]/a[j])/log(10)}' >>"$$t/out"; \
	done; test "$$(wc -l <"$$t/out")" = 49; mv "$$t/out" "$$g/startup.tsv"

$(BUILD_DIR)/edge_extent: tests/edge_extent.ll tests/distortion.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	{ sed '/^  ret i32 0$$/i\  call void @support(i64 %n,double %mean)' tests/distortion.ll; cat "$<"; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: support-errors
support-errors: $(BUILD_DIR)/edge_extent
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; t=$$(mktemp -d "$$d/support.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  f="$$d/observations_$$r.tsv"; \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}' "$$f" | "$<" >"$$t/check" 2>"$$t/trace"; \
	  cmp "$$d/future_$$r.tsv" "$$t/check"; \
	  paste "$$f" "$$t/trace" | awk -v r="$$r" 'NR==FNR{if($$2<200)for(i=5;i<=24;i++){x=($$i<0?-$$i:$$i);if(!(i in lo)||x<lo[i])lo[i]=x;if(x>hi[i])hi[i]=x}next} \
	    {if(NF!=30||$$25!="SUPPORT"||$$26!=FNR-1||($$30-$$4)^2>1e-12)exit 1;n=0; \
	      for(i=5;i<=24;i++){x=($$i<0?-$$i:$$i);n+=x<lo[i]||x>hi[i]} \
	      if(n!=$$27||(!n&&$$28!=$$29)||($$2<200&&n))exit 1; \
	      if($$2>=200){k=(n>0);a[k]+=($$28-$$30)^2;b[k]+=($$29-$$30)^2;s[k]+=10^(-$$30/10);m[k]++}} \
	    END{if(FNR!=903||m[0]+m[1]!=303||!m[0]||!m[1])exit 1;for(k=0;k<=1;k++)print r,k,m[k],s[k]/m[k],sqrt(a[k]/m[k]),sqrt(b[k]/m[k])}' "$$f" -; \
	  mv "$$t/trace" "$$d/support_$$r.tsv"; \
	done

$(BUILD_DIR)/stable_edges: tests/stable_edges.ll tests/distortion.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	{ sed '/^  %new = fadd double %old,%change$$/c\
  %hold = call i1 @hold_edge(i64 %j,i64 %e,double %rate)\
  %proposal = fadd double %old,%change\
  %new = select i1 %hold,double %old,double %proposal' tests/distortion.ll; cat "$<"; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: freeze-distortion
freeze-distortion: $(BUILD_DIR)/stable_edges
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; t=$$(mktemp -d "$$d/stable.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" | "$<" >"$$t/pred" 2>"$$t/trace"; \
	  paste "$$t/pred" "$$d/future_$$r.tsv" "$$d/observations_$$r.tsv" >"$$t/eval"; \
	  awk -v r="$$r" 'NR==FNR{if($$1!="EDGE"||$$2!=int((NR-1)/20)||$$3!=(NR-1)%20||$$4<0)exit 1; \
	    j=$$3;if(!held[j]){if($$2>=8&&$$4<1/512)q[j]++;else q[j]=0; if(q[j]==3){held[j]=1;k++}} \
	    if(held[j]+0!=$$5)exit 1;skips+=$$5;records++;next} \
	    NF!=32||$$1!=FNR-1||$$1!=$$5||$$2!=$$6||$$4!=$$8{exit 1} \
	    $$10>=200{a+=($$7-$$8)^2;b+=($$3-$$4)^2;n++} \
	    END{if(records!=1280||n!=303||FNR!=903)exit 1;print r,k+0,skips,sqrt(a/n),sqrt(b/n)}' "$$t/trace" "$$t/eval"; \
	  mv "$$t/trace" "$$d/updates_$$r.tsv";mv "$$t/pred" "$$d/stable_$$r.tsv"; \
	done

$(BUILD_DIR)/reference_weight: tests/reference_weight.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: train-references
train-references: $(BUILD_DIR)/reference_weight $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; t=$$(mktemp -d "$$d/reference.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	clips="sample-10s-2160p video sample-10s"; \
	printf '0 0 20\n1 0 20\n2 6 6\n2 8 6\n2 0 4\n' | "$<" | awk 'BEGIN{split("0 1 1 2.5 3.4",x)}$$1!=x[NR]{exit 1}END{if(NR!=5)exit 1}'; \
	for bad in '3 1 2' '2 1 nan' '2 0';do if echo "$$bad" | "$<" >/dev/null;then exit 1;fi;done; \
	for r in $(COST_RATES);do \
	  f="$$d/observations_$$r.tsv"; \
	  awk -v r=$$r 'NR==FNR{if($$2==r){if($$3!=n[$$1]++||$$5!~/^[01]$$/)exit 1;ref[$$1,$$3]=$$5}next} \
	    {if(NF!=24||!(($$1,$$2) in ref))exit 1;print ref[$$1,$$2]}END{if(FNR!=903)exit 1}' "$(GALLERY)/packet-trace.tsv" "$$f" >"$$t/key"; \
	  for c in $$clips;do \
	    awk -v c="$$c" '{$$3=($$1==c);sub(/^[^ ]+ [^ ]+ /,"");print}' "$$f" | "$(BUILD_DIR)/distortion" >"$$t/$$c"; \
	  done; \
	  : >"$$t/held"; \
	  for h in $$clips;do \
	    others=();for c in $$clips;do if test "$$c" != "$$h";then others+=("$$c");fi;done; \
	    paste "$$f" "$$t/key" "$$t/$${others[0]}" "$$t/$${others[1]}" | \
	      awk -v h="$$h" -v a="$${others[0]}" -v b="$${others[1]}" 'NF!=33||$$26!=NR-1||$$30!=NR-1{exit 1} \
	        $$1==h{print 0,0,0;next} $$1!=a&&$$1!=b{exit 1} {print 1+$$25,($$1==a?$$32:$$28),$$4}' | "$<" >"$$t/weights"; \
	    paste "$$t/weights" "$$f" | awk -v h="$$h" 'NF!=25||($$2==h)!=($$1==0)||$$1>=4{exit 1} \
	      {printf "%s",$$1;for(i=5;i<=25;i++)printf " %s",$$i;print ""}' | "$(BUILD_DIR)/distortion" >"$$t/fit"; \
	    paste "$$f" "$$t/key" "$$d/$$h"_$$r.tsv "$$t/fit" | awk -v h="$$h" 'NF!=33||$$26!=$$30||$$29!=$$33{exit 1} \
	      $$1==h{print $$1,$$2,$$25,$$28,$$32,$$33}' >>"$$t/held"; \
	    mv "$$t/weights" "$$d/weights_$$h"_$$r.tsv; \
	  done; \
	  awk -v r=$$r '{k=$$3;n[k]++;a[k]+=($$4-$$6)^2;b[k]+=($$5-$$6)^2}END{if(NR!=903||!n[1])exit 1;for(k=0;k<=1;k++)print r,k,n[k],sqrt(a[k]/n[k]),sqrt(b[k]/n[k])}' "$$t/held"; \
	  mv "$$t/held" "$$d/references_$$r.tsv"; \
	done

# Exercise the clean and smudge filters without changing the project index.
.PHONY: test-packed-lfs
test-packed-lfs:
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	t=$$(mktemp -d "$(BUILD_DIR)/packed-lfs.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	mkdir -p "$$t/repo/native"; cp .gitattributes "$$t/repo/"; \
	for ext in kan kse; do \
	  if test -n "$(PACKED_SAMPLE)"; then cp "$(PACKED_SAMPLE).$$ext" "$$t/$$ext"; \
	  else printf 'filter fixture\000%s\377\n' "$$ext" >"$$t/$$ext"; fi; \
	  test -s "$$t/$$ext"; cp "$$t/$$ext" "$$t/repo/native/test.$$ext"; \
	done; \
	(unset GIT_WORK_TREE GIT_DIR GIT_INDEX_FILE GIT_LFS_SKIP_SMUDGE GIT_COMMON_DIR; \
	cd "$$t/repo"; git init -q; git lfs install --local --skip-repo >/dev/null; \
	git add .gitattributes native; \
	for ext in kan kse; do \
	  f="native/test.$$ext"; git show ":$$f" >../pointer; \
	  git lfs pointer --check --strict --file=../pointer; \
	  git lfs pointer --file="../$$ext" 2>/dev/null | cmp - ../pointer; \
	  rm "$$f"; git checkout-index -- "$$f"; cmp "$$f" "../$$ext"; \
	  echo "PASS: $$ext pointer and restored bytes"; \
	done)

# Publish a complete immutable set of native AA12 manifests in one rename.
RELEASE_DIR ?= $(BUILD_DIR)/native-release
.PHONY: stage-native-release
stage-native-release:
	@set -euo pipefail; export LC_ALL=C; g="$(abspath $(GALLERY))"; dst="$(abspath $(RELEASE_DIR))"; \
	test ! -e "$$g/.evaluating"; test ! -e "$$dst"; test ! -L "$$dst"; \
	mkdir -p "$$(dirname "$$dst")"; mkdir "$$dst.lock"; t=; \
	trap 'if test -n "$$t"; then rm -rf "$$t"; fi; rmdir "$$dst.lock"' EXIT; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX"); work="$$t/data"; out="$$t/manifests"; \
	mkdir -p "$$work/build" "$$out"; cp "$$g"/{results,inputs,benchmark}.tsv "$$work/"; \
	cp "$$g/build/aaa10_weights.bin" "$$work/build/"; \
	$(MAKE) -s check-matrix GALLERY="$$work"; \
	awk 'NR>1 {print $$1"_"$$2,($$16!="NA")}' "$$work/results.tsv" | while read -r f audio; do \
	  cp "$$g/$$f".{aaa,log,json,ssim,psnr} "$$work/"; \
	  if test "$$audio" = 1; then cp "$$g/$$f.pcm" "$$work/"; fi; \
	done; \
	$(MAKE) -s verify-benchmark GALLERY="$$work"; \
	$(MAKE) -s release-coverage wire-rates GALLERY="$$work"; \
	$(MAKE) -s pin-baseline BASELINE="$$work"; \
	cp "$$work"/{audio,benchmark,diagnostics,executables,inputs,packet-trace,packets,results,wire}.tsv "$$work/baseline.sha256" "$$out/"; \
	(cd "$$out"; shasum -a 256 baseline.sha256 *.tsv >SHA256SUMS); \
	(cd "$$g"; shasum -a 256 --quiet -c "$$out/baseline.sha256"; cmp benchmark.tsv "$$out/benchmark.tsv"); \
	test ! -e "$$g/.evaluating"; test ! -e "$$dst"; test ! -L "$$dst"; mv "$$out" "$$dst"

# Remove only reads at synthesis, keeping inverse state and all bytes intact.
SCALE_LINK = $(filter-out $(BUILD_DIR)/mlir_neural_av_ae.o,$(MLIR_OBJS)) $(LLVM_OBJS)
$(BUILD_DIR)/mute_coarse: BAND := 2
$(BUILD_DIR)/mute_middle: BAND := 1
$(BUILD_DIR)/mute_fine: BAND := 0
$(BUILD_DIR)/mute_cm: BAND := 21
$(BUILD_DIR)/mute_cf: BAND := 20
$(BUILD_DIR)/mute_mf: BAND := 10
$(BUILD_DIR)/mute_all: BAND := 210
$(addprefix $(BUILD_DIR)/mute_,coarse middle fine cm cf mf all): src/mlir/neural_av_ae.mlir Makefile $(SCALE_LINK)
	@set -euo pipefail; \
	awk -v band="$(BAND)" '/func.func private @video_synthesis[(]/{inside=1} /^  }/{inside=0} \
	  inside && /memref.load %z[012]_in\[/ {for(k=0;k<3;k++)if(index(band,k) && index($$0,"memref.load %z" k "_in[")){sub(/memref.load .*/,"arith.constant 0.0 : f32");n[k]++}} \
	  {print}END{for(k=0;k<3;k++)if(n[k]+0!=(index(band,k)?(k==0?2:4):0))exit 1}' "$<" >"$@.mlir"; \
	$(MLIR_OPT) "$@.mlir" $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	  $(OPT) -mtriple=$(TARGET_TRIPLE) $(SYNTH_OPT) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(SCALE_LINK) $(LINK_FLAGS) -o "$@"

# Native research build. Leave the accepted feedback program intact.
.PHONY: adaptive-feedback
adaptive-feedback: check-checkpoint tests/bounded_targets.mlir
	@set -euo pipefail; d="$(ABLATION_DIR)"; src=src/mlir/neural_av_ae.mlir; \
	mkdir -p "$(BUILD_DIR)"; mkdir "$$d"; mkdir "$$d/build"; cp -R Makefile src tests "$$d"; \
	cp "$(GALLERY_WEIGHTS)" "$$d/build/aaa10_weights.bin"; ln -s "$(abspath $(MEDIA))" "$$d/build/test_media"; \
	awk 'NR==FNR{if($$1=="//")part=$$2;else block[part]=block[part] $$0 "\n";next} \
	  /%deadzone = arith.constant 0.75 : f32/{printf "%s",block["saturation"];z++;next} \
	  /%measure = arith.andi %fit, %boost/{printf "%s",block["center"];m++;next} \
	  /%norm = arith.addf %gtarget, %geffect/{printf "%s",block["green"];g++;next} \
	  /%unorm = arith.addf %btarget, %beffect/{printf "%s",block["blue"];u++;next} \
	  /%vnorm = arith.addf %rtarget, %reffect/{printf "%s",block["red"];v++;next} \
	  {print}END{if(z!=1||m!=1||g!=1||u!=1||v!=1)exit 1}' tests/bounded_targets.mlir "$$src" >"$$d/$$src"; \
	diff -u -L "a/$$src" -L "b/$$src" "$$src" "$$d/$$src" >"$$d/change.patch" || test $$? = 1; \
	test -s "$$d/change.patch"; \
	$(MAKE) --no-print-directory -s -C "$$d" BUILD_DIR=build build/aaa_live

.PHONY: test-bounded-targets
test-bounded-targets: tests/check_targets.mlir tests/bounded_targets.mlir
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	t=$$(mktemp -d "$(BUILD_DIR)/tail.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	sed -n '/^\/\/ green/,$$p' tests/bounded_targets.mlir >"$$t/targets"; \
	sed -n '/^\/\/ saturation/,/^\/\/ green/p' tests/bounded_targets.mlir >"$$t/gates"; \
	sed -e "/insert RGB targets here/r $$t/targets" -e "/insert gates here/r $$t/gates" "$<" | \
	  $(MLIR_OPT) $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$$t/probe.o"; \
	$(LINKER) "$$t/probe.o" $(LINK_FLAGS) -o "$$t/probe"; "$$t/probe"; echo 'PASS: 65537 target magnitudes, both signs, three RGB planes and adaptation gates'

# Compare the accepted model after each update to its own training labels.
.PHONY: track-fit-loss
track-fit-loss: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/tracking.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --loss <"$$t/in" >"$$t/pred" 2>"$$t/steps"; cmp "$$d/future_$$r.tsv" "$$t/pred"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --loss >/dev/null 2>"$$t/repeat";cmp "$$t/repeat" "$$t/steps"; \
	  paste "$$t/in" "$$t/pred" | awk -v r="$$r" 'NR==FNR{if(NF!=3||$$1!=FNR-1||$$3!=600||$$2!~/^[0-9.eE+-]+$$/||$$2<0)exit 1; \
	    if(!$$1)start=$$2;last=$$2;k++;next} \
	    $$1{a+=($$2-$$24)^2;b+=($$2-$$25)^2;n++} \
	    END{if(k!=65||n!=600||FNR!=903||(a/n-start)^2>1e-10||(b/n-last)^2>1e-10)exit 1;print r,k,start,last}' "$$t/steps" -; \
	  mv "$$t/steps" "$$d/loss_$$r.tsv";done

.PHONY: fit-curvature
fit-curvature: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/curvature.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --curvature <"$$t/in" >"$$t/pred" 2>"$$t/log"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --curvature >"$$t/other" 2>"$$t/check"; \
	  cmp "$$t/check" "$$t/log";cmp <(cut -d' ' -f1-3 "$$t/pred") <(cut -d' ' -f1-3 "$$t/other"); \
	  cmp "$$d/future_$$r.tsv" "$$t/pred"; \
	  awk 'NR==FNR{if($$1)for(i=3;i<=22;i++){v=($$i<0?-$$i:$$i);x=8*v/(v+1/64);k=int(x);j=10*(i-3)+k;u=x-k; \
	    a[j]+=(1-u)^2;a[j+1]+=u^2}next} \
	    NF!=2||$$1!=FNR-1||$$2!~/^[0-9.eE+-]+$$/||($$2-a[$$1]/600)^2>1e-24{exit 1} \
	    {count+=($$2>0);if($$2>peak)peak=$$2}END{if(FNR!=200)exit 1;print "active",count,"peak",peak}' "$$t/in" "$$t/log"; \
	  paste "$$t/in" "$$t/pred" "$$d/future_$$r.tsv" | awk -v r="$$r" 'NF!=30||$$23!=NR-1||$$23!=$$27||$$26!=$$30||$$24!=$$28||$$25!~/^[-+0-9.eE]+$$/{exit 1} \
	    !$$1{a+=($$29-$$30)^2;b+=($$25-$$26)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  mv "$$t/log" "$$d/curvature_$$r.log";mv "$$t/pred" "$$d/curvature_$$r.tsv"; \
	done

.PHONY: fit-visits
fit-visits: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/visits.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --visits <"$$t/in" >"$$t/pred" 2>"$$t/log"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --visits >"$$t/other" 2>"$$t/check"; \
	  cmp "$$t/check" "$$t/log";cmp <(cut -d' ' -f1-3 "$$t/pred") <(cut -d' ' -f1-3 "$$t/other"); \
	  awk 'NR==FNR{if($$1)for(i=3;i<=22;i++){v=($$i<0?-$$i:$$i);x=8*v/(v+1/64);k=int(x);j=10*(i-3)+k;u=x-k;a[j]+=1-u;a[j+1]+=u}next} \
	    {f=a[$$1]/600;if(NF!=2||$$1!=FNR-1||($$2-f)^2>1e-24)exit 1;if(f>0&&f<0.25)boost++} \
	    END{if(FNR!=200)exit 1;print "boosted",boost}' "$$t/in" "$$t/log"; \
	  paste "$$t/in" "$$t/pred" "$$d/future_$$r.tsv" | awk -v r="$$r" 'NF!=30||$$23!=NR-1||$$23!=$$27||$$26!=$$30||$$24!=$$28||$$25!~/^[-+0-9.eE]+$$/{exit 1} \
	    !$$1{a+=($$29-$$30)^2;b+=($$25-$$26)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  mv "$$t/log" "$$d/visits_$$r.log";mv "$$t/pred" "$$d/visits_$$r.tsv"; \
	done

$(BUILD_DIR)/reference_fit: tests/reference_fit.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

# One model per excluded title, with all rates from that title held together.
define evaluate_reference
for rate in $(COST_RATES);do for h in 1 2 3 4; do \
  awk -v h="$$h" -v rate="$$rate" -v pool="$${pooled:-0}" 'NF!=12{exit 1}{printf "%d %s",($$1!=h&&(pool||$$2==rate)),$$6;for(j=7;j<=12;j++)printf " %s",$$j;for(j=1;j<=14;j++)printf " 0";print ""}' "$$t/data" >"$$t/train"; \
  "$(BUILD_DIR)/distortion" --visits <"$$t/train" >"$$t/out" 2>"$$t/support"; \
  awk '!$$1{$$2=19}{print}' "$$t/train" | "$(BUILD_DIR)/distortion" --visits 2>"$$t/test" | cut -d' ' -f1-3 | cmp - <(cut -d' ' -f1-3 "$$t/out"); \
  paste "$$t/data" "$$t/out" | awk -v h="$$h" -v rate="$$rate" 'NF!=16||$$13!=NR-1||($$6-$$16)^2>1e-10||$$15!~/^[0-9.eE+-]+$$/{exit 1} \
    $$1==h&&$$2==rate {print $$1,$$2,$$3,$$4,$$5,$$5*2^$$14,$$5*2^$$15}' >>"$$t/report"; \
done; done; \
awk -v count="$$expected" 'NF!=7||seen[$$1,$$2,$$3]++||$$7<=0{exit 1}{k=$$2;n[k]++;for(i=5;i<=7;i++)s[k,i]+=((log($$i)-log($$4))/log(2))^2} \
 END{if(NR!=count)exit 1;split("100 250 3000 10000",r," ");for(j=1;j<=4;j++){k=r[j];if(n[k]<4)exit 1;print k,n[k],sqrt(s[k,5]/n[k]),sqrt(s[k,6]/n[k]),sqrt(s[k,7]/n[k])}}' "$$t/report"
endef

.PHONY: fit-reset
fit-reset: $(BUILD_DIR)/reference_fit $(BUILD_DIR)/distortion check-matrix
	@set -euo pipefail; export LC_ALL=C; g="$(GALLERY)"; d="$(BUILD_DIR)/reference-fit"; mkdir -p "$$d"; \
	t=$$(mktemp -d "$$d/reset.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{split("sample-10s-2160p video sample-10s Big_Buck_Bunny_1080_10s_5MB",a," ");for(i=1;i<=4;i++)c[a[i]]=i} \
	  NR==FNR{if(FNR>1){k=$$1 SUBSEP $$2;n[k]=$$4;wire[k]=int($$3*$$4/0.24+0.5)}next}FNR==1{next} \
	  {k=$$1 SUBSEP $$2;if(NF!=9||!(k in n)||$$3!=ord[k]++||$$4!~/^[1-9][0-9]*$$/||$$5!~/^[01]$$/||$$6!~/^[1-9][0-9]*$$/||$$6>65535||(!$$3&&!$$5)||($$3&&k!=prev))exit 1; \
	   bytes[k]+=$$4;prev=k;print c[$$1],$$2,$$3,$$5,$$4,$$6} \
	  END{for(k in n)if(n[k]!=ord[k]||wire[k]!=16416+bytes[k])exit 1}' "$$g/results.tsv" "$$g/packet-trace.tsv" >"$$t/packets"; \
	"$<" <"$$t/packets" >"$$t/data"; expected=$$(awk '$$3&&$$4{n++}END{print n}' "$$t/packets"); \
	$(evaluate_reference); mv "$$t/report" "$$d/reset.tsv";mv "$$t/data" "$$d/context.tsv"

.PHONY: test-reset-fit
test-reset-fit: fit-reset
	@set -euo pipefail; d="$(BUILD_DIR)/reference-fit";t=$$(mktemp -d "$$d/test.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	printf '%s\n' '1 100 0 1 200 800' '1 100 1 0 300 900' '1 100 2 1 400 700' '1 100 3 1 800 800' '2 250 0 1 500 100' '2 250 1 1 250 200' >"$$t/case"; \
	"$(BUILD_DIR)/reference_fit" <"$$t/case" >"$$t/ref"; \
	awk 'NR==1&&($$5!=200||$$6!=1){exit 1}NR==2&&$$5!=300{exit 1}NR==3&&($$5!=500||$$6!=-1){exit 1}END{if(NR!=3)exit 1}' "$$t/ref"; \
	sed '3s/400 700/900 300/' "$$t/case" | "$(BUILD_DIR)/reference_fit" >"$$t/change"; \
	cmp <(head -1 "$$t/ref"|cut -d' ' -f5,7-) <(head -1 "$$t/change"|cut -d' ' -f5,7-); \
	cmp <(tail -1 "$$t/ref") <(tail -1 "$$t/change"); \
	cp "$(GALLERY)/results.tsv" "$$t/"; sed '4d' "$(GALLERY)/packet-trace.tsv" >"$$t/packet-trace.tsv"; \
	if $(MAKE) -s fit-reset GALLERY="$$t" >"$$t/log" 2>&1;then exit 1;fi;echo 'PASS: causal price, title isolation, running mean and trace gap'

$(BUILD_DIR)/initial_fit: tests/initial_fit.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: fit-first
fit-first: $(BUILD_DIR)/initial_fit $(BUILD_DIR)/distortion check-matrix
	@set -euo pipefail; export LC_ALL=C; g="$(GALLERY)"; d="$(BUILD_DIR)/reference-fit"; mkdir -p "$$d"; \
	t=$$(mktemp -d "$$d/first.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	cmp <(sort "$(FRAME_INDEX)/inputs.tsv") <(sort "$$g/inputs.tsv"); \
	i=0; for c in sample-10s-2160p video sample-10s Big_Buck_Bunny_1080_10s_5MB;do \
	  i=$$((i+1));n=300; if test $$i = 3;then n=303;fi; \
	  awk -v i="$$i" -v c="$$c" -v n="$$n" 'NR==FNR{if(NF!=8||$$1!=FNR-1||FNR>n)exit 1; \
	    if(!$$1)for(j=3;j<=8;j++)x[j]=$$j;k++;next} \
	    $$1==c&&$$3==0{if(k!=n||$$5!=1||$$4<=0)exit 1;print i,$$2,$$4,(i==1?4:1),x[3],x[4],x[5],x[6],x[7],x[8]}' \
	    "$(FRAME_INDEX)/$$c.tsv" "$$g/packet-trace.tsv" >>"$$t/in"; \
	done; "$<" <"$$t/in" >"$$t/data";expected=16;pooled=1; \
	$(evaluate_reference);mv "$$t/report" "$$d/first.tsv";mv "$$t/data" "$$d/initial.tsv"

.PHONY: clip-fit
clip-fit: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/clip.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --clip <"$$t/in" >"$$t/pred" 2>"$$t/log"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --clip >"$$t/other" 2>"$$t/check"; \
	  cmp "$$t/check" "$$t/log";cmp <(cut -d' ' -f1-3 "$$t/pred") <(cut -d' ' -f1-3 "$$t/other"); \
	  awk 'NF!=3||$$1!=NR-1||$$2<0||$$3<=0||$$3>1||($$2>1?($$2*$$3-1)^2>1e-14:$$3!=1){exit 1} \
	    {k+=($$2>1)}END{if(NR!=64)exit 1;print "clipped",k}' "$$t/log"; \
	  paste "$$t/in" "$$t/pred" "$$d/future_$$r.tsv" | awk -v r="$$r" 'NF!=30||$$23!=NR-1||$$23!=$$27||$$26!=$$30||$$24!=$$28||$$25!~/^[-+0-9.eE]+$$/{exit 1} \
	    !$$1{a+=($$29-$$30)^2;b+=($$25-$$26)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  mv "$$t/log" "$$d/clip_$$r.log";mv "$$t/pred" "$$d/clip_$$r.tsv"; \
	done; \
	awk 'BEGIN{for(i=0;i<2;i++){printf "1 %d",i?200:-200;for(j=0;j<20;j++)printf " %s",i?"0.015625":"0";print ""}}' | \
	  "$<" --clip 2>"$$t/stress" | awk '{if(($$3-(NR==1?-1:1)*8*sqrt(10))^2>1e-12)exit 1} END{if(NR!=2)exit 1}'; \
	awk 'NR==1&&($$2-200*sqrt(10))^2>1e-20{exit 1}END{if(NR!=64)exit 1}' "$$t/stress"

.PHONY: test-clip-fit
test-clip-fit: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; \
	awk 'BEGIN{for(i=0;i<2;i++){printf "1 %d",i?5:-5;for(j=0;j<20;j++)printf " %s",i&&j==0?"0.001":"0";print ""}}' | \
	  "$<" --clip 2>/dev/null | awk '($$3-$$4)^2>=9{exit 1}END{if(NR!=2)exit 1}'

.PHONY: accurate-fit
accurate-fit: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/accurate.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --accurate <"$$t/in" >"$$t/pred" 2>"$$t/log"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --accurate >"$$t/other" 2>"$$t/check"; \
	  cmp "$$t/check" "$$t/log";cmp <(cut -d' ' -f1-3 "$$t/pred") <(cut -d' ' -f1-3 "$$t/other"); \
	  test ! -s "$$t/log"; \
	  paste "$$t/in" "$$t/pred" "$$d/future_$$r.tsv" | awk -v r="$$r" 'NF!=30||$$23!=NR-1||$$23!=$$27||$$26!=$$30||$$24!=$$28||$$25!~/^[-+0-9.eE]+$$/{exit 1} \
	    !$$1{a+=($$29-$$30)^2;b+=($$25-$$26)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  mv "$$t/log" "$$d/accurate_$$r.log";mv "$$t/pred" "$$d/accurate_$$r.tsv"; \
	done; \
	awk 'BEGIN{split("128 1e-15 -1e-15 -128",a," ");for(i=1;i<=4;i++){printf "1 %s",a[i];for(j=0;j<20;j++)printf " %s",i==3?"0.015625":"0";print ""}}' >"$$t/cancel"; \
	"$<" <"$$t/cancel" >"$$t/plain";"$<" --accurate <"$$t/cancel" >"$$t/safe"; \
	paste "$$t/plain" "$$t/safe" | awk 'NR==2&&($$3!=0||$$7!=1e-15){exit 1} NR==3&&$$7!=-1e-15{exit 1}END{if(NR!=4)exit 1}'

.PHONY: trust-fit
trust-fit: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/trust.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --trust <"$$t/in" >"$$t/pred" 2>"$$t/log"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --trust >"$$t/other" 2>"$$t/check"; \
	  cmp "$$t/check" "$$t/log";cmp <(cut -d' ' -f1-3 "$$t/pred") <(cut -d' ' -f1-3 "$$t/other"); \
	  awk 'NF!=3||$$1!=NR-1||$$2<0||$$2>0.25000000001||$$3<0{exit 1}{k+=($$2>=0.24999999)}END{if(NR!=64)exit 1;print "bounded",k}' "$$t/log"; \
	  paste "$$t/in" "$$t/pred" "$$d/future_$$r.tsv" | awk -v r="$$r" 'NF!=30||$$23!=NR-1||$$23!=$$27||$$26!=$$30||$$24!=$$28||$$25!~/^[-+0-9.eE]+$$/{exit 1} \
	    !$$1{a+=($$29-$$30)^2;b+=($$25-$$26)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  mv "$$t/log" "$$d/trust_$$r.log";mv "$$t/pred" "$$d/trust_$$r.tsv"; \
	done; \
	awk 'BEGIN{for(i=0;i<2;i++){printf "1 %d",i?200:-200;for(j=0;j<20;j++)printf " %s",i?"0.015625":"0";print ""}}' | \
	  "$<" --trust 2>"$$t/stress"|awk '$$3!=(NR==1?-16:16){exit 1} END{if(NR!=2)exit 1}'; \
	sed 's/^1 [^ ]*/1 10/' "$$t/in" | "$<" --trust 2>"$$t/flat" >/dev/null;awk '$$2||$$3{exit 1}END{if(NR!=64)exit 1}' "$$t/flat"

.PHONY: limit-fit-slopes
limit-fit-slopes: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/slope.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --slope <"$$t/in" >"$$t/pred" 2>"$$t/log"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --slope >"$$t/other" 2>"$$t/check"; \
	  cmp "$$t/check" "$$t/log";cmp <(cut -d' ' -f1-3 "$$t/pred") <(cut -d' ' -f1-3 "$$t/other"); \
	  awk 'NF!=4||$$1!=int((NR-1)/160)||$$2!=(NR-1)%160||($$2%8&&$$3!=prev){exit 1} \
	    {prev=$$4;s=($$3-$$4)^2;if(s>(1+1e-10))exit 1;hits+=s>=(1-1e-10)} END{if(NR!=10240)exit 1;print "at bound",hits}' "$$t/log"; \
	  paste "$$t/in" "$$t/pred" "$$d/future_$$r.tsv" | awk -v r="$$r" 'NF!=30||$$23!=NR-1||$$23!=$$27||$$26!=$$30||$$24!=$$28||$$25!~/^[-+0-9.eE]+$$/{exit 1} \
	    !$$1{a+=($$29-$$30)^2;b+=($$25-$$26)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  mv "$$t/log" "$$d/slope_$$r.log";mv "$$t/pred" "$$d/slope_$$r.tsv"; \
	done

$(BUILD_DIR)/adam_check: tests/distortion.ll tests/adam_check.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	{ sed '/^define i32 @main(/,$$d' "$<";cat tests/adam_check.ll; } | $(OPT) $(OPT_FLAGS) - | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-adam
test-adam: $(BUILD_DIR)/adam_check
	@set -eo pipefail; "$<" | awk 'BEGIN{a=0.025*2/(2+1e-8)} NF!=4{exit 1}NR==1&&(($$2-a)^2+($$3-a)^2+($$4+a)^2>1e-18){exit 1} \
	 NR==2&&(($$2-a*0.71/2.71)^2>1e-18||$$3!=0){exit 1} END{if(NR!=2)exit 1}'

.PHONY: adam-fit
adam-fit: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/adam.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --adam <"$$t/in" >"$$t/pred" 2>"$$t/log"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --adam >"$$t/other" 2>"$$t/check"; \
	  cmp "$$t/check" "$$t/log";cmp <(cut -d' ' -f1-3 "$$t/pred") <(cut -d' ' -f1-3 "$$t/other"); \
	   \
	  paste "$$t/in" "$$t/pred" "$$d/future_$$r.tsv" | awk -v r="$$r" 'NF!=30||$$23!=NR-1||$$23!=$$27||$$26!=$$30||$$24!=$$28||$$25!~/^[-+0-9.eE]+$$/{exit 1} \
	    !$$1{a+=($$29-$$30)^2;b+=($$25-$$26)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  mv "$$t/log" "$$d/adam_$$r.log";mv "$$t/pred" "$$d/adam_$$r.tsv"; \
	done

.PHONY: test-rate-debt fit-rate-debt
test-rate-debt: $(BUILD_DIR)/calibrate_range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/debt.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for b in 50 200;do \
	  printf '%s\n' "0 0 1024 548 640 $$b 20" "1 0 1024 548 640 $$b 20" "2 0 1024 548 640 $$b 20" "0 0 1024 548 640 $$b 20" | "$<" --debt >"$$t/run" 2>"$$t/log"; \
	  paste "$$t/run" "$$t/log" | awk -v b="$$b" 'NF!=7||$$1!=$$5||$$6!=$$1*(100-b)||(!$$1&&($$3!=68.5||$$7!=1)){exit 1} \
	    NR==2&&($$3!=71.375||$$7!=(b==50?1.5:1)){exit 1}NR==3&&$$3!=(b==50?74.609375:73.53125){exit 1}END{if(NR!=4)exit 1}'; \
	done;for b in 0 -1 nan inf '' 1e10;do if echo "0 0 1024 548 640 $$b 20"|"$<" --debt >/dev/null;then exit 1;fi;done

fit-rate-debt: $(BUILD_DIR)/calibrate_range calibrate-range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/debt.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==FNR{if(FNR>1)n[$$1,$$2]=$$4;next} FNR>1{if(NF!=18||$$1!=$$10||$$2!=$$11||$$3!=$$12||!n[$$1,$$2])exit 1;printf "%d %d %d %s %d %.16g %d\n",$$3,$$4,$$5,$$6,$$9,$$2*1000/240-16416/n[$$1,$$2],$$13-$$9/8}' \
	  "$(GALLERY)/results.tsv" <(paste "$(EXPECTED_LOG)" "$(GALLERY)/packet-trace.tsv") | "$<" --debt >"$$t/run" 2>"$$t/log"; \
	paste <(tail -n +2 "$(BUILD_DIR)/calibrated.tsv") "$$t/run" "$$t/log" | \
	awk 'BEGIN{OFS="\t";print "clip","rate","frame","reset","raw","fit","bytes","penalized","prior_debt","factor"} \
	  NR==FNR{if(NR>1){if($$3!=n[$$1,$$2]++||$$9!~/^-?[0-9]+[.][0-9]+$$/)exit 1;k=$$1 SUBSEP $$2 SUBSEP $$3;debt[k]=$$9;y[k]=$$4-20;flag[k]=$$5}next} \
	  {k=$$1 SUBSEP $$2 SUBSEP $$3;owed=$$3?debt[$$1,$$2,$$3-1]:0; \
	   if(NF!=14||$$3!=$$8||$$3!=$$12||$$7!=$$11||$$5!=$$9||(y[k]!=$$7&&y[k]!=$$7+4)||flag[k]!=$$4||($$13-owed)^2>0.00000026||$$14<1||$$14>2)exit 1; \
	   print $$1,$$2,$$3,$$4,$$5,$$6,$$7,$$10,$$13,$$14} END{if(FNR!=4812)exit 1}' "$(GALLERY)/packet-trace.tsv" - >"$$t/out"; \
	mv "$$t/out" "$(BUILD_DIR)/debt-fit.tsv"; \
	awk 'NR>1{r=$$2;n[r]++;a=$$7-$$6;b=$$7-$$8;u[r]+=a<0?-a:a;v[r]+=b<0?-b:b;if($$9>0){m[r]++;x[r]+=a>0?a:0;y[r]+=b>0?b:0}} \
	  END{for(r in n)print r,n[r],u[r]/n[r],v[r]/n[r],m[r],x[r]/m[r],y[r]/m[r]}' "$(BUILD_DIR)/debt-fit.tsv"

.PHONY: fit-bend
fit-bend: $(BUILD_DIR)/calibrate_range calibrate-range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/bend.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'NR>1{print $$3,$$4,$$5,$$6,$$9}' "$(EXPECTED_LOG)"|"$<" --bend >"$$t/run" 2>"$$t/log"; \
	paste <(tail -n +2 "$(BUILD_DIR)/calibrated.tsv") "$$t/run" "$$t/log" | \
	awk 'NF!=14||$$3!=$$8||$$3!=$$12||$$7!=$$11||$$5!=$$9||$$10<5||$$13<0||$$14<0||$$14>0.125||$$14>$$13||($$13<=0.125&&$$14!=$$13){exit 1} \
	  BEGIN{OFS="\t"}{print $$1,$$2,$$3,$$4,$$5,$$6,$$7,$$10,$$13,$$14} END{if(NR!=4812)exit 1}' >"$$t/out"; \
	mv "$$t/out" "$(BUILD_DIR)/bend-fit.tsv"; \
	awk '{r=$$2;n[r]++;a=$$7-$$6;b=$$7-$$8;u[r]+=a<0?-a:a;v[r]+=b<0?-b:b;m[r]+=($$9>$$10);if($$9>p[r])p[r]=$$9;if($$10>q[r])q[r]=$$10} \
	  END{for(r in n)print r,n[r],u[r]/n[r],v[r]/n[r],m[r],p[r],q[r]}' "$(BUILD_DIR)/bend-fit.tsv"

.PHONY: test-bend
test-bend: $(BUILD_DIR)/calibrate_range
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/bend.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for h in 164 548 1060 484;do printf '0 0 1024 %d 2048\n1 0 1024 %d 2048\n' "$$h" "$$h";done |"$<" --bend >"$$t/test" 2>"$$t/log"; \
	paste "$$t/test" "$$t/log" | awk 'NR<=4&&($$6!=0.25||$$7!=0.125){exit 1}NR==5&&($$6!=0.125||$$7!=0.125){exit 1} \
	  NR==4&&$$3!=77.0625{exit 1}NR==7&&$$6!=0.125{exit 1}END{if(NR!=8)exit 1}'; \
	printf '0 0 1024 548 2048\n1 0 1024 164 2048\n2 1 1024 164 2048\n' |"$<" --bend 2>"$$t/log" | \
	  awk 'NR==2&&$$3!=21.78125{exit 1} NR==3&&$$3!=20.5{exit 1}END{if(NR!=3)exit 1}'

.PHONY: fit-drift
fit-drift: $(BUILD_DIR)/calibrate_range calibrate-range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/drift.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'NR>1{print $$3,$$4,$$5,$$6,$$9}' "$(EXPECTED_LOG)"|"$<" --drift >"$$t/run" 2>"$$t/log"; \
	paste <(tail -n +2 "$(BUILD_DIR)/calibrated.tsv") "$$t/run" "$$t/log" | \
	awk 'NF!=14||$$3!=$$8||$$3!=$$12||$$7!=$$11||$$5!=$$9||$$10<5||$$13<0||$$14<0||$$14>0.5||$$14>$$13||($$13<=0.5&&$$14!=$$13){exit 1} \
	  BEGIN{OFS="\t"}{print $$1,$$2,$$3,$$4,$$5,$$6,$$7,$$10,$$13,$$14} END{if(NR!=4812)exit 1}' >"$$t/out"; \
	mv "$$t/out" "$(BUILD_DIR)/drift-fit.tsv"; \
	awk '{r=$$2;n[r]++;a=$$7-$$6;b=$$7-$$8;u[r]+=a<0?-a:a;v[r]+=b<0?-b:b;m[r]+=($$9>$$10);if($$9>p[r])p[r]=$$9;if($$10>q[r])q[r]=$$10} \
	  END{for(r in n)print r,n[r],u[r]/n[r],v[r]/n[r],m[r],p[r],q[r]}' "$(BUILD_DIR)/drift-fit.tsv"

.PHONY: test-fit-drift
test-fit-drift: $(BUILD_DIR)/calibrate_range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/drift.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for y in 2048 40;do \
	  awk -v y=$$y 'BEGIN{for(i=0;i<10;i++)print i,(i==6),1024,548,y;print 0,0,1024,548,y}' | "$<" --drift >"$$t/run" 2>"$$t/log"; \
	  paste "$$t/run" "$$t/log" | awk -v y=$$y 'BEGIN{v=y==40?34.25:102.75} \
	    NF!=7||$$7>0.5||($$1==5&&($$6<=0.5||$$7!=0.5||$$3!=v)){exit 1} \
	    $$1==7&&($$3!=v||$$7<=0||$$7>0.125){exit 1} $$1==8&&($$3-v)*(y-548)<=0{exit 1} \
	    !$$1&&$$3!=68.5{exit 1}END{if(NR!=11)exit 1}';done

.PHONY: fit-damp
fit-damp: $(BUILD_DIR)/calibrate_range calibrate-range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/damp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'NR>1{print $$3,$$4,$$5,$$6,$$9}' "$(EXPECTED_LOG)"|"$<" --damp >"$$t/run" 2>"$$t/log"; \
	paste <(tail -n +2 "$(BUILD_DIR)/calibrated.tsv") "$$t/run" "$$t/log" | \
	awk 'NF!=14||$$3!=$$8||$$3!=$$12||$$7!=$$11||$$5!=$$9||$$10<5||$$13<0||$$14<0||$$14<0.0625||$$14>1||(!$$3&&($$13!=1||$$14!=1)){exit 1} \
	  BEGIN{OFS="\t"}{print $$1,$$2,$$3,$$4,$$5,$$6,$$7,$$10,$$13,$$14} END{if(NR!=4812)exit 1}' >"$$t/out"; \
	mv "$$t/out" "$(BUILD_DIR)/damp-fit.tsv"; \
	awk '{r=$$2;n[r]++;a=$$7-$$6;b=$$7-$$8;u[r]+=a<0?-a:a;v[r]+=b<0?-b:b;m[r]+=($$9>$$10);if($$9>p[r])p[r]=$$9;if($$10>q[r])q[r]=$$10} \
	  END{for(r in n)print r,n[r],u[r]/n[r],v[r]/n[r],m[r],p[r],q[r]}' "$(BUILD_DIR)/damp-fit.tsv"

.PHONY: test-damping
test-damping: $(BUILD_DIR)/calibrate_range
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/damp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	printf '%s\n' '0 0 1024 548 2048' '1 0 1024 548 2048' '2 0 1024 548 40' '3 1 1024 548 2048' '4 0 1024 164 40' '0 0 1024 548 40' | \
	  "$<" --damp >"$$t/run" 2>"$$t/log"; \
	paste "$$t/run" "$$t/log" | awk 'NF!=7||$$1!=$$5{exit 1} NR==2&&($$3!=102.75||$$7!=1){exit 1} \
	  NR==3&&($$3!=137||$$6!=1||$$7!=0.75){exit 1} NR>=4&&($$6!=(NR==5?0.75:1)||$$7!=$$6){exit 1}END{if(NR!=6)exit 1}'

SCALE_ROOT ?= $(BUILD_DIR)
.PHONY: test-scale-risk scale-risk
test-scale-risk: $(BUILD_DIR)/distortion
	@set -euo pipefail; \
	awk 'BEGIN{for(i=0;i<3;i++){printf "%d %d 8",i<2,i==0?6:10;for(j=0;j<20;j++)printf " 0";print ""}}' | "$<" --risk | \
	  awk 'NF!=4||$$2!=2||$$3!=2||$$4!=2{exit 1}END{if(NR!=3)exit 1}'; \
	for b in nan inf 300;do if awk -v b="$$b" 'BEGIN{printf "1 0 %s",b;for(i=0;i<20;i++)printf " 0";print ""}'| "$<" --risk >/dev/null;then exit 1;fi;done

scale-risk: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; g="$(GALLERY)";d="$(BUILD_DIR)/distortion-fit";test ! -d "$$g/.evaluating"; \
	t=$$(mktemp -d "$$d/scales.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for x in coarse middle fine;do b="$(SCALE_ROOT)/layer-$$x";for r in $(COST_RATES);do \
	  : >"$$t/labels";for c in sample-10s-2160p video sample-10s;do \
	    f=$$c"_"$$r; (cd "$$g";shasum -a 256 "$$f.aaa")|cmp - "$$b/$$f.sha256"; \
	    file="$$g/$$f.json"; $(metric_frames) >"$$t/full";file="$$b/$$f.json"; $(metric_frames) >"$$t/mute"; \
	    paste "$$t/full" "$$t/mute"|awk -v c="$$c" 'NF!=6||$$1!=NR-1||$$1!=$$4{exit 1} \
	      {printf "%s %d %.9f %.9f\n",c,$$1,$$2-$$5,$$3-$$6}END{if(NR!=(c=="sample-10s"?303:300))exit 1}' >>"$$t/labels"; \
	  done;for j in 3 4;do \
	    metric=vmaf;test $$j = 3||metric=neg; \
	    paste "$$t/labels" "$$d/observations_$$r.tsv"|awk -v j=$$j 'NF!=28||$$1!=$$5||$$2!=$$6{exit 1} \
	      {printf "%d %s",$$2<100,$$j;for(i=9;i<=28;i++)printf " %s",$$i;print ""}' >"$$t/first"; \
	    "$<" <"$$t/first" >"$$t/center"; \
	    paste "$$t/labels" "$$t/first" "$$t/center"|awk 'NF!=30||$$27!=NR-1{exit 1} \
	      {printf "%d %s %s" ,($$2>=100&&$$2<200),$$6,$$29;for(i=7;i<=26;i++)printf " %s",$$i;print ""}' >"$$t/second"; \
	    "$<" --risk <"$$t/second" >"$$t/risk"; \
	    awk '!$$1{$$2=99}{print}' "$$t/second" | "$<" --risk >"$$t/relabel"; cmp <(cut -d' ' -f1-3 "$$t/relabel") <(cut -d' ' -f1-3 "$$t/risk"); \
	    paste "$$t/labels" "$$t/center" "$$t/risk"|awk -v x="$$x" -v r="$$r" -v m="$$metric" \
	      'NF!=12||$$5!=NR-1||$$9!=$$5||$$11<0||($$12-sqrt(($$7-$$8)^2))^2>1e-10{exit 1} \
	       $$2>=200{print x,r,m,$$1,$$2,$$8,$$7,$$10,$$11,$$12;n++}END{if(n!=303||NR!=903)exit 1}' >>"$$t/result"; \
	  done;done;done;test "$$(wc -l <"$$t/result")" = 7272; \
	mv "$$t/result" "$$d/scale-risk.tsv"; \
	awk '{k=$$1" "$$2" "$$3;n[k]++;a[k]+=($$8-$$10)^2;b[k]+=($$9-$$10)^2}END{for(k in n)print k,sqrt(a[k]/n[k]),sqrt(b[k]/n[k])}' "$$d/scale-risk.tsv"|sort

.PHONY: confidence-fit
confidence-fit: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/confidence.XXXXXX"); trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES); do \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} {$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}END{if(NR!=903)exit 1}' "$$d/observations_$$r.tsv" >"$$t/in"; \
	  "$<" --confidence <"$$t/in" >"$$t/pred" 2>"$$t/log"; \
	  awk '!$$1{$$2=99}{print}' "$$t/in" | "$<" --confidence >"$$t/other" 2>"$$t/check"; \
	  cmp "$$t/check" "$$t/log";cmp <(cut -d' ' -f1-3 "$$t/pred") <(cut -d' ' -f1-3 "$$t/other"); \
	  awk 'NF!=3||$$1!=NR-1||$$2<0||$$3<0||$$3>1.5||(!$$2&&$$3){exit 1}END{if(NR!=12800)exit 1}' "$$t/log"; \
	  paste "$$t/in" "$$t/pred" "$$d/future_$$r.tsv" | awk -v r="$$r" 'NF!=30||$$23!=NR-1||$$23!=$$27||$$26!=$$30||$$24!=$$28||$$25!~/^[-+0-9.eE]+$$/{exit 1} \
	    !$$1{a+=($$29-$$30)^2;b+=($$25-$$26)^2;n++}END{if(NR!=903||n!=303)exit 1;print r,n,sqrt(a/n),sqrt(b/n)}'; \
	  mv "$$t/log" "$$d/confidence_$$r.log";mv "$$t/pred" "$$d/confidence_$$r.tsv"; \
	done

.PHONY: test-confidence-fit
test-confidence-fit: $(BUILD_DIR)/distortion
	@set -euo pipefail; export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/conf.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{for(i=0;i<4;i++){printf "1 %d %s",i<2?1:3,i<2?0:0.015625;for(j=1;j<20;j++)printf " 0";print ""}}' | \
	  "$<" --confidence >/dev/null 2>"$$t/log"; \
	awk 'NR==1&&($$2!=2||$$3!=1){exit 1} NR==2&&($$2||$$3){exit 1} NR==11&&($$2!=4||$$3){exit 1}END{if(NR!=12800)exit 1}' "$$t/log"

$(BUILD_DIR)/reset_confidence: tests/reset_confidence.ll Makefile
	@set -euo pipefail;mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-reset-confidence reset-confidence
test-reset-confidence: $(BUILD_DIR)/reset_confidence
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '0 1 1 0' '1 0 1 1' '2 1 1 2' '3 0 1 2' '0 0 1 2'|"$<"| \
	  awk 'NF!=4||(!$$1&&($$2!=0.5||$$3!=0.5))||($$1==2&&($$2!=$$3||($$3-5/6)^2>1e-18))||($$1==3&&(($$2-0.625)^2>1e-18||($$3-5/12)^2>1e-18)){exit 1}END{if(NR!=5)exit 1}'; \
	for x in '1 0 1 1' '0 2 1 0' '0 0 nan 0' '0 1 1 -1' '0 1 1';do if echo "$$x"|"$<" >/dev/null;then exit 1;fi;done

reset-confidence: $(BUILD_DIR)/reset_confidence
	@set -euo pipefail;export LC_ALL=C;d="$(BUILD_DIR)/distortion-fit";t=$$(mktemp -d "$$d/cal.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'NR==FNR{if(NR>1){if($$3!=n[$$1,$$2]++||$$5!~/^[01]$$/)exit 1;k[$$1,$$2,$$3]=$$5}next} \
	  {id=$$1 SUBSEP $$2 SUBSEP $$3 SUBSEP $$4;if(NF!=10||$$5!=200+seen[id]++||!(($$4,$$2,$$5) in k))exit 1; \
	   print $$5-200,k[$$4,$$2,$$5],$$9,$$10}END{if(FNR!=7272)exit 1}' "$(GALLERY)/packet-trace.tsv" "$$d/scale-risk.tsv" >"$$t/in"; \
	"$<" <"$$t/in" >"$$t/out";awk '{$$2=0;print}' "$$t/in" |"$<" >"$$t/control"; \
	awk '$$1%10==9{$$4=99}{print}' "$$t/in" |"$<" >"$$t/probe"; \
	paste "$$d/scale-risk.tsv" "$$t/in" "$$t/out" "$$t/control" "$$t/probe"|awk 'BEGIN{OFS="\t"} \
	  NF!=26||$$11!=$$15||$$16!=$$20||$$20!=$$21||$$18!=($$10<=1)||$$17<0||$$17>1||($$11<10&&($$16!=$$24||$$17!=$$25)){exit 1} \
	  {print $$1,$$2,$$3,$$4,$$5,$$12,$$16,$$17,$$18}END{if(NR!=7272)exit 1}' >"$$t/result"; \
	mv "$$t/result" "$$d/reset-confidence.tsv"; \
	awk '{r=$$2;n[r]++;a[r]+=($$7-$$9)^2;b[r]+=($$8-$$9)^2;m[r]+=($$7!=$$8)}END{for(r in n)print r,n[r],m[r],a[r]/n[r],b[r]/n[r]}' "$$d/reset-confidence.tsv"

$(BUILD_DIR)/fusion: tests/fusion.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

FUSION_ROOT ?= $(BUILD_DIR)
FUSION_MASKS := all cm cf coarse mf middle fine
.PHONY: fusion-report test-fusion
test-fusion: $(BUILD_DIR)/fusion
	@set -euo pipefail; export LC_ALL=C; \
	printf '%s\n' '5 6 7 8 9 10 11 12' '0 0 0 0 0 0 6 6' '0 0 0 0 0 0 0 9' '10 8 8 6 8 6 6 4' | "$<" | \
	  awk 'NR==1&&($$8!=0||$$9!=4||$$10!=2||$$11!=1){exit 1} NR==2&&($$4!=6||$$8!=6||$$9!=3||$$10!=3||$$11){exit 1} \
	    NR==3&&($$7!=9||$$8!=9||$$9!=3||$$10!=3||$$11!=3){exit 1} NR==4&&($$8||$$9!=-2||$$10!=-2||$$11!=-2){exit 1} END{if(NR!=4)exit 1}'; \
	for x in inf nan -1 abc '';do if echo "0 1 2 3 4 5 6 $$x"|"$<" >/dev/null;then exit 1;fi;done; \
	echo 'PASS: independent, pair, triple, negative and malformed scores'

fusion-report: $(BUILD_DIR)/fusion $(addprefix $(BUILD_DIR)/mute_,$(FUSION_MASKS)) check-matrix
	@set -euo pipefail; export LC_ALL=C; g="$(GALLERY)";root="$(FUSION_ROOT)";test ! -d "$$g/.evaluating"; \
	t=$$(mktemp -d "$$root/union.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'NR>1&&($$2==100||$$2==250||$$2==3000||$$2==10000){print $$1,$$2,$$3,$$5,$$6,$$7}' "$$g/results.tsv" >"$$t/full"; \
	test "$$(wc -l <"$$t/full")" = 16; set --; \
	for x in $(FUSION_MASKS); do \
	  d="$$root/layer-$$x";shasum -a 256 "$(BUILD_DIR)/mute_$$x"|cmp - "$$d/program.sha256"; \
	  awk 'NR==FNR{c[FNR]=$$1;r[FNR]=$$2;b[FNR]=$$3;for(j=4;j<=6;j++)v[FNR,j]=$$j;next} FNR==1{next} \
	    {i=FNR-1;if(NF!=9||c[i]!=$$1||r[i]!=$$2||b[i]!=$$3)exit 1;for(j=4;j<=6;j++)if($$j!~/^[0-9]+([.][0-9]+)?$$/||$$(j+3)!~/^-?[0-9]+([.][0-9]+)?$$/||(v[i,j]-$$j-$$(j+3))^2>1e-12)exit 1;print $$4,$$5,$$6} \
	    END{if(FNR!=17)exit 1}' "$$t/full" "$$d/rgb.tsv" >"$$t/$$x";set -- "$$@" "$$t/$$x"; \
	done; \
	while read -r c r rest;do f=$$c"_"$$r;(cd "$$g";shasum -a 256 "$$f.aaa") >"$$t/sum"; \
	  for x in $(FUSION_MASKS);do cmp "$$t/sum" "$$root/layer-$$x/$$f.sha256";done;done <"$$t/full"; \
	paste "$$t/full" "$$@" | awk -v labels="$$t/labels" 'BEGIN{split("vmaf neg rgb",m," ")}NF!=27{exit 1} \
	  {for(i=1;i<=3;i++){print $$1"\t"$$2"\t"m[i] >labels;for(j=0;j<7;j++)printf "%s ",$$(6+i+3*j);print $$(3+i)}}' >"$$t/sets"; \
	"$<" <"$$t/sets" >"$$t/scores"; \
	paste "$$t/sets" "$$t/scores"|awk 'NF!=19||($$8-$$1-$$17-$$18-$$19)^2>1e-14||($$8-$$1-$$9-$$10-$$11-$$16)^2>1e-14{exit 1}END{if(NR!=48)exit 1}'; \
	printf 'clip\trate\tmetric\tcoarse\tmiddle\tfine\tcm\tcf\tmf\ttriple\tfusion\tshare_c\tshare_m\tshare_f\n' >"$$t/result"; \
	paste "$$t/labels" "$$t/scores" >>"$$t/result"; mv "$$t/result" "$$root/fusion.tsv"

$(BUILD_DIR)/choose_fit: tests/choose_fit.ll Makefile
	@set -euo pipefail; mkdir -p "$(BUILD_DIR)"; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-choose-fit choose-fit
test-choose-fit: $(BUILD_DIR)/choose_fit
	@set -euo pipefail;export LC_ALL=C; t=$$(mktemp -d "$(BUILD_DIR)/pick.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'BEGIN{for(i=0;i<150;i++)print "5 7 6 5 5 4 3"}' >"$$t/in"; \
	"$<" <"$$t/in"|grep -Fxq '2 4 0'; \
	awk '{print "5 5 5 5 5 5 5"}' "$$t/in" | "$<"|grep -Fxq '0 0 0'; \
	for edit in '1d' '1p' '1s/7/nan/' '1s/5/inf/';do if sed "$$edit" "$$t/in" |"$<" >/dev/null;then exit 1;fi;done

choose-fit: $(BUILD_DIR)/choose_fit $(BUILD_DIR)/distortion
	@set -euo pipefail;export LC_ALL=C;d="$(BUILD_DIR)/distortion-fit"; \
	t=$$(mktemp -d "$$d/models.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	names="plain visits trust slope adam confidence"; \
	for r in $(COST_RATES);do \
	  f="$$d/observations_$$r.tsv"; \
	  awk 'NF!=24||$$2!=n[$$1]++{exit 1} $$2<200{$$3=($$2<150);sub(/^[^ ]+ [^ ]+ /,"");print;count++}END{if(NR!=903||count!=600)exit 1}' "$$f" >"$$t/train"; \
	  awk '!$$1{print $$2}' "$$t/train" >"$$t/target"; \
	  for name in $$names;do opt=;test "$$name" = plain||opt=--"$$name"; \
	    "$(BUILD_DIR)/distortion" $$opt <"$$t/train" 2>"$$t/log" |awk '$$1!=NR-1||NF!=4{exit 1}$$1%200>=150{print $$3}END{if(NR!=600)exit 1}' >"$$t/$$name";done; \
	  paste "$$t"/{target,plain,visits,trust,slope,adam,confidence} >"$$t/panel"; \
	  "$<" <"$$t/panel" >"$$t/pick";read -r id base selected <"$$t/pick"; \
	  name=$$(echo "$$names"|cut -d' ' -f$$((id+1)));opt=;test "$$name" = plain||opt=--"$$name"; \
	  awk '{$$3=($$2<200);sub(/^[^ ]+ [^ ]+ /,"");print}' "$$f" >"$$t/refit"; \
	  "$(BUILD_DIR)/distortion" $$opt <"$$t/refit" 2>"$$t/log" >"$$t/out"; \
	  awk '!$$1{$$2=99}{print}' "$$t/refit"|"$(BUILD_DIR)/distortion" $$opt 2>"$$t/replay"|cut -d' ' -f1-3|cmp - <(cut -d' ' -f1-3 "$$t/out"); \
	  paste "$$f" "$$t/out" "$$d/future_$$r.tsv" |awk -v r="$$r" -v name="$$name" -v x="$$base" -v y="$$selected" \
	    'NF!=32||$$25!=NR-1||$$29!=$$25||$$28!=$$32||y>x{exit 1} $$2>=200{a+=($$31-$$32)^2;b+=($$27-$$28)^2;n++} \
	     END{if(n!=303)exit 1;print r,name,sqrt(x),sqrt(y),sqrt(a/n),sqrt(b/n)}' |tee -a "$$t/index"; \
	  mv "$$t/panel" "$$d/validation_$$r.tsv";mv "$$t/out" "$$d/refit_$$r.tsv"; \
	done;mv "$$t/index" "$$d/choices.tsv"

$(BUILD_DIR)/early_state: tests/early_state.ll $(BUILD_DIR)/joint_replay $(BUILD_DIR)/mlir_nash_adapt.o Makefile
	@set -euo pipefail; \
	$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/joint_replay.kernel.o $(BUILD_DIR)/mlir_nash_adapt.o $(LINK_FLAGS) -o "$@"

.PHONY: early-state-check
early-state-check: $(BUILD_DIR)/early_state
	@set -euo pipefail;export LC_ALL=C;d="$(JOINT_RECORDS)";t=$$(mktemp -d "$(BUILD_DIR)/early.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES);do for c in video sample-10s sample-10s-2160p;do \
	  f=$$c"_"$$r;n=300;test "$$c" != sample-10s||n=303;test "$$(wc -c <"$$d/$$f.bin")" = $$((1548*n)); \
	  "$<" <"$$d/$$f.bin" |awk -v c="$$c" -v r="$$r" 'NF!=5||$$1!=NR-1||$$2!~/^[01]$$/||(!$$2&&$$4!=$$5){exit 1} \
	    {print c,r,$$0} END{if(NR!=32)exit 1}' >>"$$t/all"; \
	done;done; \
	head -c 49536 "$$d/video_100.bin" >"$$t/short";if "$<" <"$$t/short" >/dev/null;then exit 1;fi; \
	cp "$$d/video_100.bin" "$$t/tamper"; printf '\377\177' |dd of="$$t/tamper" bs=1 seek=309648 conv=notrunc 2>/dev/null; \
	if "$<" <"$$t/tamper" >"$$t/leak"||test -s "$$t/leak";then exit 1;fi; \
	head -c 1548 "$$d/video_100.bin"|tail -c 1547 >"$$t/body"; \
	for i in {0..32};do printf '%b' "$$(printf '\\%03o' "$$i")";cat "$$t/body";done | \
	  "$<"|awk 'NF!=5||$$2||$$3!=$$4||$$4!=$$5{exit 1}END{if(NR!=32)exit 1}'; \
	test "$$(wc -l <"$$t/all")" = 384;mv "$$t/all" "$(BUILD_DIR)/early-state.tsv"; \
	awk '{r=$$2;n[r]++;k[r]+=$$4;a[r]+=$$5;b[r]+=$$6;z[r]+=$$7;w[r]+=($$6>$$5)}END{for(r in n)print r,n[r],k[r],w[r],a[r],b[r],z[r]}' "$(BUILD_DIR)/early-state.tsv"

$(BUILD_DIR)/dynamics: tests/dynamics.ll tests/joint_replay.ll $(BUILD_DIR)/joint_replay $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/history_bits.o tests/scale_state.ll Makefile
	@set -euo pipefail; n=0; $(prepare_history)

define prepare_history
	{ sed '/^  %success = call i1 @temporal/i\  %accepted = call i1 @study(ptr %q,i64 %key,i64 %frame)\n  br i1 %accepted,label %confirmed,label %bad\nconfirmed:' tests/joint_replay.ll | \
	  sed 's/\[%wide,%predict\]/[%wide,%confirmed]/;s/br i1 %has, label %flags, label %skip/br i1 %has, label %flags, label %bad/'; sed "s|^@variant = internal constant i32 0|@variant = internal constant i32 $$n|" "$<"; cat tests/scale_state.ll; } | \
	  $(OPT) $(OPT_FLAGS) - | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/joint_replay.kernel.o $(filter %.o,$^) $(LINK_FLAGS) -o "$@"
endef

HISTORY_VARIANTS := velocity prefix-vector innovation-gain level-offset confidence-history shared-scale adaptive-precision shared-floor recurrent-edge bounded-edge storage-edge
$(BUILD_DIR)/dynamics-%: tests/dynamics.ll tests/joint_replay.ll $(BUILD_DIR)/joint_replay $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/history_bits.o tests/scale_state.ll Makefile
	@set -euo pipefail; n=0; for x in $(HISTORY_VARIANTS);do n=$$((n+1));test "$$x" != "$*" || break;done;test "$$x" = "$*"; \
	$(prepare_history)

define measure_history
	@set -euo pipefail;export LC_ALL=C AAA_WEIGHTS="$(GALLERY_WEIGHTS)";d="$(JOINT_RECORDS)"; \
	t=$$(mktemp -d "$(BUILD_DIR)/history.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES);do for c in video sample-10s sample-10s-2160p;do \
	  f=$$c"_"$$r;n=300;test "$$c" != sample-10s||n=303; \
	  (cd "$$d"; shasum -a 256 "$$f.aaa")|cmp - <(grep " $$f.aaa$$" "$(GALLERY)/outputs.sha256"); \
	  keys=$$(awk -v c="$$c" -v r="$$r" -v n="$$n" '$$1==c&&$$2==r{if($$3!=i++||$$5!~/^[01]$$/)exit 1;printf "%s",$$5}END{if(i!=n)exit 1}' "$(GALLERY)/packet-trace.tsv"); \
	  AAA_TRACE_KEYS="$$keys" "$<" <"$$d/$$f.bin" >"$$t/trace" 2>"$$t/data"; \
	  awk -v c="$$c" -v r="$$r" -v n="$$n" -v mode="$@" '$$1=="CDF"{if(NF!=4||$$2!=j++||$$4<3*$$3||$$4>12*$$3)exit 1;print c,r,$$2,$$3,$$4}END{if((mode=="adaptive-precision"||mode=="shared-floor"||mode=="bounded-edge"||mode=="storage-edge"||mode=="recurrent-edge")&&j!=n)exit 1}' "$$t/trace" >>"$$t/widths"; \
	  awk -v c="$$c" -v r="$$r" -v n="$$n" 'NF!=6||$$1!=NR-1||$$3<5||$$4<5||($$2&&($$3!=$$4||$$5!=$$6)){exit 1} \
	    {print c,r,$$0}END{if(NR!=n)exit 1}' "$$t/data" >>"$$t/all"; \
	done;done; \
	if test -s "$$t/widths";then mv "$$t/widths" "$(BUILD_DIR)/$@.widths";fi; \
	mv "$$t/all" "$(BUILD_DIR)/$@.tsv"; \
	awk '{r=$$2;a[r]+=$$5;b[r]+=$$6;x[r]+=$$7;y[r]+=$$8}END{for(r in a)print r,a[r],b[r],x[r],y[r]}' "$(BUILD_DIR)/$@.tsv"

endef
.PHONY: two-past velocity
two-past: $(BUILD_DIR)/dynamics check-checkpoint
	$(measure_history)
velocity: $(BUILD_DIR)/dynamics-velocity check-checkpoint
	$(measure_history)

.PHONY: test-two-past
test-two-past: $(BUILD_DIR)/dynamics check-checkpoint
	@set -euo pipefail;export AAA_WEIGHTS="$(GALLERY_WEIGHTS)";d="$(JOINT_RECORDS)";f="$$d/video_100.bin"; \
	t=$$(mktemp -d "$(BUILD_DIR)/pairlag.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for flags in 0 1 1x;do if AAA_TRACE_KEYS="$$flags" "$<" <"$$f" >/dev/null 2>&1;then exit 1;fi;done; \
	export AAA_TRACE_KEYS=$$(printf '%0300d' 0|tr 0 1); \
	"$<" <"$$f" >/dev/null 2>"$$t/data";awk '$$3!=$$4||$$5!=$$6{exit 1}END{if(NR!=300)exit 1}' "$$t/data"; \
	head -c 16383 "$$AAA_WEIGHTS" >"$$t/short";if AAA_WEIGHTS="$$t/short" "$<" <"$$f" >/dev/null 2>&1;then exit 1;fi; \
	echo 'PASS: reset identity, key sequence and short weights'

.PHONY: prefix-vector
prefix-vector: $(BUILD_DIR)/dynamics-prefix-vector check-checkpoint
	$(measure_history)

.PHONY: innovation-gain
innovation-gain: $(BUILD_DIR)/dynamics-innovation-gain check-checkpoint
	$(measure_history)

$(BUILD_DIR)/recovery-%: tests/masked.ll tests/joint_replay.ll $(BUILD_DIR)/joint_replay $(BUILD_DIR)/mlir_nash_adapt.o Makefile
	@set -euo pipefail; \
	case "$*" in masked) mode=0;; concentrated) mode=1;; buffered) mode=2;; surprise) mode=3;; balanced) mode=4;; guarded) mode=5;; growing) mode=6;; energy) mode=7;; *) exit 1;; esac; \
	{ sed '/^  %success = call i1 @temporal/i\  %accepted = call i1 @mask(ptr %q,ptr %h,i64 %key,i64 %frame)\n  br i1 %accepted,label %confirmed,label %bad\nconfirmed:' tests/joint_replay.ll | \
	  sed 's/\[%wide,%predict\]/[%wide,%confirmed]/;s/br i1 %has, label %flags, label %skip/br i1 %has, label %flags, label %bad/';sed "s|^@recovery_mode = internal constant i32 0|@recovery_mode = internal constant i32 $$mode|" "$<"; }| \
	  $(OPT) $(OPT_FLAGS) - | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/joint_replay.kernel.o $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: masked-recovery energy-recovery growing-recovery guarded-recovery balanced-recovery surprise-recovery buffered-recovery concentrated-recovery
masked-recovery concentrated-recovery buffered-recovery surprise-recovery balanced-recovery guarded-recovery growing-recovery energy-recovery: %-recovery: $(BUILD_DIR)/recovery-%
	@set -euo pipefail;export LC_ALL=C;d="$(JOINT_RECORDS)"; \
	t=$$(mktemp -d "$(BUILD_DIR)/mask.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES);do for c in video sample-10s sample-10s-2160p;do \
	  f=$$c"_"$$r;n=300;test "$$c" != sample-10s||n=303; \
	  (cd "$$d"; shasum -a 256 "$$f.aaa")|cmp - <(grep " $$f.aaa$$" "$(GALLERY)/outputs.sha256"); \
	  keys=$$(awk -v c="$$c" -v r="$$r" -v n="$$n" '$$1==c&&$$2==r{if($$3!=i++||$$5!~/^[01]$$/)exit 1;printf "%s",$$5}END{if(i!=n)exit 1}' "$(GALLERY)/packet-trace.tsv"); \
	  AAA_TRACE_KEYS="$$keys" "$<" <"$$d/$$f.bin" >"$$t/trace" 2>"$$t/data"; \
	  awk -v c="$$c" -v r="$$r" -v mode="$*" '$$1=="ENERGY"{if(NF!=5||pending||$$4<0||$$5!=($$4>5*$$3))exit 1;pending=1;f=$$2;l=$$3;print c,r,$$0} \
	    $$1=="REPLAY"&&mode=="energy"{if(!pending||f!=$$2||l!=$$2-$$3+1)exit 1;pending=0}END{if(pending)exit 1}' "$$t/trace" >>"$$t/energy"; \
	  awk -v c="$$c" -v r="$$r" -v mode="$*" '$$1=="GUARD"{if(NF!=5||pending||$$5!=($$4<=$$3))exit 1;pending=1;f=$$2;print c,r,$$0} \
	    $$1=="REPLAY"&&mode=="guarded"{if(!pending||f!=$$2)exit 1;pending=0}END{if(pending)exit 1}' "$$t/trace" >>"$$t/guards"; \
	  awk -v mode="$*" 'BEGIN{n=0}$$1=="RANK"{if($$2!=n||NF!=4||$$3<0)exit 1;loss[n]=$$3;pick[n++]=$$4} \
	    $$1=="REPLAY"&&mode~/^(surprise|balanced|guarded)$$/ {if(n!=16)exit 1;for(j=0;j<n;j++){rank=0;for(k=0;k<n;k++)if(mode=="surprise"||int(k/8)==int(j/8))if(loss[k]>loss[j]||(loss[k]==loss[j]&&k<j))rank++;if(pick[j]!=(mode=="guarded"?rank%4!=1:rank<(mode=="surprise"?8:4)))exit 1}n=0}END{if(n)exit 1}' "$$t/trace"; \
	  awk -v c="$$c" -v r="$$r" -v keys="$$keys" -v mode="$*" 'BEGIN{for(i=1;i<=length(keys);i++){if(substr(keys,i,1)==1)a=0;else if(++a%16==0||((mode=="growing"||mode=="energy")&&(a==4||a==8)))expect[i-1]=a}} \
	    $$1=="REPLAY"{if(NF!=4||!($$2 in expect)||$$4!=expect[$$2]||$$3!=$$2-($$4<16?$$4:16)+1)exit 1;delete expect[$$2];print c,r,$$2,$$3,$$4} \
	    END{if(mode!="masked"&&mode!="concentrated")for(k in expect)exit 1}' "$$t/trace" >>"$$t/checked"; \
	  awk -v c="$$c" -v r="$$r" -v n="$$n" 'NF!=9||$$1!=int((NR-1)/10)||$$3!=(NR-1)%10||($$2&&($$5||$$6))||($$4==$$6&&$$9!=0){exit 1} \
	    {for(i=7;i<=9;i++)if($$i!~/^[0-9.eE+-]+$$/)exit 1;print c,r,$$0}END{if(NR!=10*n)exit 1}' "$$t/data" >>"$$t/all"; \
	done;done; \
	mv "$$t/guards" "$(BUILD_DIR)/$*.guards"; \
	mv "$$t/energy" "$(BUILD_DIR)/$*.energy"; \
	mv "$$t/checked" "$(BUILD_DIR)/$*.replay"; \
	mv "$$t/all" "$(BUILD_DIR)/$*.tsv"; \
	awk '{r=$$2;n[r]++;a[r]+=$$9;b[r]+=$$10;c[r]+=$$11;x[r]+=($$6==$$7);y[r]+=($$6==$$8)}END{for(r in n)print r,n[r],a[r],b[r],c[r],x[r],y[r]}' "$(BUILD_DIR)/$*.tsv"

.PHONY: level-offset
level-offset: $(BUILD_DIR)/dynamics-level-offset check-checkpoint
	$(measure_history)

.PHONY: confidence-history
confidence-history: $(BUILD_DIR)/dynamics-confidence-history check-checkpoint
	$(measure_history)

# Override the two scale reads in the replay executable only.
$(BUILD_DIR)/history_bits.o: src/llvm/bitstream.ll Makefile
	@set -euo pipefail;test "$$(grep -c '^  %sig = load float, ptr %p_sig, align 4' "$<")" = 2; \
	{ sed -e "s/%bound = call i32 @partition(/%bound = call i32 @precision_split(/" -e "s/define internal i32 @partition(/define i32 @partition(/" -e 's/^  %sig = load float, ptr %p_sig, align 4/  %original = load float, ptr %p_sig, align 4\n  %sig = call float @predicted_sigma(i64 %c,float %original)/' "$<"; \
	  echo "declare i32 @precision_split(i32,i32)"; echo 'declare float @predicted_sigma(i64,float)'; }| $(OPT) $(OPT_FLAGS) - | $(LLC) $(LLC_FLAGS) -o "$@"

.PHONY: shared-scale
shared-scale: $(BUILD_DIR)/dynamics-shared-scale check-checkpoint
	$(measure_history)

.PHONY: adaptive-precision
adaptive-precision: $(BUILD_DIR)/dynamics-adaptive-precision check-checkpoint
	$(measure_history)

.PHONY: shared-floor
shared-floor: $(BUILD_DIR)/dynamics-shared-floor check-checkpoint
	$(measure_history)

$(BUILD_DIR)/parameter_delta: tests/parameter_delta.ll Makefile $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

DELTA_BASE ?= $(GALLERY_WEIGHTS)
.PHONY: delta-pack delta-unpack test-delta delta-corpus
delta-pack delta-unpack: $(BUILD_DIR)/parameter_delta
	@set -euo pipefail; dst="$(DELTA_OUTPUT)";test -n "$$dst";test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	cp "$(DELTA_BASE)" "$$t/base";cp "$(DELTA_INPUT)" "$$t/src";test "$$(wc -c <"$$t/base")" -eq 16384; \
	digest() { shasum -a 256 <"$$1"|cut -c1-64|tr -d '\n'; }; \
	if test "$@" = delta-pack;then \
	  { digest "$$t/base";digest "$$t/src";cat "$$t/base" "$$t/src"|"$<" pack; } >"$$t/out"; \
	  { cat "$$t/base";tail -c +129 "$$t/out"; }|"$<" unpack|cmp - "$$t/src"; \
	else \
	  digest "$$t/base"|cmp - <(head -c 64 "$$t/src"); \
	  { cat "$$t/base";tail -c +129 "$$t/src"; }|"$<" unpack >"$$t/out"; \
	  digest "$$t/out"|cmp - <(head -c 128 "$$t/src"|tail -c 64); \
	fi;ln "$$t/out" "$$dst"

test-delta: $(BUILD_DIR)/parameter_delta
	@set -euo pipefail; t=$$(mktemp -d "$(BUILD_DIR)/delta.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	head -c 16384 /dev/zero >"$$t/base";cp "$$t/base" "$$t/model"; \
	run() { $(MAKE) --no-print-directory -s "delta-$$1" DELTA_BASE="$$t/base" DELTA_INPUT="$$t/$$2" DELTA_OUTPUT="$$t/$$3"; }; \
	bad() { if run unpack "$$1" bad >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/bad"; }; \
	run pack model empty;test "$$(wc -c <"$$t/empty")" -eq 644; \
	printf '\200'|dd of="$$t/model" bs=1 seek=3 conv=notrunc 2>/dev/null; \
	printf '\001'|dd of="$$t/model" bs=1 seek=16380 conv=notrunc 2>/dev/null; \
	run pack model two;test "$$(wc -c <"$$t/two")" -eq 652;run unpack two check;cmp "$$t/check" "$$t/model"; \
	if run pack model two >/dev/null 2>&1;then exit 1;fi; \
	head -c 651 "$$t/two" >"$$t/short";bad short;{ cat "$$t/two";printf x; } >"$$t/trailing";bad trailing; \
	for k in 0 64 128 132 644;do cp "$$t/two" "$$t/mut";printf 'xxxx'|dd of="$$t/mut" bs=1 seek=$$k conv=notrunc 2>/dev/null;bad mut;done; \
	printf '\001'|dd of="$$t/base" bs=1 seek=0 conv=notrunc 2>/dev/null;bad two; \
	printf '\000\000\200\177'|dd of="$$t/model" bs=1 seek=4 conv=notrunc 2>/dev/null; \
	if run pack model inf >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/inf";echo 'PASS: model identity, exact bits, damage, stale base, nonfinite and exclusive output'

delta-corpus learned-corpus: $(BUILD_DIR)/delta_prior $(BUILD_DIR)/parameter_delta check-matrix check-checkpoint
	@set -euo pipefail; mode=$(@:-corpus=);d="$(GALLERY)";t=$$(mktemp -d "$(BUILD_DIR)/delta.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	while read -r c r rest;do test "$$c" != clip||continue;f="$$d/$$c"_"$$r.aaa"; \
	  head -c 16416 "$$f"|tail -c 16384 >"$$t/model"; \
	  $(MAKE) -s --no-print-directory $$mode-pack DELTA_INPUT="$$t/model" DELTA_OUTPUT="$$t/packed"; \
	  $(MAKE) -s --no-print-directory $$mode-unpack DELTA_INPUT="$$t/packed" DELTA_OUTPUT="$$t/check"; \
	  { head -c 32 "$$f";cat "$$t/check";tail -c +16417 "$$f"; }|cmp - "$$f"; \
	  n=$$(wc -c <"$$t/packed");echo "$$c $$r $$n $$((16384-n))" >>"$$t/data";rm "$$t/packed" "$$t/check"; \
	done <"$$d/results.tsv";test "$$(wc -l <"$$t/data")" -eq 16;mv "$$t/data" "$(BUILD_DIR)/$$mode.tsv"; \
	awk '{s[$$2]+=$$4}END{for(r in s)print r,s[r]}' "$(BUILD_DIR)/$$mode.tsv"

$(BUILD_DIR)/delta_prior: tests/delta_prior.ll $(BUILD_DIR)/llvm_bitstream.o $(BUILD_DIR)/mlir_nash_adapt.o $(BUILD_DIR)/joint_replay Makefile
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/joint_replay.kernel.o $(filter %.o,$^) $(LINK_FLAGS) -o "$@"

.PHONY: learned-pack learned-unpack test-learned-delta learned-corpus
learned-pack learned-unpack: $(BUILD_DIR)/delta_prior $(BUILD_DIR)/parameter_delta
	@set -euo pipefail; dst="$(DELTA_OUTPUT)";test -n "$$dst";test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	if test "$@" = learned-pack;then \
	  $(MAKE) --no-print-directory -s delta-pack DELTA_OUTPUT="$$t/plain"; \
	  "$<" pack <"$$t/plain" >"$$t/out";"$<" unpack <"$$t/out"|cmp - "$$t/plain"; \
	else \
	  cp "$(DELTA_INPUT)" "$$t/source";"$<" unpack <"$$t/source" >"$$t/plain"; \
	  "$<" pack <"$$t/plain"|cmp - "$$t/source"; \
	  $(MAKE) --no-print-directory -s delta-unpack DELTA_INPUT="$$t/plain" DELTA_OUTPUT="$$t/out"; \
	fi;ln "$$t/out" "$$dst"

test-learned-delta: $(BUILD_DIR)/delta_prior $(BUILD_DIR)/parameter_delta
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/kd.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	head -c 16384 /dev/zero >"$$t/base"; \
	run() { $(MAKE) -s --no-print-directory "learned-$$1" DELTA_BASE="$$t/base" DELTA_INPUT="$$t/$$2" DELTA_OUTPUT="$$t/$$3"; }; \
	for c in 0 1;do tr '\000' "$$c" <"$$t/base" >"$$t/model";run pack model packed;run unpack packed check;cmp "$$t/check" "$$t/model";rm "$$t/check" "$$t/packed";done; \
	run pack base data;run unpack data original;cmp "$$t/base" "$$t/original"; \
	head -c 139 "$$t/data" >"$$t/short";{ cat "$$t/data";printf x; } >"$$t/long"; \
	for k in 0 64 128 132 138;do cp "$$t/data" "$$t/mut$$k";printf 'xxxx'|dd of="$$t/mut$$k" bs=1 seek=$$k conv=notrunc 2>/dev/null;done; \
	for k in short long mut0 mut64 mut128 mut132 mut138;do if run unpack "$$k" bad >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/bad";done; \
	echo 'PASS: canonical coding, dense and empty deltas, identities, length, bit flips and tails'

$(BUILD_DIR)/refinement: tests/refinement.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: refinement-pack refinement-unpack refinement-corpus
refinement-pack refinement-unpack: $(BUILD_DIR)/refinement $(BUILD_DIR)/parameter_delta $(BUILD_DIR)/delta_prior $(BUILD_DIR)/header_size
	@set -euo pipefail; dst="$(DELTA_OUTPUT)";test -n "$$dst";test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	cp "$(DELTA_BASE)" "$$t/base";src="$(DELTA_INPUT)";old="$(REFINE_FROM)";key=base; \
	model() { head -c 16416 "$$1"|tail -c 16384 >"$$2";test "$$(wc -c <"$$2")" -eq 16384; }; \
	if test -n "$$old";then model "$$old" "$$t/previous";fi; \
	candidate() { $(MAKE) -s --no-print-directory learned-pack DELTA_BASE="$$t/$$1" DELTA_INPUT="$$t/model" DELTA_OUTPUT="$$t/$$1.kdp"; }; \
	if test "$@" = refinement-pack;then \
	  model "$$src" "$$t/model";candidate base; \
	  if test -n "$$old";then candidate previous;if test "$$(wc -c <"$$t/previous.kdp")" -lt "$$(wc -c <"$$t/base.kdp")";then key=previous;fi;fi; \
	  "$<" pack "$$t/$$key.kdp" <"$$src" >"$$t/out"; \
	  test "$$("$(BUILD_DIR)/header_size" <"$$src")" = 16416;test "$$("$(BUILD_DIR)/header_size" <"$$t/out")" -eq "$$((40+$$(wc -c <"$$t/$$key.kdp")))"; \
	  $(MAKE) -s --no-print-directory refinement-unpack DELTA_INPUT="$$t/out" DELTA_OUTPUT="$$t/check" >/dev/null;cmp "$$t/check" "$$src"; \
	else \
	  "$<" extract <"$$src" >"$$t/data"; \
	  test "$$("$(BUILD_DIR)/header_size" <"$$src")" -eq "$$((40+$$(wc -c <"$$t/data")))"; \
	  if ! shasum -a 256 <"$$t/base"|cut -c1-64|tr -d '\n'|cmp -s - <(head -c 64 "$$t/data");then key=previous;test -n "$$old";fi; \
	  $(MAKE) -s --no-print-directory learned-unpack DELTA_BASE="$$t/$$key" DELTA_INPUT="$$t/data" DELTA_OUTPUT="$$t/model"; \
	  "$<" unpack "$$t/model" <"$$src" >"$$t/out"; \
	fi;ln "$$t/out" "$$dst";echo "$$key"

REFINEMENT_OUTPUT ?= $(BUILD_DIR)/refinement.tsv
refinement-corpus: $(BUILD_DIR)/refinement check-matrix check-checkpoint
	@set -euo pipefail;d="$(GALLERY)";t=$$(mktemp -d "$(BUILD_DIR)/chain.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for c in $(CLIPS);do prev="";for r in $(COST_RATES);do f="$$d/$$c"_"$$r.aaa"; \
	  run() { $(MAKE) -s --no-print-directory "refinement-$$1" DELTA_INPUT="$$2" DELTA_OUTPUT="$$3" REFINE_FROM="$$4"; }; \
	  key=$$(run pack "$$f" "$$t/wire" "$$prev");test "$$(run unpack "$$t/wire" "$$t/check" "$$prev")" = "$$key";cmp "$$t/check" "$$f"; \
	  if test "$$key" = previous;then if run unpack "$$t/wire" "$$t/bad" "" >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/bad";fi; \
	  n=$$(wc -c <"$$f");m=$$(wc -c <"$$t/wire");echo "$$c $$r $$key $$n $$m $$((n-m))" >>"$$t/data"; \
	  mv "$$t/check" "$$t/last";prev="$$t/last";rm "$$t/wire"; \
	done;done;test "$$(wc -l <"$$t/data")" -eq 16;mv "$$t/data" "$(REFINEMENT_OUTPUT)"; \
	awk '{s[$$2]+=$$6;n[$$2]+=($$3=="previous")}END{for(r in s)print r,n[r],s[r]}' "$(REFINEMENT_OUTPUT)"

.PHONY: test-refinement
test-refinement: $(BUILD_DIR)/refinement
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/refine.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	d="$(GALLERY)";a="$$d/video_100.aaa";b="$$d/video_250.aaa"; \
	run() { $(MAKE) -s --no-print-directory "refinement-$$1" DELTA_INPUT="$$2" DELTA_OUTPUT="$$t/$$3" REFINE_FROM="$$4"; }; \
	test "$$(run pack "$$b" good "$$a")" = previous;test "$$(run unpack "$$t/good" restored "$$a")" = previous;cmp "$$b" "$$t/restored"; \
	bad() { if run unpack "$$1" bad "$$2" >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/bad"; }; \
	bad "$$t/good" "";bad "$$t/good" "$$d/sample-10s_100.aaa";head -c 139 "$$t/good" >"$$t/short";bad "$$t/short" "$$a"; \
	for k in 0 4 8 72 136 141;do cp "$$t/good" "$$t/mut";printf 'xxxx'|dd of="$$t/mut" bs=1 seek=$$k conv=notrunc 2>/dev/null;bad "$$t/mut" "$$a";done; \
	echo 'PASS: verified refinement, wrong dependency, short update and framing damage'

$(BUILD_DIR)/header_size: tests/header_size.ll tests/edge_header.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; { sed '/^define i32 @main(/,$$d' tests/edge_header.ll;cat "$<"; } | \
	$(OPT) $(OPT_FLAGS) - | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: payload-offset test-offset
payload-offset: $(BUILD_DIR)/header_size
	@"$<" <"$(DELTA_INPUT)"

test-offset: $(BUILD_DIR)/header_size $(BUILD_DIR)/edge_header $(BUILD_DIR)/refinement
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/offset.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	f="$(GALLERY)/video_100.aaa";"$(BUILD_DIR)/edge_header" pack <"$$f" >"$$t/edges"; \
	$(MAKE) --no-print-directory -s refinement-pack DELTA_INPUT="$$f" DELTA_OUTPUT="$$t/chain" >/dev/null; \
	bad() { if "$<" <"$$t/invalid" >"$$t/out";then exit 1;fi;test ! -s "$$t/out"; }; \
	for src in "$$f" "$$t/edges" "$$t/chain";do \
	  n=$$("$(BUILD_DIR)/header_size" <"$$src");cmp -s <(tail -c +16417 "$$f") <(tail -c +$$((1+n)) "$$src"); \
	  head -c "$$n" "$$src" >"$$t/invalid";bad;echo "$$n"; \
	done; \
	cp "$$f" "$$t/dense";for spec in dense:4 edges:18 edges:23 chain:4 chain:136;do \
	  cp "$$t/$${spec%:*}" "$$t/invalid";printf '\377\377\377\377'|dd of="$$t/invalid" bs=1 seek=$${spec#*:} conv=notrunc 2>/dev/null;bad; \
	done;echo 'PASS: three layouts, exact payload, empty payload, unknown revision, reserved bits and invalid update length'

$(BUILD_DIR)/utility: tests/utility.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: quality-utility test-utility
UTILITY_OUTPUT ?= $(BUILD_DIR)/utility.tsv
quality-utility: $(BUILD_DIR)/utility check-matrix
	@set -euo pipefail;export LC_ALL=C;d="$(GALLERY)";t=$$(mktemp -d "$(BUILD_DIR)/utility.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	awk 'NR>1{on=($$16!="NA");print $$5,$$6,$$7,$$11,on,on?$$16:0}' "$$d/results.tsv" |"$<" >"$$t/data"; \
	awk 'NR>1{print $$1,$$2}' "$$d/results.tsv" >"$$t/id"; \
	paste "$$t/id" "$$t/data"|LC_ALL=C sort -k1,1 -k2,2n >"$$t/out"; \
	awk 'NF!=5||($$4==-1)!=($$1=="Big_Buck_Bunny_1080_10s_5MB")||$$5<0||$$5>1{exit 1}{s[$$2]+=$$5}END{if(NR!=16)exit 1;for(r in s)print r,s[r]/4}' "$$t/out"; \
	mv "$$t/out" "$(UTILITY_OUTPUT)"

test-utility: $(BUILD_DIR)/utility
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '100 100 60 1 1 60' '100 100 60 1 0 0' '100 100 60 1 1 0' '50 50 30 0.5 1 30' '-3 -1 0 -1 1 0' '100 0 0 0 1 0' '0 100 0 0 1 0'|"$<"| \
	awk 'BEGIN{split("1 1 0.9 0.5 0 0.4 0.4",x)}$$3!=x[NR]||($$2==-1)!=(NR==2){exit 1}END{if(NR!=7)exit 1}'; \
	for row in "" "1 2" "1 2 3 1 3 4" "1 2 3 0 0 1" "nan 2 3 0 0 0" "1 2 inf 1 1 1" "1 2 3 2 0 0";do if echo "$$row"|"$<" >/dev/null;then exit 1;fi;done; \
	echo 'PASS: equal metric weights, endpoints, silent sources and invalid values'

GAP_OFFERS ?= $(BUILD_DIR)/offers.quality
.PHONY: gap-offers
gap-offers: check-matrix verify-models
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/gaps.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s --no-print-directory quality-utility UTILITY_OUTPUT="$$t/quality" >/dev/null; \
	$(MAKE) -s --no-print-directory refinement-corpus REFINEMENT_OUTPUT="$$t/wire" >/dev/null; \
	awk 'NR==FNR{if(FNR>1)id[$$1]=$$2" "$$3" "$$4;next}FNR>1{if(!($$1 in id)||$$19!=w&&w!="")exit 1;w=$$19;split(id[$$1],v);if(v[3]!=w)exit 1;print $$1,$$2,$$4,$$3,id[$$1]}' "$(GALLERY)/inputs.tsv" "$(GALLERY)/results.tsv"|sort -k1,1 -k2,2n >"$$t/meta"; \
	sort -k1,1 -k2,2n "$$t/wire" >"$$t/rates"; \
	paste "$$t/meta" "$$t/rates" "$$t/quality"|awk 'NF!=18||$$1!=$$8||$$1!=$$14||$$2!=$$9||$$2!=$$15||sprintf("%.6f",$$11*0.24/$$3)!=$$4{exit 1}{print $$1,$$2,$$3,$$11,$$12,$$18,$$5,$$6,$$7}END{if(NR!=16)exit 1}' >"$$t/out"; \
	mv "$$t/out" "$(GAP_OFFERS)"

$(BUILD_DIR)/response_gap: tests/response_gap.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

GAP_OUTPUT ?= $(BUILD_DIR)/gap.tsv
.PHONY: feasible-gap test-gap
feasible-gap: $(BUILD_DIR)/response_gap
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/gap.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	paste "$(GAP_LEFT)" "$(GAP_RIGHT)" >"$$t/rows"; \
	awk 'NF!=18||$$1!=$$10||$$2!=$$11||$$3!=$$12||$$7!=$$16||$$8!=$$17||$$9!=$$18||seen[$$1,$$2]++{exit 1} \
	 {for(i=4;i<=5;i++)print $$2,$$3,$$i,$$(i+9),$$6,$$15}END{if(NR!=16)exit 1}' "$$t/rows"|"$<" >"$$t/data"; \
	awk '{print $$1,$$2,"dense";print $$1,$$2,"refined"}' "$$t/rows"|paste - "$$t/data" >"$$t/out"; \
	awk 'NF!=7{exit 1}{n[$$3,$$5]++;s[$$3]+=$$7}END{if(NR!=32)exit 1;for(k in s)print k,n[k,0]+0,n[k,1]+0,n[k,2]+0,n[k,3]+0,s[k]}' "$$t/out"; \
	mv "$$t/out" "$(GAP_OUTPUT)"

test-gap: $(BUILD_DIR)/response_gap
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '100 300 125001 125001 0.2 0.9' '100 300 125000 125001 0.2 0.9' '100 300 125001 125000 0.2 0.9' '100 300 125000 125000 0.2 0.9' '100 303 126250 126249 0.8 0.2'|"$<"| \
	awk 'BEGIN{split("0 1 2 3 3",m);split("0 -0.2 0.9 0.7 -0.6",v)}$$1!=(NR==5?126250:125000)||$$2!=m[NR]||$$3!=v[NR]||$$4!=($$3>0?$$3:0){exit 1}END{if(NR!=5)exit 1}'; \
	for row in "100 300 0 1 0 1" "100 300 1 2 0 2" "100 300 1 2 nan 0" "0 300 1 1 0 1" "100 0 1 1 0 1";do if echo "$$row"|"$<" >/dev/null;then exit 1;fi;done; \
	echo 'PASS: exact and one byte over budget, unequal lengths, both infeasible, invalid offers'

$(BUILD_DIR)/action_regret: tests/action_regret.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

REGRET_OUTPUT ?= $(BUILD_DIR)/regret.tsv
.PHONY: action-regret test-regret
action-regret: $(BUILD_DIR)/action_regret $(BUILD_DIR)/response_gap
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/regret.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s --no-print-directory feasible-gap GAP_OUTPUT="$$t/gap" >/dev/null; \
	for m in dense refined;do \
	  awk -v m="$$m" '$$3==m' "$$t/gap"|sort -k2,2n -k1,1 >"$$t/actions"; \
	  awk '{print $$6}' "$$t/actions"|"$<" >"$$t/scores"; \
	  paste "$$t/actions" "$$t/scores"|awk 'NF!=12||$$8!=NR||$$9<0||$$9>1{exit 1} \
	    {x-=$$9*$$6;y+=(1-$$9)*$$6;if((x-$$10)^2>1e-18||(y-$$11)^2>1e-18)exit 1;print}END{if(NR!=16)exit 1}' >>"$$t/all"; \
	done;mv "$$t/all" "$(REGRET_OUTPUT)";awk '$$8==16{print $$3,$$10,$$11,$$12}' "$(REGRET_OUTPUT)"

test-regret: $(BUILD_DIR)/action_regret
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' 1 -1 0.5 0|"$<"|awk 'BEGIN{split("0.5 1 0.5 0.75",p)}$$2!=p[NR]{exit 1}END{if(NR!=4||$$3!=0.25||$$4!=0.75||$$5!=0.1875)exit 1}'; \
	printf '%s\n' -1 1 -0.5 0|"$<"|awk 'END{if($$2!=0.25||$$3!=0.75||$$4!=0.25||$$5!=0.1875)exit 1}'; \
	for row in "" nan 1.1 abc;do if echo "$$row"|"$<" >/dev/null;then exit 1;fi;done;echo 'PASS: reversals, symmetry, signed regret and bad feedback'

$(BUILD_DIR)/load_price: tests/load_price.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

LOAD_OUTPUT ?= $(BUILD_DIR)/load.offers
.PHONY: load-offers test-load-price
load-offers: $(BUILD_DIR)/load_price check-matrix
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/pricing.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s --no-print-directory quality-utility UTILITY_OUTPUT="$$t/q" >/dev/null; \
	awk 'NR==FNR{if(FNR>1)x[$$1]=$$2" "$$3" "$$4;next}FNR>1{print $$1,$$2,$$4,$$3,x[$$1],$$13,$$15}' "$(GALLERY)/inputs.tsv" "$(GALLERY)/results.tsv"|sort -k1,1 -k2,2n >"$$t/id"; \
	paste "$(GAP_OFFERS)" "$$t/id" "$$t/q" >"$$t/all"; \
	awk 'NF!=23||$$1!=$$10||$$1!=$$19||$$2!=$$11||$$2!=$$20||$$3!=$$12||sprintf("%.6f",$$4*0.24/$$3)!=$$13||$$7!=$$14||$$8!=$$15||$$9!=$$16||$$6!=$$23||$$5<=0||$$5>$$4{exit 1}{print $$6,$$17,$$18}END{if(NR!=16)exit 1}' "$$t/all"|"$<" >"$$t/price"; \
	paste "$(GAP_OFFERS)" "$$t/price"|awk 'NF!=12{exit 1}{s+=$$6;v+=$$10;n+=$$12;$$6=$$10;print $$1,$$2,$$3,$$4,$$5,$$6,$$7,$$8,$$9}END{if(NR!=16)exit 1;print n,s/16,v/16 >"/dev/stderr"}' >"$$t/out";mv "$$t/out" "$(LOAD_OUTPUT)"

test-load-price: $(BUILD_DIR)/load_price
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 0 0' '1 30 0' '1 0 30' '1 30.01 0' '0.5 15 12'|"$<"|awk 'BEGIN{split("1 0.9 0.9 0 0.475",v)}$$1!=v[NR]||$$3!=(NR!=4){exit 1}END{if(NR!=5)exit 1}'; \
	for r in "" "1 0" "nan 0 0" "1 -1 0" "1 0 101";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/response_stats: tests/response_stats.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-response-stats
test-response-stats: $(BUILD_DIR)/response_stats
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 0' '-1 1' '1 1' '1 0' '0 1'|"$<"|awk 'NR==1&&($$1||$$2||$$3!=1){exit 1}NR==2&&($$1!=-1||$$2!=1||$$3!=1){exit 1}NR>=3&&($$1||$$2!=(NR==5?3:2)||($$3^2-(NR==5?1/3:1))^2>1e-18){exit 1}END{if(NR!=5)exit 1}'; \
	printf '%s\n' '-1 1' '1 0.5'|"$<"|awk 'END{if(($$1+1/3)^2>1e-18||$$2!=1.8||($$3^2-10/9)^2>1e-18)exit 1}'; \
	for r in "" "1" "1 nan" "1 -1" "2 0";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/safe_response: tests/safe_response.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-safe-response
test-safe-response: $(BUILD_DIR)/safe_response
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 1 0' '1 2 0.25' '-1 3 0.25' '0.1 30 0.05' '0.2 2 1.1'|"$<"|awk 'BEGIN{split("0 0.5 -0.5 0 0",v)}$$1!=v[NR]{exit 1}END{if(NR!=5)exit 1}'; \
	for r in "" "1 2" "0 2 -1" "nan 1 0" "1 -1 1";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/discount: tests/discount.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-discount
test-discount: $(BUILD_DIR)/discount
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 1 0 100' '-1 0.5 100 100' '0 1 800 100' '0.2 1 801 100'|"$<"|awk 'BEGIN{split("1 1 -1 0.25 0 0.00390625 0.2 0",v)}{if(NF!=2)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=8)exit 1}'; \
	for r in "" "1 1 0 0" "1 1 -1 100" "1 nan 0 1";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/duration_mass: tests/duration_mass.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-duration-mass
test-duration-mass: $(BUILD_DIR)/duration_mass
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 1 0 10' '-1 0.5 5 10' '0.25 1 10 10' '0 0.4 20 10'|"$<"|awk 'BEGIN{split("1 0 -1 0.25 0.25 1 0 0.4",v)}{if(NF!=2)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=8)exit 1}'; \
	for r in "" "1 1 -1 1" "1 1 1 0" "1 1 nan 1";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/panel: tests/panel.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-panel
test-panel: $(BUILD_DIR)/panel
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 0.5' '-1 0' '0 1' '-0.5 0.5'|"$<"|grep -Fx -- '-0.5 0 1 0.125 2'; \
	awk 'BEGIN{for(i=1000;i>=1;i--)print i/1000,1}'|"$<"|grep -Fx '0.1 0.5 0.9 0.5005 1000'; \
	for r in "" "1 0" "1 -1" "1 inf" "nan 1" "2 1" "1 1 0";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/device_pressure: tests/device_pressure.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-device-pressure
test-device-pressure: $(BUILD_DIR)/device_pressure
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '15 15 30' '30 30 30' '60 60 30' '45 30 30' '0 60 30'|"$<"|awk 'BEGIN{split("1 2 1 1 1 0 1 0.5 0 1.5 1 1 0 0.5 0",v)}{if(NF!=3)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=15)exit 1}'; \
	for r in "" "1 0 30" "1 1 0" "nan 30 30" "101 60 30";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

.PHONY: test-robust-load
test-robust-load: $(BUILD_DIR)/panel
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '0.1 1' '0.11 1' '1 1'|"$<" load|grep -Fx '0.11 0.01 0.403333333333 0.116666666667'; \
	printf '%s\n' '0.3 1' '0.3 1' '0 0.5'|"$<" load|grep -Fx '0.3 0 0.24 0.298'; \
	for r in "" "1 0" "-0.1 1" "1 inf" "nan 1" "2 1";do if echo "$$r"|"$<" load >/dev/null;then exit 1;fi;done

.PHONY: test-panel-cap
test-panel-cap: $(BUILD_DIR)/panel
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 1' '0 0.1' '0 0.1' '0 0.1'|"$<" cap|grep -Fx '0.769230769231 0.333333333333 0.333333333333 0.15'; \
	printf '%s\n' '-1 1' '1 0.25'|"$<" cap|grep -Fx -- '-0.6 0 0.5 0.25'; \
	printf '%s\n' '1 1' '0 1' '0 0.1' '0 0.1'|"$<" cap|awk '$$2!=0.333333333333||$$4!=0.2{exit 1}'; \
	for r in "" "1 0" "nan 1" "1 -1";do if echo "$$r"|"$<" cap >/dev/null;then exit 1;fi;done

.PHONY: test-panel-fair
test-panel-fair: $(BUILD_DIR)/panel
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '0 1' '0 0.1'|"$<" fair|grep -Fx '0 0 0 0'; \
	printf '%s\n' '1 1' '0 0.25'|"$<" fair|grep -Fx '0.8 0 0.8 0.8'; \
	printf '%s\n' '0.5 1' '0.5 0.5' '0 0'|"$<" fair|grep -Fx '0.5 0.5 0 1'; \
	for r in "" "1 0" "-0.1 1" "nan 1";do if echo "$$r"|"$<" fair >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/population: tests/population.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-population
test-population: $(BUILD_DIR)/population
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '0' '2 1 2' '2 1 2' '2 2 3' '3 1 2 4' '0' '0'|"$<"|awk 'BEGIN{split("0 1 1 2 3 4 4",g);split("0 2 0 1 2 0 0",a);split("0 0 0 1 1 3 0",d)}$$1!=g[NR]||$$3!=a[NR]||$$4!=d[NR]||$$3+$$5!=$$2||($$6-($$2+$$4?($$3+$$4)/($$2+$$4):0))^2>1e-18{exit 1}END{if(NR!=7)exit 1}'; \
	awk 'BEGIN{for(i=1;i<=2;i++){print 20000;for(j=1;j<=20000;j++)print j+i}}'|"$<"|awk 'END{if($$3!=1||$$4!=1||$$5!=19999)exit 1}'; \
	for r in "" "-1" "2 1" "2 1 1" "1 -1" "2 2 1" "1 2 x";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/causal_prior: tests/causal_prior.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-causal-prior
test-causal-prior: $(BUILD_DIR)/causal_prior
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 1 0' '-1 0 0' '1 1 0.5' '-1 1 1'|"$<"|awk 'BEGIN{split("0 0.5 0.5 0.25 0.125 0.5625 0 -0.5",v)}{if(NF!=2)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=8)exit 1}'; \
	for r in "" "1 nan 1" "1 1 -1" "1 1 2" "1 0";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/damp_step: tests/damp_step.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-damp-step
test-damp-step: $(BUILD_DIR)/damp_step
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 0' '-1 0' '1 0' '-1 0' '-1 0' '-1 0' '-1 1' '-0.01 0'|"$<"|awk 'BEGIN{split("0.5 0 0.5 0 0.5 0 0.5 0 0.375 -0.125 0.25 -0.125 0.5 0 0.42 -0.08",v)}{if(NF!=2)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=16)exit 1}'; \
	for r in "" "1 2" "1 0.5" "nan 1";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/churn_gap: tests/churn_gap.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-churn-gap
test-churn-gap: $(BUILD_DIR)/churn_gap
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 0.25 1' '-1 0.25 1' '0.4 1 1' '1 0 0'|"$<"|awk 'BEGIN{split("-0.25 0.75 0.75 0.25 -0.75 0.25 -0.4 0 0 0 0 0",v)}{if(NF!=3)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=12)exit 1}'; \
	for r in "" "0 nan 1" "0 2 1" "1 1 -1";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

CHURN_OUTPUT ?= $(BUILD_DIR)/churn.tsv
.PHONY: churn-replay
churn-replay: $(addprefix $(BUILD_DIR)/,population panel causal_prior damp_step churn_gap response_gap)
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/churn.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s --no-print-directory feasible-gap GAP_OUTPUT="$$t/gaps" >/dev/null; \
	printf '%s\n' '0' '2 1 2' '2 1 2' '2 2 3' '3 2 3 4' '4 1 2 3 4' '4 1 2 3 4' '2 1 4' '0' >"$$t/sets"; \
	"$(BUILD_DIR)/population" <"$$t/sets" >"$$t/membership"; \
	for mode in dense refined;do for rate in 100 250 3000 10000;do \
	  awk -v m="$$mode" -v r="$$rate" '$$3==m&&$$2==r' "$$t/gaps"|sort -k1,1 >"$$t/actions"; \
	  test "$$(wc -l <"$$t/actions")" -eq 4; \
	  awk -v base="$$t" 'NR==FNR{d[FNR]=$$6;ok[FNR]=($$5!=0);next}{for(i=2;i<=NF;i++)if(ok[$$i])print d[$$i],1 >(base"/round."FNR)}' "$$t/actions" "$$t/sets"; \
	  : >"$$t/window"; for k in 1 2 3 4 5 6 7 8 9;do \
	    if test -s "$$t/round.$$k";then "$(BUILD_DIR)/panel" <"$$t/round.$$k"|awk '{print $$4,1,$$5}';rm "$$t/round.$$k";else echo '0 0 0';fi; \
	  done >"$$t/window"; \
	  paste "$$t/membership" "$$t/window" >"$$t/trace"; \
	  awk '{print $$7,$$8,$$6}' "$$t/trace"|"$(BUILD_DIR)/causal_prior" >"$$t/prior"; \
	  paste "$$t/trace" "$$t/prior"|awk '{print $$10,($$6==1)}'|"$(BUILD_DIR)/damp_step" >"$$t/mix"; \
	  paste "$$t/trace" "$$t/mix"|awk '{print $$7,$$10,$$8}'|"$(BUILD_DIR)/churn_gap" >"$$t/cost"; \
	  paste "$$t/trace" "$$t/mix" "$$t/cost"|awk -v m="$$mode" -v r="$$rate" 'NF!=14||$$9>$$2||$$14<0||$$14>1||(!$$8&&$$14!=0)||($$6==1&&$$10!=0.5){exit 1} \
	    {print m,r,NR,$$0}END{if(NR!=9)exit 1}' >>"$$t/out"; \
	done;done; \
	awk '$$11>0{k=($$9?"changed":"stable");n[$$1,k]++;s[$$1,k]+=$$17}END{if(NR!=72)exit 1;for(i in n){split(i,a,SUBSEP);print a[1],a[2],n[i],s[i]/n[i]}}' "$$t/out"|sort; \
	mv "$$t/out" "$(CHURN_OUTPUT)"

.PHONY: recurrent-edge
recurrent-edge: $(BUILD_DIR)/dynamics-recurrent-edge check-checkpoint
	$(measure_history)

.PHONY: bounded-edge
bounded-edge: $(BUILD_DIR)/dynamics-bounded-edge check-checkpoint
	$(measure_history)

.PHONY: storage-edge
storage-edge: $(BUILD_DIR)/dynamics-storage-edge check-checkpoint
	$(measure_history)

$(BUILD_DIR)/retry_spacing: tests/retry_spacing.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-retry-spacing
test-retry-spacing: $(BUILD_DIR)/retry_spacing
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '125000 7600 128860 16416 113991' '100 0 101 80 1' '100 0 1000 80 99' '10 2 20 4 9'|"$<"|awk 'BEGIN{split("9889 2289 10 10 70 70 3 1",v)}{if(NF!=2)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=8)exit 1}'; \
	for r in "" "10 1 20 2 9" "10 0 9 10 8" "10 2 11 10 10" "10 1.5 20 5 1" "10 0 nan 4 9";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

.PHONY: retry-reserve
retry-reserve: $(BUILD_DIR)/retry_spacing $(BUILD_DIR)/refinement check-checkpoint
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/retry.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	c="$(RETRY_CLIP)";r="$(RETRY_RATE)";case "$$c" in video|sample-10s|sample-10s-2160p|Big_Buck_Bunny_1080_10s_5MB) ;; *) exit 1;;esac; \
	case "$$r" in 100|250|3000|10000) ;; *) exit 1;;esac; \
	h=$$(shasum -a 256 "$(DELTA_BASE)"|cut -c1-64); \
	measure() { g="$$1";f="$$g/$$c"_"$$r.aaa";b=$$(wc -c <"$$f"); \
	  awk -v c="$$c" -v r="$$r" -v h="$$h" -v b="$$b" 'NR==FNR{if($$1==c&&NF==4&&$$4==h){print $$0;n++}next} \
	    $$1==c&&$$2==r{if(NF!=19||$$19!=h||$$4!=(c=="sample-10s"?303:300)||sprintf("%.6f",b*0.24/$$4)!=$$3)exit 1;print int(r*$$4*1000/240);k++}END{if(n!=1||k!=1)exit 1}' "$$g/inputs.tsv" "$$g/results.tsv" >"$$t/$$2.id"; \
	  $(MAKE) -s --no-print-directory refinement-pack DELTA_INPUT="$$f" DELTA_OUTPUT="$$t/$$2.wire" REFINE_FROM= >/dev/null; }; \
	measure "$(RETRY_LO)" lo; measure "$(RETRY_HI)" hi;cmp "$$t/lo.id" "$$t/hi.id"; \
	printf '%s %s %s %s %s\n' "$$(tail -1 "$$t/lo.id")" "$(LO_RESERVE)" "$$(wc -c <"$$t/lo.wire")" "$(HI_RESERVE)" "$$(wc -c <"$$t/hi.wire")"|"$<"

$(BUILD_DIR)/header_yield: tests/header_yield.ll tests/early_state.ll $(BUILD_DIR)/joint_replay $(BUILD_DIR)/mlir_nash_adapt.o Makefile
	@set -euo pipefail; \
	{ sed '/^define i32 @main/,$$d' tests/early_state.ll;cat "$<"; } | $(OPT) $(OPT_FLAGS) - | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/joint_replay.kernel.o $(BUILD_DIR)/mlir_nash_adapt.o $(LINK_FLAGS) -o "$@"

.PHONY: header-yield
header-yield: $(BUILD_DIR)/header_yield $(BUILD_DIR)/header_size early-state-check check-checkpoint
	@set -euo pipefail; export LC_ALL=C;d="$(JOINT_RECORDS)";t=$$(mktemp -d "$(BUILD_DIR)/yield.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	cat "$(GALLERY_WEIGHTS)" >"$$t/base";cmp "$$t/base" "$(DELTA_BASE)"; \
	for r in $(COST_RATES);do for c in video sample-10s sample-10s-2160p;do f=$$c"_"$$r; \
	  (cd "$$d"; shasum -a 256 "$$f.aaa")|cmp - <(grep " $$f.aaa$$" "$(GALLERY)/outputs.sha256"); \
	  head -c 16416 "$$d/$$f.aaa"|tail -c 16384 >"$$t/model"; \
	  for region in "108 9984 480" "588 14400 960";do set -- $$region;cmp <(dd if="$$d/$$f.bin" bs=1 skip=$$1 count=$$3 2>/dev/null) <(dd if="$$t/model" bs=1 skip=$$2 count=$$3 2>/dev/null);done; \
	  $(MAKE) -s --no-print-directory refinement-pack DELTA_INPUT="$$d/$$f.aaa" DELTA_OUTPUT="$$t/wire" REFINE_FROM= >/dev/null; \
	  bytes=$$(("$$("$(BUILD_DIR)/header_size" <"$$t/wire")"-32));rm "$$t/wire"; \
	  { printf '%s:' "$$bytes";cat "$$t/base" "$$t/model" "$$d/$$f.bin"; } | "$<" | awk -v c="$$c" -v r="$$r" -v b="$$bytes" 'NF!=5||$$1!=(c=="sample-10s"?303:300){exit 1}{print c,r,b,$$0}END{if(NR!=1)exit 1}' >>"$$t/all"; \
	done;done; \
	{ printf '1:';cat "$$t/base" "$$t/base" "$$d/video_100.bin"; }|"$(BUILD_DIR)/header_yield"|awk 'NR!=1||$$2!=$$3||$$4||$$5{exit 1}END{if(NR!=1)exit 1}'; \
	if { printf '1:';cat "$$t/base" "$$t/base";head -c 1547 "$$d/video_100.bin"; }|"$<" >/dev/null;then exit 1;fi; \
	test "$$(wc -l <"$$t/all")" -eq 12;mv "$$t/all" "$(BUILD_DIR)/header-yield.tsv";cat "$(BUILD_DIR)/header-yield.tsv"

$(BUILD_DIR)/curve_alias: tests/curve_alias.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: curves-pack curves-unpack test-curves curve-cost
curves-pack curves-unpack: $(BUILD_DIR)/curve_alias $(BUILD_DIR)/delta_prior $(BUILD_DIR)/parameter_delta
	@set -euo pipefail;dst="$(DELTA_OUTPUT)";test -n "$$dst";test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	cp "$(DELTA_BASE)" "$$t/base";cp "$(DELTA_INPUT)" "$$t/in";test "$$(wc -c <"$$t/base")" = 16384; \
	hash() { shasum -a 256 <"$$1"|cut -c1-64|tr -d '\n'; }; \
	if test "$@" = curves-pack;then \
	  cat "$$t/base" "$$t/in" |"$<" pack >"$$t/coded"; \
	  $(MAKE) -s --no-print-directory learned-pack DELTA_BASE="$$t/base" DELTA_INPUT="$$t/coded" DELTA_OUTPUT="$$t/data"; \
	  { printf 'KDC1';hash "$$t/in";cat "$$t/data"; } >"$$t/out"; \
	  $(MAKE) -s --no-print-directory curves-unpack DELTA_BASE="$$t/base" DELTA_INPUT="$$t/out" DELTA_OUTPUT="$$t/check";cmp "$$t/check" "$$t/in"; \
	else \
	  head -c 4 "$$t/in"|cmp - <(printf 'KDC1');tail -c +69 "$$t/in" >"$$t/data"; \
	  $(MAKE) -s --no-print-directory learned-unpack DELTA_BASE="$$t/base" DELTA_INPUT="$$t/data" DELTA_OUTPUT="$$t/coded"; \
	  cat "$$t/base" "$$t/coded" |"$<" unpack >"$$t/out";hash "$$t/out"|cmp - <(head -c 68 "$$t/in"|tail -c 64); \
	fi;ln "$$t/out" "$$dst"

test-curves: $(BUILD_DIR)/curve_alias check-checkpoint
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/curves.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	cp "$(DELTA_BASE)" "$$t/base";cp "$$t/base" "$$t/raw"; \
	printf '1234567890123456789012345678901234567890'|dd of="$$t/raw" bs=1 seek=14400 conv=notrunc 2>/dev/null; \
	cat "$$t/base" "$$t/raw" |"$<" pack >"$$t/map";cmp <(dd if="$$t/map" bs=1 skip=14420 count=20 2>/dev/null) <(dd if="$$t/base" bs=1 skip=14420 count=20 2>/dev/null); \
	cat "$$t/base" "$$t/map" |"$<" unpack|cmp - "$$t/raw"; \
	if cat "$$t/base"|"$<" pack >/dev/null;then exit 1;fi; \
	if { cat "$$t/base" "$$t/raw";echo x; }|"$<" unpack >/dev/null;then exit 1;fi; \
	$(MAKE) -s --no-print-directory curves-pack DELTA_INPUT="$$t/raw" DELTA_OUTPUT="$$t/c"; \
	printf x|dd of="$$t/c" bs=1 seek=40 conv=notrunc 2>/dev/null; \
	if $(MAKE) -s --no-print-directory curves-unpack DELTA_INPUT="$$t/c" DELTA_OUTPUT="$$t/bad" >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/bad"

curve-cost: $(BUILD_DIR)/curve_alias check-checkpoint check-matrix verify-models
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/curve-cost.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in $(COST_RATES);do for c in $(CLIPS);do f="$(GALLERY)/$$c"_"$$r.aaa";head -c 16416 "$$f"|tail -c 16384 >"$$t/model"; \
	  for m in learned curves;do $(MAKE) -s --no-print-directory "$$m-pack" DELTA_INPUT="$$t/model" DELTA_OUTPUT="$$t/$$m";done; \
	  echo "$$c $$r $$(wc -c <"$$t/learned") $$(wc -c <"$$t/curves")" >>"$$t/cost";rm "$$t/learned" "$$t/curves"; \
	done;done;test "$$(wc -l <"$$t/cost")" -eq 16;mv "$$t/cost" "$(BUILD_DIR)/curve-cost.tsv"; \
	awk '{n[$$2]++;a[$$2]+=$$3;b[$$2]+=$$4}END{for(i in n)print i,n[i],a[i],b[i],a[i]-b[i]}' "$(BUILD_DIR)/curve-cost.tsv"

$(BUILD_DIR)/knot_grid: tests/knot_grid.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

KNOT_GRID ?= 12 12 12
.PHONY: test-knot-grid knot-cost
test-knot-grid: $(BUILD_DIR)/knot_grid check-checkpoint
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/grid.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for bits in '12 12 12' '9 11 13' '0 0 0' '24 24 24';do \
	  { printf '%s:' "$$bits";cat "$(DELTA_BASE)"; }|"$<" >"$$t/q" 2>"$$t/errors"; \
	  { printf '%s:' "$$bits";cat "$$t/q"; }|"$<" 2>"$$t/check"|cmp - "$$t/q"; \
	  awk 'NF!=5||$$4!=0||$$5!=0{exit 1}END{if(NR!=3)exit 1}' "$$t/check"; \
	  for range in "0 13600" "13776 48" "14400 960" "15840 544";do set -- $$range; \
	    cmp <(dd if="$$t/q" bs=1 skip=$$1 count=$$2 2>/dev/null) <(dd if="$(DELTA_BASE)" bs=1 skip=$$1 count=$$2 2>/dev/null);done; \
	done; \
	for b in '25 2 3' '1 -1 4' '2 4';do if { printf '%s:' "$$b";cat "$(DELTA_BASE)"; }|"$<" >"$$t/bad" 2>/dev/null||test -s "$$t/bad";then exit 1;fi;done; \
	if { printf '1 2 3:';head -c 16383 "$(DELTA_BASE)"; }|"$<" >/dev/null;then exit 1;fi

knot-cost: $(BUILD_DIR)/knot_grid curve-cost
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/knots.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	while read -r c r old full;do f="$(GALLERY)/$$c"_"$$r.aaa";bits="$(KNOT_GRID)"; \
	  { printf '%s:' "$$bits";head -c 16416 "$$f"|tail -c 16384; }|"$<" >"$$t/q" 2>"$$t/stats"; \
	  $(MAKE) -s --no-print-directory curves-pack DELTA_INPUT="$$t/q" DELTA_OUTPUT="$$t/data"; \
	  awk -v c="$$c" -v r="$$r" -v n="$$full" -v b="$$(wc -c <"$$t/data")" 'NF!=5||$$5>0.500001/(2^$$2){exit 1}{print c,r,n,b,$$0}END{if(NR!=3)exit 1}' "$$t/stats" >>"$$t/all";rm "$$t/data"; \
	done <"$(BUILD_DIR)/curve-cost.tsv";test "$$(wc -l <"$$t/all")" -eq 48;mv "$$t/all" "$(BUILD_DIR)/knot-cost.tsv"; \
	awk '$$5==3400{a[$$2]+=$$3;b[$$2]+=$$4}{if($$9>hi)hi=$$9}END{for(r in a)print r,a[r],b[r],a[r]-b[r],hi}' "$(BUILD_DIR)/knot-cost.tsv"

$(BUILD_DIR)/grid_fit: tests/grid_fit.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-grid-fit
test-grid-fit: $(BUILD_DIR)/grid_fit
	@set -euo pipefail;export LC_ALL=C; \
	awk 'BEGIN{for(i=6;i<=20;i++)print i,1,(i<13?0.00002:0.00001)}'|"$<"|grep -Fx 13; \
	awk 'BEGIN{for(i=6;i<=20;i++)print i,0,0}'|"$<"|grep -Fx 6; \
	if awk 'BEGIN{for(i=6;i<=20;i++)print i,1,1}'|"$<";then exit 1;fi; \
	for r in "" "6 0 0" "7 1 0" "6 1 nan" "6 1 -1";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

.PHONY: fitted-knot-cost
fitted-knot-cost: $(BUILD_DIR)/grid_fit knot-cost
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/fit.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	while read -r c r old full;do \
	  head -c 16416 "$(GALLERY)/$$c"_"$$r.aaa"|tail -c 16384 >"$$t/$$c.$$r"; \
	  for i in {6..20};do \
	    { printf '%s %s %s:' $$i $$i $$i;cat "$$t/$$c.$$r"; }|"$(BUILD_DIR)/knot_grid" >/dev/null 2>"$$t/s"; \
	    awk -v c="$$c" -v r="$$r" 'NF!=5{exit 1}{print c,r,$$0}END{if(NR!=3)exit 1}' "$$t/s" >>"$$t/sweep"; \
	  done; \
	done <"$(BUILD_DIR)/curve-cost.tsv"; \
	for held in $(CLIPS);do bits="";for layer in 3400 3456 3840;do \
	  fit=$$(awk -v h="$$held" -v a="$$layer" '$$1!=h&&$$3==a{print $$4,$$5,$$6;n++}END{if(n!=180)exit 1}' "$$t/sweep"|"$<");bits="$$bits $$fit"; \
	done; \
	for r in $(COST_RATES);do \
	  set -- $$bits;safe="";for layer in 3400 3456 3840;do \
	    need=$$(awk -v h="$$held" -v a="$$layer" -v r="$$r" '$$1==h&&$$2==r&&$$3==a{print $$4,$$5,$$6}' "$$t/sweep"|"$<"); \
	    use=$$1;if test "$$need" -gt "$$use";then use=$$need;fi;safe="$$safe $$use";echo "$$held $$r $$layer $$1 $$need $$use" >>"$$t/fits";shift; \
	  done; \
	  { printf '%s:' "$$safe";cat "$$t/$$held.$$r"; }|"$(BUILD_DIR)/knot_grid" >"$$t/q" 2>"$$t/score"; \
	  $(MAKE) -s --no-print-directory curves-pack DELTA_INPUT="$$t/q" DELTA_OUTPUT="$$t/data"; \
	  awk -v c="$$held" -v r="$$r" -v n="$$(wc -c <"$$t/data")" 'NF!=5||$$4>1e-5*$$3{exit 1}{print c,r,n,$$0}END{if(NR!=3)exit 1}' "$$t/score" >>"$$t/all"; \
	  rm "$$t/data"; \
	done;done;test "$$(wc -l <"$$t/all")" -eq 48;mv "$$t/fits" "$(BUILD_DIR)/knot-selection.tsv";mv "$$t/all" "$(BUILD_DIR)/fitted-knot-cost.tsv"; \
	awk '{a[$$4]+=$$6;b[$$4]+=$$7;bad[$$4]+=($$7>1e-5*$$6);if($$4==3400)cost+=$$3}END{for(k in a)print k,b[k]/a[k],bad[k];print "bytes",cost}' "$(BUILD_DIR)/fitted-knot-cost.tsv"

$(BUILD_DIR)/settling: tests/settling.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-settling
test-settling: $(BUILD_DIR)/settling
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '0.0001 0.0001 1' '0.0001 0.0001 1' '0.0001 0.0001 1' '0.0001 0.0001 1' '0.0001 0.0001 1' '0.0001 0.0001 1' '0.0001 0.0001 1' '0.0001 0.0001 1' '0 0 0' '0.001 0 1' '0 0.001 1' '0 0 1'|"$<"|awk 'BEGIN{split("1 0 2 0 3 0 4 0 5 0 6 0 7 0 8 1 0 0 0 0 0 0 1 0",v)}{if(NF!=2)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=24)exit 1}'; \
	for r in "" "0 -1 1" "0 nan 0" "1 0 2";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

.PHONY: stationary-trace
stationary-trace: $(addprefix $(BUILD_DIR)/,settling causal_prior damp_step churn_gap response_gap)
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/steady.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s --no-print-directory feasible-gap GAP_OUTPUT="$$t/rows" >/dev/null; \
	while read -r c r m cap mask gain rest;do \
	  if test "$$mask" != 3;then echo "$$c $$r $$m $$mask NA NA NA" >>"$$t/all";continue;fi; \
	  awk -v d="$$gain" 'BEGIN{for(i=0;i<128;i++)print d,1,0}' >"$$t/in"; \
	  "$(BUILD_DIR)/causal_prior" <"$$t/in"|awk '{print $$1,0}'|"$(BUILD_DIR)/damp_step" >"$$t/mix"; \
	  paste "$$t/in" "$$t/mix"|awk '{print $$1,$$4,1}'|"$(BUILD_DIR)/churn_gap" >"$$t/gap"; \
	  paste "$$t/mix" "$$t/gap"|awk '{print $$2,$$5,1}'|"$<" >"$$t/consecutive"; \
	  paste "$$t/mix" "$$t/gap" "$$t/consecutive"|awk -v c="$$c" -v r="$$r" -v m="$$m" 'NF!=7{exit 1} \
	    END{if(NR!=128)exit 1;print c,r,m,3,($$7?NR-$$6+8:0),$$1,$$5}' >>"$$t/all"; \
	done <"$$t/rows";test "$$(wc -l <"$$t/all")" -eq 32;mv "$$t/all" "$(BUILD_DIR)/stationary.tsv"; \
	awk '$$4==3{n[$$3]++;s[$$3]+=($$5>0);g[$$3]+=$$7}END{for(m in n)print m,n[m],s[m],g[m]/n[m]}' "$(BUILD_DIR)/stationary.tsv"

$(BUILD_DIR)/age_profile: tests/age_profile.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-age-profile
test-age-profile: $(BUILD_DIR)/age_profile
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '10 10 10' '20 10 10' '20 0 10' '80 0 10' '81 0 10'|"$<"|awk 'BEGIN{split("0 0 1 0 0 0 10 5 2 0 0 0 20 10 2 1 0 0 80 27.5 2 1 1 0 81 38.2 2 1 1 1",v)}{if(NF!=6)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=30)exit 1}'; \
	for r in "" "1 2 1" "1 0 0" "30 0 5 20 0 5" "nan 1 1";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/feedback_cadence: tests/feedback_cadence.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-feedback-cadence
test-feedback-cadence: $(BUILD_DIR)/feedback_cadence
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '0.4 1' '0 0' '0 2' '4 2'|"$<"|awk 'BEGIN{split("0.1 0.4 0.4 0.4 0.4 0.308 0.308 0.827",v)}{if(NF!=2)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=8)exit 1}'; \
	for r in "" "-0.1 2" "0 -1" "inf 1" "0.1";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

.PHONY: cadence-replay
cadence-replay: $(BUILD_DIR)/feedback_cadence $(BUILD_DIR)/panel check-matrix
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/cadence.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do \
	  awk -v r="$$r" '$$2==r{if($$14<=0)exit 1;printf "%.12g 1\n",1/$$14;n++}END{if(n!=4)exit 1}' "$(GALLERY)/results.tsv"|"$(BUILD_DIR)/panel"|awk -v r="$$r" '{print r,$$3,$$5}'; \
	done >"$$t/p90";awk '{print $$2,$$3}' "$$t/p90"|"$<" >"$$t/period"; \
	paste "$$t/p90" "$$t/period"|awk 'NF!=5||$$3!=4||$$5<0.032||$$5>1{exit 1}{print}END{if(NR!=4)exit 1}'

$(BUILD_DIR)/reprice: tests/reprice.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-reprice
test-reprice: $(BUILD_DIR)/reprice
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '100 0 1 99 100 0' '100 0 1 100 100 0' '0 100 0 101 100 0' '120 -2 0.5 2 3 0.5'|"$<"|awk 'BEGIN{split("0 1 1 0.5 1 1 0.5 1 1 0.5 0.5 0",v)}{if(NF!=3)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=12)exit 1}'; \
	for r in "" "0 nan 1 1 1 1" "100 20 1 0 3 -1" "50 40 0.5 1 -1 0";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

$(BUILD_DIR)/co_stall: tests/co_stall.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-co-stall
test-co-stall: $(BUILD_DIR)/co_stall
	@set -euo pipefail;export LC_ALL=C; \
	printf '%s\n' '1 1' '0 0' '-1 0' '0 0' '1 1' '1 1' '0 0' '0 0' '1 1'|"$<"|awk 'BEGIN{split("1 1 0 0 0 2 1 1 1 0 2 1 1 1 0 3 1 1 1 0 4 2 1 1 0 5 3 1 1 0 6 3 1 1 0 7 3 1 1 0 8 4 1 1 1",v)}{if(NF!=5)exit 1;for(j=1;j<=NF;j++)if(($$j-v[++k])^2>1e-18)exit 1}END{if(k!=45)exit 1}'; \
	for r in "" "2 1" "-0.5 1" "1 nan";do if echo "$$r"|"$<" >/dev/null;then exit 1;fi;done

# AA12 native random access. Never publish an incomplete index.
SEEK_INDEX ?= $(BUILD_DIR)/stream.aai
.PHONY: joint-index test-joint-index
joint-index: $(BUILD_DIR)/packet_audit
	@set -euo pipefail;dst="$(SEEK_INDEX)";test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	"$<" --index "$(SEEK_STREAM)" >"$$t/data";ln "$$t/data" "$$dst"

test-joint-index: $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;g="$(GALLERY)";t=$$(mktemp -d "$(BUILD_DIR)/index.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$g/$$c"_"$$r.aaa";"$(BUILD_DIR)/packet_audit" --index "$$f" >"$$t/i"; \
	  awk -v c="$$c" -v r="$$r" '$$1==c&&$$2==r{print $$3,$$4,$$5,$$7}' "$$g/packet-trace.tsv"|paste - "$$t/i"| \
	  awk -v b="$$(wc -c <"$$f")" 'BEGIN{pos=16416}NF!=13||$$1!=NR-1||$$1!=$$5||$$2!=$$7||$$3!=$$8||$$4!=$$9||$$6!=pos||$$10!=a{exit 1} \
	    $$3{k=$$1;p=pos;u=a;keys++}$$11!=k||$$12!=p||$$13!=u{exit 1}{a+=$$4;pos+=$$2}END{if(!keys||pos!=b)exit 1;print NR,keys,a}' >>"$$t/out"; \
	done;done; \
	f="$$g/video_100.aaa";for pos in 0 12 16418 16424;do cp "$$f" "$$t/x";printf '\000\000\000\000'|dd of="$$t/x" bs=1 seek=$$pos conv=notrunc 2>/dev/null; \
	  if "$<" --index "$$t/x" >/dev/null;then exit 1;fi;done; \
	cp "$$f" "$$t/bad";echo x >>"$$t/bad"; \
	if $(MAKE) -s --no-print-directory joint-index SEEK_STREAM="$$t/bad" SEEK_INDEX="$$t/index" >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/index"; \
	awk '{f+=$$1;k+=$$2;s+=$$3}END{if(NR!=16||f!=4812)exit 1;print NR,f,k,s}' "$$t/out"

.PHONY: verify-joint-index test-index-offsets
verify-joint-index: $(BUILD_DIR)/packet_audit
	@set -euo pipefail;test -f "$(SEEK_INDEX)";"$<" --index "$(SEEK_STREAM)" |cmp - "$(SEEK_INDEX)"

test-index-offsets: $(BUILD_DIR)/packet_audit
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/offsets.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	f="$(GALLERY)/sample-10s_100.aaa";"$<" --index "$$f" >"$$t/base"; \
	check() { $(MAKE) -s --no-print-directory verify-joint-index SEEK_INDEX="$$1" SEEK_STREAM="$$2"; }; \
	check "$$t/base" "$$f"; \
	reject() { if check "$$@" >/dev/null 2>&1;then exit 1;fi; }; \
	for k in 1 2 3 4 5 6 7 8 9;do awk -v k=$$k 'NR==302{$$k++}{print}' "$$t/base" >"$$t/changed";reject "$$t/changed" "$$f";done; \
	head -n 302 "$$t/base" >"$$t/short";reject "$$t/short" "$$f"; \
	reject "$$t/base" "$(GALLERY)/sample-10s_250.aaa"; \
	cp "$$f" "$$t/swap";printf 'x' >>"$$t/swap";reject "$$t/base" "$$t/swap";echo 'PASS: all index fields, alternate rate, short index, trailing stream data'


$(BUILD_DIR)/seek_frame: tests/seek_frame.ll tests/seek_snapshot.ll src/llvm/codec.ll $(EXPORT_OBJECTS)
	@set -eo pipefail; { sed -n '/^%AaaCtx = type {/,/^}/p' src/llvm/codec.ll;cat "$<" tests/seek_snapshot.ll; } | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(EXPORT_OBJECTS) $(LINK_FLAGS) -o "$@"

.PHONY: joint-seek
joint-seek: $(BUILD_DIR)/seek_frame $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;dst="$(SEEK_OUTPUT)";k="$(SEEK_FRAME)"; \
	test -n "$$dst" && test ! -e "$$dst" && test ! -L "$$dst" || exit 1; \
	[[ "$$k" =~ ^[0-9]{1,10}$$ ]] || exit 1; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	cp "$(SEEK_STREAM)" "$$t/input";idx="$(SEEK_INDEX)"; \
	"$(BUILD_DIR)/packet_audit" --index "$$t/input" >"$$t/index"; \
	if test -e "$$idx" || test -L "$$idx";then test -f "$$idx";cmp "$$idx" "$$t/index"; \
	else test -x "$$(dirname "$$idx")";echo "Using temporary index for missing $$idx" >&2;fi; \
	awk -v k="$$k" '$$1==k{print}' "$$t/index" >"$$t/row"; \
	(cd "$$t";"$(abspath $<)" $(if $(filter 1,$(SEEK_RESTORE)),restore) <row >info); \
	rm "$$t/input" "$$t/index" "$$t/row";mv "$$t" "$$dst"


.PHONY: test-joint-seek
test-joint-seek: $(BUILD_DIR)/seek_frame $(BUILD_DIR)/packet_audit
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/seek.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	f="$(GALLERY)/video_100.aaa";"$(BUILD_DIR)/packet_audit" --index "$$f" >"$$t/i"; \
	seek(){ $(MAKE) -s --no-print-directory joint-seek SEEK_STREAM="$$f" SEEK_INDEX="$$t/i" SEEK_FRAME="$$1" SEEK_OUTPUT="$$t/$$2"; }; \
	for k in 0 50 251;do seek "$$k" "$$k"; \
	  awk -v k="$$k" '$$1==k{print $$1,$$7,$$8,6220800,6400,$$6,$$6+$$5,48000,2}' "$$t/i"|cmp - "$$t/$$k/info";done; \
	for k in -1 300 2.5 '' 9999999999999 1foo;do if seek "$$k" bad >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/bad";done; \
	if seek 1 0 >/dev/null 2>&1;then exit 1;fi; \
	echo x >>"$$t/i";if seek 250 bad >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/bad";echo "PASS: reset, successor, bounds and failed publication"


.PHONY: test-seek-pcm
test-seek-pcm: $(BUILD_DIR)/seek_frame $(BUILD_DIR)/packet_audit
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/seekpcm.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for c in $(CLIPS);do f="$(GALLERY)/$$c"_100;"$(BUILD_DIR)/packet_audit" --index "$$f.aaa" >"$$t/i"; \
	  case "$$c" in video) k=251;hz=48000;ch=2;; sample-10s) k=302;hz=44100;ch=2;; sample-10s-2160p) k=151;hz=44100;ch=1;; *) k=51;hz=0;ch=0;;esac; \
	  $(MAKE) -s --no-print-directory joint-seek SEEK_STREAM="$$f.aaa" SEEK_INDEX="$$t/i" SEEK_FRAME="$$k" SEEK_OUTPUT="$$t/$$c"; \
	  read -r ord reset pos rgb bytes first end rate channels <"$$t/$$c/info"; \
	  test "$$rate" = "$$hz";test "$$ch" = "$$channels";test "$$bytes" = "$$(( (end-first)*2*ch ))"; \
	  if ((ch));then dd if="$$f.pcm" bs="$$((2*ch))" skip="$$first" count="$$((end-first))" 2>/dev/null|cmp - "$$t/$$c/frame.pcm";else test "$$end" = 0;test ! -s "$$t/$$c/frame.pcm";fi; \
	  echo "$$c $$k $$first $$end $$bytes";done


LINEAR_HASHES ?= $(BUILD_DIR)/linear-check
.PHONY: linear-digests test-seek-linear
linear-digests: $(BUILD_DIR)/aaa
	@set -euo pipefail;export LC_ALL=C;g="$(GALLERY)";dst="$(LINEAR_HASHES)";test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;size=1920x1080;test "$$c" != sample-10s-2160p || size=3840x2160; \
	  "$<" decode "$$g/$$f.aaa" /dev/fd/3 3 "$$t/$$f.pcm" 3>&1 >"$$t/$$f.log" | \
	    ffmpeg -v error -f rawvideo -pixel_format gbrp -video_size "$$size" -framerate 30 -i pipe:0 -map 0:v -c:v copy -f framehash -hash sha256 - >"$$t/$$f.hash"; \
	  cmp "$$t/$$f.pcm" "$$g/$$f.pcm";n=300;test "$$c" != sample-10s || n=303;test "$$(grep -c '^0,' "$$t/$$f.hash")" -eq "$$n";echo "$$f $$n"; \
	done;done;mv "$$t" "$$dst"

test-seek-linear: $(BUILD_DIR)/seek_frame $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/seekcmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;g="$(GALLERY)/$$f";d="$(LINEAR_HASHES)/$$f";cmp "$$d.pcm" "$$g.pcm"; \
	  "$(BUILD_DIR)/packet_audit" --index "$$g.aaa" >"$$t/i"; \
	  awk '$$4{print $$1;print $$1+1}' "$$t/i" >"$$t/targets"; \
	  while read -r k;do \
	    $(MAKE) -s --no-print-directory joint-seek SEEK_STREAM="$$g.aaa" SEEK_INDEX="$$t/i" SEEK_FRAME="$$k" SEEK_OUTPUT="$$t/out"; \
	    read -r ord reset pos rgb bytes first end rate ch <"$$t/out/info";test "$$ord" = "$$k"; \
	    hash=$$(shasum -a 256 <"$$t/out/frame.gbr"|cut -c1-64); \
	    awk -v k="$$k" -v h="$$hash" '$$1=="0,"&&$$3==k","&&$$NF==h{n++}END{if(n!=1)exit 1}' "$$d.hash"; \
	    if ((ch));then dd if="$$d.pcm" bs="$$((2*ch))" skip="$$first" count="$$((end-first))" 2>/dev/null|cmp - "$$t/out/frame.pcm";else test ! -s "$$t/out/frame.pcm";fi; \
	    echo "$$f $$ord $$reset $$hash $$first $$end";rm -r "$$t/out"; \
	  done <"$$t/targets"; \
	done;done


$(BUILD_DIR)/seek_time: tests/seek_time.ll
	@mkdir -p "$(BUILD_DIR)"
	@set -eo pipefail;$(OPT) $(OPT_FLAGS) "$<"|$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: joint-seek-time test-seek-time
joint-seek-time: $(BUILD_DIR)/seek_time
	@set -euo pipefail;k=$$(printf '%s\n' "$(SEEK_TIME)"|"$<"); \
	$(MAKE) -s --no-print-directory joint-seek SEEK_FRAME="$$k"

test-seek-time: $(BUILD_DIR)/seek_time $(BUILD_DIR)/packet_audit $(BUILD_DIR)/seek_frame
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/seektime.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	f="$(GALLERY)/video_100.aaa";"$(BUILD_DIR)/packet_audit" --index "$$f" >"$$t/i"; \
	for x in 0/1:0 1/30:1 4999999999999999999/3000000000000000000:49 5/3:50 9223372036854775807/9223372036854775807:30 999999/100000:299;do \
	  test "$$(echo "$$x"|cut -d: -f1|"$<")" = "$$(echo "$$x"|cut -d: -f2)";done; \
	for x in /2 2/ 0/0 1/0 -1/2 1/2/3 1.5/2 9223372036854775808/1 4294967295/30;do if echo "$$x"|"$<" >"$$t/res";then exit 1;fi;test ! -s "$$t/res";done; \
	seek(){ $(MAKE) -s --no-print-directory joint-seek-time SEEK_STREAM="$$f" SEEK_INDEX="$$t/i" SEEK_TIME="$$1" SEEK_OUTPUT="$$t/$$2"; }; \
	seek 25100001/3000000 hit;test "$$(cut -d' ' -f1 "$$t/hit/info")" = 251; \
	if seek 10/1 miss >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/miss";echo 'PASS: exact boundaries, large rationals, malformed inputs and end exclusion'


.PHONY: test-seek-tail
test-seek-tail: $(BUILD_DIR)/seek_frame $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/seektail.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do \
	  f=sample-10s_$$r;g="$(GALLERY)/$$f";d="$(LINEAR_HASHES)/$$f";cmp "$$d.pcm" "$$g.pcm"; \
	  "$(BUILD_DIR)/packet_audit" --index "$$g.aaa" >"$$t/i"; \
	  seek(){ $(MAKE) -s --no-print-directory joint-seek SEEK_STREAM="$$g.aaa" SEEK_INDEX="$$t/i" SEEK_FRAME="$$1" SEEK_OUTPUT="$$t/out"; }; \
	  seek 302;read -r ord reset pos rgb bytes first end rate ch <"$$t/out/info"; \
	  test "$$ord" = 302;test "$$reset" -gt 0;test "$$reset" -lt 302;test "$$first" = 446430;test "$$end" = 450526; \
	  tail -c 16384 "$$d.pcm"|cmp - "$$t/out/frame.pcm";hash=$$(shasum -a 256 <"$$t/out/frame.gbr"|cut -c1-64); \
	  awk -v h="$$hash" 'END{if($$3!="302,"||$$NF!=h)exit 1}' "$$d.hash"; \
	  echo "$$f $$ord $$reset $$hash $$first $$end";rm -r "$$t/out"; \
	  if seek 303 >"$$t/over" 2>&1;then exit 1;fi;test ! -e "$$t/out"; \
	done


.PHONY: test-missing-index
test-missing-index: $(BUILD_DIR)/seek_frame $(BUILD_DIR)/packet_audit
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/missing.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	f="$(GALLERY)/video_100.aaa";seek(){ $(MAKE) -s --no-print-directory joint-seek SEEK_STREAM="$$f" SEEK_INDEX="$$t/i" SEEK_FRAME=251 SEEK_OUTPUT="$$t/$$1"; }; \
	seek auto 2>"$$t/log";grep -q 'temporary index' "$$t/log";test ! -e "$$t/i"; \
	"$(BUILD_DIR)/packet_audit" --index "$$f" >"$$t/i";seek known;diff -r "$$t/known" "$$t/auto"; \
	: >"$$t/i";if seek bad >/dev/null 2>&1;then exit 1;fi; \
	rm "$$t/i";ln -s missing "$$t/i";if seek bad >/dev/null 2>&1;then exit 1;fi; \
	rm "$$t/i";mkdir "$$t/i";if seek bad >/dev/null 2>&1;then exit 1;fi; \
	rmdir "$$t/i";f="$$t/truncated";head -c 17000 "$(GALLERY)/video_100.aaa" >"$$f"; \
	if seek bad >/dev/null 2>&1;then exit 1;fi;test ! -e "$$t/bad";echo 'PASS: temporary recovery, invalid indexes and incomplete stream'


.PHONY: test-seek-snapshot
test-seek-snapshot: $(BUILD_DIR)/seek_frame $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/restore.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;g="$(GALLERY)/$$f";d="$(LINEAR_HASHES)/$$f"; \
	  "$(BUILD_DIR)/packet_audit" --index "$$g.aaa" >"$$t/i";k=7; \
	  $(MAKE) -s --no-print-directory joint-seek SEEK_STREAM="$$g.aaa" SEEK_INDEX="$$t/i" SEEK_FRAME="$$k" SEEK_RESTORE=1 SEEK_OUTPUT="$$t/out" 2>"$$t/log"; \
	  read -r action at cost copies save load total <"$$t/log";test "$$action" = snapshot;test "$$at" = 3;test "$$cost" -gt 0; \
	  read -r ord reset pos rgb bytes first end rate ch <"$$t/out/info";test "$$ord" = "$$k"; \
	  hash=$$(shasum -a 256 <"$$t/out/frame.gbr"|cut -c1-64); \
	  awk -v k="$$k" -v h="$$hash" '$$1=="0,"&&$$3==k","&&$$NF==h{n++}END{if(n!=1)exit 1}' "$$d.hash"; \
	  if ((ch));then dd if="$$d.pcm" bs="$$((2*ch))" skip="$$first" count="$$((end-first))" 2>/dev/null|cmp - "$$t/out/frame.pcm";else test ! -s "$$t/out/frame.pcm";fi; \
	  echo "$$f $$at $$cost $$hash $$copies $$save $$load $$total";rm -r "$$t/out"; \
	done;done


SNAPSHOT_CAP ?= 67108864
.PHONY: price-snapshots
price-snapshots:
	@set -euo pipefail;export LC_ALL=C;[[ "$(SNAPSHOT_CAP)" =~ ^[0-9]{1,12}$$ ]]; \
	$(MAKE) -s --no-print-directory test-seek-snapshot | \
	awk -v cap="$(SNAPSHOT_CAP)" 'BEGIN{print "stream bytes copied save_us restore_us transfer_us slots"} \
	  {n=($$1~/2160p_/?129600:32400);if(NF!=8||$$3!=n*200+69356||$$5!=2*$$3||$$6<0||$$7<0||$$8<$$6+$$7||seen[$$1]++)exit 1; \
	  print $$1,$$3,$$5,$$6,$$7,$$8,int(cap/$$3)}END{if(NR!=16)exit 1}'


# Client clock sidecars from a source ledger and verified native packets.
PRESENTATION ?= $(SOURCE_REPORT)/presentation.tsv
$(BUILD_DIR)/client_clock: tests/client_clock.ll
	@mkdir -p "$(BUILD_DIR)"
	@set -euo pipefail;$(OPT) $(OPT_FLAGS) "$<"|$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: client-clock test-client-clock
client-clock: $(BUILD_DIR)/client_clock $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;d=$$(mktemp -d "$(BUILD_DIR)/clock.XXXXXX");trap 'rm -rf "$$d"' EXIT; \
	for c in $(CLIPS);do \
	  awk -v c="$$c" '$$1==c&&$$2=="audio"{split($$6,a,"/");hz=a[2];origin=$$7}$$1==c&&$$2=="video"{split($$6,b,"/");n++}END{if(!n)exit 1;print b[1],b[2],hz+0,n,origin+0}' "$(PRESENTATION)" >"$$d/header"; \
	  awk -v c="$$c" '$$1==c&&$$2=="video"{print $$4,$$5}' "$(PRESENTATION)" >"$$d/pts"; \
	  for r in 100 250 3000 10000;do \
	    "$(BUILD_DIR)/packet_audit" --index "$(GALLERY)/$$c"_"$$r.aaa" >"$$d/index"; \
	    { cat "$$d/header";paste "$$d/pts" "$$d/index"|awk 'NF!=11||$$3!=NR-1{exit 1}{print $$1,$$2,$$8,$$7,$$6}'; }|"$<" >"$$d/result"; \
	    awk -v c="$$c" -v r="$$r" '{print c,r,$$0}' "$$d/result" >>"$$d/all"; \
	  done;done;cat "$$d/all"

test-client-clock: $(BUILD_DIR)/client_clock
	@set -euo pipefail;$(MAKE) -s --no-print-directory client-clock | \
	awk 'NR==FNR{if($$2=="video"){k=idx[$$1]++;span[$$1,k]=$$5;p[$$1,k]=$$4;t[$$1,k]=$$6}next} \
	  $$10!=span[$$1,$$3]||$$4!=p[$$1,$$3]||$$5"/"$$6!=t[$$1,$$3]{exit 1}END{if(FNR!=4812)exit 1;print FNR,"clock records"}' "$(PRESENTATION)" -; \
	for h in '0 1' '1 0' '-1 2' '1 2147483648';do if printf '%s 48000 1 0\n0 1 0 1600 1\n' "$$h"|"$<" >/dev/null;then exit 1;fi;done


.PHONY: test-variable-ticks
test-variable-ticks: $(BUILD_DIR)/client_clock
	@set -euo pipefail;printf '1 90000 48000 3 0\n0 3003 0 1601 1\n3003 1502 1601 801 0\n4505 4504 2402 2402 0\n' |"$<"| \
	  awk 'BEGIN{split("3003 1502 4504",d)}$$8!=d[NR]||$$2!=end{exit 1}{end+=$$8}END{if(end!=9009||NR!=3)exit 1}'; \
	for span in 0 -1;do if printf '1 30 0 1 0\n0 %s 0 0 1\n' "$$span"|"$<" >/dev/null;then exit 1;fi;done


.PHONY: test-clock-order
test-clock-order: $(BUILD_DIR)/client_clock
	@set -euo pipefail;trial(){ printf '1 30 48000 2 0\n-3 1 12 5 1\n%s\n' "$$1"|"$<" >/dev/null; }; \
	trial '-2 1 17 7 1';for x in '-3 1 17 7 0' '-4 1 17 7 1' '-2 1 11 7 1';do if trial "$$x";then exit 1;fi;done


.PHONY: test-sample-grid
test-sample-grid: $(BUILD_DIR)/client_clock
	@set -euo pipefail;printf '1001 30000 48000 5 0\n-1 1 0 0 1\n0 1 0 1601 0\n1 1 1601 1602 0\n2 1 3203 1601 0\n3 1 4804 1602 1\n'|"$<"| \
	awk 'BEGIN{split("-1602 0 1601 3203 4804 6406",a)}$$9!=a[NR]||$$10!=a[NR+1]{exit 1}END{if(NR!=5)exit 1}'; \
	$(MAKE) -s --no-print-directory client-clock|awk '$$11!=int($$4*$$5*$$8/$$6)||$$12!=int(($$4+$$10)*$$5*$$8/$$6){exit 1}END{if(NR!=4812)exit 1}'


.PHONY: test-clock-range
test-clock-range: $(BUILD_DIR)/client_clock
	@set -euo pipefail;check(){ printf '1 48000 48000 1 0\n%s\n' "$$1"|"$<"; }; \
	check '9223372036854775806 1 9223372036854771711 4096 1'|cut -d' ' -f10,11|grep -qx '9223372036854775807 9223372036854775807'; \
	for x in '0 1 9223372036854771712 4096 1' '0 1 9223372036854775808 1 1' '9223372036854775806 2 0 1 1';do if check "$$x" >/dev/null;then exit 1;fi;done; \
	if printf '2147483647 1 384000 1 0\n9223372036854775806 1 0 0 1\n'|"$<" >/dev/null;then exit 1;fi


.PHONY: test-clock-origin
test-clock-origin: $(BUILD_DIR)/client_clock
	@set -euo pipefail;origin(){ printf '1 30 48000 2 %s\n1 1 0 1600 1\n2 1 1600 1600 0\n' "$$1"|"$<"; }; \
	origin -1024|cut -d' ' -f9,10,12,13|cmp - <(printf '1600 3200 -1024 576\n3200 4800 576 2176\n'); \
	origin 2400|cut -d' ' -f9,10,12,13|cmp - <(printf '1600 3200 2400 4000\n3200 4800 4000 5600\n'); \
	if origin 9223372036854774000 >/dev/null;then exit 1;fi


.PHONY: test-clock-skew
test-clock-skew: $(BUILD_DIR)/client_clock
	@set -euo pipefail;$(MAKE) -s --no-print-directory client-clock| \
	awk '$$16!=$$14-$$11||$$17!=$$15-$$12{exit 1}$$1!="sample-10s"&&($$16||$$17){exit 1} \
	  $$3==299&&$$17==-441{early++}$$3==302&&$$16==2047&&$$17==4671{late++}END{if(early!=4||late!=4||NR!=4812)exit 1}'; \
	if printf '1 1 1 1 9223372036854775807\n-1 1 0 0 1\n'|"$<" >/dev/null;then exit 1;fi


.PHONY: client-ends test-client-ends
client-ends: $(BUILD_DIR)/client_clock $(BUILD_DIR)/packet_audit
	@set -euo pipefail;d=$$(mktemp -d "$(BUILD_DIR)/ends.XXXXXX");trap 'rm -rf "$$d"' EXIT; \
	$(MAKE) -s --no-print-directory client-clock >"$$d/times"; \
	for c in $(CLIPS);do for r in 100 250 3000 10000;do \
	  f="$(LINEAR_HASHES)/$$c"_$$r;pcm=$$(wc -c <"$$f.pcm");frames=$$(grep -c '^0,' "$$f.hash"); \
	  ch=$$(od -An -tu4 -j24 -N4 "$(GALLERY)/$$c"_"$$r.aaa"); \
	  awk -v c="$$c" -v r="$$r" -v frames="$$frames" -v bytes="$$pcm" -v ch="$$ch" 'NR==FNR{if($$1==c){end[$$2]=$$7+$$8;size[$$2]=$$8;count[$$2]=$$9}next} \
	    $$1==c&&$$2==r{v=$$4+$$10;a=$$15;n++;s=$$13}END{if(n!=frames||n!=count["video"]||v!=end["video"]||a!=end["audio"]+0||s!=size["audio"]+0|| \
	    bytes!=s*ch*2||(ch>0)!=(count["audio"]>0))exit 1;print c,r,n,v,a,bytes}' "$(PRESENTATION)" "$$d/times" >>"$$d/report"; \
	done;done;cat "$$d/report"

test-client-ends:
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/endtest.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s --no-print-directory client-ends >"$$t/report";test "$$(wc -l <"$$t/report")" = 16; \
	for track in audio video;do awk -v t="$$track" 'BEGIN{OFS="\t"}$$1=="sample-10s-2160p"&&$$2==t{$$8++}{print}' "$(PRESENTATION)" >"$$t/bad"; \
	  if $(MAKE) -s --no-print-directory client-ends PRESENTATION="$$t/bad" >"$$t/out" 2>/dev/null;then exit 1;fi;test ! -s "$$t/out";done; \
	cp "$(LINEAR_HASHES)"/*.{hash,pcm} "$$t/";echo x >>"$$t/sample-10s-2160p_100.pcm"; \
	if $(MAKE) -s --no-print-directory client-ends LINEAR_HASHES="$$t" >"$$t/out" 2>/dev/null;then exit 1;fi; \
	test ! -s "$$t/out";cat "$$t/report"


# Instrument the file decoder privately. CLOCK_MONOTONIC is 6 on Darwin.
$(BUILD_DIR)/aaa_service: src/llvm/codec.ll tests/packet_service.ll $(EDGE_OBJS) Makefile
	@set -euo pipefail; \
	{ awk '/%rh + = call i64 @fread.*%fbuf/{a++;print "  %cpu0 = call double @aaa_cpu_sec()\n  %io0 = call i64 @ticks()"} \
	  /^do_dec:$$/{b++;print;print "  store i64 0,ptr @service_audio\n  %io1 = call i64 @ticks()";next} \
	  /^dec_aud:$$/{c++;print;print "  %aud0 = call i64 @ticks()";next} \
	  /call void @aaa10_audio_dec\(ptr %synthesis_a/{d++;print;print "  %aud1 = call i64 @ticks()\n  %audns = sub i64 %aud1,%aud0\n  store i64 %audns,ptr @service_audio";next} \
	  /call i32 @decode_packet.*%custom/{e++;print;print "  %io2 = call i64 @ticks()";next} \
	  /^dec_next:$$/{commit=1}commit&&/call void @aaa_ctx_swap_ref/{f++;commit=0;print;print "  call void @service_emit(i64 %fidx,i64 %flen,i64 %io0,i64 %io1,i64 %io2,double %cpu0)";next} \
	  {print}END{if(a!=1||b!=1||c!=1||d!=1||e!=1||f!=1)exit 1}' "$<"; \
	  sed 's/@clock_gettime(i32 1,/@clock_gettime(i32 $(if $(filter Darwin,$(UNAME_S)),6,1),/' tests/packet_service.ll; } >"$@.ll"; \
	$(OPT) $(OPT_FLAGS) "$@.ll"|$(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(EDGE_OBJS) $(LINK_FLAGS) -o "$@"

SERVICE_DIR ?= $(BUILD_DIR)/packet-service
.PHONY: packet-service
packet-service: $(BUILD_DIR)/aaa_service $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;dst="$(SERVICE_DIR)";test ! -e "$$dst"; \
	t=$$(mktemp -d "$$dst.tmp.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;g="$(GALLERY)/$$f";"$(BUILD_DIR)/packet_audit" --index "$$g.aaa" >"$$t/i"; \
	  "$<" decode "$$g.aaa" /dev/null 3 "$$t/audio" >"$$t/$$f.log" 2>"$$t/$$f.time";cmp "$$t/audio" "$$g.pcm"; \
	  paste "$$t/$$f.time" "$$t/i"|awk 'NF!=18||$$1!="service"||$$2!=NR-1||$$2!=$$10||$$3!=$$12||$$4<0||$$5<=0||$$6<0||$$6>$$5||$$7<0||$$8!=$$4+$$5+$$7||$$9<0||(($$6>0)!=($$14>0)){exit 1} \
	    {s+=$$8;audio+=$$6;late+=($$8*30>1e9)}END{if(NR<300)exit 1;print NR,s/NR/1e6,audio/NR/1e6,late}' >"$$t/$$f.mean";echo "$$f $$(cat "$$t/$$f.mean")"; \
	done;done;rm "$$t/audio" "$$t/i";mv "$$t" "$$dst"


.PHONY: test-clock-resets
test-clock-resets: $(BUILD_DIR)/client_clock
	@set -euo pipefail;probe(){ printf '1 30 48000 2 -20\n2 1 1200 1600 1\n%s\n' "$$1"|"$<"; }; \
	probe '3 1 2800 1600 1'|awk 'NR==2&&($$12!=2780||$$13!=4380){exit 1}END{if(NR!=2)exit 1}'; \
	for x in '4 1 2800 1600 1' '3 1 2801 1600 1' '3 1 2799 1600 1';do if probe "$$x" >/dev/null;then exit 1;fi;done; \
	$(MAKE) -s --no-print-directory client-clock|awk '$$9&&$$3{if($$11!=v||$$14!=a)exit 1;n++}{v=$$12;a=$$15}END{if(n!=28)exit 1}'


.PHONY: test-fractional-clocks
test-fractional-clocks: $(BUILD_DIR)/client_clock
	@set -euo pipefail;export LC_ALL=C; \
	for fps in 24000 30000 60000;do for hz in 44100 48000;do \
	  awk -v f="$$fps" -v h="$$hz" 'BEGIN{print 1001,f,h,f,0;for(i=0;i<f;i++){n=int((i+1)*1001*h/f);printf "%d 1 %d %d %d\n",i,a,n-a,i%97==0;a=n}}'|"$<"| \
	  awk -v f="$$fps" -v h="$$hz" 'BEGIN{step=h*1001;unit=int(step/f);extra=step%f} \
	    {if($$9!=s||$$14!=0||$$15!=0)exit 1;rem+=extra;s+=unit;if(rem>=f){rem-=f;s++}if($$10!=s||$$11!=s)exit 1} \
	    END{if(NR!=f||rem!=0||s!=h*1001)exit 1;print f,h,NR,s}'; \
	done;done; \
	printf '1001 60000 48000 2 0\n6000000000000 1 4804800000000000 800 1\n6000000000001 1 4804800000000800 801 1\n'|"$<"| \
	  cut -d' ' -f9,10|cmp - <(printf '4804800000000000 4804800000000800\n4804800000000800 4804800000001601\n')


# Revalidate measured packet rows before aggregating across time.
.PHONY: checked-service stage-latencies test-stage-latencies
checked-service: $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/checked.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;"$<" --index "$(GALLERY)/$$f.aaa" >"$$t/i"; \
	  paste "$(SERVICE_DIR)/$$f.time" "$$t/i"|awk -v c="$$c" -v r="$$r" 'NF!=18||$$1!="service"||$$2!=NR-1||$$2!=$$10||$$3!=$$12||$$5<=0||$$6>$$5||$$8!=$$4+$$5+$$7||(($$6>0)!=($$14>0)){exit 1} \
	    {for(j=2;j<=9;j++)if($$j!~/^[0-9]+$$/||$$j>1e12)exit 1;print c,r,$$2,$$4,$$5,$$6,$$7,$$8,$$9,$$13}END{if(NR<300)exit 1}' >>"$$t/all"; \
	done;done;cat "$$t/all"

stage-latencies:
	@set -euo pipefail;export LC_ALL=C;$(MAKE) -s --no-print-directory checked-service | \
	awk 'BEGIN{split("input joint audio output total",stage)}{for(i=4;i<=8;i++)print $$1,$$2,stage[i-3],$$i}'|sort -k1,1 -k2,2n -k3,3 -k4,4n| \
	awk 'function report(){if(n)print name,n,v[int((n*50+99)/100)],v[int((n*95+99)/100)],v[int((n*99+99)/100)],v[n]} \
	{key=$$1" "$$2" "$$3;if(name!=key){report();n=0;name=key}v[++n]=$$4}END{report()}'

test-stage-latencies:
	@set -euo pipefail;export LC_ALL=C;$(MAKE) -s --no-print-directory stage-latencies | \
	awk 'NF!=8||$$5>$$6||$$6>$$7||$$7>$$8||$$4!=($$1=="sample-10s"?303:300){exit 1} \
	  $$3=="audio"&&$$1~/Bunny/&&$$8!=0{exit 1}$$1=="video"&&$$2==100&&$$3=="joint"{print $$5,$$6,$$7,$$8}END{if(NR!=80)exit 1}'| \
	cmp - <(cut -d' ' -f5 "$(SERVICE_DIR)/video_100.time"|sort -n|awk 'NR==150||NR==285||NR==297||NR==300{printf "%s%s",$$1,NR==300?"\n":" "}')


COLD_FRAMES ?= 30
.PHONY: startup-throughput test-startup-throughput
startup-throughput:
	@set -euo pipefail;export LC_ALL=C;[[ "$(COLD_FRAMES)" =~ ^[1-9][0-9]{0,2}$$ ]]; \
	$(MAKE) -s --no-print-directory checked-service|awk -v k="$(COLD_FRAMES)" 'function emit(){if(!a||!b)exit 1;printf "%s %s %d %d %.9f %.9f %.9f\n",c,r,a,b,a*1e9/x,b*1e9/y,(a+b)*1e9/(x+y)} \
	  $$3==0{if(NR>1)emit();a=b=x=y=0;c=$$1;r=$$2}$$3<k{a++;x+=$$8;next}{b++;y+=$$8}END{emit()}'

test-startup-throughput:
	@set -euo pipefail;export LC_ALL=C;for k in 1 30 299;do \
	  $(MAKE) -s --no-print-directory startup-throughput COLD_FRAMES="$$k"| \
	    awk -v k="$$k" '$$3!=k||$$4!=($$1=="sample-10s"?303:300)-k||($$3/$$5+$$4/$$6-($$3+$$4)/$$7)^2>1e-12{exit 1}END{if(NR!=16)exit 1}'; \
	done;for k in 0 300 -1;do if $(MAKE) -s --no-print-directory startup-throughput COLD_FRAMES="$$k" >/dev/null 2>&1;then exit 1;fi;done


# Replay one recorded client at a time without modifying the codec.
CPU_WINDOW_US ?= 300000
$(BUILD_DIR)/runtime_window: tests/runtime_window.ll
	@set -euo pipefail;mkdir -p "$(BUILD_DIR)";$(OPT) $(OPT_FLAGS) "$<"|$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: runtime-window test-runtime-window
runtime-window: $(BUILD_DIR)/runtime_window
	@set -euo pipefail;export LC_ALL=C;[[ "$(CPU_WINDOW_US)" =~ ^[0-9]{1,12}$$ ]]; \
	d=$$(mktemp -d "$(BUILD_DIR)/runtime.XXXXXX");trap 'rm -rf "$$d"' EXIT; \
	$(MAKE) -s --no-print-directory checked-service >"$$d/in"; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  awk -v c="$$c" -v r="$$r" -v cap="$(CPU_WINDOW_US)" '$$1==c&&$$2==r{print $$3,$$9,cap,$$5,$$6}' "$$d/in"|"$<"| \
	  awk -v c="$$c" -v r="$$r" '{print c,r,$$0}' >>"$$d/out"; \
	done;done;cat "$$d/out"

test-runtime-window: $(BUILD_DIR)/runtime_window
	@set -euo pipefail;awk 'BEGIN{for(i=0;i<=32;i++)print i,(i?1:40),30,2000000,0}'|"$<"| \
	  awk 'NR==1&&($$2!=30||$$3!=40||$$4!=10){exit 1}NR==30&&($$2!=0||$$3!=69||$$4!=39){exit 1}NR>30&&($$2!=1||$$3!=30||$$4){exit 1}END{if(NR!=33)exit 1}'; \
	for x in '1 1 1 1 0' '0 -1 2 1 0' '0 2' '0 2 -1 1 0' '0 2 1 0 0' '0 2 1 1 2';do if echo "$$x"|"$<" >/dev/null;then exit 1;fi;done; \
	$(MAKE) -s --no-print-directory runtime-window|awk '$$4<0||$$6<0||$$6!=($$5>$(CPU_WINDOW_US)?$$5-$(CPU_WINDOW_US):0){exit 1}{n+=($$6>0)}END{if(NR!=4812)exit 1;print NR,n}'


.PHONY: test-inference-forecast
test-inference-forecast: $(BUILD_DIR)/runtime_window
	@set -euo pipefail;printf '0 1 100 73333333 0\n1 1 100 3333333 0\n2 1 100 1 0\n'|"$<"|cut -d' ' -f5,6|cmp - <(printf '33333333 0\n43333333 -10000000\n33333333 0\n'); \
	$(MAKE) -s --no-print-directory runtime-window|awk '$$7+$$8!=33333333||(!$$3&&$$8){exit 1}{over+=($$8<0)}END{if(NR!=4812)exit 1;print NR,over}'


.PHONY: test-pcm-reserve
test-pcm-reserve: $(BUILD_DIR)/runtime_window
	@set -euo pipefail;printf '0 1 100 13333333 1000000\n1 1 100 13333333 5000\n2 1 100 13333333 5000\n'|"$<"| \
	  awk 'NR==1&&($$7!=250000||$$8){exit 1}NR==2&&($$7!=1000000||$$8!=4250000){exit 1}NR==3&&$$7!=968750{exit 1}END{if(NR!=3)exit 1}'; \
	$(MAKE) -s --no-print-directory runtime-window|awk '(($$1~/Bunny/)!=($$9==0))||$$10<0{exit 1}{n+=($$9>0);spare+=($$10>0)}END{if(NR!=4812||n!=3612)exit 1;print NR,n,spare}'


# Estimate a cache hit by replaying the observed prefix service cost.
SNAPSHOT_PRICES ?= $(BUILD_DIR)/snapshot-prices
.PHONY: cache-work test-cache-work
cache-work:
	@set -euo pipefail;export LC_ALL=C;$(MAKE) -s --no-print-directory checked-service| \
	  awk 'NR==FNR{if(FNR==1){if($$1!="stream"||$$6!="transfer_us")exit 1;next} \
	    if(NF!=7||seen[$$1]++||$$2!=($$1~/2160p_/?25989356:6549356)||$$6!~/^[0-9]+$$/||$$7!~/^[0-9]+$$/)exit 1; \
	    slots[$$1]=$$7;cost[$$1]=$$6;next} \
	    {f=$$1"_"$$2;if(!(f in cost))exit 1;if($$3<4)prefix[f]+=$$9;if($$3==3){hit=slots[f]>0;charged=hit?cost[f]:prefix[f]; \
	      print f,hit,prefix[f],charged,prefix[f]-charged;rows++}}END{if(rows!=16||FNR!=4812)exit 1}' "$(SNAPSHOT_PRICES)" -

test-cache-work:
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/cachecost.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s --no-print-directory cache-work >"$$t/work"; \
	awk 'NR==FNR{if(FNR<=4)s+=$$9;next}$$1=="video_100"&&$$3!=s{exit 1}$$5!=$$3-$$4{exit 1}END{if(FNR!=16)exit 1}' "$(SERVICE_DIR)/video_100.time" "$$t/work"; \
	awk 'NR>1{$$7=0}{print}' "$(SNAPSHOT_PRICES)" >"$$t/cold"; \
	$(MAKE) -s --no-print-directory cache-work SNAPSHOT_PRICES="$$t/cold"|awk '$$2||$$5{exit 1}END{if(NR!=16)exit 1}'; \
	head -n 16 "$$t/cold" >"$$t/incomplete";if $(MAKE) -s --no-print-directory cache-work SNAPSHOT_PRICES="$$t/incomplete" >/dev/null 2>&1;then exit 1;fi;cat "$$t/work"


.PHONY: service-cores test-service-cores
service-cores:
	@set -euo pipefail;export LC_ALL=C;[[ "$(ASSUMED_CORES)" =~ ^[1-9][0-9]{0,4}$$ ]]; \
	$(MAKE) -s --no-print-directory checked-service|awk -v cores="$(ASSUMED_CORES)" 'function emit(){if(t<=0)exit 1;printf "%s %s %d %.9f %.9f\n",c,r,cores,cpu*1000/t,100*cpu*1000/(t*cores)} \
	  $$3==0{if(NR>1)emit();c=$$1;r=$$2;t=cpu=0}{t+=$$8;cpu+=$$9}END{emit()}'

test-service-cores:
	@set -euo pipefail;export LC_ALL=C;for n in 1 4 8;do $(MAKE) -s --no-print-directory service-cores ASSUMED_CORES="$$n";done | \
	awk '{key=$$1"_"$$2;if($$3==1)base[key]=$$4;if($$4!=base[key]||($$5*$$3-100*$$4)^2>1e-12)exit 1}END{if(NR!=48)exit 1}'; \
	for n in '' 0 1.5 -2;do if $(MAKE) -s --no-print-directory service-cores ASSUMED_CORES="$$n" >/dev/null 2>&1;then exit 1;fi;done


# File playback with serial service, all bytes available at time zero.
PREROLL_NS ?= 100000000
.PHONY: presentation-replay test-presentation-replay
presentation-replay:
	@set -euo pipefail;export LC_ALL=C;[[ "$(PREROLL_NS)" =~ ^[0-9]{1,12}$$ ]]; \
	d=$$(mktemp -d "$(BUILD_DIR)/deadlines.XXXXXX");trap 'rm -rf "$$d"' EXIT; \
	$(MAKE) -s --no-print-directory checked-service >"$$d/service"; \
	$(MAKE) -s --no-print-directory client-clock >"$$d/clock"; \
	awk -v lag="$(PREROLL_NS)" 'NR==FNR{key=$$1 SUBSEP $$2 SUBSEP $$3;cost[key]=$$8;next} \
	  {key=$$1 SUBSEP $$2 SUBSEP $$3;if(!(key in cost))exit 1;if(!$$3){now=0;first=$$4}now+=cost[key]; \
	  due=lag+int(($$4-first)*$$5*1e9/$$6);late=now-due;pcm="NA NA NA";if($$8&&$$13>$$7){offset=($$14*$$6-first*$$5*$$8)*1e9/($$8*$$6);adue=lag+int(offset)-(offset<int(offset));pcm=sprintf("%.0f %.0f %d",adue,now-adue,(now>adue))}printf "%s %d %d %.0f %.0f %.0f %d %s\n",$$1,$$2,$$3,now,due,late,(late>0),pcm;delete cost[key]} \
	  END{for(k in cost)exit 1}' "$$d/service" "$$d/clock"

test-presentation-replay:
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/preroll.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for lag in 0 100000000;do $(MAKE) -s --no-print-directory presentation-replay PREROLL_NS="$$lag" |cut -d' ' -f1-7 >"$$t/$$lag";done; \
	paste "$$t/0" "$$t/100000000"|awk 'NF!=14||$$4!=$$11||$$5+100000000!=$$12||$$6-100000000!=$$13||$$14!=($$13>0){exit 1} \
	  !$$3&&$$7!=1{exit 1}$$1=="sample-10s"&&$$3==300&&$$5!=10010000000{exit 1} \
	  {cold+=$$7;buffered+=$$14}END{if(NR!=4812||cold<=buffered)exit 1;print NR,cold,buffered}'


.PHONY: test-modality-lateness
test-modality-lateness:
	@set -euo pipefail;$(MAKE) -s --no-print-directory presentation-replay PREROLL_NS=100000000| \
	  awk 'NF!=10{exit 1}$$1~/Bunny/{if($$8!="NA"||$$9!="NA"||$$10!="NA")exit 1;absent++;next} \
	    $$4-$$8!=$$9||$$10!=($$9>0)||($$1!="sample-10s"&&$$5!=$$8){exit 1} \
	    $$1=="sample-10s"&&$$3==300&&$$5-$$8!=10000000{exit 1} \
	    {video+=$$7;audio+=$$10;active++}END{if(active!=3612||absent!=1200)exit 1;print active,video,audio}'


# Reuse the strict full plane reader, double buffering both operands.
$(BUILD_DIR)/full_moments: tests/full_moments.ll tests/rgb_probe.ll $(BUILD_DIR)/native.flags
	@set -euo pipefail;{ cat "$<";sed -e '/^; Accumulate only/,/^define private i1 @scan/{ /^define private i1 @scan/!d; }' \
	  -e 's/%other = getelementptr i8, ptr %second, i64 %size/%base = getelementptr i8, ptr %second, i64 %size\n  %back = getelementptr i8, ptr %base, i64 %size/' \
	  -e '/^  %j = phi i64 \[0, %entry\], \[%next, %advance\]/i\  %other = phi ptr [%base,%entry],[%past,%advance]\n  %past = phi ptr [%back,%entry],[%other,%advance]' \
	  -e '/^  %ok = call i1 @measure/c\  %prior = getelementptr i8,ptr %past,i64 %offset\n  %ok = call i1 @measure(ptr %src,ptr %rec,ptr %prev,ptr %prior,i64 %n,i64 %j,i64 %c)' \
	  -e 's/@calloc(i64 %n, i64 9)/@calloc(i64 %n, i64 12)/' tests/rgb_probe.ll; } >"$@.ll"; \
	$(OPT) $(OPT_FLAGS) "$@.ll" | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

MOMENT_DIR ?= $(BUILD_DIR)/moments
.PHONY: native-moments
native-moments: $(BUILD_DIR)/full_moments $(BUILD_DIR)/aaa
	@set -euo pipefail;export LC_ALL=C;dst="$(MOMENT_DIR)";mkdir -p "$$dst"; \
	t=$$(mktemp -d "$(BUILD_DIR)/mom.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;g="$(GALLERY)/$$f";w=1920;h=1080;n=300; \
	  if test "$$c" = sample-10s-2160p;then w=3840;h=2160;fi;if test "$$c" = sample-10s;then n=303;fi; \
	  "$(BUILD_DIR)/aaa" decode "$$g.aaa" /dev/fd/3 3 "$$t/audio" 3>&1 >"$$t/decode"| \
	    "$<" "$$w" "$$h" "$$n" "$(MEDIA)/$$c.gbr" /dev/stdin >"$$t/rows";cmp "$$t/audio" "$$g.pcm"; \
	  awk -v n="$$n" -F'[ :]+' 'NR==FNR{m[FNR,0]=$$8;m[FNR,1]=$$10;m[FNR,2]=$$6;next} \
	    NF!=18||$$1!=int((FNR-1)/3)||$$2!=(FNR-1)%3||((($$6+$$7-2*$$8)/$$3-m[$$1+1,$$2])^2>0.000027){exit 1}END{if(FNR!=3*n)exit 1}' "$$g.psnr" "$$t/rows"; \
	  mv "$$t/rows" "$$dst/$$f.mom";echo "$$f $$n"; \
	done;done


$(BUILD_DIR)/full_pcm: tests/full_pcm.ll tests/pcm_score.ll $(BUILD_DIR)/native.flags
	@set -euo pipefail;{ sed '/ptr @peak_row,/c\  call void @energy(ptr %x,ptr %y,i64 %j,i64 %start,i64 %end)' tests/pcm_score.ll;cat "$<"; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: moment-pcm
moment-pcm: $(BUILD_DIR)/full_pcm $(BUILD_DIR)/packet_audit
	@set -euo pipefail;export LC_ALL=C;dst="$(MOMENT_DIR)";mkdir -p "$$dst"; \
	t=$$(mktemp -d "$(BUILD_DIR)/sound.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;n=300;hz=44100;ch=2;case "$$c" in video)hz=48000;;sample-10s-2160p)ch=1;;sample-10s)n=303;;*)ch=0;;esac; \
	  "$(BUILD_DIR)/packet_audit" --index "$(GALLERY)/$$f.aaa" >"$$t/i"; \
	  if ((ch));then pcm="$(MEDIA)/$$c.pcm";"$<" "$$pcm" "$(GALLERY)/$$f.pcm" "$$(wc -c <"$$pcm")" "$$ch" "$$n" "$$hz" peaks >"$$t/a"; \
	  else awk '{print $$1,0,0,0}' "$$t/i" >"$$t/a";fi; \
	  paste "$$t/a" "$$t/i"|awk -v n="$$n" -v ch="$$ch" 'NF!=13||$$1!=NR-1||$$1!=$$5||$$2!=ch*$$9||$$3<0||$$3>1||$$4<0||$$4>1{exit 1}END{if(NR!=n)exit 1}'; \
	  paste "$$t/a" "$$t/i"|awk '{print $$1,$$2,$$3,$$4,$$8}' >"$$t/new";mv "$$t/new" "$$dst/$$f.rms";done;done


$(BUILD_DIR)/moment_kan: tests/moment_kan.ll tests/moment_loss.ll tests/moment_options.ll $(BUILD_DIR)/native.flags
	@set -euo pipefail;cat tests/moment_kan.ll tests/moment_loss.ll tests/moment_options.ll|$(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

MOMENT_LOSS ?= 0
MOMENT_EPOCHS ?= 64
MOMENT_RATES ?= 100 250 3000 10000
.PHONY: train-moments test-brightness
train-moments: $(BUILD_DIR)/moment_kan
	@set -euo pipefail;export LC_ALL=C;d="$(MOMENT_DIR)";t=$$(mktemp -d "$(BUILD_DIR)/fit.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in $(MOMENT_RATES);do for c in $(CLIPS);do \
	  f="$$c"_$$r;n=300;test "$$c" != sample-10s||n=303; \
	  paste -d' ' - - - <"$$d/$$f.mom" >"$$t/planes"; \
	  { echo "$(MOMENT_LOSS) $$n $(MOMENT_EPOCHS)";paste "$$d/$$f.rms" "$$t/planes"|awk 'NF!=59{exit 1}{print}'; } | \
	    "$<" |awk -v c="$$c" -v r="$$r" 'NF!=6{exit 1}{print c,r,$$0}END{if(NR!=1)exit 1}' >>"$$t/result"; \
	done;done;cat "$$t/result"

test-brightness: $(BUILD_DIR)/moment_kan
	@set -euo pipefail;export LC_ALL=C;d="$(MOMENT_DIR)";f="$$d/video_100"; \
	t=$$(mktemp -d "$(BUILD_DIR)/mean.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	paste -d' ' - - - <"$$f.mom" >"$$t/planes";paste "$$f.rms" "$$t/planes" >"$$t/set"; \
	{ echo '0 300 64';cat "$$t/set"; }|"$<" >"$$t/out"; \
	awk 'NR==FNR{a=($$9-$$10+$$27-$$28+$$45-$$46)/(3*255*$$8);if(NR<=200)x+=a*a/400;else y+=a*a/200;next} \
	  ($$3-x)^2>1e-20||($$5-y)^2>1e-20||$$4>=$$3{exit 1}' "$$t/set" "$$t/out"; \
	for key in 1 2 3 7 8;do if { echo '0 300 1';awk -v k="$$key" 'NR==70{$$k=-1}{print}' "$$t/set"; } 2>/dev/null|"$<" >/dev/null;then exit 1;fi;done


$(BUILD_DIR)/moment_check: tests/moment_check.ll tests/moment_kan.ll tests/moment_loss.ll tests/moment_options.ll $(BUILD_DIR)/native.flags
	@set -euo pipefail;{ sed '/^define i32 @main()/,$$d' tests/moment_kan.ll;cat tests/moment_loss.ll tests/moment_options.ll "$<"; } | \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-moment-objective
test-moment-objective: $(BUILD_DIR)/moment_check $(BUILD_DIR)/moment_kan
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/obj.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for c in $(CLIPS);do f="$(MOMENT_DIR)/$$c"_100;head -n 18 "$$f.mom"|paste -d' ' - - - >"$$t/p"; \
	  { echo "$(MOMENT_LOSS) 6 1";paste <(head -n 6 "$$f.rms") "$$t/p"; }|"$<";done; \
	$(MAKE) -s --no-print-directory train-moments >"$$t/train"; \
	awk 'NF!=8||$$3!=2*$$4{exit 1}{for(i=5;i<=8;i++)if($$i!~/^[0-9.]+(e[-+]?[0-9]+)?$$/)exit 1;before+=$$5;after+=$$6}END{if(NR!=4*$(words $(MOMENT_RATES))||after>=before)exit 1}' "$$t/train";cat "$$t/train"


.PHONY: test-channel-precision
test-channel-precision: $(BUILD_DIR)/moment_kan
	@set -euo pipefail;export LC_ALL=C;d="$(MOMENT_DIR)";f="$$d/video_100";t=$$(mktemp -d "$(BUILD_DIR)/noise.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	paste -d' ' - - - <"$$f.mom" >"$$t/planes";paste "$$f.rms" "$$t/planes" >"$$t/set"; \
	{ echo '12 300 64';cat "$$t/set"; }|"$<" >"$$t/out"; \
	awk 'NR==FNR{if(NR<=200)for(c=0;c<3;c++){k=11+18*c;v[c]+=($$k+$$(k+1)-2*$$(k+2))/(200*65025*$$8)}next} \
	  {for(c=0;c<3;c++)s+=(v[c]<1/64?v[c]:1/64)/2;if((s-$$3)^2>1e-18)exit 1}' "$$t/set" "$$t/out"; \
	{ echo '12 300 64';awk 'NR>200{$$11=0;$$12=0;$$13=0;$$9=0;$$10=0}{print}' "$$t/set"; }|"$<" >"$$t/change"; \
	cmp <(cut -d' ' -f1-4 "$$t/out") <(cut -d' ' -f1-4 "$$t/change");if cmp -s "$$t/out" "$$t/change";then exit 1;fi


# Null the original row for all reverse sweeps. The saved activity and
# support must suffice, even when the row can no longer be accessed.
.PHONY: test-moment-mask
test-moment-mask: $(BUILD_DIR)/moment_kan
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/mask.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ awk '/call void @kan\(ptr %input/{n++;sub("ptr %input","ptr null")}{print}END{if(n!=1)exit 1}' tests/moment_kan.ll;cat tests/moment_loss.ll tests/moment_options.ll; }| \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/alt.o";$(LINKER) "$$t/alt.o" $(LINK_FLAGS) -o "$$t/alt"; \
	for c in $(CLIPS);do f="$(MOMENT_DIR)/$$c"_100;n=300;test "$$c" != sample-10s||n=303; \
	  paste -d' ' - - - <"$$f.mom" >"$$t/planes";{ echo "12 $$n 64";paste "$$f.rms" "$$t/planes"; } >"$$t/data"; \
	  "$<" <"$$t/data" >"$$t/base";"$$t/alt" <"$$t/data" >"$$t/new";cmp "$$t/base" "$$t/new";done


.PHONY: test-quadratic
test-quadratic: $(BUILD_DIR)/moment_kan
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/quad.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' tests/moment_kan.ll;cat tests/moment_loss.ll tests/moment_options.ll tests/test_quadratic.ll; }| \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"


.PHONY: test-response-settling
test-response-settling: $(BUILD_DIR)/moment_kan
	@set -euo pipefail;export LC_ALL=C;d="$(MOMENT_DIR)";f="$$d/video_100";t=$$(mktemp -d "$(BUILD_DIR)/settle.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	paste -d' ' - - - <"$$f.mom" >"$$t/planes";paste "$$f.rms" "$$t/planes" >"$$t/data"; \
	{ echo '14 300 64';awk '{$$5=(NR==1||NR==206);print}' "$$t/data"; }|"$<" >"$$t/out"; \
	awk 'NR==FNR{if(NR<=6||(NR>=206&&NR<=211))for(c=0;c<3;c++){k=11+c*18;v[NR>200]+=($$k+$$(k+1)-2*$$(k+2))/(2*65025*$$8)}next} \
	  ($$3-v[0]/200)^2>1e-18||($$5-v[1]/100)^2>1e-18{exit 1}' "$$t/data" "$$t/out"; \
	{ echo '14 300 64';awk '{$$5=0;print}' "$$t/data"; }|"$<"|awk '$$3||$$4||$$5||$$6{exit 1}END{if(NR!=1)exit 1}'


# Read the trained model penalty separately from its held data loss.
.PHONY: test-moment-smooth
test-moment-smooth:
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/smooth.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed -e '/^  %printed = call i32 (ptr,...)/i\  %penalty = call double @roughness(double 0.0)' \
	    -e 's/double %test,double %held)/double %penalty,double %held)/' tests/moment_kan.ll;cat tests/moment_loss.ll tests/moment_options.ll; }| \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/alt.o";$(LINKER) "$$t/alt.o" $(LINK_FLAGS) -o "$$t/alt"; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do f="$(MOMENT_DIR)/$$c"_$$r;n=300;test "$$c" != sample-10s||n=303; \
	  paste -d' ' - - - <"$$f.mom" >"$$t/planes";{ echo "12 $$n 64";paste "$$f.rms" "$$t/planes"; } >"$$t/data"; \
	  for k in 0 2;do MOMENT_VARIANT=$$k "$$t/alt" <"$$t/data" >>"$$t/$$k";done;done;done; \
	paste "$$t/0" "$$t/2"|awk 'NF!=12||$$5<=0{exit 1}{a+=$$5;b+=$$11;n+=($$11<$$5)}END{if(NR!=16||b>=a)exit 1;print NR,n,a/NR,b/NR}'


.PHONY: test-moment-scales
test-moment-scales:
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/scales.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' tests/moment_kan.ll;cat tests/moment_loss.ll tests/moment_options.ll tests/test_scales.ll; }| \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"


.PHONY: test-first-moment
test-first-moment:
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/first.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' tests/moment_kan.ll;cat tests/moment_loss.ll tests/moment_options.ll tests/test_first_moment.ll; }| \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"


.PHONY: test-fit-rollback
test-fit-rollback:
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/rollback.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' tests/moment_kan.ll;cat tests/moment_loss.ll tests/moment_options.ll tests/test_rollback.ll; }| \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"

JOINT_FIT_LL = tests/kn_files.ll tests/moment_kan.ll tests/moment_loss.ll tests/joint_flow.ll tests/joint_features.ll tests/joint_memory.ll tests/joint_frozen.ll tests/joint_codes.ll tests/joint_price.ll tests/joint_search.ll tests/wave_loss.ll tests/joint_wave.ll tests/joint_tone.ll tests/joint_lift.ll tests/joint_start.ll tests/joint_export.ll tests/joint_fit.ll
$(BUILD_DIR)/joint_fit: $(JOINT_FIT_LL) $(BUILD_DIR)/native.flags
	@set -euo pipefail;{ sed '/^define internal void @kan(/,$$d' tests/moment_kan.ll; \
	  echo 'declare void @llvm.memcpy.p0.p0.i64(ptr,ptr,i64,i1 immarg)';sed $(KN_STAT_ABI) -e "" tests/kn_files.ll;cat $(filter-out tests/kn_files.ll tests/moment_kan.ll,$(JOINT_FIT_LL)); } >"$@.ll"; \
	$(OPT) $(OPT_FLAGS) "$@.ll"|$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

JOINT_FIT ?= 0
.PHONY: test-joint-fit
test-joint-fit: $(BUILD_DIR)/joint_fit
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/jfit.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for r in $(MOMENT_RATES);do for c in $(CLIPS);do f="$(MOMENT_DIR)/$$c"_$$r;n=300;test "$$c" != sample-10s||n=303; \
	  ch=2;case "$$c" in sample-10s-2160p) ch=1;; Big_Buck*) ch=0;; esac; \
	  paste -d' ' - - - <"$$f.mom" >"$$t/p"; \
	  if test -n "$${JOINT_DIR:-}";then export JOINT_FILE="$$JOINT_DIR/$$c"_$$r.kan;fi; \
	  { echo "$(JOINT_FIT) $$n $(MOMENT_EPOCHS)";paste "$$f.rms" "$$t/p"|awk 'NF!=59{exit 1}{print}'; }|WAVE_CH="$$ch" WAVE_REF="$(MEDIA)/$$c.pcm" WAVE_DEC="$(WAVE_DIR)/$$c"_$$r.pcm "$<" >"$$t/out"||{ echo "joint fit failed $$f" >&2;exit 1; }; \
	  if test -n "$${TRACE_WAVE:-}";then head -1 "$$t/out" >>"$$TRACE_WAVE";fi; \
	  if test -n "$${TRACE_KNOTS:-}";then awk -v c="$$c" -v r="$$r" '$$1=="knot"{print c,r,$$2,$$3,$$4,$$5}' "$$t/out" >>"$$TRACE_KNOTS";fi; \
	  echo "$$c $$r $$(tail -1 "$$t/out")" >>"$$t/report";done;done; \
	awk 'NF!=13||$$3!=2*$$4{exit 1}{for(i=5;i<=13;i++)if($$i!~/^-?[0-9.]+(e[-+]?[0-9]+)?$$/)exit 1;before+=$$5;after+=$$6}END{if(NR!=4*$(words $(MOMENT_RATES))||after>=before)exit 1}' "$$t/report";cat "$$t/report"

.PHONY: test-joint-steps
test-joint-steps: $(BUILD_DIR)/joint_fit tests/test_joint_fit.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/jstep.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' "$<.ll";cat tests/test_joint_fit.ll; } | \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"

.PHONY: test-joint-series test-code-series
test-code-series: test-codes
test-joint-series: test-joint-steps
test-joint-series test-code-series:
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/series.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	first=0;last=24;if test "$@" = test-code-series;then first=25;last=55;fi; \
	run_fit() { $(MAKE) -s --no-print-directory test-joint-fit JOINT_FIT="$$1" MOMENT_RATES='100 250 3000 10000' MOMENT_EPOCHS=64 MOMENT_DIR="$$2"; }; \
	mkdir "$$t/changed";for rate in 100 250 3000 10000;do for clip in $(CLIPS);do \
	  key="$$clip"_$$rate;source="$(abspath $(MOMENT_DIR))/$$key";dest="$$t/changed/$$key"; \
	  ln -s "$$source.mom" "$$dest.mom";n=200;test "$$clip" != sample-10s||n=202; \
	  awk -v n="$$n" 'NR>n && $$2>0{$$4=0.5}{print}' "$$source.rms" >"$$dest.rms"; \
	done;done; \
	for ((mode=first;mode<=last;mode++));do f="$$t/$$mode";run_fit "$$mode" "$(MOMENT_DIR)" >"$$f";run_fit "$$mode" "$$t/changed" >"$$t/perturbed"; \
	  if ((mode>=32 && mode<=38));then \
	    cmp <(cut -d' ' -f1-6 "$$f") <(cut -d' ' -f1-6 "$$t/perturbed"); \
	    if ((mode>=36));then cmp <(cut -d' ' -f1-12 "$$t/34") <(cut -d' ' -f1-12 "$$f");fi; \
	    echo "PASS source guided mode $$mode, 16 unchanged prefix fits";continue; \
	  fi; \
	  paste "$$f" "$$t/perturbed" |awk 'NF!=26||$$1!=$$14||$$2!=$$15||$$5!=$$18||$$6!=$$19||$$10!=$$23{exit 1}$$12!=$$25{changes++}$$6<$$5{wins++}END{if(NR!=16||changes!=12||wins!=16)exit 1}'; \
	  case $$mode in 31|48|53) cmp <(cut -d' ' -f1-12 "$$t/26") <(cut -d' ' -f1-12 "$$f");; \
	    39|51|52) paste "$$t/26" "$$f"|awk '$$19>$$6{exit 1}';;esac; \
	  case $$mode in 19|22) cmp <(cut -d' ' -f1-12 "$$t/0") <(cut -d' ' -f1-12 "$$f");; \
	    13|14|15) cmp <(awk '/^Big_Buck/{print}' "$$t/0"|cut -d' ' -f1-12) <(awk '/^Big_Buck/{print}' "$$f"|cut -d' ' -f1-12);;esac; \
	  echo "PASS joint mode $$mode, 16 prefix fits, 12 changed envelope labels"; \
	done
.PHONY: test-codes
test-codes: $(BUILD_DIR)/joint_fit tests/test_codes.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/codes.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' "$<.ll";cat tests/test_codes.ll; } | \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"

.PHONY: test-wave
test-wave: $(BUILD_DIR)/joint_fit tests/test_wave.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/wave.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' "$<.ll";cat tests/test_wave.ll; } | \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"

.PHONY: test-wave-swap
test-wave-swap: test-wave
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/swap.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for mode in 58 59;do TRACE_WAVE="$$t/$$mode.hash" $(MAKE) -s --no-print-directory test-joint-fit JOINT_FIT=$$mode MOMENT_EPOCHS=12 >"$$t/$$mode";done; \
	cmp "$$t/58" "$$t/59";cmp "$$t/58.hash" "$$t/59.hash"; \
	awk 'NF!=2{exit 1}$$1!=$$2 && $$2!=0{n++}END{if(n!=8||NR!=16)exit 1}' "$$t/58.hash"; \
	echo "PASS: full prediction traces follow all eight stereo swaps"

.PHONY: test-wave-input test-wave-series
test-wave-input: $(BUILD_DIR)/joint_fit
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/wave-in.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	f="$(MOMENT_DIR)/video_100";ref="$(MEDIA)/video.pcm";dec="$(WAVE_DIR)/video_100.pcm"; \
	paste -d' ' - - - <"$$f.mom" >"$$t/p"; \
	{ echo "57 300 1";paste "$$f.rms" "$$t/p"; } >"$$t/input"; \
	run() { WAVE_REF="$$1" WAVE_DEC="$$2" WAVE_CH="$$3" "$<" <"$$t/input" >/dev/null; }; \
	run "$$ref" "$$dec" 2;cp "$$dec" "$$t/trailer";printf x >>"$$t/trailer"; \
	head -c 1919999 "$$ref" >"$$t/short"; \
	for bad in "$$t/trailer" "$$ref" "$(WAVE_DIR)/video_250.pcm";do if run "$$ref" "$$bad" 2;then exit 1;fi;done; \
	if run "$$t/short" "$$dec" 2 || run "$$ref" "$$dec" 0 || run "$$ref" "$$dec" 3;then exit 1;fi; \
	echo "PASS: native PCM lengths, wrong capture, swapped role, invalid and missing channels"

test-wave-series: test-wave-swap test-wave-input
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/wave-all.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for m in {56..76};do $(MAKE) -s --no-print-directory test-joint-fit JOINT_FIT=$$m MOMENT_EPOCHS=12 >"$$t/$$m"; \
	  awk '$$1~/^Big_Buck/ && $$13!=0{exit 1}$$13<0{exit 1}END{if(NR!=16)exit 1}' "$$t/$$m"; \
	  echo "PASS full native waveform mode $$m";done; \
	cmp "$$t/71" "$$t/76";cmp "$$t/58" "$$t/59"
.PHONY: test-lift
test-lift: $(BUILD_DIR)/joint_fit tests/test_lift.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/wave.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' "$<.ll";cat tests/test_lift.ll; } | \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"

.PHONY: test-marginal
test-marginal: test-lift
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/marg.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for m in 83 85;do TRACE_KNOTS="$$t/knots" $(MAKE) -s --no-print-directory test-joint-fit JOINT_FIT=$$m MOMENT_EPOCHS=12 MOMENT_RATES="100 250 3000 10000" >"$$t/$$m";done; \
	cmp "$$t/83" "$$t/85"; \
	awk 'NF!=6 || seen[$$1,$$2,$$3]++ || $$3!=390+27*int(((NR-1)%9)/3)+(NR-1)%3 {exit 1} \
	{for(i=4;i<=6;i++)if($$i!~/^-?[0-9.]+(e[-+]?[0-9]+)?$$/)exit 1;d=$$4-$$5-$$6;if(d>1e-10||d< -1e-10)exit 1;if($$4!=0)n++}END{if(NR!=144||!n)exit 1}' "$$t/knots";cat "$$t/knots"

.PHONY: test-retention
test-retention: test-lift
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/retain.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	TRACE_WAVE="$$t/trace" $(MAKE) -s --no-print-directory test-joint-fit JOINT_FIT=88 MOMENT_EPOCHS=12 MOMENT_RATES="100 250 3000 10000" >"$$t/rows"; \
	awk 'NF!=5||$$1!="retain"||$$2!~/^[0-9]+$$/||$$2>12{exit 1} \
	{for(i=3;i<=5;i++)if($$i!~/^[0-9.]+(e[-+]?[0-9]+)?$$/)exit 1; \
	if($$5>1.01000001*$$3||$$5<$$3||$$4<$$3)exit 1;if($$4>1.01000001*$$3)repairs++} \
	END{if(NR!=16||!repairs)exit 1;print "PASS:",NR,"complete fits,",repairs,"retention violations corrected"}' "$$t/trace"

$(BUILD_DIR)/joint_render: $(BUILD_DIR)/joint_fit tests/joint_render.ll
	@set -euo pipefail;{ sed '/^define i32 @main()/,$$d' "$<.ll";cat tests/joint_render.ll; } >"$@.ll"; \
	$(OPT) $(OPT_FLAGS) "$@.ll"|$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-render
test-render: $(BUILD_DIR)/joint_render tests/test_render.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/render.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main(/,$$d' "$<.ll";cat tests/test_render.ll; } | \
	  $(OPT) $(OPT_FLAGS)|$(LLC) $(LLC_FLAGS) -o "$$t/check.o";$(LINKER) "$$t/check.o" $(LINK_FLAGS) -o "$$t/check";"$$t/check"; \
	printf 'KN41\003\0\0\0\001\0\0\0\002\0\0\0' >"$$t/h";head -c 792 /dev/zero >>"$$t/h"; \
	printf '\0\001\377\200\176\177\374\011\053' >"$$t/g";printf '\0\200\377\177\0\0\377\377' >"$$t/a"; \
	run() { "$<" "$$t/file" "$$t/a" "$$t/pcm" <"$$t/g" >"$$t/out"; }; \
	cp "$$t/h" "$$t/file";printf '\004\0\015' >>"$$t/file";run;cmp "$$t/g" "$$t/out";cmp "$$t/a" "$$t/pcm"; \
	for bad in '\004\0' '\004\0\033' '\004\0\0X' '\003\0\0' '\0\0\0' '\002\0\0' '\006\0\0';do \
	  cp "$$t/h" "$$t/file";printf '%b' "$$bad" >>"$$t/file";if run;then exit 1;fi;done; \
	echo 'PASS all 243 KAN head outputs, 131072 signed spline pairs, RGB and signed PCM identity, seven malformed cases'

# Exercise every byte value on independent ramps and all native PCM.
.PHONY: test-render-parity
test-render-parity: test-render
	@set -euo pipefail;export LC_ALL=C;t=$$(mktemp -d "$(BUILD_DIR)/parity.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	test -x "$(RENDER_REFERENCE)";test -d "$(JOINT_DIR)"; \
	for n in 300 303;do awk -v n="$$n" 'BEGIN{for(j=0;j<3*n;j++)for(i=0;i<256;i++)printf "%c",i}' >"$$t/$$n";done; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do f="$$c"_$$r;n=300;test "$$c" != sample-10s || n=303; \
	  cp "$(JOINT_DIR)/$$f.kan" "$$t/in";printf '\0\001\0\0' |dd of="$$t/in" bs=1 seek=4 conv=notrunc 2>/dev/null; \
	  "$(RENDER_REFERENCE)" "$$t/in" "$(WAVE_DIR)/$$f.pcm" "$$t/a" <"$$t/$$n" >"$$t/x"; \
	  "$(BUILD_DIR)/joint_render" "$$t/in" "$(WAVE_DIR)/$$f.pcm" "$$t/b" <"$$t/$$n" >"$$t/y"; \
	  cmp "$$t/a" "$$t/b";cmp "$$t/x" "$$t/y";echo "$$f matched"; \
	done;done

.PHONY: test-render-bounds
test-render-bounds: $(BUILD_DIR)/joint_render test-render
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/limits.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	printf 'KN41\001\0\0\0\001\0\0\0\002\0\0\0' >"$$t/h";head -c 792 /dev/zero >>"$$t/h";printf '\002\0\015' >>"$$t/h"; \
	head -c 3 /dev/zero >"$$t/g";head -c 4 /dev/zero >"$$t/a"; \
	run() { "$<" "$$t/file" "$$t/a" "$$t/pcm" <"$$t/g" >"$$t/out"; }; \
	for offset in 22 662 670 806;do for pair in '\060\100' '\060\300' '\360\177' '\370\177' '\057\100';do \
	  cp "$$t/h" "$$t/file";printf '%b' "$$pair"|dd of="$$t/file" bs=1 seek=$$offset conv=notrunc 2>/dev/null; \
	  if [[ $$pair == '\057\100' ]];then run;else if run;then exit 1;fi; test ! -s "$$t/out";fi; \
	done;done;echo 'PASS 20 readout and amplitude coefficient cases'

# Static upper envelope of instruction lines belonging to the linked image.
ICACHE_LINE ?= 64
ICACHE_IMAGES ?= $(BUILD_DIR)/joint_fit $(BUILD_DIR)/joint_render
.PHONY: render-footprint test-render-footprint
render-footprint: $(ICACHE_IMAGES)
	@set -euo pipefail;export LC_ALL=C; \
	case "$(ICACHE_LINE)" in 32|64|128) ;; *) exit 1;;esac; \
	printf 'image\ttext_bytes\tline_bytes\tunique_lines\tcovered_bytes\n'; \
	for image in $(ICACHE_IMAGES);do \
	  "$(LLVM_PREFIX)/bin/llvm-objdump" -h "$$image" | awk -v name="$$image" -v line=$(ICACHE_LINE) ' \
	    function hex(s,i,n,k){for(i=1;i<=length(s);i++){k=index("0123456789abcdef",tolower(substr(s,i,1)));if(!k)exit 1;n=n*16+k-1}return n} \
	    $$NF=="TEXT"{bytes=hex($$3);addr=hex($$4);if(!bytes)next; \
	      if(addr+bytes>=9007199254740992)exit 1;total+=bytes; \
	      for(i=int(addr/line);i<=int((addr+bytes-1)/line);i++)if(!seen[i]++)count++} \
	    END{if(!total)exit 1;printf "%s\t%d\t%d\t%d\t%d\n",name,total,line,count,count*line}'; \
	done

test-render-footprint: $(BUILD_DIR)/joint_render
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/lines.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for n in 32 64 128;do \
	  $(MAKE) --no-print-directory -s render-footprint ICACHE_IMAGES="$<" ICACHE_LINE=$$n >"$$t/a"; \
	  "$(LLVM_PREFIX)/bin/llvm-objdump" -h "$<" | awk '$$NF=="TEXT"{print $$3,$$4}' | \
	    while read -r bytes addr;do printf '%d %d\n' "0x$$bytes" "0x$$addr";done | \
	    awk -v n=$$n '{for(i=0;i<$$1;i++){b++;lines[int(($$2+i)/n)]=1}}END{for(i in lines)c++;print b,n,c,c*n}' >"$$t/b"; \
	  awk 'NR==2{print $$2,$$3,$$4,$$5}' "$$t/a" |cmp - "$$t/b";cat "$$t/a"; \
	done; \
	if $(MAKE) -s render-footprint ICACHE_LINE=0 ICACHE_IMAGES="$<" >/dev/null 2>&1;then exit 1;fi

.PHONY: test-parallel-kan
test-parallel-kan: $(BUILD_DIR)/joint_fit tests/parallel_kan.mlir tests/test_parallel_kan.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/parallel.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MLIR_OPT) tests/parallel_kan.mlir $(MLIR_GPU_OUTLINE_PASSES) -o "$$t/outline"; \
	for target in nvvm rocdl;do \
	  $(MLIR_OPT) "$$t/outline" --pass-pipeline="builtin.module(gpu.module(lower-affine,convert-scf-to-cf,convert-gpu-to-$$target,reconcile-unrealized-casts))" -o "$$t/$$target"; \
	  sed -n '/^  gpu.module @/,/^  }$$/ { /^  gpu.module @/d; /^  }$$/d; p; }' "$$t/$$target" | \
	    $(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/$$target.ll"; \
	done; \
	n=$$(grep -c 'gpu.func .*kernel' "$$t/outline");test "$$n" -ge 7; \
	$(LLC) -O3 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_80 "$$t/nvvm.ll" -o "$$t/ptx.s"; \
	$(LLC) -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 "$$t/rocdl.ll" -o "$$t/amd.s"; \
	test "$$(grep -c '\.entry ' "$$t/ptx.s")" = "$$n";test "$$(grep -c '\.amdhsa_kernel ' "$$t/amd.s")" = "$$n"; \
	$(MLIR_OPT) tests/parallel_kan.mlir $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/p.ll"; \
	{ sed '/^define i32 @main()/,$$d' "$<.ll";cat tests/test_parallel_kan.ll; } >"$$t/ref.ll"; \
	for module in p ref;do $(OPT) $(OPT_FLAGS) "$$t/$$module.ll" |$(LLC) $(LLC_FLAGS) -o "$$t/$$module.o";done; \
	$(LINKER) "$$t/p.o" "$$t/ref.o" $(LINK_FLAGS) -o "$$t/test";"$$t/test"; \
	echo "PASS parallel KAN, $$(grep -c 'gpu.func .*kernel' "$$t/outline") outlined kernels, PTX sm_80 and AMD gfx1100, host numerical comparison"

# Join complete pairs, independently charging model and transport bytes.
.PHONY: compare-render
compare-render:
	@set -euo pipefail;export LC_ALL=C; \
	test -n "$(WAVE_DIR)";test -n "$(RENDERED)";test -n "$(JOINT_DIR)"; \
	h=$$(shasum -a 256 "$(WAVE_DIR)/build/aaa10_weights.bin"|cut -d' ' -f1); \
	cmp "$(WAVE_DIR)/build/aaa10_weights.bin" "$(RENDERED)/build/aaa10_weights.bin"; \
	t=$$(mktemp);trap 'rm -f "$$t"' EXIT; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do f="$$c"_$$r; \
	  echo "$$c $$r $$(wc -c <"$(JOINT_DIR)/$$f.kan") $$(wc -c <"$(WAVE_DIR)/$$f.aaa")" >>"$$t"; \
	done;done; \
	awk -v h="$$h" ' \
	function number(x){return x~/^[0-9]+([.][0-9]+)?$$/ && x+0<1e7} \
	function equal(a,b){return a-b<0.000001 && b-a<0.000001} \
	function fail(){bad=1;print "Invalid evidence",FILENAME,FNR >"/dev/stderr";exit 1} \
	BEGIN{split("100 250 3000 10000",rates);OFS="\t"} \
	{key=$$1 SUBSEP $$2;r=$$2;n=($$1=="sample-10s"?303:300);audio=($$1!="Big_Buck_Bunny_1080_10s_5MB")} \
	FILENAME==ARGV[1]{if(NF!=4||$$3<=0||$$4<=0||key in bytes)fail();bytes[key]=$$3;base[key]=$$4;next} \
	FILENAME==ARGV[2]&&FNR==1{if($$19!="weights_sha256")fail();next} \
	{if(!(key in bytes)||$$4!=n||!number($$3)||!number($$5)||!number($$6)||!number($$7)||$$5>100||$$6>100)fail()} \
	FILENAME==ARGV[2]{if(NF!=19||seen[key]++||$$19!=h||!equal($$3,0.24*base[key]/n)||!number($$11)||(audio?!number($$16):$$16!="NA"))fail(); \
	  v[key]=$$5;m[key]=$$6;p[key]=$$7;s[key]=$$11;a[key]=$$16;kb[r]+=$$3;next} \
	{if(NF!=10||!seen[key]||done[key]++||$$10!=bytes[key]||!equal($$3,0.24*(base[key]+bytes[key])/n)||!number($$8)||(audio?!number($$9):$$9!="NA"))fail(); \
	  count[r]++;actual[r]+=$$3;bv[r]+=v[key];bn[r]+=m[key];cv[r]+=$$5;cn[r]+=$$6;dp[r]+=$$7-p[key];ds[r]+=$$8-s[key]; \
	  if(audio){da[r]+=$$9-a[key];na[r]++}wv[r]+=($$5>v[key]);wn[r]+=($$6>m[key])} \
	END{if(bad)exit 1;for(i=1;i<=4;i++)if(count[rates[i]]!=4||na[rates[i]]!=3)exit 1; \
	  print "target","base_kbps","kbps","base_vmaf","vmaf","d_vmaf","base_neg","neg","d_neg","d_rgb","d_ssim","d_apsnr","wins_v","wins_n"; \
	  for(i=1;i<=4;i++){r=rates[i];printf "%d\t%.6f\t%.6f\t%.6f\t%.6f\t%+.6f\t%.6f\t%.6f\t%+.6f\t%+.6f\t%+.6f\t%+.6f\t%d\t%d\n",r,kb[r]/4,actual[r]/4,bv[r]/4,cv[r]/4,(cv[r]-bv[r])/4,bn[r]/4,cn[r]/4,(cn[r]-bn[r])/4,dp[r]/4,ds[r]/4,da[r]/na[r],wv[r],wn[r]}}' \
	"$$t" "$(WAVE_DIR)/results.tsv" "$(RENDERED)/results.tsv"
.PHONY: test-compare-render
test-compare-render: compare-render
	@set -euo pipefail;t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	mkdir "$$t/build";cp "$(RENDERED)/build/aaa10_weights.bin" "$$t/build/"; \
	bad() { if $(MAKE) --no-print-directory -s compare-render RENDERED="$$t" >"$$t/out" 2>&1;then exit 1;fi; }; \
	src="$(RENDERED)/results.tsv";out="$$t/results.tsv"; \
	sed '1d' "$$src" >"$$out";bad; \
	{ cat "$$src";head -1 "$$src"; } >"$$out";bad; \
	for col in 3 4 10;do awk -v i="$$col" 'NR==1{$$i+=1}{print}' "$$src" >"$$out";bad;done; \
	for col in 5 6 7 8 9;do awk -v i="$$col" 'NR==1{$$i="NaN"}{print}' "$$src" >"$$out";bad;done; \
	cp "$$src" "$$out";echo x >>"$$t/build/aaa10_weights.bin";bad; \
	echo 'PASS missing row, duplicate, byte rate, frames, payload, five invalid scores and mismatched checkpoint'

.PHONY: test-render-contrast
test-render-contrast: $(BUILD_DIR)/joint_render
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/contrast.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	printf 'KN41\002\0\0\0\001\0\0\0\0\0\0\0' >"$$t/m"; \
	head -c 504 /dev/zero >>"$$t/m";printf '\0\0\015' >>"$$t/m"; \
	printf '\340\077'|dd of="$$t/m" bs=1 seek=102 conv=notrunc 2>/dev/null; \
	printf '\320\077'|dd of="$$t/m" bs=1 seek=174 conv=notrunc 2>/dev/null; \
	printf '\0\120\0\0\0\0' >"$$t/in";touch "$$t/empty"; \
	run() { "$<" "$$t/m" "$$t/empty" "$$t/pcm" <"$$t/in" >"$$t/out"; }; \
	unset JOINT_KEEP_AC;run;printf '\0\170\0\0\0\0'|cmp - "$$t/out"; \
	JOINT_KEEP_AC=1 run;printf '\012\132\0\0\0\0'|cmp - "$$t/out";test ! -s "$$t/pcm"; \
	for arg in '' 0 10 true;do if JOINT_KEEP_AC="$$arg" run;then exit 1;fi;test ! -s "$$t/out";done; \
	echo 'PASS contrast, shared exposure, clipping, silent output and four malformed flags'

.PHONY: test-kan-synthesis
test-kan-synthesis: $(BUILD_DIR)/joint_render tests/kan_synthesis.mlir tests/test_kan_synthesis.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/parallel.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MLIR_OPT) tests/kan_synthesis.mlir --inline $(MLIR_GPU_OUTLINE_PASSES) -o "$$t/outline"; \
	for target in nvvm rocdl;do \
	  $(MLIR_OPT) "$$t/outline" --pass-pipeline="builtin.module(gpu.module(lower-affine,convert-scf-to-cf,convert-gpu-to-$$target,reconcile-unrealized-casts))" -o "$$t/$$target"; \
	  sed -n '/^  gpu.module @/,/^  }$$/ { /^  gpu.module @/d; /^  }$$/d; p; }' "$$t/$$target" | \
	    $(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/$$target.ll"; \
	done; \
	n=$$(grep -c 'gpu.func .*kernel' "$$t/outline");test "$$n" -eq $$(grep -c 'scf.parallel (' tests/kan_synthesis.mlir); \
	$(LLC) -O3 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_80 "$$t/nvvm.ll" -o "$$t/ptx.s"; \
	$(LLC) -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 "$$t/rocdl.ll" -o "$$t/amd.s"; \
	test "$$(grep -c '\.entry ' "$$t/ptx.s")" = "$$n";test "$$(grep -c '\.amdhsa_kernel ' "$$t/amd.s")" = "$$n"; \
	$(MLIR_OPT) tests/kan_synthesis.mlir --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/p.ll"; \
	{ sed '/^define i32 @main(/,$$d' "$<.ll";cat tests/test_kan_synthesis.ll; } >"$$t/ref.ll"; \
	for module in p ref;do $(OPT) $(OPT_FLAGS) "$$t/$$module.ll" |$(LLC) $(LLC_FLAGS) -o "$$t/$$module.o";done; \
	$(LINKER) "$$t/p.o" "$$t/ref.o" $(LINK_FLAGS) -o "$$t/test";"$$t/test"; \
	echo "PASS synthesis KAN, $$(grep -c 'gpu.func .*kernel' "$$t/outline") outlined kernels, PTX sm_80 and AMD gfx1100, host numerical comparison"

# Keep the reference renderer unchanged and bind only the synthesis calls.
$(BUILD_DIR)/kn_replay: $(BUILD_DIR)/joint_render tests/kn_backend.ll tests/kan_synthesis.mlir
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/kn.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	$(MLIR_OPT) tests/kan_synthesis.mlir --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/p.ll"; \
	sed -e 's/call void @prepare_head(/call void @backend_prepare(/' \
	    -e 's/call void @pack_amplitudes(/call void @backend_pack(/' \
	    -e 's/call void @apply_plane(/call void @backend_plane(/' \
	    -e 's/call void @apply_wave(/call void @backend_wave(/' \
	    -e '/^  call void @readout(ptr @frozenHead/c\  call void @backend_select(i64 %i)' \
	    -e '/^  %audio = call ptr @open_arg/i\  call void @kn_decode(ptr @backendTable,ptr @words,ptr @backendRows,i64 %frames,i64 %cols)' \
	    "$<.ll" >"$$t/ref.ll";cat tests/kn_backend.ll >>"$$t/ref.ll"; \
	for name in prepare pack select plane wave;do test "$$(grep -c "call void @backend_$$name(" "$$t/ref.ll")" = 1;done; \
	test "$$(grep -c 'call void @kn_decode(' "$$t/ref.ll")" = 1; \
	for module in p ref;do $(OPT) $(OPT_FLAGS) "$$t/$$module.ll" |$(LLC) $(LLC_FLAGS) -o "$$t/$$module.o";done; \
	$(LINKER) "$$t/p.o" "$$t/ref.o" $(LINK_FLAGS) -o "$@"

# Full native replay from the frozen AA12 control. Use both readout modes.
KN_BASE ?= $(BUILD_DIR)/aaa
.PHONY: test-kn-native
test-kn-native: $(BUILD_DIR)/kn_replay $(KN_BASE)
	@set -euo pipefail;unset JOINT_KEEP_AC; \
	d=$$(mktemp -d "$(abspath $(BUILD_DIR))/knlive.XXXXXX");trap 'rm -rf "$$d"' EXIT; \
	g="$(abspath $(WAVE_DIR))";m="$(abspath $(JOINT_DIR))";b="$(abspath $(BUILD_DIR))";base="$(abspath $(KN_BASE))"; \
	cd "$$d";mkdir build;cp "$$g/build/aaa10_weights.bin" build/; \
	shasum -a 256 "$$base" "$$b/joint_render" "$$b/kn_replay" build/aaa10_weights.bin; \
	mkfifo a b c d x y u v; \
	for rate in 100 250 3000 10000;do for title in $(CLIPS);do \
	  f="$$title"_$$rate;model="$$m/$$f.kan";pcm="$$g/$$f.pcm"; \
	  cmp x y & p=$$!;cmp u v & q=$$!; \
	  "$$b/joint_render" "$$model" "$$pcm" first <a >x & r=$$!; \
	  "$$b/kn_replay" "$$model" "$$pcm" second <b >y & s=$$!; \
	  JOINT_KEEP_AC=1 "$$b/joint_render" "$$model" "$$pcm" third <c >u & t=$$!; \
	  JOINT_KEEP_AC=1 "$$b/kn_replay" "$$model" "$$pcm" fourth <d >v & w=$$!; \
	  "$$base" decode "$$g/$$f.aaa" /dev/fd/3 3 check 3>&1 >decode | tee a b c >d; \
	  for pid in $$p $$q $$r $$s $$t $$w;do wait "$$pid";done; \
	  cmp check "$$pcm";cmp first second;cmp first third;cmp first fourth; \
	  echo "$$f matched RGB and PCM in both modes"; \
	done;done

$(BUILD_DIR)/kn_archive: tests/kn_archive.ll $(BUILD_DIR)/native.flags
	@set -euo pipefail;$(OPT) $(OPT_FLAGS) "$<" |$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-kn-archive
test-kn-archive: $(BUILD_DIR)/kn_archive
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/archive.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	reject() { if "$<" base "$$t/bad" >"$$t/o";then exit 1;fi;test ! -s "$$t/o"; }; \
	damage() { cp "$$t/file" "$$t/bad";printf '%b' "$$2"|dd of="$$t/bad" bs=1 seek="$$1" conv=notrunc 2>/dev/null;reject; }; \
	for rate in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$rate;b="$(WAVE_DIR)/$$f.aaa";k="$(JOINT_DIR)/$$f.kan"; \
	  for mode in full ac;do \
	    "$<" "$$mode" "$$b" "$$k" >"$$t/file"; \
	    "$<" base "$$t/file"|cmp - "$$b";"$<" model "$$t/file"|cmp - "$$k"; \
	    test "$$("$(BUILD_DIR)/kn_archive" mode "$$t/file")" = "$$mode"; \
	  done; \
	  test "$$(dd if="$$t/file" bs=1 skip=16 count=4 2>/dev/null)" = GBR8; \
	  damage 16 RGB8;damage 16 BGR8;damage 40 '\0\0\0\0';damage 12 '\002'; \
	  if [[ $$c = Big_Buck* ]];then damage 20 S16L;else \
	    test "$$(dd if="$$t/file" bs=1 skip=20 count=4 2>/dev/null)" = S16L; \
	    damage 20 U16L;damage 20 S16B;damage 52 '\0\0\0\0';fi; \
	  case "$$c" in Big_Buck*) damage 24 MONO;;sample-10s-2160p) damage 24 LRI2;;*) damage 24 MONO;damage 24 RLI2;;esac; \
	  damage 56 '\377\377\377\377';damage "$$(($$(wc -c <"$$b")+44))" '\003'; \
	  case "$$c" in Big_Buck*) ch=0;count=0;;sample-10s-2160p) ch=1;count=441000;;sample-10s) ch=2;count=450526;;*) ch=2;count=480000;;esac; \
	  test "$$(od -An -tu4 -j28 -N4 "$$t/file")" -eq "$$count"; \
	  damage 28 '\377\377\377\377';damage 48 '\0\0\0\0';damage 60 '\0\0\0\0'; \
	  damage "$$(($$(wc -c <"$$b")+552+144*ch))" '\001\0'; \
	  head -c "$$(($$(wc -c <"$$t/file")-1))" "$$t/file" >"$$t/bad";reject; \
	  { head -c32 "$$t/file";printf '\001\0\001\0X\002\0\0\0';tail -c+33 "$$t/file"; } >"$$t/bad"; \
	  printf '\051' |dd of="$$t/bad" bs=1 seek=4 conv=notrunc 2>/dev/null; \
	  "$<" base "$$t/bad"|cmp - "$$b";"$<" model "$$t/bad"|cmp - "$$k"; \
	  printf '\200'|dd of="$$t/bad" bs=1 seek=38 conv=notrunc 2>/dev/null;reject; \
	  printf '\377\377'|dd of="$$t/bad" bs=1 seek=34 conv=notrunc 2>/dev/null;reject; \
	  damage 4 '\043';damage 4 '\001\020'; \
	  echo "$$f archive passed"; \
	done;done

# Offline repeated title study. Choose on prefix measurements only.
KN_TRIALS ?= $(BUILD_DIR)/kn41
KN_SELECTED ?= $(BUILD_DIR)/selected
.PHONY: select-kn
select-kn: $(BUILD_DIR)/kn_archive
	@set -euo pipefail;export LC_ALL=C;out="$(KN_SELECTED)";test ! -e "$$out";mkdir -p "$$(dirname "$$out")"; \
	t=$$(mktemp -d "$$out.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	for v in quality ac;do $(MAKE) -s --no-print-directory compare-render RENDERED="$(KN_TRIALS)/$$v" >"$$t/$$v.tsv";done; \
	printf 'clip\ttarget\tmode\tbytes\tkbps\tframes\tvmaf\tneg\trgb\tssim\tapsnr\tprefix_v\tprefix_n\tsuffix_v\tsuffix_n\n' >"$$t/results.tsv"; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;n=300;test "$$c" != sample-10s || n=303;g="$(WAVE_DIR)";d="$(KN_TRIALS)"; \
	  ref="$(MEDIA)/$$c.pcm";case "$$c" in Big_Buck*) ref=/dev/null;;esac; \
	  cmp "$$d/quality/$$f.pcm" "$$d/ac/$$f.pcm"; \
	  for v in base quality ac;do \
	    root="$$d/$$v";test "$$v" != base || root="$$g"; \
	    pair=$$(awk -v c="$$c" -v r="$$r" '$$1==c&&$$2==r{print $$5,$$6}' "$$root/results.tsv"); \
	    awk -v n="$$n" -v pair="$$pair" 'function score(x){sub(/,$$/,"",x);return x~/^[0-9]+([.][0-9]+)?$$/ && x+0<=100} BEGIN{s=int(2*n/3);split(pair,expected)}  /"pooled_metrics":/{exit} \
	      /"frameNum":/{if($$2!~/^[0-9]+,$$/||$$2+0!=i++)exit 1} \
	      /"vmaf":/{if(!score($$2)||i!=++a)exit 1;v[i>s]+=$$2} /"neg":/{if(!score($$2)||i!=++b)exit 1;g[i>s]+=$$2} \
	      END{dv=(v[0]+v[1])/n-expected[1];dg=(g[0]+g[1])/n-expected[2];if(a!=n||b!=n||i!=n||dv>1e-6||dv< -1e-6||dg>1e-6||dg< -1e-6)exit 1;printf "%.10f %.10f %.10f %.10f\n",v[0]/s,g[0]/s,v[1]/(n-s),g[1]/(n-s)}' "$$root/$$f.json" >"$$t/$$v.means"; \
	  done; \
	  cut -d' ' -f1,2 "$$t/base.means" "$$t/quality.means" "$$t/ac.means" >"$$t/$$f.prefix"; \
	  "$<" choose "$$g/$$f.aaa" "$(JOINT_DIR)/$$f.kan" "$$ref" "$$g/$$f.pcm" "$$d/ac/$$f.pcm" <"$$t/$$f.prefix" >"$$t/$$f.bin"; \
	  mode=base;root="$$g";v=base; \
	  if ! cmp -s "$$g/$$f.aaa" "$$t/$$f.bin";then \
	    mode=$$("$(BUILD_DIR)/kn_archive" mode "$$t/$$f.bin");v=quality;test "$$mode" != ac || v=ac;root="$$d/$$v"; \
	    "$<" base "$$t/$$f.bin"|cmp - "$$g/$$f.aaa";"$<" model "$$t/$$f.bin"|cmp - "$(JOINT_DIR)/$$f.kan"; \
	  fi; \
	  awk -v c="$$c" -v r="$$r" -v mode="$$mode" -v bytes="$$(wc -c <"$$t/$$f.bin")" \
	    'NR==1{for(j=1;j<=4;j++)u[j]=$$j;next}NR==2{for(j=1;j<=4;j++)delta[j]=$$j-u[j];next} \
	    $$1==c&&$$2==r{rows++;printf "%s\t%d\t%s\t%d\t%.6f\t%d\t%s\t%s\t%s\t%s\t%s\t%+.6f\t%+.6f\t%+.6f\t%+.6f\n",c,r,mode,bytes,bytes*0.24/$$4,$$4,$$5,$$6,$$7,(mode=="base"?$$11:$$8),(mode=="base"?$$16:$$9),delta[1],delta[2],delta[3],delta[4]}END{if(rows!=1)exit 1}' \
	    "$$t/base.means" "$$t/$$v.means" "$$root/results.tsv" >>"$$t/results.tsv"; \
	done;done; \
	awk 'BEGIN{OFS="\t";split("100 250 3000 10000",rates)}FNR==1{next} \
	  NR==FNR{key=$$1 SUBSEP $$2;kb[key]=$$3;v[key]=$$5;g[key]=$$6;p[key]=$$7;a[key]=$$16;next} \
	  {r=$$2;k=$$1 SUBSEP r;count[r]++;use[r]+=($$3!="base");rate[r]+=$$5;extra[r]+=$$5-kb[k];v0[r]+=v[k];g0[r]+=g[k]; \
	  dv[r]+=$$7-v[k];dg[r]+=$$8-g[k];dp[r]+=$$9-p[k];da[r]+=$$11-a[k];sv[r]+=$$14;sg[r]+=$$15} \
	  END{print "target","used","actual","extra","base_V","base_NEG","d_V","d_NEG","d_RGB","d_APSNR","suffix_d_V","suffix_d_NEG"; \
	  for(i=1;i<=4;i++){r=rates[i];if(count[r]!=4)exit 1;printf "%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%+.6f\t%+.6f\t%+.6f\t%+.6f\t%+.6f\t%+.6f\n",r,use[r],rate[r]/4,extra[r]/4,v0[r]/4,g0[r]/4,dv[r]/4,dg[r]/4,dp[r]/4,da[r]/3,sv[r]/4,sg[r]/4}}' \
	  "$(WAVE_DIR)/results.tsv" "$$t/results.tsv" >"$$t/summary.tsv"; \
	rm "$$t"/*.means;mv "$$t" "$$out";cat "$$out/results.tsv"

.PHONY: test-kn-choice
test-kn-choice: $(BUILD_DIR)/kn_archive
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/choice.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	g="$(WAVE_DIR)";m="$(JOINT_DIR)";f=video_100;b="$$g/$$f.aaa";k="$$m/$$f.kan";orig="$(MEDIA)/video.pcm"; \
	pick() { echo "$$1"| "$<" choose "$$b" "$$k" "$$orig" "$$2" "$$3" >"$$t/out"; }; \
	full='10 10 12 12 99 11';ac='10 10 11 11 13 12'; \
	pick "$$full" "$$orig" "$$orig";test "$$("$(BUILD_DIR)/kn_archive" mode "$$t/out")" = full; \
	pick "$$ac" "$$orig" "$$orig";test "$$("$(BUILD_DIR)/kn_archive" mode "$$t/out")" = ac; \
	pick '10 10 10 99 99 9' "$$orig" "$$orig";cmp "$$t/out" "$$b"; \
	pick "$$ac" "$$orig" "$$g/$$f.pcm";cmp "$$t/out" "$$b"; \
	cp "$$orig" "$$t/alt";printf '\177\177'|dd of="$$t/alt" bs=1 seek=1280000 conv=notrunc 2>/dev/null; \
	pick "$$full" "$$orig" "$$t/alt";test "$$("$(BUILD_DIR)/kn_archive" mode "$$t/out")" = full; \
	for bad in '1 2 3 4 5' '1 2 3 4 5 6 7' '1 2 3 4 NaN 6' '-1 2 3 4 5 6' '1 2 3 4 5 101';do \
	  if pick "$$bad" "$$orig" "$$orig";then exit 1;fi;test ! -s "$$t/out";done; \
	if pick "$$ac" "$$orig" /dev/null;then exit 1;fi;test ! -s "$$t/out"; \
	dd if="$$b" of="$$t/h" bs=32 count=1 2>/dev/null;b="$$t/synthetic"; \
	for delta in 0 1;do { cat "$$t/h";head -c "$$((50*($$(wc -c <"$$k")+32)-32-delta))" /dev/zero; } >"$$b"; \
	  pick "$$full" "$$orig" "$$orig"; \
	  if test "$$delta" = 0;then test "$$("$(BUILD_DIR)/kn_archive" mode "$$t/out")" = full;else cmp "$$t/out" "$$b";fi; \
	done;echo 'PASS two modes, bypass, waveform guard, suffix isolation, six invalid inputs and two byte boundaries'

# Build the parallel version of the existing continuous readout without
# maintaining a second implementation of its learned functions.
.PHONY: test-parallel-grid
test-parallel-grid: src/mlir/neural_av_ae.mlir tests/test_parallel_grid.ll $(BUILD_DIR)/native.flags
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/grid.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ echo 'module {';sed -n '/^  func.func private @tanh_r(/,/^  }/p; /^  func.func private @field_mix(/,/^  }/p; /^  func.func private @field_lookup(/,/^  }/p; /^  func.func @aaa_field_grid(/,/^  }/p' "$<";echo '}'; } >"$$t/serial"; \
	sed '/^  func.func @aaa_field_grid(/,/^  }/ { s/@aaa_field_grid(/@parallel_grid(/; s/scf.for %y = %rows to %end step %c1/scf.parallel (%x,%y) = (%c0,%rows) to (%dw,%end) step (%c1,%c1)/; /scf.for %x = %c0 to %dw step %c1/d;s/^      }$$/      scf.reduce/; }' "$$t/serial" >"$$t/grid"; \
	$(MLIR_OPT) "$$t/grid" --inline $(MLIR_GPU_OUTLINE_PASSES) -o "$$t/outline"; \
	for target in nvvm rocdl;do \
	  $(MLIR_OPT) "$$t/outline" --pass-pipeline="builtin.module(gpu.module(lower-affine,convert-scf-to-cf,convert-gpu-to-$$target,reconcile-unrealized-casts))" -o "$$t/$$target"; \
	  sed -n '/^  gpu.module @/,/^  }$$/ { /^  gpu.module @/d; /^  }$$/d; p; }' "$$t/$$target" | \
	    $(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/$$target.ll"; \
	done; \
	$(LLC) -O3 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_80 "$$t/nvvm.ll" -o "$$t/ptx.s"; \
	$(LLC) -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 "$$t/rocdl.ll" -o "$$t/amd.s"; \
	grep -q '\.entry parallel_grid_kernel' "$$t/ptx.s";grep -q '\.amdhsa_kernel parallel_grid_kernel' "$$t/amd.s"; \
	for name in serial grid;do $(MLIR_OPT) "$$t/$$name" --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$$t/$$name.o";done; \
	$(OPT) $(OPT_FLAGS) tests/test_parallel_grid.ll |$(LLC) $(LLC_FLAGS) -o "$$t/test.o"; \
	$(LINKER) "$$t/test.o" "$$t/serial.o" "$$t/grid.o" $(LINK_FLAGS) -o "$$t/test";"$$t/test";echo 'PASS parallel field grid on host, sm_80 and gfx1100 code generation'

.PHONY: test-kan-learning
test-kan-learning: $(BUILD_DIR)/native.flags tests/kan_learning.mlir tests/test_kan_learning.ll tests/kn_arena.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/parallel.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	sed '$$d' tests/kan_learning.mlir >"$$t/source"; \
	sed -n '/^  func.func private @adam_range(/,/^  }$$/p' src/mlir/nash_adapt.mlir | \
	  sed 's/func.func private @adam_range/func.func @kn_fused/;s/scf.for %i = %lo to %hi step %c1/scf.parallel (%i) = (%lo) to (%hi) step (%c1)/;s/^    }$$/      scf.reduce\n    }/' >>"$$t/source"; \
	echo '}' >>"$$t/source"; \
	$(MLIR_OPT) "$$t/source" --inline $(MLIR_GPU_OUTLINE_PASSES) -o "$$t/outline"; \
	for target in nvvm rocdl;do \
	  $(MLIR_OPT) "$$t/outline" --pass-pipeline="builtin.module(gpu.module(lower-affine,convert-scf-to-cf,convert-gpu-to-$$target,reconcile-unrealized-casts))" -o "$$t/$$target"; \
	  sed -n '/^  gpu.module @/,/^  }$$/ { /^  gpu.module @/d; /^  }$$/d; p; }' "$$t/$$target" | \
	    $(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/$$target.ll"; \
	done; \
	n=$$(grep -c 'gpu.func .*kernel' "$$t/outline");test "$$n" -eq $$(grep -c 'scf.parallel (' "$$t/source"); \
	$(LLC) -O3 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_80 "$$t/nvvm.ll" -o "$$t/ptx.s"; \
	$(LLC) -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 "$$t/rocdl.ll" -o "$$t/amd.s"; \
	test "$$(grep -c '\.entry ' "$$t/ptx.s")" = "$$n";test "$$(grep -c '\.amdhsa_kernel ' "$$t/amd.s")" = "$$n"; \
	$(MLIR_OPT) "$$t/source" --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir -o "$$t/p.ll"; \
	cat tests/kn_arena.ll tests/test_kan_learning.ll > "$$t/ref.ll"; \
	for module in p ref;do $(OPT) $(OPT_FLAGS) "$$t/$$module.ll" |$(LLC) $(LLC_FLAGS) -o "$$t/$$module.o";done; \
	sed -n '/^  func.func private @adam_range(/,/^  }$$/p' src/mlir/nash_adapt.mlir |sed 's/func.func private/func.func/'| \
	  $(MLIR_OPT) $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$$t/oracle.o"; \
	$(LINKER) "$$t/oracle.o" "$$t/p.o" "$$t/ref.o" $(LINK_FLAGS) -o "$$t/test";"$$t/test"; \
	echo "PASS learning KAN, $$(grep -c 'gpu.func .*kernel' "$$t/outline") outlined kernels, PTX sm_80 and AMD gfx1100, host numerical comparison"

# Linux LP64 and Darwin inode64.
ifeq ($(UNAME_M),aarch64)
KN_STAT_ABI = -e "s/%statbuf,i64 24/%statbuf,i64 16/"
endif
ifeq ($(UNAME_S),Darwin)
KN_STAT_ABI = -e 's/@__errno_location(/@__error(/g;s/%diff,-1/%diff,4294967295/;s/%statbuf,i64 24/%statbuf,i64 4/'
ifeq ($(UNAME_M),x86_64)
KN_STAT_ABI += -e 's/@stat(/@"stat$$INODE64"(/g;s/@fstat(/@"fstat$$INODE64"(/g;s/@lstat(/@"lstat$$INODE64"(/g'
endif
endif
.PHONY: test-model-files
test-model-files: $(BUILD_DIR)/joint_fit tests/test_kn_files.ll
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/files.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	{ sed '/^define i32 @main()/,$$d' "$<.ll";sed $(KN_STAT_ABI) -e "" tests/test_kn_files.ll; } | \
	  $(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$$t/f.o";$(LINKER) "$$t/f.o" $(LINK_FLAGS) -o "$$t/test"; \
	export WAVE_REF="$$t/ref" WAVE_DEC="$$t/dec"; \
	for f in ref dec rows;do printf '%s\n' "$$f" >"$$t/$$f";done;for f in ref dec rows;do ln "$$t/$$f" "$$t/$$f.h";ln -s "$$f" "$$t/$$f.s"; \
	for suffix in '' .h .s;do rc=0;JOINT_FILE="$$t/$$f$$suffix" "$$t/test" <"$$t/rows" || rc=$$?;test "$$rc" = 24;printf '%s\n' "$$f"|cmp - "$$t/$$f";done;done; \
	export JOINT_FILE="$$t/output";echo old >"$$JOINT_FILE";ln "$$JOINT_FILE" "$$t/prior";"$$t/test" <"$$t/rows";test "$$(wc -c <"$$JOINT_FILE")" = 667; \
	echo old|cmp - "$$t/prior";for name in "$$t" /dev/null;do rc=0;JOINT_FILE="$$name" "$$t/test" <"$$t/rows" || rc=$$?;test "$$rc" = 25;done; \
	{ sed '/^define i32 @main()/,$$d;s/call i32 @rename(/call i32 @mock_rename(/' "$<.ll";sed $(KN_STAT_ABI) -e "" tests/test_kn_files.ll; } | \
	  $(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$$t/r.o";$(LINKER) "$$t/r.o" $(LINK_FLAGS) -o "$$t/r"; \
	echo keep >"$$JOINT_FILE";rc=0;LC_ALL=C "$$t/r" <"$$t/rows" 2>"$$t/log" || rc=$$?;test "$$rc" = 25;echo keep|cmp - "$$JOINT_FILE"; \
	grep -q 'model rename' "$$t/log"; \
	{ sed '/^define i32 @main()/,$$d;s/call i32 @fflush(/call i32 @mock_flush(/' "$<.ll";sed $(KN_STAT_ABI) -e "" tests/test_kn_files.ll; } | \
	  $(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$$t/f.o";$(LINKER) "$$t/f.o" $(LINK_FLAGS) -o "$$t/interrupted"; \
	rc=0;LC_ALL=C "$$t/interrupted" <"$$t/rows" 2>"$$t/log" || rc=$$?;test "$$rc" = 25;echo keep|cmp - "$$JOINT_FILE"; \
	grep -qi '^model flush.*interrupt' "$$t/log"; \
	test -z "$$(find "$$t" -name 'output.tmp.*')"; \
	echo 'PASS model export, 9 aliases and distinct output'

$(BUILD_DIR)/joint_route: $(BUILD_DIR)/joint_render tests/joint_route.ll
	@set -euo pipefail;{ sed '/^define i32 @main(/,$$d' "$<.ll";cat tests/joint_route.ll; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

ROUTE_DIR ?= $(BUILD_DIR)/kn42
.PHONY: route-kn
route-kn: $(BUILD_DIR)/joint_route
	@set -euo pipefail;export LC_ALL=C;out="$(ROUTE_DIR)";test ! -e "$$out";mkdir -p "$$(dirname "$$out")"; \
	t=$$(mktemp -d "$$out.XXXXXX");trap 'rm -rf "$$t"' EXIT;mkdir "$$t/models"; \
	for v in quality ac;do $(MAKE) -s --no-print-directory compare-render RENDERED="$(KN_TRIALS)/$$v" >"$$t/$$v.tsv";done; \
	printf 'clip\ttarget\tfull\tac\tbase\twords\tbytes\n' >"$$t/counts.tsv"; \
	for r in 100 250 3000 10000;do for c in $(CLIPS);do \
	  f="$$c"_$$r;n=300;test "$$c" != sample-10s || n=303;g="$(WAVE_DIR)";d="$(KN_TRIALS)"; \
	  ref="$(MEDIA)/$$c.pcm";case "$$c" in Big_Buck*) ref=/dev/null;;esac; \
	  cmp "$$d/quality/$$f.pcm" "$$d/ac/$$f.pcm"; \
	  for v in base quality ac;do \
	    root="$$d/$$v";test "$$v" != base || root="$$g"; \
	    pair=$$(awk -v c="$$c" -v r="$$r" '$$1==c&&$$2==r{print $$5,$$6}' "$$root/results.tsv"); \
	    awk -v n="$$n" -v pair="$$pair" 'function val(x){sub(/,$$/,"",x);if(x!~/^[0-9]+([.][0-9]+)?$$/||x+0>100)exit 1;return x} \
	      BEGIN{split(pair,p)} /"pooled_metrics":/{exit} \
	      /"frameNum":/{if($$2!~/^[0-9]+,$$/||$$2+0!=i++)exit 1} \
	      /"vmaf":/{if(i!=++a)exit 1;v=val($$2);vs+=v} /"neg":/{if(i!=++b||i!=a)exit 1;g=val($$2);gs+=g;print v,g} \
	      END{dv=vs/n-p[1];dg=gs/n-p[2];if(a!=n||b!=n||i!=n||dv>1e-6||dv< -1e-6||dg>1e-6||dg< -1e-6)exit 1}' "$$root/$$f.json" >"$$t/$$v.scores"; \
	  done; \
	  paste -d' ' "$$t/base.scores" "$$t/quality.scores" "$$t/ac.scores" >"$$t/$$f.inputs"; \
	  k="$(JOINT_DIR)/$$f.kan";m="$$t/models/$$f.kan"; \
	  "$<" "$$k" "$$ref" "$$g/$$f.pcm" "$$d/ac/$$f.pcm" "$$m" <"$$t/$$f.inputs"; \
	  bytes=$$(wc -c <"$$m");test "$$bytes" = "$$(wc -c <"$$k")"; \
	  tail -c "$$n" "$$m"|od -An -v -tu1|awk -v c="$$c" -v r="$$r" -v b="$$bytes" -v n="$$n" \
	    '{for(i=1;i<=NF;i++){if($$i>54)exit 1;use[int($$i/27)]++;if(!seen[$$i]++)u++}}END{if(use[0]+use[1]+use[2]!=n)exit 1;printf "%s\t%d\t%d\t%d\t%d\t%d\t%d\n",c,r,use[0],use[1],use[2],u,b}' >>"$$t/counts.tsv"; \
	done;done;rm "$$t"/*.scores;mv "$$t" "$$out";cat "$$out/counts.tsv"

.PHONY: test-route
test-route: $(BUILD_DIR)/joint_route test-render-bounds
	@set -euo pipefail;unset JOINT_KEEP_AC;t=$$(mktemp -d "$(BUILD_DIR)/route.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	printf 'KN41\001\0\0\0\004\0\0\0\001\0\0\0' >"$$t/in";head -c 648 /dev/zero >>"$$t/in"; \
	printf '\001\0\001\0\001\0\001\0\0\032\015\005' >>"$$t/in";head -c 8 /dev/zero >"$$t/ref"; \
	printf '\0\0\0\0\0\0\377\177' >"$$t/trial";printf '1 1 3 3 2 2\n1 1 2 2 2 2\n1 1 4 0 0 3\n1 1 4 4 2 2\n' >"$$t/s"; \
	encode() { "$<" "$$t/in" "$$t/ref" "$$t/ref" "$$t/trial" "$$t/out"; }; \
	encode <"$$t/s";printf '\0\065\066\066' |cmp - <(tail -c4 "$$t/out"); \
	head -c12 /dev/zero >"$$t/g";decode() { "$(BUILD_DIR)/joint_render" "$$t/out" "$$t/ref" "$$t/pcm" <"$$t/g" >"$$t/rgb"; }; \
	decode;cmp "$$t/pcm" "$$t/ref";cmp "$$t/g" "$$t/rgb";if JOINT_KEEP_AC=1 decode;then exit 1;fi; \
	printf '\067'|dd of="$$t/out" bs=1 seek=675 conv=notrunc 2>/dev/null;if decode;then exit 1;fi; \
	for x in nan inf -1 101;do if sed "1s/^1/$$x/" "$$t/s"|encode;then exit 1;fi;done; \
	if { cat "$$t/s";echo 0; }|encode;then exit 1;fi;head -c6 /dev/zero >"$$t/trial";if encode <"$$t/s";then exit 1;fi; \
	printf '\001\0\0\0\0\0\0\0' >"$$t/base";printf '\0\0\001\0\0\0\001\0' >"$$t/trial"; \
	"$<" "$$t/in" "$$t/ref" "$$t/base" "$$t/trial" "$$t/out" <"$$t/s";printf '\0\066\066\005'|cmp - <(tail -c4 "$$t/out"); \
	ln "$$t/in" "$$t/link";rc=0;"$<" "$$t/in" "$$t/ref" "$$t/base" "$$t/trial" "$$t/link" <"$$t/s" || rc=$$?;test "$$rc" = 24; \
	echo 'PASS joint route, AC tie, weak margin, PCM veto, clip budget, alias, flags, bounds, malformed metrics, PCM EOF'

# Single target experimental joint neural field.
$(BUILD_DIR)/field100.o: tests/field100.mlir $(BUILD_DIR)/native.flags
	@set -eo pipefail;$(MLIR_OPT) $< --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@"

FIELD100_DEPS = $(MLIR_OBJS) $(filter-out $(BUILD_DIR)/llvm_main.o $(BUILD_DIR)/llvm_net.o $(BUILD_DIR)/llvm_inspect.o,$(LLVM_OBJS))
$(BUILD_DIR)/field100_stream: $(FIELD100_DEPS)
$(BUILD_DIR)/field100_%: tests/field100_%.ll tests/field100_io.ll $(BUILD_DIR)/field100.o src/llvm/codec.ll
	@set -eo pipefail;{ sed -n '/^%AaaCtx = type {/,/^}/p' src/llvm/codec.ll;cat tests/field100_io.ll tests/field100_$*.ll; } |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(BUILD_DIR)/field100.o $(if $(filter stream,$*),$(FIELD100_DEPS)) $(LINK_FLAGS) -o "$@"

# A single 100 kbps experiment. All passes use the full native media.
K100_DIR ?= $(BUILD_DIR)/k100
K100_TRIAL ?= final
K100_CLIPS ?= $(CLIPS)
.PHONY: k100 k100-fit k100-round
k100:
	@set -eu;test ! -e "$(K100_DIR)"; \
	$(MAKE) -s native-evaluate RATES=100 GALLERY="$(K100_DIR)/baseline" CLIPS="$(K100_CLIPS)"; \
	$(MAKE) -s k100-fit; \
	for trial in k100 gain limited final;do $(MAKE) -s k100-round K100_TRIAL="$$trial";done

define k100_spec
w=1920x1080;n=300;ch=2;f="$$c"_100; \
case "$$c" in video) :;; sample-10s) n=303;; sample-10s-2160p) w=3840x2160;ch=1;; Big_Buck_Bunny_1080_10s_5MB|shapes|gradients) ch=0;; akiyo|coastguard|foreman|mobile) w=352x288;ch=0;; *) exit 1;;esac; \
pcm="$$media/$$c.pcm";if test "$$ch" = 0;then pcm=/dev/null;fi
endef

k100-fit: $(BUILD_DIR)/aaa $(BUILD_DIR)/field100_fit
	@set -euo pipefail; export LC_ALL=C;bin="$(abspath $(BUILD_DIR))";media="$(abspath $(MEDIA))";q="$(abspath $(K100_DIR))";b="$$q/baseline"; \
	mkdir "$$q/fit";cd "$$q/fit";mkdir build;cp "$$b/build/aaa10_weights.bin" build/; \
	pid=;trap 'if test -n "$$pid";then kill "$$pid" 2>/dev/null || :;fi' EXIT; \
	for c in $(K100_CLIPS);do $(k100_spec);mkfifo "$$f.pipe"; \
	  "$$bin/aaa" decode "$$b/$$f.aaa" "$$f.pipe" 3 "$$f.pcm" 3>"$$f.pipe" >"$$f.log" & pid=$$!; \
	  "$$bin/field100_fit" "$$media/$$c.gbr" $$(echo "$$w"|tr x ' ') "$$n" <"$$f.pipe" >"$$f.fit";wait "$$pid";pid=;rm "$$f.pipe"; \
	  cmp "$$b/$$f.pcm" "$$f.pcm";test "$$(wc -c <"$$f.fit")" -eq 150060;done

define k100_choices
for m in $$passes;do \
  awk -v n="$$n" '/"pooled_metrics":/{exit} /"frameNum":/{if($$2+0!=i++)exit 1} \
   /"vmaf":/{v=$$2;sub(/,$$/,"",v);a++} /"neg":/{g=$$2;sub(/,$$/,"",g);if(++j!=a||i!=j)exit 1;print v,g} \
   END{if(i!=n||j!=i)exit 1}' "$$q/$$m/$$f.json" >"$$f.$$m"; \
  if test "$$trial" = color;then \
    awk -v n="$$n" '{if($$1!="n:" NR||$$2!~/^mse_avg:[0-9]+[.][0-9]+$$/)exit 1;sub(/^mse_avg:/,"",$$2);print $$2}END{if(NR!=n)exit 1}' "$$q/$$m/$$f.psnr" >"$$f.mse"; \
    paste -d" " "$$f.$$m" "$$f.mse" >"$$f.triple";mv "$$f.triple" "$$f.$$m"; \
  fi; \
done;set --;for m in $$passes;do set -- "$$@" "$$f.$$m";done;paste -d" " "$$@" >"$$f.scores"
endef

k100-round: $(BUILD_DIR)/field100_stream $(BUILD_DIR)/pcm_score $(BUILD_DIR)/tensor_count
	@set -euo pipefail;export LC_ALL=C;bin="$(abspath $(BUILD_DIR))";media="$(abspath $(MEDIA))";q="$(abspath $(K100_DIR))";b="$$q/baseline"; \
	trial="$(K100_TRIAL)";case "$$trial" in k100|gain|limited|final|tone1|tone2|tone3|tone4|tone5|tone6|tone7|color) :;; *) exit 1;;esac; \
	mkdir -p "$$q/$$trial";cd "$$q/$$trial";model="$$b/build/aaa10_weights.bin"; \
	for c in $(K100_CLIPS);do $(k100_spec);test ! -e "$$f.pcm";set --; \
	  case "$$trial" in tone1|tone2|tone3|tone4|tone5|tone6|tone7|color) \
	    arg="$${trial#tone}";if test "$$trial" = color;then passes="final tone1 tone2 tone3 tone4 tone5 tone6 tone7";$(k100_choices);arg="$$f.scores";fi; \
	    "$$bin/field100_stream" "$$model" "$$q/final/$$f.k100" "$$q/colorfit/$$f.grad" "$$arg" >"$$f.k100";; \
	  *) case "$$trial" in gain)set -- --contrast;;limited)set -- --limited;;final)passes="baseline k100 gain limited";$(k100_choices);set -- "$$f.scores";;esac; \
	  "$$bin/field100_stream" "$$model" "$$b/$$f.aaa" "$$q/fit/$$f.fit" "$$pcm" "$$b/$$f.pcm" "$$@" >"$$f.k100";;esac; \
	  "$$bin/field100_stream" "$$model" "$$f.k100" |cmp - "$$b/$$f.aaa"; \
	  bytes=$$(wc -c <"$$f.k100");test "$$((bytes*3))" -le "$$((1250*n))"; \
	  echo "Scoring $$trial $$f";time0=$$SECONDS; \
	  fmt="-f rawvideo -pix_fmt gbrp -s $$w -r 30"; \
	  "$$bin/field100_stream" "$$model" "$$f.k100" "$$f.pcm" | "$$bin/tensor_count" $$(echo "$$w"|tr x " ") "$$n" "$$ch" "$$f.pcm" | ffmpeg -filter_complex_threads 1 -nostats $$fmt -i pipe:0 $$fmt -i "$$media/$$c.gbr" -filter_complex "[0:v]split=3[a][b][g];[1:v]split=3[c][d][h];[a]format=yuv444p[av];[c]format=yuv444p[cv];[av][cv]libvmaf=n_threads=4:model=version=vmaf_v0.6.1\\\\:name=vmaf|version=vmaf_v0.6.1neg\\\\:name=neg:log_fmt=json:log_path=$$f.json;[b][d]psnr=stats_file=$$f.psnr;[g][h]ssim=stats_file=$$f.ssim" -f null - >"$$f.log" 2>&1; \
	  test "$$(wc -l <"$$f.psnr")" -eq "$$n";test "$$(wc -l <"$$f.ssim")" -eq "$$n"; \
	  audio=NA; \
	  if ((ch)); then audio=$$("$$bin/pcm_score" "$$media/$$c.pcm" "$$f.pcm" "$$(wc -c <"$$media/$$c.pcm")" "$$ch"|cut -f1);fi; \
	  awk -v c="$$c" -v n=$$n -v a="$$audio" -v k="$$(wc -c <"$$f.k100")" 'BEGIN{OFS="\t"}/PSNR r:/{split($$0,v,"average:");split(v[2],z," ");p=z[1]}/SSIM R:/{split($$0,u,"All:");split(u[2],s," ")}/"frameNum":/{if($$2+0!=i++)exit 1}/"pooled_metrics":/{pool=1}pool&&/"vmaf":/{key="v"}pool&&/"neg":/{key="n"}pool&&key!=""&&/"mean":/{sub(/,$$/,"",$$2);score[key]=$$2;key=""}END{if(i!=n||!p||s[1]==""||score["v"]==""||score["n"]=="")exit 1;print c,100,sprintf("%.6f",k*0.24/n),n,score["v"],score["n"],p,s[1],a,k+0}' "$$f.log" "$$f.json"|tee -a results.tsv; \
	  echo "$$c $$((SECONDS-time0))" >>seconds.txt; \
	done

.PHONY: test-k100
test-k100: $(BUILD_DIR)/field100_stream
	@set -euo pipefail;export LC_ALL=C;d="$(abspath $(K100_DIR))";s="$$d/final";b="$$d/baseline";model="$$b/build/aaa10_weights.bin"; \
	t=$$(mktemp -d "$(BUILD_DIR)/validation100.XXXXXX");trap 'rm -rf "$$t"' EXIT;bin="$(abspath $<)"; \
	reject() { local status=0; "$$bin" "$$@" >"$$t/leak" || status=$$?;test "$$status" = 31;test ! -s "$$t/leak"; }; \
	head -c16384 /dev/zero >"$$t/other"; \
	for c in $(K100_CLIPS);do $(k100_spec);k="$$s/$$f.k100";bytes=$$(wc -c <"$$k");test "$$((bytes*3))" -le "$$((1250*n))"; \
	  "$$bin" "$$model" "$$k" |cmp - "$$b/$$f.aaa"; \
	  reject "$$t/other" "$$k";head -c "$$((bytes-1))" "$$k" >"$$t/cut";reject "$$model" "$$t/cut"; \
	  cp "$$k" "$$t/bad";printf X|dd of="$$t/bad" bs=1 seek=0 conv=notrunc 2>/dev/null;reject "$$model" "$$t/bad"; \
	  cat "$$k" >"$$t/bad";printf Z >>"$$t/bad";reject "$$model" "$$t/bad"; \
	  od -An -v -j 9732 -N "$$n" -tu1 "$$k"|awk '{for(i=1;i<=NF;i++)print $$i}' >"$$t/codes"; \
	  awk '/"pooled_metrics":/{exit} /"frameNum":/{if($$2+0!=i++)exit 1} /"vmaf":/{v=$$2;sub(/,$$/,"",v)} /"neg":/{g=$$2;sub(/,$$/,"",g);print v,g}' "$$s/$$f.json" >"$$t/got"; \
	  paste "$$s/$$f.scores" "$$t/codes" "$$t/got" |awk -v c="$$c" -v n="$$n" 'NF!=11 || $$9>99{exit 1} \
	    {k=int($$9/33);cnt[k]++;idx=k==3?1:3+2*k;j=idx+1;if($$idx!=$$10 || $$j!=$$11 || $$10<$$1 || $$11<$$2)exit 1} \
	    END{if(NR!=n)exit 1;printf "%s %d observations verified, routes %d %d %d %d\n",c,n,cnt[0],cnt[1],cnt[2],cnt[3]}'; \
	  ref="$(abspath $(MEDIA))/$$c.pcm";if test "$$ch" = 0;then ref=/dev/null;fi; \
	  "$$bin" "$$model" "$$b/$$f.aaa" "$$d/fit/$$f.fit" "$$ref" "$$b/$$f.pcm" "$$s/$$f.scores" |cmp - "$$k"; \
	  cat "$$b/$$f.aaa" >"$$t/large"; head -c 4096 /dev/zero >>"$$t/large"; \
	  reject "$$model" "$$t/large" "$$d/fit/$$f.fit" "$$ref" "$$b/$$f.pcm"; \
	  sed '1s/^[^ ]*/nan/' "$$s/$$f.scores" >"$$t/nan";reject "$$model" "$$b/$$f.aaa" "$$d/fit/$$f.fit" "$$ref" "$$b/$$f.pcm" "$$t/nan"; \
	  echo 'preserve' >"$$t/existing";reject "$$model" "$$k" "$$t/existing";echo 'preserve'|cmp - "$$t/existing"; \
	done;echo 'PASS joint packets, exact rates, repeat encoding, reference scores and invalid input rejection'

.PHONY: k100-color-fit
k100-color-fit: $(BUILD_DIR)/field100_stream $(BUILD_DIR)/field100_color
	@set -euo pipefail;export LC_ALL=C;d="$(abspath $(K100_DIR))";s="$$d/final";model="$$d/baseline/build/aaa10_weights.bin"; \
	media="$(abspath $(MEDIA))";bin="$(abspath $(BUILD_DIR))";mkdir -p "$$d/colorfit";cd "$$d/colorfit"; \
	for c in $(K100_CLIPS);do $(k100_spec);echo "Training from $$f"; \
	  "$$bin/field100_stream" "$$model" "$$s/$$f.k100" "$$f.pcm" | \
	    "$$bin/field100_color" "$$media/$$c.gbr" $$(echo "$$w"|tr x ' ') "$$n" >"$$f.grad"; \
	  cmp "$$s/$$f.pcm" "$$f.pcm";test "$$(wc -c <"$$f.grad")" -eq 4737024;done

.PHONY: k100-color test-k100-color
k100-color:
	@set -eu;$(MAKE) -s k100;$(MAKE) -s k100-color-fit; \
	for t in tone1 tone2 tone3 tone4 tone5 tone6 tone7 color;do $(MAKE) -s k100-round K100_TRIAL="$$t";done

test-k100-color: test-k100
	@set -euo pipefail;export LC_ALL=C;d="$(abspath $(K100_DIR))";s="$$d/color";b="$$d/baseline";model="$$b/build/aaa10_weights.bin"; \
	t=$$(mktemp -d "$(BUILD_DIR)/color100.XXXXXX");trap 'rm -rf "$$t"' EXIT;bin="$(abspath $(BUILD_DIR))/field100_stream"; \
	reject() { local status=0; "$$bin" "$$@" >"$$t/leak" || status=$$?;test "$$status" = 31;test ! -s "$$t/leak"; }; \
	for c in $(K100_CLIPS);do $(k100_spec);k="$$s/$$f.k100";orig="$$d/final/$$f.k100";stats="$$d/colorfit/$$f.grad"; \
	  bytes=$$(wc -c <"$$k");test "$$((bytes*3))" -le "$$((1250*n))";test "$$((bytes-382))" -eq "$$(wc -c <"$$orig")"; \
	  "$$bin" "$$model" "$$k" |cmp - "$$b/$$f.aaa";cmp "$$s/$$f.pcm" "$$d/final/$$f.pcm"; \
	  "$$bin" "$$model" "$$orig" "$$stats" "$$s/$$f.scores" |cmp - "$$k"; \
	  for a in 1 2 3 4 5 6 7;do v="$$d/tone$$a/$$f";cmp "$$s/$$f.pcm" "$$v.pcm"; \
	    "$$bin" "$$model" "$$orig" "$$stats" "$$a" |cmp - "$$v.k100";done; \
	  od -An -v -j 9732 -N "$$n" -tu1 "$$orig"|awk '{for(i=1;i<=NF;i++)print $$i}' >"$$t/prev"; \
	  od -An -v -j 9732 -N "$$n" -tu1 "$$k"|awk '{for(i=1;i<=NF;i++)print $$i}' >"$$t/new"; \
	  od -An -v -j "$$((bytes-80))" -N 76 -tu1 "$$k"|awk -v n="$$n" '{for(i=1;i<=NF;i++)for(j=0;j<4;j++)if(k++<n)print int($$i/4^j)%4}' >"$$t/low"; \
	  awk '/"pooled_metrics":/{exit} /"frameNum":/{if($$2+0!=i++)exit 1} /"vmaf":/{v=$$2;sub(/,$$/,"",v)} /"neg":/{g=$$2;sub(/,$$/,"",g);print v,g}' "$$s/$$f.json" >"$$t/got"; \
	  awk '{sub(/^mse_avg:/,"",$$2);print $$2}' "$$s/$$f.psnr" >"$$t/err"; \
	  paste "$$s/$$f.scores" "$$t/prev" "$$t/new" "$$t/low" "$$t/got" "$$t/err" |awk -v c="$$c" -v n="$$n" \
	    'NF!=30 || $$25!=$$26%100 {exit 1} {mode=int($$26/100)*4+$$27; idx=mode*3+1; j=idx+1; l=idx+2; cnt[mode]++; \
	     if(mode>7||$$idx!=$$28||$$j!=$$29||$$l!=$$30||$$28<$$1||$$29<$$2||$$30>$$3)exit 1; \
	     for(i=4;i<25;i+=3)if($$i>=$$1&&$$(i+1)>=$$2&&$$(i+2)<=$$3&&$$i+$$(i+1)>$$28+$$29+1e-8)exit 1} \
	     END{if(NR!=n)exit 1;printf "%s %d triples verified, choices",c,n;for(i=0;i<8;i++)printf " %d",cnt[i];print ""}'; \
	  od -An -v -j "$$((bytes-386))" -N 306 -td2 "$$k" |awk '{for(i=1;i<=NF;i++){q[t]=$$i;k=int(t/51)*3+t%3; \
	    if(t%51>=6 && q[t]+q[t-6]!=2*q[t-3])d[k]++;t++}}END{if(t!=153)exit 1;for(i=0;i<9;i++)if(!d[i])exit 1}'; \
	  head -c "$$((bytes-1))" "$$k" >"$$t/cut";reject "$$model" "$$t/cut";reject "$$model" "$$k" "$$stats" 1; \
	  sed '1s/^[^ ]* [^ ]* [^ ]*/1 1 nan/' "$$s/$$f.scores" >"$$t/mse";reject "$$model" "$$orig" "$$stats" "$$t/mse"; \
	  head -c 4737024 /dev/zero >"$$t/zero"; reject "$$model" "$$orig" "$$t/zero" 1; \
	  head -c 4737023 "$$stats" >"$$t/cut";reject "$$model" "$$orig" "$$t/cut" 2; \
	done;echo 'PASS color gradients, repeat streams, byte budgets, PCM, joint codes, reference metrics and rejection'

.PHONY: test-k100-targets
test-k100-targets: check-lang | $(BUILD_DIR)
	@set -euo pipefail;tmp=$$(mktemp -d "$(BUILD_DIR)/k100targets.XXXXXX");trap 'rm -rf "$$tmp"' EXIT; \
	$(MLIR_OPT) tests/field100.mlir --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir >"$$tmp/field.ll"; \
	for tool in fit color stream;do \
	  { sed -n '/^%AaaCtx = type {/,/^}/p' src/llvm/codec.ll;cat tests/field100_io.ll tests/field100_$$tool.ll; } >"$$tmp/$$tool.ll"; \
	done; \
	for triple in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu riscv64-unknown-linux-gnu;do \
	  for source in "$$tmp"/*.ll;do \
	    $(OPT) -mtriple=$$triple -passes="default<O3>" "$$source" | \
	      $(LLC) -O3 -mtriple=$$triple -relocation-model=pic -filetype=obj -o "$$tmp/test.o"; \
	    test -s "$$tmp/test.o"; \
	  done;echo "PASS K100 native objects for $$triple"; \
	done

# J100. Train continuous coordinate responses directly on native inputs.
$(BUILD_DIR)/j100.o: tests/j100.mlir tests/field100.mlir src/mlir/neural_av_ae.mlir $(BUILD_DIR)/native.flags
	@set -eo pipefail;{ echo 'module {'; \
	sed -n '/^  func.func private @basis(/,/^  }/p' tests/field100.mlir; \
	sed -n '/^  func.func private @cross_basis(/,/^  }/p' src/mlir/neural_av_ae.mlir; \
	sed '1,/^module {/d' tests/j100.mlir; } |$(MLIR_OPT) --inline $(MLIR_PASSES) --convert-ub-to-llvm |$(MLIR_TRANSLATE) --mlir-to-llvmir |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@"
$(BUILD_DIR)/j100_%: tests/j100_%.ll tests/j100_common.ll src/llvm/bitstream.ll tests/field100_io.ll $(BUILD_DIR)/j100.o
	@set -eo pipefail;{ cat tests/field100_io.ll tests/j100_common.ll;sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat $<; } |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(BUILD_DIR)/j100.o $(LINK_FLAGS) -o "$@"

J100_DIR ?= $(BUILD_DIR)/j100
.PHONY: j100-moments
j100-moments: $(BUILD_DIR)/j100_scan
	@set -euo pipefail;media="$(abspath $(MEDIA))";dir="$(abspath $(J100_DIR))";mkdir -p "$$dir"; \
	for c in $(K100_CLIPS);do $(k100_spec);test ! -e "$$dir/$$f.adj";echo "Accumulating $$c"; \
	"$<" "$$media/$$c.gbr" $$(echo "$$w" |tr x ' ') "$$n" >"$$dir/$$f.adj";test "$$(wc -c <"$$dir/$$f.adj")" -eq "$$((n*1817552))";done

J100_PATH ?= stn
.PHONY: j100-motion
j100-motion: $(BUILD_DIR)/j100_motion
	@set -euo pipefail;media="$(abspath $(MEDIA))";dir="$(abspath $(J100_DIR))";for c in $(K100_CLIPS);do $(k100_spec); \
	  test ! -e "$$dir/$$f.stn";test ! -e "$$dir/$$f.identity";"$<" "$$dir/$$f.adj" "$$n" >"$$dir/$$f.stn";head -c $$((n*6)) /dev/zero >"$$dir/$$f.identity";done

.PHONY: j100-align
j100-align: $(BUILD_DIR)/j100_scan
	@set -euo pipefail;media="$(abspath $(MEDIA))";dir="$(abspath $(J100_DIR))"; \
	for c in $(K100_CLIPS);do $(k100_spec);test ! -e "$$dir/$$f.aligned";echo "Learning coordinates for $$c"; \
	  "$<" "$$media/$$c.gbr" $$(echo "$$w"|tr x ' ') "$$n" "$$dir/$$f.stn" >"$$dir/$$f.aligned"; \
	  test "$$(wc -c <"$$dir/$$f.aligned")" -eq "$$((n*1817552))";done

J100_PROFILE ?= 0
J100_DETAIL ?= 118
J100_FOCUS ?= 395
J100_GAIN ?= 40
J100_SLOPE ?= 6
J100_CONTRAST ?= 118
J100_RUN = $(J100_DIR)/$(if $(filter 1,$(J100_PROFILE)),m100_,$(if $(filter 2 3 4,$(J100_PROFILE)),profile$(J100_PROFILE)_,))$(J100_PATH)_$(J100_DETAIL)_$(J100_FOCUS)_$(J100_GAIN)_$(J100_SLOPE)_$(J100_CONTRAST)
.PHONY: j100-fit
j100-fit: $(BUILD_DIR)/j100_fit check-checkpoint
	@set -euo pipefail;media="$(abspath $(MEDIA))";dir="$(abspath $(J100_DIR))"; \
	case "$(J100_PROFILE)" in 0|1|2|3|4) :;; *) echo "Unknown J100_PROFILE" >&2;exit 1;;esac; \
	case "$(J100_PATH)" in stn) ext=aligned;;identity) ext=adj;;*) exit 1;;esac;run="$(abspath $(J100_RUN))";mkdir "$$run"; \
	for c in $(K100_CLIPS);do $(k100_spec);hz=44100;if test "$$c" = video;then hz=48000;elif test "$$ch" = 0;then hz=0;fi; \
	  echo "Fitting $$c";start=$$SECONDS; \
	  "$<" "$(GALLERY_WEIGHTS)" "$$dir/$$f.$$ext" "$$pcm" $$(echo "$$w"|tr x ' ') "$$n" "$$ch" "$$hz" "$(J100_DETAIL)" "$(J100_GAIN)" "$$dir/$$f.$(J100_PATH)" \
	    "$(J100_FOCUS)" "$(J100_SLOPE)" "$(J100_CONTRAST)" $(if $(filter 0,$(J100_PROFILE)),,$(J100_PROFILE)) >"$$run/$$f.j100"; \
	  bytes=$$(wc -c <"$$run/$$f.j100");test "$$((bytes*3))" -le "$$((1250*n))";echo "$$c $$((SECONDS-start)) $$bytes" >>"$$run/fit.txt";done

# Both readers must use identical native clocks, color conversion confined
# to libvmaf, and every decoded sample in the RGB and PCM comparisons.
define score_native_100
	  fps=30;if test "$$n" = 303 || test "$$w" = 352x288;then fps=30000/1001;fi;fmt="-f rawvideo -pix_fmt gbrp -s $$w -r $$fps"; \
	  decode_native | "$$bin/tensor_count" $$(echo "$$w"|tr x " ") "$$n" "$$ch" "$$f.pcm" | ffmpeg -filter_complex_threads 1 -nostats $$fmt -i pipe:0 $$fmt -i "$$media/$$c.gbr" -filter_complex "[0:v]split=3[a][b][g];[1:v]split=3[c][d][h];[a]format=yuv444p[av];[c]format=yuv444p[cv];[av][cv]libvmaf=n_threads=4:model=version=vmaf_v0.6.1\\\\:name=vmaf|version=vmaf_v0.6.1neg\\\\:name=neg:log_fmt=json:log_path=$$f.json;[b][d]psnr=stats_file=$$f.psnr;[g][h]ssim=stats_file=$$f.ssim" -f null - >"$$f.log" 2>&1; \
	  test "$$(wc -l <"$$f.psnr")" -eq "$$n";test "$$(wc -l <"$$f.ssim")" -eq "$$n"; \
	  audio=NA; \
	  if ((ch)); then audio=$$("$$bin/pcm_score" "$$media/$$c.pcm" "$$f.pcm" "$$(wc -c <"$$media/$$c.pcm")" "$$ch"|cut -f1);fi; \
	  awk -v fps="$$fps" -v c="$$c" -v n=$$n -v a="$$audio" -v k="$$bytes" 'BEGIN{OFS="\t"}/PSNR r:/{split($$0,v,"average:");split(v[2],z," ");p=z[1]}/SSIM R:/{split($$0,u,"All:");split(u[2],s," ")}/"frameNum":/{if($$2+0!=i++)exit 1}/"pooled_metrics":/{pool=1}pool&&/"vmaf":/{key="v"}pool&&/"neg":/{key="n"}pool&&key!=""&&/"mean":/{sub(/,$$/,"",$$2);score[key]=$$2;key=""}END{if(i!=n||!p||s[1]==""||score["v"]==""||score["n"]=="")exit 1;print c,100,sprintf("%.6f",k*0.24/n/(fps=="30000/1001"?1.001:1)),n,score["v"],score["n"],p,s[1],a,k+0}' "$$f.log" "$$f.json"|tee -a results.tsv; \
	  echo "$$c $$((SECONDS-time0))" >>seconds.txt;
endef
.PHONY: j100-score
j100-score: $(BUILD_DIR)/j100_read $(BUILD_DIR)/pcm_score $(BUILD_DIR)/field100_stream $(BUILD_DIR)/tensor_count
	@set -euo pipefail;export LC_ALL=C;media="$(abspath $(MEDIA))";bin="$(abspath $(BUILD_DIR))";model="$(abspath $(K100_DIR))/baseline/build/aaa10_weights.bin";cd "$(abspath $(J100_RUN))"; \
	for c in $(K100_CLIPS);do $(k100_spec);test ! -e "$$f.pcm"; \
	  if test -f "$$f.u100";then test ! -e "$$f.j100";test ! -e "$$f.k100";test ! -e "$$f.t100";stream="$$f.u100";decoder=("$$bin/u100_codec"); \
	  elif test -f "$$f.j100";then test ! -e "$$f.k100";stream="$$f.j100";decoder=("$$bin/j100_read"); \
	  else stream="$$f.k100";decoder=("$$bin/field100_stream" "$$model");fi; \
	  bytes=$$(wc -c <"$$stream");test "$$((bytes*3))" -le "$$((1250*n))"; \
	  echo "Scoring $$stream";time0=$$SECONDS; \
	  decode_native() { if test -e "$$f.u100";then "$$bin/u100_cold" unpack "$$stream" >"$$f.expanded"; "$${decoder[@]}" "$$f.expanded" "$$f.pcm"; \
	    elif test -e "$$f.t100";then "$${decoder[@]}" "$$stream" "$$f.pcm" | "$$bin/t100_codec" apply "$$f.t100" "$$stream"; \
	    else "$${decoder[@]}" "$$stream" "$$f.pcm";fi; }; \
	  $(score_native_100) \
	done

# Selection is a full reference encoder experiment. Deliver the original
# bytes of exactly one decoder input per clip with no side information.
J100_A ?= $(J100_DIR)/tracked
J100_B ?= $(J100_DIR)/fixed
J100_BEST ?= $(J100_DIR)/best
.PHONY: j100-select j100-corpus test-j100-choice
j100-select: $(BUILD_DIR)/j100_pick
	@set -euo pipefail;export LC_ALL=C;out="$(abspath $(J100_BEST))";media="$(abspath $(MEDIA))";mkdir "$$out"; \
	dirs=("$(abspath $(K100_DIR))/color" "$(abspath $(J100_A))" "$(abspath $(J100_B))"); \
	for c in $(K100_CLIPS);do $(k100_spec); \
	  for i in 0 1 2;do d="$${dirs[i]}";ext=j100;if ((i==0));then ext=k100;fi; \
	    bytes=$$(wc -c <"$$d/$$f.$$ext");test "$$((bytes*3))" -le "$$((1250*n))"; \
	    awk -v c="$$c" -v n="$$n" -v ch="$$ch" -v size="$$bytes" '$$1==c{if(NF!=10||$$2!=100||$$4!=n||$$10!=size||(($$9=="NA")!=(ch==0)))exit 1; print $$5,$$6,$$7,$$8,(ch?$$9:0);seen++}END{if(seen!=1)exit 1}' "$$d/results.tsv" >>"$$out/$$f.pairs"; \
	  done; \
	  pick=$$("$<" "$$out/$$f.pairs");d="$${dirs[pick]}";ext=j100;if ((pick==0));then ext=k100;fi; \
	  cp "$$d/$$f.$$ext" "$$out/$$f.$$ext";echo "$$c $$pick" |tee -a "$$out/choices.txt"; \
	done
	@$(MAKE) -s j100-score J100_RUN="$(J100_BEST)"
	@set -euo pipefail;out="$(abspath $(J100_BEST))"; \
	dirs=("$(abspath $(K100_DIR))/color" "$(abspath $(J100_A))" "$(abspath $(J100_B))"); \
	while read -r c pick;do f="$${c}_100";d="$${dirs[pick]}";cmp "$$out/$$f.pcm" "$$d/$$f.pcm"; \
	  cmp <(awk '/"vmaf":|"neg":/{print $$2}' "$$d/$$f.json") <(awk '/"vmaf":|"neg":/{print $$2}' "$$out/$$f.json"); \
	  cmp "$$d/$$f.psnr" "$$out/$$f.psnr";cmp "$$d/$$f.ssim" "$$out/$$f.ssim"; \
	done <"$$out/choices.txt";echo "PASS selected per frame metrics and native PCM"
	@$(MAKE) -s joint-ledger

test-j100-choice: $(BUILD_DIR)/j100_pick
	@set -euo pipefail;t=$$(mktemp -d "$(BUILD_DIR)/jpick.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	base="14 7 12 .4 28";candidate="16 8 15 .5 31"; \
	choose() { printf "%s\n" "$$base" "$$1" "$$2" >"$$t/table"; "$<" "$$t/table"; }; \
	test "$$(choose "$$base" "$$base")" = 0;test "$$(choose "$$candidate" "$$base")" = 1;test "$$(choose "$$candidate" "17 9 16 .45 28")" = 2; \
	for bad in "13 22 17 .6 29" "20 6 17 .6 29" "22 11 11 .6 29" "22 11 16 .39 29" "22 12 16 .6 27";do test "$$(choose "$$bad" "$$bad")" = 0;done; \
	for bad in "nan 8 12 .5 20" "15 inf 14 .4 28" "101 8 13 .5 33" "32 8 16" "32 10 19 .6 32 34";do if choose "$$base" "$$bad";then exit 1;fi;done; \
	echo "PASS J100 choice, ties, five regression vetoes and malformed metrics"

j100-corpus:
	@set -e;test -f "$(K100_DIR)/color/results.tsv";cmp "$(K100_DIR)/baseline/build/aaa10_weights.bin" "$(GALLERY_WEIGHTS)"; \
	for t in j100-moments j100-motion j100-align;do $(MAKE) -s "$$t";done; \
	$(MAKE) -s -j1 j100-fit j100-score J100_RUN="$(J100_A)" J100_PATH=stn J100_DETAIL=118 J100_FOCUS=395 J100_GAIN=40 J100_SLOPE=6 J100_CONTRAST=118; \
	$(MAKE) -s -j1 j100-fit j100-score J100_RUN="$(J100_B)" J100_PATH=identity J100_DETAIL=117 J100_FOCUS=5000 J100_GAIN=123 J100_SLOPE=3 J100_CONTRAST=187; \
	$(MAKE) -s j100-select

.PHONY: test-j100 test-j100-targets
test-j100: $(BUILD_DIR)/j100_read $(BUILD_DIR)/j100_scan test-j100-choice check-lang
	@set -euo pipefail;tmp=$$(mktemp -d "$(BUILD_DIR)/j100.XXXXXX");trap 'rm -rf "$$tmp"' EXIT; \
	file="$(J100_A)/sample-10s_100.j100";bin="$<";test -s "$$file"; \
	reject() { if "$$bin" "$$tmp/bad" "$$tmp/pcm" >"$$tmp/gbr";then exit 1;fi;test ! -e "$$tmp/pcm";test ! -s "$$tmp/gbr"; }; \
	: >"$$tmp/bad";reject;for n in 47 3908 122522 124343;do head -c "$$n" "$$file" >"$$tmp/bad";reject;done; \
	cp "$$file" "$$tmp/bad";printf X >>"$$tmp/bad";reject; \
	for i in 0 8 28 44 48 1981 3990 122521 122600 124343;do \
	  cp "$$file" "$$tmp/bad";v=$$(od -An -tu1 -j "$$i" -N1 "$$file"); \
	  printf '%b' "$$(printf '\\%03o' "$$((v^1))")"|dd of="$$tmp/bad" bs=1 seek="$$i" conv=notrunc 2>/dev/null;reject;done; \
	echo keep >"$$tmp/pcm";if "$$bin" "$$file" "$$tmp/pcm" >"$$tmp/gbr";then exit 1;fi;test ! -s "$$tmp/gbr";grep -qx keep "$$tmp/pcm"; \
	if "$(BUILD_DIR)/j100_scan" /dev/null 1920x 1080 300 >"$$tmp/gbr";then exit 1;fi; \
	echo "PASS J100 truncated input, trailing data, header, knots, codes, padding, trajectory, checksum, PCM overwrite"

test-j100-targets: check-lang | $(BUILD_DIR)
	@set -euo pipefail;tmp=$$(mktemp -d "$(BUILD_DIR)/j100targets.XXXXXX");trap 'rm -rf "$$tmp"' EXIT; \
	{ echo 'module {';sed -n '/^  func.func private @basis(/,/^  }/p' tests/field100.mlir; \
	  sed -n '/^  func.func private @cross_basis(/,/^  }/p' src/mlir/neural_av_ae.mlir;sed '1,/^module {/d' tests/j100.mlir; } | \
	  $(MLIR_OPT) --inline $(MLIR_PASSES) --convert-ub-to-llvm |$(MLIR_TRANSLATE) --mlir-to-llvmir >"$$tmp/joint.ll"; \
	for tool in scan motion fit read render pick refit pose;do \
	  { cat tests/field100_io.ll tests/j100_common.ll;sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat tests/j100_$$tool.ll; } >"$$tmp/$$tool.ll"; \
	done; \
	for triple in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu riscv64-unknown-linux-gnu;do \
	  for source in "$$tmp"/*.ll;do \
	    $(OPT) -mtriple=$$triple -passes="default<O3>" "$$source" | \
	      $(LLC) -O3 -mtriple=$$triple -relocation-model=pic -filetype=obj -o "$$tmp/test.o";test -s "$$tmp/test.o"; \
	  done;echo "PASS J100 native objects for $$triple"; \
	done

# Same support counts and budget, change only registration or the
# audio term in the joint training objective on the complete park clip.
.PHONY: test-j100-ablation
test-j100-ablation:
	@set -euo pipefail;root="$(abspath $(J100_DIR))";tracked="$(abspath $(J100_A))";f=sample-10s_100; \
	test -s "$$tracked/$$f.j100"; \
	for name in stationary weak;do \
	  path=identity;gain=40;if test "$$name" = weak;then path=stn;gain=1;fi; \
	  $(MAKE) -s -j1 j100-fit j100-score K100_CLIPS=sample-10s J100_RUN="$$root/$$name" J100_PATH="$$path" J100_DETAIL=118 J100_FOCUS=395 J100_GAIN="$$gain" J100_SLOPE=6 J100_CONTRAST=118; \
	  a="$$tracked/$$f";b="$$root/$$name/$$f";test "$$(wc -c <"$$a.j100")" -eq "$$(wc -c <"$$b.j100")"; \
	  if cmp -s "$$a.psnr" "$$b.psnr" || cmp -s "$$a.pcm" "$$b.pcm";then exit 1;fi; \
	  rc=0;cmp -l "$$a.j100" "$$b.j100" >"$$b.diff" || rc=$$?;test "$$rc" = 1; \
	  awk -v trial="$$name" '$$1>3908&&$$1<=122521{n++}END{if(!n)exit 1;print trial,n,"of 118613 shared codes changed"}' "$$b.diff"; \
	done

.PHONY: test-j100-fit
test-j100-fit: $(BUILD_DIR)/j100_fit check-checkpoint
	@set -euo pipefail; \
	base="$(abspath $(J100_DIR))";media="$(abspath $(MEDIA))";f=sample-10s_100; \
	t=$$(mktemp -d "$(BUILD_DIR)/jinvalid.XXXXXX"); \
	trap 'rm -rf "$$t"' EXIT; \
	fitcase() { "$<" "$$1" "$$2" "$$3" 1920 1080 303 2 44100 "$$4" 40 "$$5" 395 6 118 >"$$t/out"; }; \
	expect_reject() { rc=0;fitcase "$$@" || rc=$$?;test "$$rc" = 31;test ! -s "$$t/out"; }; \
	model="$(abspath $(GALLERY_WEIGHTS))";adj="$$base/$$f.aligned";pcm="$$media/sample-10s.pcm";path="$$base/$$f.stn"; \
	for value in '' 118x -2 100000000 151;do expect_reject "$$model" "$$adj" "$$pcm" "$$value" "$$path";done; \
	cp "$$model" "$$t/weights";printf '\000\000\300\177' |dd of="$$t/weights" bs=1 seek=13600 conv=notrunc 2>/dev/null; \
	expect_reject "$$t/weights" "$$adj" "$$pcm" 118 "$$path"; \
	head -c 1817552 "$$adj" >"$$t/m";printf '\000\000\300\177' |dd of="$$t/m" bs=1 seek=16 conv=notrunc 2>/dev/null; \
	expect_reject "$$model" "$$t/m" "$$pcm" 118 "$$path"; \
	head -c 1817 "$$path" >"$$t/stn"; expect_reject "$$model" "$$adj" "$$pcm" 118 "$$t/stn"; \
	head -c 1802103 "$$pcm" >"$$t/pcm";expect_reject "$$model" "$$adj" "$$t/pcm" 118 "$$path"; \
	echo "PASS malformed parameters, NaN weights and gradient, truncated coordinates and PCM"; \
	fitcase "$$model" "$$adj" "$$pcm" 118 "$$path";cmp "$$t/out" "$(abspath $(J100_A))/$$f.j100";echo "PASS exact repeat encoding"

# Bind the manifest to each complete native evaluation, including cached rows.
count_io = cat tests/field100_io.ll; sed -n '/^define internal i64 @decimal(/,/^}/p' tests/j100_common.ll
$(BUILD_DIR)/closed: tests/closed.ll tests/field100_io.ll tests/j100_common.ll src/llvm/bitstream.ll $(BUILD_DIR)/llvm_inspect.o
	@set -eo pipefail; { $(count_io); sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll; cat $<; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(BUILD_DIR)/llvm_inspect.o $(LINK_FLAGS) -o "$@"

.PHONY: test-closed
test-closed: $(BUILD_DIR)/closed
	@set -euo pipefail; t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	reject() { if "$<" "$$@" >/dev/null 2>&1;then echo "Accepted invalid closure $$*" >&2;exit 1;fi; }; \
	for rate in $(RATES); do for clip in $(CLIPS);do \
	  n=300;if test "$$clip" = sample-10s;then n=303;fi;f="$(GALLERY)/$$clip"_$$rate.aaa; \
	  "$<" "$$f" "$$n";reject "$$f" "$$((n-1))";reject "$$f" "$$((n+1))"; \
	  cp "$$f" "$$t/bad";printf '\000\000\000\000'|dd of="$$t/bad" bs=1 seek=28 conv=notrunc 2>/dev/null; \
	  reject "$$t/bad" "$$n";reject "$$t/bad" 0;reject "$$f" "$$n"x; \
	  len=$$(wc -c <"$$f");head -c "$$((len-1))" "$$f" >"$$t/bad";reject "$$t/bad" "$$n"; \
	  cat "$$f" >"$$t/bad";printf x >>"$$t/bad";reject "$$t/bad" "$$n"; \
	  size=$$(od -An -tu4 -j16428 -N4 "$$f");head -c "$$((16432+size))" "$$f" >"$$t/bad"; \
	  printf '\001\000\000\000' |dd of="$$t/bad" bs=1 seek=28 conv=notrunc 2>/dev/null; \
	  "$<" "$$t/bad" 1 >/dev/null;reject "$$t/bad" "$$n"; \
	done;done

tensor_io = cat tests/field100_io.ll; sed -n '/^define internal void @check(/,/^}/p;/^define internal ptr @stdout_file(/,/^}/p;/^define internal i64 @decimal(/,/^}/p' tests/j100_common.ll
$(BUILD_DIR)/tensor_count: tests/tensor_count.ll tests/field100_io.ll tests/j100_common.ll
	@set -eo pipefail; mkdir -p $(BUILD_DIR); { $(tensor_io); cat $<; } | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	  $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-tensor-count
test-tensor-count: $(BUILD_DIR)/tensor_count
	@set -euo pipefail; t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	sparse() { dd if=/dev/null of="$$1" bs=1 count=0 seek="$$2" 2>/dev/null; }; \
	reject() { rc=0; "$<" "$$@" "$$t/pcm" <"$$t/rgb" >/dev/null || rc=$$?;test "$$rc" = 31; }; \
	bytes=$$((1920*1080*3*300));sparse "$$t/pcm" 0; \
	for delta in -6220800 -1 1;do sparse "$$t/rgb" "$$((bytes+delta))";reject 1920 1080 300 0;done; \
	sparse "$$t/rgb" "$$bytes";"$<" 1920 1080 300 0 "$$t/pcm" <"$$t/rgb" | cmp - "$$t/rgb"; \
	sparse "$$t/pcm" 1;reject 1920 1080 300 0; \
	for len in 1919998 1919999 1920001 1920002;do sparse "$$t/pcm" "$$len";reject 1920 1080 300 2;done; \
	sparse "$$t/pcm" 1920000; "$<" 1920 1080 300 2 "$$t/pcm" <"$$t/rgb" >/dev/null; \
	reject 1920 1080 300 -1;reject 1920 1080 300 3;reject 1920 1080 300 1; \
	reject 1920 1080 300x 2;reject 4294967297 1080 300 2; \
	sparse "$$t/pcm" 0;sparse "$$t/rgb" 91238400; \
	"$<" 352 288 300 0 "$$t/pcm" <"$$t/rgb" |cmp - "$$t/rgb"; \
	reject 352 287 300 0;reject 352 288 303 0;reject 352 288 300 2; \
	sparse "$$t/rgb" 91238399;reject 352 288 300 0; \
	echo 'PASS exact decoder tensors and malformed lengths'

# Account for the selected 100 kbps streams and archived AA12 controls.
$(BUILD_DIR)/joint_ledger: tests/joint_ledger.ll tests/field100_io.ll tests/j100_common.ll src/llvm/bitstream.ll
	@set -eo pipefail; mkdir -p $(BUILD_DIR); { $(count_io); sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll; cat $<; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

LEDGER_DIR ?= $(J100_BEST)
LEDGER_MODEL ?= $(K100_DIR)/baseline/build/aaa10_weights.bin
LEDGER_ROWS ?= $(LEDGER_DIR)/results.tsv
.PHONY: joint-ledger test-joint-ledger
joint-ledger: $(BUILD_DIR)/joint_ledger
	@set -euo pipefail;export LC_ALL=C;media="$(MEDIA)"; \
	printf 'clip\tmetadata\tinline_model\tjoint_codes\tgeometry_routes\twire\texternal\tcold\twire_kbps\tcold_kbps\n'; \
	for c in $(K100_CLIPS);do $(k100_spec);stem="$(LEDGER_DIR)/$$f"; \
	  if test -f "$$stem.j100";then test ! -e "$$stem.k100";file="$$stem.j100";else file="$$stem.k100";fi; \
	  row=$$("$<" "$$file" "$$n" "$(LEDGER_MODEL)");read -r meta model codes side size ext cold <<<"$$row"; \
	  test "$$size" -eq "$$(wc -c <"$$file")";test "$$((size*3))" -le "$$((1250*n))"; \
	  case "$$file" in *.j100) test "$$meta" = 53;test "$$ext" = 0;; *.k100) test "$$ext" = 16384;; esac; \
	  awk -v c="$$c" -v n="$$n" -v r="$$row" 'BEGIN{OFS="\t";split(r,a," ");k=.24/n/(n==303?1.001:1)} \
	    $$1==c {if(NF!=10||$$2!=100||$$4!=n||$$10!=a[5]||sprintf("%.6f",a[5]*k)!=$$3)exit 1;seen++} \
	    END{if(seen!=1)exit 1;print c,a[1],a[2],a[3],a[4],a[5],a[6],a[7],sprintf("%.6f",a[5]*k),sprintf("%.6f",a[7]*k)}' "$(LEDGER_ROWS)"; \
	done

test-joint-ledger: $(BUILD_DIR)/joint_ledger joint-ledger
	@set -euo pipefail;export LC_ALL=C;media="$(MEDIA)";t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	reject() { rc=0;"$<" "$$@" >/dev/null || rc=$$?;test "$$rc" = 31; }; \
	test_file() { len=$$(wc -c <"$$file");head -c "$$((len-1))" "$$file" >"$$t/bad";reject "$$t/bad" "$$n" "$(LEDGER_MODEL)"; \
	  cat "$$file" >"$$t/bad";printf x >>"$$t/bad";reject "$$t/bad" "$$n" "$(LEDGER_MODEL)"; \
	  cp "$$file" "$$t/bad";tail -c 1 "$$file"|od -An -tu1 >"$$t/end"; \
	  if test "$$(cat "$$t/end")" -eq 0;then printf x;else printf '\000';fi |dd of="$$t/bad" bs=1 seek="$$((len-1))" conv=notrunc 2>/dev/null; \
	  reject "$$t/bad" "$$n" "$(LEDGER_MODEL)";reject "$$file" "$$((603-n))" "$(LEDGER_MODEL)"; }; \
	dd if=/dev/zero of="$$t/wrong" bs=16384 count=1 2>/dev/null; \
	for c in $(K100_CLIPS);do $(k100_spec);file="$(LEDGER_DIR)/$$f.j100"; \
	  if test ! -f "$$file";then file="$(LEDGER_DIR)/$$f.k100";reject "$$file" "$$n" "$$t/wrong";fi;test_file; \
	  for rate in $(RATES);do file="$(GALLERY)/$$c"_$$rate.aaa; \
	    row=$$("$<" "$$file" "$$n" /dev/null);read -r meta model codes side size ext cold <<<"$$row"; \
	    test "$$size" -eq "$$(wc -c <"$$file")";test "$$size" = "$$cold";test "$$ext" = 0; \
	    awk -v c="$$c" -v rate="$$rate" -v size="$$size" -v n="$$n" '$$1==c&&$$2==rate {if($$3!=size||$$4!=n||$$5!=30)exit 1;seen++}END{if(seen!=1)exit 1}' "$(GALLERY)/wire.tsv"; \
	    awk -v c="$$c" -v rate="$$rate" -v size="$$size" -v n="$$n" '$$1==c&&$$2==rate {if($$3!=i++)exit 1;s+=$$4}END{if(i!=n||s+16416!=size)exit 1}' "$(GALLERY)/packet-trace.tsv"; \
	    test_file;echo "PASS $$c $$rate $$row"; \
	  done; \
	done

# Inspect high motion detail on the paired libvmaf JSON from j100-select.
DETAIL_BASE ?= $(K100_DIR)/color
DETAIL_TEST ?= $(J100_BEST)
.PHONY: high-motion-detail test-high-motion-detail
high-motion-detail:
	@set -euo pipefail;export LC_ALL=C;media="$(MEDIA)";t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	extract() { awk -v n="$$n" 'function flush(){if(i){if(m!=1||d!=1||v!=1||g!=1)exit 1;print i-1,motion,detail,score,neg}} \
	  function val(){x=$$2;sub(/,$$/,"",x);if(x!~/^[0-9]+([.][0-9]+)?$$/)exit 1;return x} \
	  /"pooled_metrics":/{flush();pool=1;exit} \
	  /"frameNum":/{flush();if(val()+0!=i||i>=n)exit 1;i++;m=d=v=g=0} \
	  /"integer_motion2":/{motion=val();m++} /"integer_vif_scale0":/{detail=val();d++} \
	  /"vmaf":/{score=val();v++} /"neg":/{neg=val();g++} \
	  END{if(!pool||i!=n)exit 1}' "$$1"; }; \
	printf 'clip\tcount\tmin_motion\tvif0_old\tvif0_new\tvmaf_old\tvmaf_new\tneg_old\tneg_new\tvif0_losses\tvmaf_losses\tneg_losses\tworst_neg_frame\tworst_loss\tframe150_rank\n'; \
	for c in $(K100_CLIPS);do $(k100_spec); \
	  extract "$(DETAIL_BASE)/$$f.json" >"$$t/a";extract "$(DETAIL_TEST)/$$f.json" >"$$t/b"; \
	  paste "$$t/a" "$$t/b"|sort -k2,2nr -k1,1n |awk -v c="$$c" -v n="$$n" 'BEGIN{OFS="\t";k=int((n+3)/4);idx="NA"} \
	    NF!=10||$$1!=$$6||$$2!=$$7{exit 1} $$1==150{rank=NR} \
	    NR<=k{cutoff=$$2;a+=$$3;b+=$$8;v+=$$4;w+=$$9;g+=$$5;h+=$$10; \
	      x+=($$8<$$3);y+=($$9<$$4);z+=($$10<$$5);if($$5-$$10>loss){loss=$$5-$$10;idx=$$1}} \
	    END{if(NR!=n||!rank)exit 1;print c,k,cutoff,a/k,b/k,v/k,w/k,g/k,h/k,x,y,z,idx,loss+0,rank}'; \
	done

test-high-motion-detail:
	@set -euo pipefail;t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	$(MAKE) -s --no-print-directory high-motion-detail DETAIL_TEST="$(DETAIL_BASE)" | \
	  awk 'NR>1{if($$4!=$$5||$$6!=$$7||$$8!=$$9||$$10+$$11+$$12!=0||$$13!="NA")exit 1}END{if(NR<2)exit 1}'; \
	src="$(DETAIL_BASE)/video_100.json"; \
	for expr in '/"integer_vif_scale0":/d' '/"neg":/p' 's/"frameNum": 7,/"frameNum": 8,/' \
	  's/"integer_motion2": 0.000000,/"integer_motion2": 123.5,/' '/"pooled_metrics":/,$$d' ;do \
	  sed "$$expr" "$$src" >"$$t/video_100.json"; \
	  if $(MAKE) -s --no-print-directory high-motion-detail K100_CLIPS=video DETAIL_TEST="$$t" > /dev/null 2>&1;then exit 1;fi; \
	done;echo 'PASS paired high motion detail checks'

# Analyze native diagnostic stills, independent of the quality scoreboard.
$(BUILD_DIR)/edge_review: tests/edge_review.ll tests/field100_io.ll
	@set -eo pipefail; mkdir -p $(BUILD_DIR); cat tests/field100_io.ll $< | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	  $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"
.PHONY: test-edge-review edge-review
test-edge-review: $(BUILD_DIR)/edge_review
	@set -euo pipefail; t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	dd if=/dev/null of="$$t/flat" bs=1 seek=6220800 count=0 2>/dev/null;cp "$$t/flat" "$$t/ref"; \
	for x in 0 6220776;do printf '\310%.0s' {1..24} |dd of="$$t/ref" bs=1 seek="$$x" conv=notrunc 2>/dev/null;done; \
	test "$$("$<" "$$t/ref" "$$t/ref")" = "2 2 0 0";test "$$("$<" "$$t/ref" "$$t/flat")" = "2 0 0 0"; \
	cp "$$t/ref" "$$t/ring";printf '\270'|dd of="$$t/ring" bs=1 seek=6220780 conv=notrunc 2>/dev/null; \
	test "$$("$<" "$$t/ref" "$$t/ring")" = "2 2 1 16"; \
	printf x >>"$$t/ring";if "$<" "$$t/ref" "$$t/ring";then exit 1;fi; \
	if "$<" /dev/null "$$t/ref";then exit 1;fi;echo "PASS falling and rising edge profiles"

edge-review: $(BUILD_DIR)/edge_review
	@set -euo pipefail;t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	printf 'capture steps retained flagged excess\n'; \
	for v in reference previous current;do \
	  file="$(EDGE_DIR)/video.$$v.png";test "$$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,pix_fmt -of csv=p=0 "$$file")" = 1920,1080,rgb24; \
	  ffmpeg -v error -i "$$file" -pix_fmt gbrp -f rawvideo "$$t/$$v"; \
	  row=$$("$<" "$$t/reference" "$$t/$$v");echo "$$v $$row"; \
	done

# Cross check two complete J100 runs with identical controls. Only the PCM
# responses of the two spline banks and the checksum may differ on the wire.
.PHONY: test-j100-wave
test-j100-wave: $(BUILD_DIR)/pcm_score
	@set -euo pipefail;export LC_ALL=C;media="$(abspath $(MEDIA))"; \
	test -d "$(WAVE_BASE)";test -d "$(J100_RUN)"; \
	for c in $(K100_CLIPS);do $(k100_spec);a="$(WAVE_BASE)/$$f";b="$(J100_RUN)/$$f"; \
	  len=$$((122526+6*n));test "$$(wc -c <"$$a.j100")" -eq "$$len";test "$$(wc -c <"$$b.j100")" -eq "$$len"; \
	  cmp "$$a.psnr" "$$b.psnr";cmp "$$a.ssim" "$$b.ssim"; \
	  cmp <(grep -E '"vmaf":|"neg":|"frameNum":' "$$a.json") <(grep -E '"vmaf":|"neg":|"frameNum":' "$$b.json"); \
	  if ((ch==0));then cmp "$$a.j100" "$$b.j100";test ! -s "$$b.pcm";continue;fi; \
	  rc=0;changes=$$(cmp -l "$$a.j100" "$$b.j100") || rc=$$?;test $$rc -le 1; \
	  awk -v length0="$$len" 'NF{ i=$$1-1;if(i<48 || (i<3908 && (i-48)%10<6) || (i>=3908 && i<length0-4))exit 1 }' <<<"$$changes"; \
	  size=$$(wc -c <"$$pcm");before=$$("$<" "$$pcm" "$$a.pcm" "$$size" "$$ch");after=$$("$<" "$$pcm" "$$b.pcm" "$$size" "$$ch"); \
	  awk -v ch="$$ch" 'NR==1{for(i=1;i<=ch+1;i++)v[i]=$$i}NR==2{for(i=1;i<=ch+1;i++)if($$i<v[i])exit 1}' <<<"$$before"$$'\n'"$$after"; \
	  echo "PASS $$c native PCM $$before to $$after"; \
	done

# Supervise the three coordinate derivatives with the rounded KAN in loop.
POSE_BASE ?= $(J100_BEST)
POSE_TRIAL ?= $(J100_DIR)/refit
POSE_OUT ?= $(J100_DIR)/accepted
POSE_STEP ?= 12
POSE_ROUNDS ?=
.PHONY: j100-refit j100-poses test-j100-refit
j100-refit: $(BUILD_DIR)/j100_refit
	@set -euo pipefail;media="$(abspath $(MEDIA))";mkdir "$(POSE_TRIAL)"; \
	for c in $(K100_CLIPS);do $(k100_spec); \
	  "$<" "$(POSE_BASE)/$$f.j100" "$$media/$$c.gbr" "$(POSE_STEP)" $(if $(POSE_ROUNDS),"$(POSE_ROUNDS)") >"$(POSE_TRIAL)/$$f.j100"; \
	done
	@$(MAKE) -s j100-score J100_RUN="$(POSE_TRIAL)"

# Preserve the printed precision of both libvmaf scores and RGB traces.
define pose_scores
scores() { local a="$$1"; \
  awk -v n="$$n" '/"pooled_metrics":/{pool=1;exit} /"frameNum":/{if($$2+0!=i||seen)exit 1;seen=1} \
    /"vmaf":/{if(seen!=1)exit 1;seen=2;v=$$2;sub(/,$$/,"",v)} \
    /"neg":/{if(seen!=2)exit 1;seen=0;g=$$2;sub(/,$$/,"",g);print i+0,v,g;i++} \
    END{if(!pool||i!=n||seen)exit 1}' "$$a.json" >"$$tmp/v"; \
  awk -v n="$$n" '$$1!="n:" NR||$$2!~/^mse_avg:/{exit 1}{sub(/^mse_avg:/,"",$$2);print $$2}END{if(NR!=n)exit 1}' "$$a.psnr" >"$$tmp/p"; \
  awk -v n="$$n" '$$1!="n:" NR||$$5!~/^All:/{exit 1}{sub(/^All:/,"",$$5);print $$5}END{if(NR!=n)exit 1}' "$$a.ssim" >"$$tmp/s"; \
  paste "$$tmp/v" "$$tmp/p" "$$tmp/s"; }
endef

j100-poses: $(BUILD_DIR)/j100_pose
	@set -euo pipefail;export LC_ALL=C;media="$(abspath $(MEDIA))";tmp=$$(mktemp -d);trap 'rm -rf "$$tmp"' EXIT; \
	$(pose_scores);mkdir "$(POSE_OUT)"; \
	for c in $(K100_CLIPS);do $(k100_spec);a="$(POSE_BASE)/$$f";b="$(POSE_TRIAL)/$$f"; \
	  cmp "$$a.pcm" "$$b.pcm";scores "$$a" >"$$tmp/a";scores "$$b" >"$$tmp/b"; \
	  paste "$$tmp/a" "$$tmp/b" >"$(POSE_OUT)/$$f.pairs"; \
	  "$<" "$$a.j100" "$$b.j100" "$(POSE_OUT)/$$f.pairs" >"$(POSE_OUT)/$$f.j100"; \
	done
	@$(MAKE) -s j100-score J100_RUN="$(POSE_OUT)"
	@set -euo pipefail;export LC_ALL=C;media="$(abspath $(MEDIA))";tmp=$$(mktemp -d);trap 'rm -rf "$$tmp"' EXIT; \
	$(pose_scores);for c in $(K100_CLIPS);do $(k100_spec);a="$(POSE_BASE)/$$f";b="$(POSE_OUT)/$$f"; \
	  cmp "$$a.pcm" "$$b.pcm";scores "$$b" >"$$tmp/out"; \
	  paste "$$b.pairs" "$$tmp/out"|awk -v n="$$n" 'NF!=15{exit 1}{win=($$7>=$$2&&$$8>=$$3&&$$9<=$$4&&$$10>=$$5&&($$7>$$2||$$8>$$3)); \
	    for(i=1;i<=5;i++)if($$(i+10)!=$$(i+win*5))exit 1;count+=win}END{if(NR!=n)exit 1;print count,"accepted frames of",n}';done

test-j100-refit: $(BUILD_DIR)/j100_refit $(BUILD_DIR)/j100_pose
	@set -euo pipefail;t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	reject() { rc=0;"$$@" >"$$t/out" || rc=$$?;test "$$rc" = 31;test ! -s "$$t/out"; }; \
	for c in $(K100_CLIPS);do f="$$c"_100;a="$(POSE_BASE)/$$f.j100";b="$(POSE_TRIAL)/$$f.j100";p="$(POSE_OUT)/$$f.pairs"; \
	  test -s "$$a" && test -s "$$b" && test -s "$$p"; \
	  reject "$<" "$$a" /dev/null 0;reject "$<" "$$a" /dev/null 257;reject "$<" "$$a" /dev/null 12; \
	  if test -n "$(POSE_ROUNDS)";then for args in "1 0" "1 9" "0 1" "4097 1" "1 nan";do \
	    reject "$<" "$$a" "$(MEDIA)/$$c.gbr" $$args;done;fi; \
	  cat "$$b" >"$$t/x";printf x >>"$$t/x";reject "$(BUILD_DIR)/j100_pose" "$$a" "$$t/x" "$$p"; \
	  for expr in '1s/^0/1/' '1s/^0/nan/' '$$d' '1p';do sed "$$expr" "$$p" >"$$t/m"; \
	    reject "$(BUILD_DIR)/j100_pose" "$$a" "$$b" "$$t/m";done; \
	  for field in 7 8 9 10;do awk -v i=$$field '{$$2=50;$$3=50;$$4=100;$$5=0.5;$$7=100;$$8=100;$$9=0;$$10=1;$$i=(i==9?65025:(i==10?-1:0));print}' "$$p" >"$$t/m"; \
	    "$(BUILD_DIR)/j100_pose" "$$a" "$$b" "$$t/m" |cmp - "$$a";done; \
	  "$(BUILD_DIR)/j100_pose" "$$a" "$$b" "$$p" |cmp - "$(POSE_OUT)/$$f.j100";echo "PASS $$c exact pose selection and vetoes";done

# Lossless delivery of a K10C joint file together with its checkpoint.
$(BUILD_DIR)/q100: tests/q100.ll tests/q100.mlir tests/field100_io.ll src/llvm/bitstream.ll $(BUILD_DIR)/native.flags
	@set -eo pipefail; $(MLIR_OPT) tests/q100.mlir --inline $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.kan.o"; \
	{ cat tests/field100_io.ll;sed -n '1,/^define i32 @rc_dec_bypass(/ { /^define i32 @rc_dec_bypass(/!p; }; /^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat tests/q100.ll; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" "$@.kan.o" $(LINK_FLAGS) -o "$@"

Q100_BASE ?= $(J100_BEST)
Q100_DIR ?= $(J100_DIR)/delivery
Q100_IN ?= $(Q100_DIR)/streams
Q100_OUT ?= $(Q100_DIR)/restore
.PHONY: q100-pack q100-score test-q100
q100-pack: $(BUILD_DIR)/q100
	@export LC_ALL=C;media="$(abspath $(MEDIA))";mkdir -p "$(Q100_DIR)";mkdir "$(Q100_IN)"; \
	for c in $(K100_CLIPS);do $(k100_spec);src="$(Q100_BASE)/$$f";out="$(Q100_IN)/$$f"; \
	  if test -f "$$src.j100";then test ! -e "$$src.k100";cp "$$src.j100" "$$out.j100";file="$$out.j100"; \
	  else file="$$out.q100";"$(BUILD_DIR)/q100" pack "$$src.k100" "$(K100_DIR)/baseline/build/aaa10_weights.bin" >"$$file";fi; \
	  bytes=$$(wc -c <"$$file");test "$$bytes" -gt 0;test "$$((bytes*3))" -le "$$((1250*n))";done

# Only the delivery directory and the reference media are inputs to scoring.
q100-score: $(BUILD_DIR)/q100 $(BUILD_DIR)/t100_codec $(BUILD_DIR)/u100_codec $(BUILD_DIR)/u100_cold
	@export LC_ALL=C;media="$(abspath $(MEDIA))";restore="$(abspath $(Q100_OUT))";mkdir "$$restore"; \
	mkdir -p "$$restore/baseline/build";model="$$restore/baseline/build/aaa10_weights.bin"; \
	for c in $(K100_CLIPS);do $(k100_spec);src="$(Q100_IN)/$$f"; \
	  if test -f "$$src.u100";then test ! -e "$$src.q100";test ! -e "$$src.t100";test ! -e "$$src.j100";file="$$src.u100";cp "$$file" "$$restore/$$f.u100"; \
	  elif test -f "$$src.j100";then test ! -e "$$src.q100";test ! -e "$$src.t100";file="$$src.j100";cp "$$file" "$$restore/$$f.j100"; \
	  else file="$$src.q100";cold="$$file";if test -f "$$src.t100";then test ! -e "$$file";file="$$src.t100";cold="$$restore/$$f.q100"; \
	    cp "$$file" "$$restore/$$f.t100";"$(BUILD_DIR)/t100_codec" extract "$$file" >"$$cold";fi; \
	    if test "$$cold" = "$$src.q100";then cp "$$cold" "$$restore/$$f.q100";fi; "$(BUILD_DIR)/q100" unpack "$$cold" "$$restore/$$f.model" >"$$restore/$$f.k100"; \
	    if test -e "$$model";then cmp "$$model" "$$restore/$$f.model";else cp "$$restore/$$f.model" "$$model";fi;fi; \
	  bytes=$$(wc -c <"$$file");test "$$bytes" -gt 0;test "$$((bytes*3))" -le "$$((1250*n))";echo "$$c $$bytes" >>"$$restore/wire.txt";done; \
	$(MAKE) -s j100-score J100_RUN="$$restore" K100_DIR="$$restore"; \
	awk 'BEGIN{OFS="\t"}NR==FNR{size[$$1]=$$2;next}{if(!size[$$1]||NF!=10)exit 1;$$10=size[$$1];$$3=sprintf("%.6f",$$10*0.24/$$4/($$4==303?1.001:1));print;delete size[$$1]}END{for(i in size)exit 1}' \
	  "$$restore/wire.txt" "$$restore/results.tsv" | tee "$$restore/delivery.tsv"

$(BUILD_DIR)/q100_bounds: tests/q100_bounds.ll $(BUILD_DIR)/q100
	@$(OPT) $(OPT_FLAGS) "$<" | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" "$(BUILD_DIR)/q100.kan.o" $(LINK_FLAGS) -o "$@"

test-q100: $(BUILD_DIR)/q100_bounds check-lang
	@export LC_ALL=C;media="$(abspath $(MEDIA))";tmp=$$(mktemp -d "$(BUILD_DIR)/q100.XXXXXX");trap 'rm -rf "$$tmp"' EXIT; \
	"$(BUILD_DIR)/q100_bounds";echo "PASS 2154240 histories plus saturation and context guards"; \
	q="$(BUILD_DIR)/q100";model="$(K100_DIR)/baseline/build/aaa10_weights.bin"; \
	reject() { local code=0;"$$q" "$$@" >"$$tmp/bad" || code=$$?;test "$$code" = 31;test ! -s "$$tmp/bad";test ! -e "$$tmp/leak"; }; \
	for c in $(K100_CLIPS);do $(k100_spec);a="$(Q100_BASE)/$$f";b="$(Q100_OUT)/$$f";u="$(Q100_IN)/$$f"; \
	  for ext in pcm psnr ssim;do cmp "$$a.$$ext" "$$b.$$ext";done; \
	  cmp <(grep -E '"(frameNum|vmaf|neg)":' "$$a.json") <(grep -E '"(frameNum|vmaf|neg)":' "$$b.json"); \
	  if test -f "$$u.j100";then cmp "$$a.j100" "$$b.j100";cmp "$$a.j100" "$$u.j100"; \
	  else cmp "$$a.k100" "$$b.k100";cmp "$$model" "$$b.model";"$$q" pack "$$a.k100" "$$model" | cmp - "$$u.q100"; \
	    cp "$$b.model" "$$tmp/known";reject unpack "$$u.q100" "$$tmp/known";cmp "$$model" "$$tmp/known"; \
	    for file in "$$a.k100" "$$u.q100" "$$model";do \
	      for mode in short extra start body;do cp "$$file" "$$tmp/edit"; \
	        case $$mode in short) dd if="$$file" of="$$tmp/edit" bs=1 count=$$(($$(wc -c <"$$file")-1)) 2>/dev/null;; \
	        extra) printf 'X' >>"$$tmp/edit";;start) printf 'NONE' |dd of="$$tmp/edit" conv=notrunc 2>/dev/null;; \
	        body) printf 'ERR!' |dd of="$$tmp/edit" bs=1 seek=701 conv=notrunc 2>/dev/null;;esac; \
	        case $$file in *.k100) reject pack "$$tmp/edit" "$$model";;*.q100) reject unpack "$$tmp/edit" "$$tmp/leak";;*) reject pack "$$a.k100" "$$tmp/edit";;esac; \
	      done;done;fi;echo "PASS $$c cold stream and native replay";done; \
	cmp "$(Q100_BASE)/results.tsv" "$(Q100_OUT)/results.tsv"; \
	$(MLIR_OPT) tests/q100.mlir --inline $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir >"$$tmp/model.ll"; \
	{ cat tests/field100_io.ll;sed -n '1,/^define i32 @rc_dec_bypass(/ { /^define i32 @rc_dec_bypass(/!p; }; /^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat tests/q100.ll; } >"$$tmp/stream.ll"; \
	for triple in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu riscv64-unknown-linux-gnu;do \
	  for source in "$$tmp"/*.ll tests/q100_bounds.ll;do \
	    $(OPT) -mtriple=$$triple -passes="default<O3>" "$$source" | $(LLC) -O3 -mtriple=$$triple -relocation-model=pic -filetype=obj -o "$$tmp/test.o";test -s "$$tmp/test.o"; \
	  done;echo "PASS Q100 native objects for $$triple";done

$(BUILD_DIR)/t100.o: tests/t100.mlir tests/field100.mlir $(BUILD_DIR)/native.flags
	@{ echo 'module {';sed -n '/^  func.func private @basis(/,/^  }/p' tests/field100.mlir;sed '1,/^module {/d' $<; } | \
	$(MLIR_OPT) --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/t100_%: tests/t100_%.ll tests/j100_common.ll tests/field100_io.ll src/llvm/bitstream.ll $(BUILD_DIR)/t100.o
	@{ $(tensor_io);sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat $<; } |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/t100.o $(LINK_FLAGS) -o "$@"

T100_DIR ?= $(J100_DIR)/axis
t100-scan: $(BUILD_DIR)/t100_scan $(BUILD_DIR)/field100_stream
	@media="$(abspath $(MEDIA))";mkdir "$(T100_DIR)"; \
	for c in $(K100_CLIPS);do $(k100_spec);src="$(Q100_OUT)/$$f";if test -e "$$src.k100";then \
	  "$(BUILD_DIR)/field100_stream" "$$src.model" "$$src.k100" "$(T100_DIR)/$$f.pcm" | \
	    "$<" "$$media/$$c.gbr" $$(echo "$$w"|tr x " ") "$$n" >"$(T100_DIR)/$$f.obs"; \
	  cmp "$$src.pcm" "$(T100_DIR)/$$f.pcm";echo "PASS $$c native residuals";fi;done

T100_GAIN ?= 4
T100_TRIAL ?= $(T100_DIR)/g$(T100_GAIN)
.PHONY: t100-fit t100-scan
t100-fit: $(BUILD_DIR)/t100_codec
	@media="$(abspath $(MEDIA))";mkdir "$(T100_TRIAL)";for c in $(K100_CLIPS);do $(k100_spec); \
	  if test -f "$(Q100_IN)/$$f.q100";then "$<" fit "$(Q100_IN)/$$f.q100" "$(Q100_OUT)/$$f.k100" \
	    "$(T100_DIR)/$$f.obs" "$(T100_GAIN)" >"$(T100_TRIAL)/$$f.t100"; \
	  else cp "$(Q100_IN)/$$f.j100" "$(T100_TRIAL)/$$f.j100";fi;done

T100_SELECTED ?= $(T100_DIR)/selected
T100_FINAL ?= $(T100_DIR)/final
T100_RUN ?= $(T100_DIR)
.PHONY: t100-sweep t100-select test-t100
t100-sweep:
	@for g in 1 2 4;do \
	  $(MAKE) -s t100-fit T100_GAIN="$$g" T100_TRIAL="$(T100_RUN)/t$$g"; \
	  $(MAKE) -s q100-score Q100_IN="$(T100_RUN)/t$$g" Q100_OUT="$(T100_RUN)/s$$g"; \
	done

t100-select: $(BUILD_DIR)/t100_codec
	@export LC_ALL=C;media="$(abspath $(MEDIA))";tmp=$$(mktemp -d "$(BUILD_DIR)/select.XXXXXX");trap 'rm -rf "$$tmp"' EXIT; \
	$(pose_scores);mkdir "$(T100_SELECTED)";for c in $(K100_CLIPS);do $(k100_spec);a="$(Q100_OUT)/$$f"; \
	  if test -f "$$a.j100";then cp "$$a.j100" "$(T100_SELECTED)/$$f.j100";continue;fi; \
	  scores "$$a" >"$$tmp/0";for g in 1 2 4;do b="$(T100_RUN)/s$$g/$$f"; \
	    cmp "$$a.pcm" "$$b.pcm";cmp "$$a.k100" "$$b.k100";cmp "$$a.model" "$$b.model"; \
	    cmp <(head -c 31058 "$$b.t100") <(head -c 31058 "$(T100_RUN)/s4/$$f.t100"); \
	    od -An -v -tu1 -j31058 -N"$$n" "$$b.t100" |awk -v g="$$g" -v n="$$n" '{for(i=1;i<=NF;i++){if($$i!=g)exit 1;k++}}END{if(k!=n)exit 1}'; \
	    scores "$$b" >"$$tmp/$$g";done; \
	  paste "$$tmp/0" "$$tmp/1" "$$tmp/2" "$$tmp/4" >"$(T100_SELECTED)/$$f.pairs"; \
	  "$<" guard "$$b.t100" "$$a.k100" "$(T100_SELECTED)/$$f.pairs" >"$$tmp/proposal"; \
	  od -An -v -tu1 -j31058 -N"$$n" "$$tmp/proposal" |awk -v c="$$c" -v n="$$n" '{for(i=1;i<=NF;i++){use[$$i]++;k++}}END{if(k!=n)exit 1;print c,use[0]+0,use[1]+0,use[2]+0,use[4]+0}' >"$$tmp/count"; \
	  cat "$$tmp/count";if test "$$(cut -d' ' -f2 "$$tmp/count")" = "$$n";then cp "$(Q100_IN)/$$f.q100" "$(T100_SELECTED)/$$f.q100"; \
	  else cp "$$tmp/proposal" "$(T100_SELECTED)/$$f.t100";fi;done
	@$(MAKE) -s q100-score Q100_IN="$(T100_SELECTED)" Q100_OUT="$(T100_FINAL)"

test-t100: $(BUILD_DIR)/t100_codec check-lang
	@export LC_ALL=C;media="$(abspath $(MEDIA))";t=$$(mktemp -d "$(BUILD_DIR)/test-t100.XXXXXX");tmp="$$t";trap 'rm -rf "$$t"' EXIT; \
	$(pose_scores);reject() { local code=0;"$<" "$$@" </dev/null >"$$t/bad" || code=$$?;test "$$code" = 31;test ! -s "$$t/bad"; }; \
	for c in $(K100_CLIPS);do $(k100_spec);a="$(Q100_OUT)/$$f";b="$(T100_FINAL)/$$f";src="$(T100_SELECTED)/$$f"; \
	  cmp "$$a.pcm" "$$b.pcm";scores "$$b" >"$$t/actual"; \
	  if test -f "$$a.j100";then cmp "$$a.j100" "$$b.j100";scores "$$a" |cmp - "$$t/actual";echo "PASS $$c untouched J100";continue;fi; \
	  cmp "$$a.k100" "$$b.k100";cmp "$$a.model" "$$b.model";cmp "$$b.q100" "$(Q100_IN)/$$f.q100"; \
	  "$<" fit "$$b.q100" "$$b.k100" "$(T100_DIR)/$$f.obs" 4 | cmp - "$(T100_RUN)/s4/$$f.t100"; \
	  od -An -v -td1 -j8 -N31050 "$(T100_RUN)/s4/$$f.t100" |awk '{for(i=1;i<=NF;i++){if($$i< -127||$$i>127)exit 1;bank=(k++>=26910);nz[bank]+=($$i!=0)}} \
	    END{if(k!=31050||!nz[0]||!nz[1])exit 1;print "PASS nonzero time and joint code knots",nz[0],nz[1]}'; \
	  "$<" guard "$(T100_RUN)/s4/$$f.t100" "$$a.k100" "$$src.pairs" >"$$t/proposal"; \
	  if test -e "$$src.q100";then cmp "$$src.q100" "$(Q100_IN)/$$f.q100";used=0; \
	  else cmp "$$t/proposal" "$$src.t100";used=1;fi; \
	  paste "$$src.pairs" "$$t/actual" |awk -v used="$$used" -v n="$$n" -v c="$$c" 'NF!=25{exit 1}{k=0;s=$$2+$$3; \
	    for(j=5;j<=15;j+=5)if($$(j+2)>=$$2&&$$(j+3)>=$$3&&$$(j+4)<=$$4&&$$(j+5)>=$$5&&$$(j+2)+$$(j+3)>s){s=$$(j+2)+$$(j+3);k=j} \
	    for(i=1;i<=5;i++)if($$(i+k)!=$$(i+20))exit 1;count+=(k>0)}END{if(NR!=n||(count>0)!=used)exit 1;print "PASS",c,count,"gains of",n}'; \
	  if test "$$used" = 0;then continue;fi; \
	  reject fit "$$b.q100" "$$b.k100" "$(T100_DIR)/$$f.obs" 5; \
	  reject fit "$$b.q100" "$$b.k100" /dev/null 1;reject guard "$$src.t100" "$$b.k100" /dev/null; \
	  sed '1s/^0/1/' "$$src.pairs" >"$$t/trial";reject guard "$$src.t100" "$$b.k100" "$$t/trial"; \
	  sed '1s/^[^[:space:]]*[[:space:]][^[:space:]]*/0 nan/' "$$src.pairs" >"$$t/trial";reject guard "$$src.t100" "$$b.k100" "$$t/trial"; \
	  cat "$$src.pairs" "$$src.pairs" >"$$t/trial";reject guard "$$src.t100" "$$b.k100" "$$t/trial"; \
	  cp "$$src.t100" "$$t/trial";printf X >>"$$t/trial";reject extract "$$t/trial"; \
	  head -c $$(($$(wc -c <"$$src.t100")-1)) "$$src.t100" >"$$t/trial";reject extract "$$t/trial"; \
	  cp "$$src.t100" "$$t/trial";printf 'BAD!' |dd of="$$t/trial" bs=1 seek=31058 conv=notrunc 2>/dev/null;reject extract "$$t/trial"; \
	  for k in "$(Q100_OUT)"/*.k100;do if test "$$k" != "$$a.k100";then reject guard "$$src.t100" "$$k" "$$src.pairs";fi;done; \
	done; \
	{ echo 'module {';sed -n '/^  func.func private @basis(/,/^  }/p' tests/field100.mlir;sed '1,/^module {/d' tests/t100.mlir; } | \
	  $(MLIR_OPT) --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir >"$$t/kernel.ll"; \
	for tool in scan codec;do { $(tensor_io);sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat tests/t100_$$tool.ll; } >"$$t/$$tool.ll";done; \
	for triple in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu riscv64-unknown-linux-gnu;do \
	  for source in "$$t"/*.ll;do \
	    $(OPT) -mtriple=$$triple -passes="default<O3>" "$$source" | $(LLC) -O3 -mtriple=$$triple -relocation-model=pic -filetype=obj -o "$$t/test.o";test -s "$$t/test.o"; \
	  done;echo "PASS T100 native objects for $$triple";done

# The joint J100 model and learned coordinate parameters share a
# single adaptive range coder. It starts with neutral probabilities.
$(BUILD_DIR)/u100_cold: tests/u100_cold.ll tests/q100.ll $(BUILD_DIR)/q100
	@{ cat tests/field100_io.ll;sed -n '1,/^define i32 @rc_dec_bypass(/ { /^define i32 @rc_dec_bypass(/!p; }; /^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll; \
	sed 's/142634/305280/g;/^define internal void @verify_inner/,$$d' tests/q100.ll;cat $<; } |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/q100.kan.o $(LINK_FLAGS) -o "$@"

$(BUILD_DIR)/u100.o: tests/u100.mlir tests/v100.mlir tests/r100.mlir tests/field100.mlir $(BUILD_DIR)/native.flags
	@{ echo 'module {';sed -n '/^  func.func private @basis(/,/^  }/p' tests/field100.mlir;sed '1,/^module {/d;$$d' $<;sed '1,/^module {/d;$$d' tests/v100.mlir;sed '1,/^module {/d' tests/r100.mlir; } | \
	$(MLIR_OPT) --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/u100_codec: tests/u100_codec.ll tests/j100_common.ll tests/field100_io.ll src/llvm/bitstream.ll $(BUILD_DIR)/u100.o $(BUILD_DIR)/j100.o
	@{ cat tests/field100_io.ll tests/j100_common.ll;sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat $<; } | \
	$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o"; \
	$(LINKER) "$@.o" $(BUILD_DIR)/u100.o $(BUILD_DIR)/j100.o $(LINK_FLAGS) -o "$@"

U100_DIR ?= $(BUILD_DIR)/u100
U100_INPUT ?= $(U100_DIR)/input
U100_RUN ?= $(U100_DIR)/candidate
.PHONY: u100-fit u100-score u100-calibrate
u100-calibrate: U100_INPUT = $(U100_DIR)/candidate
u100-calibrate: U100_RUN = $(U100_DIR)/color
u100-fit u100-calibrate: $(BUILD_DIR)/u100_codec $(BUILD_DIR)/u100_cold
	@media="$(abspath $(MEDIA))";mkdir "$(U100_RUN)";for c in $(K100_CLIPS);do $(k100_spec);b="$(U100_RUN)/$$f"; \
	  start=$$SECONDS; "$<" "$(U100_INPUT)/$$f.$(if $(filter u100-fit,$@),j100,raw)" "$$media/$$c.gbr" $(if $(filter u100-fit,$@),fit,calibrate) >"$$b.raw"; \
	  "$(BUILD_DIR)/u100_cold" pack "$$b.raw" >"$$b.u100"; \
	  "$(BUILD_DIR)/u100_cold" unpack "$$b.u100"|cmp - "$$b.raw"; \
	  echo "$$c $$((SECONDS-start)) $$(wc -c <"$$b.u100")" |tee -a "$(U100_RUN)/fit.txt";done

u100-score: $(BUILD_DIR)/u100_codec $(BUILD_DIR)/u100_cold
	@$(MAKE) -s j100-score J100_RUN="$(U100_RUN)"

$(BUILD_DIR)/v100_test: tests/v100_test.ll $(BUILD_DIR)/u100.o
	@$(OPT) $(OPT_FLAGS) $< |$(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(BUILD_DIR)/u100.o $(LINK_FLAGS) -o "$@"

V100_RUN ?= $(U100_DIR)/color
.PHONY: test-v100
test-v100: $(BUILD_DIR)/u100_codec $(BUILD_DIR)/u100_cold $(BUILD_DIR)/v100_test check-lang
	@set -euo pipefail;export LC_ALL=C;media="$(abspath $(MEDIA))";tmp=$$(mktemp -d "$(BUILD_DIR)/v100.XXXXXX");trap 'rm -rf "$$tmp"' EXIT; \
	"$(BUILD_DIR)/v100_test";echo "PASS all 256 predictions at every native coordinate, constant fields and anchored responses"; \
	coder="$(BUILD_DIR)/u100_cold";reject() { local rc=0;"$$@" >"$$tmp/output" || rc=$$?;test "$$rc" = 31;test ! -s "$$tmp/output";test ! -e "$$tmp/out.pcm"; }; \
	for c in $(K100_CLIPS);do $(k100_spec);a="$(U100_RUN)/$$f";b="$(V100_RUN)/$$f"; \
	  len=$$(wc -c <"$$a.raw");size=$$(wc -c <"$$b.raw");test "$$((size-len))" = 11910; \
	  head -c "$$len" "$$b.raw"|cmp - "$$a.raw";cmp "$$b.raw" "$$b.expanded";cmp "$$b.pcm" "$$a.pcm"; \
	  "$<" "$$a.raw" "$$media/$$c.gbr" calibrate |cmp - "$$b.raw";"$$coder" pack "$$b.raw" |cmp - "$$b.u100"; \
	  head -c $$((size-1)) "$$b.raw" >"$$tmp/bad";reject "$<" "$$tmp/bad" "$$tmp/out.pcm";reject "$$coder" pack "$$tmp/bad"; \
	  cp "$$b.raw" "$$tmp/bad";printf 'X' >>"$$tmp/bad";reject "$<" "$$tmp/bad" "$$tmp/out.pcm"; \
	  for i in 32 97 162;do cp "$$b.raw" "$$tmp/bad";printf '\001'|dd of="$$tmp/bad" bs=1 seek=$$((len+11520+2*i)) conv=notrunc 2>/dev/null;reject "$<" "$$tmp/bad" "$$tmp/out.pcm";done; \
	  cp "$$b.raw" "$$tmp/bad";printf '\377\177'|dd of="$$tmp/bad" bs=1 seek=$$((size-2)) conv=notrunc 2>/dev/null;reject "$<" "$$tmp/bad" "$$tmp/out.pcm"; \
	  reject "$<" "$$b.raw" /dev/null calibrate;reject "$<" "$$a.raw" /dev/null calibrate; \
	  echo "PASS $$c exact calibration, joint prefix, PCM, malformed length, bounds and pins";done

.PHONY: test-u100
test-u100: $(BUILD_DIR)/u100_codec $(BUILD_DIR)/u100_cold check-lang
	@export LC_ALL=C;media="$(abspath $(MEDIA))";tmp=$$(mktemp -d "$(BUILD_DIR)/u100.XXXXXX");trap 'rm -rf "$$tmp"' EXIT; \
	coder="$(BUILD_DIR)/u100_cold";reject() { local rc=0;"$$@" >"$$tmp/output" || rc=$$?;test "$$rc" = 31;test ! -s "$$tmp/output";test ! -e "$$tmp/out.pcm"; }; \
	for c in $(K100_CLIPS);do $(k100_spec);a="$(U100_INPUT)/$$f.j100";b="$(U100_RUN)/$$f"; \
	  len=$$(wc -c <"$$a");size=$$(wc -c <"$$b.u100");test "$$((size*3))" -le "$$((n*1250))"; \
	  cmp "$$b.raw" "$$b.expanded";head -c "$$len" "$$b.raw"|cmp - "$$a"; \
	  "$<" "$$a" "$$media/$$c.gbr" fit |cmp - "$$b.raw";"$$coder" pack "$$b.raw" |cmp - "$$b.u100"; \
	  od -An -v -tu1 -j"$$len" "$$b.raw" |awk -v n="$$n" -v c="$$c" '{for(i=1;i<=NF;i++){if($$i>0)active[int(k/142)]=1;k++}} \
	     END{if(k!=n*142)exit 1;print "PASS",c,"replay, active responses",length(active),"of",n}'; \
	  head -c $$((size-1)) "$$b.u100" >"$$tmp/bad";reject "$$coder" unpack "$$tmp/bad"; \
	  cp "$$b.u100" "$$tmp/bad";printf 'X' >>"$$tmp/bad";reject "$$coder" unpack "$$tmp/bad"; \
	  cp "$$b.u100" "$$tmp/bad";printf 'bad!'|dd of="$$tmp/bad" bs=1 seek=90 conv=notrunc 2>/dev/null;reject "$$coder" unpack "$$tmp/bad"; \
	  head -c $$((len-1)) "$$a" >"$$tmp/bad";reject "$<" "$$tmp/bad" "$$tmp/out.pcm"; \
	  cp "$$b.raw" "$$tmp/bad";printf '\002' |dd of="$$tmp/bad" bs=1 seek=$$((len+8)) conv=notrunc 2>/dev/null;reject "$<" "$$tmp/bad" "$$tmp/out.pcm"; \
	  cp "$$b.raw" "$$tmp/bad";printf 'X' >>"$$tmp/bad";reject "$<" "$$tmp/bad" "$$tmp/out.pcm";reject "$$coder" pack "$$tmp/bad"; \
	  reject "$<" "$$a" /dev/null fit; \
	done; \
	head -c 166926 /dev/urandom >"$$tmp/random";reject "$$coder" pack "$$tmp/random";echo "PASS damaged fields, early EOF, excess bytes and full coder capacity"; \
	{ echo 'module {';sed -n '/^  func.func private @basis(/,/^  }/p' tests/field100.mlir;sed '1,/^module {/d;$$d' tests/u100.mlir;sed '1,/^module {/d;$$d' tests/v100.mlir;sed '1,/^module {/d' tests/r100.mlir; } | \
	  $(MLIR_OPT) --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir >"$$tmp/kernel.ll"; \
	{ cat tests/field100_io.ll tests/j100_common.ll;sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat tests/u100_codec.ll; } >"$$tmp/codec.ll"; \
	{ cat tests/field100_io.ll;sed -n '1,/^define i32 @rc_dec_bypass(/ { /^define i32 @rc_dec_bypass(/!p; }; /^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll; \
	sed 's/142634/305280/g;/^define internal void @verify_inner/,$$d' tests/q100.ll;cat tests/u100_cold.ll; } >"$$tmp/cold.ll"; \
	for triple in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu riscv64-unknown-linux-gnu;do \
	  for source in "$$tmp"/*.ll;do \
	    $(OPT) -mtriple=$$triple -passes="default<O3>" "$$source" | $(LLC) -O3 -mtriple=$$triple -relocation-model=pic -filetype=obj -o "$$tmp/test.o";test -s "$$tmp/test.o"; \
	  done;echo "PASS U100 native objects for $$triple";done

# A0861. A prefix of the shared activation bank makes one entire
# candidate stream. Measure actual coded lengths before full replay.
R100_DIR ?= $(U100_DIR)/sparse
R100_BASE ?= $(U100_DIR)/verified
R100_BEST ?= $(U100_DIR)/decision
.PHONY: r100-fit r100-score r100-select test-r100
r100-fit: $(BUILD_DIR)/u100_codec $(BUILD_DIR)/u100_cold
	@media="$(abspath $(MEDIA))";root="$(R100_DIR)";mkdir "$$root"1 "$$root"2 "$$root"3 "$$root"4 "$$root"5; \
	for c in $(K100_CLIPS);do $(k100_spec);a="$(V100_RUN)/$$f.raw";all="$${root}5/$$f.raw"; \
	  "$<" "$$a" "$$media/$$c.gbr" refine >"$$all";base=$$(wc -c <"$$a");test "$$(wc -c <"$$all")" -eq "$$((base+126000))"; \
	  for rank in 1 2 3 4 5;do b="$$root$$rank/$$f"; \
	    if ((rank<5));then head -c $$((base+rank*25200)) "$$all" >"$$b.raw";fi; \
	    rc=0;"$(BUILD_DIR)/u100_cold" pack "$$b.raw" >"$$b.u100" || rc=$$?; \
	    if ((rc));then test "$$rc" = 31;test ! -s "$$b.u100";echo "$$c rank $$rank exceeds budget";continue;fi; \
	    "$(BUILD_DIR)/u100_cold" unpack "$$b.u100" | cmp - "$$b.raw"; \
	    echo "$$c rank $$rank bytes $$(wc -c <"$$b.u100")";done;done
r100-score: $(BUILD_DIR)/u100_codec $(BUILD_DIR)/u100_cold
	@media="$(abspath $(MEDIA))";for rank in 1 2 3 4 5;do d="$(R100_DIR)$$rank";for c in $(K100_CLIPS);do $(k100_spec);test -f "$$d/$$f.u100"; \
	  if test -s "$$d/$$f.u100";then $(MAKE) -s j100-score J100_RUN="$$d" K100_CLIPS="$$c";fi;done;done

# Always compare to the same incumbent. A candidate with a lower mean
# in any of the five metrics is ineligible. Ties favor the earlier rank.
r100-select: $(BUILD_DIR)/j100_pick $(BUILD_DIR)/u100_cold
	@export LC_ALL=C;media="$(abspath $(MEDIA))";out="$(R100_BEST)";base="$(R100_BASE)";mkdir "$$out"; \
	record() { local size;size=$$(wc -c <"$$1");test "$$size" -gt 0;test "$$((size*3))" -le "$$((1250*n))"; \
	  awk -v c="$$c" -v n="$$n" -v ch="$$ch" -v size="$$size" '$$1==c{if(NF!=10||$$2!=100||$$4!=n||$$10!=size||(($$9=="NA")!=(ch==0)))exit 1;print $$5,$$6,$$7,$$8,(ch?$$9:0);seen++}END{if(seen!=1)exit 1}' "$$2"; }; \
	for c in $(K100_CLIPS);do $(k100_spec);orig="";for ext in q100 u100 j100 t100;do if test -s "$$base/$$f.$$ext";then \
	  test -z "$$orig";orig="$$base/$$f.$$ext";fi;done;test -n "$$orig"; \
	  initial=$$(record "$$orig" "$$base/delivery.tsv");best="$$initial";idx=0;stream="$$orig"; \
	  for rank in 1 2 3 4 5;do d="$(R100_DIR)$$rank";b="$$d/$$f";test -f "$$b.u100"; \
	    if ! test -s "$$b.u100";then rc=0;"$(BUILD_DIR)/u100_cold" pack "$$b.raw" >/dev/null || rc=$$?;test "$$rc" = 31;continue;fi; \
	    "$(BUILD_DIR)/u100_cold" unpack "$$b.u100"|cmp - "$$b.raw";cmp "$$b.raw" "$$b.expanded"; \
	    trial=$$(record "$$b.u100" "$$d/results.tsv");printf '%s\n' "$$initial" "$$best" "$$trial" >"$$out/$$f.pairs"; \
	    id=$$("$<" "$$out/$$f.pairs");if test "$$id" = 2;then best="$$trial";idx=$$rank;stream="$$b.u100";fi;done; \
	  cp "$$stream" "$$out/";echo "$$c $$idx" |tee -a "$$out/choices.txt";done

$(BUILD_DIR)/r100_test: tests/r100_test.ll $(BUILD_DIR)/u100.o
	@$(OPT) $(OPT_FLAGS) $< |$(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(BUILD_DIR)/u100.o $(LINK_FLAGS) -o "$@"

test-r100: $(BUILD_DIR)/u100_codec $(BUILD_DIR)/u100_cold $(BUILD_DIR)/r100_test check-lang
	@export LC_ALL=C;media="$(abspath $(MEDIA))";tmp=$$(mktemp -d "$(BUILD_DIR)/r100.XXXXXX");trap 'rm -rf "$$tmp"' EXIT; \
	"$(BUILD_DIR)/r100_test";echo "PASS shared signed 4K response with independent knot values"; \
	coder="$(BUILD_DIR)/u100_cold";reject() { local rc=0;"$$@" >"$$tmp/output" || rc=$$?;test "$$rc" = 31;test ! -s "$$tmp/output";test ! -e "$$tmp/out.pcm"; }; \
	for c in $(K100_CLIPS);do $(k100_spec);a="$(V100_RUN)/$$f";len=$$(wc -c <"$$a.raw");all="$(R100_DIR)5/$$f.raw"; \
	  "$<" "$$a.raw" "$$media/$$c.gbr" refine |cmp - "$$all";head -c "$$len" "$$all"|cmp - "$$a.raw"; \
	  reject "$<" "$$all" /dev/null refine;reject "$<" "$(U100_RUN)/$$f.raw" /dev/null refine; \
	  for rank in 1 2 3 4 5;do b="$(R100_DIR)$$rank/$$f";length=$$((len+25200*rank));head -c "$$length" "$$all"|cmp - "$$b.raw"; \
	    head -c $$((length-1)) "$$all" >"$$tmp/bad";reject "$<" "$$tmp/bad" "$$tmp/out.pcm";reject "$$coder" pack "$$tmp/bad"; \
	    cp "$$b.raw" "$$tmp/bad";printf 'X' >>"$$tmp/bad";reject "$<" "$$tmp/bad" "$$tmp/out.pcm";reject "$$coder" pack "$$tmp/bad"; \
	    cp "$$b.raw" "$$tmp/bad";printf '\200' |dd of="$$tmp/bad" bs=1 seek=$$((length-25200)) conv=notrunc 2>/dev/null;reject "$<" "$$tmp/bad" "$$tmp/out.pcm"; \
	    if test "$$w" = 1920x1080;then for offset in 1080 4080;do cp "$$b.raw" "$$tmp/bad";printf '\001' |dd of="$$tmp/bad" bs=1 seek=$$((len+offset)) conv=notrunc 2>/dev/null;reject "$<" "$$tmp/bad" "$$tmp/out.pcm";done;fi; \
	    test -f "$$b.u100";if ! test -s "$$b.u100";then reject "$$coder" pack "$$b.raw";echo "PASS $$c rejects rank $$rank above cap";continue;fi; \
	    "$$coder" pack "$$b.raw"|cmp - "$$b.u100";"$$coder" unpack "$$b.u100"|cmp - "$$b.raw"; \
	    cmp "$$b.expanded" "$$b.raw";cmp "$$b.pcm" "$$a.pcm";test "$$(wc -l <"$$b.psnr")" -eq "$$n"; \
	    echo "PASS $$c rank $$rank exact prefix, PCM, length and canonical replay";done;done

R100_REPLAY ?= $(U100_DIR)/ranked
.PHONY: r100-replay
r100-replay:
	@$(MAKE) -s q100-score Q100_IN="$(R100_BEST)" Q100_OUT="$(R100_REPLAY)"
	@export LC_ALL=C;media="$(abspath $(MEDIA))";out="$(R100_REPLAY)";pick="$(R100_BEST)"; \
	for c in $(K100_CLIPS);do $(k100_spec);rank=$$(awk -v c="$$c" '$$1==c{print $$2;count++}END{if(count!=1)exit 1}' "$$pick/choices.txt"); \
	  case "$$rank" in 0) d="$(R100_BASE)";report="$$d/delivery.tsv";;1|2|3|4|5) d="$(R100_DIR)$$rank";report="$$d/results.tsv";;*) exit 1;;esac; \
	  a="$$d/$$f";b="$$out/$$f"; \
	  cmp <(awk -v c="$$c" '$$1==c' "$$report") <(awk -v c="$$c" '$$1==c' "$$out/delivery.tsv"); \
	  cmp "$$a.pcm" "$$b.pcm";cmp "$$a.psnr" "$$b.psnr";cmp "$$a.ssim" "$$b.ssim"; \
	  cmp <(grep -E '"(frameNum|vmaf|neg)":' "$$a.json") <(grep -E '"(frameNum|vmaf|neg)":' "$$b.json"); \
	  echo "PASS $$c choice $$rank actual rate, every frame and native PCM";done

# A0729. Pin the native Mac wire digests independently of the archive
# manifest. Check the second host's decoded tensors and packed bytes.
ENTROPY_FIXTURES ?= $(BUILD_DIR)/AAA100Field/streams
$(BUILD_DIR)/q100_oracle.o: tests/q100_oracle.ll $(BUILD_DIR)/native.flags
	@$(OPT) $(OPT_FLAGS) $< | $(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/q100_ref: tests/q100.ll tests/field100_io.ll src/llvm/bitstream.ll $(BUILD_DIR)/q100_oracle.o
	@{ cat tests/field100_io.ll;sed -n '1,/^define i32 @rc_dec_bypass(/ { /^define i32 @rc_dec_bypass(/!p; }; /^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat $<; } | \
	  $(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(BUILD_DIR)/q100_oracle.o $(LINK_FLAGS) -o "$@"

$(BUILD_DIR)/u100_ref: tests/u100_cold.ll tests/q100.ll tests/field100_io.ll src/llvm/bitstream.ll $(BUILD_DIR)/q100_oracle.o
	@{ cat tests/field100_io.ll;sed -n '1,/^define i32 @rc_dec_bypass(/ { /^define i32 @rc_dec_bypass(/!p; }; /^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll; \
	  sed 's/142634/305280/g;/^define internal void @verify_inner/,$$d' tests/q100.ll;cat $<; } |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o"; \
	  $(LINKER) "$@.o" $(BUILD_DIR)/q100_oracle.o $(LINK_FLAGS) -o "$@"

.PHONY: test-entropy-host
test-entropy-host: $(BUILD_DIR)/q100_ref $(BUILD_DIR)/u100_ref check-lang
	@d="$(ENTROPY_FIXTURES)";t=$$(mktemp -d "$(BUILD_DIR)/host.XXXXXX");trap 'rm -rf "$$t"' EXIT; \
	hash() { shasum -a 256 <"$$1" |cut -d' ' -f1; }; \
	check() { local file="$$d/$$1" coder="$(BUILD_DIR)/$$2";args=();if test "$$2" = q100_ref;then args+=("$$t/model");fi; \
	  test "$$(hash "$$file")" = "$$3";"$$coder" unpack "$$file" $${args[@]+"$${args[@]}"} >"$$t/raw"; \
	  test "$$(hash "$$t/raw")" = "$$4";if test "$$2" = q100_ref;then test "$$(hash "$$t/model")" = db6a021a1043be67cc130d3cea13ce7a4081047e338eb9fe2a4daad64fe0a749;fi; \
	  "$$coder" pack "$$t/raw" $${args[@]+"$${args[@]}"} >"$$t/new";cmp "$$file" "$$t/new";test "$$(hash "$$t/new")" = "$$3"; \
	  head -c $$(($$(wc -c <"$$file")-1)) "$$file" >"$$t/bad";rc=0;rm -f "$$t/model"; \
	  "$$coder" unpack "$$t/bad" $${args[@]+"$${args[@]}"} >"$$t/garbage" || rc=$$?;test "$$rc" = 31;test ! -s "$$t/garbage";test ! -e "$$t/model";echo "PASS $$1 $$3"; }; \
	check sample-10s-2160p_100.u100 u100_ref 0b9638630b9951ccc323d03aac935be2eaa1f73d0af25ad33cee79df75fba9fb 810ab4d5f8fc0d1f00d640fb329054e573956d3c555a40b3ffd35da74788a7c8; \
	check sample-10s_100.u100 u100_ref 22d990bf09a422162887e4da82fd07915d9b00bfe26688dbb1bf57892bcdc8b2 8cb5253d5bc471e449dac82d7310165383bcd2893b6b68b40a35e6e983deac7b; \
	check Big_Buck_Bunny_1080_10s_5MB_100.q100 q100_ref d1658f5ddec0e750c5a299549690c1888b432612a73669adb4c5b0c9a170b89c 62902fcd59a0e221f2f4e3a28fa679cb7ee9488d5e0c392f23e36eec81df9eac

# A0982. Use native captures from complete decodes, never scale a frame.
$(BUILD_DIR)/time_pair: tests/time_pair.ll tests/field100_io.ll
	@mkdir -p $(BUILD_DIR);cat tests/field100_io.ll $< | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	  $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

PAIR_NATIVE ?= $(BUILD_DIR)/AAA100Native
PAIR_FIELD ?= $(BUILD_DIR)/AAA100Field
.PHONY: native-time-pairs test-time-pairs
native-time-pairs: $(BUILD_DIR)/time_pair
	@export LC_ALL=C;t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	for dir in "$(PAIR_NATIVE)" "$(PAIR_FIELD)";do (cd "$$dir";shasum -a 256 -c SHA256SUMS >/dev/null);done; \
	printf 'clip frames model total stable false strong missed reversed absolute_error\n'; \
	for c in video sample-10s sample-10s-2160p;do h=1080;w=1920;pair=150:159;prefix="$(PAIR_NATIVE)/frames/$$c.";suffix=.159; \
	  if test "$$c" = sample-10s-2160p;then h=2160;w=3840;pair=150:278;prefix="$(PAIR_FIELD)/frames/";suffix=278;fi; \
	  for model in reference before after;do for j in 0 1;do file="$$prefix$$model.png";if ((j));then \
	    if ((h==1080));then file="$(PAIR_NATIVE)/frames/$$c$$suffix.$$model.png";else file="$$prefix$$model$$suffix.png";fi;fi; \
	    test "$$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,pix_fmt -of csv=p=0 "$$file")" = "$$w,$$h,rgb24"; \
	    ffmpeg -nostdin -v error -y -i "$$file" -pix_fmt gbrp -f rawvideo "$$t/$$model$$j";done; \
	    row=$$("$<" "$$h" "$$t/reference0" "$$t/reference1" "$$t/$${model}0" "$$t/$${model}1");echo "$$c $$pair $$model $$row";done;done

test-time-pairs: $(BUILD_DIR)/time_pair
	@t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	for name in a b c d;do head -c 6220800 /dev/zero >"$$t/$$name";done; \
	printf '\000\000\377\100'|dd of="$$t/a" conv=notrunc 2>/dev/null;printf '\003\040\337\137'|dd of="$$t/b" conv=notrunc 2>/dev/null; \
	printf '\040\003\040\037'|dd of="$$t/d" conv=notrunc 2>/dev/null; \
	pair() { "$<" "$$1" "$$t/a" "$$t/b" "$$t/c" "$$t/d"; }; \
	test "$$(pair 1080)" = "6220800 6220797 1 2 1 1 122"; \
	reject() { local rc=0;pair "$$1" >"$$t/out" || rc=$$?;test "$$rc" = 31;test ! -s "$$t/out"; }; \
	reject 720;reject 2160;printf X >>"$$t/d";reject 1080;echo "PASS temporal polarity, thresholds, dimensions and exact native lengths"

# A0984. Test only. Expand the audible outputs of the actual joint
# symbols independently of MLIR, retaining the exact original cadence.
$(BUILD_DIR)/pcm_oracle: tests/j100_pcm_oracle.ll tests/field100_io.ll tests/j100_common.ll src/llvm/bitstream.ll
	@mkdir -p $(BUILD_DIR);{ cat tests/field100_io.ll;sed '/^declare void @joint_unpack/d' tests/j100_common.ll; \
	  sed -n '/^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll;cat $<; } | $(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o"; \
	  $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

$(BUILD_DIR)/quiet_pcm: tests/quiet_pcm.ll tests/field100_io.ll
	@mkdir -p $(BUILD_DIR);cat tests/field100_io.ll $< | $(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o"; \
	  $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

QUIET_RUN ?= $(BUILD_DIR)/quiet100
QUIET_MEDIA ?= $(BUILD_DIR)/native
QUIET_INPUT ?= $(PAIR_FIELD)
QUIET_ARCHIVE ?= $(BUILD_DIR)/logs598/final/routed
.PHONY: quiet-review test-quiet-pcm quiet-history
quiet-review: $(BUILD_DIR)/pcm_oracle $(BUILD_DIR)/u100_ref $(BUILD_DIR)/pcm_score $(BUILD_DIR)/quiet_pcm
	@export LC_ALL=C;dir="$(QUIET_INPUT)";out="$(QUIET_RUN)";(cd "$$dir";shasum -a 256 -c SHA256SUMS >/dev/null);mkdir "$$out"; \
	for c in video sample-10s sample-10s-2160p;do f="$$dir/streams/$${c}_100";p="$$out/$$c";ch=2;len=124326; \
	  case "$$c" in video) n=480000;;sample-10s) n=450526;len=124344;;sample-10s-2160p) n=441000;ch=1;;esac; \
	  if test -f "$$f.u100";then "$(BUILD_DIR)/u100_ref" unpack "$$f.u100" >"$$p.raw";head -c "$$len" "$$p.raw" >"$$p.j100";else cp "$$f.j100" "$$p.j100";fi; \
	  "$<" "$$p.j100" >"$$p.pcm";src="$(QUIET_MEDIA)/$$c.pcm"; \
	  score=$$("$(BUILD_DIR)/pcm_score" "$$src" "$$p.pcm" "$$((2*ch*n))" "$$ch"|cut -f1); \
	  awk -v c="$$c" -v x="$$score" '$$1==c{d=x-$$9;if(d< -0.001||d>0.001||$$2!=100||$$3>100||++seen>1)exit 1;print c,"oracle",x,"archived",$$9}END{if(!seen)exit 1}' "$$dir/scores/after.tsv"; \
	  "$(BUILD_DIR)/quiet_pcm" "$$src" "$$p.pcm" "$$n" >"$$p.stats";$(quiet_report);done

# Aggregate by reference power alone, apart from the separately reported
# digital zeros. Output energy and error use original signed PCM units.
define quiet_report
awk -v n="$$n" -v ch="$$ch" -v c="$$c" 'NF!=6||$$1>=ch||$$2!=count[$$1]{exit 1} \
  {i=$$1;count[i]+=$$3;if(!$$4){s[i]+=$$3;leak[i]+=$$5}else if($$4*10000<1073741824*$$3){q[i]+=$$3;power[i]+=$$4;err[i]+=$$6}} \
  END{for(i=0;i<ch;i++){if(count[i]!=n)exit 1;print c,i,"silent_samples",s[i]+0,"leak_rms",(s[i]?sqrt(leak[i]/s[i]):"NA"),"quiet_samples",q[i]+0,"source_rms",(q[i]?sqrt(power[i]/q[i]):"NA"),"error_rms",(q[i]?sqrt(err[i]/q[i]):"NA")}}' "$$p.stats"
endef

quiet-history: $(BUILD_DIR)/quiet_pcm
	@export LC_ALL=C;d="$(QUIET_ARCHIVE)";t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	test "$$(shasum -a 256 <"$$d/build/aaa10_weights.bin"|cut -d" " -f1)" = 4bb132b5c8efefb7088593cbc52584b3cfbdd7f6303ed7f1fc58b5bb71d46a1e; \
	for rate in 100 250 3000 10000;do test -f "$$d/Big_Buck_Bunny_1080_10s_5MB_$$rate.pcm";test ! -s "$$d/Big_Buck_Bunny_1080_10s_5MB_$$rate.pcm"; \
	  for c in video sample-10s sample-10s-2160p;do p="$$t/$$c";ch=2;case "$$c" in video) n=480000;;sample-10s) n=450526;;sample-10s-2160p) n=441000;ch=1;;esac; \
	    "$<" "$(QUIET_MEDIA)/$$c.pcm" "$$d/$${c}_$$rate.pcm" "$$n" >"$$p.stats";c="$$c/$$rate";$(quiet_report);done;done

test-quiet-pcm: $(BUILD_DIR)/quiet_pcm $(BUILD_DIR)/pcm_oracle
	@t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT;head -c 1802104 /dev/zero >"$$t/a";cp "$$t/a" "$$t/b"; \
	printf '\000\200\377\177' |dd of="$$t/b" bs=1 seek=1802100 conv=notrunc 2>/dev/null; \
	"$<" "$$t/a" "$$t/b" 450526 |awk '$$2==449820{if($$3!=706||$$4!=0||$$5!=($$1?1073676289:1073741824)||$$6!=$$5)exit 1;k++} END{if(k!=2||NR!=206)exit 1}'; \
	"$<" "$$t/b" "$$t/b" 450526 |awk '$$4!=$$5||$$6{exit 1}'; \
	reject() { local rc=0;"$$@" >"$$t/report" || rc=$$?;test "$$rc" = 31;test ! -s "$$t/report"; }; \
	reject "$<" "$$t/a" "$$t/b" 480000;reject "$<" "$$t/a" "$$t/b" 441000;reject "$<" "$$t/a" "$$t/b" 0; \
	cp "$(QUIET_INPUT)/streams/video_100.j100" "$$t/wire";printf '\000\000'|dd of="$$t/wire" bs=1 seek=500 conv=notrunc 2>/dev/null; \
	reject "$(BUILD_DIR)/pcm_oracle" "$$t/wire";echo "PASS signed rails, stereo tail, identity, length and invalid joint input"

# A0989. Bind the review to the native captures in the two archives.
$(BUILD_DIR)/flat_rgb: tests/flat_rgb.ll tests/field100_io.ll
	@mkdir -p $(BUILD_DIR);cat tests/field100_io.ll $< | $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o"; \
	  $(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: review-flat-rgb test-flat-rgb
review-flat-rgb: $(BUILD_DIR)/flat_rgb $(BUILD_DIR)/u100_ref
	@export LC_ALL=C;t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	for dir in "$(PAIR_NATIVE)" "$(PAIR_FIELD)";do (cd "$$dir";shasum -a 256 -c SHA256SUMS >/dev/null);done; \
	for f in video_100.j100 Big_Buck_Bunny_1080_10s_5MB_100.q100;do cmp "$(PAIR_NATIVE)/streams/$$f" "$(PAIR_FIELD)/streams/$$f";done; \
	$(BUILD_DIR)/u100_ref unpack "$(PAIR_FIELD)/streams/sample-10s_100.u100" >"$$t/park"; \
	head -c 124344 "$$t/park" | cmp "$(PAIR_NATIVE)/streams/sample-10s_100.j100" -; \
	for ext in psnr ssim;do cmp "$(PAIR_NATIVE)/scores/after/sample-10s_100.$$ext" "$(PAIR_FIELD)/scores/after/sample-10s_100.$$ext";done; \
	for dir in "$(PAIR_NATIVE)" "$(PAIR_FIELD)";do sed '/^[[:space:]]*"fps":/d' "$$dir/scores/after/sample-10s_100.json" >"$$t/trace"; \
	  if test -e "$$t/base";then cmp "$$t/base" "$$t/trace";else mv "$$t/trace" "$$t/base";fi;done; \
	printf 'clip frame tiles detailed solid lost lost_abs_error total_abs_error\n'; \
	for c in video sample-10s Big_Buck_Bunny_1080_10s_5MB sample-10s-2160p;do \
	  h=1080;w=1920;frames="150 159";if test "$$c" = Big_Buck_Bunny_1080_10s_5MB;then frames=150;fi; \
	  if test "$$c" = sample-10s-2160p;then h=2160;w=3840;frames="150 278";fi; \
	  for f in $$frames;do for m in reference after;do \
	    tag=;if test "$$f" != 150;then tag=".$$f";fi;file="$(PAIR_NATIVE)/frames/$$c$$tag.$$m.png"; \
	    if ((h==2160));then file="$(PAIR_FIELD)/frames/$$m$${tag#.}.png";fi; \
	    test "$$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,pix_fmt -of csv=p=0 "$$file")" = "$$w,$$h,rgb24"; \
	    ffmpeg -nostdin -v error -y -i "$$file" -pix_fmt gbrp -f rawvideo "$$t/$$m";done; \
	    row=$$("$<" "$$h" "$$t/reference" "$$t/after");echo "$$c $$f $$row";done;done

test-flat-rgb: $(BUILD_DIR)/flat_rgb
	@t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	head -c 6220800 /dev/zero >"$$t/ref";cp "$$t/ref" "$$t/out"; \
	printf '\037\040'|dd of="$$t/ref" bs=1 seek=3 conv=notrunc 2>/dev/null; \
	printf '\377'|dd of="$$t/ref" bs=1 seek=6220799 conv=notrunc 2>/dev/null; \
	printf '\001'|dd of="$$t/out" bs=1 seek=2073604 conv=notrunc 2>/dev/null; \
	test "$$("$<" 1080 "$$t/ref" "$$t/ref")" = "129600 2 129597 0 0 0"; \
	test "$$("$<" 1080 "$$t/ref" "$$t/out")" = "129600 2 129599 1 255 319"; \
	reject() { local rc=0;"$<" "$$1" "$$t/ref" "$$t/out" >"$$t/log" || rc=$$?;test "$$rc" = 31;test ! -s "$$t/log"; }; \
	reject 720;reject 2160;printf Z >>"$$t/out";reject 1080;echo "PASS native tile boundaries, channel isolation, exact size and range"

# A0436. Share the exact Q100 traversal and spline interpretation.
$(BUILD_DIR)/e100 $(BUILD_DIR)/e100_check: tests/e100.ll tests/e100_check.ll tests/e100_count.ll tests/e100_probe.ll tests/q100.ll tests/q100_oracle.ll tests/field100_io.ll src/llvm/bitstream.ll
	@mkdir -p $(BUILD_DIR);{ cat tests/field100_io.ll; \
	  sed -n '1,/^define i32 @rc_dec_bypass(/ { /^define i32 @rc_dec_bypass(/!p; }; /^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll; \
	  sed '/^declare i32 @q100_kan/d;s/@q100_kan/@adaptive/g;s/142634/16777216/g;s/126250/16777229/g;/^define internal void @verify_inner/,$$d' tests/q100.ll; \
	  sed -n '/^define internal i32 @spline/,$$p' tests/q100_oracle.ll;cat tests/e100_count.ll tests/e100_probe.ll;if test "$(@F)" = e100_check;then sed '/^define i32 @main/,$$d' $<;cat tests/e100_check.ll;else cat $<;fi; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

E100_FIELD ?= $(BUILD_DIR)/AAA100Field
E100_HISTORY ?= $(BUILD_DIR)/evidence/control
E100_OUT ?= $(BUILD_DIR)/e100-run
E100_MODES ?= control pack count choose
.PHONY: e100-measure
e100-measure: $(BUILD_DIR)/e100 $(BUILD_DIR)/q100_ref $(BUILD_DIR)/u100_ref
	@export LC_ALL=C;dir="$(E100_FIELD)";old="$(E100_HISTORY)";out="$(E100_OUT)";mkdir "$$out"; \
	(cd "$$dir";shasum -a 256 -c SHA256SUMS >/dev/null); \
	(cd "$$old";test "$$(shasum -a 256 <outputs.sha256|cut -d' ' -f1)" = 98032818c476205b1b0b722b4c8bee0c2682fe20bed8d5fa1ff90a5cf4238169; \
	  shasum -a 256 -c outputs.sha256 >/dev/null;test "$$(shasum -a 256 <build/aaa10_weights.bin|cut -d' ' -f1)" = 4bb132b5c8efefb7088593cbc52584b3cfbdd7f6303ed7f1fc58b5bb71d46a1e); \
	printf 'set clip target original expanded mode bytes\n'; \
	measure() { local src="$$1" raw="$$2" m coded;for m in $(E100_MODES);do coded="$$out/$$group.$${c}_$$rate.$$m"; \
	  "$<" "$$m" "$$raw" >"$$coded";"$<" unpack "$$coded" | cmp "$$raw" -; \
	  if test "$$group" = current && test "$$m" = control && test "$$c" != video;then \
	    n=$$(wc -c <"$$src");test "$$n" = "$$(wc -c <"$$coded")"; \
	    dd if="$$src" bs=1 skip=8 count=$$((n-12)) 2>/dev/null >"$$out/ref"; \
	    dd if="$$coded" bs=1 skip=8 count=$$((n-12)) 2>/dev/null|cmp "$$out/ref" -;fi; \
	  printf '%s %s %s %d %d %s %d\n' "$$group" "$$c" "$$rate" "$$(wc -c <"$$src")" "$$(wc -c <"$$raw")" "$$m" "$$(wc -c <"$$coded")";done; }; \
	clips="Big_Buck_Bunny_1080_10s_5MB sample-10s sample-10s-2160p video";rate=100;group=current; \
	for c in $$clips;do p="$$dir/streams/$${c}_100";raw="$$out/$$c.exp";case "$$c" in \
	  Big*) src="$$p.q100";"$(BUILD_DIR)/q100_ref" unpack "$$src" "$$out/model" >"$$out/k"; \
	    test "$$(shasum -a 256 <"$$out/model"|cut -d' ' -f1)" = db6a021a1043be67cc130d3cea13ce7a4081047e338eb9fe2a4daad64fe0a749; \
	    cat "$$out/k" "$$out/model" >"$$raw";; \
	  video) src="$$p.j100";cp "$$src" "$$raw";; \
	  *) src="$$p.u100";"$(BUILD_DIR)/u100_ref" unpack "$$src" >"$$raw";;esac;measure "$$src" "$$raw";done; \
	group=archive;for rate in 100 250 3000 10000;do for c in $$clips;do f="$$old/$${c}_$$rate.aaa";measure "$$f" "$$f";done;done;rm -f "$$out/ref"

.PHONY: test-e100
test-e100: $(BUILD_DIR)/e100 $(BUILD_DIR)/e100_check
	@$(BUILD_DIR)/e100_check;t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	reject() { local rc=0;"$<" "$$1" "$$t/bad" >"$$t/out" || rc=$$?;test "$$rc" = 31;test ! -s "$$t/out"; }; \
	: >"$$t/bad";reject pack;reject unpack;printf '\000\377\001\376' >"$$t/src"; \
	for mode in control pack count choose;do "$<" "$$mode" "$$t/src" >"$$t/file";"$<" unpack "$$t/file"|cmp - "$$t/src"; \
	  head -c $$(($$(wc -c <"$$t/file")-1)) "$$t/file" >"$$t/bad";reject unpack; \
	  cp "$$t/file" "$$t/bad";printf X >>"$$t/bad";reject unpack; \
	  cp "$$t/file" "$$t/bad";printf X|dd of="$$t/bad" bs=1 seek=8 conv=notrunc 2>/dev/null;reject unpack;done; \
	echo "PASS fractional gradients, rails, identity, corruption and framing"

# A0434. Recover all four accepted stream formats from selected bytes
# alone, then compare them against the measured release digests.
E100_SELECTED ?= $(E100_OUT)
E100_RESTORED ?= $(BUILD_DIR)/e100-restored
.PHONY: e100-restore
e100-restore: $(BUILD_DIR)/e100 $(BUILD_DIR)/q100_ref $(BUILD_DIR)/u100_ref
	@export LC_ALL=C;out="$(E100_RESTORED)";mkdir "$$out";tmp=$$(mktemp -d);trap 'rm -rf "$$tmp"' EXIT; \
	for c in Big_Buck_Bunny_1080_10s_5MB sample-10s sample-10s-2160p video;do \
	  p="$$out/$${c}_100";"$<" unpack "$(E100_SELECTED)/current.$${c}_100.choose" >"$$tmp/raw"; \
	  case "$$c" in Big*) n=$$(wc -c <"$$tmp/raw");test "$$n" -gt 16384; \
	    head -c $$((n-16384)) "$$tmp/raw" >"$$tmp/k";tail -c 16384 "$$tmp/raw" >"$$tmp/model"; \
	    "$(BUILD_DIR)/q100_ref" pack "$$tmp/k" "$$tmp/model" >"$$p.q100";; \
	  video) cp "$$tmp/raw" "$$p.j100";; \
	  *) "$(BUILD_DIR)/u100_ref" pack "$$tmp/raw" >"$$p.u100";;esac;done; \
	(cd "$$out";printf '%s  %s\n' \
	  d1658f5ddec0e750c5a299549690c1888b432612a73669adb4c5b0c9a170b89c Big_Buck_Bunny_1080_10s_5MB_100.q100 \
	  22d990bf09a422162887e4da82fd07915d9b00bfe26688dbb1bf57892bcdc8b2 sample-10s_100.u100 \
	  0b9638630b9951ccc323d03aac935be2eaa1f73d0af25ad33cee79df75fba9fb sample-10s-2160p_100.u100 \
	  b4bbcb6b3e1a7cfe8e14694272f16bd14e5fa964809c36147254619624f1cb25 video_100.j100 | shasum -a 256 --strict -c -)

# A0424. Check progress on zero runs using the exact range primitives.
$(BUILD_DIR)/e100_zero: tests/e100_zero.ll tests/q100.ll tests/field100_io.ll src/llvm/bitstream.ll
	@mkdir -p $(BUILD_DIR);{ cat tests/field100_io.ll; \
	  sed -n '1,/^define i32 @rc_dec_bypass(/ { /^define i32 @rc_dec_bypass(/!p; }; /^define i32 @aaa_checksum32(/,/^}/p' src/llvm/bitstream.ll; \
	  sed -n '/^define internal i1 @progress_bound/,/^}/p' tests/q100.ll;cat $<; } | \
	  $(OPT) $(OPT_FLAGS) | $(LLC) $(LLC_FLAGS) -o "$@.o";$(LINKER) "$@.o" $(LINK_FLAGS) -o "$@"

.PHONY: test-zero-progress
test-zero-progress: $(BUILD_DIR)/e100_zero $(BUILD_DIR)/e100
	@"$<";t=$$(mktemp -d);trap 'rm -rf "$$t"' EXIT; \
	"$<" "$$t/forge";rc=0;"$(BUILD_DIR)/e100" unpack "$$t/forge" >"$$t/raw" || rc=$$?;test "$$rc" = 31;test ! -s "$$t/raw"; \
	for n in 4095 4096 4097 1048576;do head -c $$n /dev/zero >"$$t/in"; \
	  "$(BUILD_DIR)/e100" count "$$t/in" >"$$t/coded"; \
	  "$(BUILD_DIR)/e100" unpack "$$t/coded"|cmp - "$$t/in";done; \
	echo 'PASS exact zero reconstruction on both sides of the progress bound'

$(BUILD_DIR)/w100_edges.o: tests/w100.mlir $(BUILD_DIR)/native.flags
	@$(MLIR_OPT) $< --inline $(MLIR_PASSES) |$(MLIR_TRANSLATE) --mlir-to-llvmir |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@"

$(BUILD_DIR)/w100: tests/w100.ll tests/field100_io.ll $(BUILD_DIR)/w100_edges.o
	@cat tests/field100_io.ll $< |$(OPT) $(OPT_FLAGS) |$(LLC) $(LLC_FLAGS) -o "$@.o"
	@$(LINKER) "$@.o" $(BUILD_DIR)/w100_edges.o $(LINK_FLAGS) -o "$@"

# Offline reproduction from one complete E100 stream per input. The
# receiver needs neither a checkpoint file nor encoder configuration.
W100_MODE ?= fit
W100_DIR ?= $(BUILD_DIR)/w100-run
W100_SCORES ?= $(BUILD_DIR)/w100-scores
W100_INPUTS ?= $(BUILD_DIR)/w100-seeds
W100_BINS = $(BUILD_DIR)/w100 $(BUILD_DIR)/e100 $(BUILD_DIR)/field100_stream $(BUILD_DIR)/u100_codec $(BUILD_DIR)/j100_read

define w100_tools
bin="$(abspath $(BUILD_DIR))";tmp=$$(mktemp -d);trap 'rm -rf "$$tmp"' EXIT; \
split_joint() { \
  "$$bin/e100" unpack "$$1" >"$$tmp/expanded"; \
  "$$bin/w100" split "$$tmp/expanded" "$$tmp/w" >"$$tmp/raw"; \
  tag=$$(head -c 1 "$$tmp/expanded"); }; \
synthesize() { \
  case "$$tag" in \
  U) "$$bin/u100_codec" "$$tmp/raw" "$$1";; \
  J) "$$bin/j100_read" "$$tmp/raw" "$$1";; \
  K) local length=$$(wc -c <"$$tmp/raw");test "$$length" -gt 16384; \
     tail -c 16384 "$$tmp/raw" >"$$tmp/model";head -c $$((length-16384)) "$$tmp/raw" >"$$tmp/k"; \
     "$$bin/field100_stream" "$$tmp/model" "$$tmp/k" "$$1";; \
  *) return 31;;esac; }; \
decode_native() { synthesize "$$f.pcm" | "$$bin/w100" apply "$$tmp/w"; }
endef

.PHONY: w100-decode w100-seeds w100-fit w100-score
w100-decode: $(W100_BINS)
	@$(w100_tools);f="$(W100_PREFIX)";test -n "$$f";test ! -e "$$f.gbr";test ! -e "$$f.pcm"; \
	split_joint "$(W100_STREAM)";decode_native >"$$f.gbr"

w100-seeds: $(W100_BINS)
	@$(w100_tools);out="$(W100_INPUTS)";mkdir "$$out"; \
	for c in $(K100_CLIPS);do f="$$c"_100;split_joint "$(W100_DIR)/$$f.w100"; \
	  { printf %s "$$tag";cat "$$tmp/raw"; } >"$$out/$$f.seed";done

w100-fit: $(W100_BINS)
	@export LC_ALL=C;$(w100_tools);media="$(abspath $(MEDIA))";out="$(abspath $(W100_DIR))";mkdir "$$out"; \
	for c in $(K100_CLIPS);do $(k100_spec);seed="$(W100_INPUTS)/$$f.seed";start=$$SECONDS; \
	  tag=$$(head -c 1 "$$seed");tail -c +2 "$$seed" >"$$tmp/raw"; \
	  rm -f "$$tmp/ref.pcm";synthesize "$$tmp/ref.pcm" >"$$tmp/ref.gbr"; \
	  params=$$(awk -v c="$$c" '$$1==c{if(NF!=7)exit 1;print $$2,$$3,$$4,$$5,$$6,$$7;i++}END{if(i!=1)exit 1}' "$(W100_PLAN)"); \
	  "$$bin/w100" $(W100_MODE) $$(echo "$$w"|tr x ' ') "$$n" $$params "$$media/$$c.gbr" "$$tmp/ref.gbr" >"$$tmp/weights"; \
	  { printf %s "$$tag";cat "$$tmp/weights" "$$tmp/raw"; } >"$$tmp/vector"; \
	  "$$bin/e100" choose "$$tmp/vector" >"$$tmp/wire";bytes=$$(wc -c <"$$tmp/wire");test "$$((bytes*3))" -le "$$((1250*n))"; \
	  "$$bin/e100" unpack "$$tmp/wire"|cmp - "$$tmp/vector";cp "$$tmp/wire" "$$out/$$f.w100"; \
	  echo "$$c $$bytes $$((SECONDS-start))"|tee -a "$$out/fit.txt";done

w100-score: $(W100_BINS) $(BUILD_DIR)/tensor_count $(BUILD_DIR)/pcm_score
	@export LC_ALL=C;$(w100_tools);media="$(abspath $(MEDIA))";d="$(abspath $(W100_DIR))";mkdir "$(W100_SCORES)";cd "$(abspath $(W100_SCORES))"; \
	for c in $(K100_CLIPS);do $(k100_spec);stream="$$d/$$f.w100";bytes=$$(wc -c <"$$stream"); \
	  test "$$((bytes*3))" -le "$$((1250*n))";time0=$$SECONDS;split_joint "$$stream"; \
	  $(score_native_100) \
	done

# The earlier control had no decoder tag. Its published mapping is
# fixed by e100-restore. W100 always reads the tag from the vector.
W100_CONTROL ?= $(BUILD_DIR)/w100-control
.PHONY: w100-control test-w100
w100-control: $(W100_BINS) $(BUILD_DIR)/tensor_count $(BUILD_DIR)/pcm_score
	@export LC_ALL=C;$(w100_tools);media="$(abspath $(MEDIA))";d="$(abspath $(E100_SELECTED))";mkdir "$(W100_CONTROL)";cd "$(abspath $(W100_CONTROL))"; \
	for c in $(K100_CLIPS);do $(k100_spec);stream="$$d/current.$$f.choose";bytes=$$(wc -c <"$$stream"); \
	  test "$$((bytes*3))" -le "$$((1250*n))";time0=$$SECONDS;"$$bin/e100" unpack "$$stream" >"$$tmp/raw";case "$$c" in video) tag=J;; Big*) tag=K;; *) tag=U;;esac; \
	  decode_native() { synthesize "$$f.pcm"; }; \
	  $(score_native_100) \
	done

test-w100: $(W100_BINS) $(BUILD_DIR)/j100_pick check-lang
	@export LC_ALL=C;$(w100_tools);media="$(abspath $(MEDIA))";d="$(abspath $(W100_DIR))";scores="$(W100_SCORES)";control="$(W100_CONTROL)"; \
	reject() { local rc=0;"$$@" >"$$tmp/output" || rc=$$?;test "$$rc" = 31;test ! -s "$$tmp/output"; }; \
	for c in $(K100_CLIPS);do $(k100_spec);stream="$$d/$$f.w100";bytes=$$(wc -c <"$$stream"); \
	  test "$$((bytes*3))" -le "$$((1250*n))";split_joint "$$stream"; \
	  { printf %s "$$tag";cat "$$tmp/w" "$$tmp/raw"; } | cmp - "$$tmp/expanded"; \
	  "$$bin/e100" choose "$$tmp/expanded"|cmp - "$$stream"; \
	  cmp "$$scores/$$f.pcm" "$$control/$$f.pcm"; \
	  awk -v c="$$c" -v n="$$n" -v size="$$bytes" -v ch="$$ch" '$$1==c {if(NF!=10||$$2!=100||$$4!=n||(($$9=="NA")!=(ch==0)))exit 1; \
	    if(FNR==NR){if(a++)exit 1;v=$$5;g=$$6;print $$5,$$6,$$7,$$8,(ch?$$9:0);print $$5,$$6,$$7,$$8,(ch?$$9:0)} \
	    else{if(b++||$$10!=size||$$5<=v||$$6<=g)exit 1;print $$5,$$6,$$7,$$8,(ch?$$9:0)}}END{if(a!=1||b!=1)exit 1}' \
	    "$$control/results.tsv" "$$scores/results.tsv" >"$$tmp/scores"; \
	  test "$$("$$bin/j100_pick" "$$tmp/scores")" = 2; \
	  head -c 37 "$$tmp/expanded" >"$$tmp/bad";reject "$$bin/w100" split "$$tmp/bad" "$$tmp/drop"; \
	  for pos in 0 1 5 9 13 17 21 25 29 33;do cp "$$tmp/expanded" "$$tmp/bad"; \
	    printf '\377\377\377\377'|dd of="$$tmp/bad" bs=1 seek=$$pos conv=notrunc 2>/dev/null; \
	    reject "$$bin/w100" split "$$tmp/bad" "$$tmp/drop";done; \
	  cp "$$tmp/expanded" "$$tmp/bad";if test "$$n" = 303;then other='\054';else other='\057';fi; \
	  printf '%b' "$$other"|dd of="$$tmp/bad" bs=1 seek=13 conv=notrunc 2>/dev/null; \
	  reject "$$bin/w100" split "$$tmp/bad" "$$tmp/drop"; \
	  cat "$$tmp/w" "$$tmp/w" >"$$tmp/extra";reject "$$bin/w100" apply "$$tmp/extra" </dev/null; \
	  reject "$$bin/w100" apply "$$tmp/w" </dev/null; \
	  echo "PASS $$c, strict VMAF and NEG gains, RGB metrics, exact PCM, canonical packet and invalid inputs";done

# Compare a complete mixed native set against its previous W100 streams.
# Require strict gains on changed files and exact replay for fallbacks.
.PHONY: test-w100-tone
W100_BASE_STREAMS ?= $(BUILD_DIR)/w100-baseline
test-w100-tone: $(W100_BINS) check-lang
	@export LC_ALL=C;$(w100_tools);wins=0; \
	for c in $(K100_CLIPS);do media=.;$(k100_spec);stream="$(W100_DIR)/$$f.w100";base="$(W100_BASE_STREAMS)/$$f.w100"; \
	  bytes=$$(wc -c <"$$stream");test "$$((bytes*3))" -le "$$((1250*n))";split_joint "$$stream"; \
	  "$$bin/e100" choose "$$tmp/expanded" | cmp - "$$stream"; \
	  cmp "$(W100_SCORES)/$$f.pcm" "$(W100_CONTROL)/$$f.pcm"; \
	  test -s "$$base";changed=0;if ! cmp -s "$$stream" "$$base";then changed=1;wins=$$((wins+1)); \
	    test "$$(head -c4 "$$tmp/w")" = V100; \
	    for pos in 17 21 25;do cp "$$tmp/expanded" "$$tmp/bad"; \
	      case "$$pos" in 17) printf '\001\001\000\000';;21) printf '\060\001\000\000';;25) printf '\001\000\000\000';;esac |dd of="$$tmp/bad" bs=1 seek="$$pos" conv=notrunc 2>/dev/null; \
	      rc=0;"$$bin/w100" split "$$tmp/bad" "$$tmp/drop" >"$$tmp/out" || rc=$$?;test "$$rc" = 31;test ! -s "$$tmp/out";done; \
	  fi; \
	  awk -v c="$$c" -v n="$$n" -v bytes="$$bytes" -v changed="$$changed" '$$1==c{for(j=3;j<=10;j++)if(!(j==9&&$$j=="NA")&&$$j!~/^[0-9]+([.][0-9]+)?$$/)exit 1;if(NF!=10||$$2!=100||$$4!=n)exit 1; \
	    if(FNR==NR){a++;for(i=5;i<=9;i++)v[i]=$$i}else{b++;if($$10!=bytes||$$9!=v[9])exit 1; \
	    for(i=5;i<=8;i++)if(changed?$$i<=v[i]:$$i!=v[i])exit 1}}END{if(a!=1||b!=1)exit 1}' "$(W100_CONTROL)/results.tsv" "$(W100_SCORES)/results.tsv"; \
	  echo "PASS $$c changed=$$changed";done;test "$$wins" -gt 0

# Fixed plan for unseen native video. Fit one shared J100 state per
# source and independently train the old and new banks on that state.
UNSEEN_DIR ?= $(BUILD_DIR)/unseen100
UNSEEN_CLIPS ?= shapes gradients akiyo coastguard foreman mobile
.PHONY: unseen100
unseen100: check-checkpoint $(W100_BINS) $(BUILD_DIR)/j100_scan $(BUILD_DIR)/j100_fit
	@root="$(abspath $(UNSEEN_DIR))";mkdir "$$root";mkdir "$$root/seeds"; \
	for c in $(UNSEEN_CLIPS);do \
	  case "$$c" in shapes|gradients|akiyo|coastguard|foreman|mobile) :;;*) exit 1;;esac; \
	  f="$$c"_100;args=("K100_CLIPS=$$c" "J100_DIR=$$root" "J100_RUN=$$root/$$c" J100_PATH=identity "W100_INPUTS=$$root/seeds"); \
	  $(MAKE) -s j100-moments "$${args[@]}";head -c 1800 /dev/zero >"$$root/$$f.identity"; \
	  $(MAKE) -s -j1 j100-fit j100-score "$${args[@]}"; \
	  cat "$$root/$$c/results.tsv" >>"$$root/base.tsv"; \
	  { printf J;cat "$$root/$$c/$$f.j100"; } >"$$root/seeds/$$f.seed"; \
	  echo "$$c 129 73 3 1 0 112" >>"$$root/fit.plan";echo "$$c 33 9 3 1 0 16" >>"$$root/tone.plan"; \
	  for mode in fit tone;do \
	    out="$$root/$$c/$$mode";echo "$$mode $$c"; \
	    $(MAKE) -s w100-fit w100-score -j1 "$${args[@]}" W100_MODE="$$mode" W100_PLAN="$$root/$$mode.plan" W100_DIR="$$out" W100_SCORES="$$out.scores"; \
	    cat "$$out.scores/results.tsv" >>"$$root/$$mode.tsv"; \
	  done;done

# Input directory must contain the original Xiph *_cif.y4m files.
# Refuse other geometries, audio, shortened media or cadence changes.
.PHONY: unseen100-media
unseen100-media:
	@cd "$(MEDIA)";for c in $(UNSEEN_CLIPS);do \
	  case "$$c" in \
	    shapes) input=(-f lavfi -i testsrc2=size=1920x1080:rate=30:duration=10);bytes=1866240000;; \
	    gradients) input=(-f lavfi -i gradients=s=1920x1080:r=30:d=10:seed=48:c0=navy:c1=orange:c2=green:n=3:speed=0.05);bytes=1866240000;; \
	    akiyo|coastguard|foreman|mobile) src="$$c"_cif.y4m; \
	      test "$$(ffprobe -v error -count_frames -show_entries stream=width,height,r_frame_rate,nb_read_frames -of csv=p=0 "$$src")" = "352,288,30000/1001,300"; \
	      input=(-i "$$src");bytes=91238400;; \
	    *) exit 1;;esac; \
	  ffmpeg -v error -n "$${input[@]}" $(NATIVE_RGB) "$$c.gbr";test "$$(wc -c <"$$c.gbr")" -eq "$$bytes";done

# Verify all three readings and both entropy envelopes from the saved run.
.PHONY: test-unseen100
test-unseen100: $(W100_BINS) check-lang
	@export LC_ALL=C;$(w100_tools);root="$(abspath $(UNSEEN_DIR))";media=.; \
	for c in $(UNSEEN_CLIPS);do $(k100_spec);dir="$$root/$$c";joint="$$dir/$$f.j100"; \
	  case "$$w" in 352x288) clock='30000 1001';;1920x1080) clock='30 1';;*) exit 1;;esac; \
	  test "$$(od -An -tu4 -j4 -N24 "$$joint" |xargs)" = "$$(echo "$$w"|tr x ' ') 300 0 0 0"; \
	  test "$$(od -An -tu4 -j36 -N8 "$$joint" |xargs)" = "$$clock"; \
	  for mode in base fit tone;do \
	    if test "$$mode" = base;then scores="$$dir";stream="$$joint";else \
	      scores="$$dir/$$mode.scores";stream="$$dir/$$mode/$$f.w100";split_joint "$$stream"; \
	      test "$$tag" = J;cmp "$$tmp/raw" "$$joint";"$$bin/e100" choose "$$tmp/expanded"|cmp - "$$stream"; \
	      magic=W100;if test "$$mode" = tone;then magic=V100;fi;test "$$(head -c4 "$$tmp/w")" = "$$magic"; \
	    fi; \
	    test "$$(wc -l <"$$scores/$$f.psnr")" -eq 300;test "$$(wc -l <"$$scores/$$f.ssim")" -eq 300; \
	    test -f "$$scores/$$f.pcm";test ! -s "$$scores/$$f.pcm"; \
	    awk -v c="$$c" -v b="$$(wc -c <"$$stream")" -v clock="$$clock" \
	      'NF!=10||$$1!=c||$$2!=100||$$4!=300||$$9!="NA"||$$10!=b||$$3>100{exit 1} \
	       {for(i=3;i<=8;i++)if($$i!~/^[0-9]+([.][0-9]+)?$$/)exit 1; \
	        k=b*0.0008/(clock=="30 1"?1:1.001);if((k-$$3)^2>1e-12)exit 1}END{if(NR!=1)exit 1}' "$$scores/results.tsv"; \
	  done;echo "PASS $$c, 300 native frames per mode, rates and shared state";done

# Reference assisted encoder choice. Every candidate must have the
# same full stream cost and preserve every baseline metric.
M100_ROOT ?= $(BUILD_DIR)/m100
M100_SELECTED ?= $(BUILD_DIR)/m100-selected
M100_TRIALS ?= fixed tracked mild balanced
.PHONY: m100-select test-m100
m100-select: $(BUILD_DIR)/j100_pick check-lang
	@export LC_ALL=C;root="$(abspath $(M100_ROOT))";out="$(abspath $(M100_SELECTED))";mkdir "$$out"; \
	tmp=$$(mktemp -d);trap 'rm -rf "$$tmp"' EXIT;media=.; \
	for c in $(UNSEEN_CLIPS);do $(k100_spec);dir="$$root/$$c";best=base; \
	  trials="$(M100_TRIALS)";if test "$$trials" = manifest;then trials=$$(cat "$$dir/trials.txt");fi; \
	  for mode in base $$trials;do case "$$mode" in *[!a-zA-Z0-9_]*) exit 1;;esac; \
	    file="$$dir/$$mode/$$f.j100";test "$$(wc -c <"$$file")" -eq 124326; \
	    case "$$(head -c4 "$$file")" in J100|M100|M101|M102|M103) :;;*) exit 1;;esac; \
	    awk -v c="$$c" -v w="$$w" 'NF!=10||$$1!=c||$$2!=100||$$4!=300||$$9!="NA"||$$10!=124326{exit 1} \
	      {if($$3!=(w=="352x288"?99.361439:99.460800))exit 1;print $$5,$$6,$$7,$$8,0}END{if(NR!=1)exit 1}' "$$dir/$$mode/results.tsv" >"$$tmp/$$mode"; \
	    cat "$$tmp/base" "$$tmp/$$best" "$$tmp/$$mode" >"$$tmp/candidates"; \
	    choice=$$("$<" "$$tmp/candidates");if test "$$choice" = 2;then best=$$mode;fi; \
	  done;cp "$$dir/$$best/$$f.j100" "$$out/";echo "$$c $$best"|tee -a "$$out/selection.txt"; \
	  cat "$$dir/$$best/results.tsv" >>"$$out/expected.tsv";done

test-m100: $(BUILD_DIR)/j100_read $(BUILD_DIR)/tensor_count
	@set -euo pipefail;tmp=$$(mktemp -d);trap 'rm -rf "$$tmp"' EXIT;media=.; \
	for c in $(UNSEEN_CLIPS);do $(k100_spec);input="$(M100_SELECTED)/$$f.j100"; \
	  test "$$(wc -c <"$$input")" -eq 124326; \
	  "$<" "$$input" "$$tmp/$$f.pcm" |$(BUILD_DIR)/tensor_count $$(echo "$$w"|tr x ' ') 300 0 "$$tmp/$$f.pcm" >/dev/null; \
	  { if test "$$(head -c 4 "$$input")" = J100;then printf M100;else printf J100;fi;tail -c +5 "$$input"; } >"$$tmp/bad"; \
	  rc=0;"$<" "$$tmp/bad" "$$tmp/unused" >"$$tmp/out" || rc=$$?;test "$$rc" = 31;test ! -e "$$tmp/unused";test ! -s "$$tmp/out"; \
	  echo "PASS $$c full decode and profile checksum";done

.PHONY: m100-corpus
m100-corpus: check-checkpoint check-lang
	@root="$(abspath $(M100_ROOT))";mkdir "$$root"; \
	for c in $(UNSEEN_CLIPS);do dir="$$root/$$c";args=("K100_CLIPS=$$c" "J100_DIR=$$dir"); \
	  $(MAKE) -s -j1 j100-moments j100-motion j100-align "$${args[@]}"; \
	  for plan in 'base identity 0 118 395 6 118' 'fixed identity 1 118 395 6 118' \
	              'tracked stn 1 118 395 6 118' 'mild stn 1 100 80 2 105' 'balanced stn 1 120 160 4 110';do \
	    set -- $$plan;$(MAKE) -s -j1 j100-fit j100-score "$${args[@]}" J100_RUN="$$dir/$$1" J100_PATH="$$2" \
	      J100_PROFILE="$$3" J100_DETAIL="$$4" J100_FOCUS="$$5" J100_SLOPE="$$6" J100_CONTRAST="$$7" J100_GAIN=40; \
	  done;done; \
	$(MAKE) -s -j1 m100-select test-m100; \
	$(MAKE) -s j100-score K100_CLIPS="$(UNSEEN_CLIPS)" J100_RUN="$(M100_SELECTED)"; \
	cmp "$(M100_SELECTED)/expected.tsv" "$(M100_SELECTED)/results.tsv"

# Reuse the trained banks while evaluating synthesis settings. Each
# complete candidate gets its own checksum and a fresh native decode.
.PHONY: j100-render test-j100-render
j100-render: $(BUILD_DIR)/j100_render
	@mkdir "$(J100_RUN)";for c in $(K100_CLIPS);do f="$$c"_100.j100; \
	  "$<" "$(J100_SOURCE)/$$f" "$(J100_SLOPE)" "$(J100_CONTRAST)" >"$(J100_RUN)/$$f";done
	@$(MAKE) -s j100-score

test-j100-render: $(BUILD_DIR)/j100_render
	@tmp=$$(mktemp -d);trap 'rm -rf "$$tmp"' EXIT; \
	for c in $(UNSEEN_CLIPS);do f="$(M100_SELECTED)/$$c"_100.j100; \
	  slope=$$(od -An -tu2 -j44 -N2 "$$f");contrast=$$(od -An -tu2 -j46 -N2 "$$f"); \
	  "$<" "$$f" $$slope $$contrast |cmp - "$$f"; \
	  "$<" "$$f" 1 100 >"$$tmp/new";head -c44 "$$f" >"$$tmp/header";head -c44 "$$tmp/new"|cmp - "$$tmp/header"; \
	  tail -c +49 "$$f"|head -c 124274 >"$$tmp/body";tail -c +49 "$$tmp/new"|head -c 124274|cmp - "$$tmp/body"; \
	  for invalid in '0 100' '33 100' '1 49' '1 201' 'a 100';do \
	    rc=0;"$<" "$$f" $$invalid >"$$tmp/bad" || rc=$$?;test "$$rc" = 31;test ! -s "$$tmp/bad";done; \
	  echo "PASS $$c synthesis controls and unchanged latent bytes";done

# Offline full reference search. Keep the previous selection for each veto.
M100_BASE ?= $(BUILD_DIR)/AAA100Profiles/selected
M100_REFINE ?= $(BUILD_DIR)/m100-refine
.PHONY: m100-refine
m100-refine: M100_START = $(M100_BASE)
m100-refine: M100_DESCENT = $(M100_REFINE)

# A sweep updates each coordinate before testing the next one.
M100_START ?= $(BUILD_DIR)/AAA100Pose/selected
M100_DESCENT ?= $(BUILD_DIR)/m100-descent
.PHONY: m100-descent
m100-refine m100-descent:
	@set -euo pipefail;root="$(M100_DESCENT)";mkdir "$$root";mkdir "$$root/selected";media=.; \
	for c in $(UNSEEN_CLIPS);do $(k100_spec);base="$(M100_START)";mkdir "$$root/$$c"; \
	  plans=("128 1" "8 1");if test "$$w" = 352x288;then plans=("1024 8" "12 2");fi; \
	  if test "$@" = m100-refine;then plans=(24);if test "$$w" = 352x288;then plans=(64 24 8 256 128 48 16);fi;fi; \
	  for plan in "$${plans[@]}";do set -- $$plan;out="$$root/$$c/p$$1"; \
	    $(MAKE) -s -j1 j100-refit j100-poses test-j100-refit K100_CLIPS="$$c" POSE_BASE="$$base" \
	      POSE_STEP="$$1" POSE_ROUNDS="$${2:-}" POSE_TRIAL="$$root/$$c/t$$1" POSE_OUT="$$out";base="$$out"; \
	  done;cp "$$base/$$f.j100" "$$root/selected/";cat "$$base/results.tsv" >>"$$root/expected.tsv";done
	@$(MAKE) -s j100-score K100_CLIPS="$(UNSEEN_CLIPS)" J100_RUN="$(M100_DESCENT)/selected"
	@cmp "$(M100_DESCENT)/expected.tsv" "$(M100_DESCENT)/selected/results.tsv"
	@$(MAKE) -s test-m100 M100_SELECTED="$(M100_DESCENT)/selected"
