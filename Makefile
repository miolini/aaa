# AAA Neural Reconstruction A/V Codec — Pure MLIR + LLVM IR Build System
LLVM_PREFIX ?= $(shell brew --prefix llvm)
MLIR_OPT       := $(LLVM_PREFIX)/bin/mlir-opt
MLIR_TRANSLATE := $(LLVM_PREFIX)/bin/mlir-translate
OPT            := $(LLVM_PREFIX)/bin/opt
LLC            := $(LLVM_PREFIX)/bin/llc
LINKER         := /usr/bin/clang

ARCH_CPU ?= apple-m2
TARGET_TRIPLE ?= arm64-apple-macosx15.0.0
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

BUILD_DIR := build

MLIR_SRCS := $(wildcard src/mlir/*.mlir)
LLVM_SRCS := $(wildcard src/llvm/*.ll)

MLIR_OBJS := $(patsubst src/mlir/%.mlir,$(BUILD_DIR)/mlir_%.o,$(MLIR_SRCS))
LLVM_OBJS := $(patsubst src/llvm/%.ll,$(BUILD_DIR)/llvm_%.o,$(LLVM_SRCS))

.PHONY: all build smoke test bench test-net clean check-lang

all: build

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
		$(LINKER) -arch arm64 $(MLIR_OBJS) $(LLVM_OBJS) -lpthread -lm -o $(BUILD_DIR)/aaa; \
		echo "Built $(BUILD_DIR)/aaa"; \
	fi

# Pure MLIR + LLVM IR smoke test verifying NEON SIMD lowering & ABI
smoke: check-lang
	@mkdir -p $(BUILD_DIR)
	$(MLIR_OPT) tests/smoke_kernel.mlir $(MLIR_PASSES) | $(MLIR_TRANSLATE) --mlir-to-llvmir -o $(BUILD_DIR)/smoke_kernel.ll
	$(OPT) $(OPT_FLAGS) $(BUILD_DIR)/smoke_kernel.ll -o $(BUILD_DIR)/smoke_kernel.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/smoke_kernel.opt.bc -o $(BUILD_DIR)/smoke_kernel.o
	$(OPT) $(OPT_FLAGS) tests/smoke_main.ll -o $(BUILD_DIR)/smoke_main.opt.bc
	$(LLC) $(LLC_FLAGS) $(BUILD_DIR)/smoke_main.opt.bc -o $(BUILD_DIR)/smoke_main.o
	$(LINKER) -arch arm64 $(BUILD_DIR)/smoke_kernel.o $(BUILD_DIR)/smoke_main.o -o $(BUILD_DIR)/smoke_test
	./$(BUILD_DIR)/smoke_test

check-lang:
	@BAD=$$(find src tests -type f ! -name '*.mlir' ! -name '*.ll' 2>/dev/null); \
	if [ -n "$$BAD" ]; then \
		echo "ERROR: Forbidden non-MLIR/LLVM-IR source files found:"; \
		echo "$$BAD"; \
		exit 1; \
	fi

clean:
	rm -rf $(BUILD_DIR)
