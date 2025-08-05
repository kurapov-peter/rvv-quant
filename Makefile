# Compiler settings
RISCV_CC=riscv64-linux-gnu-g++
NATIVE_CC=g++

# Directories
SRC_DIR=src
BIN_DIR=bin
INC_DIR=include
SCRIPTS_DIR=scripts
RESULTS_DIR=results
GEM5_OUT_DIR=m5out
M5_DIR ?=
M5_INC_DIR ?=

# Common flags
CFLAGS_BASIC=-O3 -static -std=c++20
CFLAGS_RVV=-O3 -static -std=c++20 -march=rv64gv 
CDEFS=-DENABLE_RVV -DENABLE_HOOKS=1 -U__riscv

# Include directories
INCLUDE_DIRS=-I $(INC_DIR) -I $(M5_INC_DIR)

# Src
MAIN_SRC = $(SRC_DIR)/main.cpp

# Binary names
NATIVE_BIN = $(BIN_DIR)/native
MAIN_BIN = $(BIN_DIR)/main

# gem5 settings
GEM5_BINARY ?= gem5.opt
SIMULATION_SCRIPT = $(SCRIPTS_DIR)/run_simulation.py

# Default target
.PHONY: all
all: native main

# Create directories
$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(RESULTS_DIR):
	mkdir -p $(RESULTS_DIR)

# Build targets
.PHONY: native
native: $(BIN_DIR) $(NATIVE_BIN)

.PHONY: main
main: $(BIN_DIR) $(MAIN_BIN)

# Compilation targets
$(NATIVE_BIN): $(MAIN_SRC)
	$(NATIVE_CC) $(CFLAGS_BASIC) -I$(INC_DIR) -o $@ $<
	@echo "Built native version"

$(MAIN_BIN): $(MAIN_SRC)
	$(RISCV_CC) $(CFLAGS_RVV) $(INCLUDE_DIRS) $(CDEFS) $< -L$(M5_DIR) -lm5 -o $@
	@echo "Built main RISC-V version"


# Simulation targets
.PHONY: run
run: main $(RESULTS_DIR)
	@echo "Running on gem5..."
	@echo "Usage: make run NORM=linf-rvv QUANTIZER=rvv"
	$(GEM5_BINARY) $(SIMULATION_SCRIPT) --binary=$(MAIN_BIN) --binary-args="--norm $(or $(NORM),linf) --quantizer $(or $(QUANTIZER),scalar)" | tee $(RESULTS_DIR)/results.txt

.PHONY: run-native
run-native: native
	@echo "Running native version..."
	./$(NATIVE_BIN) --input data/test_vectors_1024x32.csv


# Statistics extraction
.PHONY: stats
stats: $(RESULTS_DIR)
	@echo "Usage: make stats FILE=/path/to/stats.txt"
	@python3 $(SCRIPTS_DIR)/gem5_stats_analyzer.py --stats-file $(or $(FILE),m5out/stats.txt)

# Cleanup
.PHONY: clean
clean:
	rm -rf $(BIN_DIR)/* $(RESULTS_DIR)/*
	@echo "Cleaned build artifacts"

.PHONY: clean-all
clean-all:
	rm -rf $(BIN_DIR) $(RESULTS_DIR) $(GEM5_OUT_DIR)
	@echo "Cleaned all generated files"

# Help
.PHONY: help
help:
	@echo "RVV Vector Quantization"
	@echo "======================="
	@echo ""
	@echo "BUILD TARGETS:"
	@echo "  main         Build main RISC-V implementation with RVV"
	@echo "  native       Build native version"
	@echo "  all          Build both main and native versions"
	@echo ""
	@echo "RUN TARGETS:"
	@echo "  run          Run RISC-V version on gem5 (O3 CPU)"
	@echo "               Usage: make run NORM=<norm> QUANTIZER=<quant>"
	@echo ""
	@echo "  run-native   Run native version for quick testing"
	@echo ""
	@echo "AVAILABLE OPTIONS:"
	@echo "  Norms:       linf, l2, l1, and *-rvv vectorized versions"
	@echo "               Example: linf-rvv, l2-rvv"
	@echo "  Quantizers:  scalar, rvv, matrix-m4, matrix-m8"
	@echo ""
	@echo "ANALYSIS:"
	@echo "  stats        Extract gem5 simulation statistics"
	@echo "               Usage: make stats FILE=/path/to/stats.txt"
	@echo ""
	@echo "CLEANUP:"
	@echo "  clean        Clean build artifacts"
	@echo "  clean-all    Clean all generated files"

