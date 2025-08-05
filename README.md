# RVV Quantizer

A compilation of small tools to run some basic quantization on gem5 with vairous vectorized risc-v implementations.

## Dependencies

- **Compiler**: RISC-V toolchain (e.g., `riscv64-linux-gnu-g++` is available via `apt` or `brew`) for target builds
- **Native Compiler**: e.g., `g++` with C++20 support
- **Python**: Python 3 with `numpy>=1.20.0` for statistics analysis
- **gem5**: A pre-built gem5 (see https://www.gem5.org/documentation/general_docs/building)
- **m5 library**: gem5 utility library

## Build & Run Instructions

All build and run rule are available through the Makefile:
```bash
RVV Vector Quantization
=======================

BUILD TARGETS:
  main         Build main RISC-V implementation with RVV
  native       Build native x86 version
  all          Build both main and native versions

RUN TARGETS:
  run          Run RISC-V version on gem5 (O3 CPU)
               Usage: make run NORM=<norm> QUANTIZER=<quant>

  run-native   Run native version for quick testing

AVAILABLE OPTIONS:
  Norms:       linf, l2, l1, and *-rvv vectorized versions
               Example: linf-rvv, l2-rvv
  Quantizers:  scalar, rvv, matrix-m4, matrix-m8

ANALYSIS:
  stats        Extract gem5 simulation statistics
               Usage: make stats FILE=/path/to/stats.txt

CLEANUP:
  clean        Clean build artifacts
  clean-all    Clean all generated files
```

Building all the targets requires setting the paths to m5 library, for example:
```bash
M5_DIR=/path/to/libm5.a/ M5_INC_DIR=/path/to/gem5/include make all
```
Running a simulation expects the simulator binary to be in the `PATH`. There's an option to set a custom path:
```bash
GEM5_BINARY=/path/to/gem5.opt make run
```

