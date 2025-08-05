#pragma once

#if ENABLE_HOOKS
#include <gem5/m5ops.h>
#endif

void __attribute__((noinline)) __attribute__((externally_visible))
stats_begin() {
#if ENABLE_HOOKS
  m5_work_begin(0, 0);
#endif
}

void __attribute__((noinline)) __attribute__((externally_visible)) stats_end() {
#if ENABLE_HOOKS
  m5_work_end(0, 0);
#endif
}