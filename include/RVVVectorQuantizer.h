#pragma once

#include "QuantizerConcept.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

#include <riscv_vector.h>

// RISC-V Vector implementation of a quantizer for a single vector
// This uses the standard register width (m1).
// Instructions use no suffix, meaing unmasked (vm=1) and tail-agnostic (vta=1)
// policy.
struct RVVVectorQuantizer {
  RVVVectorQuantizer(int scale_factor = 127) : scale_factor_(scale_factor) {}

  // Quantize is an operator() to facilitate inlining
  void operator()(const float *data, size_t size, float norm,
                  int8_t *output) const {
    if (norm == 0.0f) {
      std::fill(output, output + size, 0);
      return;
    }

    const float scale = static_cast<float>(scale_factor_) / norm;
    const float min_val = -127.0f;
    const float max_val = 127.0f;
    size_t vl;

    for (size_t i = 0; i < size;) {
      // Set vector length for this iteration
      // This is bounded by MAXVL at the instruction level,
      // so only the last iteration may be shorter.
      // Could do masking here as well, but that would use more registers.
      size_t vl = __riscv_vsetvl_e32m1(size - i);

      // Load input data, the address should be aligned. If not, will suffer
      // penalty.
      vfloat32m1_t v_data = __riscv_vle32_v_f32m1(&data[i], vl);

      // Scale & clamp
      vfloat32m1_t v_scaled = __riscv_vfmul_vf_f32m1(v_data, scale, vl);
      vfloat32m1_t v_min_clamped =
          __riscv_vfmax_vf_f32m1(v_scaled, min_val, vl);
      vfloat32m1_t v_clamped =
          __riscv_vfmin_vf_f32m1(v_min_clamped, max_val, vl);

      // Convert to int32 - rounding
      vint32m1_t v_int32 = __riscv_vfcvt_x_f_v_i32m1(v_clamped, vl);

      // Very basic implementation. Extracting and storing int8s,
      // clearly not the best, but works.
      // The spec guarantees load/store ordering.
      for (size_t j = 0; j < vl; j++) {
        int32_t val = __riscv_vmv_x_s_i32m1_i32(
            __riscv_vslidedown_vx_i32m1(v_int32, j, vl));
        output[i + j] = static_cast<int8_t>(val);
      }

      // Could do a regular stride, but this doesn't require a compile-time
      // constant we obviously pay for it performance-wise
      i += vl;
    }
  }

  // Debug purpose only - dequantize quantized vectors back to float
  std::vector<float> dequantize(const int8_t *quantized, size_t size,
                                float norm) const {
    std::vector<float> dequantized(size);

    if (norm == 0.0f) {
      std::fill(dequantized.begin(), dequantized.end(), 0.0f);
      return dequantized;
    }

    const float scale = norm / static_cast<float>(scale_factor_);
    size_t vl;

    for (size_t i = 0; i < size;) {
      size_t vl = __riscv_vsetvl_e32m1(size - i);

      // Load quantized data and expand from int8 to int32
      vint32m1_t v_int32 = __riscv_vmv_v_x_i32m1(0, vl);
      for (size_t j = 0; j < vl; j++) {
        v_int32 = __riscv_vslideup_vx_i32m1(
            v_int32, __riscv_vmv_v_x_i32m1(quantized[i + j], vl), j, vl);
      }

      // Convert to float and scale
      vfloat32m1_t v_float = __riscv_vfcvt_f_x_v_f32m1(v_int32, vl);
      vfloat32m1_t v_scaled = __riscv_vfmul_vf_f32m1(v_float, scale, vl);

      // Store result
      __riscv_vse32_v_f32m1(&dequantized[i], v_scaled, vl);

      i += vl;
    }

    return dequantized;
  }

private:
  int scale_factor_;
};
