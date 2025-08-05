#pragma once

#include "Hooks.h"
#include "QuantizerConcept.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

#include <riscv_vector.h>

#include <iostream>

struct MatrixRVVQuantizerM4Real {
  MatrixRVVQuantizerM4Real(int scale_factor = 127)
      : scale_factor_(scale_factor) {}

  // Quantize using m4 LMUL and two-step narrowing
  void quantize(const std::vector<float> &matrix, std::vector<float> &norms,
                std::vector<int8_t> &quantized_vectors, size_t vec_dim) {
    stats_begin();
    const float min_val = -127.0f;
    const float max_val = 127.0f;

    const size_t vl4 = __riscv_vsetvlmax_e32m4();
    const size_t vl2 = __riscv_vsetvlmax_e32m2();
    const size_t vl1 = __riscv_vsetvlmax_e32m1();
    // std::cout << "vlmax (m4) = " << vl4 << std::endl;

    for (size_t i = 0, j = 0, out_idx = 0; i < matrix.size();
         i += vl4, j++, out_idx += vl4) {
      // Calculate Linf norm
      const float *vec_data = matrix.data() + i;

      // m4 loads 128 elements to 4 registers (32 elements each, so 4 vectors)
      vfloat32m4_t v_data = __riscv_vle32_v_f32m4(vec_data, vl4);
      vfloat32m4_t v_abs = __riscv_vfabs_v_f32m4(v_data, vl4);

      // Calculate 4 norms, each for separate vector
      vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
      vfloat32m4_t v_broadcasted_norms = __riscv_vfmv_v_f_f32m4(0.0f, vl4);

      auto process_register = [&](auto reg_idx) {
        vfloat32m1_t v_reg = __riscv_vget_v_f32m4_f32m1(v_abs, reg_idx);
        vfloat32m1_t v_max =
            __riscv_vfredmax_vs_f32m1_f32m1(v_reg, v_zero, vl1);
        float max = __riscv_vfmv_f_s_f32m1_f32(v_max);
        // no reason to vectorize, just 4 values
        norms[j * 4 + reg_idx] = max;

        // Create a broadcasted vector: 32 copies of max value using add to zero
        // vector and insert the broadcasted vector into the m4 group at
        // position reg_idx
        vfloat32m1_t v_broadcasted_max =
            __riscv_vfadd_vf_f32m1(v_zero, max, vl1);
        v_broadcasted_norms = __riscv_vset_v_f32m1_f32m4(
            v_broadcasted_norms, reg_idx, v_broadcasted_max);
      };

      // vget requires a compile-time constant
      process_register(std::integral_constant<int, 0>{});
      process_register(std::integral_constant<int, 1>{});
      process_register(std::integral_constant<int, 2>{});
      process_register(std::integral_constant<int, 3>{});

      // Create scale vector: broadcasted (scale_factor / norm) for each
      // register (vector)
      vfloat32m4_t v_scales = __riscv_vfrdiv_vf_f32m4(
          v_broadcasted_norms, static_cast<float>(scale_factor_), vl4);

      // Quantize
      vfloat32m4_t v_scaled = __riscv_vfmul_vv_f32m4(v_data, v_scales, vl4);
      vfloat32m4_t v_clamped = __riscv_vfmax_vf_f32m4(
          __riscv_vfmin_vf_f32m4(v_scaled, max_val, vl4), min_val, vl4);

      // Two-step narrowing with m4:
      // Step 1: f32m4 -> i16m2
      // Step 2: i16m2 -> i8m1
      vint16m2_t v_i16 = __riscv_vfncvt_x_f_w_i16m2(v_clamped, vl4);
      vint8m1_t v_i8 = __riscv_vncvt_x_x_w_i8m1(v_i16, vl4);

      __riscv_vse8_v_i8m1(&quantized_vectors[out_idx], v_i8, vl4);
    }
    stats_end();
  }

  // Debug purpose only - dequantize quantized vectors back to float
  std::vector<float> dequantize(const std::vector<int8_t> &quantized,
                                const std::vector<float> &norms,
                                size_t vec_dim) {
    const size_t num_vectors = norms.size();
    assert(quantized.size() == num_vectors * vec_dim &&
           "Quantized vector size mismatch");

    std::vector<float> dequantized_matrix;
    dequantized_matrix.reserve(num_vectors * vec_dim);

    for (size_t i = 0; i < num_vectors; ++i) {
      std::vector<float> vec(vec_dim);
      if (norms[i] == 0.0f) {
        std::fill(vec.begin(), vec.end(), 0.0f);
      } else {
        for (size_t j = 0; j < vec_dim; ++j) {
          float dequant = static_cast<float>(quantized[i * vec_dim + j]) /
                          scale_factor_ * norms[i];
          vec[j] = dequant;
        }
      }
      assert(vec.size() == vec_dim && "Dequantized vector size mismatch");

      dequantized_matrix.insert(dequantized_matrix.end(), vec.begin(),
                                vec.end());
    }

    return dequantized_matrix;
  }

private:
  int scale_factor_;
};
