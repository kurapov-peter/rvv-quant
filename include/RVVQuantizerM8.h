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

struct MatrixRVVQuantizerM8 {
  MatrixRVVQuantizerM8(int scale_factor = 127) : scale_factor_(scale_factor) {}

  // Quantize using m8 LMUL and two-step narrowing
  void quantize(const std::vector<float> &matrix, std::vector<float> &norms,
                std::vector<int8_t> &quantized_vectors, size_t vec_dim) {
    stats_begin();
    const float min_val = -127.0f;
    const float max_val = 127.0f;

    const size_t vl8 = __riscv_vsetvlmax_e32m8();
    const size_t vl4 = __riscv_vsetvlmax_e32m4();
    const size_t vl2 = __riscv_vsetvlmax_e32m2();
    const size_t vl1 = __riscv_vsetvlmax_e32m1();
    // std::cout << "vlmax (m8) = " << vl8 << std::endl;

    for (size_t i = 0, j = 0, out_idx = 0; i < matrix.size();
         i += vl8, j++, out_idx += vl8) {
      // Calculate Linf
      const float *vec_data = matrix.data() + i;

      // m8 loads 256 elements to 8 registers (32 elements each, so 8 vectors)
      vfloat32m8_t v_data = __riscv_vle32_v_f32m8(vec_data, vl8);
      vfloat32m8_t v_abs = __riscv_vfabs_v_f32m8(v_data, vl8);

      // Calculate 8 norms, each for separate vector
      vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
      vfloat32m8_t v_broadcasted_norms = __riscv_vfmv_v_f_f32m8(0.0f, vl8);

      auto process_register = [&](auto reg_idx) {
        vfloat32m1_t v_reg = __riscv_vget_v_f32m8_f32m1(v_abs, reg_idx);
        vfloat32m1_t v_max =
            __riscv_vfredmax_vs_f32m1_f32m1(v_reg, v_zero, vl1);
        float max = __riscv_vfmv_f_s_f32m1_f32(v_max);
        norms[j * 8 + reg_idx] = max;

        // Create a broadcasted vector: 32 copies of max value using add to zero
        // vector and insert the broadcasted vector into the m8 group at
        // position reg_idx
        vfloat32m1_t v_broadcasted_max =
            __riscv_vfadd_vf_f32m1(v_zero, max, vl1);
        v_broadcasted_norms = __riscv_vset_v_f32m1_f32m8(
            v_broadcasted_norms, reg_idx, v_broadcasted_max);
      };

      // vget requires a compile-time constant
      process_register(std::integral_constant<int, 0>{});
      process_register(std::integral_constant<int, 1>{});
      process_register(std::integral_constant<int, 2>{});
      process_register(std::integral_constant<int, 3>{});
      process_register(std::integral_constant<int, 4>{});
      process_register(std::integral_constant<int, 5>{});
      process_register(std::integral_constant<int, 6>{});
      process_register(std::integral_constant<int, 7>{});

      // Create scale vector: broadcasted (scale_factor / norm) for each
      // register (vector)
      vfloat32m8_t v_scales = __riscv_vfrdiv_vf_f32m8(
          v_broadcasted_norms, static_cast<float>(scale_factor_), vl8);

      // Quantize
      vfloat32m8_t v_scaled = __riscv_vfmul_vv_f32m8(v_data, v_scales, vl8);
      vfloat32m8_t v_clamped = __riscv_vfmax_vf_f32m8(
          __riscv_vfmin_vf_f32m8(v_scaled, max_val, vl8), min_val, vl8);

      // Two-step narrowing with m8:
      // Step 1: f32m8 -> i16m4
      // Step 2: i16m4 -> i8m2
      vint16m4_t v_i16 = __riscv_vfncvt_x_f_w_i16m4(v_clamped, vl8);
      vint8m2_t v_i8 = __riscv_vncvt_x_x_w_i8m2(v_i16, vl8);

      __riscv_vse8_v_i8m2(&quantized_vectors[out_idx], v_i8, vl8);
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
