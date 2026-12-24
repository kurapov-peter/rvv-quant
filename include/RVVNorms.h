#pragma once

#include "NormConcept.h"

#include <cmath>
#include <riscv_vector.h>

struct RVVL1Norm {
  float operator()(const float *data, size_t size) const {
    float sum = 0.0f;
    for (size_t i = 0; i < size;) {
      size_t vl = __riscv_vsetvl_e32m1(size - i);
      vfloat32m1_t v_data = __riscv_vle32_v_f32m1(&data[i], vl);
      vfloat32m1_t v_abs = __riscv_vfabs_v_f32m1(v_data, vl);
      vfloat32m1_t v_sum = __riscv_vfredusum_vs_f32m1_f32m1(
          v_abs, __riscv_vfmv_s_f_f32m1(0.0f, vl), vl);
      sum += __riscv_vfmv_f_s_f32m1_f32(v_sum);
      i += vl;
    }
    return sum;
  }
};

struct RVVL2Norm {
  float operator()(const float *data, size_t size) const {
    float sum = 0.0f;
    for (size_t i = 0; i < size;) {
      size_t vl = __riscv_vsetvl_e32m1(size - i);
      vfloat32m1_t v_data = __riscv_vle32_v_f32m1(&data[i], vl);
      vfloat32m1_t v_sqr = __riscv_vfmul_vv_f32m1(v_data, v_data, vl);
      vfloat32m1_t v_sum = __riscv_vfredusum_vs_f32m1_f32m1(
          v_sqr, __riscv_vfmv_s_f_f32m1(0.0f, vl), vl);
      sum += __riscv_vfmv_f_s_f32m1_f32(v_sum);
      i += vl;
    }
    return std::sqrt(sum);
  }
};

struct RVVLinfNorm {
  float operator()(const float *data, size_t size) const {
    float max_val = 0.0f;
    for (size_t i = 0; i < size;) {
      size_t vl = __riscv_vsetvl_e32m1(size - i);
      vfloat32m1_t v_data = __riscv_vle32_v_f32m1(&data[i], vl);
      vfloat32m1_t v_abs = __riscv_vfabs_v_f32m1(v_data, vl);
      vfloat32m1_t v_max = __riscv_vfredmax_vs_f32m1_f32m1(
          v_abs, __riscv_vfmv_s_f_f32m1(0.0f, vl), vl);
      float max_it = __riscv_vfmv_f_s_f32m1_f32(v_max);
      max_val = std::max(max_it, max_val);
      i += vl;
    }
    return max_val;
  }
};
