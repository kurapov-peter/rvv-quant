#pragma once
#include <cmath>

#include "NormConcept.h"

struct L1Norm {
  float operator()(const float *data, size_t size) const {
    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
      sum += std::abs(data[i]);
    }
    return sum;
  }
};

struct L2Norm {
  float operator()(const float *data, size_t size) const {
    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
      sum += data[i] * data[i];
    }
    return std::sqrt(sum);
  }
};

struct LinfNorm {
  float operator()(const float *data, size_t size) const {
    float max_val = 0.0f;
    for (size_t i = 0; i < size; ++i) {
      max_val = std::max(max_val, std::abs(data[i]));
    }
    return max_val;
  }
};
