#pragma once

#include "QuantizerConcept.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>

// A default implementation of a quantizer for a single vector
struct BaselineVectorQuantizer {
  BaselineVectorQuantizer(int scale_factor = 127)
      : scale_factor_(scale_factor) {}

  // Quantize is an operator() to facilitate inlining
  void operator()(const float *data, size_t size, float norm,
                  int8_t *output) const {
    if (norm == 0.0f) {
      std::fill(output, output + size, 0);
      return;
    }

    float scale = static_cast<float>(scale_factor_) / norm;

    for (size_t i = 0; i < size; ++i) {
      float scaled = data[i] * scale;
      scaled = std::clamp(-127.0f, 127.0f, scaled);
      output[i] = static_cast<int8_t>(std::round(scaled));
    }
  }

  // Debug purpose only
  std::vector<float> dequantize(const int8_t *quantized, size_t size,
                                float norm) const {
    std::vector<float> dequantized(size);

    if (norm == 0.0f) {
      std::fill(dequantized.begin(), dequantized.end(), 0.0f);
      return dequantized;
    }

    for (size_t i = 0; i < size; ++i) {
      float dequant = static_cast<float>(quantized[i]) / scale_factor_ * norm;
      dequantized[i] = dequant;
    }

    return dequantized;
  }

private:
  int scale_factor_;
};
