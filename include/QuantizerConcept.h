#pragma once
#include <cstdint>
#include <vector>

template <typename F>
concept VectorQuantizerFunc =
    requires(F f, const float *data, size_t size, float norm, int8_t *output) {
      { f(data, size, norm, output) } -> std::same_as<void>;
      { f.dequantize(output, size, norm) } -> std::same_as<std::vector<float>>;
    };
