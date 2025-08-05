#pragma once

#include <vector>

template <typename F>
concept NormFunc = requires(F f, const float *data, size_t size) {
  { f(data, size) } -> std::convertible_to<float>;
};
