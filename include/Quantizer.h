#pragma once

#include "Hooks.h"
#include "NormConcept.h"
#include "QuantizerConcept.h"

#include <algorithm>
#include <cassert>
#include <cstdint>

template <typename Norm, typename Quantizer>
  requires NormFunc<Norm> && VectorQuantizerFunc<Quantizer>
struct SymmetricMatrixVectorQuantizer {
  SymmetricMatrixVectorQuantizer(Norm norm_f, Quantizer quantizer_f)
      : norm_f_(norm_f), quantizer_f_(quantizer_f) {}

  // Assumes all the memory preallocated
  // matrix: flattened 1D vector representing the matrix in row-major order
  // vec_dim: dimension of each vector in the matrix
  // quantized_vectors: flattened 1D vector to store quantized results in
  // row-major order
  void quantize(const std::vector<float> &matrix, std::vector<float> &norms,
                std::vector<int8_t> &quantized_vectors, size_t vec_dim) {
    const size_t num_vectors = matrix.size() / vec_dim;
    assert(matrix.size() % vec_dim == 0 &&
           "Matrix size must be divisible by vec_dim");
    assert(norms.size() == num_vectors && "Norms vector size mismatch");
    assert(quantized_vectors.size() == num_vectors * vec_dim &&
           "Quantized vectors size mismatch");

    stats_begin();
    for (size_t i = 0; i < num_vectors; ++i) {
      const float *vec_data = matrix.data() + i * vec_dim;
      float norm = norm_f_(vec_data, vec_dim);
      norms[i] = norm;

      // Quantize directly into the flattened output vector
      int8_t *output_data = quantized_vectors.data() + i * vec_dim;
      quantizer_f_(vec_data, vec_dim, norm, output_data);
    }
    stats_end();
  }

  // Returns flattened 1D vector representing the matrix in row-major order
  // quantized: flattened 1D vector containing quantized data in row-major order
  // vec_dim: dimension of each vector in the matrix
  std::vector<float> dequantize(const std::vector<int8_t> &quantized,
                                const std::vector<float> &norms,
                                size_t vec_dim) {
    const size_t num_vectors = norms.size();
    assert(quantized.size() == num_vectors * vec_dim &&
           "Quantized vector size mismatch");

    std::vector<float> dequantized_matrix;
    dequantized_matrix.reserve(num_vectors * vec_dim);

    for (size_t i = 0; i < num_vectors; ++i) {
      const int8_t *quantized_data = quantized.data() + i * vec_dim;
      std::vector<float> vec =
          quantizer_f_.dequantize(quantized_data, vec_dim, norms[i]);
      assert(vec.size() == vec_dim && "Dequantized vector size mismatch");

      // Append the dequantized vector to the flattened matrix
      dequantized_matrix.insert(dequantized_matrix.end(), vec.begin(),
                                vec.end());
    }

    return dequantized_matrix;
  }

protected:
  Norm norm_f_;
  Quantizer quantizer_f_;
};
