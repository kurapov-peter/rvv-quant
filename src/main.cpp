#include "BaselineVectorQuantizer.h"
#include "Norms.h"
#ifdef ENABLE_RVV
#include "RVVNorms.h"
#include "RVVQuantizerM4.h"
#include "RVVQuantizerM8.h"
#include "RVVVectorQuantizer.h"
#endif
#include "Quantizer.h"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Expects a CSV format with each line representing a vector
std::vector<std::vector<float>>
load_vectors_from_file(const std::string &filename) {
  std::vector<std::vector<float>> vectors;
  std::ifstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Cannot open file: " + filename);
  }

  std::string line;
  while (std::getline(file, line)) {
    std::vector<float> vector;
    std::stringstream ss(line);
    std::string value;

    while (std::getline(ss, value, ',')) {
      vector.push_back(std::stof(value));
    }

    if (!vector.empty()) {
      vectors.push_back(std::move(vector));
    }
  }

  return vectors;
}

void save_quantized_vectors(const std::vector<int8_t> &quantized,
                            const std::string &filename, size_t num_vectors,
                            size_t vec_dim) {
  std::ofstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Cannot create output file: " + filename);
  }

  for (size_t i = 0; i < num_vectors; ++i) {
    for (size_t j = 0; j < vec_dim; ++j) {
      if (j > 0)
        file << ",";
      file << static_cast<int>(quantized[i * vec_dim + j]);
    }
    file << "\n";
  }
}

std::vector<std::vector<float>> generate_random_data(int n_vectors,
                                                     int vector_dim,
                                                     int seed = 42,
                                                     float scale = 1.0f) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);

  std::vector<std::vector<float>> vectors;
  vectors.reserve(n_vectors);

  for (int i = 0; i < n_vectors; ++i) {
    std::vector<float> vector;
    vector.reserve(vector_dim);

    for (int j = 0; j < vector_dim; ++j) {
      vector.push_back(dis(gen) * scale);
    }
    vectors.push_back(std::move(vector));
  }

  return vectors;
}

// Converts 2D vector matrix to flattened 1D vector for efficient memory layout
std::vector<float>
flatten_vectors(const std::vector<std::vector<float>> &vectors) {
  if (vectors.empty())
    return {};

  const size_t num_vectors = vectors.size();
  const size_t vec_dim = vectors[0].size();

  std::vector<float> flattened;
  flattened.reserve(num_vectors * vec_dim);

  for (const auto &vec : vectors) {
    flattened.insert(flattened.end(), vec.begin(), vec.end());
  }

  return flattened;
}

template <typename QuantizerType>
void perform_quantization(const std::vector<std::vector<float>> &vectors,
                          const std::string &norm_type,
                          QuantizerType &quantizer, std::vector<float> &norms,
                          std::vector<int8_t> &quantized_vectors,
                          std::chrono::microseconds &duration) {

  auto start_time = std::chrono::high_resolution_clock::now();

  // Convert to flattened format for zero-allocation processing
  std::vector<float> flattened_matrix = flatten_vectors(vectors);
  const size_t vec_dim = vectors.empty() ? 0 : vectors[0].size();

  // Select the appropriate norm function based on norm_type
  if (norm_type == "l1") {
    auto norm_func = L1Norm{};
    SymmetricMatrixVectorQuantizer quantizer_system(norm_func, quantizer);
    quantizer_system.quantize(flattened_matrix, norms, quantized_vectors,
                              vec_dim);
  } else if (norm_type == "l2") {
    auto norm_func = L2Norm{};
    SymmetricMatrixVectorQuantizer quantizer_system(norm_func, quantizer);
    quantizer_system.quantize(flattened_matrix, norms, quantized_vectors,
                              vec_dim);
  } else if (norm_type == "linf" || norm_type == "max") {
    auto norm_func = LinfNorm{};
    SymmetricMatrixVectorQuantizer quantizer_system(norm_func, quantizer);
    quantizer_system.quantize(flattened_matrix, norms, quantized_vectors,
                              vec_dim);
#ifdef ENABLE_RVV
  } else if (norm_type == "l1-rvv") {
    auto norm_func = RVVL1Norm{};
    SymmetricMatrixVectorQuantizer quantizer_system(norm_func, quantizer);
    quantizer_system.quantize(flattened_matrix, norms, quantized_vectors,
                              vec_dim);
  } else if (norm_type == "l2-rvv") {
    auto norm_func = RVVL2Norm{};
    SymmetricMatrixVectorQuantizer quantizer_system(norm_func, quantizer);
    quantizer_system.quantize(flattened_matrix, norms, quantized_vectors,
                              vec_dim);
  } else if (norm_type == "linf-rvv") {
    auto norm_func = RVVLinfNorm{};
    SymmetricMatrixVectorQuantizer quantizer_system(norm_func, quantizer);
    quantizer_system.quantize(flattened_matrix, norms, quantized_vectors,
                              vec_dim);
#endif
  } else {
#ifdef ENABLE_RVV
    throw std::runtime_error(
        "Unknown norm type: " + norm_type +
        ". Supported types: l1, l2, linf, max, l1-rvv, l2-rvv, linf-rvv");
#else
    throw std::runtime_error("Unknown norm type: " + norm_type +
                             ". Supported types: l1, l2, linf, max");
#endif
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time -
                                                                   start_time);
}

int main(int argc, char *argv[]) {
  // Default parameters
  std::string norm_type = "linf";
  std::string quantizer_type = "scalar";
  std::string input_file = "";
  std::string output_file = "";
  int scale_factor = 127;
  int n_vectors = 1024;
  int vector_dim = 32;
  int seed = 42;
  bool use_file_input = false;
  bool save_output = false;

  // Parse command line arguments
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];

    if (arg == "--norm" && i + 1 < argc) {
      norm_type = argv[++i];
    } else if (arg == "--quantizer" && i + 1 < argc) {
      quantizer_type = argv[++i];
    } else if (arg == "--input" && i + 1 < argc) {
      input_file = argv[++i];
      use_file_input = true;
    } else if (arg == "--output" && i + 1 < argc) {
      output_file = argv[++i];
      save_output = true;
    } else if (arg == "--scale" && i + 1 < argc) {
      scale_factor = std::stoi(argv[++i]);
    } else if (arg == "--vectors" && i + 1 < argc) {
      n_vectors = std::stoi(argv[++i]);
    } else if (arg == "--dim" && i + 1 < argc) {
      vector_dim = std::stoi(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = std::stoi(argv[++i]);
    } else if (arg == "--help") {
      std::cout
          << "Usage: " << argv[0] << " [options]\n"
          << "Options:\n"
          << "  --norm TYPE      Norm type: l1, l2, linf, max, l1-rvv, l2-rvv, "
             "linf-rvv [default: linf]\n"
          << "  --quantizer TYPE Quantizer type (scalar, rvv, matrix-m4, "
             "matrix-m8) [default: scalar]\n"
          << "  --input FILE     Input CSV file (if not specified, generates "
             "random data)\n"
          << "  --output FILE    Output CSV file [default: "
             "quantized_output.csv]\n"
          << "  --scale FACTOR   Scale factor for quantization [default: 127]\n"
          << "  --vectors N      Number of vectors to generate [default: "
             "1024]\n"
          << "  --dim D          Vector dimension [default: 32]\n"
          << "  --seed S         Random seed [default: 42]\n"
          << "  --help           Show this help message\n"
          << "\n"
          << "Performance Notes:\n"
          << "  This version uses zero-allocation pointer-based quantization "
             "for optimal performance.\n"
          << "  RVV quantizers provide significant speedup on RISC-V systems "
             "with vector extensions.\n"
          << "  matrix-m4 quantizer uses direct matrix processing with "
             "built-in L∞ norm (ignores --norm option).\n";
      return 0;
    }
  }

  try {
    // Load or generate data
    std::vector<std::vector<float>> vectors;
    if (use_file_input) {
      std::cout << "Loading vectors from file: " << input_file << std::endl;
      vectors = load_vectors_from_file(input_file);
      std::cout << "Loaded " << vectors.size() << " vectors of dimension "
                << (vectors.empty() ? 0 : vectors[0].size()) << std::endl;
    } else {
      std::cout << "Generating " << n_vectors << " random vectors of dimension "
                << vector_dim << std::endl;
      vectors = generate_random_data(n_vectors, vector_dim, seed);
    }

    if (vectors.empty()) {
      throw std::runtime_error("No vectors to process");
    }

    if (quantizer_type != "scalar" && quantizer_type != "rvv" &&
        quantizer_type != "matrix-m4" && quantizer_type != "matrix-m8") {
      throw std::runtime_error(
          "Unknown quantizer type: " + quantizer_type +
          ". Supported types: scalar, rvv, matrix-m4, matrix-m8");
    }

#ifndef ENABLE_RVV
    if (quantizer_type == "rvv" || quantizer_type == "matrix-m4" ||
        quantizer_type == "matrix-m8") {
      throw std::runtime_error(
          "RVV quantizers are only available on RISC-V builds");
    }
    if (norm_type == "l1-rvv" || norm_type == "l2-rvv" ||
        norm_type == "linf-rvv") {
      throw std::runtime_error("RVV norms are only available on RISC-V builds");
    }
#endif

    const size_t actual_n_vectors = vectors.size();
    const size_t actual_vector_dim = vectors[0].size();

    // Prepare output containers
    std::vector<float> norms(actual_n_vectors);
    std::vector<int8_t> quantized_vectors(actual_n_vectors * actual_vector_dim);

    std::chrono::microseconds duration;

    if (quantizer_type == "scalar") {
      BaselineVectorQuantizer quantizer(scale_factor);
      std::cout << "Using Baseline Vector Quantizer" << std::endl;
      perform_quantization(vectors, norm_type, quantizer, norms,
                           quantized_vectors, duration);
    }
#ifdef ENABLE_RVV
    else if (quantizer_type == "rvv") {
      RVVVectorQuantizer quantizer(scale_factor);
      std::cout << "Using RISC-V Vector (RVV) Quantizer" << std::endl;
      perform_quantization(vectors, norm_type, quantizer, norms,
                           quantized_vectors, duration);
    } else if (quantizer_type == "matrix-m4") {
      MatrixRVVQuantizerM4Real quantizer(scale_factor);
      std::cout << "Using Matrix RVV M4 Real Quantizer" << std::endl;

      auto start_time = std::chrono::high_resolution_clock::now();

      // Convert to flattened format for direct matrix processing
      std::vector<float> flattened_matrix = flatten_vectors(vectors);

      // Use the quantizer's direct matrix processing (ignores norm_type)
      quantizer.quantize(flattened_matrix, norms, quantized_vectors,
                         actual_vector_dim);

      auto end_time = std::chrono::high_resolution_clock::now();
      duration = std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time);
    } else if (quantizer_type == "matrix-m8") {
      MatrixRVVQuantizerM8 quantizer(scale_factor);
      std::cout << "Using Matrix RVV M8 Quantizer" << std::endl;

      auto start_time = std::chrono::high_resolution_clock::now();

      // Convert to flattened format for direct matrix processing
      std::vector<float> flattened_matrix = flatten_vectors(vectors);

      // Use the quantizer's direct matrix processing (ignores norm_type)
      quantizer.quantize(flattened_matrix, norms, quantized_vectors,
                         actual_vector_dim);

      auto end_time = std::chrono::high_resolution_clock::now();
      duration = std::chrono::duration_cast<std::chrono::microseconds>(
          end_time - start_time);
    }
#endif
    else {
      throw std::runtime_error("Quantizer type validation failed");
    }

    if (save_output) {
      std::cout << "Saving quantized vectors to: " << output_file << std::endl;
      save_quantized_vectors(quantized_vectors, output_file, actual_n_vectors,
                             actual_vector_dim);
    }

    std::cout << "\nQuantization Summary:" << std::endl;
    std::cout << "\tQuantizer type: " << quantizer_type << std::endl;

    std::string norm_description;
    if (quantizer_type == "matrix-m4" || quantizer_type == "matrix-m8") {
      norm_description = " hardcoded Linf";
    } else {
      norm_description = norm_type;
      if (norm_type.find("-rvv") != std::string::npos) {
        norm_description += " (RVV-accelerated)";
      } else {
        norm_description += " (scalar)";
      }
    }
    std::cout << "\tNorm type: " << norm_description << std::endl;

    std::cout << "\tScale factor: " << scale_factor << std::endl;
    std::cout << "\tVectors processed: " << actual_n_vectors << std::endl;
    std::cout << "\tVector dimension: " << actual_vector_dim << std::endl;
    std::cout << "\tProcessing time: " << duration.count() << " microseconds"
              << std::endl;

    // Calculate some basic statistics
    float avg_norm =
        std::accumulate(norms.begin(), norms.end(), 0.0f) / norms.size();
    auto [min_norm, max_norm] = std::minmax_element(norms.begin(), norms.end());

    std::cout << "\tAverage norm: " << avg_norm << std::endl;
    std::cout << "\tMin norm: " << *min_norm << std::endl;
    std::cout << "\tMax norm: " << *max_norm << std::endl;

  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
