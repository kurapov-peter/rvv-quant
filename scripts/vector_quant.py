import numpy as np
from typing import Tuple
import argparse

norms = {
    "L1": lambda v: np.linalg.norm(v, ord=1),
    "L2": lambda v: np.linalg.norm(v, ord=2),
    "LInf": lambda v: np.linalg.norm(v, ord=np.inf)
}


class Fp32ToInt8VectorQuantizer:

    def __init__(self, norm, scale_factor=np.iinfo(np.int8).max):
        self.norm = norm
        self.scale_factor = scale_factor

    def quantize(self, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Quantize the input matrix vector wise."""
        norms = np.apply_along_axis(self.norm, 1, matrix).astype(
            np.float32)  # Apply norm along each vector
        quantized = np.rint(matrix * self.scale_factor /
                            norms[:, np.newaxis]).astype(np.int8)
        return norms, quantized

    def dequantize(self, quantized: np.ndarray,
                   norms: np.ndarray) -> np.ndarray:
        """Dequantize the input matrix vector wise."""
        dequantized = quantized.astype(
            np.float32) / self.scale_factor * norms[:, np.newaxis]
        return dequantized


def generate_random_data(n_vectors: int,
                         vector_dim: int,
                         seed: int = 42,
                         scale: float = 1.0) -> np.ndarray:
    """Generate deterministic test data for vector quantization."""
    np.random.seed(seed)
    return np.random.rand(n_vectors, vector_dim) * scale


def calculate_quantization_error(original: np.ndarray, quantized: np.ndarray,
                                 norms: np.ndarray) -> dict:
    errors = {}
    diff = original - quantized

    # Global error metrics
    errors['mse'] = np.mean(diff**2)
    errors['rmse'] = np.sqrt(errors['mse'])
    errors['max_error'] = np.max(np.abs(diff))
    errors['mean_error'] = np.mean(np.abs(diff))

    # Per-vector error metrics
    errors['per_vector_mse'] = np.mean(diff**2, axis=1)
    errors['per_vector_rmse'] = np.sqrt(errors['per_vector_mse'])

    # Standard relative error for vector-wise quantization
    per_vector_l2_error = np.linalg.norm(diff, axis=1)  # L2 error per vector
    per_vector_l2_norm = np.linalg.norm(original, axis=1)  # L2 norm per vector
    errors['per_vector_relative_error'] = per_vector_l2_error / (
        per_vector_l2_norm + 1e-10)
    errors['avg_relative_error_standard'] = np.mean(
        errors['per_vector_relative_error'])

    # SNR-based metrics
    signal_power = np.mean(original**2, axis=1)
    noise_power = np.mean(diff**2, axis=1)
    errors['snr_db'] = 10 * np.log10(signal_power / (noise_power + 1e-10))
    errors['avg_snr_db'] = np.mean(errors['snr_db'])

    # NMSE (Normalized Mean Square Error)
    errors['nmse'] = noise_power / (signal_power + 1e-10)
    errors['avg_nmse'] = np.mean(errors['nmse'])

    return errors


parser = argparse.ArgumentParser(description="Vector Quantization")
parser.add_argument("--norm",
                    type=str,
                    choices=list(norms.keys()),
                    default="L2",
                    help="Norm to use for quantization (default: L2)")
parser.add_argument("--scale-factor",
                    type=int,
                    default=127,
                    help="Scale factor for quantization (default: 127)")
parser.add_argument("--n-vectors",
                    type=int,
                    default=1024,
                    help="Number of vectors to generate (default: 1024)")
parser.add_argument("--vector-dim",
                    type=int,
                    default=32,
                    help="Dimension of each vector (default: 32)")
parser.add_argument("--verbose",
                    action='store_true',
                    help="Enable verbose output")
parser.add_argument("--data-scaling-factor",
                    type=float,
                    default=1.0,
                    help="Scaling factor for generated data (default: 1.0)")
parser.add_argument("--normalize-data",
                    action='store_true',
                    help="Normalize data before quantization (default: False)")
parser.add_argument(
    "--input-file",
    type=str,
    default=None,
    help=
    "Path to input file containing vectors (optional, overrides generation)")
parser.add_argument(
    "--output-file",
    type=str,
    default="quantized_vectors.txt",
    help="File to save quantized vectors (default: quantized_vectors.txt)")
args = parser.parse_args()

if __name__ == "__main__":
    if args.input_file:
        vectors = np.loadtxt(args.input_file, delimiter=",").astype(np.float32)
        actual_n_vectors = vectors.shape[0]
        actual_vector_dim = vectors.shape[1]
    else:
        vectors = generate_random_data(args.n_vectors,
                                       args.vector_dim,
                                       seed=42,
                                       scale=args.data_scaling_factor)
        actual_n_vectors = args.n_vectors
        actual_vector_dim = args.vector_dim

    if args.normalize_data:
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    quantizer = Fp32ToInt8VectorQuantizer(norms[args.norm],
                                          scale_factor=args.scale_factor)

    norms, quantized = quantizer.quantize(vectors)
    dequantized = quantizer.dequantize(quantized, norms)

    if args.verbose:
        print("Original vectors:")
        print(vectors)
        print("Quantized vectors:")
        print(quantized)
        print("Dequantized vectors:")
        print(dequantized)
        print("Norms:")
        print(norms)

    if args.output_file:
        np.savetxt(args.output_file, quantized, fmt="%d", delimiter=",")
        print(f"Quantized vectors saved to {args.output_file}")

    errors = calculate_quantization_error(vectors, dequantized, norms)

    # Print configuration
    print("=" * 60)
    print("VECTOR QUANTIZATION RESULTS")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Norm type:         {args.norm}")
    print(f"  Scale factor:      {args.scale_factor}")
    print(f"  Number of vectors: {actual_n_vectors}")
    print(f"  Vector dimension:  {actual_vector_dim}")
    print()

    # Print error metrics organized by category
    print("GLOBAL ERROR METRICS:")
    print("-" * 30)
    print(f"  RMSE:              {errors['rmse']:.6f}")
    print(f"  MSE:               {errors['mse']:.6f}")
    print(f"  Mean Error:        {errors['mean_error']:.6f}")
    print(f"  Max Error:         {errors['max_error']:.6f}")
    print()

    print("RELATIVE ERROR METRICS:")
    print("-" * 30)
    print(
        f"  Avg Relative Error (Standard): {errors['avg_relative_error_standard']:.6f}"
    )
    print()

    print("SIGNAL-TO-NOISE METRICS:")
    print("-" * 30)
    print(f"  Average SNR:       {errors['avg_snr_db']:.2f} dB")
    print(f"  Average NMSE:      {errors['avg_nmse']:.6f}")
    print()

    print("PER-VECTOR STATISTICS:")
    print("-" * 30)
    print(f"  RMSE - Min:        {np.min(errors['per_vector_rmse']):.6f}")
    print(f"  RMSE - Max:        {np.max(errors['per_vector_rmse']):.6f}")
    print(f"  RMSE - Mean:       {np.mean(errors['per_vector_rmse']):.6f}")
    print(f"  RMSE - Std:        {np.std(errors['per_vector_rmse']):.6f}")
    print()
    print(
        f"  Relative Error - Min: {np.min(errors['per_vector_relative_error']):.6f}"
    )
    print(
        f"  Relative Error - Max: {np.max(errors['per_vector_relative_error']):.6f}"
    )
    print(
        f"  Relative Error - Std: {np.std(errors['per_vector_relative_error']):.6f}"
    )
    print()
    print(f"  SNR - Min:         {np.min(errors['snr_db']):.2f} dB")
    print(f"  SNR - Max:         {np.max(errors['snr_db']):.2f} dB")
    print(f"  SNR - Std:         {np.std(errors['snr_db']):.2f} dB")
    print()

    # Quality assessment
    print("QUALITY ASSESSMENT:")
    print("-" * 30)
    if errors['rmse'] < 0.1:
        quality = "Excellent"
    elif errors['rmse'] < 0.5:
        quality = "Good"
    elif errors['rmse'] < 1.0:
        quality = "Fair"
    else:
        quality = "Poor"
    print(f"  Overall Quality:   {quality} (RMSE: {errors['rmse']:.6f})")

    # Count vectors with different quality levels
    excellent_count = np.sum(errors['per_vector_rmse'] < 0.1)
    good_count = np.sum((errors['per_vector_rmse'] >= 0.1)
                        & (errors['per_vector_rmse'] < 0.5))
    fair_count = np.sum((errors['per_vector_rmse'] >= 0.5)
                        & (errors['per_vector_rmse'] < 1.0))
    poor_count = np.sum(errors['per_vector_rmse'] >= 1.0)

    print(f"  Vector Quality Distribution:")
    print(
        f"    Excellent (<0.1):  {excellent_count:4d} ({100*excellent_count/actual_n_vectors:5.1f}%)"
    )
    print(
        f"    Good (0.1-0.5):    {good_count:4d} ({100*good_count/actual_n_vectors:5.1f}%)"
    )
    print(
        f"    Fair (0.5-1.0):    {fair_count:4d} ({100*fair_count/actual_n_vectors:5.1f}%)"
    )
    print(
        f"    Poor (>=1.0):      {poor_count:4d} ({100*poor_count/actual_n_vectors:5.1f}%)"
    )
    print("=" * 60)
