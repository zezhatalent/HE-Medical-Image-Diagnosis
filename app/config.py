"""Central configuration for the HE medical image diagnosis demo.

Everything the server, the client demo, and the tooling needs to agree on
lives here (image size, network shape, CKKS parameters, paths). Keeping the
CKKS parameters in one place is important: the client and the server MUST
use identical parameters or ciphertexts will not interoperate.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DOCS_DIR = ROOT_DIR / "docs"
FIGURES_DIR = DOCS_DIR / "figures"
MODEL_PATH = ARTIFACTS_DIR / "model.pt"
BENCHMARK_PATH = ARTIFACTS_DIR / "benchmark_results.json"
TRAIN_METRICS_PATH = ARTIFACTS_DIR / "train_metrics.json"

# --------------------------------------------------------------------------
# Data / model
# --------------------------------------------------------------------------
IMG_SIZE = 64
IN_DIM = IMG_SIZE * IMG_SIZE            # 4096 (flattened input)
N_CLASSES = 2
CLASS_NAMES = ["Normal", "Abnormal"]

# 4-layer MLP over the flattened 64x64 image.
MODEL_DIMS = {"in": IN_DIM, "h1": 128, "h2": 64, "h3": 16, "out": N_CLASSES}

DATASET = {"n_train": 4000, "n_test": 1000, "seed": 42}
TRAIN = {"epochs": 20, "batch_size": 64, "lr": 1e-3, "weight_decay": 1e-4}

# --------------------------------------------------------------------------
# TenSEAL / CKKS parameters
# --------------------------------------------------------------------------
# Encrypted inference performs 7 multiplicative operations:
#   4 ciphertext-plaintext matrix multiplications (the Linear layers) and
#   3 ciphertext-ciphertext squarings (the polynomial activation). CKKS
# consumes one noise "level" per multiplication, so we need 7 working
# primes between the first prime and the special prime.
#
# poly_modulus_degree = 16384, coeff modulus 400 bits total, is comfortably
# below the Microsoft SEAL 128-bit security recommendation for 16384
# (438 bits) while keeping key generation and evaluation fast enough for a
# demo. The classic TenSEAL example [60, 40, 40, 60] @ 8192 only provides 2
# levels and is shown in the README as the minimal starting pattern.
CKKS_POLY_MODULUS_DEGREE = 16384
CKKS_COEFF_MOD_BIT_SIZES = [60, 40, 40, 40, 40, 40, 40, 40, 60]
CKKS_GLOBAL_SCALE = 2 ** 40
CKKS_MULT_DEPTH = len(CKKS_COEFF_MOD_BIT_SIZES) - 2

# --------------------------------------------------------------------------
# Polynomial ReLU approximation
# --------------------------------------------------------------------------
# We replace ReLU with the degree-2 polynomial
#     f(x) = 0.125 * (x + 2)^2  ==  0.125*x^2 + 0.5*x + 0.5
# which is the Hermite-style quadratic fit of ReLU over [-2, 2]: it matches
# both the value and the slope of ReLU at x = -2 (0, 0) and x = 2 (2, 1).
#
# Coefficient order is ascending degree (TenSEAL ``polyval`` convention):
#   f(x) = coeffs[0] + coeffs[1]*x + coeffs[2]*x^2
RELU_COEFFS = [0.5, 0.5, 0.125]
# Leading coefficient 0.125 is folded into the *next* weight matrix at
# inference time so the encrypted activation is just (x + 2)^2
# (one multiplication instead of two), which halves the multiplicative depth.
RELU_LEAD_COEFF = RELU_COEFFS[-1]

# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------
APP_HOST = "0.0.0.0"
APP_PORT = 8000
