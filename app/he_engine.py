"""TenSEAL CKKS engine for encrypted inference (Modules 2, 3).

Design notes
------------
* The trained network is a 4-layer MLP whose activation is the degree-2 ReLU
  approximation  f(x) = 0.125 * (x + 2)^2.
* CKKS adds ciphertexts for free and consumes one noise "level" per
  multiplication. To keep the required multiplicative depth low (7 levels)
  the leading coefficient 0.125 of every activation is folded into the
  *next* weight matrix. The encrypted activation is therefore just
  (x + 2)^2 -> a single ciphertext-ciphertext squaring per layer, and the
  plaintext and ciphertext pipelines compute the exact same polynomial.
* TenSEAL performs matrix-vector products on encrypted vectors with
  ``CKKSVector.mm(plain_tensor)``; additions of plaintext bias vectors and
  scalars are free. Relinearization after each multiplication is handled
  automatically by TenSEAL when the context carries relin keys.
"""
from typing import List, Optional

import numpy as np

from app.config import (CKKS_COEFF_MOD_BIT_SIZES, CKKS_GLOBAL_SCALE,
                        CKKS_POLY_MODULUS_DEGREE, RELU_LEAD_COEFF)

try:  # TenSEAL may not be installed on some machines -> fail gracefully.
    import tenseal as ts
    TENSEAL_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the local environment
    ts = None
    TENSEAL_AVAILABLE = False


# --------------------------------------------------------------------------
# Context creation (Module 2: HE scheme setup)
# --------------------------------------------------------------------------
def create_ckks_context(poly_modulus_degree: Optional[int] = None,
                        coeff_mod_bit_sizes: Optional[List[int]] = None) -> "ts.Context":
    """Create a CKKS context with the 7-level parameter set from config.

    ``encryption_type=ASYMMETRIC`` creates a public/secret key pair so the
    serialized *public* context can be handed to the server for evaluation
    while the client keeps the secret key (and therefore the ability to
    decrypt).
    """
    if not TENSEAL_AVAILABLE:
        raise RuntimeError(
            "TenSEAL is not installed. Add 'tenseal' to requirements.txt and "
            "install it, e.g.  pip install tenseal==0.3.15"
        )
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_modulus_degree or CKKS_POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes=list(coeff_mod_bit_sizes or CKKS_COEFF_MOD_BIT_SIZES),
        encryption_type=ts.ENCRYPTION_TYPE.ASYMMETRIC,
    )
    context.global_scale = CKKS_GLOBAL_SCALE
    context.generate_galois_keys()   # needed by mm() (diagonal encoding)
    context.generate_relin_keys()    # needed after each ciphertext multiply
    return context


def serialize_public_context(context) -> bytes:
    """Serialize the context WITHOUT the secret key (safe to share)."""
    return context.serialize(save_secret_key=False)


def context_from(data: bytes):
    """Rebuild a context from serialized bytes (public or full)."""
    if not TENSEAL_AVAILABLE:
        raise RuntimeError("TenSEAL is not installed.")
    return ts.context_from(data)


# --------------------------------------------------------------------------
# Encrypted inference engine (Module 3)
# --------------------------------------------------------------------------
class HEEngine:
    """Holds the *folded* plaintext weight matrices for encrypted inference.

    The engine is context-agnostic: TenSEAL plain tensors are encoded on the
    fly against whatever context the incoming ciphertext belongs to, which is
    what makes the client-owned-key flow work (the server just swaps in the
    client's public context).
    """

    LAYER_KEYS = ["fc1", "fc2", "fc3", "fc4"]

    def __init__(self, state_dict):
        if not TENSEAL_AVAILABLE:
            raise RuntimeError(
                "TenSEAL is not installed. See create_ckks_context()."
            )
        self.state_dict = state_dict
        self.matrices = self._build_plain_matrices(state_dict)

    # -- preparation ------------------------------------------------------
    def _build_plain_matrices(self, state_dict):
        """Convert Linear layer weights to TenSEAL plain tensors.

        Weight W has shape (out, in); ``CKKSVector.mm`` expects a matrix of
        shape (in, out) so we transpose it. Layers 2..4 are pre-multiplied by
        0.125 so the (x + 2)^2 activation needs no extra scaling.
        """
        matrices = []
        for i, key in enumerate(self.LAYER_KEYS):
            w = state_dict[key + ".weight"].numpy().astype(np.float64)   # (out, in)
            b = state_dict[key + ".bias"].numpy().astype(np.float64)     # (out,)
            if i >= 1:                     # fold 0.125 from previous activation
                w = w * RELU_LEAD_COEFF
            wt = w.T                       # (in, out)
            matrices.append({
                "name": key,
                "bias": b,
                "plain": ts.plain_tensor(wt, [wt.shape[0], wt.shape[1]]),
            })
        return matrices

    # -- encrypt / decrypt helpers -----------------------------------------
    def encrypt_vector(self, context, values):
        """Encrypt a flat (1D) image vector into a CKKSVector."""
        if isinstance(values, np.ndarray):
            values = values.ravel().tolist()
        return ts.ckks_vector(context, values)

    @staticmethod
    def decrypt_vector(enc):
        """Decrypt a CKKSVector to a plain numpy array."""
        return np.asarray(enc.decrypt())

    @staticmethod
    def serialize_ciphertext(enc) -> bytes:
        return enc.serialize()

    @staticmethod
    def deserialize_ciphertext(context, data: bytes):
        return ts.ckks_vector_from(context, data)

    # -- inference ---------------------------------------------------------
    def encrypted_inference(self, enc):
        """Run the 4-layer MLP on a ciphertext of the flattened 4096 image.

        Level budget per layer:
            mm(W)              -> 1 multiplication
            +bias, +2          -> free (plaintext adds)
            (.)^2              -> 1 multiplication
        Total: 3 * (1 + 1) + 1 = 7 levels (last layer has no activation).
        """
        h = enc
        for i, layer in enumerate(self.matrices):
            h = h.mm(layer["plain"])            # Linear part (1 level)
            h = h + layer["bias"].tolist()      # free
            if i < len(self.matrices) - 1:      # polynomial activation
                h = h + 2.0                     # free
                h = h * h                       # (x + 2)^2 (1 level)
        return h

    def encrypted_inference_bytes(self, enc) -> bytes:
        """Evaluate and return the serialized ciphertext of the logits."""
        out = self.encrypted_inference(enc)
        return out.serialize()
