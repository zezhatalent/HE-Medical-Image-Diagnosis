"""Plaintext inference pipeline used as the baseline (Module 1 / 5).

The plaintext path exists only to (a) train/evaluate the model and (b) give
the dashboard and the benchmark tool a reference to compare the encrypted
results against. It uses the exact same network and the exact same
polynomial activation as the encrypted pipeline.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from app.config import CLASS_NAMES, MODEL_DIMS
from app.models import SimpleCNN4


class PlaintextPipeline:
    """Wrap the torch model with a small predict() API."""

    def __init__(self, state_dict=None, dims=None):
        d = dims or MODEL_DIMS
        self.model = SimpleCNN4(in_dim=d["in"], h1=d["h1"], h2=d["h2"],
                                h3=d["h3"], n_classes=d["out"])
        self.model.eval()
        if state_dict is not None:
            self.model.load_state_dict(state_dict)

    @torch.no_grad()
    def predict(self, image_flat, measure_latency: bool = True) -> dict:
        """Classify one flattened image (np.ndarray shape (4096,), [0,1])."""
        t0 = time.perf_counter()
        x = torch.from_numpy(np.asarray(image_flat, dtype=np.float32)).unsqueeze(0)
        logits = self.model(x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        logits_np = logits.numpy().ravel()
        probs = F.softmax(torch.from_numpy(logits_np), dim=0).numpy()
        cls = int(np.argmax(probs))
        result = {
            "class_id": cls,
            "class_name": CLASS_NAMES[cls],
            "confidence": float(probs[cls]),
            "logits": logits_np.tolist(),
            "probabilities": probs.tolist(),
        }
        if measure_latency:
            result["latency_ms"] = elapsed_ms
        return result

    @torch.no_grad()
    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """Return logits for an (N, 1, 64, 64) image batch."""
        return self.model(torch.from_numpy(X.astype(np.float32))).numpy()

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        """Test-set accuracy on (N,1,H,W) images with int labels."""
        logits = self.predict_batch(X)
        preds = logits.argmax(axis=1)
        return float((preds == y).mean())
