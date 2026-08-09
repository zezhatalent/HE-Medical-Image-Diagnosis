"""Baseline CNN (Module 1).

The network is a 4-layer fully-connected (MLP) classifier over the flattened
64x64 grayscale image. It deliberately contains *no* convolutional layers so
that, under homomorphic encryption, every Linear layer maps directly onto a
single TenSEAL ciphertext-plaintext matrix multiplication.

The activation is the degree-2 polynomial approximation of ReLU
    f(x) = 0.125 * (x + 2)^2
used BOTH during training and during encrypted inference, so the plaintext
baseline and the ciphertext pipeline compute the exact same function (the
only difference is the tiny CKKS approximation noise).
"""
import torch
import torch.nn as nn

from app.config import N_CLASSES, RELU_LEAD_COEFF


def poly_relu(x: torch.Tensor) -> torch.Tensor:
    """Degree-2 ReLU approximation, CKKS-friendly.

    f(x) = 0.125*(x + 2)^2   (matches ReLU value+slope at x=-2 and x=2).
    """
    return RELU_LEAD_COEFF * (x + 2.0) ** 2


class PolyReLU(nn.Module):
    """nn.Module wrapper around :func:`poly_relu`."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return poly_relu(x)


class SimpleCNN4(nn.Module):
    """4-layer MLP classifier over a flattened 64x64 (4096-d) image.

    Layer 1: Linear(4096 -> 128) + approx-ReLU
    Layer 2: Linear(128  -> 64)  + approx-ReLU
    Layer 3: Linear(64   -> 16)  + approx-ReLU
    Layer 4: Linear(16   -> 2)   (logits, no activation)
    """

    def __init__(self, in_dim: int = 4096, h1: int = 128, h2: int = 64,
                 h3: int = 16, n_classes: int = N_CLASSES):
        super().__init__()
        self.in_dim = in_dim
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        self.fc4 = nn.Linear(h3, n_classes)
        self.act = PolyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)          # (B, 4096)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        return self.fc4(x)                          # (B, 2) logits

    def linear_layer_names(self):
        """Ordered names of the Linear layers (matches the HE engine)."""
        return ["fc1", "fc2", "fc3", "fc4"]
