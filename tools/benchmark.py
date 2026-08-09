"""Benchmark plaintext vs encrypted inference (Module 6).

Compares accuracy, latency and ciphertext size between the plaintext
baseline and the CKKS-encrypted pipeline over the synthetic test set.

Usage (from the project root):
    python tools/train_model.py          # first, to get weights
    python tools/benchmark.py --images 5

Writes:
    artifacts/benchmark_results.json
    docs/figures/benchmark.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.baseline import PlaintextPipeline
from app.config import BENCHMARK_PATH, FIGURES_DIR, MODEL_PATH
from app.he_engine import HEEngine, create_ckks_context
from app.synthetic_data import get_data


def plot_benchmark(results: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    labels = ["plaintext", "encrypted"]
    lat = [results["plaintext"]["avg_latency_ms"],
           results["encrypted"]["avg_latency_ms"]]
    acc = [results["plaintext"]["accuracy"],
           results["encrypted"]["accuracy"]]
    colors = ["#1864ab", "#e8590c"]

    bars1 = ax1.bar(labels, lat, color=colors, alpha=0.85)
    ax1.set_yscale("log")
    ax1.set_title("Average inference latency (log scale)")
    ax1.set_ylabel("milliseconds")
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, lat):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,.1f} ms",
                 ha="center", fontsize=9)

    bars2 = ax2.bar(labels, acc, color=colors, alpha=0.85)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Classification accuracy (synthetic test set)")
    ax2.set_ylabel("accuracy")
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, acc):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                 ha="center", fontsize=9)

    fig.suptitle("Benchmark: plaintext vs CKKS-encrypted inference "
                 f"(n={results['n']} images)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description="Benchmark plaintext vs encrypted inference")
    ap.add_argument("--images", type=int, default=5,
                    help="number of images for the encrypted run (HE is slow)")
    ap.add_argument("--test-size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not MODEL_PATH.exists():
        sys.exit("artifacts/model.pt not found - run  python tools/train_model.py  first.")

    state = torch_load(MODEL_PATH)
    plain = PlaintextPipeline(state_dict=state)
    engine = HEEngine(state_dict=state)
    context = create_ckks_context()

    _, _, X_test, y_test = get_data(n_test=args.test_size, seed=args.seed)
    X_test, y_test = X_test[: args.test_size], y_test[: args.test_size]

    # ---- plaintext over the whole test set --------------------------------
    print("[plaintext] evaluating ...")
    pt_times = []
    pt_correct = 0
    for img, lab in zip(X_test, y_test):
        t0 = time.perf_counter()
        r = plain.predict(img.ravel(), measure_latency=False)
        pt_times.append((time.perf_counter() - t0) * 1000.0)
        pt_correct += int(r["class_id"] == lab)
    pt_acc = pt_correct / len(X_test)

    # ---- encrypted over a small subset ------------------------------------
    print(f"[encrypted] evaluating on {args.images} images (slow) ...")
    he_times, in_sizes, out_sizes = [], [], []
    he_correct = 0
    for i in range(min(args.images, len(X_test))):
        img = X_test[i].ravel()
        enc = engine.encrypt_vector(context, img)
        in_sizes.append(len(enc.serialize()))
        t0 = time.perf_counter()
        out = engine.encrypted_inference(enc)
        he_times.append((time.perf_counter() - t0) * 1000.0)
        out_sizes.append(len(out.serialize()))
        logits = engine.decrypt_vector(out)
        he_correct += int(np.argmax(logits) == y_test[i])
        print(f"  image {i + 1}/{min(args.images, len(X_test))}: "
              f"encrypted latency {he_times[-1]:,.0f} ms")
    he_acc = he_correct / min(args.images, len(X_test))

    results = {
        "n_plaintext": int(len(X_test)),
        "n_encrypted": int(min(args.images, len(X_test))),
        "plaintext": {
            "accuracy": float(pt_acc),
            "avg_latency_ms": float(np.mean(pt_times)),
            "min_latency_ms": float(np.min(pt_times)),
            "max_latency_ms": float(np.max(pt_times)),
        },
        "encrypted": {
            "accuracy": float(he_acc),
            "avg_latency_ms": float(np.mean(he_times)),
            "avg_input_ciphertext_bytes": float(np.mean(in_sizes)),
            "avg_output_ciphertext_bytes": float(np.mean(out_sizes)),
            "latency_overhead_x": float(np.mean(he_times) / max(np.mean(pt_times), 1e-9)),
        },
        "ckks": {
            "poly_modulus_degree": context.poly_modulus_degree(),
            "scale_bits": 40,
            "mult_depth": 7,
        },
    }
    with open(BENCHMARK_PATH, "w") as f:
        json.dump(results, f, indent=2)

    plot_benchmark(results, FIGURES_DIR / "benchmark.png")

    print("\n================ Benchmark summary ================")
    print(f"{'':28s}{'plaintext':>14s}{'encrypted':>14s}")
    print(f"{'accuracy':28s}{results['plaintext']['accuracy']:14.4f}"
          f"{results['encrypted']['accuracy']:14.4f}")
    print(f"{'avg latency (ms)':28s}{results['plaintext']['avg_latency_ms']:14.1f}"
          f"{results['encrypted']['avg_latency_ms']:14.1f}")
    print(f"{'input ciphertext (bytes)':28s}{'-':14s}"
          f"{results['encrypted']['avg_input_ciphertext_bytes']:14.0f}")
    print(f"{'output ciphertext (bytes)':28s}{'-':14s}"
          f"{results['encrypted']['avg_output_ciphertext_bytes']:14.0f}")
    print("==================================================")
    print("Results saved to artifacts/benchmark_results.json")
    print("Figure saved to docs/figures/benchmark.png")


def torch_load(path: Path):
    import torch
    return torch.load(path, map_location="cpu")


if __name__ == "__main__":
    main()
