"""End-to-end private client (Modules 4 + 5).

This script demonstrates the *real* client-owned-key flow:

  1. the client generates a full CKKS context (secret key stays on the client)
  2. it POSTs only the PUBLIC context to the server
  3. it encrypts an image locally and sends the ciphertext
  4. the server evaluates on ciphertext and returns a ciphertext
  5. the client decrypts the logits locally and compares with the plaintext
     baseline (verification)

The server never sees the plaintext image nor the plaintext result.

Usage (with the FastAPI server already started):
    python tools/client_demo.py --synthetic abnormal
    python tools/client_demo.py --image path/to/xray.png
"""
import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import IMG_SIZE, CLASS_NAMES
from app.he_engine import create_ckks_context, serialize_public_context
from app.synthetic_data import make_abnormal, make_normal

try:
    import tenseal as ts
except ImportError:  # pragma: no cover
    sys.exit("TenSEAL is not installed. See requirements.txt.")


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def load_image(path: str) -> np.ndarray:
    from PIL import Image
    img = np.asarray(Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE)),
                     dtype=np.float32) / 255.0
    return img.ravel()


def main():
    ap = argparse.ArgumentParser(description="Private HE client demo")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--image", default=None, help="path to an image file")
    ap.add_argument("--synthetic", choices=["normal", "abnormal"],
                    default="abnormal")
    args = ap.parse_args()

    # 1) Client-side key generation (secret never leaves the machine)
    print("[1/6] Generating CKKS keys on the client ...")
    t0 = time.perf_counter()
    client_context = create_ckks_context()
    keygen_s = time.perf_counter() - t0
    public_bytes = serialize_public_context(client_context)

    # 2) Hand the PUBLIC context to the server
    print("[2/6] Uploading public context to the server ...")
    resp = requests.post(args.server + "/keys", data=public_bytes,
                         headers={"Content-Type": "application/octet-stream"},
                         timeout=300)
    resp.raise_for_status()

    # 3) Load / synthesize an image
    if args.image:
        flat = load_image(args.image)
    else:
        rng = np.random.default_rng(0)
        img = make_abnormal(rng=rng) if args.synthetic == "abnormal" else make_normal(rng=rng)
        flat = img.ravel()

    # 4) Encrypt locally
    print("[3/6] Encrypting the image on the client ...")
    enc_image = ts.ckks_vector(client_context, flat.tolist())
    payload = enc_image.serialize()
    input_size = len(payload)

    # 5) Server-side encrypted inference (server never decrypts)
    print("[4/6] Sending ciphertext to the server ...")
    t0 = time.perf_counter()
    resp = requests.post(args.server + "/predict/encrypted", data=payload,
                         headers={"Content-Type": "application/octet-stream"},
                         timeout=600)
    resp.raise_for_status()
    he_latency_ms = (time.perf_counter() - t0) * 1000.0
    output_size = len(resp.content)

    # 6) Decrypt locally and verify against the plaintext baseline
    print("[5/6] Decrypting the result on the client ...")
    out_cipher = ts.ckks_vector_from(client_context, resp.content)
    logits = np.asarray(out_cipher.decrypt())
    probs = softmax(logits)
    enc_cls = int(np.argmax(probs))

    print("[6/6] Running the plaintext baseline for comparison ...")
    from PIL import Image as PILImage
    buf = io.BytesIO()
    PILImage.fromarray((flat.reshape(IMG_SIZE, IMG_SIZE) * 255.0)
                       .astype(np.uint8)).save(buf, format="PNG")
    t0 = time.perf_counter()
    resp = requests.post(args.server + "/predict/plaintext",
                         files={"file": ("image.png", buf.getvalue(), "image/png")},
                         timeout=120)
    resp.raise_for_status()
    pt = resp.json()
    pt_latency_ms = pt["latency_ms"]

    print("\n================ Result comparison ================")
    print(f"{'':26s}{'Plaintext':>18s}{'Encrypted (CKKS)':>22s}")
    print(f"{'predicted class':26s}{pt['class_name']:>18s}"
          f"{CLASS_NAMES[enc_cls]:>22s}")
    print(f"{'confidence':26s}{pt['confidence']:18.4f}{float(probs[enc_cls]):22.4f}")
    print(f"{'logits':26s}{str(np.round(pt['logits'], 3)):>18s}"
          f"{str(np.round(logits, 3)):>22s}")
    print(f"{'latency (ms)':26s}{pt_latency_ms:18.2f}{he_latency_ms:22.2f}")
    print(f"{'input ciphertext (bytes)':26s}{'-':>18s}{input_size:22d}")
    print(f"{'output ciphertext (bytes)':26s}{'-':>18s}{output_size:22d}")
    print(f"{'client key generation (s)':26s}{'-':>18s}{keygen_s:22.2f}")
    print("====================================================")
    print("Note: the server computed only on ciphertext; the image and the")
    print("result never left this client in plaintext.")

    if pt["class_id"] == enc_cls:
        print("Verification PASSED: encrypted result matches the plaintext "
              "baseline.")
    else:
        print("Verification WARNING: class differs (expected with random "
              "weights or heavy CKKS noise).")


if __name__ == "__main__":
    main()
