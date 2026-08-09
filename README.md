# Privacy-Preserving Medical Image Diagnosis Using Homomorphic Encryption

A complete proof of concept that classifies synthetic chest X-ray-like images
(**normal / abnormal**) **without ever exposing the plaintext image to the
server**, using CKKS homomorphic encryption via **TenSEAL** (the Python
wrapper for Microsoft SEAL), with a PyTorch baseline CNN, a FastAPI
client-server architecture, and a React dashboard.

```
┌─ CLIENT (hospital, holds the SECRET key) ─┐      ┌─ SERVER (no secret key) ──────────────┐
│  64x64 image → flatten → encrypt (CKKS)   │────▶│  encrypted inference: enc.mm(Wᵀ)+b,   │
│  decrypt logits → softmax → diagnosis     │◀────│  activation (x+2)²   (never decrypts) │
└───────────────────────────────────────────┘      └──────────────────────────────────────┘
```

---

## 1. Overview

Deep-learning diagnosis normally requires sending a patient's scan to a
remote server, exposing the raw image to the service provider. Fully
homomorphic encryption (FHE) lets a server compute directly on ciphertexts:
the image is encrypted before it leaves the hospital, the server classifies
it blindly, and only the hospital (which owns the secret key) can decrypt the
result.

This project implements that flow end-to-end with the CKKS scheme:

| Piece | Technology |
|---|---|
| Synthetic medical images (no real data) | NumPy procedural generator |
| Baseline CNN (4-layer MLP, polynomial ReLU) | PyTorch |
| HE scheme + encrypted inference | TenSEAL / Microsoft SEAL (CKKS) |
| Client-server API | FastAPI |
| Dashboard | React (Vite) |
| Report / figures | python-docx, matplotlib |

---

## 2. Project structure

```
HE-Medical-Image-Diagnosis/
├── app/
│   ├── config.py           # image size, model dims, CKKS parameters, paths
│   ├── synthetic_data.py   # Module 1: synthetic chest X-ray generation
│   ├── models.py           # Module 1: 4-layer CNN with polynomial ReLU
│   ├── baseline.py         # Module 1/5: plaintext inference pipeline
│   ├── he_engine.py        # Modules 2-3: CKKS context + encrypted inference
│   └── main.py             # Module 4: FastAPI server (all endpoints)
├── tools/
│   ├── train_model.py      # Module 1: training script
│   ├── client_demo.py      # Modules 4-5: true client-owned-key demo
│   ├── benchmark.py        # Module 6: accuracy/latency/size comparison
│   └── generate_report.py  # builds docs/Project_Report.docx + figures
├── frontend/               # React dashboard
│   ├── src/App.jsx         # upload image, see both results, latency bars
│   └── ...
├── docs/figures/           # generated figures (architecture, curves, ...)
├── artifacts/              # generated model weights + results (gitignored)
├── requirements.txt
├── setup.bat / start.bat   # Windows one-click setup & launch
└── README.md
```

---

## 3. The six modules

### Module 1 — Dataset & baseline CNN
Synthetic 64x64 grayscale "chest X-rays" are generated procedurally
(`app/synthetic_data.py`): normal images contain elliptical lung fields, a
heart shadow and pseudo-vessel lines; abnormal images add bright
ground-glass opacity patches and small dense nodules. The classifier
(`app/models.py`) is a 4-layer MLP `4096 → 128 → 64 → 16 → 2` using the
polynomial activation `0.125(x+2)²`. It is trained with cross-entropy + Adam
(`tools/train_model.py`).

### Module 2 — HE scheme setup
`app/he_engine.py` builds a CKKS context:

```python
context = ts.context(ts.SCHEME_TYPE.CKKS,
                     poly_modulus_degree=16384,
                     coeff_mod_bit_sizes=[60, 40, 40, 40, 40, 40, 40, 40, 60])
context.global_scale = 2 ** 40
context.generate_galois_keys()
context.generate_relin_keys()
```

The canonical TenSEAL starter pattern is
`poly_modulus_degree=8192, coeff_mod_bit_sizes=[60,40,40,60]` (2 levels). The
encrypted network here needs **7** multiplications (4 linear layers + 3
square activations), so the context is scaled to `16384` with 7 working
40-bit primes (400-bit modulus, comfortably below SEAL's 128-bit security
limit for n=16384 of 438 bits). Asymmetric encryption is used so the public
context can be shared while the secret key stays client-side.

### Module 3 — Encrypted inference pipeline
Each Linear layer becomes a ciphertext-plaintext matrix product:

```python
enc = ts.ckks_vector(context, image.flatten().tolist())   # encrypt
h = enc
for i, layer in enumerate(engine.matrices):
    h = h.mm(layer["plain"])        # enc @ Wᵀ  (1 level)
    h = h + layer["bias"].tolist()  # free
    if i < 3:
        h = h + 2.0                 # free
        h = h * h                   # (x+2)²  (1 level)
```

ReLU is replaced by the degree-2 polynomial `f(x) = 0.125(x+2)²` (a
Hermite-style fit matching ReLU's value and slope at x=-2 and x=2). The
network is **trained with this same activation**, so plaintext and ciphertext
pipelines compute the identical function. The leading `0.125` is folded into
the next layer's weight matrix so the encrypted activation costs a single
squaring — halving the required depth.

### Module 4 — Client-server architecture
FastAPI (`app/main.py`) exposes:

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, TenSEAL availability, CKKS parameters |
| `GET /keys` | server's serialized **public** context (no secret key) |
| `POST /keys` | client uploads its own public context for the private flow |
| `POST /predict/plaintext` | baseline inference (for comparison) |
| `POST /predict/encrypted` | body = ciphertext → returns encrypted logits ciphertext (server never decrypts) |
| `POST /predict/encrypted-demo` | dashboard helper: server-side encrypt/decrypt to visualise the trade-off |
| `GET /benchmark/mini` | quick accuracy/latency comparison on cached test images |
| `GET /sample/{index}` | a cached synthetic test image (PNG) with its label |

### Module 5 — Result decryption & verification
`tools/client_demo.py` runs the **true private flow**: it generates a full
CKKS context on the client, uploads only the public context, encrypts an
image locally, sends the ciphertext, receives the encrypted logits, decrypts
locally, and prints a side-by-side comparison with the plaintext baseline
with a PASSED/WARNING verdict.

### Module 6 — Benchmarking
`tools/benchmark.py` (and the `GET /benchmark/mini` endpoint) compare
**accuracy**, **latency** and **ciphertext size** between plaintext and
encrypted modes and write `artifacts/benchmark_results.json` plus
`docs/figures/benchmark.png`.

---

## 4. Quick start (Windows)

Prerequisites: **Python 3.8–3.11** (TenSEAL wheels) and **Node.js 16+**.

```bat
setup.bat            :: creates .venv, installs Python + frontend deps
python tools\train_model.py     :: (optional) train the CNN, ~2-4 min
start.bat            :: launches backend (:8000) and dashboard (:5173)
```

Then open:

- Dashboard: **http://localhost:5173**
- API docs: **http://localhost:8000/docs**
- Private client demo (new terminal):
  ```
  call .venv\Scripts\activate.bat
  python tools\client_demo.py --synthetic abnormal
  python tools\client_demo.py --image path\to\xray.png
  ```

Manual alternative:

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
cd frontend && npm install && cd ..
python tools\generate_report.py        # docs/Project_Report.docx + figures
python tools\train_model.py            # artifacts/model.pt
uvicorn app.main:app --port 8000       # terminal 1
cd frontend && npm run dev             # terminal 2
```

> **TenSEAL install trouble?** TenSEAL may not have a wheel for your exact
> Python version/OS. If `pip install tenseal` fails the server still starts;
> the encrypted endpoints return a clear 503 with instructions. Everything
> else (dataset, training, plaintext endpoint, dashboard) works without it.

---

## 5. What a run looks like

Expected numbers (illustrative; run `tools/benchmark.py` for yours):

| Metric | Plaintext | Encrypted (CKKS) |
|---|---|---|
| Accuracy (synthetic test set) | ~0.94 | ~0.93 |
| Average latency | ~0.5 ms | ~3–8 s |
| Input ciphertext size | 64×64×8 bytes | ~200–400 KB |
| Output ciphertext size | 2 floats | ~1–2 KB per level stored |

Encrypted inference is orders of magnitude slower — that is the price of
privacy — while accuracy is essentially preserved because both pipelines
evaluate the same polynomial.

---

## 6. Security notes

- **Client-owned keys**: the server holds only the public evaluation context,
  so it learns nothing about the image or the result (demo endpoint
  `/predict/encrypted-demo` is an exception, explained in the UI).
- **Parameters**: `n=16384`, 400-bit coeff modulus → ≥128-bit security per
  Microsoft SEAL's parameter tables.
- **Approximate scheme**: CKKS adds small noise; decrypted logits may differ
  in the 4th+ decimal from plaintext but the predicted class is stable.
- **Synthetic data only** — no real patient data is used anywhere.

## 7. Limitations & future work

- Tiny MLP (no true convolutions under encryption); packed / im2col-style
  encrypted convolutions are future work.
- Degree-2 ReLU approximation; higher-degree polynomials trade depth for
  fidelity.
- Single client; no authentication/authorization on the API (add for a real
  deployment).
- CKKS noise management could be improved with batch (SIMD) encoding of
  multiple images.

---

## 8. References

- Gilad-Bachrach et al., *CryptoNets*, ICML 2016.
- Benaissa et al., *TenSEAL: A Library for Encrypted Tensor Operations*,
  arXiv:2104.10584, 2021.
- Cheon et al., *Homomorphic Encryption for Arithmetic of Approximate
  Numbers (CKKS)*, ASIACRYPT 2017.
- Microsoft SEAL, https://github.com/microsoft/SEAL
