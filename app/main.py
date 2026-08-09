"""FastAPI server: plaintext and encrypted inference endpoints (Module 4).

Privacy model
-------------
* ``/predict/plaintext``      - baseline only, for comparison.
* ``/predict/encrypted``      - the *real* private flow: the client owns the
  CKKS secret key. The client POSTs its PUBLIC context to ``/keys`` once,
  encrypts the image locally, sends the ciphertext here, and the server
  evaluates on ciphertext (it never sees the plaintext image or the result)
  and returns a serialized ciphertext the client decrypts locally.
* ``/predict/encrypted-demo`` - convenience endpoint for the React dashboard.
  Because browsers cannot run TenSEAL, the single-machine demo encrypts /
  decrypts server-side purely to visualise the accuracy / latency trade-off.

Module 5 (verification) is exercised by comparing the decrypted result
against the plaintext baseline; see ``tools/client_demo.py``.
"""
import base64
import io
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image

from app.baseline import PlaintextPipeline
from app.config import (ARTIFACTS_DIR, CLASS_NAMES, CKKS_COEFF_MOD_BIT_SIZES,
                        CKKS_GLOBAL_SCALE, CKKS_POLY_MODULUS_DEGREE,
                        FIGURES_DIR, IMG_SIZE, IN_DIM, MODEL_DIMS, MODEL_PATH)
from app.he_engine import (HEEngine, TENSEAL_AVAILABLE, context_from,
                           create_ckks_context, serialize_public_context)
from app.synthetic_data import get_data

# --------------------------------------------------------------------------
# Shared (module-level) application state
# --------------------------------------------------------------------------
APP_STATE: dict = {}


def _load_model_state_dict():
    """Load trained weights if present; otherwise use fresh random weights.

    Random weights keep the demo runnable end-to-end before training, but
    accuracy will be ~50% until ``python tools/train_model.py`` is run.
    """
    import torch

    if MODEL_PATH.exists():
        state = torch.load(MODEL_PATH, map_location="cpu")
        return state, True
    from app.models import SimpleCNN4

    d = MODEL_DIMS
    model = SimpleCNN4(in_dim=d["in"], h1=d["h1"], h2=d["h2"],
                       h3=d["h3"], n_classes=d["out"])
    return model.state_dict(), False


@asynccontextmanager
async def lifespan(app: FastAPI):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    state_dict, trained = _load_model_state_dict()
    APP_STATE["state_dict"] = state_dict
    APP_STATE["trained"] = trained
    APP_STATE["plain"] = PlaintextPipeline(state_dict=state_dict)

    if TENSEAL_AVAILABLE:
        print("Creating CKKS context (key generation can take ~30s)...")
        APP_STATE["engine"] = HEEngine(state_dict=state_dict)
        # Full context (with secret) for the dashboard demo endpoint.
        APP_STATE["server_context"] = create_ckks_context()
        # Public context used to evaluate ciphertexts sent by real clients;
        # replaced when a client POSTs its own public context to /keys.
        APP_STATE["eval_context"] = APP_STATE["server_context"]
        print("CKKS context ready:", CKKS_COEFF_MOD_BIT_SIZES,
              "@", CKKS_POLY_MODULUS_DEGREE)
    else:
        APP_STATE["engine"] = None
        APP_STATE["server_context"] = None
        APP_STATE["eval_context"] = None
        print("WARNING: TenSEAL not installed - encrypted endpoints disabled.")

    _, _, X_test, y_test = get_data()
    n = min(30, len(X_test))
    APP_STATE["test_images"] = [X_test[i].ravel() for i in range(n)]
    APP_STATE["test_labels"] = y_test[:n].tolist()
    yield


app = FastAPI(
    title="Privacy-Preserving Medical Image Diagnosis (Homomorphic Encryption)",
    description="FastAPI server with plaintext + CKKS-encrypted inference "
                "for synthetic chest X-ray classification.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Label", "X-Index", "X-Latency-Ms"],
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _require_he():
    if not TENSEAL_AVAILABLE:
        raise HTTPException(status_code=503, detail=(
            "TenSEAL is not installed. Run:  pip install tenseal==0.3.15  "
            "(see requirements.txt)."))


def _preprocess_image(data: bytes) -> np.ndarray:
    """Decode an uploaded image to a flattened 4096-d vector in [0, 1]."""
    try:
        img = Image.open(io.BytesIO(data)).convert("L").resize((IMG_SIZE, IMG_SIZE))
    except Exception as exc:  # invalid / truncated file
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr.ravel()


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


# --------------------------------------------------------------------------
# Info / keys
# --------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "HE-Medical-Image-Diagnosis",
        "tenseal_available": TENSEAL_AVAILABLE,
        "model_trained": APP_STATE.get("trained", False),
        "endpoints": [
            "GET  /health",
            "GET  /keys",
            "POST /keys",
            "POST /predict/plaintext",
            "POST /predict/encrypted",
            "POST /predict/encrypted-demo",
            "GET  /sample/{index}",
            "GET  /benchmark/mini",
        ],
        "interactive_docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "tenseal_available": TENSEAL_AVAILABLE,
        "model_trained": APP_STATE.get("trained", False),
        "image_size": IMG_SIZE,
        "input_dim": IN_DIM,
        "classes": CLASS_NAMES,
        "ckks": {
            "scheme": "CKKS",
            "poly_modulus_degree": CKKS_POLY_MODULUS_DEGREE,
            "coeff_mod_bit_sizes": CKKS_COEFF_MOD_BIT_SIZES,
            "global_scale": float(CKKS_GLOBAL_SCALE),
            "mult_depth": len(CKKS_COEFF_MOD_BIT_SIZES) - 2,
        },
    }


@app.get("/keys")
def get_public_keys():
    """Return the server's serialized PUBLIC context (no secret key).

    A client using these keys can encrypt and send, but cannot decrypt - the
    secret stays on this machine. For the fully private flow use
    ``tools/client_demo.py``, which generates its own keys and posts its
    public context to ``POST /keys``.
    """
    _require_he()
    pub = serialize_public_context(APP_STATE["server_context"])
    return JSONResponse({
        "context_b64": base64.b64encode(pub).decode("ascii"),
        "poly_modulus_degree": CKKS_POLY_MODULUS_DEGREE,
        "coeff_mod_bit_sizes": CKKS_COEFF_MOD_BIT_SIZES,
        "note": ("This is the public (evaluation) context; it contains no "
                 "secret key, so clients that use it CANNOT decrypt the "
                 "result. Use tools/client_demo.py for true client-side "
                 "key ownership."),
    })


@app.post("/keys")
async def set_evaluation_keys(request: Request):
    """Adopt a client-provided PUBLIC context for /predict/encrypted.

    Body: raw bytes of a TenSEAL context serialized WITHOUT the secret key.
    After this call the server can evaluate ciphertexts produced by that
    client, but still cannot decrypt them.
    """
    _require_he()
    data = await request.body()
    if not data:
        raise HTTPException(400, "Empty body: send the serialized public context bytes.")
    try:
        ctx = context_from(data)
    except Exception as exc:
        raise HTTPException(400, f"Could not parse public context: {exc}")
    APP_STATE["eval_context"] = ctx
    return {"status": "ok",
            "message": "Evaluation context updated. Send ciphertexts to /predict/encrypted."}


# --------------------------------------------------------------------------
# Inference endpoints
# --------------------------------------------------------------------------
@app.post("/predict/plaintext")
async def predict_plaintext(file: UploadFile = File(...)):
    """Baseline: plaintext inference on the uploaded image."""
    data = await file.read()
    flat = _preprocess_image(data)
    t0 = time.perf_counter()
    result = APP_STATE["plain"].predict(flat, measure_latency=False)
    result["latency_ms"] = (time.perf_counter() - t0) * 1000.0
    result["mode"] = "plaintext"
    return result


@app.post("/predict/encrypted")
async def predict_encrypted(request: Request):
    """Real encrypted inference.

    Body: raw serialized CKKS ciphertext of the flattened 4096-d image
    (encrypted by the client under the public context registered via
    POST /keys). The server computes on ciphertext and returns the
    serialized encrypted logits (never decrypts). Latency is reported in the
    ``X-Latency-Ms`` response header.
    """
    _require_he()
    data = await request.body()
    if not data:
        raise HTTPException(400, "Empty ciphertext body.")
    try:
        enc = HEEngine.deserialize_ciphertext(APP_STATE["eval_context"], data)
    except Exception as exc:
        raise HTTPException(400, f"Could not parse ciphertext: {exc}")

    t0 = time.perf_counter()
    payload = APP_STATE["engine"].encrypted_inference_bytes(enc)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return Response(
        content=payload,
        media_type="application/octet-stream",
        headers={"X-Latency-Ms": f"{latency_ms:.3f}",
                 "X-Output-Size-Bytes": str(len(payload))},
    )


@app.post("/predict/encrypted-demo")
async def predict_encrypted_demo(file: UploadFile = File(...)):
    """Single-machine demo used by the React dashboard.

    Encrypts, evaluates and decrypts server-side so a browser can visualise
    the encrypted-vs-plaintext trade-off without running TenSEAL.
    """
    _require_he()
    data = await file.read()
    flat = _preprocess_image(data)

    # plaintext baseline
    t0 = time.perf_counter()
    pt = APP_STATE["plain"].predict(flat, measure_latency=False)
    pt_latency = (time.perf_counter() - t0) * 1000.0

    # encrypted (server-side)
    ctx = APP_STATE["server_context"]
    enc = APP_STATE["engine"].encrypt_vector(ctx, flat)
    in_size = len(enc.serialize())
    t0 = time.perf_counter()
    out = APP_STATE["engine"].encrypted_inference(enc)
    he_latency = (time.perf_counter() - t0) * 1000.0
    out_size = len(out.serialize())

    logits = APP_STATE["engine"].decrypt_vector(out)
    probs = _softmax(logits)
    cls = int(np.argmax(probs))

    return {
        "mode": "encrypted-demo",
        "encrypted": {
            "class_id": cls,
            "class_name": CLASS_NAMES[cls],
            "confidence": float(probs[cls]),
            "logits": logits.tolist(),
            "probabilities": probs.tolist(),
        },
        "plaintext": pt,
        "latency": {
            "plaintext_ms": pt_latency,
            "encrypted_ms": he_latency,
            "encrypted_overhead_x": he_latency / max(pt_latency, 1e-9),
        },
        "ciphertext_size_bytes": {"input": in_size, "output": out_size},
        "note": ("Demo mode: encryption/decryption happen on the server for "
                 "visualisation. In the real flow the client owns the keys."),
    }


# --------------------------------------------------------------------------
# Sample data / mini benchmark for the dashboard
# --------------------------------------------------------------------------
@app.get("/sample/{index}")
def sample_image(index: int = 0):
    """Return a cached synthetic test image (PNG) with label in X-Label."""
    images = APP_STATE.get("test_images", [])
    labels = APP_STATE.get("test_labels", [])
    if not images:
        raise HTTPException(404, "No test images available.")
    idx = index % len(images)
    arr = (images[idx].reshape(IMG_SIZE, IMG_SIZE) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"X-Label": str(labels[idx]), "X-Index": str(idx)},
    )


@app.get("/benchmark/mini")
def mini_benchmark(n: int = 10):
    """Quick plaintext vs encrypted accuracy/latency on cached test images."""
    _require_he()
    images = APP_STATE.get("test_images", [])[: int(n)]
    labels = APP_STATE.get("test_labels", [])[: len(images)]
    if not images:
        raise HTTPException(404, "No test images cached.")

    ctx = APP_STATE["server_context"]
    engine = APP_STATE["engine"]

    # plaintext
    pt_correct, pt_times = 0, []
    for img, lab in zip(images, labels):
        t0 = time.perf_counter()
        r = APP_STATE["plain"].predict(img, measure_latency=False)
        pt_times.append((time.perf_counter() - t0) * 1000.0)
        pt_correct += int(r["class_id"] == lab)

    # encrypted (demo path, server-side keys)
    he_correct, he_times, sizes = 0, [], []
    for img, lab in zip(images, labels):
        enc = engine.encrypt_vector(ctx, img)
        sizes.append(len(enc.serialize()))
        t0 = time.perf_counter()
        out = engine.encrypted_inference(enc)
        he_times.append((time.perf_counter() - t0) * 1000.0)
        logits = engine.decrypt_vector(out)
        he_correct += int(np.argmax(logits) == lab)

    return {
        "n": len(images),
        "plaintext": {
            "accuracy": pt_correct / len(images),
            "avg_latency_ms": float(np.mean(pt_times)),
        },
        "encrypted": {
            "accuracy": he_correct / len(images),
            "avg_latency_ms": float(np.mean(he_times)),
            "avg_input_ciphertext_bytes": float(np.mean(sizes)),
        },
        "note": ("Accuracy over synthetic test images. With untrained "
                 "(random) weights it will be ~50%; train first with "
                 "python tools/train_model.py."),
    }
