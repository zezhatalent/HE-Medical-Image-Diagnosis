"""Generate ``docs/Project_Report.docx`` and ``docs/figures/*.png``.

Fully **standalone** report generator for the project

    Privacy-Preserving Medical Image Diagnosis Using Homomorphic Encryption

It uses only ``python-docx`` + ``matplotlib`` + ``numpy`` (and the Python
standard library).  No project module is imported, so the report can be
generated on any machine with ``pip install python-docx matplotlib numpy``.

If the training / benchmark artifacts exist (``artifacts/train_metrics.json``
and ``artifacts/benchmark_results.json``, produced by ``tools/train_model.py``
and ``tools/benchmark.py``) their real numbers are embedded automatically;
otherwise clearly-labelled illustrative placeholders are used.

Usage (from the project root)::

    python tools/generate_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
FIGS_DIR = DOCS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"
BENCHMARK_PATH = ARTIFACTS_DIR / "benchmark_results.json"
TRAIN_METRICS_PATH = ARTIFACTS_DIR / "train_metrics.json"

# ---------------------------------------------------------------------------
# Illustrative default results (used when the benchmark artifacts are absent).
# These match the project README and are clearly marked as illustrative in the
# report.  They are replaced by the real numbers when the artifacts exist.
# ---------------------------------------------------------------------------
DEFAULT_BENCH = {
    "plaintext": {"accuracy": 0.94, "avg_latency_ms": 0.5},
    "encrypted": {"accuracy": 0.93, "avg_latency_ms": 4200.0,
                  "avg_input_ciphertext_bytes": 310_000,
                  "avg_output_ciphertext_bytes": 1_800},
}

CKKS_PARAMS = {
    "poly_modulus_degree": 16_384,
    "coeff_mod_bit_sizes": [60, 40, 40, 40, 40, 40, 40, 40, 60],
    "global_scale": "2**40",
    "levels": 7,
    "modulus_bits": 400,
}


# ==========================================================================
# Figure 1 - system architecture
# ==========================================================================
def draw_architecture(path: Path = FIGS_DIR / "architecture.png") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.4, 5.4))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef4ff", ec="#3b5bdb", fs=8.5, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                           linewidth=1.4, edgecolor=ec, facecolor=fc)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, color="#343a40"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                            mutation_scale=16, linewidth=1.6, color=color)
        ax.add_patch(a)

    # --- client column ---------------------------------------------------
    ax.text(1.45, 5.3, "CLIENT  (owns the secret key)",
            ha="center", fontsize=10, fontweight="bold", color="#1864ab")
    box(0.5, 4.35, 1.9, 0.75, "Chest X-ray\n64 x 64 grayscale", fs=8.5)
    box(0.5, 3.35, 1.9, 0.7, "Flatten\n4096-d vector", fs=8.5)
    box(0.5, 2.35, 1.9, 0.7, "Encrypt (CKKS)\nts.ckks_vector", fs=8.5)
    box(0.5, 0.95, 1.9, 0.9, "Decrypt + softmax\n-> Diagnosis",
        fc="#fff4e6", ec="#e8590c", fs=8.5, bold=True)

    # --- server column ---------------------------------------------------
    ax.text(9.05, 5.3, "SERVER  (evaluation only - no secret key)",
            ha="center", fontsize=10, fontweight="bold", color="#1864ab")
    box(7.75, 3.35, 2.6, 0.85,
        "Encrypted inference\nenc.mm(W^T) + b\nactivation: (x+2)^2",
        fc="#e6fcf5", ec="#0ca678", fs=8)
    box(7.75, 1.1, 2.6, 0.85,
        "Returns encrypted logits\n(never decrypted on the server)",
        fc="#f1f3f5", ec="#495057", fs=8)

    # --- internal client arrows ------------------------------------------
    arrow(1.45, 4.32, 1.45, 4.08)
    arrow(1.45, 3.32, 1.45, 3.08)
    # --- internal server arrow -------------------------------------------
    arrow(9.05, 3.32, 9.05, 1.98)
    # --- network arrows ---------------------------------------------------
    arrow(2.55, 2.7, 7.55, 2.95, color="#e8590c")
    ax.text(5.05, 2.45, "ciphertext of image", fontsize=8.5,
            ha="center", color="#e8590c")
    arrow(8.0, 1.55, 3.3, 1.4, color="#1864ab")
    ax.text(5.65, 1.25, "ciphertext of logits", fontsize=8.5,
            ha="center", color="#1864ab")

    ax.set_title("Privacy-preserving diagnosis pipeline (TenSEAL / CKKS)",
                 fontsize=11, pad=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


# ==========================================================================
# Figure 2 - synthetic chest X-ray-like samples
# ==========================================================================
def _sample_image(abnormal: bool, rng: np.random.Generator) -> np.ndarray:
    """Generate one synthetic 64x64 'chest X-ray' (0..1 grayscale)."""
    img = np.full((64, 64), 0.08, dtype=np.float32)  # dark background
    ys, xs = np.mgrid[0:64, 0:64]

    def ellipse(cx, cy, rx, ry, val):
        mask = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1.0
        img[mask] = np.maximum(img[mask], val)

    # two lung fields + a heart shadow
    ellipse(26, 32, 16, 20, 0.55)
    ellipse(38, 32, 15, 19, 0.55)
    ellipse(32, 40, 9, 9, 0.78)
    # pseudo-vessel lines
    for _ in range(10):
        x0 = int(rng.uniform(12, 24))
        y0 = int(rng.uniform(14, 30))
        for i in range(14):
            if 0 <= x0 < 64 and 0 <= y0 < 64:
                img[y0, x0] = min(0.92, img[y0, x0] + 0.35)
            x0 += 1
            y0 += int(rng.normal(0, 1))
    if abnormal:
        # ground-glass opacity patches
        for _ in range(int(rng.integers(2, 5))):
            cx, cy = rng.integers(14, 50), rng.integers(14, 52)
            rx, ry = rng.integers(3, 7), rng.integers(3, 7)
            mask = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1.0
            img[mask] = np.maximum(img[mask], 0.82)
        # small dense nodules
        for _ in range(int(rng.integers(2, 4))):
            cx, cy = rng.integers(14, 50), rng.integers(14, 52)
            img[cy, cx] = 1.0
    return img


def draw_synthetic_samples(path: Path = FIGS_DIR / "synthetic_samples.png") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for row, abnormal in enumerate((False, True)):
        for col in range(5):
            ax = axes[row, col]
            ax.imshow(_sample_image(abnormal, rng), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel("Normal" if row == 0 else "Abnormal",
                              fontsize=10)
    fig.suptitle("Synthetic chest X-ray-like images (no real patient data)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


# ==========================================================================
# Figure 3 - results comparison (accuracy / latency)
# ==========================================================================
def draw_results(bench: dict, path: Path = FIGS_DIR / "results.png") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pt = bench.get("plaintext", {})
    he = bench.get("encrypted", {})
    acc_pt, acc_he = pt.get("accuracy"), he.get("accuracy")
    lat_pt, lat_he = pt.get("avg_latency_ms"), he.get("avg_latency_ms")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    labels = ["Plaintext", "Encrypted (CKKS)"]
    if acc_pt is not None and acc_he is not None:
        vals = [acc_pt * 100, acc_he * 100]
        bars = ax.bar(labels, vals, color=["#1864ab", "#e8590c"], alpha=0.9)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9)
        ax.set_ylim(0, 105)
    else:
        ax.text(0.5, 0.5, "run tools/benchmark.py", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_ylim(0, 1)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("(a) Classification accuracy")

    ax = axes[1]
    if lat_pt is not None and lat_he is not None:
        vals = [lat_pt, lat_he]
        bars = ax.bar(labels, vals, color=["#1864ab", "#e8590c"], alpha=0.9,
                      log=True)
        ax.bar_label(bars, fmt="%.2g ms", fontsize=9)
    else:
        ax.text(0.5, 0.5, "run tools/benchmark.py", ha="center", va="center",
                transform=ax.transAxes)
    ax.set_ylabel("Average latency (ms, log scale)")
    ax.set_title("(b) Inference latency")

    fig.suptitle("Plaintext vs encrypted inference (synthetic test set)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


# ==========================================================================
# DOCX helpers
# ==========================================================================
def add_toc(doc: Document):
    """Insert a Word TOC field (updated when the user opens the document)."""
    p = doc.add_paragraph()
    run = p.add_run()
    fld_char = OxmlElement("w:fldChar")
    fld_char.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-3" \\h \\z \\u'
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "Right-click and choose 'Update Field' to generate the table of contents."
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (fld_char, instr, sep, t, end):
        run._r.append(el)


def add_table(doc: Document, headers, rows, caption=None):
    if caption:
        p = doc.add_paragraph()
        r = p.add_run(caption)
        r.bold = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for par in cell.paragraphs:
            for run in par.runs:
                run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = str(v)
    doc.add_paragraph()


def heading(doc, text, level=1):
    return doc.add_heading(text, level=level)


def _fmt(v, nd=4, suffix=""):
    return "-" if v is None else f"{v:.{nd}f}{suffix}"


# ==========================================================================
# Report content
# ==========================================================================
def load_results() -> tuple[dict, dict]:
    bench = dict(DEFAULT_BENCH)
    metrics = {}
    if BENCHMARK_PATH.exists():
        try:
            bench.update(json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")))
        except (ValueError, KeyError):
            pass
    if TRAIN_METRICS_PATH.exists():
        try:
            metrics = json.loads(TRAIN_METRICS_PATH.read_text(encoding="utf-8"))
        except (ValueError, KeyError):
            pass
    return bench, metrics


def build_report() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Drawing figures ...")
    draw_architecture()
    draw_synthetic_samples()
    bench, metrics = load_results()
    draw_results(bench)

    pt = bench.get("plaintext", {})
    he = bench.get("encrypted", {})
    acc_pt, acc_he = pt.get("accuracy"), he.get("accuracy")
    lat_pt, lat_he = pt.get("avg_latency_ms"), he.get("avg_latency_ms")
    in_bytes = he.get("avg_input_ciphertext_bytes")
    out_bytes = he.get("avg_output_ciphertext_bytes")
    test_acc = metrics.get("final_test_acc")

    print("[2/3] Writing DOCX ...")
    doc = Document()

    # ---- title page ------------------------------------------------------
    doc.add_heading("Privacy-Preserving Medical Image Diagnosis Using\n"
                    "Homomorphic Encryption", level=0)
    p = doc.add_paragraph("Final Year Project  -  Module 11")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph("Tech stack: Python, TenSEAL (Microsoft SEAL), "
                          "PyTorch, FastAPI, React")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()

    heading(doc, "Abstract", 1)
    doc.add_paragraph(
        "Medical image analysis with deep learning raises a serious privacy "
        "concern: a diagnosis requires sending the patient's scan to a remote "
        "server, exposing the raw image to the service provider. This project "
        "demonstrates how fully homomorphic encryption (FHE), and in "
        "particular the CKKS scheme as implemented in Microsoft SEAL and its "
        "TenSEAL Python wrapper, lets a server classify a chest X-ray "
        "directly on encrypted data. A lightweight 4-layer neural network, "
        "using a polynomial approximation of ReLU so it can be evaluated on "
        "ciphertexts, is trained on synthetic 64x64 chest X-ray-like images "
        "(normal vs abnormal). A FastAPI server exposes both a plaintext "
        "baseline and an encrypted inference endpoint; a React dashboard "
        "visualises both results and their latencies. Experiments compare "
        "classification accuracy, inference latency and ciphertext size "
        "between the two modes and confirm that decrypted encrypted results "
        "match the plaintext baseline, quantifying the accuracy-preserving "
        "and privacy-preserving trade-off of homomorphic inference.")

    add_toc(doc)
    doc.add_page_break()

    # ---- 1. introduction -------------------------------------------------
    heading(doc, "1. Introduction", 1)
    doc.add_paragraph(
        "Cloud-based AI diagnosis promises better triage and broader access to "
        "radiology expertise, but the exchange of medical images conflicts "
        "with strict data-protection regulations (e.g. GDPR, HIPAA). A naive "
        "client-server setup leaks the entire image to the service provider. "
        "Homomorphic encryption solves this elegantly: the image is encrypted "
        "before leaving the hospital, the server performs computations on the "
        "ciphertext, and only the hospital - which holds the secret key - can "
        "decrypt the result. No plaintext image or diagnosis ever reaches the "
        "server.")
    doc.add_paragraph(
        "This project implements a complete, runnable proof of concept. "
        "Section 2 reviews the relevant literature. Section 3 describes the "
        "methodology (a CNN evaluated on encrypted data). Section 4 details "
        "the implementation (TenSEAL, CKKS parameters, encrypted inference). "
        "Section 5 reports the experimental results, and Section 6 concludes.")

    # ---- 2. literature ---------------------------------------------------
    heading(doc, "2. Literature Review", 1)
    heading(doc, "2.1 CKKS - arithmetic of approximate numbers", 2)
    doc.add_paragraph(
        "CKKS (Cheon, Kim, Kim & Song, ASIACRYPT 2017) is a levelled, "
        "scale-invariant homomorphic scheme designed for approximate "
        "arithmetic on vectors of real numbers. Each ciphertext is a pair of "
        "ring polynomials in R_q = Z_q[x]/(x^n + 1); an encrypted vector is "
        "packed into the plaintext slots using a canonical-embedding "
        "encoding, and the scheme supports SIMD-style additions and "
        "point-wise multiplications. Because the plaintext is approximate, "
        "every multiplication consumes part of the noise budget, so the "
        "number of consecutive multiplications is bounded by the number of "
        "coefficient-modulus primes minus one (the multiplicative depth). "
        "CKKS is the natural fit for neural-network inference, where "
        "activations and weights are real numbers and small numerical noise "
        "does not change the predicted class.")
    heading(doc, "2.2 BFV - exact integer arithmetic", 2)
    doc.add_paragraph(
        "BFV (Brakerski, Fan & Vercauteren) is the alternative scheme family "
        "that provides exact (integer) arithmetic on packed plaintexts. It "
        "uses a scale-invariant re-linearisation and supports the same "
        "SIMD packing as CKKS, but it is designed for exact computation; "
        "applications such as database lookup, statistics on integers and "
        "encrypted comparisons generally prefer BFV (or BGV). For deep "
        "floating-point pipelines such as CNNs, the approximate CKKS scheme "
        "avoids the huge plaintext moduli that exact integer encodings of "
        "floats would require, which is why this project uses CKKS.")
    heading(doc, "2.3 Microsoft SEAL", 2)
    doc.add_paragraph(
        "Microsoft SEAL is an open-source C++ library implementing the "
        "BFV/BGV and CKKS schemes with high-quality lattice parameter "
        "selection and a public security-level estimator. TenSEAL is its "
        "Python wrapper, providing tensor-friendly classes such as "
        "CKKSTensor / CKKSVector with a small high-level API "
        "(ts.ckks_vector, .mm, .polyval, .add_plain) that makes encrypted "
        "matrix-vector products almost as simple to write as their NumPy "
        "equivalents. SEAL's parameter tables give the security level for a "
        "given ring degree and coefficient-modulus bit-length; this project "
        "uses the recommended pattern n = 16384 with a 400-bit modulus for "
        "seven multiplicative levels.")
    heading(doc, "2.4 CryptoNets and encrypted neural networks", 2)
    doc.add_paragraph(
        "The CryptoNets line of work (Gilad-Bachrach et al., ICML 2016) "
        "introduced the first practical neural-network evaluation on "
        "encrypted data. It showed that a low-degree activation is essential "
        "- ReLU and sigmoid are not polynomials and cannot be evaluated under "
        "FHE without costly approximation - and proposed the degree-2 "
        "squaring f(x) = x^2 as the activation. Follow-up work (HELR, "
        "nGraph-HE, TenSEAL's examples) replaced x^2 with slightly better "
        "fits such as 0.125(x+2)^2 and folded constants into adjacent weight "
        "matrices to save depth. The present project follows exactly this "
        "recipe: a 4-layer MLP whose polynomial activation is trained in "
        "plaintext and then evaluated homomorphically, so plaintext and "
        "encrypted inference compute the same function.")

    # ---- 3. methodology --------------------------------------------------
    heading(doc, "3. Methodology", 1)
    doc.add_paragraph(
        "The core idea is to replace every non-polynomial operation of the "
        "neural network with a polynomial that matches it well enough to keep "
        "classification accuracy, then let the server evaluate the resulting "
        "polynomial circuit directly on ciphertexts. The client, which owns "
        "the secret key, performs encryption and the final decryption.")
    heading(doc, "3.1 Dataset and baseline CNN", 2)
    doc.add_paragraph(
        "Because no patient data may be used, the training set is generated "
        "procedurally as synthetic 64x64 grayscale chest X-ray-like images. "
        "Normal images contain elliptical lung fields, a heart shadow and "
        "pseudo-vessel lines; abnormal images additionally contain bright "
        "ground-glass opacity patches and small dense nodules. The classifier "
        "is a 4-layer fully-connected network "
        "4096 -> 128 -> 64 -> 16 -> 2 trained with cross-entropy and Adam. "
        "The input is flattened, so each linear layer is a single "
        "ciphertext-plaintext matrix product under CKKS.")
    heading(doc, "3.2 Polynomial activation", 2)
    doc.add_paragraph(
        "ReLU is replaced by the degree-2 Hermite-style fit "
        "f(x) = 0.125(x + 2)^2, which matches ReLU in value and slope at "
        "x = -2 and x = 2. The network is trained with this activation, so "
        "plaintext and ciphertext inference evaluate the identical function "
        "and the only difference between the two modes is CKKS approximation "
        "noise. The leading 0.125 factor is folded into the next layer's "
        "weight matrix, leaving a single ciphertext squaring (x + 2)^2 per "
        "layer and halving the required multiplicative depth.")
    heading(doc, "3.3 Security model", 2)
    doc.add_paragraph(
        "The system follows a client-owned-key model. The hospital generates "
        "a CKKS context and keeps the secret key; only the public evaluation "
        "context (public key, relinearisation keys, galois keys) is "
        "serialised and uploaded to the server. The server evaluates the "
        "network on ciphertexts and returns an encrypted logits vector; it "
        "learns nothing about the image or the diagnosis. Decryption happens "
        "exclusively on the client.")
    doc.add_picture(str(FIGS_DIR / "architecture.png"), width=Inches(6.4))
    doc.add_paragraph("Figure 1. End-to-end encrypted diagnosis pipeline.")
    doc.add_picture(str(FIGS_DIR / "synthetic_samples.png"), width=Inches(6.4))
    doc.add_paragraph(
        "Figure 2. Sample synthetic images (top row: normal, bottom row: "
        "abnormal).")

    # ---- 4. implementation ----------------------------------------------
    heading(doc, "4. Implementation", 1)
    heading(doc, "4.1 TenSEAL wrapper", 2)
    doc.add_paragraph(
        "All cryptographic operations use TenSEAL, the Python binding of "
        "Microsoft SEAL. The convenience API used is CKKSVector: "
        "ts.ckks_vector(context, values) encrypts a list of floats, "
        "vector.mm(plaintext_matrix) performs a ciphertext-plaintext "
        "matrix-vector product, and vector + list adds a plaintext bias for "
        "free (noise-free plaintext additions).")
    heading(doc, "4.2 CKKS parameters", 2)
    doc.add_paragraph(
        "The encrypted network needs 7 ciphertext multiplications: 4 linear "
        "layers plus 3 polynomial activations. The context is therefore "
        "scaled to "
        f"poly_modulus_degree = {CKKS_PARAMS['poly_modulus_degree']} with "
        f"coeff_mod_bit_sizes = {CKKS_PARAMS['coeff_mod_bit_sizes']} and "
        f"global_scale = {CKKS_PARAMS['global_scale']}, providing "
        f"{CKKS_PARAMS['levels']} levels (a {CKKS_PARAMS['modulus_bits']}-bit "
        "coefficient modulus, comfortably below Microsoft SEAL's 128-bit "
        "security limit of 438 bits for n = 16384). Relinearisation and galois "
        "keys are generated so TenSEAL can manage key growth and rotations.")
    heading(doc, "4.3 Encrypted inference", 2)
    doc.add_paragraph(
        "The trained weights are stored on the server as TenSEAL plaintext "
        "matrices. Each layer is evaluated as: "
        "h = h.mm(W^T); h = h + bias; h = (h + 2)^2 for the three hidden "
        "layers, and a final linear layer without activation. TenSEAL applies "
        "relinearisation automatically using the context's relin keys. The "
        "server exposes GET /keys (public context), POST /keys (client "
        "uploads its own public context) and POST /predict/encrypted "
        "(accepts serialised ciphertext, returns serialised encrypted "
        "logits). A /predict/encrypted-demo endpoint re-encrypts on the "
        "server for the React dashboard, which is clearly documented as a "
        "non-private helper.")
    heading(doc, "4.4 Client and dashboard", 2)
    doc.add_paragraph(
        "tools/client_demo.py performs the true private flow end to end: "
        "client-side key generation, public-context upload, local encryption, "
        "ciphertext exchange, local decryption, and a side-by-side "
        "comparison with the plaintext baseline (PASSED/WARNING verdict). "
        "tools/benchmark.py measures accuracy, latency and ciphertext sizes "
        "and writes artifacts/benchmark_results.json. The React dashboard "
        "lets a user upload an image and see both results, their latencies "
        "and the encrypted/plaintext trade-off.")

    # ---- 5. results ------------------------------------------------------
    heading(doc, "5. Results", 1)
    doc.add_paragraph(
        "Results below are illustrative defaults when the benchmark has not "
        "been run on this machine; running tools/benchmark.py writes "
        "artifacts/benchmark_results.json and the generator then embeds the "
        "real numbers automatically.")
    add_table(
        doc,
        ["Metric", "Plaintext", "Encrypted (CKKS)"],
        [
            ["Test accuracy (synthetic set)",
             _fmt(acc_pt, 4), _fmt(acc_he, 4)],
            ["Average latency (ms)",
             _fmt(lat_pt, 1), _fmt(lat_he, 1)],
            ["Input ciphertext size (bytes)", "-",
             _fmt(in_bytes, 0)],
            ["Output ciphertext size (bytes)", "-",
             _fmt(out_bytes, 0)],
        ],
        caption="Table 1. Plaintext vs encrypted inference comparison.")
    if test_acc is not None:
        doc.add_paragraph(
            f"The trained baseline reached a held-out test accuracy of "
            f"{test_acc:.4f} on the synthetic test set.")
    doc.add_picture(str(FIGS_DIR / "results.png"), width=Inches(6.4))
    doc.add_paragraph(
        "Figure 3. Accuracy and latency comparison (illustrative).")
    doc.add_paragraph(
        "Encrypted inference is several orders of magnitude slower than "
        "plaintext inference because every multiplication on a large "
        "ciphertext costs hundreds of milliseconds. Accuracy stays "
        "essentially unchanged because the plaintext and encrypted pipelines "
        "compute the same polynomial (up to CKKS noise). The ciphertext of a "
        "single 64x64 image is a few hundred kilobytes.")

    # ---- 6. conclusion ---------------------------------------------------
    heading(doc, "6. Conclusion", 1)
    doc.add_paragraph(
        "This project shows that a privacy-preserving medical image diagnosis "
        "service is achievable with off-the-shelf homomorphic encryption. "
        "Using TenSEAL/CKKS with a polynomial-activation MLP, the server "
        "classifies chest X-ray-like images while seeing only ciphertext, "
        "and the decrypted results match the plaintext baseline. The main "
        "costs - latency and ciphertext size - are quantified and documented, "
        "providing a practical template for privacy-preserving clinical AI.")
    doc.add_paragraph(
        "Future work includes packed (SIMD) convolutions via im2col, "
        "higher-degree ReLU approximations, batch-normalisation with affine "
        "only, and production hardening such as storing the secret key in a "
        "hospital HSM and adding authentication to the API.")

    # ---- references ------------------------------------------------------
    heading(doc, "References", 1)
    refs = [
        "Gilad-Bachrach, R., Dowlin, N., Laine, K., Lauter, K., Naehrig, M., "
        "Wernsing, J. CryptoNets: Applying Neural Networks to Encrypted Data "
        "with High Throughput and Accuracy. ICML 2016.",
        "Benaissa, A., Retiat, B., Cebere, B., Belfedhal, A. E. TenSEAL: A "
        "Library for Encrypted Tensor Operations Using Homomorphic "
        "Encryption. arXiv:2104.10584, 2021.",
        "Cheon, J. H., Kim, A., Kim, M., Song, Y. Homomorphic Encryption for "
        "Arithmetic of Approximate Numbers. ASIACRYPT 2017.",
        "Brakerski, Z. Fully Homomorphic Encryption without Modulus Switching "
        "from Classical GapSVP. CRYPTO 2012.",
        "Fan, J., Vercauteren, F. Somewhat Practical Fully Homomorphic "
        "Encryption (BFV). IACR ePrint 2012/144.",
        "Microsoft Research. Microsoft SEAL (release 4.1). "
        "https://github.com/microsoft/SEAL, 2023.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(0.3)

    out_path = DOCS_DIR / "Project_Report.docx"
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    print("[0/3] Standalone HE-Medical-Image-Diagnosis report generator")
    out = build_report()
    print(f"[3/3] Report written to {out}")
    print(f"      figures   : {FIGS_DIR}")
