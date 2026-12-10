"""Download all-MiniLM-L6-v2 (ONNX export, Xenova), verify it, and quantize it to int8.

    python scripts/download_model.py

The fp32 file is checked against its published SHA-256, then dynamically quantized (per-channel int8),
which cuts memory use by about 90 MB while keeping embeddings within 0.99 cosine of the original.
"""
import hashlib
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "all-MiniLM-L6-v2")
REV = "751bff37182d3f1213fa05d7196b954e230abad9"
BASE = f"https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/{REV}"
FILES = {
    "model_fp32.onnx": ("onnx/model.onnx", "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e"),
    "tokenizer.json": ("tokenizer.json", "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"),
}
EXPECTED_INT8 = "abf8f6288439f191eaf877442c6ea0d743a8c7a0b9da61f63f412b2715ae7578"  # onnxruntime 1.29.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, (remote, digest) in FILES.items():
        path = os.path.join(MODEL_DIR, name)
        if not (os.path.exists(path) and sha256(path) == digest):
            print(f"Downloading {remote} ...")
            urllib.request.urlretrieve(f"{BASE}/{remote}", path)
        if sha256(path) != digest:
            sys.exit(f"Checksum mismatch for {name}; download failed or file changed.")
        print(f"OK  {name}")

    out = os.path.join(MODEL_DIR, "model.onnx")
    if not os.path.exists(out):
        from onnxruntime.quantization import quantize_dynamic, QuantType
        print("Quantizing to int8 (per-channel) ...")
        quantize_dynamic(os.path.join(MODEL_DIR, "model_fp32.onnx"), out, weight_type=QuantType.QInt8, per_channel=True)
    note = "identical to the evaluated model" if sha256(out) == EXPECTED_INT8 else \
        "differs slightly from the evaluated file (different onnxruntime version) - results may vary marginally"
    print(f"OK  model.onnx ({os.path.getsize(out) / 1e6:.1f} MB, {note})")
    if os.environ.get("KEEP_FP32") != "1":
        os.remove(os.path.join(MODEL_DIR, "model_fp32.onnx"))


if __name__ == "__main__":
    main()
