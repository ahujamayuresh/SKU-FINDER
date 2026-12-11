"""
SKU Finder AI - image-based product recognition.

Upload a product photo, get the closest matching SKUs with confidence
scores and live inventory details.

Demo mode: uses a small synthetic catalogue (demo_catalogue.csv) so the
project runs anywhere without private company data. In production the
catalogue and embeddings come from the live inventory system.
"""
import io
import os

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request
from PIL import Image

app = Flask(__name__)

CATALOGUE_PATH = os.environ.get("CATALOGUE_PATH", "demo_catalogue.csv")
EMBEDDINGS_PATH = os.environ.get("EMBEDDINGS_PATH", "embeddings.npy")

_model = None
_processor = None


def load_model():
    """Load DINOv2 model once (lazy, keeps startup fast)."""
    global _model, _processor
    if _model is None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        _processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        _model = AutoModel.from_pretrained("facebook/dinov2-base")
        _model.eval()
    return _model, _processor


def image_embedding(image: Image.Image) -> np.ndarray:
    """Convert an image into a normalised DINOv2 embedding vector."""
    import torch

    model, processor = load_model()
    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs)
    vector = output.last_hidden_state[:, 0].numpy()[0]
    return vector / np.linalg.norm(vector)


def load_catalogue() -> pd.DataFrame:
    return pd.read_csv(CATALOGUE_PATH)


def find_matches(query_vector: np.ndarray, top_k: int = 10):
    """Cosine-similarity search over precomputed catalogue embeddings."""
    catalogue = load_catalogue()
    embeddings = np.load(EMBEDDINGS_PATH)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    scores = embeddings @ query_vector
    best = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in best:
        row = catalogue.iloc[idx]
        results.append(
            {
                "sku": row["sku"],
                "name": row["name"],
                "category": row["category"],
                "mrp": float(row["mrp"]),
                "stock": int(row["stock"]),
                "confidence": round(float(scores[idx]) * 100, 1),
            }
        )
    return results


PAGE = """
<!doctype html>
<title>SKU Finder AI</title>
<h1>SKU Finder AI</h1>
<p>Upload a product photo to find its SKU.</p>
<form method="post" action="/search" enctype="multipart/form-data">
  <input type="file" name="image" accept="image/*" required>
  <button type="submit">Scan &amp; Find SKU</button>
</form>
"""


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/search", methods=["POST"])
def search():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image uploaded"}), 400
    image = Image.open(io.BytesIO(file.read()))
    vector = image_embedding(image)
    return jsonify({"matches": find_matches(vector)})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "catalogue_skus": len(load_catalogue())})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
