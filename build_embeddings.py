"""
Build catalogue embeddings once, offline.

Reads demo_catalogue.csv, embeds every product image with DINOv2 and
saves embeddings.npy for fast similarity search at runtime.
"""
import numpy as np
import pandas as pd
from PIL import Image

from app import image_embedding, load_catalogue


def main():
    catalogue = load_catalogue()
    vectors = []
    for _, row in catalogue.iterrows():
        image = Image.open(row["image_path"])
        vectors.append(image_embedding(image))
        print(f"Embedded {row['sku']}")
    np.save("embeddings.npy", np.array(vectors))
    print(f"Saved embeddings.npy with {len(vectors)} vectors")


if __name__ == "__main__":
    main()
