"""Step 5: FAISS vector index with persistence."""
import json
import os
from typing import Dict, List

import faiss
import numpy as np

INDEX_FILE = "faiss.index"
DOCS_FILE = "documents.json"


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """Inner-product index; with normalised vectors this equals cosine similarity."""
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def save(index: faiss.Index, docs: List[Dict], directory: str) -> None:
    os.makedirs(directory, exist_ok=True)
    faiss.write_index(index, os.path.join(directory, INDEX_FILE))
    with open(os.path.join(directory, DOCS_FILE), "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)


def load(directory: str):
    index_path = os.path.join(directory, INDEX_FILE)
    docs_path = os.path.join(directory, DOCS_FILE)
    if not (os.path.exists(index_path) and os.path.exists(docs_path)):
        return None, None
    index = faiss.read_index(index_path)
    with open(docs_path, encoding="utf-8") as f:
        docs = json.load(f)
    return index, docs
