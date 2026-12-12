"""Step 6: top-k semantic retrieval with a similarity threshold."""
import os
from typing import Dict, List

from . import embeddings, vector_store
from .data_loader import load_dataset
from .preprocessing import build_documents

DATA_PATH = os.getenv("DATASET_PATH", "data/college_faq.csv")
INDEX_DIR = os.getenv("INDEX_DIR", "index")
TOP_K = int(os.getenv("TOP_K", "3"))
# Cosine similarity cut-off. Tune it with tests/run_tests.py (typical range 0.30-0.50).
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.40"))


class Retriever:
    def __init__(self, data_path: str = DATA_PATH, index_dir: str = INDEX_DIR):
        index, docs = vector_store.load(index_dir)
        if index is None:  # first run: build once, then reuse from disk
            df = load_dataset(data_path)
            docs = build_documents(df)
            vectors = embeddings.embed_texts([d["text"] for d in docs])
            index = vector_store.build_index(vectors)
            vector_store.save(index, docs, index_dir)
        self.index = index
        self.docs = docs

    def retrieve(self, query: str, top_k: int = TOP_K, threshold: float = SIMILARITY_THRESHOLD) -> List[Dict]:
        """Return the top-k records whose similarity is at least `threshold`."""
        q = embeddings.embed_texts([query])
        scores, ids = self.index.search(q, min(top_k, len(self.docs)))
        hits = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1 or score < threshold:
                continue
            hits.append({**self.docs[int(idx)], "score": float(score)})
        return hits
