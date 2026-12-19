"""Sentence-BERT embeddings and FAISS search: find the most similar past reports."""
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # same model as in the notebook
TAU = 0.36                        # below this similarity the copilot says "I don't know" (tuned in the notebook)


def load_encoder():
    """Download (first time only) and load the Sentence-BERT model."""
    return SentenceTransformer(MODEL_NAME)


def encode(encoder, texts):
    """Turn a list of texts into normalised vectors (so inner product = cosine similarity)."""
    vectors = encoder.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype='float32')


def build_index(embeddings):
    """Put all past-report vectors into a FAISS index."""
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def search(index, query_vectors, k=5):
    """Return (scores, ids) of the k most similar past reports for each query vector."""
    scores, ids = index.search(query_vectors, k)
    return scores, ids