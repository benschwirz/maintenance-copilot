"""Routing: which aircraft system (and team) does a report belong to?
Sentence-BERT embedding + similarity to the 13 taxonomy descriptions + logistic regression."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def taxonomy_texts(taxonomy):
    """One sentence per system, e.g. 'Landing gear: landing gear, wheels, tires, brakes ...'."""
    return [f"{info['name']}: {info['desc']}" for info in taxonomy.values()]


def features(embeddings, taxonomy_embeddings):
    """Report vector plus its similarity to each of the 13 system descriptions."""
    return np.hstack([embeddings, embeddings @ taxonomy_embeddings.T])


def train_router(embeddings, labels, taxonomy_embeddings):
    """Train the classifier on the 2024 reports."""
    model = LogisticRegression(max_iter=2000)
    model.fit(features(embeddings, taxonomy_embeddings), labels)
    return model


def route(model, embedding, taxonomy_embeddings):
    """Return (ATA chapter, confidence) for ONE report vector."""
    x = features(embedding.reshape(1, -1), taxonomy_embeddings)
    probs = model.predict_proba(x)[0]
    best = probs.argmax()
    return model.classes_[best], float(probs[best])