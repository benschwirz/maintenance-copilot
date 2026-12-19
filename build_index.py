"""Run ONCE on your laptop: raw FAA CSVs -> clean samples + embeddings in data/.
The web app only reads the small files this script writes."""
import time

import numpy as np

from copilot.data import load_raw, load_taxonomy, prepare, split_train_test
from copilot.retrieval import encode, load_encoder

KEEP = ["OperatorControlNumber", "DifficultyDate", "AircraftMake", "AircraftModel",
        "ata", "Discrepancy", "text", "problem"]

start = time.time()
taxonomy = load_taxonomy()
raw = load_raw("data/raw")
print("Reports downloaded:", len(raw))

df = prepare(raw, taxonomy)
print("After cleaning and de-duplication:", len(df))

train, test = split_train_test(df)
print("Train (2024):", len(train), "| Test (2025):", len(test))
train[KEEP].to_csv("data/train.csv", index=False)
test[KEEP].to_csv("data/test.csv", index=False)

encoder = load_encoder()
embeddings = encode(encoder, train.text)
np.save("data/train_embeddings.npy", embeddings)
print("Saved", embeddings.shape, "embeddings in", round(time.time() - start), "seconds")