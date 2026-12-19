"""Check that the copilot works, against targets fixed in advance.
Ground truth = the ATA chapter the airline filed, not labels we made ourselves."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from copilot.data import load_taxonomy
from copilot.retrieval import TAU, build_index, encode, load_encoder, search
from copilot.router import features, taxonomy_texts, train_router

taxonomy = load_taxonomy()
train = pd.read_csv("data/train.csv", dtype={"ata": str})
test = pd.read_csv("data/test.csv", dtype={"ata": str})
E_train = np.load("data/train_embeddings.npy")

encoder = load_encoder()
E_tax = encode(encoder, taxonomy_texts(taxonomy))
print("Encoding", len(test), "test reports (about a minute)...")
E_test = encode(encoder, test.text)

# 1. Routing: macro F1 on 2025 reports the model never saw
router = train_router(E_train, train.ata, E_tax)
pred = router.predict(features(E_test, E_tax))
macro_f1 = f1_score(test.ata, pred, average="macro")

# 2. Retrieval: 300 problems from 2025 (without the fix) searched in the 2024 index
index = build_index(E_train)
questions = test.sample(300, random_state=42).reset_index(drop=True)
scores, ids = search(index, encode(encoder, questions.problem), 5)
same_system = train.ata.to_numpy()[ids] == questions.ata.to_numpy()[:, None]
hit5 = same_system.any(axis=1).mean()
precision5 = same_system.mean()

# 3. Off-topic questions must be refused
off_topic = ["what is the capital of france", "how do i cook pasta", "who won the football world cup",
             "best hotel in madrid", "how to open a bank account", "what is the weather tomorrow",
             "recommend a good movie", "how much does a coffee cost", "translate hello to german",
             "stock price of apple"]
off_scores, _ = search(index, encode(encoder, off_topic), 1)
refused = (off_scores[:, 0] < TAU).mean()

results = [("Routing macro F1 (2025 test)", ">=", 0.75, macro_f1),
           ("Retrieval hit@5", ">=", 0.90, hit5),
           ("Retrieval precision@5", ">=", 0.70, precision5),
           ("Off-topic questions refused", ">=", 0.90, refused)]
print(f"\n{'criterion':32s} target  result  met")
for name, op, target, value in results:
    print(f"{name:32s} {op}{target:.2f}  {value:.3f}   {'YES' if value >= target else 'NO'}")