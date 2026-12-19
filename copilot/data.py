"""Load, clean and sample the FAA Service Difficulty Reports (SDR)."""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

TAXONOMY_PATH = Path(__file__).parent / "ata_taxonomy.json"
COLUMNS = ["OperatorControlNumber", "DifficultyDate", "JASCCode", "AircraftMake",
           "AircraftModel", "RegistryNNumber", "Discrepancy"]

ABBREV = {"inop": "inoperative", "r&r": "removed and replaced", "r/r": "removed and replaced",
          "lh": "left", "rh": "right", "fwd": "forward", "eng": "engine", "hyd": "hydraulic",
          "chk": "check", "ops": "operational", "pax": "passenger", "acft": "aircraft", "a/c": "aircraft",
          "msg": "message", "insp": "inspection", "c/w": "complied with", "iaw": "in accordance with"}

# manual references such as "AMM 32-42-21": their first two digits ARE the ATA chapter (label leakage)
REF = re.compile(r'\b(?:amm|srm|ipc|cmm|tsm|fim|wdm|mm|ata|task card|task|eo|sb|ad|ref|tc)\b[\s#:.]*[\w-]*\d[\w-]*', re.I)


def load_taxonomy():
    """Return the 13 ATA systems as a dict: chapter -> name, team, desc, seeds."""
    with open(TAXONOMY_PATH) as f:
        return json.load(f)


def clean(text):
    """Lower-case, remove manual references and numbers, expand abbreviations."""
    t = str(text).lower()
    t = t.replace('<br>', ' ').replace("'", '')
    t = re.sub(r'\[\d+\]', ' ', t)                  # step markers like [01]
    t = REF.sub(' ', t)                              # manual references
    for short, full in ABBREV.items():
        t = re.sub(r'(?<![\w/&])' + re.escape(short) + r'(?![\w/&])', full, t)
    t = re.sub(r'\S*\d\S*', ' ', t)                  # every remaining token with a digit
    t = re.sub(r'[^a-z\s.,/-]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def problem_part(text):
    """The first sentence usually states the problem; the rest is the corrective action."""
    first = re.split(r'(?<=[a-z])\.\s| / ', text, maxsplit=1)[0]
    return ' '.join(first.split()[:40])


def load_raw(folder):
    """Read SDR-2024.csv and SDR-2025.csv from a folder into one DataFrame."""
    frames = []
    for year in [2024, 2025]:
        f = pd.read_csv(Path(folder) / f"SDR-{year}.csv", usecols=COLUMNS, dtype=str, encoding_errors='replace')
        f['year'] = year
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def remove_near_duplicates(df, threshold=0.90):
    """Drop reports on the SAME aircraft whose TF-IDF cosine similarity is >= threshold."""
    tfidf = TfidfVectorizer(min_df=2).fit(df.text)
    drop = set()
    for reg, group in df.groupby('RegistryNNumber'):
        if len(group) < 2:
            continue
        sim = (tfidf.transform(group.text) @ tfidf.transform(group.text).T).toarray()
        idx = group.index.tolist()
        for i in range(len(idx)):
            if idx[i] in drop:
                continue
            for j in range(i + 1, len(idx)):
                if sim[i, j] >= threshold:
                    drop.add(idx[j])
    return df.drop(index=list(drop)).reset_index(drop=True)


def prepare(raw, taxonomy):
    """Keep our 13 systems, clean the text, remove short reports and duplicates."""
    raw = raw.copy()
    raw['ata'] = raw.JASCCode.str[:2]
    df = raw[raw.ata.isin(list(taxonomy))].copy()
    df['text'] = df.Discrepancy.map(clean)
    df['problem'] = df.text.map(problem_part)
    df = df[df.text.str.split().str.len() >= 8]
    df = df.drop_duplicates('text').reset_index(drop=True)
    return remove_near_duplicates(df)


def split_train_test(df, per_system_train=1500, per_system_test=500, seed=42):
    """Balanced samples: 2024 = training data and search index, 2025 = test data."""
    shuffled = df.sample(frac=1, random_state=seed)
    train = shuffled[shuffled.year == 2024].groupby('ata').head(per_system_train).reset_index(drop=True)
    test = shuffled[shuffled.year == 2025].groupby('ata').head(per_system_test).reset_index(drop=True)
    return train, test