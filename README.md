# ✈️ Airline Maintenance Copilot

**Live demo:** https://maintenance-copilot-ai-ml.streamlit.app/

When an aircraft is grounded, every hour costs an airline USD 10,000+. The fix is often already written in a past report that nobody has time to search. This copilot takes a mechanic's fault description and, in about a second:

1. **routes** it to the right aircraft system and engineering team,
2. **retrieves** the 5 most similar past FAA Service Difficulty Reports,
3. **summarises** how the fault was fixed before, citing the reports, or says "I don't know".

![screenshot](screenshot.png)

## How it works
| Step | Method | File |
|---|---|---|
| Clean | lower-casing, abbreviation expansion, removal of manual references (prevents label leakage), exact + near-duplicate removal | `copilot/data.py` |
| Retrieve | Sentence-BERT `all-MiniLM-L6-v2` + FAISS inner-product index over 14,084 reports (2024) | `copilot/retrieval.py` |
| Route | SBERT embedding + similarity to a 13-system JSON taxonomy + logistic regression | `copilot/router.py` |
| Generate | GPT-4o-mini, answers only from the retrieved reports; no LLM call below a similarity threshold | `copilot/llm.py` |

## Evaluation
Ground truth is the ATA chapter filed by the airline (not labels we created). Trained on 2024, tested on 2025.

| Criterion | Target | Result |
|---|---|---|
| Routing macro F1 | ≥ 0.75 | ... |
| Retrieval hit@5 (same system) | ≥ 0.90 | ... |
| Retrieval precision@5 | ≥ 0.70 | ... |
| Off-topic questions refused | ≥ 0.90 | ... |

Reproduce: `python evaluate.py`.

## Run locally
```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
# download SDR-2024.csv and SDR-2025.csv from https://www.faa.gov/av-info/download_SDR into data/raw/
python build_index.py
echo 'OPENAI_API_KEY = "sk-..."' > .streamlit/secrets.toml
streamlit run app.py
python -m pytest
```

## Limits
Decision support only: the mechanic decides, and it is not for airworthiness decisions. US data only; Boeing and Airbus make up most reports. ATA codes are filled in by people and are sometimes inconsistent.

Started as a group project for Introduction to AI & ML (IE University, 2026), then refactored into a deployed app.