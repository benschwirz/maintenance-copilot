import numpy as np
import pandas as pd

from copilot.data import clean, load_taxonomy, problem_part
from copilot.llm import build_messages
from copilot.retrieval import build_index, search
from copilot.router import features


def test_clean_removes_manual_references():
    # the "32" in AMM 32-42-21 would reveal the ATA chapter, so it must disappear
    out = clean("LH MLG BRAKE LEAKING. R/R BRAKE IAW AMM 32-42-21.")
    assert "32" not in out
    assert "amm" not in out
    assert "left" in out and "removed and replaced" in out


def test_problem_part_keeps_first_sentence():
    assert problem_part("brake leaking. removed and replaced brake") == "brake leaking"


def test_taxonomy_has_13_systems_with_teams():
    taxonomy = load_taxonomy()
    assert len(taxonomy) == 13
    assert all("team" in info for info in taxonomy.values())


def test_search_finds_identical_vector_first():
    vectors = np.eye(4, dtype="float32")          # 4 fake reports, each its own direction
    index = build_index(vectors)
    scores, ids = search(index, vectors[[2]], k=2)
    assert ids[0][0] == 2
    assert abs(scores[0][0] - 1.0) < 1e-6


def test_features_add_one_similarity_per_system():
    E = np.ones((3, 8), dtype="float32")
    E_tax = np.ones((13, 8), dtype="float32")
    assert features(E, E_tax).shape == (3, 8 + 13)


def test_prompt_numbers_the_sources():
    reports = pd.DataFrame({"AircraftMake": ["BOEING", "AIRBUS"], "AircraftModel": ["737", "A320"],
                            "text": ["brake leak fixed", "seal replaced"]})
    messages = build_messages("brake leak?", reports)
    assert "[1] (BOEING 737)" in messages[1]["content"]
    assert "[2] (AIRBUS A320)" in messages[1]["content"]