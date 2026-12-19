"""Streamlit web page. It only shows things; the logic lives in the copilot/ package."""
import numpy as np
import pandas as pd
import streamlit as st

from copilot.data import load_taxonomy
from copilot.llm import make_client
from copilot.pipeline import answer_question
from copilot.retrieval import build_index, encode, load_encoder
from copilot.router import taxonomy_texts, train_router

st.set_page_config(page_title="Airline Maintenance Copilot", page_icon="✈️")


@st.cache_resource   # runs once when the app starts, then is reused for every visitor
def load_copilot():
    taxonomy = load_taxonomy()
    reports = pd.read_csv("data/train.csv", dtype={"ata": str})
    embeddings = np.load("data/train_embeddings.npy")
    encoder = load_encoder()
    taxonomy_embeddings = encode(encoder, taxonomy_texts(taxonomy))
    router = train_router(embeddings, reports.ata, taxonomy_embeddings)
    index = build_index(embeddings)
    client = make_client(st.secrets["OPENAI_API_KEY"])
    return taxonomy, reports, encoder, taxonomy_embeddings, router, index, client


st.title("✈️ Airline Maintenance Copilot")
st.write("Describe an aircraft fault. The copilot finds similar past FAA Service Difficulty Reports, "
         "tells you which system and team it belongs to, and summarises how it was fixed before.")

with st.spinner("Loading models (first start takes about a minute)..."):
    taxonomy, reports, encoder, taxonomy_embeddings, router, index, client = load_copilot()

examples = ["hydraulic fluid leak at the main landing gear brake",
            "emergency exit sign inoperative in the cabin",
            "apu auto shutdown during start"]
example = st.selectbox("Try an example, or write your own below:", [""] + examples)
question = st.text_input("Fault description", value=example, max_chars=300)

if st.button("Ask the copilot", type="primary") and question.strip():
    with st.spinner("Searching 14,000 past reports..."):
        result = answer_question(question, encoder, index, reports, router,
                                 taxonomy, taxonomy_embeddings, client)

    if result["refused"]:
        st.warning(result["answer"])
    else:
        col1, col2 = st.columns(2)
        col1.metric("Aircraft system", result["system"], f"{result['confidence']:.0%} confidence")
        col2.metric("Route to team", result["team"])
        st.subheader("Suggested fix")
        st.write(result["answer"])
        st.subheader("Source reports")
        for number, (_, row) in enumerate(result["sources"].iterrows(), start=1):
            with st.expander(f"[{number}] {row.AircraftMake} {row.AircraftModel} · "
                             f"{taxonomy[row.ata]['name']} · similarity {row.similarity:.2f}"):
                st.write(row.Discrepancy)
                st.caption(f"FAA report {row.OperatorControlNumber} · {row.DifficultyDate}")

st.divider()
st.caption("Decision support only: the mechanic decides. Data: FAA Service Difficulty Reports 2024 "
           "(public). Not for airworthiness decisions.")