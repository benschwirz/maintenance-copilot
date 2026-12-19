"""All OpenAI code in one place: the prompt and the API call."""
from openai import OpenAI

OPENAI_MODEL = "gpt-4o-mini"   # change only this line if OpenAI retires the model

SYSTEM_PROMPT = ("You are an aircraft maintenance assistant. Answer ONLY from the numbered past reports. "
                 "Say which corrective actions fixed the problem before and cite the reports like [1]. "
                 "If the reports do not answer the question, say: I don't know.")


def make_client(api_key):
    return OpenAI(api_key=api_key)


def build_messages(question, reports):
    """reports = DataFrame with the retrieved past reports, best match first."""
    lines = []
    for number, (_, row) in enumerate(reports.iterrows(), start=1):
        lines.append(f"[{number}] ({row.AircraftMake} {row.AircraftModel}) {row.text[:400]}")
    context = "\n".join(lines)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Past reports:\n{context}\n\nQuestion: {question}\nAnswer in 2-3 sentences."}]


def ask_llm(client, messages):
    response = client.chat.completions.create(model=OPENAI_MODEL, messages=messages, max_completion_tokens=300)
    return response.choices[0].message.content.strip()