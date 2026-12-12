"""Step 7: Groq LLM call with a strict grounding prompt."""
import os

from groq import Groq

FALLBACK = "I could not find this information in the provided dataset."
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_PROMPT = f"""You are a college FAQ assistant.
Answer using ONLY the retrieved context provided by the user message.
Rules:
- Do not use general knowledge. Do not assume or invent missing details.
- If the context does not contain the specific answer to the question, reply exactly:
  "{FALLBACK}"
- Mentioning a related topic is not enough: the context must actually answer the question
  (for example, if hostels exist but no fee is listed, a fee question is NOT answered).
- Keep the answer short and factual."""


def generate_answer(question: str, context_docs: list) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    context = "\n".join(f"[{d['source_id']}] {d['text']}" for d in context_docs)
    user_msg = f"Retrieved context:\n{context}\n\nQuestion: {question}"

    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    return resp.choices[0].message.content.strip()
