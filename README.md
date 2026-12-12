# RAG-Based College FAQ Chatbot

A Retrieval-Augmented Generation chatbot that answers questions **only** from a supplied FAQ dataset.
If the answer isn't in the dataset it replies: *"I could not find this information in the provided dataset."*

## Features
- CSV/JSON loading with cleaning (missing values, duplicates, whitespace)
- Semantic search with Sentence Transformers + FAISS (index saved to disk and reused)
- Top-k retrieval with a similarity threshold to reject irrelevant matches
- Groq-hosted open-weight LLM with a strict "context only" prompt
- Streamlit chat UI with history, clear-chat button and optional retrieved sources with similarity scores

## Tech stack
Python, Pandas, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, Groq API (GPT-OSS 120B), Streamlit.

## Architecture
User question -> embedding -> FAISS top-k -> similarity threshold -> LLM prompt with context -> grounded answer -> Streamlit

If no record passes the threshold, the LLM is not called and the fallback is returned directly.

## Project structure
```
data/college_faq.csv   dataset (fictional college, 32 FAQs)
src/                   data_loader, preprocessing, embeddings, vector_store, retriever, llm, chatbot
tests/run_tests.py     runs test questions and writes test_report.md
app.py                 Streamlit UI
```

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```
Get a free key at https://console.groq.com and put it in `.env` as `GROQ_API_KEY`.

## Run
```bash
streamlit run app.py
```
The first run downloads the embedding model and builds the FAISS index (saved in `index/`).
If you change the dataset, delete the `index/` folder so it rebuilds.

## Testing
```bash
python -m tests.run_tests
```
This writes `test_report.md` with expected vs actual answers.

## Configuration (environment variables)
| Variable | Default | Purpose |
|----------|---------|---------|
| GROQ_API_KEY | none | Groq credentials (required) |
| GROQ_MODEL | openai/gpt-oss-120b | LLM used |
| TOP_K | 3 | Records retrieved per question |
| SIMILARITY_THRESHOLD | 0.40 | Minimum cosine similarity |

## Sample questions
| Question | Expected behavior |
|----------|-------------------|
| What is the admission eligibility for Computer Science? | Answers from the dataset |
| Does the institution help students find jobs? | Paraphrase, retrieves placement info |
| What is the hostel fee? | Fallback (hostels exist, fee is not listed) |
| What is the weather today? | Fallback |
