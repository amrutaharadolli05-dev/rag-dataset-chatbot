"""Step 8: grounded answering pipeline (retrieve -> threshold -> LLM)."""
from .llm import FALLBACK, generate_answer
from .retriever import Retriever


class RAGChatbot:
    def __init__(self):
        self.retriever = Retriever()

    def ask(self, question: str) -> dict:
        question = question.strip()
        if not question:
            return {"answer": "Please type a question.", "sources": [], "grounded": False}

        hits = self.retriever.retrieve(question)

        # Guard 1: nothing relevant retrieved -> never call the LLM
        if not hits:
            return {"answer": FALLBACK, "sources": [], "grounded": True}

        # Guard 2: the LLM is told to use only this context
        answer = generate_answer(question, hits)
        return {"answer": answer, "sources": hits, "grounded": True}
