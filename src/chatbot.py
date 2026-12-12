from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from .data_loader import load_dataset, to_documents
from .llm import generate_answer
from .retriever import RetrievedRecord, Retriever

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DATASET_PATH = ROOT / "data" / "countries.csv"
DATASET_PATH = ROOT / "data" / "country_faqs.csv"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class ChatResult:
    answer: str
    sources: list[RetrievedRecord]
    mode: str


class DatasetChatbot:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    @classmethod
    def from_default_dataset(cls):
        return cls.from_dataset(DATASET_PATH)

    @classmethod
    def from_dataset(cls, path: str | Path, top_k: int = 3, threshold: float = 0.30):
        frame = load_dataset(path)
        retriever = Retriever(to_documents(frame), MODEL_NAME, top_k=top_k, threshold=threshold)
        return cls(retriever)

    def ask(self, question: str) -> ChatResult:
        question = question.strip()
        if not question:
            return ChatResult("Please enter a question.", [], "validation")
        records = self.retriever.search(question)
        answer, mode = generate_answer(question, records)
        return ChatResult(answer, records, mode)
