from __future__ import annotations

from dataclasses import dataclass
import re
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class RetrievedRecord:
    id: str
    question: str
    answer: str
    source: str
    score: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class Retriever:
    def __init__(self, documents: list[dict[str, str]], model_name: str, top_k: int = 3, threshold: float = 0.30):
        if not documents:
            raise ValueError("Cannot build a search index from an empty dataset.")
        self.documents = documents
        self.top_k = top_k
        self.threshold = threshold
        self.model = SentenceTransformer(model_name)
        # Embed FAQ phrasing variants while retaining one traceable answer/source per fact.
        self.vector_documents: list[int] = []
        search_questions: list[str] = []
        for doc_i, doc in enumerate(documents):
            for question in doc.get("search_questions", [doc["question"]]):
                search_questions.append(question)
                self.vector_documents.append(doc_i)
        vectors = self.model.encode(search_questions, convert_to_numpy=True, normalize_embeddings=True)
        vectors = np.asarray(vectors, dtype="float32")
        self.indices: dict[str, tuple[faiss.Index, list[int]]] = {}
        for topic in {doc["id"].rsplit("-", 1)[-1] for doc in documents}:
            positions = [i for i, doc_position in enumerate(self.vector_documents)
                         if documents[doc_position]["id"].rsplit("-", 1)[-1] == topic]
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors[positions])
            self.indices[topic] = (index, positions)

    @staticmethod
    def _topic(query: str) -> str | None:
        q = query.casefold()
        patterns = {
            "capital": r"\b(capital|capital city|seat of government|administrative center)\b",
            "continent": r"\b(continent|region|located in|situated in)\b",
            "currency": r"\b(currency|money|monetary)\b",
            "languages": r"\b(language|languages|spoken|speak)\b",
            "phone": r"\b(calling code|dialing code|dialling code|calling prefix|international prefix|phone code|telephone code|dialing|dialling)\b",
            "code": r"\b(iso code|alpha[- ]?2 code|country abbreviation)\b",
            "native": r"\b(native name|name in native language)\b",
        }
        for topic, pattern in patterns.items():
            if re.search(pattern, q):
                return topic
        # "country code" means the international phone prefix in ordinary questions;
        # explicit ISO wording is handled separately above.
        if re.search(r"\b(country code|international code)\b", q):
            return "phone"
        return None

    def search(self, query: str) -> list[RetrievedRecord]:
        topic = self._topic(query)
        if topic not in self.indices:
            return []
        index, positions = self.indices[topic]
        vector = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores, local_positions = index.search(np.asarray(vector, dtype="float32"), min(self.top_k * 4, index.ntotal))
        found = []
        seen: set[str] = set()
        for score, local_position in zip(scores[0], local_positions[0]):
            if local_position >= 0 and float(score) >= self.threshold:
                d = self.documents[self.vector_documents[positions[int(local_position)]]]
                if d["id"] in seen:
                    continue
                seen.add(d["id"])
                found.append(RetrievedRecord(d["id"], d["question"], d["answer"], d["source"], float(score)))
                if len(found) >= self.top_k:
                    break
        return found
