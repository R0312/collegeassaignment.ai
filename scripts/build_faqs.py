from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.chatbot import PUBLIC_DATASET_PATH
from src.data_loader import load_dataset, to_documents


def main():
    public_rows = load_dataset(PUBLIC_DATASET_PATH)
    facts = to_documents(public_rows)
    rows = [
        {"id": fact["id"], "question": question, "answer": fact["answer"], "source": fact["source"]}
        for fact in facts
        for question in fact["search_questions"]
    ]
    output = ROOT / "data" / "country_faqs.csv"
    pd.DataFrame(rows).drop_duplicates(subset=["id", "question"]).to_csv(output, index=False)
    print(f"Wrote {len(rows)} FAQ records from {len(public_rows)} public country rows to {output}")


if __name__ == "__main__":
    main()
