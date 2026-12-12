from __future__ import annotations

from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {"Code", "Name", "Native", "Phone", "Continent", "Capital", "Currency", "Languages"}
FAQ_COLUMNS = {"id", "question", "answer", "source"}
ALIASES = {
    "United States": ["USA", "US", "America", "United States of America"],
    "United Kingdom": ["UK", "Britain", "Great Britain"],
    "United Arab Emirates": ["UAE"],
    "South Korea": ["Republic of Korea"],
    "North Korea": ["Democratic People's Republic of Korea"],
    "Czechia": ["Czech Republic"],
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load either the public country CSV or its generated FAQ CSV."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Dataset must be a .csv file.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if FAQ_COLUMNS.issubset(frame.columns):
        frame = frame.drop_duplicates(subset=["id", "question"], keep="first")
        frame = frame[(frame["question"].str.strip() != "") & (frame["answer"].str.strip() != "")]
        return frame.reset_index(drop=True)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Country CSV is missing columns: {', '.join(sorted(missing))}")
    frame = frame.drop_duplicates(subset=["Code"], keep="first")
    frame = frame[frame["Name"].str.strip() != ""]
    return frame.reset_index(drop=True)


def to_documents(frame: pd.DataFrame) -> list[dict[str, str]]:
    """Convert country rows or FAQ rows into searchable fact-level documents."""
    if FAQ_COLUMNS.issubset(frame.columns):
        documents = []
        for fact_id, group in frame.groupby("id", sort=False):
            first = group.iloc[0]
            questions = list(dict.fromkeys(group["question"].tolist()))
            documents.append({
                "id": fact_id,
                "question": questions[0],
                "search_questions": questions,
                "answer": first["answer"],
                "source": first["source"],
                "text": f"Question: {questions[0]}\nAnswer: {first['answer']}",
            })
        return documents

    documents: list[dict[str, str]] = []
    for row in frame.to_dict(orient="records"):
        country = row["Name"].strip()
        code = row["Code"].strip()
        country_names = [country, *ALIASES.get(country, [])]
        questions = {
            "capital": [f"What is the capital of {n}?" for n in country_names]
                + [f"What is the capital city of {n}?" for n in country_names],
            "continent": [f"Which continent is {n} in?" for n in country_names]
                + [f"What continent contains {n}?" for n in country_names],
            "currency": [f"What currency code does {n} use?" for n in country_names]
                + [f"What is the currency of {n}?" for n in country_names]
                + [f"Which currency is used in {n}?" for n in country_names],
            "languages": [f"Which language codes are listed for {n}?" for n in country_names]
                + [f"What languages are listed for {n}?" for n in country_names],
            "phone": [f"What is the international calling code for {n}?" for n in country_names]
                + [f"What is the calling code of {n}?" for n in country_names]
                + [f"What is {n}'s international dialing code?" for n in country_names]
                + [f"What is the country code to call {n}?" for n in country_names],
            "code": [f"What is the ISO country code for {n}?" for n in country_names],
            "native": [f"What is the native name of {n}?" for n in country_names],
        }
        facts = [
            ("capital", f"What is the capital of {country}?", f"{row['Capital']} is listed as the capital of {country}.", row["Capital"]),
            ("continent", f"Which continent is {country} in?", f"{country} is listed in {row['Continent']}.", row["Continent"]),
            ("currency", f"What currency code does {country} use?", f"The currency code listed for {country} is {row['Currency']}.", row["Currency"]),
            ("languages", f"Which language codes are listed for {country}?", f"The language codes listed for {country} are {row['Languages']}.", row["Languages"]),
            ("phone", f"What is the international calling code for {country}?", f"The international calling code listed for {country} is +{row['Phone']}.", row["Phone"]),
            ("code", f"What is the ISO country code for {country}?", f"The ISO country code listed for {country} is {code}.", code),
            ("native", f"What is the native name of {country}?", f"The native name listed for {country} is {row['Native']}.", row["Native"]),
        ]
        for kind, question, answer, value in facts:
            if value.strip():
                documents.append({
                    "id": f"{code}-{kind}",
                    "question": question,
                    "search_questions": questions[kind],
                    "answer": answer,
                    "source": f"countries.csv · {code} · {country}",
                    "text": f"Question: {question}\nAnswer: {answer}",
                })
    return documents
