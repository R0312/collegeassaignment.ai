# Global Country Facts RAG Chatbot

A dataset-grounded chatbot that answers country questions from a public CSV. It demonstrates loading and cleaning real public data, converting rows into searchable fact documents, creating Sentence Transformers embeddings, retrieving with FAISS, and generating grounded answers with Groq when configured.

## Public dataset

The bundled `data/countries.csv` is the Annexare **Countries, Languages & Continents** dataset, downloaded from [`annexare/Countries`](https://github.com/annexare/Countries/blob/main/dist/countries.csv). It contains 252 country and territory records with country code, name, native name, calling code, continent, capital, currency code, and language codes. The publisher provides it under the MIT license; the license text is included in `data/LICENSE-Countries-MIT.txt`.

The editable `data/country_faqs.csv` contains 3,930 FAQ question phrasings generated from those public records. The chatbot groups the phrasings into country facts and searches across them, including common country aliases. Each answer remains traceable to the source country row. Currency and language values are codes because those are the values present in the CSV.

## Features

- Pandas CSV loading with duplicate and empty-name cleanup.
- Sentence Transformers (`all-MiniLM-L6-v2`) embeddings and FAISS cosine-similarity search.
- Fact-level documents, top-k retrieval, and a relevance threshold.
- Groq LLM generation restricted to retrieved country data.
- Exact fallback for information missing from the dataset.
- No-key mode returns the retrieved fact directly, keeping the app usable without Groq credentials.
- Streamlit chat history, source rows, similarity scores, and clear-chat control.

## Setup

Python 3.10 or newer is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

A local `.env` file is included with an empty `GROQ_API_KEY`; `.env.example` is the safe template for setting up another checkout. `.env` is excluded by `.gitignore` so a real key stays local. To use Groq, put your own key in `.env`. The default model can be changed with `GROQ_MODEL`.

The first launch downloads the embedding model. Internet access is required for that first download and for Groq responses.

## Run

```powershell
streamlit run app.py
```

## Example questions

- What is India's capital?
- Which continent is Nepal in?
- What currency code does Japan use?
- What is the currency of India?
- What language codes are listed for India?
- What is Brazil's international calling code?
- What is the calling code of USA?
- What is the population of India? (not included, so the chatbot should refuse)

## Project files

```text
app.py
data/countries.csv
data/LICENSE-Countries-MIT.txt
src/data_loader.py
src/retriever.py
src/llm.py
src/chatbot.py
scripts/evaluate.py
requirements.txt
.env.example
.env
test_report.md
```

Regenerate the 14-case report with `python scripts/evaluate.py`. The report checks the expected top source and exact answer for supported questions and the exact fallback for unsupported questions. It reports whether it ran in extractive mode or with Groq.

To rebuild the FAQ CSV from the original public CSV after editing or replacing it, run:

```powershell
python scripts/build_faqs.py
```

## Notes

This sample dataset contains country reference fields, not population, GDP, weather, fees, or other demographic/economic measures. Values such as currencies and languages are returned as the source CSV's codes. Tune the similarity threshold against representative in-dataset and out-of-dataset questions before presenting results.
