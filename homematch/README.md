# 🏙️ HomeMatch — Mumbai Rental RAG Pipeline

A fully working **Retrieval-Augmented Generation** system that takes 23,405 Mumbai
rental listings from MagicBricks, indexes them in ChromaDB, and delivers
personalised rental recommendations via an OpenAI-powered RAG chain.

---

## Architecture

```
Data layer        MagicBricks CSV (23,405 listings)
                      ↓  data_pipeline.py
                  Data cleaning + LLM description enrichment

Indexing layer        ↓  indexer.py
                  Text splitter (500-char / 60-overlap)
                      ↓
                  OpenAI Embeddings (text-embedding-3-small)
                      ↓
                  ChromaDB (persisted to ./chroma_db)

Query layer           ↓  query_layer.py
                  7-question tenant survey
                      ↓
                  LLM query parser (Q&A → search string + filters)
                      ↓
                  Similarity search (Top-K = 3)

RAG chain             ↓  rag_chain.py
                  LangChain RetrievalQA (chain_type = stuff)
                      ↓
                  RAG prompt template (context + query → LLM)
                      ↓
                  OpenAI GPT-4o — reasons over retrieved docs

Output            Personalised rental recommendations
```

---

## Quick-start

### 1. Prerequisites

- Python 3.10+
- An OpenAI API key

### 2. Install

```bash
git clone <your-repo>
cd homematch
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
```

### 4. Run the CLI (recommended first run)

```bash
python main.py
```

This will:
1. Clean `data/Mumbai_property_details.csv` → `data/cleaned_properties.csv`
2. Embed all 23k properties and store vectors in `chroma_db/`  *(~5–10 min, ~$1–2 in API costs)*
3. Launch the 7-question survey
4. Print personalised recommendations

### 5. Run the Streamlit web UI

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## CLI flags

| Flag | Description |
|------|-------------|
| `--clean-only` | Clean data and exit (no indexing) |
| `--index-only` | Clean + index and exit (no survey) |
| `--reset-index` | Delete and fully rebuild ChromaDB |
| `--force-clean` | Re-clean even if cleaned CSV already exists |
| `--enrich` | LLM-enrich short descriptions before indexing |
| `--enrich-max N` | Max rows to enrich (default 200) |

---

## Project structure

```
homematch/
├── data/
│   ├── Mumbai_property_details.csv   ← original dataset (you provide)
│   └── cleaned_properties.csv        ← auto-generated
├── chroma_db/                         ← auto-generated vector store
├── src/
│   ├── data_pipeline.py              ← Step 1: clean + enrich
│   ├── indexer.py                    ← Step 2: embed + index
│   ├── query_layer.py                ← Step 3: survey + retrieval
│   └── rag_chain.py                  ← Step 4: LangChain RAG chain
├── main.py                            ← CLI orchestrator
├── app.py                             ← Streamlit web UI
├── requirements.txt
└── .env.example
```

---

## Cost estimate

| Step | Model | Approx. cost |
|------|-------|-------------|
| Embed 23k properties | text-embedding-3-small | ~$0.50–1.00 |
| Per query (retrieval + LLM) | gpt-4o | ~$0.02–0.05 |
| Description enrichment (optional, 200 rows) | gpt-4o-mini | ~$0.05 |

---

## Customisation

- **Top-K results**: change `TOP_K = 3` in `query_layer.py`
- **Chunk size**: change `CHUNK_SIZE` / `CHUNK_OVERLAP` in `indexer.py`
- **LLM model**: change `model="gpt-4o"` in `rag_chain.py`
- **Embedding model**: change in both `indexer.py` and `query_layer.py`
- **Survey questions**: edit `SURVEY_QUESTIONS` in `query_layer.py`

---

## Dataset

MagicBricks Mumbai dataset — 23,405 rental listings with:
`Title, Price, Area, BHK, Bathrooms, Furnished, Balconies, Floor,
Ownership, Facing, Amenities, Transaction Type, Property Type,
Location, Year of Construction, Is Luxury, Description, Property Image`
