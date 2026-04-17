"""
Step 3 — Query Layer
  - 7-question Mumbai-specific tenant survey
  - LLM query parser: Q&A answers → search query string + filter dict
  - Similarity search against ChromaDB (Top-K=3 chunks)
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION = "mumbai_properties"
TOP_K      = 3


# ── Tenant survey ────────────────────────────────────────────────────────────

SURVEY_QUESTIONS = [
    {
        "key":      "budget",
        "question": "What is your monthly rent budget? (e.g. ₹30,000 / ₹1.5 Lac)",
    },
    {
        "key":      "location",
        "question": "Which area(s) of Mumbai do you prefer? (e.g. Bandra, Andheri, Powai, Lower Parel, no preference)",
    },
    {
        "key":      "bhk",
        "question": "How many bedrooms (BHK) do you need? (1 / 2 / 3 / 4+)",
    },
    {
        "key":      "furnished",
        "question": "Do you need the flat to be Furnished, Semi-Furnished, or Unfurnished?",
    },
    {
        "key":      "amenities",
        "question": "Which amenities are most important to you? (e.g. pool, gym, parking, security, garden)",
    },
    {
        "key":      "commute",
        "question": "Where is your workplace / school? This helps us prioritise neighbourhoods.",
    },
    {
        "key":      "lifestyle",
        "question": "Any lifestyle preferences? (e.g. pet-friendly, quiet building, sea view, near metro, luxury)",
    },
]


def run_survey() -> dict[str, str]:
    """Interactive CLI survey. Returns {key: answer} dict."""
    print("\n" + "=" * 60)
    print("  HomeMatch — Mumbai Rental Finder")
    print("  Please answer 7 quick questions so we can find your ideal home.")
    print("=" * 60 + "\n")

    answers: dict[str, str] = {}
    for i, q in enumerate(SURVEY_QUESTIONS, 1):
        print(f"Q{i}. {q['question']}")
        ans = input("   Your answer: ").strip()
        answers[q["key"]] = ans if ans else "No preference"
        print()

    return answers


# ── LLM query parser ─────────────────────────────────────────────────────────

PARSER_SYSTEM = """You are a Mumbai real-estate query parser.
Given a tenant's survey answers, produce a JSON object with exactly these keys:

{
  "search_query": "a concise natural-language search query (≤30 words) that captures the tenant's ideal property",
  "filters": {
    "min_bhk":        <int or null>,
    "max_bhk":        <int or null>,
    "max_price":      <float rupees/month or null>,
    "min_price":      <float rupees/month or null>,
    "furnished":      <"Furnished"|"Semi-Furnished"|"Unfurnished"|null>,
    "location_hint":  <string with area names separated by comma, or null>,
    "is_luxury":      <true|false|null>
  }
}

Rules:
- Infer numbers from text: "1.5 Lac" = 150000, "70k" = 70000, "2 Cr" = 20000000
- If tenant says "no preference" for a field, set that filter to null
- Output ONLY valid JSON, no markdown fences, no explanation.
"""


def parse_survey_to_query(answers: dict[str, str], client) -> dict:
    """Use Mistral 7B via HuggingFace Inference API to convert raw survey answers into a structured query."""
    answers_text = "\n".join(
        f"{q['key']}: {answers.get(q['key'], 'No preference')}"
        for q in SURVEY_QUESTIONS
    )

    prompt = f"<s>[INST] {PARSER_SYSTEM}\n\n{answers_text} [/INST]"

    response = client.text_generation(
        prompt,
        model="mistralai/Mistral-7B-Instruct-v0.3",
        max_new_tokens=400,
        temperature=0.1,
        do_sample=True,
    )

    raw = response.strip()
    # strip accidental markdown fences
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # fallback — no filters
        return {"search_query": " ".join(answers.values()), "filters": {}}


# ── Retriever ─────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    chunk_id:   str
    document:   str
    metadata:   dict
    distance:   float


def build_chroma_where(filters: dict) -> dict | None:
    """Convert structured filter dict → ChromaDB $where clause."""
    conditions = []

    if filters.get("min_bhk"):
        conditions.append({"bhk": {"$gte": int(filters["min_bhk"])}})
    if filters.get("max_bhk"):
        conditions.append({"bhk": {"$lte": int(filters["max_bhk"])}})
    if filters.get("max_price"):
        conditions.append({"price_rupees": {"$lte": float(filters["max_price"])}})
    if filters.get("min_price"):
        conditions.append({"price_rupees": {"$gte": float(filters["min_price"])}})
    if filters.get("furnished"):
        conditions.append({"furnished": {"$eq": filters["furnished"]}})
    if filters.get("is_luxury") is True:
        conditions.append({"is_luxury": {"$eq": True}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def similarity_search(
    query_text: str,
    filters:    dict,
    top_k:      int = TOP_K,
) -> list[SearchResult]:
    """Embed query and retrieve top-K chunks from ChromaDB."""
    from langchain_huggingface import HuggingFaceEmbeddings
    import chromadb

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
    )
    query_vec = embeddings.embed_query(query_text)

    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma.get_collection(COLLECTION)

    where = build_chroma_where(filters)
    kwargs = dict(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    try:
        results = collection.query(**kwargs)
    except Exception as e:
        # fallback without filters if none match
        print(f"[retriever] Filter query failed ({e}), retrying without filters …")
        results = collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

    hits = []
    if results["ids"] and results["ids"][0]:
        for cid, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append(SearchResult(chunk_id=cid, document=doc, metadata=meta, distance=dist))

    return hits
