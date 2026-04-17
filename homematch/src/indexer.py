"""
Step 2 — Indexing Layer
  - Load cleaned CSV
  - Build rich text chunk per property
  - Split with 500-char / 60-overlap splitter
  - Embed with HuggingFace sentence-transformers (all-MiniLM-L6-v2)
  - Persist vectors in ChromaDB (./chroma_db)
"""

import os
import json
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

CLEAN_CSV   = Path(__file__).parent.parent / "data" / "cleaned_properties.csv"
CHROMA_DIR  = Path(__file__).parent.parent / "chroma_db"
COLLECTION  = "mumbai_properties"
CHUNK_SIZE  = 500
CHUNK_OVERLAP = 60
BATCH_SIZE  = 100   # upsert in batches to avoid memory spikes


# ── build document text ──────────────────────────────────────────────────────

def row_to_text(row: pd.Series) -> str:
    """Convert a single property row to a human-readable passage."""
    price_str = f"₹{int(row['price_rupees']):,}/month" if pd.notna(row.get("price_rupees")) else "Price on request"
    area_str  = f"{int(row['area_sqft'])} sqft" if pd.notna(row.get("area_sqft")) else "Area not specified"
    neighbourhood = row.get("neighbourhood") or row.get("Location", "Mumbai")

    lines = [
        f"Property: {row.get('Title', '')}",
        f"Neighbourhood: {neighbourhood}, Mumbai",
        f"Type: {row.get('Property Type', '')} | BHK: {row.get('BHK', '')} | Bathrooms: {row.get('Bathrooms', '')}",
        f"Area: {area_str} | Floor: {row.get('Floor', '')}",
        f"Rent: {price_str}",
        f"Furnished: {row.get('Furnished', '')} | Facing: {row.get('Facing', '')}",
        f"Balconies: {row.get('Balconies', 0)} | Luxury: {'Yes' if row.get('Is Luxury') else 'No'}",
        f"Amenities: {row.get('Amenities', 'None listed')}",
        f"Ownership: {row.get('Ownership', '')}",
        f"Year built: {int(row['Year of Construction']) if pd.notna(row.get('Year of Construction')) else 'Unknown'}",
        "",
        str(row.get("Description", "")),
    ]
    return "\n".join(lines)


def build_metadata(row: pd.Series) -> dict:
    """Scalar metadata for filtering inside ChromaDB."""
    neighbourhood = str(row.get("neighbourhood") or row.get("Location", "Mumbai"))
    return {
        "property_id":    str(row.get("property_id", "")),
        "title":          str(row.get("Title", "")),
        "location":       str(row.get("Location", "")),
        "neighbourhood":  neighbourhood,
        "bhk":            int(row.get("BHK", 0)),
        "bathrooms":      int(row.get("Bathrooms", 0)),
        "area_sqft":      float(row.get("area_sqft", 0)),
        "price_rupees":   float(row.get("price_rupees", 0)),
        "furnished":      str(row.get("Furnished", "")),
        "is_luxury":      bool(row.get("Is Luxury", False)),
        "property_type":  str(row.get("Property Type", "")),
        "floor":          int(row.get("Floor", 0)),
        "amenities":      str(row.get("Amenities", "")),
        "facing":         str(row.get("Facing", "")),
    }


# ── index ────────────────────────────────────────────────────────────────────

def build_index(df: pd.DataFrame | None = None, reset: bool = False) -> None:
    """Embed all properties and persist to ChromaDB."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    import chromadb

    # Load data
    if df is None:
        if not CLEAN_CSV.exists():
            raise FileNotFoundError(f"Run data_pipeline.py first — {CLEAN_CSV} not found.")
        df = pd.read_csv(CLEAN_CSV)

    print(f"[index] {len(df):,} properties to index …")

    # Embeddings — local HuggingFace model (free, no API key needed)
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
    )

    # Text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    # ChromaDB persistent client
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset and COLLECTION in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(COLLECTION)
        print(f"[index] Deleted existing collection '{COLLECTION}'")

    collection = chroma.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(collection.get(include=[])["ids"])
    print(f"[index] Already indexed: {len(existing_ids):,}")

    # Build chunks + metadata
    all_ids, all_texts, all_metas = [], [], []

    for _, row in df.iterrows():
        pid = str(row.get("property_id", _))
        full_text = row_to_text(row)
        chunks    = splitter.split_text(full_text)
        meta      = build_metadata(row)

        for c_idx, chunk in enumerate(chunks):
            chunk_id = f"{pid}_c{c_idx}"
            if chunk_id in existing_ids:
                continue
            all_ids.append(chunk_id)
            all_texts.append(chunk)
            all_metas.append(meta)

    print(f"[index] New chunks to embed: {len(all_ids):,}")
    if not all_ids:
        print("[index] Nothing new — index is up to date.")
        return

    # Embed + upsert in batches
    for start in range(0, len(all_ids), BATCH_SIZE):
        batch_ids   = all_ids[start : start + BATCH_SIZE]
        batch_texts = all_texts[start : start + BATCH_SIZE]
        batch_metas = all_metas[start : start + BATCH_SIZE]

        batch_embeddings = embeddings.embed_documents(batch_texts)

        collection.upsert(
            ids=batch_ids,
            documents=batch_texts,
            embeddings=batch_embeddings,
            metadatas=batch_metas,
        )

        done = min(start + BATCH_SIZE, len(all_ids))
        print(f"  [{done:,}/{len(all_ids):,}] embedded & upserted")

    print(f"[index] Done. Collection size: {collection.count():,} chunks")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="Delete and rebuild the collection")
    args = ap.parse_args()
    build_index(reset=args.reset)
