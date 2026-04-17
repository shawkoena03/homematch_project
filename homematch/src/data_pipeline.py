"""
Step 1 — Data Layer
  - Load Mumbai_property_details.csv
  - Clean / normalise every column
  - Optionally enrich short descriptions with 2 rich paragraphs via Mistral 7B
  - Save cleaned data to data/cleaned_properties.csv
"""

import re
import os
import json
import time
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

RAW_CSV   = Path(__file__).parent.parent / "data" / "Mumbai_property_details.csv"
CLEAN_CSV = Path(__file__).parent.parent / "data" / "cleaned_properties.csv"


# ── helpers ─────────────────────────────────────────────────────────────────

def parse_price(price_str: str) -> float | None:
    """Convert '70,000' / '1.4 Lac' / '2.5 Cr' → float rupees."""
    if pd.isna(price_str):
        return None
    s = str(price_str).strip().lower().replace(",", "")
    multiplier = 1
    if "cr" in s:
        multiplier = 1_00_00_000
        s = re.sub(r"[^\d.]", "", s.replace("cr", ""))
    elif "lac" in s or "lakh" in s:
        multiplier = 1_00_000
        s = re.sub(r"[^\d.]", "", re.sub(r"lac|lakh", "", s))
    else:
        s = re.sub(r"[^\d.]", "", s)
    try:
        return float(s) * multiplier
    except ValueError:
        return None


def parse_area(area_str: str) -> float | None:
    """Extract numeric sqft from '750 12800' (area sqft).  The CSV has two
    numbers separated by space – first is carpet area, second is super area.
    We keep carpet area (first number)."""
    if pd.isna(area_str):
        return None
    nums = re.findall(r"\d+", str(area_str))
    return float(nums[0]) if nums else None


def clean_amenities(amenities_str: str) -> str:
    if pd.isna(amenities_str):
        return ""
    return ", ".join([a.strip() for a in str(amenities_str).split(",") if a.strip()])


def extract_neighbourhood(title: str) -> str:
    """
    MagicBricks titles follow patterns:
      '3BHK … for Rent in <Society> at <Neighbourhood>'  → return Neighbourhood
      '3BHK … for Rent in <Neighbourhood>'               → return Neighbourhood
    """
    import re
    # 'at <Neighbourhood>' wins when present
    m = re.search(r'\bat\s+(.+)$', str(title), re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # fallback: 'in <Neighbourhood>'
    m = re.search(r'\bin\s+(.+)$', str(title), re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return "Mumbai"


# ── main cleaning ────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # price
    df["price_rupees"] = df["Price"].apply(parse_price)

    # area — carpet sqft
    df["area_sqft"] = df["Area"].apply(parse_area)

    # BHK — fill missing with median, cast int
    df["BHK"] = pd.to_numeric(df["BHK"], errors="coerce")
    df["BHK"] = df["BHK"].fillna(df["BHK"].median()).astype(int)

    # Bathrooms
    df["Bathrooms"] = pd.to_numeric(df["Bathrooms"], errors="coerce")
    df["Bathrooms"] = df["Bathrooms"].fillna(df["Bathrooms"].median()).astype(int)

    # Balconies
    df["Balconies"] = pd.to_numeric(df["Balconies"], errors="coerce").fillna(0).astype(int)

    # Floor
    df["Floor"] = pd.to_numeric(df["Floor"], errors="coerce").fillna(0).astype(int)

    # Year of Construction
    df["Year of Construction"] = pd.to_numeric(df["Year of Construction"], errors="coerce")

    # Furnished — fill missing
    df["Furnished"] = df["Furnished"].fillna("Unknown")

    # Is Luxury — normalise
    df["Is Luxury"] = df["Is Luxury"].fillna("F").apply(
        lambda x: True if str(x).strip().upper() in ("T", "TRUE", "YES", "1") else False
    )

    # Amenities
    df["Amenities"] = df["Amenities"].apply(clean_amenities)

    # Neighbourhood — extracted from Title (much richer than Location column)
    df["neighbourhood"] = df["Title"].apply(extract_neighbourhood)

    # Facing / Ownership
    df["Facing"]    = df["Facing"].fillna("Not specified")
    df["Ownership"] = df["Ownership"].fillna("Not specified")

    # Transaction Type
    df["Transaction Type"] = df["Transaction Type"].fillna("Rent")

    # Drop rows with no price or area
    df = df.dropna(subset=["price_rupees", "area_sqft"])

    # Reset index
    df = df.reset_index(drop=True)
    df["property_id"] = df.index.astype(str)

    return df


# ── LLM description enrichment ──────────────────────────────────────────────

ENRICH_SYSTEM = """You are a real-estate copywriter for Mumbai properties.
Given a brief property note you will write exactly 2 rich paragraphs that:
1. Vividly describe the property's size, layout, amenities, and location feel.
2. Paint a picture of the lifestyle a tenant will enjoy.

Rules:
- Keep all factual numbers exactly as provided.
- Do NOT invent amenities not mentioned.
- Output ONLY the two paragraphs, no headings, no bullet points.
- Total length: 120–180 words."""


def enrich_description(row: pd.Series, client) -> str:
    """Call Mistral 7B to enrich a short description into 2 rich paragraphs."""
    short = str(row.get("Description", "")).strip()
    context = (
        f"Title: {row.get('Title', '')}\n"
        f"Location: {row.get('Location', '')}\n"
        f"BHK: {row.get('BHK', '')}, Bathrooms: {row.get('Bathrooms', '')}, "
        f"Area: {row.get('area_sqft', '')} sqft\n"
        f"Price: ₹{row.get('price_rupees', '')}/month\n"
        f"Furnished: {row.get('Furnished', '')}\n"
        f"Floor: {row.get('Floor', '')}\n"
        f"Amenities: {row.get('Amenities', '')}\n"
        f"Facing: {row.get('Facing', '')}\n"
        f"Luxury: {'Yes' if row.get('Is Luxury') else 'No'}\n"
        f"Existing note: {short}"
    )

    prompt = f"<s>[INST] {ENRICH_SYSTEM}\n\n{context} [/INST]"

    response = client.text_generation(
        prompt,
        model="mistralai/Mistral-7B-Instruct-v0.3",
        max_new_tokens=300,
        temperature=0.7,
        do_sample=True,
    )
    return response.strip()


def enrich_batch(df: pd.DataFrame, max_rows: int = 200, sleep: float = 0.3) -> pd.DataFrame:
    """Enrich the first `max_rows` rows that have short descriptions (<100 chars)."""
    try:
        from huggingface_hub import InferenceClient
        client = InferenceClient(token=os.environ["HF_TOKEN"])
    except Exception as e:
        print(f"[enrich] Skipping enrichment — could not initialise HuggingFace client: {e}")
        return df

    short_mask = df["Description"].str.len() < 100
    targets = df[short_mask].head(max_rows).index

    print(f"[enrich] Enriching {len(targets)} short descriptions …")
    for i, idx in enumerate(targets):
        try:
            df.at[idx, "Description"] = enrich_description(df.loc[idx], client)
            if i % 20 == 0:
                print(f"  [{i}/{len(targets)}]")
            time.sleep(sleep)
        except Exception as e:
            print(f"  [skip {idx}] {e}")

    return df


# ── entry-point ──────────────────────────────────────────────────────────────

def run(enrich: bool = False, enrich_max: int = 200) -> pd.DataFrame:
    print(f"[clean] Loading {RAW_CSV} …")
    df_raw = pd.read_csv(RAW_CSV, dtype=str)

    # BHK and numeric cols may come as str from dtype=str
    for col in ["BHK", "Bathrooms", "Balconies", "Floor"]:
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

    df = clean_data(df_raw)
    print(f"[clean] After cleaning: {len(df):,} rows, {df.shape[1]} columns")

    if enrich:
        df = enrich_batch(df, max_rows=enrich_max)

    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)
    print(f"[clean] Saved → {CLEAN_CSV}")
    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--enrich", action="store_true", help="LLM-enrich short descriptions")
    ap.add_argument("--enrich-max", type=int, default=200)
    args = ap.parse_args()
    run(enrich=args.enrich, enrich_max=args.enrich_max)
