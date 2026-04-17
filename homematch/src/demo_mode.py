"""
Demo Mode — No API key required.

Uses pure pandas keyword + filter matching instead of embeddings.
Returns top-3 properties with a template-rendered recommendation.
Useful for:
  - Testing the pipeline before spending on embeddings
  - CI / integration tests
  - Showcasing the data layer without LLM costs

Usage:
  python src/demo_mode.py
  python main.py --demo
"""

from __future__ import annotations
import re
import sys
import pandas as pd
from pathlib import Path

CLEAN_CSV = Path(__file__).parent.parent / "data" / "cleaned_properties.csv"


# ── Keyword search ─────────────────────────────────────────────────────────────

def _parse_budget(budget_str: str) -> float | None:
    """Parse a free-text budget string to float rupees."""
    s = str(budget_str).lower().replace(",", "").strip()
    mult = 1
    if "cr" in s:
        mult = 1_00_00_000
        s = re.sub(r"[^\d.]", "", s.replace("cr", ""))
    elif "lac" in s or "lakh" in s or "l" in s:
        mult = 1_00_000
        s = re.sub(r"[^\d.]", "", re.sub(r"lac|lakh|l", "", s))
    elif "k" in s:
        mult = 1_000
        s = re.sub(r"[^\d.]", "", s.replace("k", ""))
    else:
        s = re.sub(r"[^\d.]", "", s)
    try:
        return float(s) * mult if s else None
    except ValueError:
        return None


def _bhk_from_str(bhk_str: str) -> int | None:
    m = re.search(r"\d+", str(bhk_str))
    return int(m.group()) if m else None


def keyword_search(
    df: pd.DataFrame,
    answers: dict[str, str],
    top_k: int = 3,
) -> pd.DataFrame:
    """
    Multi-stage keyword + numeric filter search.

    Strategy:
      1. Hard filter on BHK and budget (if parseable)
      2. Score remaining rows by keyword hits in Title + Description + Amenities
      3. Return top_k highest-scoring rows
    """
    mask = pd.Series([True] * len(df), index=df.index)

    # BHK filter
    bhk = _bhk_from_str(answers.get("bhk", ""))
    if bhk and bhk <= 4:
        mask &= df["BHK"] == bhk

    # Budget filter (use 20% headroom so we don't zero out the results)
    budget = _parse_budget(answers.get("budget", ""))
    if budget:
        mask &= df["price_rupees"] <= budget * 1.2

    # Furnished filter
    furn = answers.get("furnished", "").lower()
    if "semi" in furn:
        mask &= df["Furnished"].str.lower().str.contains("semi", na=False)
    elif "unfurnished" in furn:
        mask &= df["Furnished"].str.lower() == "unfurnished"
    elif "furnished" in furn:
        mask &= df["Furnished"].str.lower() == "furnished"

    filtered = df[mask].copy()

    # If too few results, relax BHK constraint
    if len(filtered) < top_k and bhk:
        filtered = df[df["price_rupees"] <= (budget * 1.2 if budget else float("inf"))].copy()

    if filtered.empty:
        filtered = df.copy()

    # Keyword scoring ─────────────────────────────────────────────────────────
    keywords: list[str] = []

    # neighbourhood / location keywords
    loc = answers.get("location", "")
    keywords += [w.strip().lower() for w in re.split(r"[,/]", loc) if len(w.strip()) > 2]

    # amenity keywords
    am = answers.get("amenities", "")
    keywords += [w.strip().lower() for w in re.split(r"[,/]", am) if len(w.strip()) > 2]

    # lifestyle keywords
    ls = answers.get("lifestyle", "")
    keywords += [w.strip().lower() for w in re.split(r"[,\s/]", ls) if len(w.strip()) > 3]

    # commute area
    comm = answers.get("commute", "")
    keywords += [w.strip().lower() for w in re.split(r"[,/\s]", comm) if len(w.strip()) > 3]

    def score_row(row: pd.Series) -> int:
        haystack = " ".join([
            str(row.get("Title", "")),
            str(row.get("neighbourhood", "")),
            str(row.get("Description", "")),
            str(row.get("Amenities", "")),
        ]).lower()
        return sum(1 for kw in keywords if kw in haystack)

    if keywords:
        filtered["_score"] = filtered.apply(score_row, axis=1)
        filtered = filtered.sort_values("_score", ascending=False)
    else:
        # No keywords → sort by price ascending
        filtered = filtered.sort_values("price_rupees")

    return filtered.head(top_k).reset_index(drop=True)


# ── Template recommendations ──────────────────────────────────────────────────

def _format_price(p: float) -> str:
    if p >= 1_00_000:
        return f"₹{p/1_00_000:.2f} Lac/month"
    return f"₹{int(p):,}/month"


def render_recommendations(results: pd.DataFrame, answers: dict[str, str]) -> str:
    lines = []
    medals = ["🥇", "🥈", "🥉"]

    for i, (_, row) in enumerate(results.iterrows()):
        medal   = medals[i] if i < 3 else f"#{i+1}"
        price   = _format_price(row["price_rupees"]) if pd.notna(row.get("price_rupees")) else "Price on request"
        area    = f"{int(row['area_sqft'])} sqft" if pd.notna(row.get("area_sqft")) else "N/A"
        hood    = row.get("neighbourhood", row.get("Location", "Mumbai"))
        amenity = row.get("Amenities", "")
        amenity_line = f"  🏊 Amenities : {amenity}" if amenity else ""

        block = [
            f"\n{'='*60}",
            f"  🏠 {medal}  Match #{i+1}",
            f"{'='*60}",
            f"  📍 {row.get('Title', '')}",
            f"  🗺️  Neighbourhood : {hood}, Mumbai",
            f"  🛏️  {row.get('BHK', '?')} BHK | 🚿 {row.get('Bathrooms','?')} bath | 📐 {area}",
            f"  🪑 {row.get('Furnished', '')} | ⬆️  Floor {row.get('Floor', '?')}",
            f"  💰 Rent : {price}",
        ]
        if amenity_line:
            block.append(amenity_line)

        # Personalised note
        notes = []
        budget = _parse_budget(answers.get("budget", ""))
        if budget and pd.notna(row.get("price_rupees")):
            saving = budget - row["price_rupees"]
            if saving > 0:
                notes.append(f"₹{int(saving):,} under your budget")

        loc_pref = answers.get("location", "").lower()
        if loc_pref and loc_pref not in ("no preference", ""):
            if any(w in str(hood).lower() for w in re.split(r"[,/ ]", loc_pref) if len(w) > 2):
                notes.append("matches your preferred neighbourhood")

        if notes:
            block.append(f"\n  ✅ Why it works : {' · '.join(notes)}")

        desc = str(row.get("Description", "")).strip()
        if desc and len(desc) > 30:
            block.append(f"\n  📝 {desc}")

        lines.extend(block)

    lines.append("\n" + "="*60)
    lines.append("  💡 HomeMatch Tips (Mumbai renting)")
    lines.append("="*60)
    lines.append("  1. Always visit in person before signing — photos can mislead.")
    lines.append("  2. Budget for a security deposit of 2–6 months' rent upfront.")
    lines.append("  3. Ask the society office about maintenance charges separately.")
    lines.append("  4. Check 4G/5G coverage inside the flat before committing.")
    lines.append("  5. Metro proximity adds value — check MMRC maps for upcoming lines.")

    return "\n".join(lines)


# ── Interactive demo survey ───────────────────────────────────────────────────

DEMO_SURVEY = [
    ("budget",    "💰 Monthly rent budget? (e.g. 50000 / 1.5 Lac)"),
    ("location",  "📍 Preferred area(s)? (e.g. Bandra, Powai, or 'no preference')"),
    ("bhk",       "🛏️  BHK needed? (1 / 2 / 3 / 4)"),
    ("furnished", "🪑 Furnished / Semi-Furnished / Unfurnished?"),
    ("amenities", "🏊 Must-have amenities? (pool, gym, parking …)"),
    ("commute",   "🚇 Workplace / school location?"),
    ("lifestyle", "✨ Lifestyle preferences? (sea view, quiet, luxury …)"),
]


def run_demo_survey() -> dict[str, str]:
    print("\n" + "="*60)
    print("  HomeMatch — DEMO MODE  (no API key needed)")
    print("  Keyword + filter search across 22,000+ Mumbai listings")
    print("="*60 + "\n")
    answers: dict[str, str] = {}
    for key, question in DEMO_SURVEY:
        print(question)
        ans = input("   → ").strip()
        answers[key] = ans or "No preference"
        print()
    return answers


# ── Entry point ───────────────────────────────────────────────────────────────

def run_demo(answers: dict[str, str] | None = None) -> str:
    if not CLEAN_CSV.exists():
        print("[demo] Cleaned CSV not found — running data pipeline first …")
        sys.path.insert(0, str(Path(__file__).parent))
        from data_pipeline import run
        run(enrich=False)

    df = pd.read_csv(CLEAN_CSV)

    if answers is None:
        answers = run_demo_survey()

    print("[demo] Searching …")
    results = keyword_search(df, answers, top_k=3)

    if results.empty:
        return "No properties matched your criteria. Try relaxing your filters."

    output = render_recommendations(results, answers)
    return output


if __name__ == "__main__":
    print(run_demo())
