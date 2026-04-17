"""
HomeMatch — Dataset Statistics & Explorer
Prints rich stats about the cleaned dataset and lets you explore
properties by neighbourhood, BHK, and budget.

Usage:
  python scripts/explore_data.py              # full stats report
  python scripts/explore_data.py --hood Worli # list properties in Worli
  python scripts/explore_data.py --bhk 2 --max-price 80000
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np

CLEAN_CSV = Path(__file__).parent.parent / "data" / "cleaned_properties.csv"


def fmt_price(p: float) -> str:
    if p >= 1_00_00_000:
        return f"₹{p/1_00_00_000:.1f} Cr"
    if p >= 1_00_000:
        return f"₹{p/1_00_000:.1f} Lac"
    return f"₹{int(p):,}"


def print_stats(df: pd.DataFrame) -> None:
    print("\n" + "="*65)
    print("  HomeMatch — Dataset Statistics")
    print("="*65)

    print(f"\n  Total listings    : {len(df):,}")
    print(f"  Unique properties : {df['Title'].nunique():,}")
    print(f"  Neighbourhoods    : {df['neighbourhood'].nunique():,}")

    # Price
    print("\n  ── Rent Distribution ──────────────────────────────────")
    p = df["price_rupees"]
    print(f"  Min    : {fmt_price(p.min())}")
    print(f"  25th % : {fmt_price(p.quantile(0.25))}")
    print(f"  Median : {fmt_price(p.median())}")
    print(f"  75th % : {fmt_price(p.quantile(0.75))}")
    print(f"  Max    : {fmt_price(p.max())}")
    print(f"  Mean   : {fmt_price(p.mean())}")

    # BHK
    print("\n  ── BHK Distribution ───────────────────────────────────")
    for bhk, cnt in df["BHK"].value_counts().sort_index().items():
        bar = "█" * int(cnt / len(df) * 40)
        print(f"  {bhk} BHK  {bar:<40}  {cnt:>5,} ({cnt/len(df):.0%})")

    # Furnished
    print("\n  ── Furnished Status ───────────────────────────────────")
    for furn, cnt in df["Furnished"].value_counts().items():
        print(f"  {furn:<20} {cnt:>6,}  ({cnt/len(df):.0%})")

    # Top neighbourhoods
    print("\n  ── Top 20 Neighbourhoods by Listing Count ─────────────")
    top_hoods = df["neighbourhood"].value_counts().head(20)
    max_cnt = top_hoods.max()
    for hood, cnt in top_hoods.items():
        bar = "█" * int(cnt / max_cnt * 30)
        median_rent = df[df["neighbourhood"] == hood]["price_rupees"].median()
        print(f"  {hood:<32} {bar:<30}  {cnt:>4,}  {fmt_price(median_rent):>12}/mo median")

    # Amenity frequency
    print("\n  ── Top Amenities ──────────────────────────────────────")
    from collections import Counter
    all_amenities: Counter = Counter()
    for am_str in df["Amenities"].dropna():
        for a in str(am_str).split(","):
            a = a.strip()
            if a:
                all_amenities[a] += 1
    for am, cnt in all_amenities.most_common(15):
        bar = "█" * int(cnt / all_amenities.most_common(1)[0][1] * 30)
        print(f"  {am:<28} {bar:<30}  {cnt:>5,}")

    # Year of construction
    valid_years = df["Year of Construction"].dropna()
    if not valid_years.empty:
        print("\n  ── Year of Construction ───────────────────────────────")
        print(f"  Oldest  : {int(valid_years.min())}")
        print(f"  Newest  : {int(valid_years.max())}")
        print(f"  Median  : {int(valid_years.median())}")

    print("\n" + "="*65 + "\n")


def explore_neighbourhood(df: pd.DataFrame, hood: str, limit: int = 10) -> None:
    mask = df["neighbourhood"].str.lower().str.contains(hood.lower(), na=False)
    subset = df[mask].sort_values("price_rupees").head(limit)
    print(f"\n  Properties in '{hood}' ({len(df[mask])} total, showing {len(subset)}):\n")
    for _, row in subset.iterrows():
        print(f"  [{row['BHK']}BHK | {row['Furnished'][:4]} | {fmt_price(row['price_rupees'])}/mo]")
        print(f"  {row['Title']}")
        print(f"  Amenities: {row.get('Amenities','—')[:60]}")
        print()


def filter_properties(
    df: pd.DataFrame,
    bhk: int | None = None,
    max_price: float | None = None,
    furnished: str | None = None,
    limit: int = 10,
) -> None:
    mask = pd.Series([True] * len(df), index=df.index)
    if bhk:
        mask &= df["BHK"] == bhk
    if max_price:
        mask &= df["price_rupees"] <= max_price
    if furnished:
        mask &= df["Furnished"].str.lower().str.contains(furnished.lower(), na=False)

    subset = df[mask].sort_values("price_rupees").head(limit)
    print(f"\n  Filter results ({len(df[mask]):,} total, showing {len(subset)}):\n")
    for _, row in subset.iterrows():
        hood = row.get("neighbourhood", "Mumbai")
        print(
            f"  {row['BHK']}BHK | {row['Furnished'][:10]} | "
            f"{fmt_price(row['price_rupees'])}/mo | {hood}"
        )
        print(f"  {row['Title'][:65]}")
        print()


def main():
    if not CLEAN_CSV.exists():
        print("[explore] Cleaned CSV not found. Run: python main.py --clean-only")
        sys.exit(1)

    df = pd.read_csv(CLEAN_CSV)

    ap = argparse.ArgumentParser(description="HomeMatch Data Explorer")
    ap.add_argument("--hood",      type=str,   help="Filter by neighbourhood substring")
    ap.add_argument("--bhk",       type=int,   help="Filter by BHK")
    ap.add_argument("--max-price", type=float, help="Max price in rupees")
    ap.add_argument("--furnished", type=str,   help="Furnished / Semi-Furnished / Unfurnished")
    ap.add_argument("--limit",     type=int,   default=10, help="Max rows to show")
    args = ap.parse_args()

    if not any([args.hood, args.bhk, args.max_price, args.furnished]):
        print_stats(df)
    elif args.hood:
        explore_neighbourhood(df, args.hood, limit=args.limit)
    else:
        filter_properties(
            df,
            bhk=args.bhk,
            max_price=args.max_price,
            furnished=args.furnished,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
