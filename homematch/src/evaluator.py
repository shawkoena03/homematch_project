"""
HomeMatch — Evaluation Suite
Measures retrieval quality and LLM recommendation accuracy without human labels.

Metrics computed:
  1. Hit-rate@K   — does the retrieved set contain at least one property
                    matching the tenant's stated constraints?
  2. Filter precision — what fraction of retrieved chunks pass the hard filters?
  3. Price coverage   — are retrieved properties within ±20% of budget?
  4. Diversity score  — how many distinct neighbourhoods appear in Top-3?
  5. Latency          — wall-clock time per query (retrieval only)

Test cases are synthetic but grounded in the real dataset stats:
  median rent ₹65k, common BHKs 1–3, top neighbourhoods.

Usage:
  python src/evaluator.py                   # run all evals (needs API key + indexed DB)
  python src/evaluator.py --demo            # run evals in demo mode (no API key)
  python src/evaluator.py --n 20            # run N test cases
"""

from __future__ import annotations
import sys
import time
import json
import argparse
import statistics
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field

sys.path.insert(0, str(Path(__file__).parent))

CLEAN_CSV  = Path(__file__).parent.parent / "data" / "cleaned_properties.csv"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"


# ── Synthetic test cases ──────────────────────────────────────────────────────

TEST_CASES = [
    {
        "name":    "Young couple, Bandra, 2BHK",
        "answers": {
            "budget": "80000",
            "location": "Bandra West",
            "bhk": "2",
            "furnished": "Semi-Furnished",
            "amenities": "parking, gym",
            "commute": "BKC",
            "lifestyle": "modern, close to restaurants",
        },
        "expect_bhk":       2,
        "expect_max_price": 80000 * 1.2,
        "expect_location":  "bandra",
    },
    {
        "name":    "Family of 5, Powai, 3BHK budget",
        "answers": {
            "budget": "1.2 Lac",
            "location": "Powai",
            "bhk": "3",
            "furnished": "Unfurnished",
            "amenities": "pool, park, security",
            "commute": "Andheri",
            "lifestyle": "family-friendly, peaceful",
        },
        "expect_bhk":       3,
        "expect_max_price": 120000 * 1.2,
        "expect_location":  "powai",
    },
    {
        "name":    "Solo professional, Andheri, 1BHK tight budget",
        "answers": {
            "budget": "35000",
            "location": "Andheri East",
            "bhk": "1",
            "furnished": "Furnished",
            "amenities": "wifi, security",
            "commute": "SEEPZ",
            "lifestyle": "near metro",
        },
        "expect_bhk":       1,
        "expect_max_price": 35000 * 1.2,
        "expect_location":  "andheri",
    },
    {
        "name":    "Expat, luxury, Worli / Lower Parel",
        "answers": {
            "budget": "3 Lac",
            "location": "Worli, Lower Parel",
            "bhk": "3",
            "furnished": "Furnished",
            "amenities": "pool, concierge, sea view, gym",
            "commute": "Lower Parel",
            "lifestyle": "luxury, sea view, premium",
        },
        "expect_bhk":       3,
        "expect_max_price": 300000 * 1.2,
        "expect_location":  "worli",
    },
    {
        "name":    "Student, Goregaon, 1BHK very tight budget",
        "answers": {
            "budget": "20000",
            "location": "Goregaon East",
            "bhk": "1",
            "furnished": "Semi-Furnished",
            "amenities": "no preference",
            "commute": "Film City",
            "lifestyle": "quiet",
        },
        "expect_bhk":       1,
        "expect_max_price": 20000 * 1.2,
        "expect_location":  "goregaon",
    },
]

# Add more auto-generated cases from real data
def _generate_cases_from_data(df: pd.DataFrame, n: int = 15) -> list[dict]:
    """Sample real properties and construct ground-truth test cases."""
    cases = []
    sample = df.sample(min(n, len(df)), random_state=42)
    for _, row in sample.iterrows():
        hood = str(row.get("neighbourhood", ""))
        cases.append({
            "name": f"Auto: {row.get('BHK')}BHK in {hood}",
            "answers": {
                "budget":    str(int(row["price_rupees"] * 1.1)),
                "location":  hood,
                "bhk":       str(int(row["BHK"])),
                "furnished": str(row.get("Furnished", "No preference")),
                "amenities": str(row.get("Amenities", "no preference")),
                "commute":   "Mumbai",
                "lifestyle": "no preference",
            },
            "expect_bhk":       int(row["BHK"]),
            "expect_max_price": float(row["price_rupees"]) * 1.2,
            "expect_location":  hood.lower(),
        })
    return cases


# ── Metric helpers ─────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    name:            str
    hit:             bool          # ≥1 retrieved result passes hard constraints
    filter_precision: float        # fraction of results within budget+BHK
    price_coverage:  float         # fraction within ±20% of budget
    diversity:       int           # distinct neighbourhoods in Top-3
    latency_ms:      float
    results_count:   int
    errors:          list[str] = field(default_factory=list)


def _check_hit(results, tc: dict) -> tuple[bool, float, float, int]:
    """
    Returns (hit, filter_precision, price_coverage, diversity).
    Works with both demo SearchResult objects and raw DataFrame rows.
    """
    if not results:
        return False, 0.0, 0.0, 0

    max_price = tc.get("expect_max_price", float("inf"))
    exp_bhk   = tc.get("expect_bhk")
    exp_loc   = tc.get("expect_location", "").lower()

    passing = 0
    in_price = 0
    hoods: set[str] = set()

    for r in results:
        # Support both dict-like (demo DataFrame rows) and object (SearchResult)
        if hasattr(r, "metadata"):
            meta = r.metadata
        elif isinstance(r, dict):
            meta = r
        else:
            meta = r.to_dict()

        price = float(meta.get("price_rupees", 0) or 0)
        bhk   = int(meta.get("bhk", 0) or meta.get("BHK", 0))
        hood  = str(meta.get("neighbourhood", meta.get("location", ""))).lower()

        bhk_ok   = (exp_bhk is None) or (bhk == exp_bhk)
        price_ok = price <= max_price
        if bhk_ok and price_ok:
            passing += 1
        if price_ok:
            in_price += 1

        hoods.add(hood)

    n = len(results)
    hit = passing > 0
    fp  = passing / n
    pc  = in_price / n
    div = len(hoods)
    return hit, fp, pc, div


# ── Demo evaluator (no API) ────────────────────────────────────────────────────

def evaluate_demo(test_cases: list[dict]) -> list[EvalResult]:
    from demo_mode import keyword_search

    df = pd.read_csv(CLEAN_CSV)
    eval_results = []

    for tc in test_cases:
        t0 = time.perf_counter()
        rows = keyword_search(df, tc["answers"], top_k=3)
        latency = (time.perf_counter() - t0) * 1000

        # Convert DataFrame rows to list of dicts
        results = [row.to_dict() for _, row in rows.iterrows()]
        hit, fp, pc, div = _check_hit(results, tc)

        eval_results.append(EvalResult(
            name=tc["name"],
            hit=hit,
            filter_precision=fp,
            price_coverage=pc,
            diversity=div,
            latency_ms=latency,
            results_count=len(results),
        ))

    return eval_results


# ── Full RAG evaluator (needs API + indexed DB) ────────────────────────────────

def evaluate_rag(test_cases: list[dict]) -> list[EvalResult]:
    import os
    from query_layer import parse_survey_to_query, similarity_search
    from huggingface_hub import InferenceClient

    client = InferenceClient(token=os.environ["HF_TOKEN"])
    eval_results = []

    for tc in test_cases:
        errors: list[str] = []
        t0 = time.perf_counter()
        try:
            parsed  = parse_survey_to_query(tc["answers"], client)
            sq      = parsed.get("search_query", " ".join(tc["answers"].values()))
            filters = parsed.get("filters", {})
            hits    = similarity_search(sq, filters, top_k=3)
        except Exception as e:
            hits   = []
            errors = [str(e)]

        latency = (time.perf_counter() - t0) * 1000
        hit, fp, pc, div = _check_hit(hits, tc)

        eval_results.append(EvalResult(
            name=tc["name"],
            hit=hit,
            filter_precision=fp,
            price_coverage=pc,
            diversity=div,
            latency_ms=latency,
            results_count=len(hits),
            errors=errors,
        ))

    return eval_results


# ── Report printer ─────────────────────────────────────────────────────────────

def print_report(results: list[EvalResult], mode: str = "demo") -> None:
    print("\n" + "="*70)
    print(f"  HomeMatch Evaluation Report — {mode.upper()} mode")
    print(f"  {len(results)} test cases")
    print("="*70)

    col_w = 38
    print(f"\n{'Test Case':<{col_w}} {'Hit':>4} {'F-Prec':>7} {'P-Cov':>6} {'Div':>4} {'ms':>7} {'Err':>4}")
    print("-"*70)

    for r in results:
        err_marker = "⚠️" if r.errors else ""
        name_short = r.name[:col_w-1] if len(r.name) > col_w else r.name
        print(
            f"{name_short:<{col_w}} "
            f"{'✅' if r.hit else '❌':>4} "
            f"{r.filter_precision:>6.0%} "
            f"{r.price_coverage:>6.0%} "
            f"{r.diversity:>4} "
            f"{r.latency_ms:>7.0f} "
            f"{err_marker:>4}"
        )

    print("-"*70)
    hit_rate = sum(r.hit for r in results) / len(results)
    avg_fp   = statistics.mean(r.filter_precision for r in results)
    avg_pc   = statistics.mean(r.price_coverage for r in results)
    avg_div  = statistics.mean(r.diversity for r in results)
    avg_lat  = statistics.mean(r.latency_ms for r in results)

    print(f"\n  Hit-rate@3        : {hit_rate:.0%}  (≥1 result meets BHK + budget)")
    print(f"  Filter precision  : {avg_fp:.0%}  (results passing hard constraints)")
    print(f"  Price coverage    : {avg_pc:.0%}  (results within budget)")
    print(f"  Avg diversity     : {avg_div:.1f}  distinct neighbourhoods per query")
    print(f"  Avg latency       : {avg_lat:.0f} ms per query")

    errors_found = [r for r in results if r.errors]
    if errors_found:
        print(f"\n  ⚠️  {len(errors_found)} error(s):")
        for r in errors_found:
            print(f"     {r.name}: {r.errors[0]}")

    print("\n" + "="*70 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="HomeMatch Evaluation Suite")
    ap.add_argument("--demo", action="store_true", help="Run in demo mode (no API key)")
    ap.add_argument("--n", type=int, default=0, help="Add N auto-generated test cases from real data")
    ap.add_argument("--json", dest="json_out", metavar="PATH", help="Write results to JSON file")
    args = ap.parse_args()

    if not CLEAN_CSV.exists():
        print("[eval] Cleaned CSV not found — run: python main.py --clean-only")
        sys.exit(1)

    cases = list(TEST_CASES)
    if args.n > 0:
        df = pd.read_csv(CLEAN_CSV)
        cases += _generate_cases_from_data(df, n=args.n)

    print(f"[eval] Running {len(cases)} test cases in {'DEMO' if args.demo else 'RAG'} mode …")

    if args.demo:
        results = evaluate_demo(cases)
    else:
        import os
        from dotenv import load_dotenv
        load_dotenv()
        if not os.environ.get("HF_TOKEN"):
            print("[eval] No HF_TOKEN — switching to demo mode.")
            results = evaluate_demo(cases)
        else:
            results = evaluate_rag(cases)

    print_report(results, mode="demo" if args.demo else "rag")

    if args.json_out:
        import dataclasses
        data = [dataclasses.asdict(r) for r in results]
        with open(args.json_out, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[eval] Results written → {args.json_out}")


if __name__ == "__main__":
    main()
