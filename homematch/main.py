"""
HomeMatch — Main Orchestrator
Runs the full pipeline end-to-end:
  1. Data cleaning  (data_pipeline.py)
  2. Indexing       (indexer.py)
  3. Tenant survey  (query_layer.py)
  4. Query parsing  (query_layer.py)
  5. Similarity search (query_layer.py)
  6. RAG generation (rag_chain.py)
  7. Print personalised recommendations

Usage:
  python main.py                     # run full pipeline (survey + recommend)
  python main.py --clean-only        # only clean data
  python main.py --index-only        # clean + index
  python main.py --reset-index       # rebuild ChromaDB from scratch
  python main.py --enrich            # LLM-enrich short descriptions before indexing
"""

import sys
import os
import argparse
from pathlib import Path

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
load_dotenv()


def check_api_key():
    key = os.environ.get("HF_TOKEN", "")
    if not key or key.startswith("hf_your"):
        print("\n❌  HF_TOKEN not set.")
        print("    Copy .env.example → .env and paste your HuggingFace token.\n")
        print("    Get a free token at: https://huggingface.co/settings/tokens\n")
        sys.exit(1)


def step_clean(enrich: bool = False, enrich_max: int = 200):
    from data_pipeline import run, CLEAN_CSV
    if CLEAN_CSV.exists():
        print(f"[main] Cleaned CSV already exists at {CLEAN_CSV}. Skipping clean.")
        print("       (use --force-clean to redo)")
    else:
        run(enrich=enrich, enrich_max=enrich_max)


def step_index(reset: bool = False):
    from indexer import build_index, CHROMA_DIR, COLLECTION
    import chromadb

    # Skip if already indexed and not resetting
    if not reset:
        try:
            chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
            col = chroma.get_collection(COLLECTION)
            count = col.count()
            if count > 0:
                print(f"[main] ChromaDB already has {count:,} chunks. Skipping indexing.")
                print("       (use --reset-index to rebuild)")
                return
        except Exception:
            pass

    build_index(reset=reset)


def step_recommend():
    from query_layer import run_survey, parse_survey_to_query, similarity_search
    from rag_chain import generate_recommendations
    from huggingface_hub import InferenceClient

    client = InferenceClient(token=os.environ["HF_TOKEN"])

    # 1. Tenant survey
    answers = run_survey()

    # 2. Parse answers → structured query
    print("[main] Parsing your answers …")
    parsed = parse_survey_to_query(answers, client)
    search_query = parsed.get("search_query", "")
    filters      = parsed.get("filters", {})

    print(f"\n[main] Search query  : {search_query}")
    print(f"[main] Active filters: {filters}\n")

    # 3. Similarity search
    print("[main] Searching for matching properties …")
    hits = similarity_search(search_query, filters, top_k=3)

    if not hits:
        print("\n⚠️  No properties matched your filters. Try broadening your search.\n")
        return

    print(f"[main] Found {len(hits)} matching chunk(s). Generating recommendations …\n")

    # 4. RAG generation
    recommendations = generate_recommendations(
        tenant_answers=answers,
        search_results=hits,
        parsed_query=parsed,
    )

    # 5. Output
    print("\n" + "=" * 60)
    print("  🏙️  HomeMatch — Your Personalised Mumbai Rentals")
    print("=" * 60)
    print(recommendations)
    print("=" * 60 + "\n")


def step_demo():
    from demo_mode import run_demo
    output = run_demo()
    print("\n" + "="*60)
    print("  🏙️  HomeMatch — Demo Recommendations")
    print("="*60)
    print(output)


def step_eval(demo: bool = True, n_auto: int = 0):
    from evaluator import (
        TEST_CASES, evaluate_demo, evaluate_rag,
        print_report, _generate_cases_from_data,
        CLEAN_CSV,
    )
    import pandas as pd

    cases = list(TEST_CASES)
    if n_auto > 0:
        df = pd.read_csv(CLEAN_CSV)
        cases += _generate_cases_from_data(df, n=n_auto)

    print(f"[eval] Running {len(cases)} test cases …")
    if demo:
        results = evaluate_demo(cases)
        print_report(results, mode="demo")
    else:
        results = evaluate_rag(cases)
        print_report(results, mode="rag")


def main():
    parser = argparse.ArgumentParser(description="HomeMatch RAG Pipeline")
    parser.add_argument("--clean-only",   action="store_true", help="Clean data and exit")
    parser.add_argument("--index-only",   action="store_true", help="Clean + index and exit")
    parser.add_argument("--reset-index",  action="store_true", help="Delete and rebuild ChromaDB")
    parser.add_argument("--force-clean",  action="store_true", help="Re-run cleaning even if CSV exists")
    parser.add_argument("--enrich",       action="store_true", help="LLM-enrich short descriptions")
    parser.add_argument("--enrich-max",   type=int, default=200, help="Max rows to enrich (default 200)")
    parser.add_argument("--demo",         action="store_true", help="Run keyword search demo (no API key needed)")
    parser.add_argument("--eval",         action="store_true", help="Run evaluation suite")
    parser.add_argument("--eval-n",       type=int, default=0,  help="Extra auto-generated eval cases")
    args = parser.parse_args()

    # Demo mode — no API key needed
    if args.demo:
        step_clean(enrich=False)
        step_demo()
        return

    # Eval mode
    if args.eval:
        step_clean(enrich=False)
        demo_eval = not (os.environ.get("HF_TOKEN", "").startswith("hf_") and
                         not os.environ.get("HF_TOKEN", "").startswith("hf_your"))
        step_eval(demo=demo_eval, n_auto=args.eval_n)
        return

    check_api_key()

    # Always clean first
    if args.force_clean:
        from data_pipeline import CLEAN_CSV
        if CLEAN_CSV.exists():
            CLEAN_CSV.unlink()

    step_clean(enrich=args.enrich, enrich_max=args.enrich_max)

    if args.clean_only:
        print("[main] --clean-only flag set. Done.")
        return

    step_index(reset=args.reset_index)

    if args.index_only:
        print("[main] --index-only flag set. Done.")
        return

    step_recommend()


if __name__ == "__main__":
    main()
