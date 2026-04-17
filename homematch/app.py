"""
HomeMatch — Streamlit Web Interface
Run with:  streamlit run app.py
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HomeMatch Mumbai",
    page_icon="🏙️",
    layout="centered",
)

st.markdown("""
<style>
  .stApp { background-color: #0f172a; }
  h1 { color: #38bdf8; }
  h2, h3 { color: #e2e8f0; }
  .stTextInput > div > div > input { background: #1e293b; color: #e2e8f0; }
  .stSelectbox > div > div { background: #1e293b; color: #e2e8f0; }
  .recommendation-box {
      background: #1e293b;
      border-left: 4px solid #38bdf8;
      border-radius: 8px;
      padding: 1.2rem 1.5rem;
      margin: 1rem 0;
      color: #e2e8f0;
  }
</style>
""", unsafe_allow_html=True)

st.title("🏙️ HomeMatch — Mumbai Rental Finder")
st.markdown("*Answer 7 questions and let AI find your ideal Mumbai rental.*")

# ── API key check ─────────────────────────────────────────────────────────────
hf_token = os.environ.get("HF_TOKEN", "")
if not hf_token or hf_token.startswith("hf_your"):
    hf_token = st.text_input(
        "🔑 Enter your HuggingFace API token to get started",
        type="password",
        placeholder="hf_...",
    )
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    else:
        st.info("Please enter your HuggingFace token above. Get one free at https://huggingface.co/settings/tokens")
        st.stop()

# ── pipeline setup (cached) ──────────────────────────────────────────────────

@st.cache_resource(show_spinner="🔧 Setting up data pipeline (first run only) …")
def setup_pipeline():
    from data_pipeline import run, CLEAN_CSV
    from indexer import build_index, CHROMA_DIR, COLLECTION
    import chromadb

    # Clean
    if not CLEAN_CSV.exists():
        run(enrich=False)

    # Index
    try:
        chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
        col    = chroma.get_collection(COLLECTION)
        if col.count() == 0:
            raise ValueError("empty")
    except Exception:
        build_index()

    return True

setup_pipeline()

# ── Survey form ───────────────────────────────────────────────────────────────

st.markdown("---")
st.subheader("📋 Tell us about your ideal home")

with st.form("survey_form"):
    budget = st.text_input(
        "💰 Monthly rent budget",
        placeholder="e.g. ₹50,000 or 1.2 Lac",
    )
    location = st.text_input(
        "📍 Preferred area(s) in Mumbai",
        placeholder="e.g. Bandra, Andheri West, Powai — or 'no preference'",
    )
    bhk = st.selectbox(
        "🛏️ Number of bedrooms (BHK)",
        options=["No preference", "1 BHK", "2 BHK", "3 BHK", "4+ BHK"],
    )
    furnished = st.selectbox(
        "🪑 Furnished status",
        options=["No preference", "Furnished", "Semi-Furnished", "Unfurnished"],
    )
    amenities = st.text_input(
        "🏊 Must-have amenities",
        placeholder="e.g. pool, gym, parking, security",
    )
    commute = st.text_input(
        "🚇 Where is your workplace / school?",
        placeholder="e.g. BKC, Lower Parel, Andheri",
    )
    lifestyle = st.text_input(
        "✨ Lifestyle preferences",
        placeholder="e.g. sea view, pet-friendly, near metro, luxury, quiet",
    )

    submitted = st.form_submit_button("🔍 Find My HomeMatch", use_container_width=True)

# ── On submit ─────────────────────────────────────────────────────────────────

if submitted:
    answers = {
        "budget":    budget    or "No preference",
        "location":  location  or "No preference",
        "bhk":       bhk,
        "furnished": furnished,
        "amenities": amenities or "No preference",
        "commute":   commute   or "No preference",
        "lifestyle": lifestyle or "No preference",
    }

    with st.spinner("🔍 Searching 23,000+ Mumbai listings …"):
        from huggingface_hub import InferenceClient
        from query_layer import parse_survey_to_query, similarity_search
        from rag_chain import generate_recommendations

        client = InferenceClient(token=os.environ["HF_TOKEN"])

        try:
            parsed = parse_survey_to_query(answers, client)
            search_query = parsed.get("search_query", "")
            filters      = parsed.get("filters", {})

            hits = similarity_search(search_query, filters, top_k=3)

            if not hits:
                st.warning("⚠️ No exact matches found. Try broadening your filters.")
                st.stop()

            recommendations = generate_recommendations(
                tenant_answers=answers,
                search_results=hits,
                parsed_query=parsed,
            )

        except Exception as e:
            st.error(f"❌ Error: {e}")
            st.stop()

    st.markdown("---")
    st.subheader("🏠 Your Personalised Recommendations")
    st.markdown(
        f'<div class="recommendation-box">{recommendations.replace(chr(10), "<br>")}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("🔍 Debug — parsed query & filters"):
        st.json(parsed)
        st.write("**Matched chunks:**")
        for h in hits:
            st.write(f"- `{h.chunk_id}` | dist={h.distance:.4f} | {h.metadata.get('title','')[:60]}")

st.markdown("---")
st.caption("Powered by LangChain · HuggingFace Mistral 7B · ChromaDB · MagicBricks data · Built with ❤️ for Mumbai renters")
