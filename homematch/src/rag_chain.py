"""
Step 4 — RAG Chain
  - Build LangChain RetrievalQA (chain_type='stuff')
  - Custom RAG prompt template: context + tenant query → personalised recommendations
  - Mistral 7B LLM reasons over retrieved docs and returns ranked recommendations
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION = "mumbai_properties"

# ── RAG prompt template ───────────────────────────────────────────────────────

RAG_TEMPLATE = """You are HomeMatch, an expert Mumbai rental advisor.

Below are {num_properties} properties retrieved for a tenant. Each property is separated by '---'.

RETRIEVED PROPERTIES:
{context}

TENANT REQUIREMENTS:
{tenant_requirements}

Your task:
1. Rank the properties from BEST to WORST fit for this tenant.
2. For each property write a personalised recommendation of 3-5 sentences that:
   - Names the property and location clearly.
   - Highlights WHY it suits THIS SPECIFIC tenant (reference their requirements).
   - Mentions 1-2 standout amenities or features.
   - States the monthly rent.
   - Ends with an honest note if there is any trade-off.
3. After all recommendations add a short section "💡 HomeMatch Tips" with 2-3 practical tips for renting in Mumbai.

Formatting:
- Use numbered headings: 🏠 #1 Best Match, 🏠 #2, 🏠 #3 …
- Be warm, specific, and avoid generic filler phrases.
- Facts (price, area, BHK) must match the retrieved data exactly.
"""

# ── build retriever from ChromaDB ─────────────────────────────────────────────

def get_chroma_retriever(filters: dict, top_k: int = 3):
    """Return a LangChain VectorStoreRetriever backed by ChromaDB."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
    )

    vectorstore = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    # Build search kwargs
    search_kwargs: dict = {"k": top_k}

    # Build filter dict for Chroma
    from query_layer import build_chroma_where
    where = build_chroma_where(filters)
    if where:
        search_kwargs["filter"] = where

    return vectorstore.as_retriever(search_kwargs=search_kwargs)


# ── RAG chain ─────────────────────────────────────────────────────────────────

def build_rag_chain(filters: dict, top_k: int = 3):
    """
    Returns a callable that accepts a question string and returns an answer string.
    Uses LangChain RetrievalQA with chain_type='stuff'.
    """
    from langchain_huggingface import HuggingFaceEndpoint
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate

    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        temperature=0.5,
        max_new_tokens=1200,
        huggingfacehub_api_token=os.environ["HF_TOKEN"],
    )

    retriever = get_chroma_retriever(filters=filters, top_k=top_k)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are HomeMatch, an expert Mumbai rental advisor.\n\n"
            "RETRIEVED PROPERTY INFORMATION:\n{context}\n\n"
            "TENANT QUERY & REQUIREMENTS:\n{question}\n\n"
            "Provide numbered, personalised rental recommendations. "
            "For each property: name it, explain why it suits this tenant, "
            "list standout amenities, state the rent, and note any trade-offs. "
            "End with 2-3 practical Mumbai renting tips."
        ),
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return chain


# ── direct (non-LangChain) RAG call using pre-retrieved docs ─────────────────

def generate_recommendations(
    tenant_answers: dict,
    search_results: list,   # list[SearchResult] from query_layer
    parsed_query:   dict,
) -> str:
    """
    Given pre-retrieved chunks, call Mistral 7B via HuggingFace Inference API
    with the RAG prompt.
    This mirrors the pipeline diagram exactly:
      context + query → LLM → personalised recommendations
    """
    from huggingface_hub import InferenceClient
    client = InferenceClient(token=os.environ["HF_TOKEN"])

    # Deduplicate by property_id so we don't repeat the same flat
    seen_pids: set[str] = set()
    unique_docs: list[str] = []
    for hit in search_results:
        pid = hit.metadata.get("property_id", hit.chunk_id)
        if pid not in seen_pids:
            seen_pids.add(pid)
            unique_docs.append(hit.document)

    context = "\n---\n".join(unique_docs)

    tenant_req = "\n".join(
        f"• {k.replace('_', ' ').title()}: {v}"
        for k, v in tenant_answers.items()
    )
    tenant_req += f"\n• Search intent: {parsed_query.get('search_query', '')}"

    filled_prompt = RAG_TEMPLATE.format(
        num_properties=len(unique_docs),
        context=context,
        tenant_requirements=tenant_req,
    )

    # Use Mistral instruct format
    prompt = f"<s>[INST] {filled_prompt} [/INST]"

    response = client.text_generation(
        prompt,
        model="mistralai/Mistral-7B-Instruct-v0.3",
        max_new_tokens=1200,
        temperature=0.6,
        do_sample=True,
    )

    return response.strip()
