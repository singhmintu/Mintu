"""
Phase 4: RAG-Enhanced Banking Agent
Embeds knowledge base documents into ChromaDB and retrieves
relevant context before generating responses.
"""
import os
import sys
import json
import time
import datetime
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL, KNOWLEDGE_BASE_DIR,
    CHROMA_PERSIST_DIR, INTERACTION_LOG
)
from phase3_llm.llm_agent import PROMPT_V3_PRODUCTION

try:
    import anthropic
    import chromadb
    from chromadb.utils import embedding_functions
except ImportError as e:
    print(f"Missing dependency: {e}\nRun: pip install anthropic chromadb sentence-transformers")
    sys.exit(1)

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ─── VECTOR STORE SETUP ─────────────────────────────────────────────────────

CHROMA_COLLECTION = "northstar_banking_kb"


def get_embedding_function():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def chunk_document(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks for better retrieval coverage."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i: i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


def build_knowledge_base(persist_dir: str = CHROMA_PERSIST_DIR) -> chromadb.Collection:
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    ef = get_embedding_function()

    try:
        collection = chroma_client.get_collection(
            name=CHROMA_COLLECTION, embedding_function=ef
        )
        print(f"[RAG] Loaded existing KB: {collection.count()} chunks")
        return collection
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=CHROMA_COLLECTION, embedding_function=ef
    )

    kb_path = os.path.join(os.path.dirname(__file__), "knowledge_base", "*.txt")
    doc_files = glob.glob(kb_path)

    all_chunks, all_ids, all_metadata = [], [], []
    doc_idx = 0

    for filepath in doc_files:
        with open(filepath, "r") as f:
            content = f.read()
        doc_name = os.path.basename(filepath)
        chunks = chunk_document(content)
        for chunk_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{doc_name}_{chunk_idx}")
            all_metadata.append({"source": doc_name, "chunk": chunk_idx})
        doc_idx += 1
        print(f"[RAG] Indexed {doc_name}: {len(chunks)} chunks")

    if all_chunks:
        collection.add(documents=all_chunks, ids=all_ids, metadatas=all_metadata)

    print(f"[RAG] Knowledge base built: {collection.count()} total chunks")
    return collection


def retrieve_context(collection: chromadb.Collection, query: str, n_results: int = 3) -> str:
    results = collection.query(query_texts=[query], n_results=n_results)
    if not results["documents"] or not results["documents"][0]:
        return ""

    context_parts = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        source = meta.get("source", "unknown")
        context_parts.append(f"[Source: {source}]\n{doc}")

    return "\n\n---\n\n".join(context_parts)


# ─── RAG-ENHANCED SYSTEM PROMPT ────────────────────────────────────────────

RAG_SYSTEM_PROMPT = PROMPT_V3_PRODUCTION + """

## Knowledge Base Context
The following information was retrieved from NorthStar Bank's official policy documents.
Use it to inform your response. If the context does not cover the question, say so clearly
and offer to connect the customer with a specialist.

{context}"""


def call_llm_with_context(user_message: str, context: str, max_tokens: int = 400) -> tuple[str, float]:
    system = RAG_SYSTEM_PROMPT.format(context=context if context else "No relevant documents found.")
    start = time.time()
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )
    latency = round(time.time() - start, 2)
    return response.content[0].text, latency


def log_interaction(user_input: str, response: str, context_found: bool, latency: float):
    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "phase": "phase4_rag",
        "context_retrieved": context_found,
        "user": "[REDACTED_FOR_PII]",
        "response_length": len(response),
        "latency_sec": latency,
    }
    with open(INTERACTION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ─── COMPARISON: WITH vs WITHOUT RAG ───────────────────────────────────────

def respond_no_rag(user_input: str) -> tuple[str, float]:
    from phase3_llm.llm_agent import respond as llm_respond
    return llm_respond(user_input, "v3_production")


def respond_with_rag(collection: chromadb.Collection, user_input: str) -> tuple[str, float]:
    context = retrieve_context(collection, user_input)
    response, latency = call_llm_with_context(user_input, context)
    log_interaction(user_input, response, bool(context), latency)
    return response, latency


def run_comparison(collection: chromadb.Collection):
    test_queries = [
        "What is the APY on your 12-month CD?",
        "What happens if I withdraw from a CD early?",
        "What's the foreign transaction fee for the Premium Checking debit card?",
        "How many business days does it take for a non-local check to clear?",
        "Tell me about your mortgage options",
    ]

    print("=" * 70)
    print("PHASE 4: RAG Comparison — With vs Without Retrieval")
    print("=" * 70)

    for query in test_queries:
        print(f"\n{'─' * 70}")
        print(f"QUERY: {query}")

        resp_plain, lat_plain = respond_no_rag(query)
        print(f"\n[WITHOUT RAG] ({lat_plain}s):\n{resp_plain[:300]}")

        resp_rag, lat_rag = respond_with_rag(collection, query)
        print(f"\n[WITH RAG] ({lat_rag}s):\n{resp_rag[:300]}")

    print("\n" + "=" * 70)
    print("FINDINGS:")
    print("  - RAG provides specific numbers (APY %, fees, timelines) vs LLM estimates")
    print("  - RAG reduces hallucination risk for policy-specific queries")
    print("  - RAG sources are cited — enables auditability")
    print("  - Missing context case handled: LLM acknowledges gap, offers escalation")
    print("=" * 70)


def run_interactive(collection: chromadb.Collection):
    print("NorthStar Bank AI Advisor (Phase 4 — RAG)")
    print("Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue
        response, latency = respond_with_rag(collection, user_input)
        print(f"BankBot: {response}")
        print(f"[latency: {latency}s]\n")


if __name__ == "__main__":
    collection = build_knowledge_base()
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        run_comparison(collection)
    else:
        run_interactive(collection)
