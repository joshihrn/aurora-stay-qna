
from langchain_openai import ChatOpenAI
import os

import re
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------------------
# Retrieval system: hybrid search (FAISS dense + BM25 keyword) -> optional LLM re-ranking
# ---------------------------------------------------------------------------------------
# Stage 1 - candidate generation (always on, no LLM needed)
#   * Dense search (FAISS) captures meaning ("loud room" ~ "quiet hours").
#   * BM25 keyword search captures exact identifiers that the small embedding model blurs
#     together: property codes (ASH-CHI vs ASH-ATL), city names, "Advance Purchase", "$250".
#   * Rankings are merged with Reciprocal Rank Fusion: score = sum(1 / (RRF_K + rank)).
# Stage 2 - when an LLM is passed (inside the RAG pipeline):
#   * The question is split into 1-3 sub-queries, so every part of a multi-part question
#     ("What will the dog cost, AND can I cancel?") gets its own candidates.
#   * The LLM re-ranks the candidate pool and keeps only the chunks needed to answer the
#     question (at most k). This raises Contextual Precision (fewer irrelevant chunks) and
#     Contextual Recall (the right property row is chosen even if it ranked low).

RRF_K = 60            # standard RRF constant; dampens the influence of lower ranks
POOL_PER_LIST = 8     # candidates taken from each dense / keyword ranking for the re-ranker

_bm25_cache = {}


def _tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9$]+", text.lower())


def _bm25_index(vectorstore):
    """Build (once per vector store) a BM25 index over the same chunks stored in FAISS."""
    key = id(vectorstore)
    if key not in _bm25_cache:
        ids = list(vectorstore.index_to_docstore_id.values())
        chunks = [vectorstore.docstore.search(i) for i in ids]
        _bm25_cache[key] = (BM25Okapi([_tokenize(c.page_content) for c in chunks]), chunks)
    return _bm25_cache[key]


def _rankings(query: str, vectorstore, n: int) -> list:
    """Dense and BM25 rankings (top-n each) for one query."""
    bm25, chunks = _bm25_index(vectorstore)
    dense_hits = vectorstore.similarity_search(query, k=n)
    scores = bm25.get_scores(_tokenize(query))
    keyword_hits = [chunks[i] for i in sorted(range(len(chunks)), key=lambda i: -scores[i])[:n]]
    return [dense_hits, keyword_hits]


def _rrf(rankings: list) -> list:
    """Reciprocal Rank Fusion of several rankings -> documents sorted by fused score."""
    fused, by_text = {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            fused[doc.page_content] = fused.get(doc.page_content, 0.0) + 1.0 / (RRF_K + rank + 1)
            by_text[doc.page_content] = doc
    return [by_text[t] for t in sorted(fused, key=fused.get, reverse=True)]


def decompose_query(query: str, model) -> list:
    """Ask the LLM for 1-3 short search queries, one per distinct piece of information needed."""
    prompt = f"""Rewrite the hotel guest question below as 1 to 3 short search queries for a hotel policy
knowledge base, one query per distinct piece of information needed to answer it.
Keep property names, cities and rate plan names exactly as written. Do not add topics the question does not ask about.
Return only the queries, one per line, with no numbering.

Question: {query}"""
    lines = model.invoke(prompt).content.splitlines()
    return [l.strip(" -*0123456789.").strip() for l in lines if l.strip(" -*0123456789.").strip()][:3]


def rerank(query: str, candidates: list, k: int, model) -> list:
    """Let the LLM choose (at most k) candidate chunks that are needed to answer the question."""
    numbered = "\n\n".join(f"[{i}] {c.page_content}" for i, c in enumerate(candidates))
    prompt = f"""You select evidence for a hotel staff assistant.

Question: {query}

Candidate passages:
{numbered}

Select the passages needed to answer EVERY part of the question completely, including passages
that state conditions, exceptions or limits for the answer. For a property-specific question,
select the row of that exact property (match the property code or the city). Do not select
passages about other properties or unrelated topics. Select at most {k} passages, most important first.
Return only the passage numbers separated by commas (for example: 3, 0, 7)."""
    picked = []
    for n in re.findall(r"\d+", model.invoke(prompt).content):
        i = int(n)
        if i < len(candidates) and i not in picked:
            picked.append(i)
    return [candidates[i] for i in picked[:k]] or candidates[:k]


def hybrid_search(query: str, k: int, vectorstore, model=None) -> list:
    """Top-k chunks: RRF hybrid search; with an LLM, decomposition + LLM re-ranking on top."""
    if model is None:
        return _rrf(_rankings(query, vectorstore, 20))[:k]

    queries = [query] + decompose_query(query, model)
    rankings = [r for q in queries for r in _rankings(q, vectorstore, POOL_PER_LIST)]
    candidates = _rrf(rankings)            # union of all candidates, best fused rank first
    return rerank(query, candidates, k, model)


# Retrieve the top-k relevant chunks from the vector store
# (model is optional: when given, query decomposition and LLM re-ranking are applied)
def retrieve(query: str, k: int = 2, vectorstore=None, model=None) -> list[str]:
    results = hybrid_search(query, k=k, vectorstore=vectorstore, model=model)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY the Retrieved Policy Information above. Do not use outside knowledge, assumptions, or typical hotel practices.
    2. Start with a direct answer to the exact question (for example: Yes/No, the time, the fee), then give the supporting details.
    3. Quote property names, times, fees, caps and units exactly as written (for example: per night, per stay, per person).
    4. Include every condition, exception, limit or approval requirement in the retrieved information that changes the answer (for example: subject to availability, unless the confirmation says otherwise, manager approval).
    5. If the question has several parts or mentions several properties, answer each part separately.
    6. Leave out retrieved information that does not help answer this question.
    7. Never invent fees, refunds, waivers or exceptions, and never promise an outcome the policy does not guarantee.
    8. If the retrieved information does not answer the question (or part of it), say: "The available policy documents do not contain enough information to answer this question." for that part. If retrieved passages conflict, state the conflict.
    9. Keep the answer concise, clear and professional: 2 to 6 short sentences or bullet points.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    ).with_retry(stop_after_attempt=4)   # retry transient API-gateway errors

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore, model=model)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
