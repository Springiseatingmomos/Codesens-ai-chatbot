import os
from typing import Any, Iterable

import chromadb
from chromadb.api.models.Collection import Collection
from langsmith import traceable

from query_router import get_response
from tracing_setup import configure_langsmith_tracing


CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "documents")
configure_langsmith_tracing()


def _get_client() -> chromadb.PersistentClient:
    """Create a persistent Chroma client so vectors survive app restarts."""
    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_or_create_collection(name: str = COLLECTION_NAME) -> Collection:
    """Return an existing Chroma collection or create it if missing."""
    client = _get_client()
    return client.get_or_create_collection(name=name)


@traceable(name="chroma_add_documents")
def add_documents(
    documents: Iterable[str],
    ids: Iterable[str],
    metadatas: Iterable[dict[str, Any]] | None = None,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Add documents to Chroma for later retrieval."""
    collection = get_or_create_collection(collection_name)
    if metadatas is None:
        metadatas = [{"source": "unknown"} for _ in documents]

    collection.add(
        documents=list(documents),
        ids=list(ids),
        metadatas=list(metadatas),
    )


@traceable(name="chroma_retrieve")
def retrieve_from_db(
    query: str,
    collection_name: str = COLLECTION_NAME,
    n_results: int = 3,
) -> dict[str, Any]:
    """Retrieve relevant documents from Chroma based on user query."""
    collection = get_or_create_collection(collection_name)
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
    )
    return results


@traceable(name="chroma_answer_with_rag")
def answer_with_rag(
    user_query: str,
    collection_name: str = COLLECTION_NAME,
    n_results: int = 3,
) -> dict[str, Any]:
    """
    Retrieval pipeline:
    1) fetch top relevant document(s) from Chroma
    2) answer using the highest-ranked document as context
    """
    results = retrieve_from_db(
        query=user_query,
        collection_name=collection_name,
        n_results=n_results,
    )

    docs = results.get("documents", [[]])
    top_document = ""
    if docs and docs[0]:
        top_document = docs[0][0]

    if not top_document:
        return {
            "answer": "No relevant document found in the vector database.",
            "top_document": "",
            "raw_results": results,
        }

    rag_prompt = (
        "Use ONLY the context below to answer the question. "
        "If the answer is not in the context, say you do not have enough information.\n\n"
        f"Context:\n{top_document}\n\n"
        f"Question:\n{user_query}"
    )
    answer = get_response(rag_prompt)

    return {
        "answer": answer,
        "top_document": top_document,
        "raw_results": results,
    }


if __name__ == "__main__":
    # Minimal example to bootstrap a collection and test retrieval.
    sample_docs = [
        "LangChain is a framework for building applications with LLMs.",
        "Chroma is a vector database used for semantic retrieval.",
        "RAG combines retrieval with generation for grounded responses.",
    ]
    sample_ids = ["doc-1", "doc-2", "doc-3"]

    add_documents(sample_docs, sample_ids)
    output = answer_with_rag("What is Chroma used for?")

    print("Top document:")
    print(output["top_document"])
    print("\nAnswer:")
    print(output["answer"])
