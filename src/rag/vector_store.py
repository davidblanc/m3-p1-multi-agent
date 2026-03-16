import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import EMBEDDING_MODEL, RETRIEVER_K

VALID_DOMAINS = {"hr", "tech", "finance"}


def load_vectorstore(domain: str, base_dir: str = ".") -> FAISS:
    """Load a persisted FAISS index for the given domain."""
    if domain not in VALID_DOMAINS:
        raise ValueError(f"Unknown domain: '{domain}'. Must be one of {VALID_DOMAINS}.")

    index_path = os.path.join(base_dir, "data", f"{domain}_index")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_retriever(domain: str, base_dir: str = "."):
    """Return a retriever for the given domain configured with k=RETRIEVER_K."""
    vectorstore = load_vectorstore(domain, base_dir)
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})
