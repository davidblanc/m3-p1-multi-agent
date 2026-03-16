import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

DOMAINS = ["hr", "tech", "finance"]


def build_index(docs_dir: str, index_dir: str) -> None:
    """Load .txt files from docs_dir, split, embed, and save FAISS index to index_dir."""
    documents = []
    for filename in sorted(os.listdir(docs_dir)):
        if filename.endswith(".txt"):
            filepath = os.path.join(docs_dir, filename)
            loader = TextLoader(filepath, encoding="utf-8")
            documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    print(f"  {docs_dir}: {len(chunks)} chunks")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_dir)
    print(f"  Index saved to {index_dir}")


def build_all(base_dir: str = ".") -> None:
    """Build FAISS indexes for all domains."""
    for domain in DOMAINS:
        docs_dir = os.path.join(base_dir, "data", f"{domain}_docs")
        index_dir = os.path.join(base_dir, "data", f"{domain}_index")
        print(f"\nBuilding index for domain: {domain}")
        build_index(docs_dir, index_dir)


if __name__ == "__main__":
    build_all()
