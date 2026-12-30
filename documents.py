"""Loads every .txt file in data/ into ChromaDB. Safe to run again after editing a file."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

BASE_DIR = Path(__file__).resolve().parent
DATA_DIRECTORY = BASE_DIR / "data"
PERSIST_DIRECTORY = BASE_DIR / "chroma_db"

vectorstore = Chroma(
    persist_directory=str(PERSIST_DIRECTORY),
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
)

def load_documents():
    """One document per section. Sections are separated by a blank line; the first line is the title."""
    documents = []
    for file in sorted(DATA_DIRECTORY.glob("*.txt")):
        text = file.read_text(encoding="utf-8").replace("\r\n", "\n")
        for section in filter(None, (part.strip() for part in text.split("\n\n"))):
            title = section.split("\n", 1)[0].rstrip(":")
            documents.append(Document(
                page_content=section,
                metadata={"source": file.name, "title": title},
            ))
    return documents

def is_empty():
    return not vectorstore.get(limit=1)["ids"]

def create_vector_database():
    documents = load_documents()
    if not documents:
        raise FileNotFoundError(f"No .txt files with text found in {DATA_DIRECTORY}")
    old_ids = vectorstore.get()["ids"]
    new_ids = [f"section-{number}" for number in range(len(documents))]
    vectorstore.add_documents(documents, ids=new_ids)      # same id = replaced, not duplicated
    stale = [item for item in old_ids if item not in new_ids]
    if stale:
        vectorstore.delete(ids=stale)
    print(f"Policy documents loaded: {len(documents)} sections")

if __name__ == "__main__":
    create_vector_database()
