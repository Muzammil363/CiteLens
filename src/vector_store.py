from langchain_chroma import Chroma

from ingestion import load_and_split_documents
from embeddings import embeddings

chroma_path = "data/chroma"

documents = load_and_split_documents()

vector_store = Chroma(
    collection_name = "ask_my_docs",
    embedding_function = embeddings,
    persist_directory = chroma_path 
)

vector_store.add_documents(documents)

print(f"Stored {len(documents)} chunks in Chroma")