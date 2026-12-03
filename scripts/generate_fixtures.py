import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DATASET_PATH = Path("data/eval/golden_dataset.json")
OUTPUT_PATH = Path("data/eval/cached_embeddings.json")


def generate_embedding_cache():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {DATASET_PATH}")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment!")

    embeddings_client = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Collect unique texts to embed
    corpus_texts = [doc["text"] for doc in data["corpus"]]
    query_texts = [q["text"] for q in data["queries"]]
    all_texts = list(dict.fromkeys(corpus_texts + query_texts))

    print(f"Generating embeddings for {len(all_texts)} unique strings ({len(corpus_texts)} docs, {len(query_texts)} queries)...")

    cache = {}
    if OUTPUT_PATH.exists():
        try:
            with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
                cache = json.load(f)
            print(f"Found existing cache with {len(cache)} entries.")
        except Exception:
            cache = {}

    batch_size = 5
    to_embed = [t for t in all_texts if t not in cache]
    print(f"Entries to embed: {len(to_embed)}")

    for i in range(0, len(to_embed), batch_size):
        batch = to_embed[i : i + batch_size]
        print(f"Embedding batch {i // batch_size + 1}/{(len(to_embed) + batch_size - 1) // batch_size} (size: {len(batch)})...")
        vectors = embeddings_client.embed_documents(batch)
        for text, vec in zip(batch, vectors):
            cache[text] = vec
        time.sleep(1.5)  # Stay safely within free tier rate limit

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    print(f"Successfully saved {len(cache)} pre-computed embeddings to {OUTPUT_PATH}")


if __name__ == "__main__":
    generate_embedding_cache()
