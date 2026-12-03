import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

if __name__ == "__main__":
    text = "What is data analytics"
    vector = embeddings.embed_query(text)

    print("Vector dimensions: ", len(vector))
    print("First 10 values: ", vector[:10])
