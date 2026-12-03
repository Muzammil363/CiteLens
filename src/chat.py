import os
import sys
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from src.rag import generate_answer
from src.retriever import retrieve_documents
from src.prompts.query_rewrite import QUERY_REWRITE_PROMPT

# try:
#     from src.rag import generate_answer
#     from src.retriever import retrieve_documents
#     from src.prompts.query_rewrite import QUERY_REWRITE_PROMPT
# except ModuleNotFoundError:
#     from rag import generate_answer
#     from retriever import retrieve_documents
#     from prompts.query_rewrite import QUERY_REWRITE_PROMPT

load_dotenv()

class QueryRewrite(BaseModel):
    search_query: str = Field(
        description="A standalone search query for retrieving relevant document chunks"
    )

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

query_rewriter = llm.with_structured_output(QueryRewrite)

def run_chat_loop():
    chat_history = []
    print("\nAskMyDocs Interactive Chat (Hybrid Search + Reranker enabled)")
    while True:
        question = input("\nAsk my docs (type 'exit' to quit): ")

        if question.lower() == "exit":
            break

        history = "\n".join(
            f"User: {user}\nAssistant: {assistant}"
            for user, assistant in chat_history
        )

        rewrite_prompt = QUERY_REWRITE_PROMPT.format(
            history=history,
            question=question
        )

        rewritten = query_rewriter.invoke(rewrite_prompt)
        search_query = rewritten.search_query

        documents = retrieve_documents(
            search_query,
            k=3
        )

        response, chunk_metadata = generate_answer(
            question=question,
            history=history,
            documents=documents
        )

        print("\nAnswer:")
        print(response.answer)
        print("\nSources used by LLM:")

        for source_id in response.source_ids:
            metadata = chunk_metadata.get(source_id)

            if metadata:
                print(
                    f"- Page {metadata.get('page_label', '?')}"
                )

        chat_history.append(
            (question, response.answer)
        )

if __name__ == "__main__":
    run_chat_loop()
