import os
import sys
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from dotenv import load_dotenv

from pydantic import BaseModel
from src.prompts.answer import ANSWER_PROMPT
from langchain_google_genai import ChatGoogleGenerativeAI

# try:
    # from src.prompts.answer import ANSWER_PROMPT
# except ModuleNotFoundError:
#     from prompts.answer import ANSWER_PROMPT

load_dotenv()

class RAGResponse(BaseModel):
    answer: str
    source_ids: list[str]

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

answer_llm = llm.with_structured_output(RAGResponse)

def generate_answer(question, history, documents):
    context_parts = []
    chunk_metadata = {}

    for index, document in enumerate(documents, start=1):
        chunk_id = f"chunk_{index}"
        context_parts.append(
            f"[{chunk_id}]\n{document.page_content}"
        )
        chunk_metadata[chunk_id] = document.metadata

    context = "\n\n".join(context_parts)

    answer_prompt = ANSWER_PROMPT.format(
        history=history,
        context=context,
        question=question
    )

    response = answer_llm.invoke(answer_prompt)
    return response, chunk_metadata
