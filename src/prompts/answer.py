ANSWER_PROMPT = """
Answer the user's question using only the provided document context.

Use the conversation history to understand the question.

For every piece of information in your answer, identify the
chunk IDs that support the answer.

If the answer is not present in the documents, say:
"I don't have enough information in the provided documents."

Conversation history:
{history}

Document context:
{context}

Current question:
{question}
"""