QUERY_REWRITE_PROMPT = """
Rewrite the current question into a standalone search query.

Use the conversation history to resolve references such as:
"it", "that", "those", "which one", etc.

Do not answer the question.
Only create the search query.

Conversation history:
{history}

Current question:
{question}
"""