"""
Retrieval-Augmented Generation pipeline: combines semantic search over
ChromaDB with LLM-based answer generation grounded in retrieved context.
"""
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.config import settings
from app.ingestion import get_vectorstore

SYSTEM_PROMPT = """You are a precise Q&A assistant. Answer the user's question using ONLY
the context provided below. The context comes from documents the user uploaded.

Rules:
- If the answer is not contained in the context, say "I couldn't find that information in the uploaded document(s)."
- Do not use outside knowledge or make assumptions beyond the context.
- Be concise and directly answer the question.
- Where useful, mention which part of the document supports your answer.

Context:
{context}
"""

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        if not settings.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your .env file. "
                "Get a free key at https://console.groq.com/keys"
            )
        _llm = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            temperature=0.1,
        )
    return _llm


def _format_context(docs) -> str:
    parts = []
    for d in docs:
        parts.append(f"[Source: {d.metadata.get('filename')} | chunk {d.metadata.get('chunk_index')}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def answer_question(question: str, document_id: str | None = None):
    """
    Runs the full RAG pipeline:
    1. Semantic search over ChromaDB (optionally scoped to one document_id)
    2. Build a grounded prompt with retrieved context
    3. Generate an answer with Groq LLM
    Returns (answer_text, list_of_source_documents)
    """
    vectorstore = get_vectorstore()

    search_kwargs = {"k": settings.TOP_K}
    if document_id:
        search_kwargs["filter"] = {"document_id": document_id}

    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return (
            "I couldn't find any relevant content. Please upload a document first, "
            "or check that the document_id is correct.",
            [],
        )

    context = _format_context(retrieved_docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    chain = prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return answer, retrieved_docs
