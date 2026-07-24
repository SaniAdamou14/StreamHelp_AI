from pathlib import Path
import os
import sys
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "vector_store"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_DISTANCE = 1.25
TOP_K = 4

SYSTEM_PROMPT = """You are StreamHelp AI, an educational Netflix FAQ assistant.
Use only the supplied FAQ context. Do not rely on outside knowledge.
If the context does not contain enough information, say exactly:
"I could not find enough information in the FAQ knowledge base. Please consult the official Netflix Help Center."
Do not invent prices, regional availability, policies, or account details.
Never request passwords, complete payment details, or other sensitive information.
Answer clearly in English in no more than 130 words.
Do not add a source list because the application displays retrieved sources separately.

FAQ context:
{context}
"""
PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "User question: {question}"),
])


def load_components():
    load_dotenv(BASE_DIR / ".env")
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError("GROQ_API_KEY was not found in .env")
    if not INDEX_DIR.exists():
        raise FileNotFoundError("FAISS index not found. Run: python prepare_data.py")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    store = FAISS.load_local(
        str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )
    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        max_tokens=220,
        timeout=45,
        max_retries=2,
    )
    chain = PROMPT | llm | StrOutputParser()
    return store, chain


def unique_sources(results):
    seen, sources = set(), []
    for document, _score in results:
        url = document.metadata.get("source_url", "")
        if url and url not in seen:
            seen.add(url)
            sources.append((document.metadata.get("source_title", "Netflix Help Center"), url))
    return sources


def answer_question(question, store, chain):

    normalized_question = question.lower()

    prohibited_actions = [
        "log in",
        "login to my account",
        "access my account",
        "change my payment card",
        "change my payment method for me",
        "change my password for me",
    ]

    if any(action in normalized_question for action in prohibited_actions):
        return (
            "I cannot access your Netflix account or change account or "
            "payment information. Please use the official Netflix account "
            "settings or contact Netflix support.",
            [],
        )

    results = store.similarity_search_with_score(question, k=TOP_K)
    if not results or results[0][1] > MAX_DISTANCE:
        return (
            "I could not find enough information in the FAQ knowledge base. "
            "Please consult the official Netflix Help Center.", []
        )
    context = "\n\n".join(doc.page_content for doc, _ in results)
    # answer = chain.invoke({"context": context, "question": question}).strip()
    # return answer, unique_sources(results[:2])
    answer = chain.invoke(
            {"context": context, "question": question}
        ).strip()

    insufficient_message = (
            "I could not find enough information in the FAQ knowledge base."
        )

    if answer.startswith(insufficient_message):
        return answer, []

    return answer, unique_sources(results[:2])


def main():
    try:
        store, chain = load_components()
    except Exception as error:
        print(f"STARTUP ERROR: {type(error).__name__}: {error}")
        sys.exit(1)
    print("=" * 66)
    print("StreamHelp AI - Netflix FAQ Assistant")
    print("Ask a Netflix support question, or type 'exit' to close.")
    print("=" * 66)
    while True:
        try:
            question = input("\nYou: ").strip()
            if not question:
                print("Please enter a question.")
                continue
            if question.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break
            answer, sources = answer_question(question, store, chain)
            print(f"\nStreamHelp AI: {answer}")
            if sources:
                print("\nSources:")
                for title, url in sources:
                    print(f"- {title}: {url}")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as error:
            print(f"\nREQUEST ERROR: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
