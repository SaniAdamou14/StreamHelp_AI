from pathlib import Path
import sys
import pandas as pd
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "faq_data.csv"
INDEX_DIR = BASE_DIR / "vector_store"
REQUIRED_COLUMNS = [
    "faq_id", "category", "question", "answer", "source_title",
    "source_url", "date_accessed", "language"
]
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_and_validate_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.dropna(subset=["question", "answer", "source_url"]).copy()
    for column in ["category", "question", "answer", "source_title", "source_url", "language"]:
        df[column] = df[column].astype(str).str.strip()
    df = df.drop_duplicates(subset=["question"], keep="first")
    if df.empty:
        raise ValueError("No valid FAQ records remain after cleaning.")
    if not df["source_url"].str.startswith("https://").all():
        raise ValueError("Every source_url must use HTTPS.")
    return df


def create_documents(df: pd.DataFrame) -> list[Document]:
    documents = []
    for _, row in df.iterrows():
        content = (
            f"Category: {row['category']}\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}"
        )
        metadata = {
            "faq_id": int(row["faq_id"]),
            "category": row["category"],
            "question": row["question"],
            "source_title": row["source_title"],
            "source_url": row["source_url"],
            "date_accessed": str(row["date_accessed"]),
        }
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


def main() -> None:
    try:
        df = load_and_validate_data()
        documents = create_documents(df)
        print(f"Validated {len(df)} FAQ records with {len(df.columns)} features.")
        print(f"Loading embedding model: {EMBEDDING_MODEL}")
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        vector_store = FAISS.from_documents(documents, embeddings)
        INDEX_DIR.mkdir(exist_ok=True)
        vector_store.save_local(str(INDEX_DIR))
        print(f"SUCCESS: FAISS index saved to {INDEX_DIR}")
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
