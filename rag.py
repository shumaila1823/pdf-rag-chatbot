
import re
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi


def extract_text(pdf_files):
    """Extract text from PDFs while preserving page information."""

    documents = []

    for pdf_file in pdf_files:
        try:
            reader = PdfReader(pdf_file)

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""

                if text.strip():
                    documents.append({
                        "document": pdf_file.name,
                        "page": page_number,
                        "text": text.strip()
                    })

        except Exception as error:
            print(f"Error reading {pdf_file.name}: {error}")

    return documents


def split_text(documents, chunk_size=1000, overlap=200):
    """Split pages into smaller chunks and preserve their sources."""

    chunks = []

    for document in documents:
        text = document["text"]
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "document": document["document"],
                    "page": document["page"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks


def tokenize(text):
    """Simple tokenizer for BM25 search."""

    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def create_vector_store(chunks):
    """Create TF-IDF and BM25 indexes."""

    if not chunks:
        raise ValueError("No text chunks available.")

    texts = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    try:
        vectors = vectorizer.fit_transform(texts)
    except ValueError as error:
        raise ValueError(
            "Could not create the search index. "
            "The extracted PDF text may contain no searchable words."
        ) from error

    tokenized_chunks = [tokenize(text) for text in texts]

    bm25 = BM25Okapi(tokenized_chunks)

    return vectorizer, vectors, chunks, bm25


def search_documents(
    question,
    vectorizer,
    vectors,
    chunks,
    bm25=None,
    top_k=5
):
    """Combine TF-IDF and BM25 rankings."""

    if not chunks or not question.strip():
        return []

    query_vector = vectorizer.transform([question])

    tfidf_scores = cosine_similarity(
        query_vector,
        vectors
    ).flatten()

    bm25_scores = (
        bm25.get_scores(tokenize(question))
        if bm25 is not None
        else [0.0] * len(chunks)
    )

    max_tfidf = max(tfidf_scores) if len(tfidf_scores) else 0
    max_bm25 = max(bm25_scores) if len(bm25_scores) else 0

    if max_tfidf == 0 and max_bm25 == 0:
        return []

    ranked_results = []

    for index, chunk in enumerate(chunks):

        tfidf_normalized = (
            tfidf_scores[index] / max_tfidf
            if max_tfidf > 0 else 0
        )

        bm25_normalized = (
            bm25_scores[index] / max_bm25
            if max_bm25 > 0 else 0
        )

        combined_score = (
            0.55 * tfidf_normalized +
            0.45 * bm25_normalized
        )

        if combined_score > 0:
            result = chunk.copy()
            result["similarity"] = float(combined_score)
            ranked_results.append(result)

    ranked_results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return ranked_results[:top_k]
