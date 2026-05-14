import math
import re
from collections import Counter
from dataclasses import dataclass


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 3


@dataclass(frozen=True)
class RetrievedChunk:
    index: int
    score: float
    text: str


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    line_chunks = [line.strip() for line in text.splitlines() if line.strip()]
    if line_chunks:
        return line_chunks

    cleaned_text = re.sub(r"\s+", " ", text).strip()
    if not cleaned_text:
        return []

    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(cleaned_text):
        end = min(len(cleaned_text), start + chunk_size)
        chunk = cleaned_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned_text):
            break
        start += step

    return chunks


def tokenize(text: str) -> list[str]:
    normalized = text.lower()
    tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", normalized)

    cjk_chars = [token for token in tokens if re.fullmatch(r"[\u4e00-\u9fff]", token)]
    cjk_bigrams = [left + right for left, right in zip(cjk_chars, cjk_chars[1:])]

    return tokens + cjk_bigrams


def vectorize(text: str) -> Counter[str]:
    return Counter(tokenize(text))


def cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0

    shared_tokens = set(left) & set(right)
    dot_product = sum(left[token] * right[token] for token in shared_tokens)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))

    if not left_norm or not right_norm:
        return 0.0

    return dot_product / (left_norm * right_norm)


def retrieve_relevant_chunks(
    transcript: str,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[RetrievedChunk]:
    chunks = chunk_text(transcript, chunk_size=chunk_size, overlap=overlap)
    question_vector = vectorize(question)

    scored_chunks = [
        RetrievedChunk(
            index=index,
            score=cosine_similarity(question_vector, vectorize(chunk)),
            text=chunk,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]

    scored_chunks.sort(key=lambda chunk: chunk.score, reverse=True)
    relevant_chunks = [chunk for chunk in scored_chunks if chunk.score > 0]

    if relevant_chunks:
        return relevant_chunks[:top_k]

    return scored_chunks[:top_k]


def format_retrieved_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[Chunk {chunk.index}, score={chunk.score:.3f}]\n{chunk.text}"
        for chunk in chunks
    )
