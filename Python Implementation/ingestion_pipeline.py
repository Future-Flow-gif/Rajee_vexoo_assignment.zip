import re
from typing import List, Dict
from difflib import SequenceMatcher

# -------------------------------
# Utility: Simple similarity
# -------------------------------
def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


# -------------------------------
# Sliding Window Chunking
# -------------------------------
def sliding_window(text: str, window_size: int = 500, overlap: int = 100) -> List[str]:
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i + window_size]
        chunks.append(chunk)
        i += window_size - overlap
    return chunks


# -------------------------------
# Placeholder Summarization
# -------------------------------
def summarize(chunk: str) -> str:
    return chunk[:100]  # simple truncation


# -------------------------------
# Rule-based Categorization
# -------------------------------
def categorize(text: str) -> str:
    if "ai" in text.lower():
        return "Artificial Intelligence"
    elif "data" in text.lower():
        return "Data Science"
    elif "model" in text.lower():
        return "Machine Learning"
    return "General"


# -------------------------------
# Distilled Knowledge (keywords)
# -------------------------------
def extract_keywords(text: str) -> List[str]:
    words = re.findall(r'\w+', text.lower())
    return list(set(words[:10]))


# -------------------------------
# Knowledge Pyramid Builder
# -------------------------------
def build_pyramid(chunks: List[str]) -> List[Dict]:
    pyramid = []

    for chunk in chunks:
        summary = summarize(chunk)
        category = categorize(chunk)
        keywords = extract_keywords(chunk)

        pyramid.append({
            "raw": chunk,
            "summary": summary,
            "category": category,
            "keywords": keywords
        })

    return pyramid


# -------------------------------
# Query Retrieval
# -------------------------------
def query_pyramid(pyramid: List[Dict], query: str) -> Dict:
    best_match = None
    best_score = 0

    for entry in pyramid:
        scores = [
            similarity(query, entry["raw"]),
            similarity(query, entry["summary"]),
            similarity(query, entry["category"]),
            similarity(query, " ".join(entry["keywords"]))
        ]

        score = max(scores)

        if score > best_score:
            best_score = score
            best_match = entry

    return best_match


# -------------------------------
# Example Run
# -------------------------------
if __name__ == "__main__":
    text = open("sample.txt").read()

    chunks = sliding_window(text)
    pyramid = build_pyramid(chunks)

    query = input("Enter query: ")
    result = query_pyramid(pyramid, query)

    print("\nBest Match:")
    print(result)
