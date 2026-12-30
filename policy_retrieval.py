"""Policy knowledge base: chunk, embed (cached), search."""
import hashlib
import json
import math
import re
from pathlib import Path

EMBED_MODEL = "gemini-embedding-2"
ROOT = Path(__file__).parent
POLICY_DIR = ROOT / "policies"
CACHE_FILE = ROOT / "policy_cache.json"

_client = None
_index = []


def chunk_text(text: str, max_words: int = 300) -> list[str]:
    """Pack whole paragraphs into chunks, so a rule is never cut in half."""
    chunks, current = [], []
    for para in re.split(r"\n\s*\n", text.strip()):
        if current and len(" ".join(current + [para]).split()) > max_words:
            chunks.append("\n\n".join(current))
            current = []
        current.append(para)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def embed(text: str) -> list[float]:
    # one text per call: gemini-embedding-2 merges a list into ONE vector
    response = _client.models.embed_content(model=EMBED_MODEL, contents=text)
    return response.embeddings[0].values


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


def load_index(client) -> None:
    global _client, _index
    _client = client
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    _index, new = [], 0
    for path in sorted(POLICY_DIR.glob("*.txt")):
        for n, chunk in enumerate(chunk_text(path.read_text(encoding="utf-8")), 1):
            document = f"title: {path.stem} | text: {chunk}"
            key = hashlib.sha256(f"{EMBED_MODEL}\n{document}".encode()).hexdigest()
            if key not in cache:
                cache[key] = embed(document)
                CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
                new += 1
            _index.append({"id": f"{path.name}#{n}", "text": chunk, "vector": cache[key]})
    if not _index:
        raise RuntimeError(f"No policy documents found in {POLICY_DIR}")
    print(f"Policy index: {len(_index)} chunks, {new} newly embedded")


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    if not _index:
        return {"error": "policy index not loaded"}
    vector = embed(f"task: search result | query: {query}")
    ranked = sorted(_index, key=lambda c: cosine(vector, c["vector"]), reverse=True)
    top_k = max(1, min(int(top_k), 5))
    return {"chunks": [{"id": c["id"], "text": c["text"],
                        "score": round(cosine(vector, c["vector"]), 3)}
                       for c in ranked[:top_k]]}
