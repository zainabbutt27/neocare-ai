# rag.py - simple retrieval over the knowledge/ notes (TF-IDF)
from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOW_DIR = Path(__file__).parent / "knowledge"
_chunks, _vec, _mat = [], None, None


def _load():
    global _vec, _mat
    if _vec is not None:
        return
    for f in sorted(KNOW_DIR.glob("*.txt")):
        lines = f.read_text(encoding="utf-8").strip().splitlines()
        if lines and lines[0].startswith("SOURCE:"):
            source, body = lines[0][7:].strip(), "\n".join(lines[1:])
        else:
            source, body = f.stem, "\n".join(lines)
        for para in re.split(r"\n\s*\n", body):
            para = para.strip()
            if len(para) > 40:
                _chunks.append({"source": source, "text": para})
    if _chunks:
        _vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        _mat = _vec.fit_transform([c["text"] for c in _chunks])


def search_guidance(query, k=3, min_score=0.10):
    """Returns up to k passages: [{"source", "text", "score"}]. Empty list if nothing relevant."""
    _load()
    if _vec is None:
        return []
    sims = cosine_similarity(_vec.transform([query]), _mat).ravel()
    best = sims.argsort()[::-1][:k]
    return [dict(_chunks[i], score=float(sims[i])) for i in best if sims[i] >= min_score]