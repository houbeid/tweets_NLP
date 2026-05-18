# ============================================================
# vectorization.py — Les 3 méthodes de vectorisation
# ============================================================

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


def get_vectorizers():
    """
    Retourne les 3 vectoriseurs :
      - binary : 1 si le mot existe, 0 sinon
      - count  : nombre d'occurrences du mot
      - tfidf  : poids selon l'importance du mot dans le document
    Tous utilisent des bigrams (1,2) pour capturer des expressions
    comme "not good" ou "very happy".
    """
    return {
        "binary": CountVectorizer(
            binary=True,
            ngram_range=(1, 2),
            max_features=50000
        ),
        "count": CountVectorizer(
            binary=False,
            ngram_range=(1, 2),
            max_features=50000
        ),
        "tfidf": TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=50000
        ),
    }