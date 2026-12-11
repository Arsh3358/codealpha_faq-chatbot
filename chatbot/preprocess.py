"""Text preprocessing utilities (cleaning, tokenizing, stop-word removal, lemmatizing)."""
import re
from functools import lru_cache

import nltk
from nltk.stem import WordNetLemmatizer

# Words we keep even though they appear in NLTK's stop-word list, because they change meaning.
_KEEP = {"no", "not", "nor"}
_FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "do", "does", "did",
    "i", "me", "my", "we", "our", "you", "your", "it", "its", "to", "of", "in", "on", "for",
    "and", "or", "if", "can", "could", "would", "will", "what", "how", "when", "where",
    "which", "who", "this", "that", "there", "with", "at", "by", "from", "about", "have", "has",
}


def _ensure_nltk_resources() -> None:
    """Download required NLTK data on first run (silently)."""
    for package, path in (("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")):
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:  # offline -> fall back gracefully
                pass


@lru_cache(maxsize=1)
def _get_tools():
    _ensure_nltk_resources()
    try:
        from nltk.corpus import stopwords

        stop_words = set(stopwords.words("english")) - _KEEP
    except Exception:
        stop_words = set(_FALLBACK_STOPWORDS)
    lemmatizer = WordNetLemmatizer()
    try:
        lemmatizer.lemmatize("tests")  # triggers LookupError if wordnet missing
    except LookupError:
        lemmatizer = None
    return stop_words, lemmatizer


def clean_text(text: str) -> str:
    """Lowercase, expand a few contractions and strip punctuation/extra whitespace."""
    text = text.lower().strip()
    text = re.sub(r"what's|whats", "what is", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return clean_text(text).split()


def preprocess(text: str) -> str:
    """Full pipeline: clean -> tokenize -> remove stop words -> lemmatize -> join."""
    stop_words, lemmatizer = _get_tools()
    tokens = [t for t in tokenize(text) if t not in stop_words]
    if lemmatizer:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)
