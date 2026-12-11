"""Core FAQ matching engine: TF-IDF vectors + cosine similarity."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import preprocess

SMALL_TALK = {
    "greeting": (
        r"^(hi|hello|hey|good (morning|afternoon|evening)|namaste)\b",
        ["Hello! 👋 I'm ShopEase's virtual assistant. Ask me about orders, shipping, returns or payments.",
         "Hi there! How can I help you today?"],
    ),
    "thanks": (
        r"\b(thanks|thank you|thx)\b",
        ["You're welcome! Is there anything else I can help with?",
         "Happy to help! Let me know if you have more questions."],
    ),
    "bye": (
        r"^(bye|goodbye|see you|exit|quit)\b",
        ["Goodbye! Have a great day! 👋", "Thanks for chatting. See you soon!"],
    ),
}

FALLBACK_MESSAGE = (
    "I'm sorry, I couldn't find a confident answer to that. "
    "Try rephrasing your question, or contact support@shopease.example."
)


@dataclass
class FAQ:
    question: str
    answer: str
    category: str = "General"
    keywords: str = ""


@dataclass
class BotResponse:
    answer: str
    matched_question: str | None = None
    category: str | None = None
    confidence: float = 0.0
    is_fallback: bool = False
    suggestions: list[str] = field(default_factory=list)


class FAQChatbot:
    """Matches a user question to the most similar FAQ entry."""

    def __init__(self, faq_path: str | Path, threshold: float = 0.20, top_k: int = 3):
        self.threshold = threshold
        self.top_k = top_k
        self.faqs = self._load_faqs(faq_path)
        if not self.faqs:
            raise ValueError("The FAQ file is empty.")
        self._fit()

    @staticmethod
    def _load_faqs(path: str | Path) -> list[FAQ]:
        with open(path, encoding="utf-8") as f:
            return [FAQ(**item) for item in json.load(f)]

    def _fit(self) -> None:
        corpus = [preprocess(f"{f.question} {f.keywords}") for f in self.faqs]
        # Unigrams + bigrams capture short phrases such as "track order" or "gift card".
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(corpus)

    @property
    def categories(self) -> list[str]:
        return sorted({f.category for f in self.faqs})

    def faqs_by_category(self) -> dict[str, list[FAQ]]:
        grouped: dict[str, list[FAQ]] = {}
        for faq in self.faqs:
            grouped.setdefault(faq.category, []).append(faq)
        return grouped

    @staticmethod
    def _small_talk(text: str) -> str | None:
        lowered = text.lower().strip()
        for pattern, replies in SMALL_TALK.values():
            if re.search(pattern, lowered):
                return random.choice(replies)
        return None

    def get_response(self, user_input: str) -> BotResponse:
        user_input = (user_input or "").strip()
        if not user_input:
            return BotResponse("Please type a question.", is_fallback=True)

        reply = self._small_talk(user_input)
        # Only treat as small talk when the message is short (avoid "hi, how do I return?").
        if reply and len(user_input.split()) <= 4:
            return BotResponse(reply, confidence=1.0)

        processed = preprocess(user_input)
        if not processed:
            return BotResponse(FALLBACK_MESSAGE, is_fallback=True)

        scores = cosine_similarity(self.vectorizer.transform([processed]), self.matrix).ravel()
        ranked = scores.argsort()[::-1]
        best = int(ranked[0])
        best_score = float(scores[best])

        if best_score < self.threshold:
            suggestions = [self.faqs[i].question for i in ranked[: self.top_k] if scores[i] > 0.05]
            return BotResponse(FALLBACK_MESSAGE, confidence=best_score, is_fallback=True,
                               suggestions=suggestions)

        faq = self.faqs[best]
        others = [self.faqs[i].question for i in ranked[1 : self.top_k + 1] if scores[i] > 0.1]
        return BotResponse(faq.answer, faq.question, faq.category, best_score, False, others)
