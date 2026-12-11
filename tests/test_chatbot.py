from pathlib import Path

import pytest

from chatbot import FAQChatbot
from chatbot.preprocess import clean_text, preprocess

FAQ_PATH = Path(__file__).parent.parent / "data" / "faqs.json"


@pytest.fixture(scope="module")
def bot():
    return FAQChatbot(FAQ_PATH)


def test_clean_text():
    assert clean_text("  What's   the RETURN policy?! ") == "what is the return policy"


def test_preprocess_removes_stopwords():
    assert "the" not in preprocess("What is the return policy").split()


@pytest.mark.parametrize("query,expected", [
    ("how can I track my order", "track"),
    ("I want to send back an item", "return"),
    ("which payment methods do you accept", "payment"),
    ("how do I reset my password", "password"),
    ("do you ship to other countries", "international"),
])
def test_matches_correct_faq(bot, query, expected):
    response = bot.get_response(query)
    assert not response.is_fallback
    assert expected in response.matched_question.lower()


def test_small_talk(bot):
    assert bot.get_response("hello").confidence == 1.0


def test_irrelevant_question_falls_back(bot):
    assert bot.get_response("who won the cricket world cup").is_fallback


def test_empty_input(bot):
    assert bot.get_response("   ").is_fallback
