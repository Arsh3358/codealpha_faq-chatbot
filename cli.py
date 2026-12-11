"""Simple command-line chat: python cli.py"""
from pathlib import Path

from chatbot import FAQChatbot

bot = FAQChatbot(Path(__file__).parent / "data" / "faqs.json")
print("ShopEase FAQ Bot (type 'exit' to quit)\n")
while True:
    text = input("You: ")
    response = bot.get_response(text)
    print(f"Bot: {response.answer}")
    if response.matched_question:
        print(f"     [matched: {response.matched_question} | confidence {response.confidence:.0%}]")
    if text.lower().strip() in {"exit", "quit", "bye"}:
        break
