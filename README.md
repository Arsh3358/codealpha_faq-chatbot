# 🛍️ ShopEase FAQ Chatbot

An NLP-based FAQ chatbot that answers customer questions by finding the most similar FAQ using
**TF-IDF vectorization** and **cosine similarity**, with a clean **Streamlit** chat interface.
Built as part of the CodeAlpha Artificial Intelligence Internship (Task 2).

## Features
- Text preprocessing with NLTK (cleaning, tokenization, stop-word removal, lemmatization)
- TF-IDF (unigrams + bigrams) with cosine-similarity matching
- Confidence threshold with a graceful fallback and "Did you mean…" suggestions
- Small-talk handling (hello / thanks / bye)
- Streamlit chat UI: chat history, FAQ browser, adjustable threshold, match details
- Command-line mode and unit tests
- FAQs are plain JSON, so you can swap in your own topic easily

## Project Structure
```
faq-chatbot/
├── app.py               # Streamlit chat UI
├── cli.py               # Terminal chat
├── chatbot/
│   ├── engine.py        # TF-IDF + cosine similarity matching
│   └── preprocess.py    # NLP preprocessing pipeline
├── data/faqs.json       # FAQ knowledge base
├── tests/test_chatbot.py
└── requirements.txt
```

## How It Works
1. **Preprocess** each FAQ question (lowercase → remove punctuation → remove stop words → lemmatize).
2. **Vectorize** them with TF-IDF.
3. When a user asks something, apply the same preprocessing and vectorize it.
4. Compute **cosine similarity** against every FAQ and pick the best match.
5. If similarity ≥ threshold, return that answer; otherwise show a fallback with suggestions.

## Setup & Run
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt

streamlit run app.py           # web UI
python cli.py                  # terminal version
pytest -q                      # run tests
```
NLTK data (stopwords, wordnet) downloads automatically on first run.

## Customizing
Edit `data/faqs.json`. Each entry has `category`, `question`, `answer` and optional `keywords`
(extra words that improve matching, such as synonyms).

## Future Improvements
- Sentence-transformer embeddings for better semantic matching
- Multi-language support, feedback buttons, and logging of unanswered questions

## Author
Arshdeep Singh · CodeAlpha AI Intern
