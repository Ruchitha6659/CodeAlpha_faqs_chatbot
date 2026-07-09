# CodeAlpha_FAQ_Chatbot
Task 2 of my CodeAlpha internship — an NLP-based chatbot that matches user
questions to a set of FAQs and returns the most relevant answer.

## What it does
1. **Collects FAQs** — a dataset of question/answer pairs (`data/faqs.csv`).
2. **Preprocesses text** — lowercases input, strips punctuation, removes
   stopwords, normalizes common synonyms, and applies light stemming
   (e.g. "refunds" → "refund") so different phrasings of the same question
   still match.
3. **Matches questions** — every FAQ question is converted into a TF-IDF
   vector. A new user question is vectorized the same way, and
   **cosine similarity** is used to find the closest matching FAQ.
4. **Displays the answer** — the best match above a confidence threshold is
   returned; if nothing scores high enough, the bot says it doesn't know
   instead of guessing.
5. **Chat UI (bonus)** — a Flask web app with a chat-bubble interface for
   interacting with the bot in the browser.

## Project structure
CodeAlpha_FAQ_Chatbot/
├── data/
│   └── faqs.csv          # FAQ dataset (question, answer)
├── templates/
│   └── index.html        # chat UI
├── chatbot.py             # core NLP engine: preprocess, vectorize, match
├── app.py                  # Flask app — wires HTTP routes to chatbot.py
├── requirements.txt
└── README.md
`chatbot.py` has no Flask dependency — it's the reusable "brain" and can be
run standalone from the command line. `app.py` is a thin layer that exposes
it over HTTP, so the same matching logic could power a CLI, a Slack bot, or
any other interface without changes.

## How to run it

\```bash
pip install -r requirements.txt

# command-line chat
python chatbot.py

# web chat UI
python app.py
# then open http://127.0.0.1:5000
\```

## Example

\```
You: how do i cancel an order
Bot: You can cancel an order within 1 hour of placing it from the
     'My Orders' page. After that, contact support.
     (matched: "How do I cancel my order?" | confidence: 1.00)
\```

## Tech stack
- **Python** — core logic
- **scikit-learn** — `TfidfVectorizer`, `cosine_similarity` for matching
- **Flask** — web UI backend

## Known limitations & possible improvements
- TF-IDF is bag-of-words: it matches on word overlap, not true meaning, so
  it can occasionally miss synonyms it hasn't been taught (handled here with
  a small manual synonym list and stemmer).
- Swapping in **sentence embeddings** (e.g. `sentence-transformers`) instead
  of TF-IDF would give real semantic matching without needing a manual
  synonym list.
- Logging unmatched/low-confidence questions would show which FAQs are
  missing from the dataset.

## Author
Built as part of the CodeAlpha Internship — Task 2: Chatbot for FAQs.