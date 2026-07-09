"""
FAQ Chatbot - Core Engine
--------------------------
Pipeline:
  1. Load FAQs (question, answer) from CSV -- auto-detects common column
     names so it works with hand-made CSVs AND real datasets like Bitext
     (which uses "instruction"/"response" instead of "question"/"answer").
  2. Preprocess text (lowercase, strip punctuation, remove stopwords).
  3. Vectorize all FAQ questions with TF-IDF.
  4. For a new user question: vectorize it the same way, compute cosine
     similarity against every stored question, return the best match
     above a confidence threshold.
"""

import csv
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

QUESTION_COLUMN_CANDIDATES = ["question", "instruction", "query", "prompt", "text"]
ANSWER_COLUMN_CANDIDATES = ["answer", "response", "reply", "output"]

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "its", "our", "their", "this", "that",
    "these", "those", "do", "does", "did", "doing", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "in", "out", "on", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "can", "will", "just", "should", "now", "and", "or", "if", "but",
    "what", "which", "who", "whom", "am", "have", "has", "had", "having",
    "could", "would", "may", "might", "must", "shall",
}

SYNONYMS = {
    "reimburse": "refund", "reimbursement": "refund", "money": "refund",
    "remove": "delete",
    "hack": "secure", "safe": "secure", "safety": "secure",
    "application": "app",
    "broken": "damaged", "defective": "damaged",
    "worldwide": "international", "abroad": "international",
}


def simple_stem(word: str) -> str:
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) > 2:
            return word[: -len(suffix)]
    return word


def preprocess(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [SYNONYMS.get(t, t) for t in tokens]
    tokens = [simple_stem(t) for t in tokens]
    return " ".join(tokens)


def _detect_column(fieldnames, candidates, role):
    lower_map = {name.lower().strip(): name for name in fieldnames}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    raise ValueError(
        f"Could not find a {role} column in CSV headers {fieldnames}. "
        f"Expected one of {candidates}."
    )


class FAQChatbot:
    def __init__(self, csv_path: str, similarity_threshold: float = 0.25):
        self.threshold = similarity_threshold
        self.questions, self.answers = self._load_faqs(csv_path)
        self.processed_questions = [preprocess(q) for q in self.questions]

        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.processed_questions)

    @staticmethod
    def _load_faqs(csv_path: str):
        questions, answers = [], []
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            q_col = _detect_column(reader.fieldnames, QUESTION_COLUMN_CANDIDATES, "question")
            a_col = _detect_column(reader.fieldnames, ANSWER_COLUMN_CANDIDATES, "answer")
            for row in reader:
                q, a = row.get(q_col, "").strip(), row.get(a_col, "").strip()
                if q and a:
                    questions.append(q)
                    answers.append(a)
        if not questions:
            raise ValueError(f"No usable rows found in {csv_path}")
        return questions, answers

    def get_response(self, user_query: str):
        processed = preprocess(user_query)
        query_vec = self.vectorizer.transform([processed])

        sims = cosine_similarity(query_vec, self.question_vectors)[0]
        best_idx = sims.argmax()
        best_score = sims[best_idx]

        if best_score < self.threshold:
            return (
                "I'm not sure I understand. Could you rephrase your question, "
                "or contact support for help?",
                None,
                best_score,
            )

        return self.answers[best_idx], self.questions[best_idx], best_score


if __name__ == "__main__":
    bot = FAQChatbot("data/faqs.csv")
    print(f"Loaded {len(bot.questions)} FAQs. Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        answer, matched_q, score = bot.get_response(user_input)
        print(f"Bot: {answer}")
        if matched_q:
            print(f"     (matched: \"{matched_q}\" | confidence: {score:.2f})\n")
        else:
            print()