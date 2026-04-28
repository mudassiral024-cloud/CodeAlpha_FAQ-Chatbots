"""
FAQ Chatbot - NLP-powered question matching engine.

Uses NLTK for text preprocessing and scikit-learn's TF-IDF + Cosine Similarity
to match user queries against a pre-loaded FAQ dataset.
"""

import json
import re
import string
import os

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# NLTK data download (runs once)
# ---------------------------------------------------------------------------
NLTK_PACKAGES = ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger",
                  "averaged_perceptron_tagger_eng"]

for pkg in NLTK_PACKAGES:
    nltk.download(pkg, quiet=True)


class FAQChatbot:
    """A chatbot that matches user questions to the closest FAQ using TF-IDF
    cosine similarity with NLTK-based preprocessing."""

    CONFIDENCE_THRESHOLD = 0.15  # minimum similarity to consider a match

    def __init__(self, faq_path: str | None = None):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

        # Load FAQs
        if faq_path is None:
            faq_path = os.path.join(os.path.dirname(__file__), "faqs.json")
        self.faqs = self._load_faqs(faq_path)

        # Pre-process FAQ questions and build TF-IDF matrix
        self.faq_questions = [faq["question"] for faq in self.faqs]
        self.faq_answers = [faq["answer"] for faq in self.faqs]
        self.faq_categories = [faq["category"] for faq in self.faqs]

        self.processed_questions = [self._preprocess(q) for q in self.faq_questions]

        # Build TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_questions)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    @staticmethod
    def _load_faqs(path: str) -> list[dict]:
        """Load FAQs from a JSON file and flatten into a list of
        {question, answer, category} dicts."""
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        faqs = []
        for category_block in raw:
            category = category_block["category"]
            for item in category_block["questions"]:
                faqs.append({
                    "question": item["question"],
                    "answer": item["answer"],
                    "category": category,
                })
        return faqs

    # ------------------------------------------------------------------
    # NLP preprocessing pipeline
    # ------------------------------------------------------------------
    def _get_wordnet_pos(self, tag: str):
        """Map POS tag to first character used by WordNetLemmatizer."""
        if tag.startswith("J"):
            return wordnet.ADJ
        elif tag.startswith("V"):
            return wordnet.VERB
        elif tag.startswith("N"):
            return wordnet.NOUN
        elif tag.startswith("R"):
            return wordnet.ADV
        return wordnet.NOUN

    def _preprocess(self, text: str) -> str:
        """Full NLP preprocessing pipeline:
        1. Lowercase
        2. Remove punctuation & special characters
        3. Tokenize
        4. Remove stopwords
        5. POS-aware lemmatization
        """
        # Lowercase
        text = text.lower()

        # Remove punctuation & special chars
        text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        # Tokenize
        tokens = word_tokenize(text)

        # Remove stopwords
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]

        # POS tagging + lemmatization
        tagged = nltk.pos_tag(tokens)
        tokens = [
            self.lemmatizer.lemmatize(word, self._get_wordnet_pos(tag))
            for word, tag in tagged
        ]

        return " ".join(tokens)

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------
    def get_response(self, user_input: str) -> dict:
        """Match user input to the best FAQ and return a response dict."""
        if not user_input.strip():
            return {
                "answer": "Please type a question so I can help you!",
                "matched_question": None,
                "category": None,
                "confidence": 0.0,
            }

        # Preprocess user input
        processed_input = self._preprocess(user_input)

        if not processed_input.strip():
            return {
                "answer": "I couldn't understand your question. Could you please rephrase it?",
                "matched_question": None,
                "category": None,
                "confidence": 0.0,
            }

        # Vectorize & compute cosine similarity
        input_vector = self.vectorizer.transform([processed_input])
        similarities = cosine_similarity(input_vector, self.tfidf_matrix).flatten()

        # Get best match
        best_idx = similarities.argmax()
        best_score = float(similarities[best_idx])

        if best_score < self.CONFIDENCE_THRESHOLD:
            return {
                "answer": (
                    "I'm sorry, I couldn't find a relevant answer to your question. "
                    "Could you try rephrasing, or contact our support team for help?"
                ),
                "matched_question": None,
                "category": None,
                "confidence": round(best_score, 4),
            }

        return {
            "answer": self.faq_answers[best_idx],
            "matched_question": self.faq_questions[best_idx],
            "category": self.faq_categories[best_idx],
            "confidence": round(best_score, 4),
        }

    def get_categories(self) -> list[str]:
        """Return unique FAQ categories."""
        return list(dict.fromkeys(self.faq_categories))

    def get_faqs_by_category(self, category: str) -> list[dict]:
        """Return all FAQs in a given category."""
        return [
            {"question": q, "answer": a}
            for q, a, c in zip(self.faq_questions, self.faq_answers, self.faq_categories)
            if c.lower() == category.lower()
        ]
