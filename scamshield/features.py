"""Feature engineering (proposal objective 3):
TF-IDF word n-grams + character n-grams + hand-made flags for links, phone
numbers, money amounts and urgency words."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

from .preprocessing import (CREDENTIAL_WORDS, GOVT_WORDS, MONEY_RE, MONEY_REQUEST_WORDS,
                            PHONE_RE, PRIZE_WORDS, contains, SAFE_HINT_WORDS, THREAT_WORDS, URGENCY_WORDS,
                            URL_RE, RomanUrduNormalizer, has_urdu)


class ScamFlags(BaseEstimator, TransformerMixin):
    """Small, readable numeric features computed on the RAW message text.
    All values are >= 0 so they also work with Multinomial Naive Bayes."""

    FEATURE_NAMES = [
        "has_url", "has_phone", "has_money_amount", "urgency_words", "money_request_words",
        "credential_words", "prize_words", "threat_words", "govt_words", "do_not_share_hint",
        "exclamations", "caps_ratio", "length_chars", "has_urdu_script",
    ]

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(self.FEATURE_NAMES)

    @staticmethod
    def _count(low, words):
        return sum(1 for w in words if contains(low, w))

    def transform(self, X):
        rows = []
        for t in X:
            t = str(t)
            low = " " + t.lower() + " "
            letters = [c for c in t if c.isalpha()]
            rows.append([
                float(bool(URL_RE.search(t))),
                float(bool(PHONE_RE.search(t))),
                float(bool(MONEY_RE.search(t))),
                self._count(low, URGENCY_WORDS),
                self._count(low, MONEY_REQUEST_WORDS),
                self._count(low, CREDENTIAL_WORDS),
                self._count(low, PRIZE_WORDS),
                self._count(low, THREAT_WORDS),
                self._count(low, GOVT_WORDS),
                float(any(contains(low, w) for w in SAFE_HINT_WORDS)),
                t.count("!"),
                sum(c.isupper() for c in letters) / max(len(letters), 1),
                min(len(t), 400) / 400,
                float(has_urdu(t)),
            ])
        return np.asarray(rows, dtype=float)


def make_features(max_word=20000, max_char=30000):
    # min_df=2: a word/char pattern must appear in at least 2 training messages,
    # so the model can't latch onto one-off names, numbers or links.
    """Word TF-IDF (1-2 grams) + char TF-IDF (2-5 grams, catches nahi/nai/nhi
    style spelling variants) + scaled flags."""
    word = Pipeline([("norm", RomanUrduNormalizer()),
                     ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_word,
                                               sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"))])
    char = Pipeline([("norm", RomanUrduNormalizer()),
                     ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                               max_features=max_char, sublinear_tf=True))])
    flags = Pipeline([("flags", ScamFlags()), ("scale", MaxAbsScaler())])
    return FeatureUnion([("word", word), ("char", char), ("flags", flags)])
