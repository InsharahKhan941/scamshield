"""Load the trained models and classify messages.
The ML models make the decision; keyword signals are only for explanation."""
import json
import re
from functools import lru_cache

import joblib
import numpy as np

from . import config as C
from .features import ScamFlags
from .preprocessing import detect_language, find_signals


@lru_cache(maxsize=1)
def load_models():
    binary = joblib.load(C.MODELS_DIR / "binary_model.joblib")
    t = joblib.load(C.MODELS_DIR / "type_model.joblib")
    meta = json.load(open(C.MODELS_DIR / "metadata.json"))
    return binary, t["model"], t["label_encoder"], meta


def risk_level(p, thr):
    if p >= max(0.75, thr):
        return "High"
    if p >= thr:
        return "Medium"
    if p >= thr * 0.6:
        return "Low"
    return "Very low"


# ---------------------------------------------------------------------------
# Word-level explanation from the model itself (not from the LLM):
# contribution of each word = its TF-IDF value x the Logistic Regression weight.
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _linear_explainer():
    binary, *_ = load_models()
    feats = binary.named_steps["features"]
    clf = binary.named_steps["clf"]
    if hasattr(clf, "named_estimators_") and "lr" in clf.named_estimators_:
        coef = clf.named_estimators_["lr"].coef_.ravel()
    elif hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_).ravel()
    else:
        return None
    parts = dict(feats.transformer_list)
    word_names = parts["word"].named_steps["tfidf"].get_feature_names_out()
    n_char = len(parts["char"].named_steps["tfidf"].vocabulary_)
    names = list(word_names) + [None] * n_char + [f"[{n}]" for n in ScamFlags.FEATURE_NAMES]
    return feats, coef, names


FRIENDLY = {
    "[has_url]": "contains a link", "[has_phone]": "contains a phone number",
    "[has_money_amount]": "mentions an amount", "[urgency_words]": "urgency words",
    "[money_request_words]": "asks for money / fee", "[credential_words]": "mentions OTP / PIN / CNIC",
    "[prize_words]": "prize / lottery words", "[threat_words]": "threat words (block, police)",
    "[govt_words]": "government scheme name", "[do_not_share_hint]": "says 'do not share'",
    "[exclamations]": "exclamation marks", "<url>": "a link", "<phone>": "a phone number",
    "<money>": "an amount", "<code>": "a number / code", "<cnic>": "a CNIC", "<account>": "an account number",
    "<ussd>": "a USSD code", "<email>": "an email", "<percent>": "a percentage",
}


def top_terms(text: str, k: int = 6):
    """Returns (towards_scam, towards_safe): lists of (term, weight)."""
    ex = _linear_explainer()
    if ex is None:
        return [], []
    feats, coef, names = ex
    x = feats.transform([text]).tocsr()
    contrib = {}
    for j, v in zip(x.indices, x.data):
        n = names[j] if j < len(names) else None
        if n is None or n.startswith("[length") or n.startswith("[caps") or n.startswith("[has_urdu"):
            continue
        n = re.sub(r"__(\w+?)__", r"<\1>", n)
        contrib[n] = contrib.get(n, 0) + v * coef[j]
    items = sorted(((FRIENDLY.get(n, n), float(w)) for n, w in contrib.items() if abs(w) >= 0.03),
                   key=lambda t: t[1])
    scam = [(n, round(w, 3)) for n, w in reversed(items) if w > 0][:k]
    safe = [(n, round(w, 3)) for n, w in items if w < 0][:k]
    return scam, safe


def analyze(text: str) -> dict:
    binary, type_model, le, meta = load_models()
    thr = meta["binary"]["threshold"]
    p = float(binary.predict_proba([text])[0, 1])
    is_scam = p >= thr
    out = {
        "text": text,
        "verdict": C.SCAM if is_scam else C.SAFE,
        "scam_probability": round(p, 4),
        "threshold": thr,
        "risk": risk_level(p, thr),
        "language": detect_language(text),
        "signals": find_signals(text),
        "scam_type": None,
        "type_probabilities": {},
        "model": meta["binary"]["model"],
        "type_model": meta["type"]["model"],
    }
    scam_terms, safe_terms = top_terms(text)
    out["terms_towards_scam"], out["terms_towards_safe"] = scam_terms, safe_terms
    if is_scam:
        probs = type_model.predict_proba([text])[0]
        ranked = sorted(zip(le.classes_, probs), key=lambda x: -x[1])
        out["scam_type"] = ranked[0][0]
        out["scam_type"] = str(ranked[0][0])
        out["type_probabilities"] = {str(k): round(float(v), 4) for k, v in ranked}
    return out


def analyze_batch(texts):
    """Fast path for many messages: verdict, probability, type, risk."""
    binary, type_model, le, meta = load_models()
    thr = meta["binary"]["threshold"]
    texts = [str(t) for t in texts]
    p = binary.predict_proba(texts)[:, 1]
    types = np.array([""] * len(texts), dtype=object)
    idx = np.where(p >= thr)[0]
    if len(idx):
        types[idx] = [str(t) for t in le.inverse_transform(type_model.predict([texts[i] for i in idx]))]
    return [{"message": t, "verdict": C.SCAM if pi >= thr else C.SAFE, "scam_probability": round(float(pi), 3),
             "risk": risk_level(pi, thr), "scam_type": ty, "language": detect_language(t)}
            for t, pi, ty in zip(texts, p, types)]


if __name__ == "__main__":
    import sys
    msg = " ".join(sys.argv[1:]) or "Mubarak ho! Aap ka number BISP lucky draw mein 50,000 jeet gaya. Fee 2000 Easypaisa karein."
    print(json.dumps(analyze(msg), indent=2, ensure_ascii=False))
