"""Roman Urdu / Urdu / English text cleaning for ScamShield.

Adapted from Muhafiz AI (MIT licence, Saifullah Khan & Amaan) - see
LICENSE_MUHAFIZ_AI.txt. Key idea: do NOT strip scam signals. URLs, phone
numbers, money amounts and codes are replaced with tokens (__URL__, __PHONE__,
__MONEY__, __CODE__) so the model learns "this message has a link" rather than
memorising one specific link.
"""
import re
import unicodedata

from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Keyword lexicons (used by features.py and for the explanation "signals")
# ---------------------------------------------------------------------------
URGENCY_WORDS = [
    "urgent", "urgently", "immediately", "now", "hurry", "today", "deadline",
    "expire", "expires", "expired", "limited", "last chance", "act now", "asap",
    "final warning", "final notice", "within 24 hours", "24 ghante", "24 ghantay",
    "abhi", "foran", "fauran", "fora", "jaldi", "turant", "aaj hi", "sirf aaj",
    "warna", "der na karein",
    "فوری", "ابھی", "جلدی", "فورا", "آج ہی", "آخری موقع", "ورنہ",
]
MONEY_REQUEST_WORDS = [
    "fee", "charges", "processing fee", "registration fee", "deposit", "pay ",
    "payment", "transfer", "send money", "bhejein", "bhejo", "bhej do",
    "jama karwayein", "jama karwaen", "jama karein", "ada karein", "adaigi",
    "فیس", "ادا کریں", "جمع کروائیں", "بھیجیں", "رقم",
]
CREDENTIAL_WORDS = [
    "otp", "pin", "password", "cnic", "verify", "verification", "code",
    "login", "kyc", "details share", "details bhejein", "account number",
    "card number", "cvv", "tasdeeq", "tasdiq",
    "پاس ورڈ", "شناختی کارڈ", "تصدیق", "کوڈ", "او ٹی پی",
]
PRIZE_WORDS = [
    "winner", "won", "win ", "prize", "reward", "lucky", "lottery", "draw",
    "jackpot", "congratulations", "mubarak", "inaam", "inam", "qura andazi",
    "انعام", "مبارک", "قرعہ اندازی", "خوشخبری",
]
THREAT_WORDS = [
    "block", "blocked", "suspend", "suspended", "freeze", "deactivate",
    "legal action", "police", "arrest", "fir", "band ho", "band kar",
    "khatam", "saza", "jail", "penalty",
    "بلاک", "بند", "معطل", "قانونی کارروائی", "پولیس", "گرفتار",
]
GOVT_WORDS = ["bisp", "ehsaas", "benazir", "nadra", "fbr", "pta", "fia",
              "government", "hukumat", "sarkari", "بی آئی ایس پی", "احساس", "حکومت"]
SAFE_HINT_WORDS = [
    "do not share", "never share", "don't share", "kisi ko mat", "share na karein",
    "share nahi", "شیئر نہ کریں", "کسی کو نہ بتائیں",
]

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|pk|net|org|site|xyz|info|online|top|ly)(?:/\S*)?)",
                    re.IGNORECASE)
PHONE_RE = re.compile(r"<PHONE>|(?:\+?92[-\s]?|0)3\d{2}[-\s]?\d{7}\b|\b0\d{2,3}[-\s]?\d{6,8}\b", re.I)
MONEY_RE = re.compile(r"(?:rs\.?|pkr|₨|rupees?)\s*[\d,]+(?:\.\d+)?|[\d,]{3,}\s*(?:rs|rupees?|pkr|روپے)",
                      re.IGNORECASE)


def is_urdu_char(ch: str) -> bool:
    cp = ord(ch)
    return 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFEFF


def has_urdu(text: str) -> bool:
    return any(is_urdu_char(c) for c in text)


ROMAN_URDU_HINTS = {
    "aap", "ap", "apka", "apko", "aapka", "aapko", "hai", "hain", "hy", "ha", "ka",
    "ki", "ke", "ko", "se", "mein", "main", "nahi", "karein", "kar", "kr", "bhai",
    "abhi", "foran", "warna", "hoga", "gaya", "gayi", "raha", "rahi", "wala",
    "liye", "sirf", "apna", "apni", "bhejein", "jama", "inaam", "mubarak", "ye",
    "yeh", "wo", "woh", "kya", "kab", "jaldi", "paise", "rupay", "beta", "ji",
    "chahiye", "ghar", "beth", "baith", "rozana", "kamaen", "kamayein", "kren",
    "krein", "bhejen", "bhejo", "pe", "par", "karo", "karen", "nhi", "nai", "hn",
    "aur", "ya", "tak", "bhi", "jo", "jab", "agar", "toh", "lein", "dein",
    "hum", "humein", "mujhe", "tum", "mera", "meri", "hamari", "apne", "apke",
    "aapke", "aapki", "kal", "aaj", "din", "mahine", "naya", "purana", "wapas",
    "hoga", "hogi", "ho", "kiya", "diya", "liya", "mil", "mila", "gaye", "sakte",
}


def detect_language(text: str) -> str:
    """Rough language tag: Urdu (script), Roman Urdu, English or Mixed."""
    urdu_chars = sum(is_urdu_char(c) for c in text)
    letters = sum(c.isalpha() for c in text) or 1
    if urdu_chars / letters > 0.6:
        return "Urdu"
    if urdu_chars > 0:
        return "Mixed"
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return "English"
    ru = sum(w in ROMAN_URDU_HINTS for w in words) / len(words)
    if ru >= 0.25:
        return "Roman Urdu"
    if ru >= 0.08 or sum(w in ROMAN_URDU_HINTS for w in words) >= 2:
        return "Mixed"
    return "English"


class RomanUrduNormalizer(BaseEstimator, TransformerMixin):
    """Normalise spelling variants and mask URLs / phones / money / codes."""

    # variant -> canonical (word level). Roman Urdu has no standard spelling.
    WORD_MAP = {
        "nhi": "nahi", "nai": "nahi", "nahin": "nahi", "nh": "nahi", "ni": "nahi",
        "hy": "hai", "ha": "hai", "hn": "hain", "han": "hain",
        "kr": "kar", "krein": "karein", "kren": "karein", "krin": "karein",
        "karen": "karein", "krna": "karna", "krne": "karne", "kro": "karo",
        "bhejen": "bhejein", "bhejain": "bhejein", "bhejn": "bhejein", "bhjen": "bhejein",
        "ap": "aap", "apka": "aapka", "apko": "aapko", "apki": "aapki", "apke": "aapke",
        "acount": "account", "acc": "account", "a/c": "account", "numbr": "number",
        "foren": "foran", "forn": "foran", "fauran": "foran", "fora": "foran",
        "inam": "inaam", "enam": "inaam", "mubark": "mubarak",
        "btayen": "batayein", "btayn": "batayein", "batayen": "batayein",
        "krwayen": "karwaen", "karwayein": "karwaen", "krwaen": "karwaen",
        "zaroori": "zaruri", "zarori": "zaruri", "jaldi": "jaldi", "jldi": "jaldi",
        "msg": "message", "pls": "please", "plz": "please", "u": "you", "ur": "your",
    }
    PHRASE_MAP = {"k liye": "ke liye", "k lie": "ke liye", "ke lie": "ke liye",
                  "k sath": "ke saath", "k bad": "ke baad", "k badle": "ke badle"}

    def __init__(self, lowercase: bool = True):
        self.lowercase = lowercase

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [self.normalize(str(t)) for t in X]

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"\s+", " ", text).strip()
        text = URL_RE.sub(" __URL__ ", text)
        if self.lowercase:
            text = text.lower()
        text = re.sub(r"\*\d+#", " __ussd__ ", text)
        text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", " __email__ ", text)
        text = re.sub(r"\b\d{5}-?\d{7}-?\d\b|<cnic>", " __cnic__ ", text)
        text = re.sub(r"<(?:account|iban|card)>|\b\d{10,20}\b", " __account__ ", text)
        text = PHONE_RE.sub(" __phone__ ", text)
        text = MONEY_RE.sub(" __money__ ", text)
        text = re.sub(r"\d+(?:\.\d+)?\s*%", " __percent__ ", text)
        text = re.sub(r"\b\d{4,8}\b", " __code__ ", text)
        text = re.sub(r"(.)\1{2,}", r"\1\1", text)          # "freeee" -> "free"
        for a, b in self.PHRASE_MAP.items():
            text = re.sub(r"\b" + re.escape(a) + r"\b", b, text)
        text = re.sub(r"[a-z/]+", lambda m: self.WORD_MAP.get(m.group(0), m.group(0)), text)
        return re.sub(r"\s+", " ", text).strip()


def contains(text_lower: str, word: str) -> bool:
    """Whole-word match for Latin keywords ("fora" must not match "foran");
    plain substring for Urdu script."""
    w = word.strip()
    if has_urdu(w):
        return w in text_lower
    return re.search(r"(?<![\w])" + re.escape(w) + r"(?![\w])", text_lower) is not None


def find_signals(text: str) -> dict:
    """Keyword hits per signal group - shown to the user and passed to the LLM.
    These do NOT decide the verdict; the ML model does."""
    low = " " + text.lower() + " "
    groups = {
        "Urgency / pressure": URGENCY_WORDS,
        "Asks for money / fee": MONEY_REQUEST_WORDS,
        "Asks for OTP / PIN / CNIC": CREDENTIAL_WORDS,
        "Prize / lottery language": PRIZE_WORDS,
        "Threat (block, police, arrest)": THREAT_WORDS,
        "Government scheme name": GOVT_WORDS,
    }
    out = {}
    for name, words in groups.items():
        hits = sorted({w.strip() for w in words if contains(low, w)})
        if hits:
            out[name] = hits[:6]
    if URL_RE.search(text):
        out["Contains a link"] = URL_RE.findall(text)[:3]
    if PHONE_RE.search(text):
        out["Contains a phone number"] = ["phone number"]
    return out
