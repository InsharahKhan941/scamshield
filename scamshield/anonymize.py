"""Remove personal data before a message is stored (proposal: phone numbers,
names and account numbers are removed). Names cannot be detected reliably by
regex, so the collection form asks contributors to replace names with
<NAME> themselves; this module handles numbers, emails and CNICs."""
import re

PATTERNS = [
    (re.compile(r"\b\d{5}-?\d{7}-?\d\b"), "<CNIC>"),                       # 42101-1234567-1
    (re.compile(r"\bPK\d{2}[A-Z]{4}\d{16}\b", re.I), "<IBAN>"),            # PK36SCBL0000001123456702
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
    (re.compile(r"(?:\+?92[-\s]?|\b0)3\d{2}[-\s]?\d{7}\b"), "<PHONE>"),   # 0300-1234567, +92 300 1234567
    (re.compile(r"\b\d{10,20}\b"), "<ACCOUNT>"),                           # long account / card numbers
    (re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b"), "<CARD>"),
]


def anonymize(text: str) -> str:
    for pat, repl in PATTERNS:
        text = pat.sub(repl, text)
    return text


if __name__ == "__main__":
    print(anonymize("Call 0300-1234567 or +92 321 7654321, CNIC 42101-1234567-1, a/c 01234567890123"))
