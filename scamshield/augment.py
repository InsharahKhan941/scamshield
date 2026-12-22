"""Roman Urdu spelling augmentation (training data only).

Roman Urdu has no fixed spelling: the same word is typed as nahi / nai / nhi,
karein / krein / kren, hai / ha / h. For every Roman Urdu or Mixed training
message we add ONE copy with a few words re-spelt the way people actually
type them. The copy keeps the original's group id, so group-aware CV and the
train/test split still never separate a message from its variant. The test
and hard sets are never augmented.
"""
import random
import re

import pandas as pd

VARIANTS = {
    "nahi": ["nhi", "nai", "nahin"], "hai": ["ha", "h", "hy"], "hain": ["hn", "han"],
    "karein": ["krein", "kren", "karen", "krain"], "kar": ["kr"], "karna": ["krna"], "karo": ["kro"],
    "aap": ["ap"], "aapka": ["apka", "ap ka"], "aapko": ["apko"], "aapki": ["apki"], "aapke": ["apke"],
    "ke": ["k"], "ki": ["ky"], "mein": ["main", "me", "mn"], "foran": ["fori", "furan", "fauran"],
    "bhejein": ["bhejen", "bhejain", "bhjen"], "inaam": ["inam", "enam"], "mubarak": ["mubark", "mbarak"],
    "jaldi": ["jldi"], "account": ["acount", "acc"], "number": ["numbr", "no."], "please": ["plz", "pls"],
    "abhi": ["abi"], "liye": ["lie", "lye"], "raha": ["rha"], "rahi": ["rhi"], "gaya": ["gya"],
    "hoga": ["hga"], "sakte": ["skty", "sakty"], "jayega": ["jaye ga", "jaega"], "paise": ["pese", "paisay"],
    "rupay": ["rupees", "rs"], "message": ["msg"], "tasdeeq": ["tasdiq", "taseeq"], "warna": ["wrna"],
}
_WORD = re.compile(r"[A-Za-z]+")


def respell(text: str, rng: random.Random, p: float = 0.6) -> str:
    def swap(m):
        w = m.group(0)
        opts = VARIANTS.get(w.lower())
        if opts and rng.random() < p:
            v = rng.choice(opts)
            return v.capitalize() if w[0].isupper() else v
        return w
    return _WORD.sub(swap, text)


def augment(train: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for r in train[train.language.isin(["Roman Urdu", "Mixed"])].itertuples(index=False):
        new = respell(r.text, rng)
        if new != r.text:
            d = r._asdict()
            d["text"], d["source"] = new, d["source"] + "+augmented"
            rows.append(d)
    return pd.concat([train, pd.DataFrame(rows)], ignore_index=True)
