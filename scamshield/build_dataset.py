"""Build the ScamShield dataset.

Sources
  1. Muhafiz AI Pakistan dataset (868 msgs)            -> train/test pool
  2. Muhafiz AI V4 expansion (505 msgs)                -> train/test pool
  3. Team phishing dataset (1,000 msgs, template-based) -> train/test pool
  4. Your own collected messages (data/collected/*.csv) -> train/test pool
  5. Muhafiz AI adversarial set (221) + 2 x 50 synthetic evaluation sets
                                                       -> held-out "hard" test, never trained on
  6. UCI SMS Spam Collection (5,574 English)           -> separate baseline (uci.csv)

Output (data/processed/)
  scamshield_train.csv, scamshield_test.csv, scamshield_hard_test.csv, uci.csv
Columns: text, label (Scam/Safe), scam_type (only for Scam), language, source,
         group (template key - near-identical messages share it)

Splitting is GROUP-aware: messages that differ only in numbers / brand names
(e.g. 111 copies of "Your <bank> OTP is <n>. Do not share...") never end up in
both train and test, otherwise scores would be inflated.
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .anonymize import anonymize
from .preprocessing import detect_language

LANG_MAP = {"english": "English", "roman urdu": "Roman Urdu", "roman_urdu": "Roman Urdu",
            "urdu": "Urdu", "urdu_script": "Urdu", "mixed": "Mixed"}


def _type_for(category, label):
    if label != C.SCAM:
        return ""
    key = str(category).strip().lower()
    return C.CATEGORY_TO_TYPE.get(key, "Other Scam")


def _frame(texts, labels, categories, languages, source):
    df = pd.DataFrame({"text": texts, "label": labels, "category": categories,
                       "language": languages, "source": source})
    df["label"] = df["label"].str.strip().str.capitalize()
    df["scam_type"] = [_type_for(c, l) for c, l in zip(df.category, df.label)]
    df["language"] = [LANG_MAP.get(str(l).strip().lower()) or detect_language(t)
                      for l, t in zip(df.language, df.text)]
    return df


def load_muhafiz_main():
    x = pd.read_excel(C.MUHAFIZ_DIR / "scam_messages_dataset.xlsx", sheet_name=0)
    return _frame(x["Message Content"], x["Label"], x["Scam Category"], x["Language Type"],
                  "muhafiz_868")


def load_muhafiz_505():
    d = json.load(open(C.MUHAFIZ_DIR / "hard_test_500_for_retrain.json", encoding="utf-8"))
    return _frame([r["message"] for r in d], [r["label"] for r in d],
                  [r["category"] for r in d], [""] * len(d), "muhafiz_505")


def load_phishing_1000():
    f = C.TEAM_DIR / "phishing_dataset_1000.xlsx"
    if not f.exists():
        return pd.DataFrame()
    x = pd.read_excel(f, sheet_name=0)
    labels = x["Labels"].map({1: C.SCAM, 0: C.SAFE})
    return _frame(x["Raw_text"], labels, x["Source_Type"], [""] * len(x), "team_phishing_1000")


def load_hard_sets():
    a = pd.read_excel(C.MUHAFIZ_DIR / "adversarial_untitled_221.xlsx", sheet_name=0)
    parts = [_frame(a["Message Text"], a["Label"], a["Category"], a["Language"], "muhafiz_adversarial_221")]
    for f in sorted(C.MUHAFIZ_DIR.glob("dataset_0*_synthetic_evaluation.csv")):
        v = pd.read_csv(f)
        parts.append(_frame(v["text"], v["label"], v["category"], v["language"], f.stem))
    return pd.concat(parts, ignore_index=True)


def load_collected():
    """Messages your team collects. One or more CSVs in data/collected/ with
    columns: text,label,scam_type[,language,source]. scam_type must be one of
    config.SCAM_TYPES for scams, empty for safe messages."""
    frames = []
    for f in sorted(C.COLLECTED_DIR.glob("*.csv")):
        v = pd.read_csv(f).dropna(subset=["text", "label"])
        if v.empty:
            continue
        v["label"] = v["label"].str.strip().str.capitalize()
        v["scam_type"] = v.get("scam_type", "").fillna("")
        v.loc[v.label == C.SAFE, "scam_type"] = ""
        bad = set(v.loc[v.label == C.SCAM, "scam_type"]) - set(C.SCAM_TYPES)
        if bad:
            raise ValueError(f"{f.name}: unknown scam_type values {bad}; use one of {C.SCAM_TYPES}")
        v["language"] = [l if isinstance(l, str) and l else detect_language(t)
                         for l, t in zip(v.get("language", [""] * len(v)), v.text)]
        v["source"] = v.get("source", f.stem)
        v["category"] = v["scam_type"]
        frames.append(v[["text", "label", "category", "language", "source", "scam_type"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["text", "label", "category", "language", "source", "scam_type"])


def load_uci():
    df = pd.read_csv(C.UCI_FILE, sep="\t", header=None, names=["raw_label", "text"],
                     quoting=3, encoding="utf-8")
    df["label"] = df.raw_label.map({"spam": C.SCAM, "ham": C.SAFE})
    df["language"] = "English"
    df["source"] = "uci_sms_spam"
    return df[["text", "label", "language", "source"]]


BRANDS = re.compile(
    r"\b(jazz ?cash|easy ?paisa|sada ?pay|naya ?pay|u ?paisa|hbl|ubl|mcb|meezan( bank)?|allied bank|"
    r"bank alfalah|alfalah|faysal( bank)?|askari( bank)?|bank al habib|standard chartered|"
    r"national bank|bisp|ehsaas( program)?|benazir|inaam ghar|jeeto pakistan|k-?electric|sngpl|ssgc|"
    r"lesco|iesco|fesco|mepco|pesco|hesco|wapda|ptcl|telenor|jazz|zong|ufone|fbr|nadra|pta|tcs|leopards)\b")


def _key(t):
    """Template key: lower-case, numbers -> #, brand names -> <b>, punctuation removed."""
    t = str(t).lower()
    t = re.sub(r"\d[\d,.\s]*\d|\d", "#", t)
    t = BRANDS.sub("<b>", t)
    return re.sub(r"[^\w#<>]+", " ", t).strip()


NEAR_DUP = 0.90   # cosine similarity (char 3-5 grams) at which two messages count as near-copies


def _char_vectors(texts, vec=None):
    from .preprocessing import RomanUrduNormalizer
    norm = RomanUrduNormalizer().transform(texts)
    vec = vec or TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(norm)
    return vec.transform(norm), vec


def near_duplicate_groups(texts, base_groups):
    """Merge template groups whose messages are >= NEAR_DUP similar, so a
    reworded copy can never sit in train while its twin sits in test."""
    X, _ = _char_vectors(list(texts))
    sim = (X @ X.T).tocsr()
    sim.data[sim.data < NEAR_DUP] = 0
    sim.eliminate_zeros()
    # also link rows that already share a template key
    codes = pd.factorize(base_groups)[0]
    n = len(codes)
    from scipy.sparse import coo_matrix
    same = coo_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, codes.max() + 1)).tocsr()
    adj = sim + same @ same.T
    _, comp = connected_components(adj, directed=False)
    return comp


def build(verbose=True):
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pool = pd.concat([load_muhafiz_main(), load_muhafiz_505(), load_phishing_1000(), load_collected()],
                     ignore_index=True)
    hard = load_hard_sets()
    for df in (pool, hard):
        df["text"] = df["text"].astype(str).map(anonymize).str.strip()
    n0 = len(pool)

    # exact duplicates out, then cap copies per template
    pool["group"] = pool.text.map(_key)
    pool = pool.drop_duplicates("text")
    conflict = pool.groupby("group").label.nunique()
    conflict = set(conflict[conflict > 1].index)        # same template, both labels -> ambiguous
    pool = pool[~pool.group.isin(conflict)]
    pool = (pool.sample(frac=1, random_state=C.RANDOM_STATE)
                .groupby("group", group_keys=False).head(C.MAX_PER_TEMPLATE)
                .sort_index())

    # merge near-duplicate templates into one group (cluster id)
    pool = pool.reset_index(drop=True)
    pool["group"] = ["g%d" % c for c in near_duplicate_groups(pool.text, pool.group)]
    n_clusters = pool.group.nunique()
    # cap each near-duplicate group too (spelling variants of one sentence add
    # little new information and would let one sentence dominate a split)
    pool = (pool.sample(frac=1, random_state=C.RANDOM_STATE)
                .groupby("group", group_keys=False).head(C.MAX_PER_TEMPLATE)
                .sort_index().reset_index(drop=True))

    # hard set: drop exact templates AND near-copies of anything in the pool
    hard["group"] = hard.text.map(_key)
    hard = hard.drop_duplicates("group")
    hard = hard[~hard.group.isin({_key(t) for t in pool.text})]
    Xp, vec = _char_vectors(list(pool.text))
    Xh, _ = _char_vectors(list(hard.text), vec)
    max_sim = (Xh @ Xp.T).max(axis=1).toarray().ravel()
    n_hard_near = int((max_sim >= NEAR_DUP).sum())
    hard = hard[max_sim < NEAR_DUP]

    # group-aware stratified 80/20 split (1 of 5 folds = test)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)
    tr_idx, te_idx = next(sgkf.split(pool, pool.label + "|" + pool.scam_type, groups=pool.group))
    train, test = pool.iloc[tr_idx], pool.iloc[te_idx]
    assert not set(train.group) & set(test.group)

    cols = ["text", "label", "scam_type", "language", "source", "category", "group"]
    train[cols].to_csv(C.PROCESSED_DIR / "scamshield_train.csv", index=False)
    test[cols].to_csv(C.PROCESSED_DIR / "scamshield_test.csv", index=False)
    hard[cols].to_csv(C.PROCESSED_DIR / "scamshield_hard_test.csv", index=False)
    uci = load_uci()
    uci.to_csv(C.PROCESSED_DIR / "uci.csv", index=False)

    summary = {
        "pool_raw": n0, "pool_used": len(pool), "groups_after_near_dup_merge": int(n_clusters),
        "hard_near_copies_removed": n_hard_near,
        "ambiguous_templates_dropped": len(conflict),
        "train": len(train), "test": len(test), "hard_test": len(hard), "uci": len(uci),
        "train_labels": train.label.value_counts().to_dict(),
        "test_labels": test.label.value_counts().to_dict(),
        "train_scam_types": train[train.label == C.SCAM].scam_type.value_counts().to_dict(),
        "train_languages": train.language.value_counts().to_dict(),
        "sources_used": pool.source.value_counts().to_dict(),
    }
    C.REPORTS_DIR.mkdir(exist_ok=True)
    json.dump(summary, open(C.REPORTS_DIR / "dataset_summary.json", "w"), indent=2)
    if verbose:
        print(json.dumps(summary, indent=2))
    return train, test, hard, uci


if __name__ == "__main__":
    build()
