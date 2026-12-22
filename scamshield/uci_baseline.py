"""UCI SMS Spam baseline (proposal dataset 1).

Question it answers: does a spam filter trained on English SMS data catch
Pakistani Roman Urdu / Urdu scams? (The proposal's motivation says no.)

Same features + Logistic Regression for every run, so only the training data
changes:
  A. train UCI          -> test UCI
  B. train UCI          -> test ScamShield (+ hard set)
  C. train ScamShield   -> test ScamShield (+ hard set)
  D. train ScamShield   -> test UCI
  E. train UCI + ScamShield -> test both
Note: UCI "spam" includes plain marketing, not only scams, so it is a proxy.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import config as C
from .features import make_features


def _model():
    return Pipeline([("features", make_features()),
                     ("clf", LogisticRegression(C=4, max_iter=3000, class_weight="balanced",
                                                solver="liblinear"))])


def _y(df):
    return (df.label == C.SCAM).astype(int).values


def _eval(m, df):
    p = m.predict(df.text)
    y = _y(df)
    return {"precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p),
            "f1": f1_score(y, p)}


def run():
    rd = lambda f: pd.read_csv(C.PROCESSED_DIR / f, keep_default_na=False)
    ss_tr, ss_te, hard = rd("scamshield_train.csv"), rd("scamshield_test.csv"), rd("scamshield_hard_test.csv")
    uci = pd.read_csv(C.PROCESSED_DIR / "uci.csv")
    uci_tr, uci_te = train_test_split(uci, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE,
                                      stratify=uci.label)
    both = pd.concat([uci_tr[["text", "label"]], ss_tr[["text", "label"]]])

    rows = []
    for train_name, tr in [("UCI (English)", uci_tr), ("ScamShield (Pak)", ss_tr), ("UCI + ScamShield", both)]:
        m = _model().fit(tr.text, _y(tr))
        for test_name, te in [("UCI test", uci_te), ("ScamShield test", ss_te), ("Hard / adversarial", hard)]:
            r = _eval(m, te)
            rows.append({"trained_on": train_name, "tested_on": test_name, **r})
            print(f"  {train_name:18s} -> {test_name:20s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(C.REPORTS_DIR / "uci_baseline.csv", index=False)

    piv = res.pivot(index="tested_on", columns="trained_on", values="recall")
    piv = piv.reindex(["UCI test", "ScamShield test", "Hard / adversarial"])[
        ["UCI (English)", "ScamShield (Pak)", "UCI + ScamShield"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    piv.plot(kind="bar", ax=ax, rot=0, ylim=(0, 1.05), color=["#9aa5b1", "#d1495b", "#6a4c93"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set_ylabel("Scam recall")
    ax.set_title("Does an English spam filter catch Pakistani scams? (recall of the scam class)")
    ax.legend(title="trained on")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "14_uci_baseline_recall.png", dpi=130)
    plt.close(fig)
    json.dump(rows, open(C.REPORTS_DIR / "uci_baseline.json", "w"), indent=2)
    return res


if __name__ == "__main__":
    run()
