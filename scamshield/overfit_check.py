"""Checks that the model generalises instead of memorising the data.

1. Leakage: how similar is each test / hard message to its closest TRAINING
   message? (char 3-5 gram cosine). Near-copies (>= 0.90) should be 0.
2. Fit gap: train vs cross-validation vs test vs hard-set F1 of the final
   model. A large train-vs-test gap = memorisation.
3. Learning curve: train and CV F1 as the training set grows (group-aware CV).
4. Unseen-source test: train WITHOUT one dataset, test on that dataset only
   (a different author / template style the model has never seen).
5. Shuffled-label sanity check: with random labels CV ROC-AUC must fall to ~0.5
   (F1 is not used here: guessing "scam" for everything already gives F1 ~0.69);
   if it stayed high the pipeline would be leaking label information.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, learning_curve

from . import config as C
from .build_dataset import NEAR_DUP, _char_vectors


def _y(df):
    return (df.label == C.SCAM).astype(int).values


def run():
    rd = lambda f: pd.read_csv(C.PROCESSED_DIR / f, keep_default_na=False)
    train, test, hard = rd("scamshield_train.csv"), rd("scamshield_test.csv"), rd("scamshield_hard_test.csv")
    model = joblib.load(C.MODELS_DIR / "binary_model.joblib")
    meta = json.load(open(C.MODELS_DIR / "metadata.json"))
    thr = meta["binary"]["threshold"]
    cv = StratifiedGroupKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    out = {}

    # 1. leakage -------------------------------------------------------------
    Xtr, vec = _char_vectors(list(train.text))
    sims = {}
    for name, df in [("test", test), ("hard", hard)]:
        X, _ = _char_vectors(list(df.text), vec)
        sims[name] = (X @ Xtr.T).max(axis=1).toarray().ravel()
    out["leakage"] = {n: {"near_copies_ge_0.90": int((s >= NEAR_DUP).sum()),
                          "median_max_similarity": float(np.median(s)),
                          "group_overlap_with_train": int(len(set(df.group) & set(train.group)))}
                      for (n, s), df in zip(sims.items(), (test, hard))}
    fig, ax = plt.subplots(figsize=(7, 4))
    for n, s in sims.items():
        ax.hist(s, bins=40, alpha=0.6, label=f"{n} set")
    ax.axvline(NEAR_DUP, ls="--", c="k", label="near-copy line (0.90)")
    ax.set_xlabel("similarity to the closest training message")
    ax.set_title("No test message is a copy of a training message")
    ax.legend()
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "15_leakage_similarity.png", dpi=130); plt.close(fig)

    # 2. fit gap ------------------------------------------------------------
    f1 = lambda df: f1_score(_y(df), (model.predict_proba(df.text)[:, 1] >= thr).astype(int))
    best = pd.read_csv(C.REPORTS_DIR / "binary_model_comparison.csv").iloc[0]
    out["fit_gap"] = {"train_f1": f1(train), "cv_f1": float(best.cv_f1), "test_f1": f1(test), "hard_f1": f1(hard)}
    # same table for every algorithm (threshold 0.5) to compare how much each one memorises
    out["fit_gap_all_models"] = pd.read_csv(C.REPORTS_DIR / "binary_model_comparison.csv")[
        ["model", "train_f1", "cv_f1", "test_f1", "hard_f1"]].round(4).to_dict("records")
    out["fit_gap"]["train_minus_test"] = out["fit_gap"]["train_f1"] - out["fit_gap"]["test_f1"]

    # 3. learning curve -----------------------------------------------------
    sizes, tr_sc, cv_sc = learning_curve(clone(model), train.text, _y(train), groups=train.group,
                                         cv=cv, scoring="f1", train_sizes=np.linspace(0.15, 1.0, 6),
                                         n_jobs=2, shuffle=True, random_state=C.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(7, 4))
    for sc, lab in [(tr_sc, "training F1"), (cv_sc, "cross-validation F1")]:
        ax.plot(sizes, sc.mean(1), "o-", label=lab)
        ax.fill_between(sizes, sc.mean(1) - sc.std(1), sc.mean(1) + sc.std(1), alpha=0.15)
    ax.set_xlabel("training messages"); ax.set_ylabel("F1 (scam)")
    ax.set_title(f"Learning curve - {meta['binary']['model']}")
    ax.legend(); fig.tight_layout(); fig.savefig(C.FIG_DIR / "16_learning_curve.png", dpi=130); plt.close(fig)
    out["learning_curve"] = {"sizes": sizes.tolist(), "train_f1": tr_sc.mean(1).round(4).tolist(),
                             "cv_f1": cv_sc.mean(1).round(4).tolist()}

    # 4. unseen-source test -------------------------------------------------
    full = pd.concat([train, test], ignore_index=True)
    rows = []
    for src in sorted(full.source.unique()):
        tr_s, te_s = full[full.source != src], full[full.source == src]
        if _y(te_s).sum() == 0 or len(te_s) < 30:
            continue
        m = clone(model).fit(tr_s.text, _y(tr_s))
        pred = (m.predict_proba(te_s.text)[:, 1] >= thr).astype(int)
        rows.append({"held_out_source": src, "n": len(te_s), "f1": f1_score(_y(te_s), pred),
                     "scam_recall": recall_score(_y(te_s), pred),
                     "safe_accuracy": float((pred[_y(te_s) == 0] == 0).mean())})
    out["unseen_source"] = rows

    # 5. shuffled labels ----------------------------------------------------
    rng = np.random.default_rng(C.RANDOM_STATE)
    y_shuf = rng.permutation(_y(train))
    out["shuffled_label_cv_roc_auc"] = float(cross_val_score(clone(model), train.text, y_shuf, groups=train.group,
                                                              cv=cv, scoring="roc_auc", n_jobs=2).mean())

    json.dump(out, open(C.REPORTS_DIR / "overfitting_check.json", "w"), indent=2, default=float)
    g = out["fit_gap"]
    print(f"  leakage: test near-copies={out['leakage']['test']['near_copies_ge_0.90']}, "
          f"hard near-copies={out['leakage']['hard']['near_copies_ge_0.90']}, "
          f"shared groups={out['leakage']['test']['group_overlap_with_train']}")
    print(f"  F1 train={g['train_f1']:.3f} cv={g['cv_f1']:.3f} test={g['test_f1']:.3f} hard={g['hard_f1']:.3f}")
    for r in rows:
        print(f"  unseen source {r['held_out_source']:20s} F1={r['f1']:.3f} recall={r['scam_recall']:.3f} "
              f"safe_acc={r['safe_accuracy']:.3f}")
    print(f"  shuffled-label CV ROC-AUC = {out['shuffled_label_cv_roc_auc']:.3f} (chance = 0.5)")
    return out


if __name__ == "__main__":
    run()
