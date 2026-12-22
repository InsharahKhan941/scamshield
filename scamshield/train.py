"""Model training, tuning and evaluation (proposal objectives 4-5).

Stage 1 - binary: Scam vs Safe
Stage 2 - multi-class: scam type (only for messages that are scams)

For each stage the five algorithms from the proposal are tuned with
GridSearchCV (5-fold stratified, group-aware CV) on the training set only. The test set and
the held-out hard set are touched once, after tuning.

Binary model selection uses F1 of the Scam class; the decision threshold is
then tuned on out-of-fold training predictions for F2 (recall counts twice as
much as precision - missing a scam is worse than a false alarm): the highest
threshold whose F2 is within 0.005 of the best is used.
"""
import json
import tempfile
import time
import warnings

import joblib
import sklearn
import xgboost
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from . import config as C
from .augment import augment
from .features import make_features

warnings.filterwarnings("ignore", category=UserWarning)
N_JOBS = 2


def model_zoo(multiclass=False):
    """(estimator, param_grid, simplicity) per algorithm. `simplicity` names the
    parameter that controls model complexity and whether a LOWER (-1) or HIGHER
    (+1) value means a simpler, more regularised model. Grids are small so the
    whole search runs on a laptop / free Colab CPU in a few minutes."""
    cw = "balanced"
    return {
        "Naive Bayes": (MultinomialNB(), {"clf__alpha": [0.05, 0.1, 0.3, 1.0]}, ("clf__alpha", +1)),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight=cw, solver="liblinear" if not multiclass else "lbfgs"),
            {"clf__C": [0.25, 1, 4, 16]}, ("clf__C", -1)),
        "Linear SVM": (
            CalibratedClassifierCV(LinearSVC(class_weight=cw), cv=3),
            {"clf__estimator__C": [0.03, 0.1, 0.5, 2]}, ("clf__estimator__C", -1)),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced_subsample",
                                   random_state=C.RANDOM_STATE, n_jobs=1),
            {"clf__min_samples_leaf": [1, 3, 8]}, ("clf__min_samples_leaf", +1)),
        "XGBoost": (
            XGBClassifier(n_estimators=200, learning_rate=0.2, subsample=0.8, colsample_bytree=0.5,
                          tree_method="hist", eval_metric="logloss", random_state=C.RANDOM_STATE,
                          n_jobs=1, verbosity=0),
            {"clf__max_depth": [3, 6]}, ("clf__max_depth", -1)),
    }


TOLERANCE = 0.01   # "simplest model within 0.01 CV-F1 of the best"


def simplest_within_tolerance(param, direction, key="mean_test_score"):
    """GridSearchCV refit rule against overfitting: instead of the single best
    CV score (which tends to favour weak regularisation that memorises the
    training set), take the most regularised setting whose CV score is within
    TOLERANCE of the best."""
    def refit(cv_results):
        scores = np.asarray(cv_results[key])
        ok = np.where(scores >= scores.max() - TOLERANCE)[0]
        vals = np.array([cv_results["params"][i][param] for i in ok], dtype=float)
        return int(ok[np.argmax(vals * direction)])
    return refit


ENSEMBLE = "Ensemble (NB+LR+SVM)"


def make_ensemble(fitted_pipes):
    """Soft-voting ensemble of the three tuned linear/probabilistic models:
    averages their scam probabilities. NB generalises well to new styles, LR/SVM
    are the most accurate in-distribution; averaging combines both."""
    members = [(k, clone(fitted_pipes[n].named_steps["clf"]))
               for k, n in [("nb", "Naive Bayes"), ("lr", "Logistic Regression"), ("svm", "Linear SVM")]]
    return Pipeline([("features", make_features()), ("clf", VotingClassifier(members, voting="soft"))])


def _pipe(est, cache):
    return Pipeline([("features", make_features()), ("clf", est)], memory=cache)


def _scores_binary(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred), "f2": fbeta_score(y, pred, beta=2),
        "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
        "false_negatives": int(((pred == 0) & (y == 1)).sum()),
        "false_positives": int(((pred == 1) & (y == 0)).sum()),
    }


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=130)
    plt.close(fig)


def tune_threshold(y, p):
    grid = np.round(np.arange(0.10, 0.81, 0.01), 2)
    f2 = np.array([fbeta_score(y, (p >= t).astype(int), beta=2) for t in grid])
    # F2 is often flat over a wide range; take the HIGHEST threshold whose F2 is
    # within 0.005 of the best, so we don't buy a tiny F2 gain with many false alarms.
    best = float(grid[np.where(f2 >= f2.max() - 0.005)[0].max()])
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, fn in [("precision", precision_score), ("recall", recall_score), ("F1", f1_score)]:
        ax.plot(grid, [fn(y, (p >= t).astype(int), zero_division=0) for t in grid], label=name)
    ax.plot(grid, f2, label="F2 (recall-weighted)", lw=2.5)
    ax.axvline(best, ls="--", c="k")
    ax.set_xlabel("decision threshold on P(scam)")
    ax.set_title(f"Threshold tuning (out-of-fold, training set) -> {best:.2f}")
    ax.legend()
    _save(fig, "11_threshold_tuning.png")
    return best


# ---------------------------------------------------------------------------
def train_binary(train, test, hard):
    y_tr = (train.label == C.SCAM).astype(int).values
    y_te = (test.label == C.SCAM).astype(int).values
    y_hd = (hard.label == C.SCAM).astype(int).values
    # group-aware CV: near-identical template messages stay in the same fold
    cv = StratifiedGroupKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    g_tr = train.group.values
    rows, fitted = [], {}
    with tempfile.TemporaryDirectory() as cache:
        for name, (est, grid, simp) in model_zoo().items():
            t0 = time.time()
            gs = GridSearchCV(_pipe(est, cache), grid, scoring={"f1": "f1", "roc_auc": "roc_auc"}, cv=cv,
                              n_jobs=N_JOBS, refit=simplest_within_tolerance(*simp, key="mean_test_f1"))
            gs.fit(train.text, y_tr, groups=g_tr)
            p_te = gs.predict_proba(test.text)[:, 1]
            p_hd = gs.predict_proba(hard.text)[:, 1]
            cv_f1 = gs.cv_results_["mean_test_f1"][gs.best_index_]
            cv_auc = gs.cv_results_["mean_test_roc_auc"][gs.best_index_]
            train_f1 = f1_score(y_tr, gs.predict(train.text))
            r = {"model": name, "cv_roc_auc": cv_auc, "cv_f1": cv_f1, "train_f1": train_f1,
                 "best_params": gs.best_params_, "train_seconds": round(time.time() - t0, 1)}
            r.update({f"test_{k}": v for k, v in _scores_binary(y_te, p_te, 0.5).items()})
            r.update({f"hard_{k}": v for k, v in _scores_binary(y_hd, p_hd, 0.5).items()})
            rows.append(r)
            fitted[name] = (gs.best_estimator_, p_te, p_hd)
            print(f"  [binary] {name:22s} cv_auc={cv_auc:.4f} cv_f1={cv_f1:.3f}  test_f1={r['test_f1']:.3f}  "
                  f"hard_f1={r['hard_f1']:.3f}  ({r['train_seconds']}s)")

        # 6th candidate: soft-voting ensemble of the tuned NB + LR + SVM
        t0 = time.time()
        ens = make_ensemble({k: v[0] for k, v in fitted.items()})
        cvr = cross_validate(ens, train.text, y_tr, groups=g_tr, cv=cv, n_jobs=N_JOBS,
                             scoring={"f1": "f1", "roc_auc": "roc_auc"})
        ens.fit(train.text, y_tr)
        p_te, p_hd = ens.predict_proba(test.text)[:, 1], ens.predict_proba(hard.text)[:, 1]
        r = {"model": ENSEMBLE, "cv_roc_auc": cvr["test_roc_auc"].mean(), "cv_f1": cvr["test_f1"].mean(),
             "train_f1": f1_score(y_tr, ens.predict(train.text)), "best_params": "soft vote of tuned NB, LR, SVM",
             "train_seconds": round(time.time() - t0, 1)}
        r.update({f"test_{k}": v for k, v in _scores_binary(y_te, p_te, 0.5).items()})
        r.update({f"hard_{k}": v for k, v in _scores_binary(y_hd, p_hd, 0.5).items()})
        rows.append(r)
        fitted[ENSEMBLE] = (ens, p_te, p_hd)
        print(f"  [binary] {ENSEMBLE:22s} cv_auc={r['cv_roc_auc']:.4f} cv_f1={r['cv_f1']:.3f}  "
              f"test_f1={r['test_f1']:.3f}  hard_f1={r['hard_f1']:.3f}  ({r['train_seconds']}s)")

        # model selection: cross-validated ROC-AUC (threshold-free; the threshold
        # is tuned separately below, so F1 at 0.5 is not the operating point)
        res = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
        best_name = res.iloc[0]["model"]
        best_model = fitted[best_name][0]
        if hasattr(best_model, "memory"):
            best_model.memory = None

        # threshold from out-of-fold predictions on TRAIN only
        oof = cross_val_predict(best_model, train.text, y_tr, cv=cv, groups=g_tr,
                                method="predict_proba", n_jobs=N_JOBS)[:, 1]
    thr = tune_threshold(y_tr, oof)

    _, p_te, p_hd = fitted[best_name]
    final = {"model": best_name, "threshold": thr,
             "test": _scores_binary(y_te, p_te, thr), "hard_test": _scores_binary(y_hd, p_hd, thr),
             "test_at_0.5": _scores_binary(y_te, p_te, 0.5)}

    # --- figures -----------------------------------------------------------
    show = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
    m = res.set_index("model")[show].rename(columns=lambda c: c.replace("test_", ""))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    m.plot(kind="bar", ax=ax, rot=0, ylim=(max(0, m.values.min() - 0.05), 1.0))
    ax.set_xticklabels([t.get_text().replace(" (", "\n(") for t in ax.get_xticklabels()], fontsize=9)
    ax.set_title("Scam vs Safe - model comparison on the test set (threshold 0.5)")
    ax.legend(loc="lower right", ncol=5, fontsize=8)
    _save(fig, "08_binary_model_comparison.png")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, (_, p, _) in fitted.items():
        RocCurveDisplay.from_predictions(y_te, p, name=name, ax=ax)
    ax.set_title("ROC curves - test set")
    _save(fig, "09_roc_curves.png")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, (y, p, ttl) in zip(ax, [(y_te, p_te, "Test set"), (y_hd, p_hd, "Hard / adversarial set")]):
        ConfusionMatrixDisplay(confusion_matrix(y, (p >= thr).astype(int)),
                               display_labels=["Safe", "Scam"]).plot(ax=a, cmap="Reds", colorbar=False)
        a.set_title(f"{best_name} - {ttl}\n(threshold {thr:.2f})")
    _save(fig, "10_binary_confusion_matrix.png")

    # per-language recall/accuracy on test
    lang = test.assign(y=y_te, pred=(p_te >= thr).astype(int))
    final["test_by_language"] = {
        l: {"n": int(len(g)), "accuracy": float((g.y == g.pred).mean()),
            "scam_recall": float(g[g.y == 1].pred.mean()) if (g.y == 1).any() else None}
        for l, g in lang.groupby("language")}

    # error analysis file
    err = test.assign(p_scam=p_te.round(3), pred=np.where(p_te >= thr, C.SCAM, C.SAFE))
    err[err.pred != err.label].to_csv(C.REPORTS_DIR / "binary_errors_test.csv", index=False)
    err = hard.assign(p_scam=p_hd.round(3), pred=np.where(p_hd >= thr, C.SCAM, C.SAFE))
    err[err.pred != err.label].to_csv(C.REPORTS_DIR / "binary_errors_hard.csv", index=False)

    res.to_csv(C.REPORTS_DIR / "binary_model_comparison.csv", index=False)
    return best_model, final, res


# ---------------------------------------------------------------------------
def train_type(train, test, hard):
    tr = train[train.label == C.SCAM]
    te = test[test.label == C.SCAM]
    hd = hard[hard.label == C.SCAM]
    le = LabelEncoder().fit(C.SCAM_TYPES)
    y_tr, y_te, y_hd = le.transform(tr.scam_type), le.transform(te.scam_type), le.transform(hd.scam_type)
    cv = StratifiedGroupKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    rows, fitted = [], {}
    with tempfile.TemporaryDirectory() as cache:
        for name, (est, grid, simp) in model_zoo(multiclass=True).items():
            if name == "XGBoost":
                est.set_params(eval_metric="mlogloss")
            t0 = time.time()
            gs = GridSearchCV(_pipe(est, cache), grid, scoring="f1_macro", cv=cv, n_jobs=N_JOBS,
                              refit=simplest_within_tolerance(*simp))
            gs.fit(tr.text, y_tr, groups=tr.group.values)
            pte, phd = gs.predict(te.text), gs.predict(hd.text)
            r = {"model": name, "cv_f1_macro": gs.cv_results_["mean_test_score"][gs.best_index_],
                 "best_params": gs.best_params_,
                 "test_accuracy": accuracy_score(y_te, pte), "test_f1_macro": f1_score(y_te, pte, average="macro"),
                 "hard_accuracy": accuracy_score(y_hd, phd), "hard_f1_macro": f1_score(y_hd, phd, average="macro"),
                 "train_seconds": round(time.time() - t0, 1)}
            rows.append(r)
            fitted[name] = (gs.best_estimator_, pte, phd)
            print(f"  [type]   {name:22s} cv_f1m={r['cv_f1_macro']:.3f}  test_f1m={r['test_f1_macro']:.3f}  "
                  f"hard_f1m={r['hard_f1_macro']:.3f}  ({r['train_seconds']}s)")
        t0 = time.time()
        ens = make_ensemble({k: v[0] for k, v in fitted.items()})
        cvs = cross_validate(ens, tr.text, y_tr, groups=tr.group.values, cv=cv, n_jobs=N_JOBS, scoring="f1_macro")
        ens.fit(tr.text, y_tr)
        pte, phd = ens.predict(te.text), ens.predict(hd.text)
        r = {"model": ENSEMBLE, "cv_f1_macro": cvs["test_score"].mean(), "best_params": "soft vote",
             "test_accuracy": accuracy_score(y_te, pte), "test_f1_macro": f1_score(y_te, pte, average="macro"),
             "hard_accuracy": accuracy_score(y_hd, phd), "hard_f1_macro": f1_score(y_hd, phd, average="macro"),
             "train_seconds": round(time.time() - t0, 1)}
        rows.append(r)
        fitted[ENSEMBLE] = (ens, pte, phd)
        print(f"  [type]   {ENSEMBLE:22s} cv_f1m={r['cv_f1_macro']:.3f}  test_f1m={r['test_f1_macro']:.3f}  "
              f"hard_f1m={r['hard_f1_macro']:.3f}  ({r['train_seconds']}s)")
    res = pd.DataFrame(rows).sort_values("cv_f1_macro", ascending=False)
    best_name = res.iloc[0]["model"]
    best, pte, phd = fitted[best_name]
    if hasattr(best, "memory"):
        best.memory = None

    m = res.set_index("model")[["test_accuracy", "test_f1_macro", "hard_accuracy", "hard_f1_macro"]]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    m.plot(kind="bar", ax=ax, rot=0, ylim=(0, 1))
    ax.set_xticklabels([t.get_text().replace(" (", "\n(") for t in ax.get_xticklabels()], fontsize=9)
    ax.set_title("Scam-type classifier - model comparison")
    ax.legend(loc="lower right", ncol=4, fontsize=8)
    _save(fig, "12_type_model_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 6.5))
    cm = confusion_matrix(y_te, pte, labels=range(len(le.classes_)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(f"Scam type - {best_name} - test set")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _save(fig, "13_type_confusion_matrix.png")

    final = {"model": best_name, "classes": list(le.classes_),
             "test_report": classification_report(y_te, pte, labels=range(len(le.classes_)),
                                                  target_names=le.classes_, output_dict=True, zero_division=0),
             "hard_accuracy": accuracy_score(y_hd, phd), "hard_f1_macro": f1_score(y_hd, phd, average="macro")}
    res.to_csv(C.REPORTS_DIR / "type_model_comparison.csv", index=False)
    return best, le, final, res


def run():
    C.MODELS_DIR.mkdir(exist_ok=True)
    rd = lambda f: pd.read_csv(C.PROCESSED_DIR / f, keep_default_na=False)
    train, test, hard = rd("scamshield_train.csv"), rd("scamshield_test.csv"), rd("scamshield_hard_test.csv")
    # Roman Urdu spelling augmentation - TRAINING SET ONLY (variants share their
    # original's group, so CV folds never separate a message from its variant)
    train_aug = augment(train)
    print(f"train={len(train)} (+{len(train_aug) - len(train)} spelling variants) test={len(test)} hard={len(hard)}")
    bin_model, bin_final, bin_res = train_binary(train_aug, test, hard)
    type_model, le, type_final, type_res = train_type(train_aug, test, hard)

    joblib.dump(bin_model, C.MODELS_DIR / "binary_model.joblib", compress=3)
    joblib.dump({"model": type_model, "label_encoder": le}, C.MODELS_DIR / "type_model.joblib", compress=3)
    meta = {"binary": bin_final, "type": type_final,
            "trained_on": {"train": len(train), "augmented_variants": len(train_aug) - len(train),
                           "test": len(test), "hard_test": len(hard)},
            "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
            "trained_at": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(meta, open(C.MODELS_DIR / "metadata.json", "w"), indent=2, default=float)
    print("\nBest binary:", bin_final["model"], "threshold", bin_final["threshold"])
    print(json.dumps({k: round(v, 3) for k, v in bin_final["test"].items()}, indent=1))
    print("Hard set:", json.dumps({k: round(v, 3) for k, v in bin_final["hard_test"].items()}))
    print("Best type model:", type_final["model"])
    return meta


if __name__ == "__main__":
    run()
