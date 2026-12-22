"""Exploratory data analysis: class balance, scam types, languages, message
length, signal prevalence, top words and word clouds. Saves PNGs to
reports/figures/ and a JSON summary to reports/eda_summary.json."""
import json
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config as C
from .features import ScamFlags
from .preprocessing import RomanUrduNormalizer

sns.set_theme(style="whitegrid")
PALETTE = {"Scam": "#d1495b", "Safe": "#2e86ab"}

STOP = set("""a an the to of and or in on for is are be your you yours we our this that it at by with
from as was will have has had not no do does can if but so all any per pm am my me i he she they them
ka ki ke ko se mein main hai hain hy ha aap aapka aapki aapke aapko ap ye yeh wo woh is us ho hoga
kar karein karna liye par pe aur ya bhi tak jo na nahi ne hum""".split())


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=130)
    plt.close(fig)


def top_words(texts, n=15):
    norm = RomanUrduNormalizer()
    cnt = Counter()
    for t in norm.transform(texts):
        cnt.update(w for w in re.findall(r"[a-z]{3,}", t) if w not in STOP and not w.startswith("__"))
    return cnt.most_common(n)


def run(train: pd.DataFrame, uci: pd.DataFrame | None = None):
    df = train.copy()
    df["length"] = df.text.str.len()
    df["words"] = df.text.str.split().str.len()
    summary = {}

    # 1. class balance
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    vc = df.label.value_counts()
    ax[0].bar(vc.index, vc.values, color=[PALETTE[k] for k in vc.index])
    ax[0].set_title("ScamShield training set: Scam vs Safe")
    for i, v in enumerate(vc.values):
        ax[0].text(i, v + 5, str(v), ha="center")
    if uci is not None:
        u = uci.label.value_counts()
        ax[1].bar(["Safe (ham)", "Scam (spam)"], [u.get("Safe", 0), u.get("Scam", 0)],
                  color=[PALETTE["Safe"], PALETTE["Scam"]])
        ax[1].set_title("UCI SMS Spam Collection (English baseline)")
        for i, v in enumerate([u.get("Safe", 0), u.get("Scam", 0)]):
            ax[1].text(i, v + 40, str(v), ha="center")
    _save(fig, "01_class_balance.png")
    summary["class_balance"] = vc.to_dict()

    # 2. scam types
    st = df[df.label == C.SCAM].scam_type.value_counts().reindex(C.SCAM_TYPES).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=st.values, y=st.index, ax=ax, color="#d1495b")
    ax.set_title("Scam messages by type")
    ax.set_xlabel("messages")
    _save(fig, "02_scam_types.png")
    summary["scam_types"] = st.astype(int).to_dict()

    # 3. language x label
    lt = pd.crosstab(df.language, df.label).reindex(C.LANGUAGES).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    lt.plot(kind="bar", ax=ax, color=[PALETTE[c] for c in lt.columns], rot=0)
    ax.set_title("Messages by language")
    _save(fig, "03_language_by_label.png")
    summary["language_by_label"] = lt.astype(int).to_dict()

    # 4. message length
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df, x="length", hue="label", bins=40, ax=ax[0], palette=PALETTE, element="step")
    ax[0].set_title("Message length (characters)")
    sns.boxplot(df, x="label", y="words", ax=ax[1], palette=PALETTE, hue="label", legend=False)
    ax[1].set_title("Words per message")
    _save(fig, "04_message_length.png")
    summary["median_length_chars"] = df.groupby("label").length.median().to_dict()

    # 5. signal prevalence (share of messages with each flag > 0)
    flags = pd.DataFrame(ScamFlags().transform(df.text), columns=ScamFlags.FEATURE_NAMES)
    flags["label"] = df.label.values
    cols = ["has_url", "has_phone", "has_money_amount", "urgency_words", "money_request_words",
            "credential_words", "prize_words", "threat_words", "govt_words", "do_not_share_hint"]
    prev = (flags[cols] > 0).groupby(flags.label).mean().T * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    prev.plot(kind="barh", ax=ax, color=[PALETTE[c] for c in prev.columns])
    ax.set_xlabel("% of messages")
    ax.set_title("How often each scam signal appears")
    _save(fig, "05_signal_prevalence.png")
    summary["signal_prevalence_pct"] = prev.round(1).to_dict()

    # 6. top words
    tw = {lab: top_words(df[df.label == lab].text) for lab in (C.SCAM, C.SAFE)}
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for a, lab in zip(ax, (C.SCAM, C.SAFE)):
        w, c = zip(*tw[lab])
        a.barh(list(w)[::-1], list(c)[::-1], color=PALETTE[lab])
        a.set_title(f"Most common words - {lab}")
    _save(fig, "06_top_words.png")
    summary["top_words"] = {k: dict(v) for k, v in tw.items()}

    # 7. word clouds (Latin script only - wordcloud can't shape Urdu letters)
    try:
        from wordcloud import WordCloud
        norm = RomanUrduNormalizer()
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        for a, lab in zip(ax, (C.SCAM, C.SAFE)):
            words = " ".join(w for t in norm.transform(df[df.label == lab].text)
                             for w in re.findall(r"[a-z]{3,}", t) if w not in STOP)
            wc = WordCloud(width=700, height=450, background_color="white",
                           colormap="Reds" if lab == C.SCAM else "Blues",
                           max_words=80, random_state=C.RANDOM_STATE).generate(words)
            a.imshow(wc, interpolation="bilinear")
            a.axis("off")
            a.set_title(f"Word cloud - {lab}")
        _save(fig, "07_wordclouds.png")
    except ImportError:
        print("wordcloud not installed - skipping word clouds")

    json.dump(summary, open(C.REPORTS_DIR / "eda_summary.json", "w"), indent=2, default=str)
    return summary


if __name__ == "__main__":
    tr = pd.read_csv(C.PROCESSED_DIR / "scamshield_train.csv", keep_default_na=False)
    uci = pd.read_csv(C.PROCESSED_DIR / "uci.csv")
    print(json.dumps(run(tr, uci), indent=2, default=str)[:2000])
