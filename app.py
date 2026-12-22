"""ScamShield - Streamlit app.

Run (Windows / Mac / Linux):   python -m streamlit run app.py
Optional: GEMINI_API_KEY in .streamlit/secrets.toml for AI-written explanations.
Test messages and sample screenshots are in the test_messages/ folder.
"""
import html
import io
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="ScamShield", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")


# ---------------------------------------------------------------------------
# app.py only works with the rest of the project beside it. Say so in plain
# words instead of failing with "No module named 'scamshield'".
def _missing_parts(root):
    names = set(os.listdir(root))          # exact names: Python imports are case-sensitive, even on Windows
    missing = [d for d in ("scamshield", "models", "data", "reports") if d not in names]
    if "scamshield" in names:
        code = ("__init__", "anonymize", "config", "explain", "features", "ocr", "predict", "preprocessing")
        missing += [f"scamshield/{f}.py" for f in code if not (root / "scamshield" / f"{f}.py").exists()]
    return missing


APP_DIR = Path(__file__).resolve().parent
_missing = _missing_parts(APP_DIR)
if _missing:
    st.title("ScamShield can't start: some files are missing")
    st.markdown("These should be in the same folder as `app.py`:")
    st.markdown("\n".join(f"- `{m}`" for m in _missing))
    st.markdown(f"This copy of the app is running from:\n\n`{APP_DIR}`")
    st.markdown("**To fix it**\n"
                "1. Close the black ScamShield window.\n"
                "2. Right-click `ScamShield.zip`, choose **Extract All**, and pick a new, empty folder.\n"
                "3. Open the extracted folder. You should see `app.py` and a folder named `scamshield` side by side.\n"
                "4. Double-click `setup.bat` there, then `run_app.bat`.")
    st.stop()

from scamshield import config as C
from scamshield.explain import explain, explain_offline
from scamshield.ocr import local_available, ocr_local
from scamshield.predict import analyze, analyze_batch, load_models
from scamshield.preprocessing import has_urdu

st.markdown("""
<style>
.block-container {max-width:1280px; margin:0 auto; padding:2.6rem clamp(1rem, 2.5vw, 2rem) 3rem;}
.brand {margin:0 0 .25rem;}
.brand b {display:block; font-size:1.75rem; line-height:1.2; font-weight:750; letter-spacing:-.02em;}
.brand span {color:#475569;}

/* workspace: input on the left, results on the right; stacked on tablets and phones */
.st-key-workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"],
.st-key-workspace > [data-testid="stHorizontalBlock"] {gap:32px;}
@media (max-width:1000px) {
  .st-key-workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"],
  .st-key-workspace > [data-testid="stHorizontalBlock"] {flex-direction:column;}
  .st-key-workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  .st-key-workspace > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width:100%; flex:1 1 auto;}
}

/* tier 1: verdict */
.verdict {color:#fff; border-radius:8px; padding:14px 20px 16px;}
.verdict.scam {background:#991B1B;}
.verdict.safe {background:#15803D;}
.verdict .by {font-size:.875rem; margin-bottom:4px;}
.verdict .row {display:flex; flex-wrap:wrap; align-items:center; gap:6px 14px; margin-bottom:12px;}
.verdict .say {font-size:1.35rem; line-height:1.3; font-weight:700; letter-spacing:-.01em;}
.verdict .pill {background:#fff; border-radius:999px; padding:2px 12px; font-size:.9rem; font-weight:600;}
.verdict.scam .pill {color:#991B1B;}
.verdict.safe .pill {color:#15803D;}
.verdict .pct {margin-left:auto; font-size:1.35rem; line-height:1.3; font-weight:700;}
.verdict .pct small {font-size:.9rem; font-weight:400;}
.verdict .track {height:6px; background:rgba(255,255,255,.28); border-radius:3px; overflow:hidden;}
.verdict .track i {display:block; height:6px; background:#fff;}

/* tier 2: the two core cards */
.st-key-result {gap:20px;}
.st-key-result [data-testid="stMarkdownContainer"] {margin-bottom:0;}
.st-key-result [data-testid="stMarkdownContainer"] > :last-child {margin-bottom:0;}
.st-key-cards [data-testid="stHorizontalBlock"] {gap:20px;}
.st-key-card_msg, .st-key-card_why {gap:10px;}
.st-key-card_why p {margin:0 0 4px;}
.st-key-card_why ul {margin:0 0 12px;}
.st-key-card_why li {margin-top:0; margin-bottom:2px; line-height:1.5;}
.st-key-card_why [data-testid="stElementContainer"]:last-child {margin-top:auto;}
.st-key-card_msg, .st-key-card_why {background:#fff; border:1px solid #E2E8F0; border-radius:8px; padding:20px;}
.card-t {font-weight:700; font-size:1.05rem;}
.msg {line-height:1.7; font-size:1.05rem; overflow-wrap:anywhere;}
.msg mark {background:#FEF08A; color:inherit; padding:1px 3px; border-radius:3px;}
.msg.rtl mark {padding:0 3px; background:linear-gradient(transparent 22%, #FEF08A 22%, #FEF08A 82%, transparent 82%);}
.rtl {direction:rtl; text-align:right; font-family:"Noto Nastaliq", Atkinson, sans-serif !important; line-height:2.5 !important;}
.note {font-size:.875rem; color:#475569;}
.st-key-explain_ur [data-testid="stMarkdownContainer"] {direction:rtl; text-align:right; font-family:"Noto Nastaliq", Atkinson, sans-serif; line-height:2.4;}
.st-key-explain_ur ul {padding:0 1.4rem 0 0 !important;}
.st-key-explain_ur li {line-height:2.2; margin:0 !important; padding:0 .3rem 0 0 !important; text-align:right;}
.help {background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; padding:10px 14px; font-size:.95rem;}
.help div {display:flex; justify-content:space-between; gap:12px;}
.help b {white-space:nowrap;}

/* tier 3: model breakdown */
.words {margin:6px 0 14px;}
.words span {display:inline-block; padding:2px 9px; margin:3px 5px 3px 0; border-radius:4px; font-size:.95rem;}
.words .r {background:#FEF2F2; color:#991B1B;}
.words .g {background:#F0FDF4; color:#166534;}
.words .none {padding-left:0; color:#475569;}
.bar {display:flex; align-items:center; gap:10px; margin:8px 0; color:#475569;}
.bar.top {color:inherit; font-weight:600;}
.bar .lbl {width:9.5em;}
.bar .track {flex:1; background:#F1F5F9; border-radius:4px; height:8px; overflow:hidden;}
.bar .fill {background:#94A3B8; height:8px;}
.bar.top .fill {background:#DC2626;}
.bar .pct {width:2.6em; text-align:right; font-variant-numeric:tabular-nums;}

.empty {border:1px dashed #CBD5E1; border-radius:8px; background:#F8FAFC; min-height:330px; padding:24px;
        display:flex; align-items:center; justify-content:center; text-align:center; color:#475569;}
.empty p {max-width:25rem; margin:0; line-height:1.6;}
.steps {max-width:44rem; padding-left:1.4rem; line-height:1.55;}
.steps li {margin-bottom:.7rem;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def _models():
    m = load_models()
    analyze("Test message")     # models saved with another scikit-learn can load but fail when used
    return m


def _read_json(name):
    p = C.REPORTS_DIR / name
    return json.load(open(p)) if p.exists() else None


def _read_csv(name):
    p = C.REPORTS_DIR / name
    return pd.read_csv(p) if p.exists() else None


def highlight(text, signals):
    out = html.escape(text, quote=False)
    words = sorted({w for k, v in signals.items() for w in v if k != "Contains a phone number"},
                   key=len, reverse=True)
    for w in words:
        w_esc = html.escape(w, quote=False)
        pat = re.escape(w_esc) + "[\u064B-\u0652]*" if has_urdu(w) else r"(?<![\w])" + re.escape(w_esc) + r"(?![\w])"
        out = re.sub(pat, lambda m: f"<mark>{m.group(0)}</mark>", out, flags=re.IGNORECASE)
    return out


def verdict_html(r):
    """Compact summary: verdict, category pill and probability on one row, thin bar underneath."""
    p = r["scam_probability"]
    if r["verdict"] == C.SCAM:
        cls, say, pill = "scam", "This looks like a scam", r["scam_type"]
    elif r["risk"] == "Low":           # just under the threshold
        cls, say, pill = "safe", "Probably safe, but check first", "Some scam-like wording"
    else:
        cls, say, pill = "safe", "This looks safe", ""
    pill = f"<span class='pill'>{html.escape(pill)}</span>" if pill else ""
    return (f"<div class='verdict {cls}'><div class='by'>Decided by our machine learning model</div><div class='row'><span class='say'>{say}</span>{pill}"
            f"<span class='pct'>{p:.0%} <small>scam probability</small></span></div>"
            f"<div class='track'><i style='width:{p:.1%}'></i></div></div>")


def bars(d):
    """Most likely type first (crimson), runners-up in slate."""
    return "".join(f"<div class='bar{' top' if i == 0 else ''}'><span class='lbl'>{html.escape(str(k))}</span>"
                   f"<span class='track'><div class='fill' style='width:{v:.1%}'></div></span>"
                   f"<span class='pct'>{v:.0%}</span></div>" for i, (k, v) in enumerate(d.items()))


def chips(items, cls):
    """Word pills. Terms that still hold a tokenizer tag (e.g. 'ko <code>') are left out."""
    inner = "".join(f"<span class='{cls}'>{html.escape(str(t))}</span>" for t, _ in items
                    if not re.search(r"[<>\[\]_]", str(t)))
    return f"<div class='words'>{inner or '<span class=none>None</span>'}</div>"


def show_explanation(r, lang, key):
    exp_key = (r["text"], lang, bool(key))
    if st.session_state.get("exp_key") != exp_key:
        with st.spinner("Writing explanation..."):
            exp, source = explain(r, lang, api_key=key or None)
        st.session_state.exp, st.session_state.exp_key, st.session_state.exp_source = exp, exp_key, source
    text = st.session_state.exp
    if st.session_state.exp_source == "gemini":
        view = st.segmented_control("Explanation by", ["Gemini", "Without Gemini"], default="Gemini",
                                    key="exp_view", label_visibility="collapsed")
        if view == "Without Gemini":
            text, by = explain_offline(r, lang), "Written by the app's own rules. No AI was used."
        else:
            by = "Written by Gemini from our model's result. Gemini can't change the result."
    else:
        by = ("Gemini isn't available right now. " if key else "") + "Written by the app's own rules. No AI was used."
    st.markdown(f"<div class='note'>{by}</div>", unsafe_allow_html=True)
    with st.container(key="explain_ur" if lang == "Urdu" else "explain"):
        st.markdown(text)


def show_result(r, lang, key):
    is_scam = r["verdict"] == C.SCAM
    st.markdown(verdict_html(r), unsafe_allow_html=True)
    with st.container(key="cards"):
        card_a, card_b = st.columns(2, gap="small")
    with card_a, st.container(key="card_msg", height="stretch"):
        rtl = " rtl" if r["language"] == "Urdu" else ""
        marked = highlight(r["text"], r["signals"])
        note = "Highlighted words are common in scams." if "<mark>" in marked else "No common scam words found."
        st.markdown("<div class='card-t'>Your message</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='msg{rtl}'>{marked}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='note'>{note}</div>", unsafe_allow_html=True)
    with card_b, st.container(key="card_why", height="stretch"):
        st.markdown("<div class='card-t'>Why, and what to do</div>", unsafe_allow_html=True)
        show_explanation(r, lang, key)
        st.markdown("<div class='help'><div><span>PTA helpline</span><b>0800-55055</b></div>"
                    "<div><span>NCCIA cybercrime</span><b>1799</b></div></div>", unsafe_allow_html=True)
    with st.expander("What our model found", expanded=True):
        words, types = st.columns(2, gap="medium")
        with words:
            st.markdown("**Words that pushed towards scam**" + chips(r["terms_towards_scam"], "r"),
                        unsafe_allow_html=True)
            st.markdown("**Words that pushed towards safe**" + chips(r["terms_towards_safe"], "g"),
                        unsafe_allow_html=True)
        with types:
            st.markdown("**Most likely scam types**")
            if is_scam:
                st.markdown(bars(dict(list(r["type_probabilities"].items())[:4])), unsafe_allow_html=True)
            else:
                st.markdown("<div class='note'>Only estimated when a message is flagged as a scam.</div>",
                            unsafe_allow_html=True)


try:
    _, _, _, META = _models()
except Exception as e:
    st.title("ScamShield needs setup on this computer")
    st.markdown("The trained models don't work with the scikit-learn version installed here.\n"
                "1. Close the black ScamShield window.\n"
                "2. Double-click `setup.bat` and wait until it says **Setup finished**.\n"
                "3. Double-click `run_app.bat`.\n\n"
                "Not on Windows? Run `python -m pip install -r requirements.txt`, then start the app again.")
    st.caption(f"Details: {type(e).__name__}: {e}")
    st.stop()
B, T = META["binary"], META["type"]


def gemini_key():
    """GEMINI_API_KEY from .streamlit/secrets.toml (or the environment). '' means offline explanations."""
    key = ""
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception as e:             # no secrets file, or it isn't valid TOML
        if (APP_DIR / ".streamlit" / "secrets.toml").exists():
            print(f"secrets.toml could not be read ({type(e).__name__}), using offline explanations.")
    return str(key or os.getenv("GEMINI_API_KEY", "")).strip()


key = gemini_key()

st.markdown("<div class='brand'><b>ScamShield</b>"
            "<span>Check a suspicious message in English, Roman Urdu or Urdu</span></div>", unsafe_allow_html=True)

tab_check, tab_batch, tab_data, tab_model, tab_how = st.tabs(
    ["Check a message", "Batch check", "Data", "Model performance", "How it works"])

# ===========================================================================
with tab_check, st.container(key="workspace"):
    left, right = st.columns([2, 3], gap="medium")
    with left:
        mode = st.segmented_control("Input", ["Type or paste", "Upload screenshot"], default="Type or paste",
                                    label_visibility="collapsed")
        text = ""
        if mode == "Upload screenshot":
            up = st.file_uploader("Screenshot of an SMS or WhatsApp message", type=["png", "jpg", "jpeg", "webp"])
            if up is not None:
                data = up.getvalue()
                sig = (up.name, len(data))
                if st.session_state.get("ocr_sig") != sig:
                    # always read on this computer: a screenshot can't be anonymised, so it is never sent to Gemini
                    eng = "local" if local_available() else "none"
                    with st.spinner("Reading text from the screenshot..."):
                        txt = ocr_local(data) if eng == "local" else ""
                    st.session_state.ocr_sig, st.session_state.ocr_eng = sig, eng
                    st.session_state.ocr_text = txt
                if st.session_state.ocr_eng == "none":
                    st.warning("No OCR engine available. Install it with  `pip install rapidocr onnxruntime`.")
                elif not st.session_state.ocr_text:
                    st.warning("No text found. Urdu-script screenshots can't be read yet, "
                               "so type or paste the message instead.")
                c1, c2 = st.columns([1, 2], gap="small")
                c1.image(data, width="stretch")
                with c2:
                    text = st.text_area("Text found (you can correct it)", key="ocr_text", height=180)
                    st.caption("Read with offline OCR")
        else:
            text = st.text_area("Message", key="msg", height=170,
                                placeholder="Paste an SMS or WhatsApp message here...")

        lang = st.radio("Explanation language", ["English", "Roman Urdu", "Urdu"], index=1, horizontal=True)

        # Always clickable: a disabled button stays grey after pasting until the user clicks elsewhere.
        if st.button("Analyze", type="primary", width="stretch"):
            if text.strip():
                with st.spinner("Analyzing..."):
                    st.session_state.last = analyze(text.strip())
                if key and st.session_state.get("exp_source") == "offline":
                    st.session_state.exp_key = None          # Gemini failed last time: try it again
            else:
                st.warning("Paste a message or upload a screenshot first.")
    with right:
        r = st.session_state.get("last")
        if r and r["text"] == text.strip():
            with st.container(key="result"):
                show_result(r, lang, key)
        else:
            st.markdown("<div class='empty'><p>Paste a message or upload a screenshot on the left to inspect "
                        "scam signals and safety guidance.</p></div>", unsafe_allow_html=True)

# ===========================================================================
with tab_batch:
    src = st.segmented_control("Source", ["Upload file", "Held-out test set", "Hard test set"],
                               default="Upload file", label_visibility="collapsed")
    df_in, text_col = None, "text"
    if src == "Held-out test set":
        df_in = pd.read_csv(C.PROCESSED_DIR / "scamshield_test.csv", keep_default_na=False)
    elif src == "Hard test set":
        df_in = pd.read_csv(C.PROCESSED_DIR / "scamshield_hard_test.csv", keep_default_na=False)
    else:
        up = st.file_uploader("CSV or Excel file of messages (e.g. test_messages/example_messages.csv)",
                              type=["csv", "xlsx"])
        if up is not None:
            try:
                df_in = pd.read_excel(up) if up.name.lower().endswith("xlsx") else pd.read_csv(up, keep_default_na=False)
            except Exception:
                st.error("This file can't be read. Save it as .xlsx or as CSV UTF-8, then upload it again.")
            if df_in is not None and len(df_in):
                text_col = st.selectbox("Message column", list(df_in.columns),
                                        index=next((i for i, c in enumerate(df_in.columns)
                                                    if str(c).lower() in ("text", "message", "sms", "raw_text")), 0))
            elif df_in is not None:
                st.warning("This file has no messages in it.")

    if df_in is not None and len(df_in):
        batch_id = (src, up.file_id if src not in ("Held-out test set", "Hard test set") else "", text_col)
        if st.button(f"Check {len(df_in)} messages", type="primary"):
            with st.spinner("Classifying..."):
                res = pd.DataFrame(analyze_batch(df_in[text_col].astype(str).tolist()))
            lab_col = next((c for c in df_in.columns if str(c).strip().lower() in ("label", "labels", "class")), None)
            if lab_col is not None:
                norm = {"1": C.SCAM, "scam": C.SCAM, "spam": C.SCAM, "0": C.SAFE, "safe": C.SAFE, "ham": C.SAFE}
                res.insert(1, "true_label", df_in[lab_col].astype(str).str.strip().str.lower()
                           .str.replace(r"\.0$", "", regex=True).map(norm).fillna("?").values)
            st.session_state.batch, st.session_state.batch_id = res, batch_id
        # only show results that belong to the messages selected above
        res = st.session_state.get("batch") if st.session_state.get("batch_id") == batch_id else None
        if res is not None:
            n_scam = int((res.verdict == C.SCAM).sum())
            m = st.columns(4)
            m[0].metric("Messages", len(res))
            m[1].metric("Scam", n_scam)
            m[2].metric("Safe", len(res) - n_scam)
            if "true_label" in res.columns:
                ok = res.true_label.isin([C.SCAM, C.SAFE])
                y, pr = res.true_label[ok] == C.SCAM, res.verdict[ok] == C.SCAM
                m[3].metric("Accuracy", f"{(y == pr).mean():.1%}")
                st.dataframe(pd.DataFrame([[int((~y & ~pr).sum()), int((~y & pr).sum())],
                                           [int((y & ~pr).sum()), int((y & pr).sum())]],
                                          index=["actual Safe", "actual Scam"],
                                          columns=["predicted Safe", "predicted Scam"]), width=420)
            st.dataframe(res, hide_index=True, width="stretch",
                         column_config={"scam_probability": st.column_config.ProgressColumn(
                             "scam probability", min_value=0, max_value=1, format="%.2f")})
            buf = io.StringIO()
            res.to_csv(buf, index=False)
            st.download_button("Download results", buf.getvalue(), "scamshield_results.csv", "text/csv")

# ===========================================================================
with tab_data:
    ds = _read_json("dataset_summary.json") or {}
    if ds:
        c = st.columns(4)
        c[0].metric("Messages", ds.get("pool_used"))
        c[1].metric("Training", ds.get("train"))
        c[2].metric("Test", ds.get("test"))
        c[3].metric("Hard test", ds.get("hard_test"))
    figs = ["01_class_balance.png", "02_scam_types.png", "03_language_by_label.png", "05_signal_prevalence.png",
            "06_top_words.png", "07_wordclouds.png"]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, f in zip(cols, figs[i:i + 2]):
            if (C.FIG_DIR / f).exists():
                col.image(str(C.FIG_DIR / f), width="stretch")

# ===========================================================================
with tab_model:
    st.markdown(f"**Deployed model:** {B['model']} · **Scam type model:** {T['model']}")
    c = st.columns(5)
    for col, (k, lab) in zip(c, [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                                 ("f1", "F1"), ("roc_auc", "ROC-AUC")]):
        col.metric(lab, f"{B['test'][k]:.3f}")
        col.caption(f"hard set: {B['hard_test'][k]:.3f}")
    bc = _read_csv("binary_model_comparison.csv")
    if bc is not None:
        st.dataframe(bc[["model", "cv_roc_auc", "cv_f1", "test_precision", "test_recall", "test_f1", "hard_f1"]]
                     .round(3), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    for col, f in zip([c1, c2, c1, c2], ["08_binary_model_comparison.png", "10_binary_confusion_matrix.png",
                                         "09_roc_curves.png", "13_type_confusion_matrix.png"]):
        if (C.FIG_DIR / f).exists():
            col.image(str(C.FIG_DIR / f), width="stretch")
    oc = _read_json("overfitting_check.json")
    if oc:
        st.markdown("**Memorisation checks**")
        c = st.columns(3)
        c[0].metric("Test messages copied from training", oc["leakage"]["test"]["near_copies_ge_0.90"])
        c[1].metric("CV F1 → test F1", f"{oc['fit_gap']['cv_f1']:.3f} → {oc['fit_gap']['test_f1']:.3f}")
        c[2].metric("Shuffled-label AUC (chance 0.50)", f"{oc.get('shuffled_label_cv_roc_auc', float('nan')):.2f}")
    if (C.FIG_DIR / "14_uci_baseline_recall.png").exists():
        st.image(str(C.FIG_DIR / "14_uci_baseline_recall.png"), width=760)

# ===========================================================================
with tab_how:
    st.markdown("""
<ol class='steps'>
 <li><b>Data.</b> Muhafiz AI messages and the team phishing set, plus the English UCI set as a baseline.</li>
 <li><b>Clean.</b> Remove personal numbers and make Roman Urdu spelling consistent.</li>
 <li><b>De-duplicate.</b> Group near-copies so the model can't memorise them.</li>
 <li><b>Split.</b> Keep each group in either training or test, with a separate hard set.</li>
 <li><b>Features.</b> Words, pieces of words, and flags for links, phone numbers and urgency.</li>
 <li><b>Models.</b> Compare Naive Bayes, Logistic Regression, SVM, Random Forest, XGBoost and an ensemble with 5-fold GridSearchCV.</li>
 <li><b>Decide.</b> A message counts as a scam from THRESHOLD scam probability. Scams then get a type.</li>
 <li><b>Explain.</b> Describe the result in English, Roman Urdu or Urdu.</li>
</ol>""".replace("THRESHOLD", f"{B['threshold']:.0%}"), unsafe_allow_html=True)
    st.markdown("Report scams: PTA **0800-55055** or the NCCIA cybercrime helpline **1799**")
