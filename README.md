# 🛡️ ScamShield

**Detecting and Explaining Roman Urdu Scam Messages using Machine Learning and LLMs**
BS(CS)-6B · Introduction to Data Science · Fall 2026

ScamShield reads an SMS / WhatsApp message in English, Roman Urdu, Urdu or a mix, decides
**Scam vs Safe**, predicts the **scam type** (Fake Prize, Fake Govt Scheme, Bank/Wallet Fraud,
Job Scam, Phishing Link, Other), shows **which words drove the decision**, and uses **Gemini** to
explain the result in simple English / Roman Urdu / Urdu with safety advice.
The ML model makes the decision; the LLM only explains it.

> Built on the open-source **Muhafiz AI** project by Saifullah Khan & Amaan
> (https://github.com/saifkhandev/Muhafiz-AI, MIT licence, see `LICENSE_MUHAFIZ_AI.txt`).
> We reused its Pakistani scam datasets and adapted its Roman Urdu text normaliser.
> Everything else was rebuilt to match our proposal.

---

## Quick start

**Windows (easiest)**
1. Double-click **`setup.bat`** once. It installs the libraries and checks the trained models
   (if they can't be used on your computer, it retrains them automatically, ~5 min).
2. Double-click **`run_app.bat`**. The app opens at http://localhost:8501.

**"No module named 'scamshield'" or "some files are missing"?** `app.py` is running without the
`scamshield` folder beside it. Extract the whole zip into a new, empty folder (right-click →
*Extract All*) and run `setup.bat` and `run_app.bat` from there. Don't copy `app.py` out on its own.

**"'LogisticRegression' object has no attribute 'multi_class'"?** A different scikit-learn version is
installed. Run `setup.bat`; it installs the version the models were saved with (1.7.2).

**Any OS / terminal**
```bash
python -m pip install -r requirements.txt
python -m scamshield.check_models      # verifies (or rebuilds) the models
python -m streamlit run app.py
```
Use `py` instead of `python` if Windows doesn't recognise `python`. Python 3.10+ is required.
Always start Streamlit with `python -m streamlit ...` — on Windows the plain `streamlit` command is
often not on PATH.

To retrain everything from the raw data: `python run_all.py` (~5 min on a laptop CPU).

**Gemini explanations (optional):** create `.streamlit/secrets.toml` with this line (free key from
https://aistudio.google.com/apikey), then restart the app:
```toml
GEMINI_API_KEY = "your-key"
```
The file is in `.gitignore`; never share it. Phone, CNIC, account and code numbers are removed before a
message is sent to Gemini, and Gemini only writes the explanation. Without a key the app uses a built-in offline explanation in
all three languages, so the demo works without internet. `GEMINI_MODEL` selects another model.

## Put it online (Streamlit Community Cloud)

1. Create a GitHub repository and upload everything inside this folder, **except `.streamlit/secrets.toml`**.
2. On https://share.streamlit.io choose **Create app**, pick the repository and set the main file to `app.py`.
3. In **Advanced settings** choose Python 3.12 and paste `GEMINI_API_KEY = "your-key"` under **Secrets**.
4. Click **Deploy**.

## The app

| Tab | What it shows |
|---|---|
| Check a message | Left: type / paste a message **or upload a screenshot** (offline OCR, text can be corrected) and pick the explanation language. Right: verdict with probability and scam type, the message with warning words highlighted, why and what to do, and helplines. *Model breakdown & risk signals* opens the words that pushed the model and the most likely scam types. |
| Batch check | Upload a CSV / Excel file (e.g. `test_messages/example_messages.csv`) or run on the held-out / hard test sets: accuracy, confusion matrix, downloadable results. |
| Data | Dataset sizes and the main EDA charts. |
| Model performance | Model comparison, confusion matrices, ROC curves, memorisation checks, UCI baseline. |
| How it works | Pipeline overview and where to report scams. |

**Test messages:** `test_messages/example_messages.csv` (30 new messages, 29/30 correct) and sample
screenshots in `test_messages/screenshots/`. See `test_messages/README.md`.

**Screenshots:** English / Roman Urdu text is read offline with RapidOCR (`scamshield/ocr.py`, models
ship with the package). Urdu-script screenshots can't be read; type the message instead. The extracted text goes to the same
ML model — OCR only reads the message.

## Pipeline (matches the proposal)

| Proposal item | Where |
|---|---|
| Data: UCI SMS Spam + Roman Urdu datasets | `scamshield/build_dataset.py`, `data/` |
| Remove phone numbers, CNIC, account numbers | `scamshield/anonymize.py` |
| Roman Urdu cleaning (nahi / nai / nhi ...) | `scamshield/preprocessing.py` |
| EDA: class distribution, length, top words, word clouds | `scamshield/eda.py` → `reports/figures/01-07` |
| Features: TF-IDF, char n-grams, URL / phone / amount flags, urgency words | `scamshield/features.py` |
| NB, Logistic Regression, Linear SVM, Random Forest, XGBoost (+ ensemble) | `scamshield/train.py` |
| GridSearchCV, 5-fold CV | `scamshield/train.py` |
| Precision, Recall, F1, Confusion matrix, ROC-AUC (recall prioritised) | `scamshield/train.py` → `reports/` |
| Binary, then multi-class scam type | `train_binary()`, `train_type()` |
| LLM explanation in Urdu / English | `scamshield/explain.py` |
| Streamlit web app | `app.py` |
| XLM-RoBERTa / mBERT (if GPU allows) | `notebooks/optional_xlmr_finetune_colab.ipynb` (Colab, not run here) |

## Data

| Source | Rows in file | Used | Why fewer |
|---|--:|--:|---|
| Muhafiz AI Pakistan dataset | 868 | 868 | — |
| Muhafiz AI V4 expansion | 505 | 504 | 1 near-copy |
| Team phishing dataset (`data/raw/team_datasets/phishing_dataset_1000.xlsx`) | 1,000 | 201 | only ~40 distinct sentences, repeated with different numbers / banks / spellings |
| Your collected messages (`data/collected/*.csv`) | 0 so far | — | |

| Split | Messages | |
|---|--:|---|
| Train | 1,258 (+482 spelling variants) | |
| Test | 315 (166 scam / 149 safe) | **held out, never trained or tuned on** |
| Hard / adversarial test | 320 | Muhafiz adversarial 221 + two 50-message evaluation sets; different authors and styles; **never trained on** |
| UCI baseline | 5,574 English | |

All messages are curated / template-generated, not real received messages. Put real ones in
`data/collected/` (format in `data/collected/README.md`) and run `python run_all.py`.

Scam types are mapped from source categories in `scamshield/config.py → CATEGORY_TO_TYPE`.

## Training improvements

* **Soft-voting ensemble** of the tuned Naive Bayes + Logistic Regression + Linear SVM — NB
  generalises best to new writing styles, LR/SVM are most accurate in-distribution; averaging their
  probabilities gets both.
* **Roman Urdu spelling augmentation** (`scamshield/augment.py`) — each Roman Urdu / Mixed training
  message gets one re-spelt copy (nahi→nhi, karein→kren, aap→ap ...). Training set only; copies keep
  the original's group so CV can't leak.
* **Model selection by CV ROC-AUC** (threshold-free), then the threshold is tuned for F2 (recall
  weighted double) on out-of-fold training predictions.
* **Regularisation preferred** — GridSearchCV keeps the most regularised setting within 0.01 CV-F1 of
  the best; word n-grams must appear in ≥ 2 messages.

## Preventing memorisation

1. **Template key** — numbers → `#`, bank / brand names → `<b>`; same key = same group.
2. **Near-duplicate merge** — character-n-gram similarity ≥ 0.90 joins one group (catches *ha / hai / h*).
3. **Cap** — at most 5 messages per group.
4. **Group-aware split and CV** — `StratifiedGroupKFold` for the 80/20 split and inside every
   GridSearchCV / threshold step.
5. **Checks** (`scamshield/overfit_check.py` → `reports/overfitting_check.json`):

| check | result |
|---|---|
| test / hard messages that are near-copies (≥ 0.90) of a training message | **0 / 0** |
| groups shared between train and test | **0** |
| deployed model F1: CV → test | **0.963 → 0.973** |
| trained on shuffled labels, CV ROC-AUC | **0.49** (chance = 0.5) |
| unseen-source test (train without one dataset, test on it) | F1 0.86 – 0.91 |

## Results

### Stage 1 — Scam vs Safe (all models at threshold 0.5)

| model | CV ROC-AUC | CV F1 | test precision | test recall | test F1 | test ROC-AUC | hard-set F1 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **Ensemble (NB+LR+SVM)** — deployed | **0.995** | 0.963 | 0.970 | 0.982 | **0.976** | 0.995 | 0.793 |
| Logistic Regression | 0.993 | 0.960 | 0.963 | 0.946 | 0.954 | 0.994 | 0.718 |
| Linear SVM | 0.992 | 0.958 | 0.969 | 0.940 | 0.954 | 0.995 | 0.725 |
| Naive Bayes | 0.991 | 0.957 | 0.947 | 0.970 | 0.958 | 0.991 | 0.810 |
| XGBoost | 0.982 | 0.932 | 0.936 | 0.970 | 0.953 | 0.987 | 0.702 |
| Random Forest | 0.981 | 0.933 | 0.902 | 0.946 | 0.924 | 0.980 | 0.576 |

Deployed ensemble with the tuned threshold **0.40**:

| | accuracy | precision | recall | F1 | ROC-AUC | missed scams | false alarms |
|---|--:|--:|--:|--:|--:|--:|--:|
| Held-out test (315) | 0.971 | 0.954 | **0.994** | **0.973** | 0.995 | 1 | 8 |
| Hard / adversarial (320) | 0.812 | 0.864 | 0.773 | 0.816 | 0.905 | 39 | 21 |

Test accuracy by language: English 0.967 · Roman Urdu 0.979 · Urdu 0.977 · Mixed 0.963.
Compared with the previous single Linear SVM: hard-set F1 0.743 → **0.816**, recall 0.64 → **0.77**.

### Stage 2 — scam type (macro F1)

Linear SVM is selected by CV (CV 0.871, test 0.812). Per-type test F1: Fake Prize 0.89, Other 0.86,
Bank/Wallet 0.84, Fake Govt Scheme 0.81, Job 0.75, Phishing Link 0.71. Hard-set macro-F1 ≈ 0.52.

### UCI baseline — does an English spam filter catch Pakistani scams? (scam recall)

| trained on ↓ / tested on → | UCI test | ScamShield test | Hard set |
|---|--:|--:|--:|
| UCI (English) | 0.946 | **0.253** | 0.267 |
| ScamShield | 0.329 | 0.952 | 0.599 |
| UCI + ScamShield | 0.940 | 0.982 | 0.680 |

All numbers are regenerated by `python run_all.py` into `reports/` and `models/metadata.json`.

## Project structure

```
ScamShield/
├── app.py                        Streamlit app
├── setup.bat / run_app.bat       Windows: one-time setup / start the app
├── run_all.py                    full pipeline
├── PRESENTATION_GUIDE.md         demo script, key numbers, likely questions
├── scamshield/
│   ├── config.py                 paths, labels, scam-type mapping
│   ├── preprocessing.py          Roman Urdu normaliser, keyword lists, language detection
│   ├── anonymize.py              PII removal
│   ├── build_dataset.py          merge, dedup, near-duplicate grouping, split
│   ├── augment.py                Roman Urdu spelling augmentation
│   ├── features.py               TF-IDF + char n-grams + flags
│   ├── eda.py                    EDA figures
│   ├── train.py                  GridSearchCV for 5 models + ensemble, binary + scam type
│   ├── uci_baseline.py           English-vs-Pakistani comparison
│   ├── overfit_check.py          leakage / memorisation checks
│   ├── predict.py                analyse one message / a batch, word-level explanation
│   ├── explain.py                Gemini explanation + offline fallback (EN / RU / UR)
│   ├── ocr.py                    read message text from screenshots (offline OCR / Gemini)
│   └── check_models.py           verify models on this PC, retrain if needed
├── test_messages/                30 example messages (CSV) + sample screenshots
├── notebooks/
│   ├── ScamShield.ipynb          executed walkthrough of the whole pipeline
│   └── optional_xlmr_finetune_colab.ipynb
├── data/raw/                     UCI, Muhafiz AI and team source files
├── data/collected/               put your own collected messages here
├── data/processed/               generated splits
├── static/                       fonts used by the app (work offline)
├── models/                       trained models + metadata.json
└── reports/                      metrics (CSV/JSON), error analysis, figures/
```

## Limitations

* All training data is curated / template-generated; real collected messages are still needed.
* New scam styles are harder: on the hard set about 1 in 4 scams is still missed.
* Urdu-script *Fake Govt Scheme* scams have only 2 training examples, so their **type** is often
  wrong (e.g. labelled Fake Prize) even though they are correctly flagged as scams.
* Roman Urdu spelling has no standard; normalisation + augmentation cover common variants only.
* The LLM needs internet and a free API key; the offline explanation is template-based.
* Scam patterns change, so the model needs retraining over time.

Report scams in Pakistan: PTA **0800-55055** / complaint.pta.gov.pk · NCCIA cybercrime helpline **1799**.
