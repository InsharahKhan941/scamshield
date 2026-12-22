# ScamShield — presentation guide

## Before you present
1. Run `setup.bat` once on the presentation laptop (needs internet for the install).
2. Start the app with `run_app.bat` and leave it open. It works offline after setup.
3. Optional: put your Gemini key in `.streamlit/secrets.toml` (see README) and test one message. If the venue's internet is
   unreliable, skip it — the offline explanation works in all three languages.
4. Keep `notebooks/ScamShield.ipynb` open in a second window as a backup (all outputs are saved).

## Demo flow (about 5 minutes)
1. **Problem** — scams in Roman Urdu / Urdu; English spam filters miss them.
   *Model performance → Baseline:* a model trained on the English UCI dataset catches only
   **25%** of our Pakistani scams.
2. **Live check** (*Check a message*). Copy messages from `test_messages/example_messages.csv`:
   - BISP scam (row 4) → Scam, *Fake Govt Scheme*, 99%. Point at the highlighted words and the
     "words that pushed towards scam" (fee, CNIC, government scheme name): open *Model breakdown &
     risk signals* under the cards.
   - JazzCash OTP (row 19) → Safe. "Do not share" pushes towards safe: real banks warn you,
     scammers don't.
   - An Urdu-script scam (row 10) → switch *Explanation language* (above Analyze) to Urdu.
   - **Screenshot:** switch to *Upload screenshot* and upload one of the images in
     `test_messages/screenshots/`. The text is read offline, you can correct it, then Analyze.
3. **Proof it generalises** (*Batch check*): upload `test_messages/example_messages.csv`
   (30 new messages the model never saw) → 96.7% (it misses one: a "relative from a new number" money
   request, which is a known weak spot). Then the **held-out test set** → 97.1%, and the **hard set** → about 81%.
4. **Data science** (*Data & EDA*, *Model performance*): 6 models compared with GridSearchCV and
   5-fold CV; the ensemble wins; leakage checks.

## Key numbers
| | value |
|---|---|
| Messages used / train / test / hard | 1,573 / 1,258 / 315 / 320 |
| Deployed model | Soft-voting ensemble (Naive Bayes + Logistic Regression + Linear SVM), threshold 0.40 |
| Test: accuracy / precision / recall / F1 / ROC-AUC | 0.971 / 0.954 / 0.994 / 0.973 / 0.995 |
| Hard set: recall / F1 | 0.773 / 0.816 |
| Scam-type macro F1 (test) | 0.81 |
| UCI-only model's recall on our scams | 0.25 |
| Shuffled-label AUC (leakage check) | 0.49 (chance) |

## Likely questions
**Why is recall more important than precision?** A missed scam can cost someone their savings; a
false alarm only asks them to double-check. So the threshold is tuned for F2 (recall counts double).

**Isn't 97% too good — is it memorising?** Messages that differ only in numbers or bank names,
or are ≥ 90% similar, are grouped and never split between train and test. No test message is a
near-copy of a training message, cross-validation and test agree (0.963 vs 0.973), and with shuffled
labels the model scores 0.49 AUC (chance). The hard set (different authors) gives the realistic
lower number, 0.82.

**Why did the 1,000-message dataset shrink to 201?** It contains about 40 different sentences
repeated with different numbers and banks. Keeping all copies would let the model memorise them and
inflate the test score.

**Why an ensemble?** Naive Bayes generalises best to new styles, while LR and SVM are the most
accurate on familiar ones. Averaging their probabilities gave the best cross-validated ROC-AUC.
It was chosen by CV, never by looking at the test set.

**What does the LLM do?** Only the explanation. The ML model's verdict, probability and type are
passed to Gemini, which is told not to change the verdict. Decisions stay reproducible and
measurable.

**Why character n-grams?** Roman Urdu has no fixed spelling (nahi / nai / nhi). Character n-grams
match the shared parts; normalisation and spelling augmentation cover common variants.

**Limitations?** The data is curated, not real received messages. New scam styles are harder
(hard set). Urdu-script government-scheme scams have only 2 training examples, so their *type* can
be wrong even though the scam is caught. The model needs retraining as scams change.

**Future work:** collect real messages, fine-tune XLM-RoBERTa on GPU (notebook included), a
WhatsApp / SMS bot, and a feedback loop for retraining.
