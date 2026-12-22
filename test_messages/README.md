# Test messages

* `example_messages.csv` — 30 new messages written for testing (18 scams across all six types,
  12 safe; English, Roman Urdu and Urdu). None of them are in the training data.
  Columns: `text, label, expected_type, language`.
  - Copy any message into **Check a message**, or
  - upload the whole file in **Batch check** to see accuracy and a confusion matrix.
  - Current result: 29/30 correct as scam / safe; 16/18 scams get the expected type.
    Missed: the "chacha from a new number, send money" scam (row 17).
* `screenshots/` — sample SMS / WhatsApp screenshots for **Check a message → Upload screenshot**:
  job scam, SIM-block phishing, BISP scam, and a genuine bank alert (safe).

Screenshot text is read offline for English / Roman Urdu. Urdu-script screenshots can't be read;
type the message instead.
