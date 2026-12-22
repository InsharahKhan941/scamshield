# Adding your own collected messages

Put one or more CSV files in this folder. `build_dataset.py` picks up every
`*.csv` here automatically and mixes it into the train/test pool.

Columns (header row required):

| column | required | values |
|---|---|---|
| `text` | yes | the message, with names replaced by `<NAME>` |
| `label` | yes | `Scam` or `Safe` |
| `scam_type` | for scams | `Fake Prize`, `Fake Govt Scheme`, `Bank/Wallet Fraud`, `Job Scam`, `Phishing Link`, `Other Scam` (leave empty for Safe) |
| `language` | no | `English`, `Roman Urdu`, `Urdu`, `Mixed` (auto-detected if empty) |
| `source` | no | e.g. `classmates_form`, `family_whatsapp` |
| `date_received` | no | e.g. `2026-11` |

Phone numbers, CNICs, emails, IBANs and long account/card numbers are removed
automatically (`scamshield/anonymize.py`). Names cannot be detected reliably, so
replace them by hand.

Also collect **real safe messages** (genuine bank alerts, OTPs, courier
updates, BISP's real 8171 messages, family chats). Without them the model learns
"anything about money = scam".

After adding data, run `python run_all.py` again.

Example rows:

```
text,label,scam_type,language,source,date_received
"Apka Easypaisa account band ho jaye ga, foran is number pe <PHONE> call karein",Scam,Bank/Wallet Fraud,Roman Urdu,family_whatsapp,2026-11
"Dear customer, Rs. 2,500 debited from your HBL a/c via ATM on 12-Nov. Not you? Call 111-111-425",Safe,,English,own_phone,2026-11
```
