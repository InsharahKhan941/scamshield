"""Central configuration for ScamShield (paths, labels, scam-type mapping)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MUHAFIZ_DIR = RAW_DIR / "muhafiz_ai"
UCI_FILE = RAW_DIR / "uci_sms_spam" / "SMSSpamCollection"
TEAM_DIR = RAW_DIR / "team_datasets"
COLLECTED_DIR = DATA_DIR / "collected"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Binary labels
SCAM, SAFE = "Scam", "Safe"

# The five scam types from the proposal, plus "Other Scam" for scams that
# don't fit any of the five (impersonation, investment, loan, romance ...).
SCAM_TYPES = [
    "Fake Prize",
    "Fake Govt Scheme",
    "Bank/Wallet Fraud",
    "Job Scam",
    "Phishing Link",
    "Other Scam",
]

# Map every source category (lower-cased) onto one ScamShield scam type.
# Only used for rows labelled Scam. Edit here if your team wants a different
# grouping - everything downstream follows this table.
CATEGORY_TO_TYPE = {
    # Fake Prize
    "prize": "Fake Prize", "lottery": "Fake Prize", "prize lottery": "Fake Prize",
    "lottery_prize": "Fake Prize",
    # Fake Govt Scheme (BISP / Ehsaas / FBR / NADRA / FIA / army impersonation)
    "bisp/ehsaas": "Fake Govt Scheme", "bisp relief": "Fake Govt Scheme",
    "bisp_ehsaas_fraud": "Fake Govt Scheme", "government": "Fake Govt Scheme",
    "tax fbr": "Fake Govt Scheme", "fia_impersonation": "Fake Govt Scheme",
    "army fauji": "Fake Govt Scheme",
    # Bank / wallet fraud (bank alerts, OTP theft, JazzCash / Easypaisa, KYC)
    "bank": "Bank/Wallet Fraud", "otp": "Bank/Wallet Fraud",
    "wallet/crypto": "Bank/Wallet Fraud", "jazzcash easypaisa": "Bank/Wallet Fraud",
    "bank kyc": "Bank/Wallet Fraud", "bank_otp_fraud": "Bank/Wallet Fraud",
    # Job scams
    "job": "Job Scam", "job offer": "Job Scam", "linkedin_job_scam": "Job Scam",
    # Phishing link: fake delivery / customs / telecom / SIM / bill messages
    # that push a link, QR code or "update details" step
    "phishing": "Phishing Link", "delivery": "Phishing Link",
    "courier customs": "Phishing Link", "courier_customs_fee": "Phishing Link",
    "bykea_delivery_scam": "Phishing Link", "telecom": "Phishing Link",
    "sim block": "Phishing Link", "sim_balance_scam": "Phishing Link",
    "electricity bill": "Phishing Link", "utility_bill_scam": "Phishing Link",
    "qr_phishing": "Phishing Link",
    # Everything else
    "impersonation": "Other Scam", "investment": "Other Scam",
    "forex/investment": "Other Scam", "loan": "Other Scam",
    "fake charity": "Other Scam", "romance": "Other Scam",
    "blackmail": "Other Scam", "other": "Other Scam",
    "advance_fee_scam": "Other Scam", "olx_marketplace": "Other Scam",
    "real_estate_scam": "Other Scam", "tech_support_scam": "Other Scam",
    "whatsapp_business_impersonation": "Other Scam",
    # phishing_dataset_1000.xlsx (team dataset, Source_Type column)
    "phishing - reward/lottery scam": "Fake Prize",
    "phishing - government scheme scam": "Fake Govt Scheme",
    "phishing - account freeze (fbr) threat": "Fake Govt Scheme",
    "phishing - account block threat": "Bank/Wallet Fraud",
    "phishing - account hack warning": "Bank/Wallet Fraud",
    "phishing - atm card suspend link": "Phishing Link",
    "phishing - wrong number refund scam": "Other Scam",
}

# Template-generated datasets repeat the same sentence with different numbers
# and brand names. Messages sharing a template key are kept on the same side of
# every split, and at most this many copies per template are used.
MAX_PER_TEMPLATE = 5

LANGUAGES = ["English", "Roman Urdu", "Urdu", "Mixed"]
