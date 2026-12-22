"""Run the full ScamShield pipeline: dataset -> EDA -> training -> UCI baseline.
Usage: python run_all.py        (about 4-6 minutes on a laptop CPU)
"""
import time

from scamshield import build_dataset, eda, overfit_check, train, uci_baseline

if __name__ == "__main__":
    t0 = time.time()
    print("== 1. Building dataset")
    tr, te, hard, uci = build_dataset.build()
    print("\n== 2. EDA (figures -> reports/figures)")
    eda.run(tr, uci)
    print("\n== 3. Training + tuning (GridSearchCV, 5-fold)")
    train.run()
    print("\n== 4. UCI baseline comparison")
    uci_baseline.run()
    print("\n== 5. Memorisation / overfitting checks")
    overfit_check.run()
    print(f"\nDone in {time.time() - t0:.0f}s. Start the app with:  python -m streamlit run app.py  (Windows: run_app.bat)")
