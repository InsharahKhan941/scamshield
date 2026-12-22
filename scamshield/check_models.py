"""Make sure the saved models load and predict on THIS computer.
Saved scikit-learn models only load reliably with the same library version, so
if loading or predicting fails, the whole pipeline is re-run (about 5 min).
Usage: python -m scamshield.check_models               (retrains if needed)
       python -m scamshield.check_models --check-only  (only reports, exit code 1 if not OK)
"""
import sys
import warnings


def models_ok() -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=UserWarning)   # InconsistentVersionWarning
            import streamlit  # noqa: F401  (the app needs it too)
            from scamshield.predict import analyze
            r = analyze("Mubarak ho! Aap ne 50,000 ka inaam jeeta. Fee 2000 JazzCash karein.")
            s = analyze("Ammi main 7 baje tak ghar aa jaunga")
        return r["verdict"] == "Scam" and s["verdict"] == "Safe"
    except Exception as e:
        print(f"Saved models can't be used here ({type(e).__name__}: {str(e)[:150]})")
        return False


if __name__ == "__main__":
    if models_ok():
        print("Models OK - start the app with run_app.bat (or: python -m streamlit run app.py)")
        sys.exit(0)
    if "--check-only" in sys.argv:
        sys.exit(1)
    print("Retraining models on this computer (about 5 minutes)...")
    import runpy
    runpy.run_path("run_all.py", run_name="__main__")
    from scamshield.predict import load_models
    load_models.cache_clear()
    if not models_ok():
        print("Retraining finished but the check still fails - see errors above.")
        sys.exit(1)
    print("Done.")
