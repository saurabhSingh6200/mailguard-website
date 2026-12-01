# MailGuard website

Formal web interface for the MailGuard spam/phishing detector (Linear SVM + TF-IDF from the notebook).

## Setup

1. Install Python 3.9 or newer.
2. In this folder, run: `pip install -r requirements.txt`
3. Copy `mailguard_all_datasets_model.joblib` (downloaded from Colab at the end of the notebook) into this folder, next to `app.py`.
4. Run: `python app.py`
5. Open http://127.0.0.1:5000 in your browser.

## Folder layout

    app.py                                 Flask server and prediction API
    templates/index.html                   The website (HTML, CSS, JS)
    mailguard_all_datasets_model.joblib    Your trained model (you add this)
    requirements.txt

## Important

- Use the same scikit-learn version as Colab. In Colab run `import sklearn; print(sklearn.__version__)`, then install it locally, e.g. `pip install scikit-learn==1.6.1`. A mismatch can cause load errors or warnings.
- To use a model stored elsewhere, set the `MAILGUARD_MODEL` environment variable to its full path.
- The header badge shows "Model ready" when the model loaded. If it says "Model not loaded", check the file name and location.

## API

`POST /api/predict` with JSON `{"subject": "...", "body": "...", "sender": "..."}` returns the label, confidence and the terms that influenced the result. `GET /api/health` reports whether the model is loaded.

## Limits

The confidence value comes from the SVM margin and is not a calibrated probability. Promotional mail can be flagged even when genuine, so treat results as a screening aid.
