# Moderation Lab — Hate Speech Detection Engine

A transparent research prototype, upgraded from the original Tkinter project. Original supervised architecture retained: English preprocessing, CountVectorizer, class balancing, MultinomialNB and alpha grid search. Original training and test CSVs remain unchanged. The previous Tkinter script is preserved in `legacy/tkinter_detector.py`.

## Model and evaluation

Normalize and deduplicate labeled training data before a stratified 80/20 holdout. Conflicting normalized labels are excluded. Five-fold stratified grid search uses macro F1, with vocabulary fitting and random oversampling inside each training fold. No resampled validation data. Export the exact model log priors and log conditional probabilities to JSON for equivalent browser and Python inference. Negation is retained; tokenization uses whitespace after ASCII normalization. `test.csv` is not used to claim labeled accuracy. No independent external dataset or subgroup fairness evaluation has been performed.

## Run

```sh
python -m pip install -r requirements.txt
python -m moderation.train
python main.py
```
Visit http://127.0.0.1:7860. Browser inference runs locally; the Python loopback-only JSON endpoint is `POST /api/classify` with `{"text":"..." }` and same-origin headers. A trained bundle is needed, but inference requires only Python stdlib or a browser. Vercel serves static `public/` from the committed model artifact. No paid API, DB, server-side inference, account or automatic enforcement.

## Limitations and responsible use

Binary labels reflect the original data, whose provenance and redistribution rights have not been independently established. Do not use for automatic moderation, hiring, policing, or other consequential decisions. Model probabilities are uncalibrated (balanced training prior); language, dialect, identity terms, sarcasm, context and negation can cause errors. No personal identity inference. Browser inputs are not sent to a server. Trained vocabulary is derived from the existing dataset; review its terms and redistribution rights before commercial use. This is not a production multi-tenant SaaS. No official test.csv metrics are claimed.

## Tests

`node --test tests/core.test.mjs`, `python -m unittest discover -s tests -v`, and Playwright browser tests after training. CI reports measured held-out metrics and verifies exact exported inference against scikit-learn. 

## Measured release evaluation

29,233 unique labeled examples after filtering; 23,386 training and 5,847 holdout. 34,219 features. Alpha 0.1. Holdout accuracy 92.46%, balanced accuracy 79.90%, macro F1 74.86%. Hate-class precision 45.73%, recall 65.39%, F1 53.82%. Confusion matrix [[5149,305],[136,257]], labels [0,1]. These are raw model scores before UI uncertainty handling. The 136 missed positives and 305 false positives illustrate why human review is essential.
