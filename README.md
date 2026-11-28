<h1 align="center">Moderation Lab</h1>
<p align="center"><strong>Context matters. Review with care.</strong><br>A reproducible supervised-learning research prototype for human-assisted text moderation.</p>
<p align="center"><a href="https://moderation-lab-eight.vercel.app/"><img alt="Launch Moderation Lab" src="https://img.shields.io/badge/Live_demo-Open_Moderation_Lab-166b52?style=for-the-badge&logo=vercel"></a></p>
<p align="center"><a href="#architecture">Architecture</a> · <a href="#measured-evaluation">Evaluation</a> · <a href="#quick-start">Quick start</a></p>

## Why this project

A high overall classification accuracy can hide poor minority-class performance. Moderation Lab exposes its actual trained model, evaluation and limitations instead of treating a probability as a definitive judgment. The original Tkinter implementation and CSV datasets remain preserved.

## Architecture

```mermaid
flowchart TD
 A[Original labeled train.csv] --> B[Normalize and deduplicate]
 B --> C[Stratified 80/20 split]
 C --> D[Training partition]
 C --> E[Untouched holdout]
 D --> F[5-fold pipeline: CountVectorizer + oversampling + MultinomialNB]
 F --> G[Select alpha by macro F1]
 G --> E
 G --> H[Export exact learned coefficients]
 H --> I[Browser inference]
 H --> J[Python loopback API]
 E --> K[Measured evaluation]
```

Vocabulary fitting and oversampling occur **within training folds**, not before splitting. Conflicting normalized labels are excluded, negation is retained and test.csv is not used to claim labeled accuracy.

## Measured evaluation

| Dataset / model | Value |
|---|---:|
| Unique labeled examples | 29,233 |
| Training / holdout | 23,386 / 5,847 |
| Learned vocabulary | 34,219 |
| Selected alpha | 0.1 |
| Holdout accuracy | 92.46% |
| Balanced accuracy | 79.90% |
| Macro F1 | 74.86% |
| Hate-class precision | 45.73% |
| Hate-class recall | 65.39% |
| Hate-class F1 | 53.82% |

Confusion matrix (rows actual, columns predicted):

| | Not hate | Hate |
|---|---:|---:|
| Not hate | 5,149 | 305 |
| Hate | 136 | 257 |

The 136 missed positives and 305 false positives illustrate why human review is essential. These are raw model scores before UI uncertainty handling, not a measure of deployed moderation effectiveness.

## Quick start

```sh
git clone https://github.com/saileshchikkam/SaaS-base-Hate-Speech-detection-Egine.git
cd SaaS-base-Hate-Speech-detection-Egine
python -m pip install -r requirements.txt
python -m moderation.train
python main.py
```

Open http://127.0.0.1:7860. The local JSON endpoint is `POST /api/classify` with a JSON object containing a `text` field and same-origin headers. Inference uses only browser JavaScript or Python standard library plus the trained bundle.

## Project structure

| Path | Responsibility |
|---|---|
| `moderation/train.py` | Leakage-aware scikit-learn training and artifact export |
| `moderation/inference.py` | Python inference |
| `public/core.mjs` | Equivalent browser prediction |
| `public/model.json` | Learned priors, weights and evaluation |
| `main.py` | Loopback-only local web/API runner |
| `legacy/tkinter_detector.py` | Preserved original GUI |
| `tests/` | Parity, unit and browser verification |

## Verification and deployment

```sh
node --test tests/core.test.mjs
python -m unittest discover -s tests -v
```

After training, Playwright tests cover desktop/mobile, API origin rejection and prediction parity. The training export was checked against scikit-learn on 100 holdout examples; final CI also regenerated the committed artifact. See [final CI](https://github.com/saileshchikkam/SaaS-base-Hate-Speech-detection-Egine/actions/runs/46177457817) and [merged PR](https://github.com/saileshchikkam/SaaS-base-Hate-Speech-detection-Egine/pull/1).

Vercel serves static `public/` including the committed model bundle. No paid inference, account, database or server-side input collection.

## Responsible use and limitations

Research prototype, not multi-tenant SaaS or automated enforcement. Do not use for hiring, policing or other consequential decisions. Model probabilities are uncalibrated due to balanced training priors; dialect, context, identity terms, quotations, sarcasm and negation may cause errors. English ASCII preprocessing is limited. No subgroup fairness or independent external evaluation has been performed. Dataset provenance and redistribution rights are unverified; review them before commercial use. Inputs stay in the browser in the public app. No personal identity inference.
