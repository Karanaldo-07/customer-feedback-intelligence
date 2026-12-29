# Customer Review Sentiment and Complaint Analysis

Identify recurring product complaints, search for similar comments and compare text models on later reviews.

**Macro F1 on the same 1,000 reviews from 2012 — TF-IDF + NB 0.692, TF-IDF + logistic 0.780, MiniLM + logistic 0.717. MiniLM made 45 false positive and 167 false negative predictions.**

![Running dashboard](dashboard.png)

## What the analysis supports

Packaging had the highest low-rating share among tracked mentions at 20.7%. Read examples and check for co-occurring issues before attributing a cause. Audit missed complaints separately from missed praise.

## Pipeline

```mermaid
flowchart LR
  N0["SNAP food reviews"] --> N1["Text cleaning"] --> N2["Chronological benchmark"] --> N3["Topics and embeddings"] --> N4["Review desk"]
```

Strip markup, links and obvious contact patterns. The binary label contrasts 1–2 versus 4–5 stars. Compare word and bigram TF-IDF with ComplementNB and balanced logistic regression against a balanced logistic head on normalized 384-dimensional MiniLM vectors. Mask padding, average tokens and truncate at 96 tokens. Factor training TF-IDF into six NMF topics. Count low-star reviews mentioning five rule-defined aspects separately. SQL groups sampled ratings by year. Interactive analysis classifies short clauses, extracts top terms and maps negative tags to suggested checks.

**Stack** — Python, pandas, SQL, scikit-learn, ONNX Runtime, Hugging Face tokenizers, FastAPI, Plotly, MiniLM, TF-IDF, NMF, cosine search.

## Data and attribution

[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) · SNAP · Kaggle lists CC0

SNAP Amazon Fine Food Reviews, distributed by Kaggle under CC0. Streamed 568,454 records using rating, time and review text. 0 rows lacked a required field. A seeded 6% draw, cleaning, length filter and exact deduplication left 32,096 reviews for descriptive trends. The training sample contains 3,200 pre-2012 texts. The 1,000 later examples include 189 low ratings. [Xenova MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) supplies Apache-2.0 ONNX weights for the sentence-transformers model. The script pins revision and checksums. Local caches contain public text excerpts and must stay private.

The MIT license applies to original code. Source data, model weights and applicable derivatives retain their own terms. Only use files generated in your own trusted environment.

## Run locally

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Rebuild from the repository root. Restart the server after rebuilding.

GitHub Actions runs `python pipeline.py` before pytest. The pipeline verifies the reviews archive and MiniLM files, then fits the classifiers and topic model. The job checks the generated files and fails if any test skips or if `test_embeddings` is missing. To exercise sentiment analysis and semantic search locally, run the pipeline first with network access. The files under `.cache/` stay on the runner.

Allow roughly 145 MB of input downloads on first run. Analyze a short English review containing contrasting clauses. Compare both positive scores, then search by meaning. POST /analyze and /search accept a JSON object with a text string. Longer input passes a language heuristic. Scores are uncalibrated. The search shows cosine similarity and local excerpts.

## Validation and scope

Local pytest run — 5 passed with warnings treated as errors. Edge was used to exercise the local interface. Hosted checks run separately. Star ratings are weak labels. Review-level polarity does not validate aspect accuracy. Short strings, negation, sarcasm and indirect phrasing can defeat the rules. The 2012 sample is partial. The index searches training reviews only. Training data may contain names despite basic cleanup. Keep this local and never enter private feedback.

**Next experiment** — Label a held-out set of complaint spans and compare per-aspect precision and recall with a trained span classifier.

## Repository map

- `source.py` prepares a reproducible input for the pipeline.
- `pipeline.py` builds [report.json](report.json). engine.py implements local transformer inference and text features.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

[Learning path](LEARNING_GUIDE.md) · [Interview practice](INTERVIEW_GUIDE.md) · [Résumé notes](RESUME_GUIDE.md)

[Karan Sampat Bise](https://github.com/Karanaldo-07) · [MIT code license](LICENSE)

**Artificial Intelligence Project** · Personal portfolio work. AI tools supported development and documentation.
