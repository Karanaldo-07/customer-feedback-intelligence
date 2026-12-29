# Learning guide · Customer Review Sentiment and Complaint Analysis

Start with Python functions, DataFrame indexing, HTTP and basic probability. Review MiniLM, TF-IDF, NMF, cosine search. Keep a copy of the baseline report before experimenting.

## 1. Understand the observation

SNAP Amazon Fine Food Reviews, distributed by Kaggle under CC0. Streamed 568,454 records using rating, time and review text. 0 rows lacked a required field. A seeded 6% draw, cleaning, length filter and exact deduplication left 32,096 reviews for descriptive trends. The training sample contains 3,200 pre-2012 texts. The 1,000 later examples include 189 low ratings. [Xenova MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) supplies Apache-2.0 ONNX weights for the sentence-transformers model. The script pins revision and checksums. Local caches contain public text excerpts and must stay private.

## 2. Trace the code in execution order

- `source.py` prepares a reproducible input for the pipeline.
- `pipeline.py` builds [report.json](report.json). engine.py implements local transformer inference and text features.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

## 3. Work through the reasoning

Strip markup, links and obvious contact patterns. The binary label contrasts 1–2 versus 4–5 stars. Compare word and bigram TF-IDF with ComplementNB and balanced logistic regression against a balanced logistic head on normalized 384-dimensional MiniLM vectors. Mask padding, average tokens and truncate at 96 tokens. Factor training TF-IDF into six NMF topics. Count low-star reviews mentioning five rule-defined aspects separately. SQL groups sampled ratings by year. Interactive analysis classifies short clauses, extracts top terms and maps negative tags to suggested checks.

**7. What does an example represent?**

A cleaned review and its star rating. The binary task excludes three stars.

**8. Why not assign all middle ratings to negative?**

Mixed reactions would be forced into one side and distort error analysis.

**9. Where can review leakage occur?**

Reposted reviews can repeat across years. Deduplicate cleaned text first and retain the earliest sampled instance.

**10. What does TF-IDF emphasize?**

Words and phrases frequent in one document but relatively uncommon across documents.



## 4. Run your own copy

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Rebuild from the repository root. Restart the server after rebuilding.

Allow roughly 145 MB of input downloads on first run. Analyze a short English review containing contrasting clauses. Compare both positive scores, then search by meaning. POST /analyze and /search accept a JSON object with a text string. Longer input passes a language heuristic. Scores are uncalibrated. The search shows cosine similarity and local excerpts.

## 5. Exercises

1. Calculate the positive-class F1 from the published confusion counts.
2. Try identical words with and without negation and record errors.
3. Extend the delivery lexicon and compare matched counts on the same sample.
4. Label a held-out set of complaint spans and compare per-aspect precision and recall with a trained span classifier.

## Self-check

- [ ] I can sketch SNAP food reviews → Text cleaning → Chronological benchmark → Topics and embeddings → Review desk from memory.
- [ ] I can explain the denominator behind this result — Macro F1 on the same 1,000 reviews from 2012 — TF-IDF + NB 0.692, TF-IDF + logistic 0.780, MiniLM + logistic 0.717. MiniLM made 45 false positive and 167 false negative predictions.
- [ ] I can change one input, predict the direction of the change and test it.
- [ ] I can explain the main caveat in my own words — Star ratings are weak labels. Review-level polarity does not validate aspect accuracy. Short strings, negation, sarcasm and indirect phrasing can defeat the rules. The 2012 sample is partial. The index searches training reviews only. Training data may contain names despite basic cleanup. Keep this local and never enter private feedback.
