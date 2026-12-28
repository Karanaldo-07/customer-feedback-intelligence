# Customer feedback intelligence and sentiment benchmarking · interview practice

## 30 seconds

Identify recurring product complaints, search for similar comments and compare text models on later reviews. Macro F1 on the same 1,000 reviews from 2012 — TF-IDF + NB 0.692, TF-IDF + logistic 0.780, MiniLM + logistic 0.717. MiniLM made 45 false positive and 167 false negative predictions. Packaging had the highest low-rating share among tracked mentions at 20.7%. Read examples and check for co-occurring issues before attributing a cause. Audit missed complaints separately from missed praise.

## Two-minute walkthrough

Compare sentiment models, discover complaints and search reviews by meaning. SNAP Amazon Fine Food Reviews, distributed by Kaggle under CC0. Streamed 568,454 records using rating, time and review text. 0 rows lacked a required field. A seeded 6% draw, cleaning, length filter and exact deduplication left 32,096 reviews for descriptive trends. The training sample contains 3,200 pre-2012 texts. The 1,000 later examples include 189 low ratings. [Xenova MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) supplies Apache-2.0 ONNX weights for the sentence-transformers model. The script pins revision and checksums. Local caches contain public text excerpts and must stay private.

Strip markup, links and obvious contact patterns. The binary label contrasts 1–2 versus 4–5 stars. Compare word and bigram TF-IDF with ComplementNB and balanced logistic regression against a balanced logistic head on normalized 384-dimensional MiniLM vectors. Mask padding, average tokens and truncate at 96 tokens. Factor training TF-IDF into six NMF topics. Count low-star reviews mentioning five rule-defined aspects separately. SQL groups sampled ratings by year. Interactive analysis classifies short clauses, extracts top terms and maps negative tags to suggested checks.

Macro F1 on the same 1,000 reviews from 2012 — TF-IDF + NB 0.692, TF-IDF + logistic 0.780, MiniLM + logistic 0.717. MiniLM made 45 false positive and 167 false negative predictions. Packaging had the highest low-rating share among tracked mentions at 20.7%. Read examples and check for co-occurring issues before attributing a cause. Audit missed complaints separately from missed praise. Star ratings are weak labels. Review-level polarity does not validate aspect accuracy. Short strings, negation, sarcasm and indirect phrasing can defeat the rules. The 2012 sample is partial. The index searches training reviews only. Training data may contain names despite basic cleanup. Keep this local and never enter private feedback.

I would open the application and demonstrate the following workflow. Allow roughly 145 MB of input downloads on first run. Analyze a short English review containing contrasting clauses. Compare both positive scores, then search by meaning. POST /analyze and /search accept a JSON object with a text string. Longer input passes a language heuristic. Scores are uncalibrated. The search shows cosine similarity and local excerpts.

## Trace the implementation

SNAP food reviews → Text cleaning → Chronological benchmark → Topics and embeddings → Review desk

- `source.py` prepares a reproducible input for the pipeline.
- `pipeline.py` builds [report.json](report.json). engine.py implements local transformer inference and text features.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

## Questions to answer at the keyboard

**1. What decision does the application support?**

Compare sentiment models, discover complaints and search reviews by meaning.

**2. Where does the evidence come from?**

SNAP Amazon Fine Food Reviews, distributed by Kaggle under CC0. Streamed 568,454 records using rating, time and review text. 0 rows lacked a required field. A seeded 6% draw, cleaning, length filter and exact deduplication left 32,096 reviews for descriptive trends. The training sample contains 3,200 pre-2012 texts. The 1,000 later examples include 189 low ratings. [Xenova MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) supplies Apache-2.0 ONNX weights for the sentence-transformers model. The script pins revision and checksums. Local caches contain public text excerpts and must stay private.

**3. How does a raw observation reach the screen?**

SNAP food reviews → Text cleaning → Chronological benchmark → Topics and embeddings → Review desk. The UI reads the generated report through /report.

**4. Why use a separate pipeline?**

A dashboard interaction should not trigger a new download or change the benchmark. The saved report gives everyone the same starting point.

**5. How can you detect an upstream change?**

Compare the input provenance, schema, row counts and release identifiers before re-running. Review changes to report.json before accepting them.

**6. Why use FastAPI and Plotly together?**

FastAPI provides a typed HTTP boundary and a local JavaScript bundle. Plotly lets the reader inspect points without rerunning Python.

**7. What does an example represent?**

A cleaned review and its star rating. The binary task excludes three stars.

**8. Why not assign all middle ratings to negative?**

Mixed reactions would be forced into one side and distort error analysis.

**9. Where can review leakage occur?**

Reposted reviews can repeat across years. Deduplicate cleaned text first and retain the earliest sampled instance.

**10. What does TF-IDF emphasize?**

Words and phrases frequent in one document but relatively uncommon across documents.

**11. What is ComplementNB?**

It uses word counts from competing classes to score an example. This can help on imbalanced text.

**12. What is frozen here?**

MiniLM weights stay unchanged. Only a logistic head learns from star-derived sentiment.

**13. Why mask before averaging?**

Padding has no semantic meaning and must not influence the sentence vector.

**14. Why normalize the vectors?**

A dot product of unit vectors gives cosine similarity and avoids a length advantage.

**15. How does NMF create a topic?**

It decomposes the training document-term matrix into nonnegative document weights and term weights.

**16. Are the complaint categories supervised?**

No. Keyword rules select aspects and a review-level classifier approximates polarity on each clause.

**17. How is a false positive counted?**

A one- or two-star example receives a positive prediction. That can hide an unhappy customer.

**18. Why use macro F1?**

It weights both classes equally even when most ratings are high.

**19. What did the measured run show?**

Macro F1 on the same 1,000 reviews from 2012 — TF-IDF + NB 0.692, TF-IDF + logistic 0.780, MiniLM + logistic 0.717. MiniLM made 45 false positive and 167 false negative predictions.

**20. What would you tell a stakeholder?**

Packaging had the highest low-rating share among tracked mentions at 20.7%. Read examples and check for co-occurring issues before attributing a cause. Audit missed complaints separately from missed praise.

**21. What restricts generalization?**

Star ratings are weak labels. Review-level polarity does not validate aspect accuracy. Short strings, negation, sarcasm and indirect phrasing can defeat the rules. The 2012 sample is partial. The index searches training reviews only. Training data may contain names despite basic cleanup. Keep this local and never enter private feedback.

**22. What alternative would you try?**

Label a held-out set of complaint spans and compare per-aspect precision and recall with a trained span classifier.

**23. How do you verify a change?**

Run pytest, rebuild the report and compare both totals and denominators against the committed result. Calculate the positive-class F1 from the published confusion counts.

**24. How do you know the demo is using your new result?**

Restart the process, download /report and compare it with report.json. Try identical words with and without negation and record errors.

## Reproduce

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Rebuild from the repository root. Restart the server after rebuilding.
