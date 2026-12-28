# Customer feedback intelligence and sentiment benchmarking

Identify recurring product complaints, search for similar comments and compare text models on later reviews.

List under personal projects. This is AI-assisted work. Use these bullets after reproducing the results and checking that you can explain the code. No employment or production deployment is implied.

- Streamed 568,454 Amazon food reviews and produced an annual low-rating analysis with SQL.
- Compared three classifiers on a later 1,000-review holdout and obtained 0.717 macro F1 with frozen MiniLM features.
- Implemented semantic retrieval, topic discovery and clause-level complaint tagging behind two API endpoints.

**Skills** — Python, pandas, SQL, scikit-learn, ONNX Runtime, Hugging Face tokenizers, FastAPI, Plotly, MiniLM, TF-IDF, NMF, cosine search.

## Evidence

Macro F1 on the same 1,000 reviews from 2012 — TF-IDF + NB 0.692, TF-IDF + logistic 0.780, MiniLM + logistic 0.717. MiniLM made 45 false positive and 167 false negative predictions. Star ratings are weak labels. Review-level polarity does not validate aspect accuracy. Short strings, negation, sarcasm and indirect phrasing can defeat the rules. The 2012 sample is partial. The index searches training reviews only. Training data may contain names despite basic cleanup. Keep this local and never enter private feedback.

## Tailor the emphasis

- **NLP Engineer** — Compare sparse features with masked transformer pooling.
- **AI Engineer** — Explain quantization, retrieval and API failure handling.
- **Data Analyst** — Investigate negative ratings and overlapping aspects.

[GitHub repository](https://github.com/Karanaldo-07/customer-feedback-intelligence)
