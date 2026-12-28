"""Stream the source, select a repeatable sample, then compare on a later test period."""

import json
import logging
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import ComplementNB
from threadpoolctl import threadpool_limits

from engine import RULES, aspects, clean, embed
from source import CACHE, acquire


def sample():
    blocks = []
    total = missing = 0
    rng = np.random.default_rng(42)
    for d in pd.read_csv(
        acquire(), compression="zip", usecols=["Time", "Score", "Text"], chunksize=25000
    ):
        total += len(d)
        missing += int(d.isna().any(axis=1).sum())
        d = d.dropna()
        if not d.Score.between(1, 5).all():
            raise ValueError("Invalid stars")
        blocks.append(d[rng.random(len(d)) < 0.06])
    rows = pd.concat(blocks).sort_values("Time")
    rows["review"] = rows.Text.map(clean)
    rows = rows[rows.review.str.len() > 25].drop_duplicates("review").copy()
    rows["year"] = pd.to_datetime(rows.Time, unit="s", utc=True).dt.year
    rows["positive"] = rows.Score.ge(4).astype(int)
    return rows, total, missing


def benchmark(y, p):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p).ravel())
    return dict(
        macro=f1_score(y, p, average="macro"),
        accuracy=accuracy_score(y, p),
        tn=tn,
        tp=tp,
        fp=fp,
        fn=fn,
    )


def counts(rows):
    tags = rows.review.map(aspects)
    breakdown = []
    for a in RULES:
        g = rows[tags.map(lambda v: a in v)]
        breakdown.append(
            dict(
                aspect=a,
                count=len(g),
                critical=int(g.Score.le(2).sum()),
                rate=float(g.Score.le(2).mean()),
            )
        )
    return breakdown


def run():
    rows, total, missing = sample()
    trend = rows[["year", "positive", "Score"]].copy()
    with sqlite3.connect(":memory:") as db:
        trend.to_sql("reviews", db, index=False)
        history = pd.read_sql_query(
            "SELECT year,count(*) AS volume, avg(Score) AS stars, avg(Score<=2) AS negative FROM reviews WHERE year>=2007 GROUP BY year ORDER BY year",
            db,
        ).to_dict("records")
    binary = rows.loc[rows.Score != 3]
    train = binary[binary.year <= 2011].sample(3200, random_state=42)
    test = binary[binary.year == 2012].sample(1000, random_state=42)
    v = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.85,
        max_features=16000,
        stop_words="english",
        sublinear_tf=True,
    )
    x = v.fit_transform(train.review)
    z = v.transform(test.review)
    linear = LogisticRegression(max_iter=500, class_weight="balanced").fit(
        x, train.positive
    )
    naive = ComplementNB().fit(x, train.positive)
    logging.info("Encoding 4200 reviews")
    vectors = embed(train.review.tolist() + test.review.tolist())
    modern = LogisticRegression(max_iter=500, class_weight="balanced").fit(
        vectors[: len(train)], train.positive
    )
    results = {
        k: benchmark(test.positive, p)
        for k, p in [
            ("TF-IDF + NB", naive.predict(z)),
            ("TF-IDF + logistic", linear.predict(z)),
            ("MiniLM + logistic", modern.predict(vectors[len(train) :])),
        ]
    }
    topics = NMF(n_components=6, init="nndsvda", random_state=42, max_iter=400)
    topics.fit(x)
    labels = [
        ", ".join(v.get_feature_names_out()[c.argsort()[-4:][::-1]])
        for c in topics.components_
    ]
    joblib.dump(
        dict(
            linear=linear,
            modern=modern,
            tfidf=v,
            topics=topics,
            labels=labels,
            vectors=vectors[: len(train)],
            reviews=train.review.tolist(),
        ),
        CACHE / "models.joblib",
    )
    breakdown = counts(rows)
    return dict(
        raw=total,
        missing=missing,
        subset=len(rows),
        train=len(train),
        test=len(test),
        negative=int(test.positive.eq(0).sum()),
        models=results,
        topics=labels,
        history=history,
        aspects=breakdown,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with threadpool_limits(limits=2):
        report = run()
    Path("report.json").write_text(json.dumps(report, indent=2))
    print(report)
