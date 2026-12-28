import hashlib
import html
import re
from functools import lru_cache

import numpy as np
import onnxruntime as ort
import requests
from tokenizers import Tokenizer

from source import CACHE

BASE = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/"
RULES = {
    "Packaging": r"packag\w*|box|seal\w*|leak\w*|dent(?:ed|s)?",
    "Delivery": r"ship\w*|deliver\w*|arriv\w*|late",
    "Taste": r"tast\w*|flavo\w*|bitter|sweet|salty|bland",
    "Value": r"price[ds]?|pricing|cost(?:s|ly)?|expensive|cheap|money",
    "Freshness": r"stale|fresh\w*|expir\w*|rancid|mold\w*",
}


def clean(text):
    text = re.sub(r"<[^>]*>", " ", html.unescape(text)).lower()
    return " ".join(re.sub(r"https?://\S+|\S+@\S+|\b\d{5,}\b", " ", text).split())


def aspects(text):
    return [k for k, v in RULES.items() if re.search(r"\b(?:" + v + r")\b", text)]


def fetch(name, digest):
    path = CACHE / name.split("/")[-1]
    if not path.exists():
        r = requests.get(BASE + name, timeout=120)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != digest:
            raise ValueError("Unexpected model release")
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Bad model checksum")
    return str(path)


@lru_cache
def encoder():
    tok = Tokenizer.from_file(
        fetch(
            "tokenizer.json",
            "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
        )
    )
    tok.enable_padding()
    tok.enable_truncation(max_length=96)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    model = ort.InferenceSession(
        fetch(
            "onnx/model_quantized.onnx",
            "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
        ),
        opt,
        providers=["CPUExecutionProvider"],
    )
    return tok, model


def embed(texts):
    tok, model = encoder()
    blocks = []
    for start in range(0, len(texts), 32):
        docs = tok.encode_batch(texts[start : start + 32])
        x = {
            k: np.array([getattr(doc, v) for doc in docs], dtype=np.int64)
            for k, v in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        out = model.run(None, x)[0]
        mask = x["attention_mask"][:, :, None]
        pool = (out * mask).sum(1) / mask.sum(1)
        blocks.append(
            pool / np.maximum(np.linalg.norm(pool, axis=1, keepdims=True), 1e-8)
        )
    return np.vstack(blocks).astype("float32")


def diagnose(text, bundle):
    x = clean(text)
    if not x:
        raise ValueError("Empty review")
    parts = [
        p.strip() for p in re.split(r"[.!?;]+|\bbut\b|\bhowever\b", x) if p.strip()
    ]
    v = bundle["tfidf"]
    features = v.transform([x] + parts)
    scores = bundle["linear"].predict_proba(features)[:, 1]
    components = bundle["topics"].transform(features[:1])[0]
    sparse = features.getrow(0) if hasattr(features, "getrow") else features[:1]
    terms = v.get_feature_names_out()[sparse.indices[np.argsort(-sparse.data)[:5]]]
    details = [
        dict(aspect=k, positive=float(p), complaint=bool(p < 0.5))
        for part, p in zip(parts, scores[1:])
        for k in aspects(part)
    ]
    return dict(
        positive=float(scores[0]),
        aspects=details,
        keywords=terms.tolist(),
        topic=bundle["labels"][components.argmax()] if components.sum() else "Unknown",
        complaints=sorted({a["aspect"] for a in details if a["complaint"]}),
    )
