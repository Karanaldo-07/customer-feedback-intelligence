import pytest
from fastapi.testclient import TestClient

from app import CACHE, app
from engine import aspects, clean
from pipeline import benchmark

client = TestClient(app)


def test_terms():
    assert aspects("box arrived late") == ["Packaging", "Delivery"]
    assert "Value" not in aspects("priceless")


def test_scrub():
    assert clean("<b>Nice</b> example@example.org") == "nice"


def test_invalid():
    assert client.post("/analyze", json={"text": "  "}).status_code == 422
    assert client.post("/search", json={"text": "1"}).status_code == 422


def test_metrics():
    assert benchmark([1, 0, 1, 0], [1, 1, 0, 0])["macro"] == 0.5
    d = client.get("/report").json()
    assert all(
        m["tp"] + m["tn"] + m["fp"] + m["fn"] == d["test"] for m in d["models"].values()
    )


@pytest.mark.skipif(
    not (CACHE / "models.joblib").exists(), reason="requires downloaded weights"
)
def test_embeddings():
    r = client.post(
        "/analyze", json={"text": "I like the taste but the box was damaged."}
    ).json()
    assert 0 <= r["transformer"] <= 1 and len(r["aspects"]) >= 2
    hits = client.post("/search", json={"text": "damaged box"}).json()
    assert len(hits) == 3 and hits[0]["similarity"] >= hits[1]["similarity"]
