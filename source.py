"""Fetch a pinned public release. Never accept an HTML error page as data."""

import hashlib
import logging
from pathlib import Path

import requests

URL = "https://api.kaggle.com/v1/datasets/download/snap/amazon-fine-food-reviews/Reviews.csv"
SHA256 = "1b9bfa2ac49f5c3b284bbaf491366b947b7d15a6b86fa38a671544dbd7158c60"
CACHE = Path(__file__).resolve().parent / ".cache"
DATA = CACHE / "source"


def check(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(
                "Source checksum changed. Inspect publisher release and terms before refreshing."
            )


def acquire(refresh=False):
    CACHE.mkdir(exist_ok=True)
    if refresh or not DATA.exists():
        logging.info("Downloading public snapshot")
        tmp = DATA.with_suffix(".part")
        try:
            with (
                requests.get(URL, stream=True, timeout=(15, 180)) as response,
                tmp.open("wb") as out,
            ):
                response.raise_for_status()
                for block in response.iter_content(1024**2):
                    out.write(block)
            check(tmp)
            tmp.replace(DATA)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        check(DATA)
    return DATA


if __name__ == "__main__":
    print(acquire(refresh=True))
