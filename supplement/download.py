"""Only downloads public inputs for the supplemental run. Run from the repository root."""

import hashlib, tarfile, zipfile, concurrent.futures, urllib.request
from pathlib import Path


def get(url, path, sha=None):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=180) as r:
                    data = r.read()
                if path.suffix == ".png":
                    assert data.startswith(b"\x89PNG")
                if sha:
                    assert hashlib.sha256(data).hexdigest() == sha
                path.write_bytes(data)
                break
            except Exception:
                if attempt == 2:
                    raise
    if sha:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    return path


def series(base, pattern, folder, count):
    def item(i):
        get(base + pattern.format(i), Path(folder) / f"{i:03}.png")

    with concurrent.futures.ThreadPoolExecutor(6) as t:
        list(t.map(item, range(1, count + 1)))


f = get(
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz",
    "b.tgz",
    "97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e",
)
with tarfile.open(f) as a:
    a.extractall(
        members=[
            m
            for m in a
            if m.isfile()
            and m.name.startswith("BSR/BSDS500/data/images/")
            and m.name.endswith(".jpg")
        ],
        filter="data",
    )
series(
    "https://raw.githubusercontent.com/cszn/DnCNN/e93b27812d3ff523a3a79d19e5e50d233d7a8d0a/testsets/BSD68/",
    "test{:03}.png",
    "BSD68",
    68,
)
