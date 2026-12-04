"""
Step 4a: build out-of-domain (OOD) test sets with the same distant labelling as TweetEval emoji.

TweetEval emoji was made from tweets that contain exactly one emoji; the emoji is removed and becomes the label.
We apply the same rule to text from other platforms:
  - instagram: Instagram photo captions (prakhars/instagram_captions), a near shift: other platform, captions of photos
  - youtube:   YouTube comments (AmaanP314/youtube-comment-sentiment), a bigger shift: replies to videos, other topics
Kept: posts whose only emoji (after removing variation selectors) is one of our 20, possibly repeated, with
at least 3 words left. Everything with any other emoji, skin tones or ZWJ sequences is dropped.

    python p3/ood_build.py            # writes data/ood_<source>.jsonl (downloads from the Hugging Face hub)
"""
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C

FLAG_US = "\U0001F1FA\U0001F1F8"
EMOJI = re.compile("[\U0001F1E6-\U0001F1FF]{2}|[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u200D\u2190-\u21FF\u3030\u303D\u3297\u3299]")
SOURCES = {
    "instagram": "prakhars/instagram_captions",
    "youtube": "AmaanP314/youtube-comment-sentiment",
}
YOUTUBE_MB = 60      # the YouTube file is 296 MB; we read its first 60 MB (~200k comments)
MAX_PER_SET = 500


def fetch(name):
    if name == "instagram":
        import pandas as pd
        from huggingface_hub import hf_hub_download
        f = hf_hub_download(SOURCES[name], "data/train-00000-of-00001-2a7ccee7865ab495.parquet", repo_type="dataset")
        return pd.read_parquet(f)["text"].dropna().tolist()
    # YouTube: HTTP range request for the start of the CSV; the last, cut-off line is dropped
    import csv
    import io
    url = f"https://huggingface.co/datasets/{SOURCES[name]}/resolve/main/youtube-comments-sentiment.csv"
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{YOUTUBE_MB * 1_000_000}"})
    raw = urllib.request.urlopen(req, timeout=600).read().decode("utf-8", errors="ignore")
    raw = raw[:raw.rfind("\n")]
    rows = list(csv.DictReader(io.StringIO(raw)))[:-1]
    return [r["CommentText"] for r in rows if r.get("CommentText")]


def label(text):
    """(clean text, label) if the post's only emoji is one of our 20, else None."""
    t = text.replace("\ufe0f", "")
    found = set(EMOJI.findall(t))
    if len(found) != 1:
        return None
    e = found.pop()
    if e not in C.EMOJIS:
        return None
    clean = " ".join(t.replace(e, " ").split())
    if e == FLAG_US:                        # its letters must not survive as stray regional indicators
        clean = " ".join(clean.replace("\U0001F1FA", " ").replace("\U0001F1F8", " ").split())
    return (clean, C.EMOJIS.index(e)) if len(clean.split()) >= 3 else None


def main():
    for name in SOURCES:
        out = C.ROOT / "data" / f"ood_{name}.jsonl"
        texts = fetch(name)
        items = list({t: l for t, l in filter(None, map(label, texts))}.items())   # dedupe on text
        random.Random(0).shuffle(items)
        items = items[:MAX_PER_SET]
        with open(out, "w") as f:
            for t, l in items:
                f.write(json.dumps({"text": t, "label": l}, ensure_ascii=False) + "\n")
        dist = Counter(l for _, l in items)
        print(f"{name}: {len(texts)} posts read, {len(items)} kept -> {out.name}")
        print("  labels:", " ".join(f"{C.EMOJIS[k]}{dist[k]}" for k in range(20)))


if __name__ == "__main__":
    main()
