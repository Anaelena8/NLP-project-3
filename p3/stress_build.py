"""
Step 4c: our own stress test, "surface cues". Builds perturbed copies of the 2,000-tweet test subset.

Motivation. Half of our test tweets end in an Instagram-style location check-in ("... @ Golden Gate Bridge",
49.8%) and 44% carry hashtags. P2's error analysis found the "@ Place" ending is a strong cue for 📷/📸, and
hashtags often name the topic outright (#christmas -> 🎄, #usa -> 🇺🇸). So: do the models understand the tweet,
or do they lean on these platform conventions? The perturbations are realistic: cross-posted text loses the
check-in, other platforms don't use hashtags, and people type on phones (typos).

Conditions (one file each, same rows and order as the test subset, so every tweet is paired with its original):
  stress_no_location        remove a trailing "@ Place" check-in                       (cue removal)
  stress_dehashtag          "#santamonica" -> "santamonica": same words, no hashtag marker (format only)
  stress_no_hashtags        remove hashtags entirely                                   (cue removal)
  stress_no_cues            no location and no hashtags                                (both)
  stress_typos              ~10% of words (> 3 letters) get one typo: swap/drop/double a letter, seed 0
                            (a control: noise that does not remove information on purpose)
`@user` mentions are left alone everywhere. A tweet can become empty (e.g. it was only a check-in); it is kept,
since a model must still answer, and the report counts how often that happens.

    python p3/stress_build.py         # writes data/stress_*.jsonl (rows: text, label, test_id, changed)

The .jsonl files have the same "text"/"label" fields as data/ood_*.jsonl, so P1/P2 can be scored on them with
    python p3/ood_baselines.py --sets "stress_*.jsonl" "para_*.jsonl" --out results/step4bc
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C

LOCATION = re.compile(r"(?:^|\s)@\s.*$")           # "@ Place" check-in: '@' followed by a space, up to the end
HASHTAG = re.compile(r"#(\w+)")
TYPO_RATE = 0.10


def squash(text):
    return " ".join(text.split())


def no_location(text):
    return squash(LOCATION.sub("", text))


def dehashtag(text):
    return squash(HASHTAG.sub(r"\1", text))


def no_hashtags(text):
    return squash(HASHTAG.sub("", text))


def typos(text, rng):
    out = []
    for w in text.split(" "):
        if len(w) > 3 and w.isascii() and not w.startswith("@") and rng.random() < TYPO_RATE:
            i = rng.randrange(len(w) - 1)
            op = rng.choice(("swap", "drop", "double"))
            if op == "swap":
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "drop":
                w = w[:i] + w[i + 1:]
            else:
                w = w[:i] + w[i] + w[i:]
        out.append(w)
    return " ".join(out)


def conditions(seed=0):
    rng = random.Random(seed)
    return {
        "stress_no_location": no_location,
        "stress_dehashtag": dehashtag,
        "stress_no_hashtags": no_hashtags,
        "stress_no_cues": lambda t: no_hashtags(no_location(t)),
        "stress_typos": lambda t: typos(t, rng),
    }


def main(data=None):
    texts, y, ids = C.load_subsets(data)["test"]
    for name, fn in conditions().items():
        rows = []
        for t, l, i in zip(texts, y, ids):
            new = fn(t)
            rows.append({"text": new, "label": int(l), "test_id": int(i), "changed": new != t})
        path = C.ROOT / "data" / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        changed = sum(r["changed"] for r in rows)
        empty = sum(not r["text"] for r in rows)
        print(f"{name:22s} {len(rows)} tweets, {changed} changed ({100 * changed / len(rows):.0f}%), {empty} now empty")


if __name__ == "__main__":
    main()
