"""Run one prompting setting on one split and save it in the shared format.

    python -m p3.prompting.run --out OUT                                   # default = base_0shot, on dev
    python -m p3.prompting.run --out OUT --set k=20 choice=similar --seeds 0 1 2
    python -m p3.prompting.run --out OUT --config OUT/step1_best.json --split test --system prompt_best --seeds 0 1 2

Writes (finished runs are skipped, as in lora.py):
    OUT/preds/<system>__<split>.npz     ids, gold, pred (+ probs in score mode)   -- common.save_preds
    OUT/runs.jsonl                      one line per run: config, scores, time    -- common.log_run
    OUT/raw/<system>__<split>.jsonl     generated text / prompt length per tweet
Splits: dev, test (common.load_subsets), ood_instagram, ood_youtube (data/ood_*.jsonl, step 4a).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from p3 import common as C
from p3.prompting.config import PromptConfig, parse_overrides
from p3.prompting.predict import PromptClassifier, get_llm, get_selector

_DATA = None


def data():
    global _DATA
    if _DATA is None:
        _DATA = C.load_data()
    return _DATA


def load_split(split: str):
    """-> texts, gold, ids"""
    if split in ("dev", "test"):
        return C.load_subsets(data())[split]
    path = C.ROOT / "data" / f"{split}.jsonl"
    if path.exists():
        rows = [json.loads(l) for l in open(path)]
        return [r["text"] for r in rows], np.array([r["label"] for r in rows]), np.arange(len(rows))
    raise ValueError(f"unknown split {split!r}")


def pred_path(out: Path, system: str, split: str) -> Path:
    return Path(out) / "preds" / f"{system}__{split}.npz"


def _logged(out: Path, system: str, split: str) -> bool:
    """A run counts as done only if runs.jsonl has its scores (a run cut off between saving the predictions and
    logging would otherwise be skipped forever and its experiment never count as finished)."""
    path = Path(out) / "runs.jsonl"
    if not path.exists():
        return False
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("system") == system and split in r:
            return True
    return False


def run_one(cfg: PromptConfig, out, split: str = "dev", system: str | None = None, limit: int | None = None,
            batch_size: int = 16, experiment: str = "", llm=None, selector=None, progress: bool = True) -> dict | None:
    out = Path(out)
    system = system or cfg.system
    if limit:  # smoke tests are kept apart, so they never stand in for a full run
        split_tag = f"{split}-first{limit}"
    else:
        split_tag = split
    if pred_path(out, system, split_tag).exists() and _logged(out, system, split_tag):
        print(f"{system} {split_tag}: already done, skipping")
        return None

    texts, y, ids = load_split(split)
    if limit:
        texts, y, ids = texts[:limit], y[:limit], ids[:limit]
    llm = llm or get_llm(cfg.model)
    if selector is None and cfg.k > 0:
        selector = get_selector(data())
    clf = PromptClassifier(cfg, llm=llm, selector=selector, batch_size=batch_size)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pred, probs, details = clf.run(list(texts), progress=progress)
    seconds = time.time() - t0

    C.save_preds(out, f"{system}__{split_tag}", ids, y, probs=probs, pred=pred)
    raw = out / "raw" / f"{system}__{split_tag}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    with open(raw, "w", encoding="utf-8") as f:
        for i, d in zip(ids, details):
            f.write(json.dumps({"id": int(i), **d}, ensure_ascii=False) + "\n")

    res = C.evaluate(y, pred)
    record = {"system": system, "step": 1, "experiment": experiment, "config": cfg.to_dict(),
              split_tag: res, f"{split_tag}_seconds": round(seconds, 1), "n_trainable": 0,
              "avg_prompt_tokens": round(float(np.mean([d["prompt_tokens"] for d in details])), 1),
              "peak_gpu_gb": C.peak_memory_gb(),
              "example_prompt": clf.messages(texts[0])}
    C.log_run(out, record)
    print(f"{system} {split_tag}: macro-F1 {100 * res['macro_f1']:.1f} "
          f"[{100 * res['ci95'][0]:.1f}, {100 * res['ci95'][1]:.1f}]  acc {100 * res['accuracy']:.1f}  "
          f"unparseable {100 * res['unparseable']:.1f}%  ({seconds:.0f}s)", flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (e.g. on Google Drive)")
    ap.add_argument("--split", default="dev", help="dev | test | ood_instagram | ood_youtube")
    ap.add_argument("--config", help="JSON file with PromptConfig fields")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config fields")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--system", help="name for the files (default: derived from the config); seeds > 0 get _s<seed>")
    ap.add_argument("--limit", type=int, help="only the first N tweets (smoke test)")
    ap.add_argument("--batch_size", type=int, default=16)
    a = ap.parse_args()

    cfg = PromptConfig.load(a.config) if a.config else PromptConfig()
    cfg = cfg.with_(**parse_overrides(a.set))
    for seed in a.seeds if a.seeds is not None else [cfg.seed]:
        c = cfg.with_(seed=seed)
        system = None if not a.system else (a.system if seed == 0 else f"{a.system}_s{seed}")
        run_one(c, a.out, a.split, system=system, limit=a.limit, batch_size=a.batch_size, experiment="manual")


if __name__ == "__main__":
    main()
