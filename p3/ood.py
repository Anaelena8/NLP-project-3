"""
Step 4a: score the LLM systems on the out-of-domain sets (data/ood_*.jsonl, built by p3/ood_build.py).

Systems: the base model (0-shot) and every LoRA adapter in <out>/adapters whose name starts with --adapters
(default: the final setting, all seeds + the full-data run). Predictions are saved as
<out>/preds/<system>__<ood set>.npz; finished ones are skipped.

    python p3/ood.py --out OUT
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapters", default="lora_r16_attn_mlp")
    ap.add_argument("--model", default=C.MODEL_ID)
    args = ap.parse_args()
    out = Path(args.out)

    sets = {}
    for f in sorted((C.ROOT / "data").glob("ood_*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        sets[f.stem] = ([r["text"] for r in rows], np.array([r["label"] for r in rows]))
    systems = {"base_0shot": None}
    systems.update({d.name: d for d in sorted((out / "adapters").glob(f"{args.adapters}*"))})

    base, tok = C.load_model(args.model)
    for system, adapter in systems.items():
        todo = [s for s in sets if not (out / "preds" / f"{system}__{s}.npz").exists()]
        if not todo:
            continue
        if adapter is None:
            model = base
        else:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, adapter).to(base.device)
        for s in todo:
            texts, y = sets[s]
            probs = C.score(model, tok, texts, progress=False)
            C.save_preds(out, f"{system}__{s}", np.arange(len(y)), y, probs)
            r = C.evaluate(y, probs.argmax(1))
            print(f"{system:28s} {s:14s} macro-F1 {100 * r['macro_f1']:5.1f}  acc {100 * r['accuracy']:5.1f}", flush=True)
        if adapter is not None:
            base = model.unload()        # remove this adapter again, keep the original weights


if __name__ == "__main__":
    main()
