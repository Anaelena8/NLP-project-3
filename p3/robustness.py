"""
Steps 4b + 4c: score the LLM systems on the paraphrase set (data/para_test.jsonl) and the stress sets
(data/stress_*.jsonl), plus the original test subset they are paired with.

Systems (same as in the step-3 table):
  base_0shot             the shared prompt, 0-shot (common.score)
  prompt_best[_s1, _s2]  step 1's chosen setting (OUT/step1_best.json), one system per --prompt_seeds
  lora_...               every adapter in --adapters whose name starts with --lora (default: the final setting,
                         all seeds + the full-data run if it exists), as in ood.py
Predictions: OUT/preds/<system>__<set>.npz (ids = test_id of each row, so rows pair with their original tweet;
the unperturbed test subset is saved as <system>__orig);
one line per system in OUT/runs.jsonl. Finished ones are skipped.

    python p3/robustness.py --out OUT [--sets para_test stress_no_location ...] [--prompt_seeds 0 1 2]
P1/P2 on the same sets (laptop, P1/P2 code next to this repo):
    python p3/ood_baselines.py --sets "stress_*.jsonl" "para_*.jsonl" --out results/step4bc
Then: python p3/robustness_report.py --pred_dirs OUT results/step4bc
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C


def load_set(name):
    """-> texts, labels, test_ids for a data/<name>.jsonl set, or the original test subset for 'orig'.
    (Saved as 'orig', not 'test', so these runs never mix with the step-2/3 test predictions in compare.py.)"""
    if name == "orig":
        texts, y, ids = C.load_subsets()["test"]
        return list(texts), np.asarray(y), np.asarray(ids)
    rows = [json.loads(l) for l in open(C.ROOT / "data" / f"{name}.jsonl", encoding="utf-8")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows]), np.array([r.get("test_id", i) for i, r in enumerate(rows)])


def default_sets():
    return [p.stem for p in sorted((C.ROOT / "data").glob("para_*.jsonl"))] + \
           [p.stem for p in sorted((C.ROOT / "data").glob("stress_*.jsonl"))]


def run_system(out, system, sets, predict_proba):
    todo = [s for s in sets if not (out / "preds" / f"{system}__{s}.npz").exists()]
    if not todo:
        return
    rec = {"system": system, "step": "4bc"}
    for s in todo:
        texts, y, ids = load_set(s)
        t0 = time.time()
        probs, pred = predict_proba(texts)
        C.save_preds(out, f"{system}__{s}", ids, y, probs=probs, pred=pred)
        rec[s] = C.evaluate(y, pred)
        rec[f"{s}_seconds"] = round(time.time() - t0, 1)
        print(f"{system:28s} {s:22s} macro-F1 {100 * rec[s]['macro_f1']:5.1f}  ({rec[f'{s}_seconds']:.0f}s)", flush=True)
    C.log_run(out, rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="*", help="data/<name>.jsonl stems (default: all para_* and stress_*)")
    ap.add_argument("--adapters", help="folder with LoRA adapters (default: OUT/adapters)")
    ap.add_argument("--lora", default="lora_r16_attn_mlp", help="adapter name prefix")
    ap.add_argument("--prompt_config", help="default: OUT/step1_best.json, else results/step1/step1_best.json")
    ap.add_argument("--prompt_seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--skip", nargs="*", default=[], help="systems to skip: base prompt lora")
    args = ap.parse_args()

    out = Path(args.out)
    sets = ["orig"] + (args.sets or default_sets())
    base, tok = C.load_model()

    if "base" not in args.skip:
        run_system(out, "base_0shot", sets, lambda t: (lambda p: (p, p.argmax(1)))(C.score(base, tok, t, progress=False)))

    cfg_path = Path(args.prompt_config or out / "step1_best.json")
    if not cfg_path.exists():  # fall back to the committed step-1 result
        cfg_path = C.ROOT / "results" / "step1" / "step1_best.json"
    if "prompt" not in args.skip and cfg_path.exists():
        from p3.prompting.config import PromptConfig
        from p3.prompting.llm import LLM
        from p3.prompting.predict import PromptClassifier, get_selector
        cfg = PromptConfig.load(str(cfg_path))
        llm = LLM(cfg.model, hf_model=base, tok=tok) if cfg.model == "qwen-0.5b" else LLM(cfg.model)
        selector = get_selector() if cfg.k > 0 else None
        for seed in (args.prompt_seeds if cfg.stochastic else [0]):
            clf = PromptClassifier(cfg.with_(seed=seed), llm=llm, selector=selector)

            def predict(texts, clf=clf):
                pred, probs, _ = clf.run(list(texts), progress=False)
                return probs, pred
            run_system(out, "prompt_best" + (f"_s{seed}" if seed else ""), sets, predict)
    elif "prompt" not in args.skip:
        print(f"no {cfg_path}: run step 1 (colab/step1_prompting.ipynb) first; prompt_best skipped")

    adapters = sorted(Path(args.adapters or out / "adapters").glob(f"{args.lora}*"))
    if "lora" not in args.skip:
        if not adapters:
            print(f"no adapters {args.lora}* in {args.adapters or out / 'adapters'}; LoRA skipped")
        from peft import PeftModel
        for a in adapters:
            model = PeftModel.from_pretrained(base, a).to(base.device)
            run_system(out, a.name, sets, lambda t, m=model: (lambda p: (p, p.argmax(1)))(C.score(m, tok, t, progress=False)))
            base = model.unload()


if __name__ == "__main__":
    main()
