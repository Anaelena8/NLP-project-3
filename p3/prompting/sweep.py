"""Step 1 experiments, one per question in the course notebook. All chosen on the dev subset.

    python -m p3.prompting.sweep --out OUT --experiment framing
    python -m p3.prompting.sweep --out OUT --experiment all      # every experiment, in order
    python -m p3.prompting.sweep --out OUT --experiment final    # best setting on test (+ OOD), 3 seeds

Each experiment changes ONE thing relative to the current base setting. The base starts as the
shared setup (= base_0shot) and takes over the winner (highest mean dev macro-F1 over seeds) of
every finished experiment, in this order:

    framing      mode (score / generate) x label format (letter / emoji / name), 0-shot -> reported only (base
                 keeps letters + scoring, the format LoRA uses, so prompting vs. LoRA stays comparable)
    instruction  tutorial / minimal / task / detailed, 0-shot                            -> instruction
    k            0, 1, 5, 10, 20, 40 demos (stratified, random order), 3 seeds           -> k
    choice       random / stratified / similar (TF-IDF) demos, 3 seeds                   -> choice
    order        random / grouped by label / most similar last, 3 seeds                  -> order
    style        demos inline in the system prompt vs. as chat turns, 3 seeds            -> style
    sampling     greedy; T 0.3 / 0.7 / 1.0 / 1.5; top-p 0.9; 5 samples + vote; 3 seeds  -> only if it beats the base
    models       the base setting with SmolLM2-360M, Llama-3.2-1B, Qwen2.5-1.5B            (reported, not adopted:
                                                                                         Qwen 0.5B stays, it is the LoRA base)
The base used for each experiment is written to OUT/step1_base.json; which runs belong to which
experiment to OUT/step1_experiments.json (read by analyze.py). Finished runs are skipped. Pass
--set KEY=VALUE to override the base by hand.

Choosing by the best dev mean has a winner's curse (P2: 23.5 on dev -> 22.4 fresh), which is why
the final setting is scored once on the separate test subset.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from p3.prompting.config import PromptConfig, parse_overrides
from p3.prompting.run import run_one

SEEDS = (0, 1, 2)
FEW_K = 20
OTHER_MODELS = ("smollm2-360m", "llama-1b", "qwen-1.5b")
EXPERIMENTS = ("framing", "instruction", "k", "choice", "order", "style", "sampling", "models")
# framing is reported, not adopted: the base keeps the shared multiple-choice letters with scoring, the format LoRA
# was trained on, so prompting and LoRA stay comparable (and a 0-shot comparison of a near-chance model is weak
# evidence for changing every later experiment).
ADOPT = {"framing": (), "instruction": ("instruction",), "k": ("k",),
         "choice": ("choice",), "order": ("order",), "style": ("style",),
         "sampling": ("mode", "do_sample", "temperature", "top_p", "n_samples"), "models": ()}


def _seeds(cfg: PromptConfig, seeds) -> list[PromptConfig]:
    return [cfg.with_(seed=s) for s in (seeds if cfg.stochastic else seeds[:1])]


def experiment_configs(name: str, base: PromptConfig, seeds=SEEDS, few_k: int = FEW_K,
                       models=OTHER_MODELS) -> list[PromptConfig]:
    base = base.with_(seed=0)
    zero = base.with_(k=0)
    few = base if base.k > 0 else base.with_(k=few_k)
    out: list[PromptConfig] = []
    if name == "framing":
        for fmt in ("letter", "emoji", "name"):
            for mode in ("score", "generate"):
                out += _seeds(zero.with_(label_format=fmt, mode=mode, do_sample=False, n_samples=1), seeds)
    elif name == "instruction":
        for ins in ("tutorial", "minimal", "task", "detailed"):
            out += _seeds(zero.with_(instruction=ins), seeds)
    elif name == "k":
        for k in (0, 1, 5, 10, 20, 40):
            out += _seeds(base.with_(k=k, choice="stratified", order="random"), seeds)
    elif name == "choice":
        for choice in ("random", "stratified", "similar"):
            out += _seeds(few.with_(choice=choice, order="random"), seeds)
    elif name == "order":
        for order in ("random", "grouped", "similar_last"):
            out += _seeds(few.with_(order=order), seeds)
    elif name == "style":
        for style in ("inline", "chat"):
            out += _seeds(few.with_(style=style), seeds)
    elif name == "sampling":
        g = base.with_(mode="generate", n_samples=1)
        out += _seeds(g.with_(do_sample=False), seeds)
        for t in (0.3, 0.7, 1.0, 1.5):
            out += _seeds(g.with_(do_sample=True, temperature=t, top_p=1.0), seeds)
        out += _seeds(g.with_(do_sample=True, temperature=1.0, top_p=0.9), seeds)
        out += _seeds(g.with_(do_sample=True, temperature=0.7, top_p=1.0, n_samples=5), seeds)
    elif name == "models":
        for m in models:
            out += _seeds(base.with_(model=m), seeds)
    else:
        raise ValueError(f"unknown experiment {name!r}")
    return out


# ---------- reading results ----------
def load_runs(out) -> dict:
    """runs.jsonl merged per system (resumed runs add lines), step-1 runs only."""
    path = Path(out) / "runs.jsonl"
    runs: dict = {}
    if path.exists():
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("step") == 1:
                runs.setdefault(r["system"], {}).update(r)
    return runs


def group_of(system: str) -> str:
    return re.sub(r"_s\d+$", "", system)


def dev_score(runs: dict, cfg: PromptConfig, seeds=SEEDS) -> float | None:
    """Mean dev macro-F1 over the seeds of one setting (None if any is missing)."""
    scores = []
    for c in _seeds(cfg, seeds):
        r = runs.get(c.system, {})
        if "dev" not in r:
            return None
        scores.append(r["dev"]["macro_f1"])
    return float(np.mean(scores))


def load_membership(out) -> dict:
    path = Path(out) / "step1_experiments.json"
    return json.loads(path.read_text()) if path.exists() else {}


def current_base(out, start: PromptConfig | None = None, upto: str | None = None, seeds=SEEDS,
                 verbose: bool = False) -> PromptConfig:
    """Shared default + the winner of each finished experiment before `upto`."""
    base = (start or PromptConfig()).with_(seed=0)
    runs, members = load_runs(out), load_membership(out)
    for exp in EXPERIMENTS:
        if exp == upto:
            break
        if exp not in members or not ADOPT[exp]:
            continue
        # The base comes first, so on a tie nothing changes; otherwise the first best in experiment order.
        cands = list(dict.fromkeys([base] + [PromptConfig.from_dict(d).with_(seed=0) for d in members[exp]]))
        scored = [(dev_score(runs, c, seeds), c) for c in cands]
        if any(s is None for s, c in scored if c != base):
            if verbose:
                print(f"  {exp}: not finished, base unchanged")
            continue
        best_score, best = None, base
        for sc, c in scored:
            if sc is not None and (best_score is None or sc > best_score + 1e-12):
                best_score, best = sc, c
        base = base.with_(**{f: getattr(best, f) for f in ADOPT[exp]})
        if verbose:
            print(f"  after {exp}: {', '.join(f'{f}={getattr(base, f)}' for f in ADOPT[exp])} "
                  f"(dev macro-F1 {100 * best_score:.1f})")
    return base


def record_membership(out, name: str, cfgs: list[PromptConfig]) -> None:
    path = Path(out) / "step1_experiments.json"
    data = load_membership(out)
    data[name] = [c.to_dict() for c in cfgs]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def run_final(out, base: PromptConfig, seeds=SEEDS, batch_size: int = 16, ood: bool = True) -> None:
    """The chosen setting, once, on test (+ the OOD sets of step 4a), as system `prompt_best`."""
    base.save(str(Path(out) / "step1_best.json"))
    print("final setting:", base.system)
    splits = ["test"] + ([p.stem for p in sorted((Path(__file__).resolve().parents[2] / "data").glob("ood_*.jsonl"))]
                         if ood else [])
    for c in _seeds(base, seeds):
        for split in splits:
            run_one(c, out, split, system="prompt_best" + (f"_s{c.seed}" if c.seed else ""),
                    batch_size=batch_size, experiment="final")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experiment", required=True, choices=EXPERIMENTS + ("all", "final"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override the base by hand")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--few_k", type=int, default=FEW_K)
    ap.add_argument("--models", nargs="*", default=list(OTHER_MODELS))
    ap.add_argument("--limit", type=int, help="first N dev tweets only (smoke test; base is not adapted)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--dry_run", action="store_true", help="only list the settings")
    a = ap.parse_args()

    out, seeds = Path(a.out), tuple(a.seeds)
    start = PromptConfig().with_(**parse_overrides(a.set))
    if a.experiment == "final":
        run_final(out, current_base(out, start, seeds=seeds, verbose=True), seeds, a.batch_size)
        return
    for name in (EXPERIMENTS if a.experiment == "all" else (a.experiment,)):
        base = start if a.limit else current_base(out, start, upto=name, seeds=seeds, verbose=True)
        cfgs = experiment_configs(name, base, seeds, a.few_k, tuple(a.models))
        print(f"== {name}: {len(cfgs)} runs, base = {base.system}", flush=True)
        if a.dry_run:
            print("\n".join("   " + c.system for c in cfgs))
            continue
        if not a.limit:
            record_membership(out, name, cfgs)
            base.save(str(out / "step1_base.json"))
        for c in sorted(cfgs, key=lambda c: c.model != base.model):  # one model load per model
            try:
                run_one(c, out, "dev", limit=a.limit, batch_size=a.batch_size, experiment=name)
            except (OSError, ValueError) as e:  # e.g. gated Llama without an HF token: keep going
                print(f"[failed] {c.system}: {type(e).__name__}: {str(e)[:200]}", flush=True)


if __name__ == "__main__":
    main()
