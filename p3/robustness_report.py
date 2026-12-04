"""
Steps 4b + 4c report: how much each system's macro-F1 changes, and how often its prediction changes, when the same
tweets are paraphrased (4b) or lose their surface cues / get typos (4c).

Reads <dir>/preds/<system>__<set>.npz from every --pred_dirs folder (Colab OUT for the LLMs, results/step4bc for
P1/P2) and the row information in data/para_test.jsonl and data/stress_*.jsonl. Each perturbed row is paired with
the same system's prediction on its original tweet (<system>__orig, or __test for P1/P2; matched by test_id), so:
  - F1 orig / F1 pert   macro-F1 on exactly the same tweets before and after
  - delta               F1 pert - F1 orig, with a paired bootstrap 95% CI over tweets (seed 0 run)
  - consistency         share of rows where the prediction did not change (does not need the gold label;
                        a model can be consistently wrong)
  - 4b only: all-agree  share of tweets whose original and all kept paraphrases get the same prediction
  - 4c only: the same on the changed tweets only (a perturbation that doesn't touch a tweet can't change it)
Seeds (<name>_s1, _s2) are averaged (mean ± sd over seeds).

    python p3/robustness_report.py --pred_dirs OUT results/step4bc     # writes results/step4bc/report.md + figures
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C

ORDER = ["p1_bow", "p2_gru", "base_0shot", "prompt_best", "lora_r16_attn_mlp", "lora_r16_attn_mlp_full"]
LABELS = {"p1_bow": "P1 bag-of-words", "p2_gru": "P2 GRU", "base_0shot": "Qwen 0-shot",
          "prompt_best": "Qwen best prompt", "lora_r16_attn_mlp": "Qwen + LoRA 10k", "lora_r16_attn_mlp_full": "Qwen + LoRA 45k"}
# Categorical slots 1-6, validated (validate_palette.js, light): CVD worst adjacent ΔE 11.8. Contrast < 3:1 for some,
# so every figure also has a legend, distinct markers and the tables in report.md.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
CUE_EMOJIS = {10: "📷", 18: "📸", 17: "🎄", 11: "🇺🇸"}
COND_LABELS = {"para_test": "paraphrases (4b)", "stress_no_location": "no '@ Place'", "stress_dehashtag": "# removed, words kept",
               "stress_no_hashtags": "no hashtags", "stress_no_cues": "no '@ Place', no hashtags", "stress_typos": "typos (10% of words)"}


def group(system):
    return re.sub(r"_s\d+$", "", system)


def load_preds(dirs):
    preds = defaultdict(dict)   # system -> set -> npz dict
    for d in dirs:
        for f in sorted((Path(d) / "preds").glob("*__*.npz")):
            system, cond = f.stem.split("__")
            if cond in ("orig", "test") or cond.startswith(("para_", "stress_")):
                preds[system][cond] = C.load_preds(f)
    return preds


def load_rows(name):
    return [json.loads(l) for l in open(C.ROOT / "data" / f"{name}.jsonl", encoding="utf-8")]


def compare(gold, orig, pert, seed_boot=True):
    res = {"f1_orig": C.macro_f1(gold, orig), "f1_pert": C.macro_f1(gold, pert), "consistency": float(np.mean(orig == pert)),
           "n": int(len(gold))}
    res["delta"] = res["f1_pert"] - res["f1_orig"]
    if seed_boot:
        b = C.paired_bootstrap(gold, pert, orig)
        res["delta_ci"] = b["ci95"]
    return res


def per_class_delta(gold, orig, pert):
    labs = list(CUE_EMOJIS)
    a = f1_score(gold, orig, labels=labs, average=None, zero_division=0)
    b = f1_score(gold, pert, labels=labs, average=None, zero_division=0)
    return {CUE_EMOJIS[l]: float(y - x) for l, x, y in zip(labs, a, b)}


def evaluate_set(name, preds):
    rows = load_rows(name)
    gold = np.array([r["label"] for r in rows])
    tid = np.array([r["test_id"] for r in rows])
    is_para = name.startswith("para_")
    keep = np.array([r.get("keep", True) for r in rows])
    changed = np.array([r.get("changed", True) for r in rows])
    out = {}
    for system, by_set in preds.items():
        t = by_set.get("orig", by_set.get("test"))   # LLMs: __orig (robustness.py); P1/P2: __test (ood_baselines.py)
        if name not in by_set or t is None:
            continue
        orig_of = dict(zip(t["ids"].tolist(), t["pred"].tolist()))
        if not all(i in orig_of for i in tid):
            continue
        orig = np.array([orig_of[i] for i in tid])
        pert = by_set[name]["pred"]
        m = keep if is_para else np.ones(len(rows), bool)
        r = compare(gold[m], orig[m], pert[m], seed_boot=not re.search(r"_s\d+$", system))
        if is_para:
            agree = defaultdict(list)
            for i, o, p in zip(tid[m], orig[m], pert[m]):
                agree[i].append(o == p)
            r["all_agree"] = float(np.mean([all(v) for v in agree.values()]))
        else:
            c = changed
            r["changed_share"] = float(c.mean())
            r["changed"] = compare(gold[c], orig[c], pert[c], seed_boot=False)
            r["cue_f1_delta"] = per_class_delta(gold, orig, pert)
        out[system] = r
    return out


def mean_sd(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    return f"{100 * np.mean(vals):+.1f}" + (f" ± {100 * np.std(vals, ddof=1):.1f}" if len(vals) > 1 else "")


def pct(vals):
    return f"{100 * np.mean(vals):.0f}%" + (f" ± {100 * np.std(vals, ddof=1):.0f}" if len(vals) > 1 else "")


def by_group(results):
    g = defaultdict(list)
    for system, r in results.items():
        g[group(system)].append((system, r))
    return dict(sorted(g.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else len(ORDER)))


def table(name, results):
    is_para = name.startswith("para_")
    head = ["System", "Seeds", "F1 orig", "F1 pert", "Δ F1", "Δ 95% CI (seed 0)", "Consistency"]
    head += ["All paraphrases agree"] if is_para else ["Consistency (changed tweets)", "Δ F1 " + " ".join(CUE_EMOJIS.values())]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g, items in by_group(results).items():
        rs = [r for _, r in items]
        seed0 = next((r for s, r in items if "delta_ci" in r), None)
        cells = [LABELS.get(g, g), str(len(rs)), f"{100 * np.mean([r['f1_orig'] for r in rs]):.1f}",
                 f"{100 * np.mean([r['f1_pert'] for r in rs]):.1f}", mean_sd([r["delta"] for r in rs]),
                 f"[{100 * seed0['delta_ci'][0]:+.1f}, {100 * seed0['delta_ci'][1]:+.1f}]" if seed0 else "–",
                 pct([r["consistency"] for r in rs])]
        if is_para:
            cells.append(pct([r["all_agree"] for r in rs]))
        else:
            cells.append(pct([r["changed"]["consistency"] for r in rs]))
            cells.append(" ".join(f"{100 * np.mean([r['cue_f1_delta'][e] for r in rs]):+.0f}" for e in CUE_EMOJIS.values()))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paraphrase_quality():
    path = C.ROOT / "data" / "para_test.jsonl"
    if not path.exists():
        return "_No paraphrases yet: run `python p3/paraphrase_build.py` (Colab)._"
    rows = load_rows("para_test")
    k = [r for r in rows if r["keep"]]
    lines = [f"- {len(rows)} paraphrases of {len({r['test_id'] for r in rows})} tweets; **{len(k)} kept "
             f"({100 * len(k) / len(rows):.0f}%)** by the automatic filter (similarity ≥ 0.70, not identical, length ×0.5–2, no refusal).",
             f"- Median similarity to the original {np.median([r['sim'] for r in rows]):.2f} (kept: {np.median([r['sim'] for r in k]):.2f}); "
             f"median share of original words kept {np.median([r['overlap'] for r in rows]):.2f}; median length ratio "
             f"{np.median([r['len_ratio'] for r in rows]):.2f}.",
             f"- Flags: {sum(r['identical'] for r in rows)} identical, {sum(r['emoji_added'] for r in rows)} added an emoji "
             f"(removed), {sum(r['refusal'] for r in rows)} refusals/chatter."]
    hc = C.ROOT / "data" / "para_handcheck.csv"
    if hc.exists():
        filled = [r for r in csv.DictReader(open(hc, encoding="utf-8")) if r["meaning_kept"].strip()]
        if filled:
            cols = ["meaning_kept", "emoji_still_fits", "fluent"]
            means = {c: np.mean([float(r[c]) for r in filled]) for c in cols}
            lines.append(f"- Hand check ({len(filled)} pairs): meaning kept {100 * means['meaning_kept']:.0f}%, emoji still fits "
                         f"{100 * means['emoji_still_fits']:.0f}%, fluent {100 * means['fluent']:.0f}%.")
        else:
            lines.append("- Hand check: `data/para_handcheck.csv` not filled in yet.")
    return "\n".join(lines)


def figure(all_results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = [c for c in COND_LABELS if c in all_results]
    groups = [g for g in ORDER if any(g in by_group(all_results[c]) for c in conds)]
    groups += sorted({g for c in conds for g in by_group(all_results[c])} - set(groups))
    fig, ax = plt.subplots(figsize=(7.2, 0.6 * len(conds) * max(1, len(groups)) / 3 + 1.8))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#e6e6e6")
    ax.tick_params(colors="#6b6b6b", labelsize=9)
    step = 0.8 / max(1, len(groups))
    for gi, g in enumerate(groups):
        xs, ys = [], []
        for ci, c in enumerate(conds):
            items = by_group(all_results[c]).get(g)
            if items:
                xs.append(100 * np.mean([r["delta"] for _, r in items]))
                ys.append(ci - 0.4 + step * (gi + 0.5))
        ax.scatter(xs, ys, s=64, color=COLORS[gi % len(COLORS)], marker=MARKERS[gi % len(MARKERS)], edgecolor="white",
                   linewidth=2, zorder=3, label=LABELS.get(g, g))
    ax.axvline(0, color="#9c9c9c", lw=1, zorder=1)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([COND_LABELS[c] for c in conds], color="#1f1f1f")
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("change in macro-F1 vs. the original tweets (points, mean over seeds)", color="#6b6b6b", fontsize=9)
    ax.set_title("Steps 4b + 4c · robustness to paraphrases and surface perturbations", loc="left", color="#1f1f1f", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dirs", nargs="+", required=True)
    ap.add_argument("--report", default=str(C.ROOT / "results" / "step4bc"))
    args = ap.parse_args()
    preds = load_preds(args.pred_dirs)
    sets = sorted({s for by in preds.values() for s in by if s not in ("orig", "test")}, key=lambda s: list(COND_LABELS).index(s) if s in COND_LABELS else 99)
    report = Path(args.report)
    all_results = {s: evaluate_set(s, preds) for s in sets}
    all_results = {s: r for s, r in all_results.items() if r}

    lines = ["# Steps 4b + 4c: paraphrases and surface perturbations\n",
             "Every perturbed tweet is compared with the same system's prediction on its original tweet. F1 in points; "
             "Δ = perturbed − original (negative = worse); consistency = prediction unchanged.\n",
             "## 4b. Paraphrase quality\n", paraphrase_quality() + "\n"]
    for s, res in all_results.items():
        lines += [f"## {COND_LABELS.get(s, s)} (`{s}`)\n", table(s, res) + "\n"]
    if all_results:
        figure(all_results, report / "fig_robustness.png")
        lines.append("![robustness](fig_robustness.png)\n")
    report.mkdir(parents=True, exist_ok=True)
    (report / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (report / "report.json").write_text(json.dumps(all_results, indent=1, default=float))
    print(f"wrote {report / 'report.md'}")


if __name__ == "__main__":
    main()
