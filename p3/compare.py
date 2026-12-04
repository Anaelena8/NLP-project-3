"""
Step 3: compare every system on the same tweets, in and out of domain, with uncertainty and cost.

Reads every results/*/preds/<system>__<condition>.npz and results/*/runs.jsonl (step 1 prompting results can be
dropped into results/step1/ in the same format and are picked up automatically). Seeds (<name>_s1, _s2, ...)
are grouped with <name> (= seed 0).

Writes results/step3/: table.md, compare.json, fig_f1_conditions.png, fig_cost.png.
Runs on a laptop CPU in seconds:   python p3/compare.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C

RES = C.ROOT / "results"
OUT = RES / "step3"
CONDS = {"test": "Test (tweets)", "ood_instagram": "Instagram captions", "ood_youtube": "YouTube comments"}
LABELS = {"p1_bow": "P1 bag-of-words + bigrams", "p2_gru": "P2 GRU, GloVe", "base_0shot": "Qwen 0.5B, 0-shot",
          "prompt_best": "Qwen 0.5B, best prompt (step 1)",
          "lora_r16_attn_mlp": "Qwen + LoRA, 10k tweets", "lora_r16_attn_mlp_full": "Qwen + LoRA, 45k tweets"}
ORDER = list(LABELS)
COLORS = {"test": "#2a78d6", "ood_instagram": "#eb6834", "ood_youtube": "#1baf7a"}   # validated categorical slots 1-3
MARKERS = {"test": "o", "ood_instagram": "s", "ood_youtube": "^"}


def group(system):
    return re.sub(r"_s\d+$", "", system)


def load():
    preds = defaultdict(lambda: defaultdict(dict))     # group -> condition -> system -> preds
    runs = {}
    for d in sorted(p for p in RES.iterdir() if p.is_dir() and p.name != "step3"):
        for f in sorted((d / "preds").glob("*__*.npz")):
            system, cond = f.stem.split("__")
            if cond in CONDS:
                preds[group(system)][cond][system] = C.load_preds(f)
        if (d / "runs.jsonl").exists():
            for line in open(d / "runs.jsonl"):
                r = json.loads(line)
                runs.setdefault(r["system"], {}).update(r)
    return preds, runs


def summarise(preds, runs):
    rows = {}
    for g, by_cond in preds.items():
        if "test" not in by_cond:
            continue                                     # dev-only runs (the sweep) are not compared here
        row = {"label": LABELS.get(g, g), "seeds": len(by_cond["test"])}
        for cond, systems in by_cond.items():
            f1 = [C.macro_f1(p["gold"], p["pred"]) for p in systems.values()]
            first = systems[sorted(systems)[0]]
            row[cond] = {"f1_mean": float(np.mean(f1)), "f1_sd": float(np.std(f1, ddof=1)) if len(f1) > 1 else None,
                         "ci95_seed0": C.evaluate(first["gold"], first["pred"])["ci95"],
                         "accuracy_mean": float(np.mean([np.mean(p["gold"] == p["pred"]) for p in systems.values()]))}
        r = [runs[s] for s in by_cond["test"] if s in runs]
        train = [x.get("train_seconds") for x in r if x.get("train_seconds")]
        test_s = [x.get("test_seconds") for x in r if x.get("test_seconds")]
        row["train_min"] = round(np.mean(train) / 60, 1) if train else None
        row["infer_s_per_1k"] = round(np.mean(test_s) / 2, 1) if test_s else None     # test subset = 2k tweets
        row["trainable"] = next((x["n_trainable"] for x in r if x.get("n_trainable")), None)
        hw = next((x["device"] for x in r if x.get("device")), None)
        row["hardware"] = "M4 laptop CPU" if hw in ("mps", "cpu") else hw
        rows[g] = row
    return dict(sorted(rows.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else len(ORDER)))


def paired(preds, a, b, cond="test"):
    """Seed-0 runs of two systems on the same tweets."""
    pa, pb = (preds[g][cond][sorted(preds[g][cond])[0]] for g in (a, b))
    assert (pa["gold"] == pb["gold"]).all()
    return C.paired_bootstrap(pa["gold"], pa["pred"], pb["pred"])


def fmt(c):
    if c is None:
        return "–"
    sd = f" ± {100 * c['f1_sd']:.1f}" if c["f1_sd"] is not None else ""
    return f"{100 * c['f1_mean']:.1f}{sd}"


def table(rows):
    head = ("| System | Seeds | Test macro-F1 | 95% CI (seed 0) | Instagram | YouTube | Drop Insta / YT "
            "| Trainable params | Train (min) | Inference (s / 1k tweets) | Hardware |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for g, r in rows.items():
        t = r["test"]
        params = f"{r['trainable'] / 1e6:.1f}M" if r["trainable"] else "–"
        drop = " / ".join(f"{100 * (r[c]['f1_mean'] - t['f1_mean']):+.1f}" if c in r else "–" for c in ("ood_instagram", "ood_youtube"))
        lines.append(f"| {r['label']} | {r['seeds']} | {fmt(t)} | [{100 * t['ci95_seed0'][0]:.1f}, {100 * t['ci95_seed0'][1]:.1f}] "
                     f"| {fmt(r.get('ood_instagram'))} | {fmt(r.get('ood_youtube'))} | {drop} "
                     f"| {params} | {r['train_min'] or '–'} "
                     f"| {r['infer_s_per_1k'] or '–'} | {r['hardware'] or '–'} |")
    return "\n".join(lines)


def figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb"})
    names = list(rows)
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(names) + 1.4))
    for k, (cond, label) in enumerate(CONDS.items()):
        y = np.arange(len(names)) + (k - 1) * 0.22
        for i, g in enumerate(names):
            c = rows[g].get(cond)
            if c is None:
                continue
            x = 100 * c["f1_mean"]
            if cond == "test":
                lo, hi = (100 * v for v in c["ci95_seed0"])
                ax.plot([lo, hi], [y[i], y[i]], color=COLORS[cond], lw=2, solid_capstyle="round")
            ax.scatter(x, y[i], s=64, marker=MARKERS[cond], color=COLORS[cond], edgecolor="#fcfcfb", lw=2, zorder=3,
                       label=label if i == 0 else None)
    ax.set_yticks(range(len(names)), [rows[g]["label"] for g in names], color="#0b0b0b")
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 (%)   ·   test bar = 95% bootstrap CI")
    ax.grid(axis="x", color="#e8e7e1", lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_f1_conditions.png", dpi=200)

    pts = [(g, r) for g, r in rows.items() if r["train_min"]]
    if pts:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for g, r in pts:
            ax.scatter(r["train_min"], 100 * r["test"]["f1_mean"], s=64, color=COLORS["test"], edgecolor="#fcfcfb", lw=2, zorder=3)
            ax.annotate(f"{r['label']}\n({r['hardware']})", (r["train_min"], 100 * r["test"]["f1_mean"]),
                        textcoords="offset points", xytext=(8, -4), fontsize=8, color="#52514e")
        ax.set_xscale("log")
        xs = [r["train_min"] for _, r in pts]
        ax.set_xlim(min(xs) / 2, max(xs) * 6)                     # room for the labels right of the points
        ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100) if min(xs) / 2 <= t <= max(xs) * 6]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Training time (minutes, log scale; P1/P2 on a laptop CPU, LoRA on a T4 GPU)")
        ax.set_ylabel("Test macro-F1 (%)")
        ax.grid(color="#e8e7e1", lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(OUT / "fig_cost.png", dpi=200)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    preds, runs = load()
    rows = summarise(preds, runs)
    pairs = {}
    for a, b in [("lora_r16_attn_mlp", "base_0shot"), ("lora_r16_attn_mlp_full", "lora_r16_attn_mlp"),
                 ("lora_r16_attn_mlp_full", "p2_gru"), ("lora_r16_attn_mlp_full", "p1_bow"),
                 ("lora_r16_attn_mlp", "p1_bow"), ("p2_gru", "p1_bow"),
                 ("prompt_best", "base_0shot"), ("lora_r16_attn_mlp", "prompt_best"),
                 ("lora_r16_attn_mlp_full", "prompt_best")]:
        for cond in CONDS:
            if all(cond in preds.get(g, {}) for g in (a, b)):
                pairs[f"{a} vs {b} ({cond})"] = paired(preds, a, b, cond)
    md = table(rows) + "\n\nPaired bootstrap, seed-0 runs, macro-F1 difference (A − B) in points:\n\n" + "\n".join(
        f"- {k}: {100 * v['diff']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}], P(A better) = {v['p_a_better']:.2f}"
        for k, v in pairs.items())
    (OUT / "table.md").write_text(md + "\n")
    (OUT / "compare.json").write_text(json.dumps({"systems": rows, "paired": pairs}, indent=1))
    figures(rows)
    print(md)


if __name__ == "__main__":
    main()
