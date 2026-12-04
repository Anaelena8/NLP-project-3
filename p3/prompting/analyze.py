"""Step 1 tables and figures, from OUT/runs.jsonl and OUT/step1_experiments.json.

    python -m p3.prompting.analyze --out OUT          # writes OUT/step1_summary.md + OUT/step1_figures/*.png

One table per experiment (dev subset): mean macro-F1 over seeds, sd / min / max over seeds, the
95% bootstrap CI over tweets (mean of the per-seed CIs), accuracy, unparseable rate, prompt length
and seconds per 1k tweets. Two kinds of uncertainty, both reported:
    - seed spread: how much the choice/order of the demos or the sampling noise moves the score
      (this *is* the answer to "does the order/choice matter?" when it's larger than the effect)
    - bootstrap CI over tweets: how much the score would move with other tweets
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from p3.prompting.config import PromptConfig
from p3.prompting.sweep import _seeds, current_base, load_membership, load_runs

BLUE, BLUE_LIGHT, INK, INK_2, GRID = "#257de0", "#9dc8f7", "#1f1f1f", "#6b6b6b", "#e6e6e6"
FIELDS = [f for f in PromptConfig().to_dict() if f != "seed"]


def experiment_table(runs: dict, cfgs: list[PromptConfig]) -> pd.DataFrame:
    settings = list(dict.fromkeys(c.with_(seed=0) for c in cfgs))
    varying = [f for f in FIELDS if len({getattr(c, f) for c in settings}) > 1] or ["model"]
    rows = []
    for s in settings:
        rs = [runs[c.system] for c in _seeds(s, sorted({c.seed for c in cfgs if c.with_(seed=0) == s}))
              if "dev" in runs.get(c.system, {})]
        if not rs:
            continue
        f1 = np.array([r["dev"]["macro_f1"] for r in rs])
        rows.append({
            "setting": " / ".join(str(getattr(s, f)) for f in varying),
            **{f: getattr(s, f) for f in varying},
            "macro_f1": f1.mean(), "sd": f1.std(ddof=1) if len(f1) > 1 else np.nan,
            "min": f1.min(), "max": f1.max(), "seeds": len(f1), "f1_seeds": f1.tolist(),
            "ci_low": np.mean([r["dev"]["ci95"][0] for r in rs]),
            "ci_high": np.mean([r["dev"]["ci95"][1] for r in rs]),
            "accuracy": np.mean([r["dev"]["accuracy"] for r in rs]),
            "unparseable": np.mean([r["dev"]["unparseable"] for r in rs]),
            "prompt_tokens": np.mean([r.get("avg_prompt_tokens", np.nan) for r in rs]),
            "sec_per_1k": np.mean([r.get("dev_seconds", np.nan) for r in rs]),  # dev subset = 1k tweets
        })
    return pd.DataFrame(rows)


def to_markdown(t: pd.DataFrame) -> str:
    head = ["setting", "macro-F1", "sd", "min–max", "seeds", "95% CI", "acc", "unparseable", "prompt tokens", "s / 1k"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in t.iterrows():
        sd = "–" if np.isnan(r["sd"]) else f"{100 * r['sd']:.1f}"
        lines.append("| " + " | ".join([
            str(r["setting"]), f"{100 * r['macro_f1']:.1f}", sd, f"{100 * r['min']:.1f}–{100 * r['max']:.1f}",
            str(r["seeds"]), f"[{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}]", f"{100 * r['accuracy']:.1f}",
            f"{100 * r['unparseable']:.1f}%", f"{r['prompt_tokens']:.0f}", f"{r['sec_per_1k']:.1f}"]) + " |")
    return "\n".join(lines)


def plot(name: str, t: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    is_k = name == "k"
    fig, ax = plt.subplots(figsize=(6.4, 3.6) if is_k else (6.4, 0.45 * len(t) + 1.4))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    if is_k:
        t = t.sort_values("k")
        for _, r in t.iterrows():
            ax.scatter([r["k"]] * len(r["f1_seeds"]), 100 * np.array(r["f1_seeds"]), s=22, color=BLUE_LIGHT,
                       edgecolor="white", linewidth=1, zorder=2)
        ax.plot(t["k"], 100 * t["macro_f1"], color=BLUE, lw=2, marker="o", ms=8, zorder=3,
                markeredgecolor="white", markeredgewidth=2)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks(t["k"].tolist())
        ax.set_xticklabels([str(int(k)) for k in t["k"]])
        ax.set_xlabel("number of demonstrations k  (line: mean over seeds, dots: seeds)", color=INK_2, fontsize=9)
        ax.set_ylabel("macro-F1 (dev)", color=INK_2, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
    else:
        for y, (_, r) in enumerate(t.iterrows()):
            ax.hlines(y, 100 * r["ci_low"], 100 * r["ci_high"], color=BLUE_LIGHT, lw=2, zorder=1)
            ax.scatter(100 * np.array(r["f1_seeds"]), [y] * len(r["f1_seeds"]), s=22, color=BLUE_LIGHT,
                       edgecolor="white", linewidth=1, zorder=2)
            ax.scatter([100 * r["macro_f1"]], [y], s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
            ax.text(100 * r["ci_high"] + 0.3, y, f"{100 * r['macro_f1']:.1f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t["setting"], color=INK)
        ax.invert_yaxis()
        ax.set_xlabel("macro-F1 (dev): mean (dark), seeds (light dots), 95% bootstrap CI (bar)", color=INK_2, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Step 1 · {name}", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_figures", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    runs, members = load_runs(out), load_membership(out)
    if not members:
        raise SystemExit(f"no step-1 experiments in {out}")

    lines = ["# Step 1: prompting results (dev subset, 1,000 tweets)\n",
             "All numbers in points (×100). sd and min–max over seeds; CI = 95% bootstrap over tweets "
             "(mean of the per-seed CIs). s / 1k = inference seconds per 1,000 tweets.\n"]
    for name, dicts in members.items():
        cfgs = [PromptConfig.from_dict(d) for d in dicts]
        t = experiment_table(runs, cfgs)
        if t.empty:
            continue
        if name == "k":
            t = t.sort_values("k")
        done = sum("dev" in runs.get(c.system, {}) for c in cfgs)
        lines.append(f"## {name}\n")
        if done < len(cfgs):
            lines.append(f"_{done} of {len(cfgs)} runs finished._\n")
        lines.append(to_markdown(t) + "\n")
        if not a.no_figures:
            plot(name, t, out / "step1_figures" / f"{name}.png")
            lines.append(f"![{name}](step1_figures/{name}.png)\n")
    best = current_base(out)
    lines.append(f"## Chosen setting\n\n`{best.system}`\n\n```json\n{best.to_dict()}\n```\n")
    final = {s: r for s, r in runs.items() if s.startswith("prompt_best")}
    if final:
        lines.append("## Final setting on test and OOD (3 seeds)\n")
        for split in ("test", "ood_instagram", "ood_youtube"):
            f1 = [r[split]["macro_f1"] for r in final.values() if split in r]
            if f1:
                lines.append(f"- {split}: macro-F1 {100 * np.mean(f1):.1f}"
                             + (f" ± {100 * np.std(f1, ddof=1):.1f}" if len(f1) > 1 else "") + f" ({len(f1)} seeds)")
    (out / "step1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'step1_summary.md'}")


if __name__ == "__main__":
    main()
