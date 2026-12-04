"""
Slide figure for step 2 (LoRA sweep + more data), in the style of the Project 2 slide figures.
The step 3 / 4a figures come from p3/compare.py.

    python p3/make_slide_figs.py      -> results/step3/slide2_lora.png
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3 import common as C

RES = C.ROOT / "results"
BLUE, GREY, ORANGE = "#2a78d6", "#a3a29c", "#eb6834"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {}
    for line in open(RES / "step2" / "runs.jsonl"):
        r = json.loads(line)
        runs.setdefault(r["system"], {}).update(r)
    bars = [("base model\n0-shot", "base_0shot", GREY), ("rank 4\nattention", "lora_r4_attn", GREY),
            ("rank 16\nattention", "lora_r16_attn", GREY), ("rank 4\nattn + MLP", "lora_r4_attn_mlp", GREY),
            ("rank 16\nattn + MLP", "lora_r16_attn_mlp", BLUE), ("rank 16\nattn + MLP\n45k tweets", "lora_r16_attn_mlp_full", ORANGE)]
    seeds = {"lora_r16_attn_mlp": ["lora_r16_attn_mlp", "lora_r16_attn_mlp_s1", "lora_r16_attn_mlp_s2"]}
    vals, errs = [], []
    for _, s, _ in bars:
        f = [100 * runs[x]["dev"]["macro_f1"] for x in seeds.get(s, [s])]
        vals.append(np.mean(f))
        errs.append(np.std(f, ddof=1) if len(f) > 1 else 0)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    x = np.arange(len(bars))
    ax.bar(x, vals, width=0.62, color=[c for *_, c in bars])
    for i, e in enumerate(errs):
        if e:                                          # only the setting with 3 seeds has an error bar
            ax.errorbar(i, vals[i], yerr=e, color="#52514e", lw=1, capsize=3)
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(i, v + e + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color="#0b0b0b")
    ax.axvspan(0.5, 4.5, color="#f2f2f0", zorder=-1)
    ax.text(2.5, 25.5, "sweep: 10k tweets, 1 epoch", ha="center", fontsize=8, color="#52514e")
    ax.set_xticks(x, [l for l, *_ in bars], fontsize=8)
    ax.set_ylabel("dev macro-F1 (%)")
    ax.set_ylim(0, 27)
    ax.grid(axis="y", color="#e8e7e1", lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Qwen2.5-0.5B + LoRA · dev subset (1k) · best setting: 3 seeds, ±1 sd", fontsize=8.5, color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(RES / "step3" / "slide2_lora.png", dpi=220)


if __name__ == "__main__":
    main()
