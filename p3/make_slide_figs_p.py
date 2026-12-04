"""
Slide figures for steps 1, 4b, 4c and 5, in the style of p3/make_slide_figs.py (step 2).

    python p3/make_slide_figs_p.py   -> results/step1/slide1_prompting.png, results/step4bc/slide4b_para.png,
                                        results/step4bc/slide4c_stress.png, results/step5/slide5_selective.png
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
BLUE, GREY, ORANGE, INK, MUTED, BAND = "#2a78d6", "#a3a29c", "#eb6834", "#0b0b0b", "#52514e", "#f2f2f0"


def style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": "#e6e5df", "grid.linewidth": 0.8, "axes.axisbelow": True})


def summary_table(section):
    """Rows of one section of results/step1/step1_summary.md: {setting: (f1, sd)}."""
    out, on = {}, False
    for line in open(RES / "step1" / "step1_summary.md", encoding="utf-8"):
        if line.startswith("## "):
            on = line.strip() == f"## {section}"
            continue
        if on and line.startswith("| ") and not line.startswith(("| setting", "|---")):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            out[c[0]] = (float(c[1]), float(c[2]) if c[2] not in ("–", "") else 0.0)
    return out


def fig_step1(plt):
    ins, k, ch, od, st, sa = (summary_table(s) for s in ("instruction", "k", "choice", "order", "style", "sampling"))
    bars = [("0-shot\ntutorial", ins["tutorial"], GREY), ("0-shot\nminimal", ins["minimal"], BLUE),
            ("+ 40 random\nbalanced", k["40"], BLUE), ("40 most\nsimilar", ch["similar"], BLUE),
            ("most similar\nlast", od["similar_last"], BLUE), ("as chat\nturns", st["chat"], ORANGE)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.2, 3.1), gridspec_kw={"width_ratios": [2.1, 1]})
    x = np.arange(len(bars))
    ax.bar(x, [v for _, (v, _), _ in bars], width=0.62, color=[c for *_, c in bars])
    for i, (_, (v, e), _) in enumerate(bars):
        if e:
            ax.errorbar(i, v, yerr=e, color=MUTED, lw=1, capsize=3)
        ax.text(i, v + e + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.axhline(11.4, color=ORANGE, lw=1, ls=(0, (4, 3)))
    ax.text(-0.35, 12.0, "best prompt on test: 11.4", fontsize=7.5, color=MUTED, ha="left")
    ax.set_xticks(x, [b for b, *_ in bars], fontsize=7.4)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("dev macro-F1 (%)")
    ax.set_ylim(0, 25)
    ax.set_title("each step keeps the winner (dev, 1k)", fontsize=8.5, color=INK)

    order = [("score", "False / 1.0 / 1.0 / 1", None), ("greedy", "False / 1.0 / 1.0 / 1", None),
             ("T 0.3", "True / 0.3 / 1.0 / 1", None), ("T 0.7", "True / 0.7 / 1.0 / 1", None),
             ("T 1.0", "True / 1.0 / 1.0 / 1", None), ("T 1.5", "True / 1.5 / 1.0 / 1", None)]
    vals = [st["chat"][0]] + [sa[key][0] for _, key, _ in order[1:]]
    errs = [0] + [sa[key][1] for _, key, _ in order[1:]]
    cols = [ORANGE] + [GREY] * 5
    x2 = np.arange(len(order))
    ax2.bar(x2, vals, width=0.62, color=cols)
    for i, (v, e) in enumerate(zip(vals, errs)):
        if e:
            ax2.errorbar(i, v, yerr=e, color=MUTED, lw=1, capsize=2)
        ax2.text(i, v + e + 0.4, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax2.set_xticks(x2, [o for o, *_ in order], fontsize=7.2, rotation=35)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(0, 25)
    ax2.set_yticklabels([])
    ax2.set_title("score vs. generate", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "step1" / "slide1_prompting.png", dpi=220)
    plt.close(fig)


def seeds(rep, cond, key, base="lora_r16_attn_mlp"):
    v = [rep[cond][s][key] for s in (base, base + "_s1", base + "_s2") if s in rep[cond]]
    return 100 * np.mean(v), (100 * np.std(v, ddof=1) if len(v) > 1 else 0)


def fig_4b(plt):
    rows = [json.loads(l) for l in open(ROOT / "data" / "para_test.jsonl", encoding="utf-8")]
    rep = json.load(open(RES / "step4bc" / "report.json"))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    sims = np.array([r["sim"] for r in rows])
    ax.hist(sims, bins=np.arange(0.2, 1.01, 0.025), color=GREY)
    ax.hist(sims[sims >= 0.70], bins=np.arange(0.2, 1.01, 0.025), color=BLUE)
    ax.axvline(0.70, color=INK, lw=1, ls=(0, (3, 2)))
    ax.text(0.68, ax.get_ylim()[1] * 0.92, "kept ≥ 0.70\n→ 81%", ha="right", va="top", fontsize=7.5, color=INK)
    ax.set_xlabel("similarity to the original (MiniLM)")
    ax.set_ylabel("paraphrases")
    ax.set_title("1,200 paraphrases of 400 tweets", fontsize=8.5, color=INK)

    labels = ["prediction\nunchanged", "all paraphrases\nagree"]
    x = np.arange(2)
    b0 = [100 * rep["para_test"]["base_0shot"][k] for k in ("consistency", "all_agree")]
    l = [seeds(rep, "para_test", k) for k in ("consistency", "all_agree")]
    w = 0.26
    ax2.bar(x - w, b0, w, color=GREY, label="0-shot")
    ax2.bar(x, [m for m, _ in l], w, color=BLUE, label="LoRA 10k (3 seeds)")
    ax2.errorbar(x, [m for m, _ in l], yerr=[e for _, e in l], fmt="none", color=MUTED, lw=1, capsize=2)
    ax2.bar(x + w, [0, 0], w, color="none", edgecolor=ORANGE, hatch="///", label="best prompt (to run)")
    for i in range(2):
        ax2.text(i - w, b0[i] + 1.5, f"{b0[i]:.0f}", ha="center", fontsize=7.5, color=INK)
        ax2.text(i, l[i][0] + l[i][1] + 1.5, f"{l[i][0]:.0f}", ha="center", fontsize=7.5, color=INK)
        ax2.text(i + w, 3, "?", ha="center", fontsize=8, color=ORANGE)
    ax2.set_xticks(x, labels, fontsize=7.6)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(0, 118)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("% of kept paraphrases / tweets")
    ax2.legend(fontsize=6.2, frameon=False, loc="upper center", ncol=3, handlelength=1.2, columnspacing=0.8)
    ax2.set_title("same answer after rewording?", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "step4bc" / "slide4b_para.png", dpi=220)
    plt.close(fig)


def fig_4c(plt):
    rep = json.load(open(RES / "step4bc" / "report.json"))
    conds = [("stress_typos", "typos (10%)", GREY), ("stress_dehashtag", "# removed,\nwords kept", GREY),
             ("stress_no_location", "no '@ Place'", BLUE), ("stress_no_hashtags", "no hashtags", BLUE),
             ("stress_no_cues", "no '@ Place',\nno hashtags", ORANGE)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1, 1]})
    y = np.arange(len(conds))[::-1]
    d = [seeds(rep, c, "delta") for c, *_ in conds]
    ax.barh(y, [m for m, _ in d], height=0.55, color=[c for *_, c in conds])
    ax.errorbar([m for m, _ in d], y, xerr=[e for _, e in d], fmt="none", color=MUTED, lw=1, capsize=2)
    for yi, (m, e) in zip(y, d):
        ax.text(m - e - 0.05, yi, f"{m:+.1f}", ha="right", va="center", fontsize=7.5, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, [l for _, l, _ in conds], fontsize=7.6)
    ax.set_xlim(-1.8, 0.3)
    ax.grid(axis="x", color="#e6e5df")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ macro-F1, LoRA 10k (points, ±sd)")
    ax.set_title("overall: small drops", fontsize=8.5, color=INK)

    emo = ["📷", "📸", "🎄", "🇺🇸"]
    names = ["camera", "camera\nflash", "tree", "US flag"]
    x = np.arange(4)
    vals = [100 * np.nanmean([rep["stress_no_cues"][s].get("cue_f1_delta", {}).get(e, np.nan)
                              for s in ("lora_r16_attn_mlp", "lora_r16_attn_mlp_s1", "lora_r16_attn_mlp_s2")]) for e in emo]
    ax2.bar(x, vals, width=0.55, color=[ORANGE if v < -2 else GREY for v in vals])
    for i, v in enumerate(vals):
        ax2.text(i, v + (0.4 if v >= 0 else -0.4), (f"{v:+.0f}" if round(v) else "0"), ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.set_xticks(x, names, fontsize=7.6)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(-9, 5)
    ax2.set_ylabel("Δ F1 of that emoji (points)")
    ax2.set_title("both cues removed: cue emojis", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "step4bc" / "slide4c_stress.png", dpi=220)
    plt.close(fig)


def fig_5(plt):
    sel = json.load(open(RES / "step5" / "selective.json"))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
    cols = {"test": BLUE, "ood_instagram": GREY, "ood_youtube": ORANGE}
    nm = {"test": "test (tweets)", "ood_instagram": "Instagram", "ood_youtube": "YouTube"}
    for c in ("test", "ood_instagram", "ood_youtube"):
        d = np.load(RES / "step2" / "preds" / f"lora_r16_attn_mlp_full__{c}.npz", allow_pickle=True)
        conf, ok = d["probs"].max(1), d["probs"].argmax(1) == d["gold"]
        o = np.argsort(-conf)
        covs = np.linspace(0.1, 1, 19)
        acc = [100 * ok[o][: int(round(cv * len(ok)))].mean() for cv in covs]
        ax.plot(100 * covs, acc, color=cols[c], lw=2, label=nm[c])
        s = sel["selective"]["lora_r16_attn_mlp_full"][c]
        ax.plot(s["coverage"], s["acc_answered"], "o", color=cols[c], ms=5.5, mec="white", mew=1.2)
    ax.invert_xaxis()
    ax.set_xlabel("share of tweets answered (%)")
    ax.set_ylabel("accuracy on answered (%)")
    ax.set_ylim(15, 95)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("LoRA 45k: abstain when unsure\n(dot: threshold set on dev)", fontsize=8.5, color=INK)

    fl = sel["flips"]
    q = np.arange(4)
    w = 0.26
    for j, (c, lab, col) in enumerate([("para_test", "paraphrase", BLUE), ("stress_no_cues", "no cues", ORANGE),
                                       ("stress_typos", "typos", GREY)]):
        v = np.mean(fl[c]["flip_by_q"], 0)
        ax2.bar(q + (j - 1) * w, v, w, color=col, label=lab)
    ax2.set_xticks(q, ["lowest", "2nd", "3rd", "highest"], fontsize=7.6)
    ax2.tick_params(axis="x", length=0)
    ax2.set_xlabel("confidence quarter (original tweet)")
    ax2.set_ylabel("predictions that flip (%)")
    ax2.legend(fontsize=7, frameon=False, loc="upper right")
    ax2.set_title("LoRA 10k: unsure answers flip", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "step5" / "slide5_selective.png", dpi=220)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    fig_step1(plt)
    fig_4b(plt)
    fig_4c(plt)
    fig_5(plt)
    print("ok")


if __name__ == "__main__":
    main()
