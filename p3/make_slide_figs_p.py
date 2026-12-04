"""
Slide figures for steps 1, 4b, 4c and 5, in the style of p3/make_slide_figs.py (step 2).

    python p3/make_slide_figs_p.py   -> results/step1/slide1_prompting.png, results/step4bc/slide4b_para.png,
                                        results/step4bc/slide4c_stress.png, results/step4bc/slide4bc_robustness.png, results/step5/slide5_selective.png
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


P1C, P2C = "#c4c3bc", "#6f6e69"
SYS = [("p1_bow", "P1 bag-of-words", P1C), ("p2_gru", "P2 GRU (3 seeds)", P2C), ("lora_r16_attn_mlp", "LoRA 10k (3 seeds)", BLUE)]


def seeds(rep, cond, key, base="lora_r16_attn_mlp", sub=None):
    names = {"p2_gru": ["p2_gru_s0", "p2_gru_s1", "p2_gru_s2"], "p1_bow": ["p1_bow"]}.get(base, [base, base + "_s1", base + "_s2"])
    v = []
    for s in names:
        if s in rep[cond]:
            r = rep[cond][s]
            v.append(r[sub][key] if sub else r[key])
    return 100 * np.mean(v), (100 * np.std(v, ddof=1) if len(v) > 1 else 0)


def fig_4b(plt):
    rows = [json.loads(l) for l in open(ROOT / "data" / "para_test.jsonl", encoding="utf-8")]
    rep = json.load(open(RES / "step4bc" / "report.json"))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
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
    w = 0.2
    for j, (sysn, lab, col) in enumerate(SYS):
        l = [seeds(rep, "para_test", k, sysn) for k in ("consistency", "all_agree")]
        xs = x + (j - 1.5) * w
        ax2.bar(xs, [m for m, _ in l], w, color=col, label=lab)
        if l[0][1]:
            ax2.errorbar(xs, [m for m, _ in l], yerr=[e for _, e in l], fmt="none", color=MUTED, lw=1, capsize=2)
        for xi, (m, e) in zip(xs, l):
            ax2.text(xi, m + e + 1.5, f"{m:.0f}", ha="center", fontsize=7, color=INK)
    ax2.bar(x + 1.5 * w, [0, 0], w, color="none", edgecolor=ORANGE, hatch="///", label="best prompt (running)")
    for i in range(2):
        ax2.text(i + 1.5 * w, 3, "?", ha="center", fontsize=8, color=ORANGE)
    ax2.set_xticks(x, labels, fontsize=7.6)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(0, 125)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("% of kept paraphrases / tweets")
    ax2.legend(fontsize=6.2, frameon=False, loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.8)
    ax2.set_title("same answer after rewording?", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "step4bc" / "slide4b_para.png", dpi=220)
    plt.close(fig)


def fig_4c(plt):
    rep = json.load(open(RES / "step4bc" / "report.json"))
    conds = [("stress_typos", "typos (10%)"), ("stress_dehashtag", "# removed,\nwords kept"),
             ("stress_no_location", "no '@ Place'"), ("stress_no_hashtags", "no hashtags"),
             ("stress_no_cues", "no '@ Place',\nno hashtags")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
    y = np.arange(len(conds))[::-1]
    h = 0.26
    for j, (sysn, lab, col) in enumerate(SYS):
        d = [seeds(rep, c, "delta", sysn) for c, _ in conds]
        ys = y + (1 - j) * h
        ax.barh(ys, [m for m, _ in d], height=h, color=col, label=lab)
        if any(e for _, e in d):
            ax.errorbar([m for m, _ in d], ys, xerr=[e for _, e in d], fmt="none", color=MUTED, lw=0.8, capsize=1.5)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, [l for _, l in conds], fontsize=7.4)
    ax.set_xlim(-2.2, 0.6)
    ax.grid(axis="x", color="#e6e5df")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ macro-F1 (points, ±sd over seeds)")
    ax.set_title("overall: small drops", fontsize=8.5, color=INK)

    emo = ["📷", "📸", "🎄", "🇺🇸"]
    names = ["camera", "camera\nflash", "tree", "US flag"]
    x = np.arange(4)
    w = 0.26
    for j, (sysn, lab, col) in enumerate(SYS):
        names_s = {"p2_gru": ["p2_gru_s0", "p2_gru_s1", "p2_gru_s2"], "p1_bow": ["p1_bow"]}.get(sysn, [sysn, sysn + "_s1", sysn + "_s2"])
        vals = [100 * np.nanmean([rep["stress_no_cues"][s]["cue_f1_delta"][e] for s in names_s if s in rep["stress_no_cues"]]) for e in emo]
        xs = x + (j - 1) * w
        ax2.bar(xs, vals, w, color=col, label=lab)
        for xi, v in zip(xs, vals):
            if abs(v) >= 4:
                ax2.text(xi, v + (0.4 if v >= 0 else -0.4), f"{v:+.0f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.8, color=INK)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.set_xticks(x, names, fontsize=7.6)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(-16, 8)
    ax2.set_ylabel("Δ F1 of that emoji (points)")
    ax2.legend(fontsize=6.5, frameon=False, loc="lower left", handlelength=1.0)
    ax2.set_title("both cues removed: cue emojis", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "step4bc" / "slide4c_stress.png", dpi=220)
    plt.close(fig)


def fig_4bc(plt):
    """One figure for the combined 4b + 4c slide: answers unchanged and F1 change, per system and condition."""
    rep = json.load(open(RES / "step4bc" / "report.json"))
    conds = [("para_test", "paraphrased\n(4b)", None), ("stress_no_cues", "no '@ Place',\nno hashtags (4c)", "changed"),
             ("stress_typos", "typos\n(4c control)", "changed")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(conds))
    w = 0.2
    for j, (sysn, lab, col) in enumerate(SYS):
        v = [seeds(rep, c, "consistency", sysn, sub) for c, _, sub in conds]
        xs = x + (j - 1.5) * w
        ax.bar(xs, [m for m, _ in v], w, color=col, label=lab)
        if any(e for _, e in v):
            ax.errorbar(xs, [m for m, _ in v], yerr=[e for _, e in v], fmt="none", color=MUTED, lw=1, capsize=2)
        for xi, (m, e) in zip(xs, v):
            ax.text(xi, m + e + 1.5, f"{m:.0f}", ha="center", fontsize=6.8, color=INK)
    ax.bar(x + 1.5 * w, [0] * 3, w, color="none", edgecolor=ORANGE, hatch="///", label="best prompt (running)")
    for i in range(3):
        ax.text(i + 1.5 * w, 3, "?", ha="center", fontsize=8, color=ORANGE)
    ax.set_xticks(x, [l for _, l, _ in conds], fontsize=7.2)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("answers unchanged (%)")
    ax.legend(fontsize=6.1, frameon=False, loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.8)
    ax.set_title("same answer after the change?", fontsize=8.5, color=INK)

    y = np.arange(len(conds))[::-1]
    h = 0.26
    for j, (sysn, lab, col) in enumerate(SYS):
        d = [seeds(rep, c, "delta", sysn) for c, _, _ in conds]
        ys = y + (1 - j) * h
        ax2.barh(ys, [m for m, _ in d], height=h, color=col)
        if any(e for _, e in d):
            ax2.errorbar([m for m, _ in d], ys, xerr=[e for _, e in d], fmt="none", color=MUTED, lw=0.8, capsize=1.5)
        for yi, (m, e) in zip(ys, d):
            if m < -1:
                ax2.text(m - e - 0.1, yi, f"{m:+.1f}", ha="right", va="center", fontsize=6.6, color=INK)
    ax2.axvline(0, color=MUTED, lw=0.8)
    ax2.set_yticks(y, ["paraphrased", "no cues", "typos"], fontsize=7.4)
    ax2.set_xlim(-6.2, 1.2)
    ax2.grid(axis="x", color="#e6e5df")
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("Δ macro-F1 (points, ±sd)")
    ax2.set_title("change in macro-F1", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "step4bc" / "slide4bc_robustness.png", dpi=220)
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
    fig_4bc(plt)
    fig_5(plt)
    print("ok")


if __name__ == "__main__":
    main()
