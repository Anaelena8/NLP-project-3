"""Step 5 evidence: is the model's own confidence a usable warning signal?

Uses only saved predictions (no GPU): the probabilities over the 20 letters that every system already stores.

1. Selective prediction (abstain below a confidence threshold), threshold fixed on dev, applied to test + OOD.
2. Does low confidence predict instability? Prediction flips under paraphrase (4b) and cue removal (4c),
   split by the confidence on the original tweet.
3. Paraphrase vote: average the probabilities over the original + its kept paraphrases (test-time augmentation).

    python p3/selective.py            -> results/step5/selective.md, selective.json, fig_selective.png
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "step5"

SYSTEMS = {  # name -> (label, folder)
    "lora_r16_attn_mlp_full": ("Qwen + LoRA 45k", "step2"),
    "prompt_best": ("Qwen best prompt", "step1"),
    "p2_gru_s0": ("P2 GRU", "step4a"),
    "p1_bow": ("P1 bag-of-words", "step4a"),
}
CONDS = ["test", "ood_instagram", "ood_youtube"]


def load(folder, name):
    p = R / folder / "preds" / f"{name}.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    return d["ids"], d["gold"], d["probs"]


def mf1(gold, pred):
    labels = sorted(set(gold.tolist()) | set(pred.tolist()))
    return 100 * f1_score(gold, pred, labels=labels, average="macro", zero_division=0)


def selective(gold, probs, t):
    conf = probs.max(1)
    pred = probs.argmax(1)
    keep = conf >= t
    return {
        "coverage": 100 * keep.mean(),
        "acc_all": 100 * (pred == gold).mean(),
        "acc_answered": 100 * (pred[keep] == gold[keep]).mean() if keep.any() else float("nan"),
        "acc_abstained": 100 * (pred[~keep] == gold[~keep]).mean() if (~keep).any() else float("nan"),
        "f1_all": mf1(gold, pred),
        "f1_answered": mf1(gold[keep], pred[keep]) if keep.any() else float("nan"),
        "top3_all": 100 * np.mean([g in np.argsort(-p)[:3] for g, p in zip(gold, probs)]),
    }


def part1(target_cov=0.8):
    res = {}
    for sys_name, (label, folder) in SYSTEMS.items():
        dev = load("step2", f"{sys_name}__dev") or load(folder, f"{sys_name}__dev")
        if dev is None:  # no dev predictions: take the threshold from test (marked)
            t_src = "test"
            base = load(folder, f"{sys_name}__test")
        else:
            t_src = "dev"
            base = dev
        if base is None:
            continue
        t = float(np.quantile(base[2].max(1), 1 - target_cov))
        res[sys_name] = {"label": label, "threshold": t, "threshold_from": t_src}
        for c in CONDS:
            d = load(folder, f"{sys_name}__{c}")
            if d is not None:
                res[sys_name][c] = selective(d[1], d[2], t)
    return res


def risk_coverage(gold, probs, covs=np.linspace(0.1, 1.0, 19)):
    conf = probs.max(1)
    order = np.argsort(-conf)
    correct = (probs.argmax(1) == gold)[order]
    return [(float(c), 100 * correct[: max(1, int(round(c * len(gold))))].mean()) for c in covs]


def part2():
    """Flip rate by confidence quartile on the original (LoRA 10k, 3 seeds; base 0-shot)."""
    out = {}
    rows = [json.loads(l) for l in open(ROOT / "data" / "para_test.jsonl")]
    keep = np.array([r["keep"] for r in rows])
    for seed_tag in ["", "_s1", "_s2"]:
        name = f"lora_r16_attn_mlp{seed_tag}"
        orig = load("step4bc", f"{name}__orig")
        if orig is None:
            continue
        pos = {i: k for k, i in enumerate(orig[0])}
        conf_o = orig[2].max(1)
        pred_o = orig[2].argmax(1)
        qs = np.quantile(conf_o, [0.25, 0.5, 0.75])
        for cond in ["para_test", "stress_no_cues", "stress_typos"]:
            d = load("step4bc", f"{name}__{cond}")
            if d is None:
                continue
            idx = np.array([pos[i] for i in d[0]])
            m = keep if cond == "para_test" else np.ones(len(idx), bool)
            if cond.startswith("stress"):
                # only tweets that the perturbation actually changed
                srows = [json.loads(l) for l in open(ROOT / "data" / f"{cond}.jsonl")]
                m = np.array([r.get("changed", True) for r in srows])
            flip = d[2].argmax(1) != pred_o[idx]
            q = np.digitize(conf_o[idx], qs)
            corr = pred_o[idx] == orig[1][idx]
            entry = out.setdefault(cond, {"flip_by_q": [], "acc_by_q": [], "flip_wrong": [], "flip_right": []})
            entry["flip_by_q"].append([100 * flip[m & (q == k)].mean() for k in range(4)])
            entry["acc_by_q"].append([100 * corr[m & (q == k)].mean() for k in range(4)])
            entry["flip_wrong"].append(100 * flip[m & ~corr].mean())
            entry["flip_right"].append(100 * flip[m & corr].mean())
    return out


def part3():
    """Average the probabilities over the original + kept paraphrases (400 tweets)."""
    rows = [json.loads(l) for l in open(ROOT / "data" / "para_test.jsonl")]
    keep = np.array([r["keep"] for r in rows])
    res = []
    for seed_tag in ["", "_s1", "_s2"]:
        name = f"lora_r16_attn_mlp{seed_tag}"
        orig, para = load("step4bc", f"{name}__orig"), load("step4bc", f"{name}__para_test")
        if orig is None or para is None:
            continue
        pos = {i: k for k, i in enumerate(orig[0])}
        tids = sorted(set(para[0].tolist()))
        gold, p_orig, p_vote = [], [], []
        for t in tids:
            po = orig[2][pos[t]]
            sel = (para[0] == t) & keep
            pv = np.vstack([po[None], para[2][sel]]).mean(0)
            gold.append(orig[1][pos[t]])
            p_orig.append(po.argmax())
            p_vote.append(pv.argmax())
        gold, p_orig, p_vote = map(np.array, (gold, p_orig, p_vote))
        res.append({"f1_orig": mf1(gold, p_orig), "f1_vote": mf1(gold, p_vote),
                    "acc_orig": 100 * (gold == p_orig).mean(), "acc_vote": 100 * (gold == p_vote).mean()})
    return res


def figure(res1, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"test": "#2a78d6", "ood_instagram": "#e0a91b", "ood_youtube": "#c8666d"}
    names = {"test": "test (tweets)", "ood_instagram": "Instagram", "ood_youtube": "YouTube"}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), dpi=200, sharey=True)
    for ax, sysn in zip(axes, ["lora_r16_attn_mlp_full", "p2_gru_s0"]):
        label, folder = SYSTEMS[sysn]
        for c in CONDS:
            d = load(folder, f"{sysn}__{c}")
            if d is None:
                continue
            rc = risk_coverage(d[1], d[2])
            ax.plot([100 * x for x, _ in rc], [y for _, y in rc], color=colors[c], lw=2, label=names[c])
            if sysn in res1 and c in res1[sysn]:
                s = res1[sysn][c]
                ax.plot(s["coverage"], s["acc_answered"], "o", ms=6, color=colors[c], mec="white", mew=1.5)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("share of tweets answered (%)", fontsize=8.5)
        ax.invert_xaxis()
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("accuracy on answered tweets (%)", fontsize=8.5)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.text(0.5, -0.02, "dots: abstention threshold set to answer 80% (LoRA: of dev tweets; GRU has no dev predictions: of test tweets)", ha="center", fontsize=7.5, color="#6b7280")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r1, r2, r3 = part1(), part2(), part3()
    json.dump({"selective": r1, "flips": r2, "para_vote": r3}, open(OUT / "selective.json", "w"), indent=1, default=float)
    figure(r1, OUT / "fig_selective.png")
    L = ["# Step 5 evidence: confidence as a warning signal", "",
         "From saved predictions only (`p3/selective.py`). Confidence = the model's probability of its predicted emoji.", "",
         "## 1. Abstain below a confidence threshold (threshold: answer 80% of dev tweets)", "",
         "| System | Condition | Answered | Accuracy all → answered (abstained) | Macro-F1 all → answered | Top-3 accuracy |",
         "|---|---|---|---|---|---|"]
    for s, d in r1.items():
        for c in CONDS:
            if c in d:
                x = d[c]
                L.append(f"| {d['label']}{' (threshold from test)' if d['threshold_from'] == 'test' else ''} | {c} | {x['coverage']:.0f}% | "
                         f"{x['acc_all']:.1f} → **{x['acc_answered']:.1f}** ({x['acc_abstained']:.1f}) | {x['f1_all']:.1f} → {x['f1_answered']:.1f} | {x['top3_all']:.1f} |")
    L += ["", "## 2. Do low-confidence predictions flip more? (LoRA 10k, 3 seeds; quartiles of confidence on the original)", "",
          "| Perturbation | Flip rate, lowest → highest confidence quartile | Accuracy by quartile | Flip rate if original was wrong / right |",
          "|---|---|---|---|"]
    for c, e in r2.items():
        fq = np.mean(e["flip_by_q"], 0)
        aq = np.mean(e["acc_by_q"], 0)
        L.append(f"| {c} | {' → '.join(f'{v:.0f}%' for v in fq)} | {' → '.join(f'{v:.0f}%' for v in aq)} | "
                 f"{np.mean(e['flip_wrong']):.0f}% / {np.mean(e['flip_right']):.0f}% |")
    L += ["", "## 3. Paraphrase vote (average over original + kept paraphrases; LoRA 10k, 400 tweets)", "",
          "| | Macro-F1 | Accuracy |", "|---|---|---|"]
    if r3:
        for k, lab in [("orig", "original only"), ("vote", "original + paraphrases")]:
            f = [x[f"f1_{k}"] for x in r3]
            a = [x[f"acc_{k}"] for x in r3]
            L.append(f"| {lab} | {np.mean(f):.1f} ± {np.std(f, ddof=1):.1f} | {np.mean(a):.1f} ± {np.std(a, ddof=1):.1f} |")
    L += ["", "![selective](fig_selective.png)", ""]
    (OUT / "selective.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
