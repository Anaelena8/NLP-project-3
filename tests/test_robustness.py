"""Offline tests for steps 4b + 4c (stress_build, paraphrase_build helpers, robustness, robustness_report),
with the same tiny random model as test_prompting.py.  python -m pytest tests -q
"""
from __future__ import annotations

import json
import random
import sys

import numpy as np
import pytest

from p3 import common as C
from p3 import stress_build as SB
from p3 import paraphrase_build as PB

N = 30  # tweets of the test subset used in the end-to-end test


# ---------- 4c perturbations ----------
def test_perturbations():
    t = "senior homecoming #tbt #Florida @user @ Franklin County Seahawks, Florida"
    assert SB.no_location(t) == "senior homecoming #tbt #Florida @user"
    assert SB.dehashtag(t) == "senior homecoming tbt Florida @user @ Franklin County Seahawks, Florida"
    assert SB.no_hashtags(t) == "senior homecoming @user @ Franklin County Seahawks, Florida"
    assert SB.no_location("@ The Woodlands, Texas") == ""
    assert SB.no_location("email me @user today") == "email me @user today"  # a mention is not a check-in
    rng = random.Random(0)
    noisy = [SB.typos("wonderful beautiful evening together with friends @user", rng) for _ in range(50)]
    assert any(n != "wonderful beautiful evening together with friends @user" for n in noisy)
    assert all(n.endswith("@user") for n in noisy)


def test_stress_files_align_with_test_subset():
    texts, y, ids = C.load_subsets(_data())["test"]
    for name in SB.conditions():
        rows = [json.loads(l) for l in open(C.ROOT / "data" / f"{name}.jsonl", encoding="utf-8")]
        assert [r["test_id"] for r in rows] == ids.tolist() and [r["label"] for r in rows] == y.tolist()
        assert sum(r["changed"] for r in rows) > 300


# ---------- 4b helpers ----------
def test_paraphrase_cleaning():
    assert PB.clean_output('Here is the rewritten tweet: "So happy with my bestie ❤️"\nHope this helps!') == \
        ("So happy with my bestie", True)
    assert PB.clean_output("Rewritten tweet: Lunch by the bay") == ("Lunch by the bay", False)
    assert PB.overlap("so happy today", "so glad today") == pytest.approx(2 / 3)
    texts, y, ids = C.load_subsets(_data())["test"]
    picked = PB.pick_tweets(texts, y, ids, n_per_class=5)
    assert len(picked) == 100 and np.bincount([l for _, l, _ in picked]).tolist() == [5] * 20


# ---------- end to end: robustness.py + robustness_report.py ----------
_DATA = {}


def _data():
    if not _DATA:
        sys.path.insert(0, str(C.ROOT / "tests"))
        import test_prompting as T
        _DATA["d"] = T._load_data_offline()
    return _DATA["d"]


@pytest.fixture
def small_world(tmp_path, monkeypatch):
    """A copy of the repo's data folder with the first N test tweets, a fake paraphrase set, the tiny model,
    a step-1 config and one LoRA adapter."""
    import test_prompting as T
    d = _data()
    full = C.load_subsets(d)

    monkeypatch.setattr(C, "load_data", lambda: d)
    monkeypatch.setattr(C, "load_subsets", lambda data=None: {k: tuple(x[:N] for x in v) for k, v in full.items()})
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    for name in SB.conditions():
        lines = open(C.ROOT / "data" / f"{name}.jsonl", encoding="utf-8").read().splitlines()[:N]
        (root / "data" / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    texts, y, ids = full["test"]
    with open(root / "data" / "para_test.jsonl", "w", encoding="utf-8") as f:
        for t, l, i in zip(texts[:10], y[:10], ids[:10]):
            for k in (1, 2):
                f.write(json.dumps({"text": t.upper(), "label": int(l), "test_id": int(i), "para": k, "keep": k == 1,
                                    "sim": 0.9, "overlap": 0.5, "len_ratio": 1.0, "identical": False,
                                    "emoji_added": False, "refusal": False}) + "\n")
    monkeypatch.setattr(C, "ROOT", root)

    tiny = T.tiny.__wrapped__(d)
    monkeypatch.setattr(C, "load_model", lambda model_id=None, adapter=None: (tiny.model, tiny.tok))
    out = tmp_path / "out"
    out.mkdir()
    from p3.prompting.config import PromptConfig
    PromptConfig().with_(k=2, choice="similar").save(str(out / "step1_best.json"))
    from peft import LoraConfig, get_peft_model
    import copy
    lora = get_peft_model(copy.deepcopy(tiny.model), LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    lora.save_pretrained(out / "adapters" / "lora_r16_attn_mlp")
    import p3.prompting.predict as P
    from p3.prompting.prompts import DemoSelector
    monkeypatch.setattr(P, "_SELECTOR", DemoSelector(d["train"][0][:3000], d["train"][1][:3000]))
    return out


def test_robustness_end_to_end(small_world, monkeypatch, capsys):
    from p3 import robustness as R
    from p3 import robustness_report as RR
    out = small_world
    monkeypatch.setattr(sys, "argv", ["robustness.py", "--out", str(out), "--prompt_seeds", "0", "1"])
    R.main()
    names = sorted(p.name for p in (out / "preds").glob("*.npz"))
    for system in ("base_0shot", "prompt_best", "prompt_best_s1", "lora_r16_attn_mlp"):
        for s in ("orig", "para_test", "stress_no_cues", "stress_typos"):
            assert f"{system}__{s}.npz" in names
    p = C.load_preds(out / "preds" / "base_0shot__stress_no_location.npz")
    assert len(p["pred"]) == N and p["ids"].tolist() == C.load_subsets()["test"][2].tolist()

    capsys.readouterr()
    R.main()  # running again skips everything
    assert "macro-F1" not in capsys.readouterr().out

    report = out / "report"
    monkeypatch.setattr(sys, "argv", ["robustness_report.py", "--pred_dirs", str(out), "--report", str(report)])
    RR.main()
    md = (report / "report.md").read_text()
    assert "Qwen best prompt" in md and "Qwen + LoRA 10k" in md and "no hashtags" in md
    res = json.loads((report / "report.json").read_text())
    para = res["para_test"]["base_0shot"]
    assert para["n"] == 10 and 0 <= para["consistency"] <= 1 and "all_agree" in para
    assert res["stress_typos"]["prompt_best_s1"]["changed"]["n"] >= 0
    assert (report / "fig_robustness.png").exists()
