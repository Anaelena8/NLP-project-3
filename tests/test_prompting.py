"""Offline tests for step 1 (p3/prompting). A tiny randomly initialised Qwen2 model and a small tokenizer
are built on the fly, so this runs on a laptop CPU in ~20 s without downloading an LLM:

    pip install pytest tokenizers && python -m pytest tests -q

The data comes from the official TweetEval files on GitHub (same files as the Hugging Face dataset),
so it also works where huggingface.co is unreachable. Checks plumbing, not prediction quality.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

from p3 import common as C
from p3.prompting.config import PromptConfig, parse_overrides
from p3.prompting.labels import LETTERS, UNPARSEABLE, answer_string, parse_answer

RAW = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/emoji/{}"
CACHE = Path(__file__).resolve().parent / ".tweeteval_cache"
CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def _load_data_offline():
    CACHE.mkdir(exist_ok=True)
    out = {}
    for split, prefix in (("train", "train"), ("validation", "val"), ("test", "test")):
        cols = []
        for kind in ("text", "labels"):
            f = CACHE / f"{prefix}_{kind}.txt"
            if not f.exists():
                urllib.request.urlretrieve(RAW.format(f.name), f)
            cols.append(f.read_text(encoding="utf-8").rstrip("\n").split("\n"))
        out[split] = ([C.clean_leak(t) for t in cols[0]], np.array([int(l) for l in cols[1]]))
    return out


@pytest.fixture(scope="session")
def data():
    try:
        d = C.load_data()
    except Exception:  # no Hugging Face access: same data from GitHub
        d = _load_data_offline()
    C.load_data = lambda: d  # everything below (run.py, predict.py) uses this copy
    return d


@pytest.fixture(scope="session")
def tiny(data):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from p3.prompting.llm import LLM

    corpus = data["validation"][0][:3000] + C.EMOJIS + C.NAMES + LETTERS
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=2000, special_tokens=["<pad>", "<|im_start|>", "<|im_end|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<|im_end|>")
    tok.chat_template = CHAT_TEMPLATE
    tok.padding_side = "left"
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, bos_token_id=None))
    model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.eos_token_id
    return LLM("tiny-test", hf_model=model, tok=tok)


@pytest.fixture(scope="session")
def selector(data):
    from p3.prompting.prompts import DemoSelector
    texts, labels = data["train"]
    return DemoSelector(texts[:5000], labels[:5000])


# ---------- parsing ----------
@pytest.mark.parametrize("text,fmt,label", [
    ("😂", "emoji", 2), ("😂😂", "emoji", 2), ("❤️", "emoji", 0), ("The answer is 🔥 because", "emoji", 4),
    ("🇺🇸", "emoji", 11), ("camera with flash", "name", 18), ("camera", "name", 10),
    ("Smiling face with heart eyes", "name", 1), ("sunglasses", "name", UNPARSEABLE),
    ("C", "letter", 2), ("(T) winking face with tongue", "letter", 19), ("Answer: D", "letter", 3),
    ("I think it is (E)", "letter", 4), ("I think it is fire", "letter", 4), ("I am not sure", "letter", UNPARSEABLE),
    ("", "emoji", UNPARSEABLE),
])
def test_parse(text, fmt, label):
    assert parse_answer(text, fmt) == label


def test_answer_strings_roundtrip():
    for fmt in ("emoji", "name", "letter"):
        for l in range(20):
            assert parse_answer(answer_string(l, fmt), fmt) == l


def test_unparseable_is_wrong_but_not_a_class():
    gold = np.array([0, 1, 2, 3] * 24)
    half = np.where(np.arange(96) % 8 < 4, gold, UNPARSEABLE)  # half of every class unparseable
    # 4 classes, recall 0.5, precision 1 -> F1 2/3 each; -1 must not enter the average as a 5th class
    assert C.macro_f1(gold, half) == pytest.approx(2 / 3)
    assert C.evaluate(gold, half, n_boot=20)["unparseable"] == 0.5


# ---------- config ----------
def test_config_defaults_are_the_shared_setup():
    c = PromptConfig()
    assert (c.model, c.mode, c.label_format, c.instruction, c.k, c.style) == ("qwen-0.5b", "score", "letter", "tutorial", 0, "inline")
    c2 = c.with_(**parse_overrides(["k=5", "do_sample=true", "temperature=0.7", "mode=generate"]))
    assert c2.k == 5 and c2.do_sample is True and c2.temperature == 0.7
    assert PromptConfig.from_dict(c2.to_dict()) == c2
    assert c2.with_(seed=2).system == c2.system + "_s2" and not c2.system.endswith("_s0")


# ---------- prompts ----------
def test_default_prompt_is_common_prompt(tiny):
    from p3.prompting.prompts import build_instruction, build_messages
    text = "so happy with my best friend @ San Diego " * 10  # > 280 chars: truncated like common.encode
    msgs = build_messages(text, build_instruction("tutorial", "letter"), [], "letter", "inline")
    assert msgs == C.messages(text[:280], C.INSTRUCTION)
    ours = tiny.prompt_ids(msgs)
    theirs = C.encode(tiny.tok, [text])["input_ids"][0].tolist()
    assert ours == theirs


def test_inline_letter_demos_are_common_add_examples(selector):
    from p3.prompting.prompts import build_messages
    demos = selector.select("x", 3, "stratified", "random", seed=0)
    msgs = build_messages("hi", C.INSTRUCTION, demos, "letter", "inline")
    assert msgs[0]["content"] == C.add_examples(C.INSTRUCTION, [(d.text, d.label) for d in demos])


def test_stratified_demos_balanced(selector):
    assert sorted(d.label for d in selector.select("hello", 20, "stratified", "random", 0)) == list(range(20))
    labels = [d.label for d in selector.select("hello", 40, "stratified", "grouped", 1)]
    assert labels == sorted(labels) and np.bincount(labels).tolist() == [2] * 20


def test_demo_seed_controls_choice_and_order(selector):
    a = [d.text for d in selector.select("x", 5, "random", "random", 0)]
    assert a == [d.text for d in selector.select("y", 5, "random", "random", 0)]  # fixed set per seed
    assert a != [d.text for d in selector.select("x", 5, "random", "random", 1)]


def test_similar_demos(selector):
    demos = selector.select("Merry Christmas from our family to yours", 5, "similar", "similar_last", 0)
    sims = [d.sim for d in demos]
    assert sims == sorted(sims) and sims[-1] > 0 and any("christmas" in d.text.lower() for d in demos)


def test_message_shapes(selector):
    from p3.prompting.prompts import build_instruction, build_messages
    demos = selector.select("hi", 3, "stratified", "random", 0)
    for fmt in ("emoji", "name", "letter"):
        for ins in ("tutorial", "minimal", "task", "detailed"):
            assert all(e in build_instruction(ins, fmt) for e in C.EMOJIS)
        chat = build_messages("hi", build_instruction("task", fmt), demos, fmt, "chat")
        assert [m["role"] for m in chat] == ["system"] + ["user", "assistant"] * 3 + ["user"]


# ---------- model ----------
def test_score_letters_equals_common_score(tiny):
    """Default setting must reproduce common.score (= base_0shot of step 2)."""
    from p3.prompting.predict import PromptClassifier
    texts = ["so happy today", "Merry Christmas everyone!! @ home with family", "a"]
    ours = PromptClassifier(PromptConfig(), llm=tiny, batch_size=2).predict_proba(texts)
    theirs = C.score(tiny.model, tiny.tok, texts, progress=False)
    assert np.allclose(ours, theirs, atol=1e-5)


def _manual_logprob(llm, prompt, cand):
    with torch.no_grad():
        lp = torch.log_softmax(llm.model(torch.tensor([prompt + cand])).logits.float(), -1)[0]
    return sum(lp[len(prompt) - 1 + j, t].item() for j, t in enumerate(cand))


@pytest.mark.parametrize("fmt", ["emoji", "name"])
def test_multitoken_score_matches_manual(tiny, fmt):
    from p3.prompting.prompts import build_instruction, build_messages
    prompts = [tiny.prompt_ids(build_messages(t, build_instruction("minimal", fmt), [], fmt))
               for t in ["so happy today", "Merry Christmas everyone!! @ home"]]
    scores = tiny.score(prompts, fmt, max_seqs=7)
    cands = tiny.candidate_ids(fmt)
    for i, p in enumerate(prompts):
        for l in (0, 11, 19):
            assert scores[i, l].item() == pytest.approx(_manual_logprob(tiny, p, cands[l]), abs=1e-3)


def test_batched_greedy_equals_single(tiny):
    from p3.prompting.prompts import build_messages
    prompts = [tiny.prompt_ids(build_messages(t, C.INSTRUCTION, [], "letter")) for t in
               ["a", "a much longer tweet about the beach and the sun @ Miami Beach"]]
    assert tiny.generate(prompts, max_new_tokens=5) == [tiny.generate([p], max_new_tokens=5)[0] for p in prompts]


def test_sampling_and_vote(tiny):
    from p3.prompting.llm import majority_vote
    from p3.prompting.prompts import build_messages
    p = tiny.prompt_ids(build_messages("hi", C.INSTRUCTION, [], "letter"))
    out = tiny.generate([p, p], max_new_tokens=3, do_sample=True, n_samples=4, seed=1)
    assert len(out) == 2 and all(len(s) == 4 for s in out)
    assert majority_vote([3, 3, -1, 5]) == 3 and majority_vote([-1, -1]) == -1 and majority_vote([5, 3, 3, 5]) == 5


# ---------- end to end, shared output format ----------
@pytest.mark.parametrize("overrides", [
    {},
    {"label_format": "emoji", "k": 2, "choice": "similar", "order": "similar_last"},
    {"mode": "generate", "k": 3, "style": "chat"},
    {"mode": "generate", "label_format": "name", "do_sample": True, "n_samples": 3, "seed": 1},
])
def test_run_one_writes_shared_format(tiny, selector, tmp_path, overrides):
    from p3.prompting.run import run_one
    cfg = PromptConfig().with_(**overrides)
    rec = run_one(cfg, tmp_path, "dev", limit=12, batch_size=5, llm=tiny, selector=selector, progress=False,
                  experiment="test")
    split = "dev-first12"
    p = C.load_preds(tmp_path / "preds" / f"{cfg.system}__{split}.npz")
    assert len(p["ids"]) == len(p["gold"]) == len(p["pred"]) == 12
    assert ("probs" in p) == (cfg.mode == "score")
    run = json.loads((tmp_path / "runs.jsonl").read_text().splitlines()[-1])
    assert run["system"] == cfg.system and run["step"] == 1 and split in run and "device" in run
    assert rec[split]["n"] == 12
    assert run_one(cfg, tmp_path, "dev", limit=12, llm=tiny, selector=selector) is None  # skipped
    # predictions saved but the run never logged (cut off): it is run again, not skipped
    lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    (tmp_path / "runs.jsonl").write_text("\n".join(l for l in lines if json.loads(l)["system"] != cfg.system) + "\n")
    assert run_one(cfg, tmp_path, "dev", limit=12, llm=tiny, selector=selector, progress=False) is not None


def test_sweep_grids_and_base_adoption(tmp_path):
    from p3.prompting import sweep as S
    base = PromptConfig()
    counts = {e: len(S.experiment_configs(e, base)) for e in S.EXPERIMENTS}
    assert counts["framing"] == 6 and counts["instruction"] == 4 and counts["k"] == 1 + 5 * 3
    assert counts["sampling"] == 1 + 6 * 3 and counts["models"] == 3
    for e in S.EXPERIMENTS:
        names = [c.system for c in S.experiment_configs(e, base)]
        assert len(names) == len(set(names)), e

    # fake results: in `framing`, generate/emoji wins (not adopted); in `instruction`, detailed wins (adopted)
    cfgs = S.experiment_configs("framing", base)
    S.record_membership(tmp_path, "framing", cfgs)
    for c in cfgs:
        f1 = 0.10 if (c.mode, c.label_format) == ("generate", "emoji") else 0.02
        C.log_run(tmp_path, {"system": c.system, "step": 1, "dev": {"macro_f1": f1}})
    b = S.current_base(tmp_path)
    assert (b.mode, b.label_format) == ("score", "letter")  # framing is reported, not adopted
    cfgs = S.experiment_configs("instruction", b)
    S.record_membership(tmp_path, "instruction", cfgs)
    for c in cfgs:
        if c.instruction != "tutorial":  # tutorial = base, already logged above
            C.log_run(tmp_path, {"system": c.system, "step": 1, "dev": {"macro_f1": 0.2 if c.instruction == "detailed" else 0.05}})
    assert S.current_base(tmp_path).instruction == "detailed"
    assert S.current_base(tmp_path, upto="instruction").instruction == "tutorial"
