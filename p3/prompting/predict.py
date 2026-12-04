"""The prompting system behind the shared predict interface.

    from p3.prompting.predict import PromptClassifier
    clf = PromptClassifier(PromptConfig.load("best.json"))
    probs = clf.predict_proba(texts)        # (n, 20), like common.score
    labels = clf.predict(texts)             # (n,), -1 only for unparseable generations

The step-4 tests (domain shift, paraphrases, our stress test) can call this with the final step-1
config, the same way they call common.score for the base model and the LoRA adapters.
"""
from __future__ import annotations

import numpy as np
from tqdm.auto import tqdm

from p3 import common as C
from p3.prompting.config import PromptConfig
from p3.prompting.labels import NUM_LABELS, UNPARSEABLE
from p3.prompting.llm import LLM, majority_vote, parse_all
from p3.prompting.prompts import DemoSelector, build_instruction, build_messages

_LLM: LLM | None = None
_SELECTOR: DemoSelector | None = None


def get_llm(model: str) -> LLM:
    """Keep one model in memory; reload only when the model changes."""
    global _LLM
    if _LLM is None or _LLM.name != model:
        _LLM = None
        _LLM = LLM(model)
    return _LLM


def get_selector(data=None) -> DemoSelector:
    global _SELECTOR
    if _SELECTOR is None:
        texts, labels = (data or C.load_data())["train"]
        _SELECTOR = DemoSelector(texts, labels)
    return _SELECTOR


class PromptClassifier:
    def __init__(self, config: PromptConfig, llm: LLM | None = None, selector: DemoSelector | None = None,
                 batch_size: int = 16):
        self.cfg = config
        self.llm = llm or get_llm(config.model)
        self.selector = selector if selector is not None else (get_selector() if config.k > 0 else None)
        self.batch_size = batch_size
        self.instruction = build_instruction(config.instruction, config.label_format)

    def messages(self, text: str) -> list[dict]:
        c = self.cfg
        demos = self.selector.select(text, c.k, c.choice, c.order, c.seed) if c.k else []
        return build_messages(text, self.instruction, demos, c.label_format, c.style)

    def run(self, texts: list[str], progress: bool = True):
        """Returns (pred (n,), probs (n, 20) or None, details per tweet)."""
        c = self.cfg
        preds, probs, details = [], [], []
        for b, start in enumerate(tqdm(range(0, len(texts), self.batch_size), desc=c.system, disable=not progress)):
            ids = [self.llm.prompt_ids(self.messages(t)) for t in texts[start:start + self.batch_size]]
            if c.mode == "score":
                logp = self.llm.score(ids, c.label_format, norm=c.score_norm)
                p = torch_softmax(logp)
                probs.append(p)
                preds += p.argmax(1).tolist()
                details += [{"prompt_tokens": len(i)} for i in ids]
            elif c.mode == "generate":
                gens = self.llm.generate(ids, max_new_tokens=c.max_new_tokens, do_sample=c.do_sample,
                                         temperature=c.temperature, top_p=c.top_p, n_samples=c.n_samples,
                                         seed=c.seed * 100_003 + b)
                for i, samples in zip(ids, gens):
                    parsed = parse_all(samples, c.label_format)
                    preds.append(majority_vote(parsed))
                    details.append({"prompt_tokens": len(i), "outputs": samples, "parsed": parsed})
            else:
                raise ValueError(f"unknown mode {c.mode!r}")
        return np.array(preds), (np.concatenate(probs) if probs else None), details

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.run(list(texts), progress=False)[0]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Score mode: softmax over the 20 answers. Generate mode: vote shares over the samples."""
        pred, probs, details = self.run(list(texts), progress=False)
        if probs is not None:
            return probs
        out = np.zeros((len(details), NUM_LABELS))
        for row, d in zip(out, details):
            for l in d["parsed"]:
                if l != UNPARSEABLE:
                    row[l] += 1 / len(d["parsed"])
        return out


def torch_softmax(logp) -> np.ndarray:
    return logp.float().softmax(-1).numpy()
