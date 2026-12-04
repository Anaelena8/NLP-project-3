"""One prompting setting = one PromptConfig. The defaults are the shared setup (common.py):
Qwen 0.5B, multiple choice A-T, common.INSTRUCTION, scored (no sampling), 0-shot, i.e. `base_0shot`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class PromptConfig:
    model: str = "qwen-0.5b"
    mode: str = "score"             # score | generate
    label_format: str = "letter"    # letter | emoji | name
    instruction: str = "tutorial"   # tutorial | minimal | task | detailed
    k: int = 0                      # number of demonstrations
    choice: str = "stratified"      # random | stratified | similar
    order: str = "random"           # random | grouped | similar_last
    style: str = "inline"           # inline (common.add_examples) | chat
    seed: int = 0                   # demo choice/order seed, and sampling seed
    do_sample: bool = False         # generate mode: greedy (False) or sampling (True)
    temperature: float = 1.0
    top_p: float = 1.0
    n_samples: int = 1              # > 1: majority vote over samples (self-consistency)
    max_new_tokens: int = 10
    score_norm: str = "sum"         # score mode, multi-token answers: sum | mean log-prob

    def with_(self, **kw) -> "PromptConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PromptConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def load(cls, path: str) -> "PromptConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @property
    def stochastic(self) -> bool:
        """Does the seed change anything? 0-shot scoring / greedy runs are deterministic, and so are the most
        similar demos in similarity order (the seed picks or shuffles nothing)."""
        demos_random = self.k > 0 and not (self.choice == "similar" and self.order == "similar_last")
        return demos_random or (self.mode == "generate" and self.do_sample)

    @property
    def system(self) -> str:
        """Name used in preds/<system>__<split>.npz and runs.jsonl. Seeds follow the shared
        convention (compare.py): seed 0 = no suffix, other seeds = `_s1`, `_s2`."""
        parts = ["prompt", self.model, self.mode, self.label_format, self.instruction, f"k{self.k}"]
        if self.k > 0:
            parts += [self.choice, self.order, self.style]
        if self.mode == "generate":
            parts.append(f"T{self.temperature:g}-p{self.top_p:g}" if self.do_sample else "greedy")
            if self.n_samples > 1:
                parts.append(f"vote{self.n_samples}")
        elif self.label_format != "letter":
            parts.append(self.score_norm)
        name = "_".join(parts)
        return f"{name}_s{self.seed}" if self.seed else name


def parse_overrides(pairs: list[str]) -> dict:
    """['k=5', 'mode=generate', 'do_sample=true'] -> typed dict."""
    types = {f.name: f.type for f in fields(PromptConfig)}
    out = {}
    for pair in pairs:
        key, _, val = pair.partition("=")
        if key not in types:
            raise ValueError(f"unknown config key {key!r}")
        t = str(types[key])
        if "bool" in t:
            out[key] = val.lower() in ("1", "true", "yes")
        elif "int" in t:
            out[key] = int(val)
        elif "float" in t:
            out[key] = float(val)
        else:
            out[key] = val
    return out
