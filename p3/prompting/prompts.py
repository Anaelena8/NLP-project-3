"""Instructions and few-shot demonstrations.

The shared prompt (common.INSTRUCTION + common.add_examples + common.messages) is the default, so
step 1's default setting reproduces `base_0shot` from step 2 exactly. Everything else is a
controlled change to it.

Instruction variants ("does the instruction affect performance?"):
    tutorial  common.INSTRUCTION ("You are a bot that predicts which emoji..."), the shared default
    minimal   one line + options
    task      explains that the emoji was removed from the tweet + options
    detailed  `task` + what each emoji is typically used for + "the hearts/cameras are close"

Demonstrations ("do the number, order or choice of the examples matter?"):
    k         number of demos (0 = zero-shot)
    choice    random      uniform from train (follows the imbalance: ~21% red heart)
              stratified  balanced over the 20 emojis (round-robin; k=20 -> one per emoji)
              similar     the k train tweets most similar to the input (TF-IDF cosine), so demos
                          differ per input (retrieval-augmented prompting)
    order     random | grouped (by label) | similar_last (most similar right before the question)
    style     inline  demos appended to the system prompt (common.add_examples, the tutorial's format)
              chat    each demo as a user/assistant turn (the format instruct models are trained on)

For random/stratified the demo set depends on the seed only, not on the input: one fixed prompt
per seed, like the tutorial. Demos always come from the official train split.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from p3 import common as C
from p3.prompting.labels import NUM_LABELS, answer_hint, answer_string, options_block

INSTRUCTIONS = ("tutorial", "minimal", "task", "detailed")
MAX_TWEET_CHARS = 280  # as in common.encode

GLOSSES = [
    "love, affection, general positivity",
    "adoring something or someone, 'obsessed'",
    "something funny, laughing",
    "love and friendship, cute",
    "something hot, exciting, 'lit', sports and music hype",
    "warm, happy, grateful",
    "cool, confident, summer vibes",
    "magical, glamorous, festive, new things",
    "love; often sports teams or causes with blue colours",
    "sending love or a kiss to someone",
    "a photo, often an '@ Place' location check-in",
    "USA, patriotism, US politics and holidays",
    "sunny weather, summer, beach, morning",
    "love; often purple-themed causes, fandoms, music",
    "playful hint, joking, flirting",
    "agreement, 'keep it real', full support",
    "big happy grin, excitement",
    "Christmas and the holidays",
    "a photo being taken, often an '@ Place' check-in",
    "silly, playful, teasing",
]


def build_instruction(variant: str, fmt: str) -> str:
    opts = options_block(fmt)
    if variant == "tutorial":
        if fmt == "letter":
            return C.INSTRUCTION
        return ("You are a bot that predicts which emoji was attached to a tweet.\n"
                f"The options are:\n{opts}\n{answer_hint(fmt)}")
    if variant == "minimal":
        return f"Which emoji goes with this tweet?\nOptions:\n{opts}\n{answer_hint(fmt)}"
    if variant == "task":
        return ("You are given a tweet. The tweet originally contained exactly one emoji, which has "
                "been removed. Predict which emoji it was.\n"
                f"The possible emojis are:\n{opts}\n{answer_hint(fmt)}")
    if variant == "detailed":
        glossed = "\n".join(f"{line} : {g}" for line, g in zip(opts.split("\n"), GLOSSES))
        return ("You are an expert in social media language. You are given a tweet. The tweet "
                "originally contained exactly one emoji, which has been removed. Predict which "
                "emoji it was, judging from the tweet's topic, mood and style.\n"
                f"The possible emojis, with what they are typically used for:\n{glossed}\n"
                "Several emojis are close in meaning (the hearts, the two cameras, the smiling "
                "faces); pick the one that fits the tweet best.\n"
                f"{answer_hint(fmt)}")
    raise ValueError(f"unknown instruction {variant!r}")


@dataclass
class Demo:
    text: str
    label: int
    sim: float = 0.0


class DemoSelector:
    """Chooses k demonstrations per input from the training split (texts, labels)."""

    def __init__(self, train_texts: list[str], train_labels):
        self.texts = list(train_texts)
        self.labels = np.asarray(train_labels)
        self.by_label = {l: np.flatnonzero(self.labels == l) for l in range(NUM_LABELS)}
        self._tfidf = None
        self._matrix = None

    def _vectorizer(self):
        if self._tfidf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            self._matrix = self._tfidf.fit_transform(self.texts)
        return self._tfidf

    def _sims(self, query: str, idx=None) -> np.ndarray:
        vec = self._vectorizer().transform([query])
        m = self._matrix if idx is None else self._matrix[idx]
        return (m @ vec.T).toarray().ravel()

    def select(self, query: str, k: int, choice: str, order: str, seed: int) -> list[Demo]:
        if k == 0:
            return []
        rng = random.Random(seed)
        if choice == "random":
            idx = np.array(rng.sample(range(len(self.texts)), k))
        elif choice == "stratified":
            labels = list(range(NUM_LABELS))
            rng.shuffle(labels)  # which emojis get the extra demo when k % 20 != 0
            per = {l: k // NUM_LABELS + (i < k % NUM_LABELS) for i, l in enumerate(labels)}
            idx = np.array([j for l in labels for j in rng.sample(list(self.by_label[l]), per[l])])
        elif choice == "similar":
            sims = self._sims(query)
            top = np.argpartition(-sims, k)[:k]
            idx = top[np.argsort(-sims[top])]
        else:
            raise ValueError(f"unknown choice {choice!r}")

        sims = self._sims(query, idx) if (order == "similar_last" or choice == "similar") else np.zeros(len(idx))
        demos = [Demo(self.texts[i], int(self.labels[i]), float(s)) for i, s in zip(idx, sims)]
        if order == "random":
            rng.shuffle(demos)
        elif order == "grouped":
            rng.shuffle(demos)
            demos.sort(key=lambda d: d.label)  # stable: random within a group
        elif order == "similar_last":
            demos.sort(key=lambda d: d.sim)
        else:
            raise ValueError(f"unknown order {order!r}")
        return demos


def build_messages(text: str, instruction: str, demos: list[Demo], fmt: str, style: str = "inline") -> list[dict]:
    text = text[:MAX_TWEET_CHARS]
    if style == "inline":
        if fmt == "letter":
            system = C.add_examples(instruction, [(d.text[:MAX_TWEET_CHARS], d.label) for d in demos])
        else:  # same layout as common.add_examples, other answer strings
            shots = "".join(f"Input: {d.text[:MAX_TWEET_CHARS]}\nAnswer: {answer_string(d.label, fmt)}\n" for d in demos)
            system = instruction + ("\n\nHere are some examples of inputs and outputs:\n" + shots if demos else "")
        return C.messages(text, system)
    if style == "chat":
        msgs = [{"role": "system", "content": instruction}]
        for d in demos:
            msgs.append({"role": "user", "content": f"Input: {d.text[:MAX_TWEET_CHARS]}\nAnswer:"})
            msgs.append({"role": "assistant", "content": answer_string(d.label, fmt)})
        msgs.append({"role": "user", "content": f"Input: {text}\nAnswer:"})
        return msgs
    raise ValueError(f"unknown style {style!r}")
